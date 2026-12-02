"""Propagate Langfuse deletions to the calls a ``sync langfuse`` imported.

A trace deleted in Langfuse, often for a privacy request, must not live on in
metergraph. Langfuse has no deletion feed, so the check is an existence check,
the same one metergraph's hosted Langfuse import runs:

1. metergraph hands out the next slice of this scope's imported calls (their
   Langfuse observation ids), walking them oldest first with a cursor it
   keeps. It records the Langfuse project the key reads on the scope's first
   check, and refuses ("held") a later check that reads another project.
2. The relay asks Langfuse's v2 Observations API which of those ids it still
   holds, 50 per request.
3. metergraph deletes the calls whose observation is gone, unless more than
   half of a slice of 20 or more is missing at once, which looks like a wrong
   key or an outage rather than deleted traces ("held", nothing deleted).

A full pass is a cycle. A new one starts six hours after the last finished,
or at once with ``force``. Only calls from the last 30 days are checked:
Langfuse's own retention removes older data on purpose. The server owns the
cursor and the holds; the relay only reports what Langfuse still has.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass

from .metergraph_sync import DeletionCheckUnsupported, MeterGraphSyncClient, MeterGraphSyncError
from .providers.langfuse import LangfuseAPIError, fetch_json, fetch_observations_page

SOURCE = "langfuse"
PROJECTS_PATH = "/api/public/projects"
IDS_PER_REQUEST = 50
# Continuation pages one chunk of ids may take before the check gives up.
MAX_PAGES_PER_CHUNK = 20
# Slices per sync run. Each is up to 400 calls, so 8 Langfuse requests.
MAX_SLICES_PER_RUN = 3


class DeletionCheckError(Exception):
    """A check that failed part way: earlier slices may already have deleted calls."""

    def __init__(self, cause: Exception, *, checked: int, deleted: int) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.checked = checked
        self.deleted = deleted


@dataclass(frozen=True)
class DeletionCheckOutcome:
    status: str  # completed | held | skipped
    checked: int = 0
    deleted: int = 0
    cycle_complete: bool = False
    detail: str | None = None

    def summary(self) -> str:
        if self.status == "skipped":
            return "Deletion check: not due (runs every 6 h; --deletion-check now forces one)."
        if self.status == "held":
            return f"Deletion check held: {self.detail}"
        cycle = " Cycle complete." if self.cycle_complete else ""
        return (
            f"Deletion check: {self.checked} imported call(s) checked against Langfuse, "
            f"{self.deleted} deleted.{cycle}"
        )


def fetch_project_id(
    base_url: str, *, public_key: str, secret_key: str,
    sleep: Callable[[float], object] | None = time.sleep,
) -> str | None:
    """The id of the one project this key pair reads, or None when unclear."""
    payload = fetch_json(
        base_url, PROJECTS_PATH, public_key=public_key, secret_key=secret_key, sleep=sleep,
    )
    projects = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(projects, list) or len(projects) != 1 or not isinstance(projects[0], dict):
        return None
    project_id = projects[0].get("id")
    return project_id if isinstance(project_id, str) and project_id else None


def existing_observation_ids(
    base_url: str, ids: list[str], *, public_key: str, secret_key: str,
    sleep: Callable[[float], object] | None = time.sleep,
) -> set[str]:
    """Which of these observation ids Langfuse still holds.

    A page may hold fewer rows than asked, even none, while more remain, so
    each chunk follows its continuation cursor to the end before any id counts
    as missing. A chunk that cannot be read to the end raises, and nothing of
    the slice is reported.
    """
    wanted = sorted(set(ids))
    present: set[str] = set()
    for start in range(0, len(wanted), IDS_PER_REQUEST):
        chunk = wanted[start:start + IDS_PER_REQUEST]
        params = {
            "fields": "core",
            "limit": str(len(chunk)),
            "filter": json.dumps(
                [{"type": "stringOptions", "column": "id", "operator": "any of", "value": chunk}],
                separators=(",", ":"),
            ),
        }
        seen_cursors: set[str] = set()
        for _ in range(MAX_PAGES_PER_CHUNK):
            payload = fetch_observations_page(
                base_url, public_key=public_key, secret_key=secret_key, params=params, sleep=sleep,
            )
            for row in payload["data"]:
                value = row.get("id") if isinstance(row, dict) else None
                if isinstance(value, str):
                    present.add(value)
            cursor = payload.get("meta", {}).get("cursor")
            if not cursor:
                break
            if not isinstance(cursor, str) or cursor in seen_cursors:
                raise LangfuseAPIError(
                    "Langfuse returned a repeated or malformed cursor while checking observation ids"
                )
            seen_cursors.add(cursor)
            params = {**params, "cursor": cursor}
        else:
            raise LangfuseAPIError(
                f"Langfuse returned more than {MAX_PAGES_PER_CHUNK} pages for {len(chunk)} observation ids"
            )
    return present


def run_deletion_check(
    *, mg_client: MeterGraphSyncClient, base_url: str, public_key: str, secret_key: str,
    source_scope: str, force: bool, max_slices: int = MAX_SLICES_PER_RUN,
    sleep: Callable[[float], object] | None = time.sleep,
) -> DeletionCheckOutcome:
    """Check up to ``max_slices`` slices of this scope's imported calls.

    A Langfuse or metergraph failure raises ``DeletionCheckError`` carrying
    what earlier slices of this run checked and deleted: those deletions
    stand, and the failed slice deleted nothing.
    """
    progress = [0, 0]  # checked, deleted by the slices applied so far
    try:
        return _run_slices(
            mg_client=mg_client, base_url=base_url, public_key=public_key, secret_key=secret_key,
            source_scope=source_scope, force=force, max_slices=max_slices, sleep=sleep,
            progress=progress,
        )
    except DeletionCheckUnsupported:
        raise  # an older server: the caller warns, nothing ran
    except (LangfuseAPIError, MeterGraphSyncError) as exc:
        raise DeletionCheckError(exc, checked=progress[0], deleted=progress[1]) from exc


def _run_slices(
    *, mg_client: MeterGraphSyncClient, base_url: str, public_key: str, secret_key: str,
    source_scope: str, force: bool, max_slices: int,
    sleep: Callable[[float], object] | None, progress: list[int],
) -> DeletionCheckOutcome:
    project_id = fetch_project_id(base_url, public_key=public_key, secret_key=secret_key, sleep=sleep)
    checked = deleted = 0
    for index in range(max_slices):
        slice_ = mg_client.deletions_next(
            source=SOURCE, source_scope=source_scope, project_id=project_id,
            # Only the first request may start a cycle early; later ones continue it.
            force=force and index == 0,
        )
        if slice_["status"] == "held":
            return DeletionCheckOutcome("held", checked, deleted, detail=slice_.get("detail"))
        if slice_["status"] == "skipped":
            if index == 0:
                return DeletionCheckOutcome("skipped")
            break
        calls = slice_["calls"]
        present = existing_observation_ids(
            base_url, [c["observation_id"] for c in calls],
            public_key=public_key, secret_key=secret_key, sleep=sleep,
        ) if calls else set()
        result = mg_client.deletions_apply(
            source=SOURCE, source_scope=source_scope, cursor=slice_.get("cursor"),
            checked_call_ids=[c["id"] for c in calls],
            missing_call_ids=[c["id"] for c in calls if c["observation_id"] not in present],
        )
        checked += int(result.get("checked") or 0)
        deleted += int(result.get("deleted") or 0)
        progress[:] = [checked, deleted]
        if result["status"] == "held":
            return DeletionCheckOutcome("held", checked, deleted, detail=result.get("detail"))
        if result.get("cycle_complete"):
            return DeletionCheckOutcome("completed", checked, deleted, cycle_complete=True)
    return DeletionCheckOutcome("completed", checked, deleted)


__all__ = [
    "DeletionCheckError", "DeletionCheckOutcome", "LangfuseAPIError", "existing_observation_ids", "fetch_project_id",
    "run_deletion_check",
]
