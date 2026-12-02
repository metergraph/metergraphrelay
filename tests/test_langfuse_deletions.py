import json
from unittest.mock import MagicMock, patch

import pytest

from metergraphrelay import langfuse_deletions as deletions
from metergraphrelay.providers.langfuse import LangfuseAPIError

BASE = "https://cloud.langfuse.com"


class FakeServer:
    """The metergraph side: a scope's imported calls, sliced, with the apply recorded."""

    def __init__(self, calls, *, slice_size=400, next_statuses=None, apply_status="completed"):
        self.calls = list(calls)
        self.slice_size = slice_size
        self.next_statuses = list(next_statuses or [])
        self.apply_status = apply_status
        self.offset = 0
        self.nexts = []
        self.applies = []

    def deletions_next(self, **kwargs):
        self.nexts.append(kwargs)
        if self.next_statuses:
            status = self.next_statuses.pop(0)
            if status != "check":
                return {"status": status, "detail": f"{status} detail", "calls": []}
        chunk = self.calls[self.offset:self.offset + self.slice_size]
        return {
            "status": "check", "cursor": {"ts": "t", "id": self.offset} if self.offset else None,
            "calls": [{"id": i, "observation_id": o} for i, o in chunk],
            "last": len(chunk) < self.slice_size,
        }

    def deletions_apply(self, **kwargs):
        self.applies.append(kwargs)
        checked = len(kwargs["checked_call_ids"])
        self.offset += checked
        if self.apply_status == "held":
            return {"status": "held", "detail": "too many", "checked": checked, "deleted": 0}
        return {
            "status": "completed", "checked": checked, "deleted": len(kwargs["missing_call_ids"]),
            "cycle_complete": checked < self.slice_size,
        }


def _run(server, *, present, force=False, project="proj-1", max_slices=3):
    def fetch_page(base_url, *, public_key, secret_key, params, sleep):
        wanted = json.loads(params["filter"])[0]["value"]
        assert len(wanted) <= deletions.IDS_PER_REQUEST and params["fields"] == "core"
        return {"data": [{"id": i} for i in wanted if i in present], "meta": {}}

    with patch.object(deletions, "fetch_project_id", return_value=project), patch.object(
        deletions, "fetch_observations_page", side_effect=fetch_page
    ) as fetch:
        outcome = deletions.run_deletion_check(
            mg_client=server, base_url=BASE, public_key="pk", secret_key="sk",
            source_scope="proj", force=force, max_slices=max_slices, sleep=None,
        )
    return outcome, fetch


def test_gone_observations_are_reported_missing_and_the_cycle_completes():
    server = FakeServer([(1, "obs-1"), (2, "obs-2"), (3, "obs-3")])
    outcome, _ = _run(server, present={"obs-1", "obs-3"})
    assert (outcome.status, outcome.checked, outcome.deleted, outcome.cycle_complete) == (
        "completed", 3, 1, True,
    )
    assert server.applies[0]["missing_call_ids"] == [2]
    assert server.applies[0]["checked_call_ids"] == [1, 2, 3]
    assert server.nexts[0]["project_id"] == "proj-1"
    assert "1 deleted" in outcome.summary()


def test_ids_are_checked_fifty_per_request():
    calls = [(i, f"obs-{i}") for i in range(120)]
    server = FakeServer(calls)
    present = {o for _, o in calls}
    outcome, fetch = _run(server, present=present)
    assert outcome.deleted == 0 and fetch.call_count == 3


def test_a_run_checks_at_most_max_slices_and_only_the_first_request_forces():
    calls = [(i, f"obs-{i}") for i in range(10)]
    server = FakeServer(calls, slice_size=3)
    outcome, _ = _run(server, present={o for _, o in calls}, force=True, max_slices=2)
    assert outcome.checked == 6 and outcome.cycle_complete is False
    assert [n["force"] for n in server.nexts] == [True, False]
    assert server.applies[1]["cursor"] == {"ts": "t", "id": 3}


def test_not_due_is_skipped_without_asking_langfuse():
    server = FakeServer([(1, "obs-1")], next_statuses=["skipped"])
    outcome, fetch = _run(server, present=set())
    assert outcome.status == "skipped" and fetch.call_count == 0
    assert "not due" in outcome.summary()


def test_a_project_hold_reports_the_servers_reason():
    server = FakeServer([(1, "obs-1")], next_statuses=["held"])
    outcome, _ = _run(server, present=set())
    assert outcome.status == "held" and outcome.detail == "held detail"
    assert not server.applies


def test_a_held_apply_stops_the_run():
    server = FakeServer([(i, f"obs-{i}") for i in range(30)], apply_status="held")
    outcome, _ = _run(server, present=set())
    assert outcome.status == "held" and outcome.deleted == 0 and len(server.applies) == 1


def test_an_empty_slice_is_still_applied_to_close_the_cycle():
    server = FakeServer([])
    outcome, fetch = _run(server, present=set())
    assert outcome.cycle_complete and fetch.call_count == 0
    assert server.applies[0]["checked_call_ids"] == []


def test_a_langfuse_failure_deletes_nothing():
    server = FakeServer([(1, "obs-1")])
    with patch.object(deletions, "fetch_project_id", return_value="p"), patch.object(
        deletions, "fetch_observations_page", side_effect=LangfuseAPIError("HTTP 500")
    ):
        with pytest.raises(deletions.DeletionCheckError) as raised:
            deletions.run_deletion_check(
                mg_client=server, base_url=BASE, public_key="pk", secret_key="sk",
                source_scope="proj", force=False, sleep=None,
            )
    assert not server.applies
    assert (raised.value.checked, raised.value.deleted) == (0, 0)


def test_a_later_slice_failing_reports_what_earlier_slices_deleted():
    calls = [(i, f"obs-{i}") for i in range(6)]
    server = FakeServer(calls, slice_size=3)
    reads = {"n": 0}

    def fetch_page(base_url, *, public_key, secret_key, params, sleep):
        reads["n"] += 1
        if reads["n"] > 1:
            raise LangfuseAPIError("HTTP 500")
        wanted = json.loads(params["filter"])[0]["value"]
        return {"data": [{"id": i} for i in wanted if i != "obs-1"], "meta": {}}

    with patch.object(deletions, "fetch_project_id", return_value="p"), patch.object(
        deletions, "fetch_observations_page", side_effect=fetch_page
    ):
        with pytest.raises(deletions.DeletionCheckError) as raised:
            deletions.run_deletion_check(
                mg_client=server, base_url=BASE, public_key="pk", secret_key="sk",
                source_scope="proj", force=False, sleep=None,
            )
    assert (raised.value.checked, raised.value.deleted) == (3, 1)
    assert len(server.applies) == 1


def test_a_short_page_with_a_cursor_is_followed_before_anything_counts_as_missing():
    pages = {
        None: {"data": [{"id": "obs-1"}], "meta": {"cursor": "c2"}},
        "c2": {"data": [], "meta": {"cursor": "c3"}},
        "c3": {"data": [{"id": "obs-3"}], "meta": {}},
    }
    seen = []

    def fetch_page(base_url, *, public_key, secret_key, params, sleep):
        seen.append(params.get("cursor"))
        return pages[params.get("cursor")]

    with patch.object(deletions, "fetch_observations_page", side_effect=fetch_page):
        present = deletions.existing_observation_ids(
            BASE, ["obs-1", "obs-2", "obs-3"], public_key="pk", secret_key="sk", sleep=None,
        )
    assert present == {"obs-1", "obs-3"} and seen == [None, "c2", "c3"]


def test_a_repeated_continuation_cursor_aborts_the_slice():
    def fetch_page(base_url, *, public_key, secret_key, params, sleep):
        return {"data": [], "meta": {"cursor": "same"}}

    with patch.object(deletions, "fetch_observations_page", side_effect=fetch_page):
        with pytest.raises(LangfuseAPIError, match="repeated or malformed cursor"):
            deletions.existing_observation_ids(BASE, ["obs-1"], public_key="pk", secret_key="sk", sleep=None)


def test_an_older_server_is_not_wrapped_as_a_failure():
    from metergraphrelay.metergraph_sync import DeletionCheckUnsupported

    class Old(FakeServer):
        def deletions_next(self, **kwargs):
            raise DeletionCheckUnsupported("no routes")

    with patch.object(deletions, "fetch_project_id", return_value="p"):
        with pytest.raises(DeletionCheckUnsupported):
            deletions.run_deletion_check(
                mg_client=Old([]), base_url=BASE, public_key="pk", secret_key="sk",
                source_scope="proj", force=False, sleep=None,
            )


def test_fetch_project_id_needs_exactly_one_project():
    with patch.object(deletions, "fetch_json", return_value={"data": [{"id": "p1", "name": "n"}]}) as fetch:
        assert deletions.fetch_project_id(BASE, public_key="pk", secret_key="sk") == "p1"
    assert fetch.call_args.args[1] == "/api/public/projects"
    with patch.object(deletions, "fetch_json", return_value={"data": [{"id": "a"}, {"id": "b"}]}):
        assert deletions.fetch_project_id(BASE, public_key="pk", secret_key="sk") is None
    with patch.object(deletions, "fetch_json", return_value={"data": "nope"}):
        assert deletions.fetch_project_id(BASE, public_key="pk", secret_key="sk") is None


def test_fetch_json_retries_the_projects_path_on_429():
    from metergraphrelay.providers import langfuse

    ok = MagicMock()
    ok.read.side_effect = [b'{"data": []}', b""]
    ok.__enter__.return_value = ok
    ok.__exit__.return_value = False
    limited = langfuse.urllib.error.HTTPError(
        "u", 429, "Too Many", {"Retry-After": "1"}, MagicMock(read=lambda *a: b"")
    )
    waits = []
    with patch.object(langfuse.urllib.request, "urlopen", side_effect=[limited, ok]), patch.object(
        langfuse, "read_bounded", return_value=b'{"data": []}'
    ), patch.object(langfuse.random, "random", return_value=0.0):
        assert langfuse.fetch_json(BASE, "/api/public/projects", public_key="pk", secret_key="sk",
                                   sleep=waits.append) == {"data": []}
    assert waits == [1.0]
