"""A pull against a rate-limited Langfuse loses and duplicates nothing, and resumes after a failure."""

import email.message
import io
import json
import urllib.error
import urllib.parse
from unittest.mock import patch

import pytest

from metergraphrelay.cli import main
from metergraphrelay.providers.langfuse import LangfuseAPIError, pull_langfuse

PAGES = 5
PER_PAGE = 3


def _observation(page: int, index: int) -> dict:
    return {
        "id": f"obs-{page}-{index}", "traceId": f"trace-{page}", "type": "GENERATION",
        "name": "chat", "providedModelName": "gpt-4o-mini",
        "startTime": "2026-08-06T00:00:00Z", "endTime": "2026-08-06T00:00:01Z",
        "usageDetails": {"input": 10, "output": 5, "total": 15},
    }


class _Response(io.BytesIO):
    headers: dict = {}

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


class FakeLangfuse:
    """Serves PAGES cursor pages; rate-limits every other request; can fail one page."""

    def __init__(self, *, fail_page: int | None = None, fail_times: int = 0, rate_limit: bool = True):
        self.rate_limit = rate_limit
        self.untils: list[str | None] = []
        self.requests = 0
        self.fail_page = fail_page
        self.fail_times = fail_times
        self.pages_served: list[int] = []

    def __call__(self, request, timeout=None):
        self.requests += 1
        query = urllib.parse.parse_qs(urllib.parse.urlparse(request.full_url).query)
        page = int(query.get("cursor", ["p0"])[0][1:])
        if self.rate_limit and self.requests % 2 == 1:
            headers = email.message.Message()
            headers["Retry-After"] = "2"
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", headers, io.BytesIO(b""))
        if page == self.fail_page and self.fail_times:
            self.fail_times -= 1
            raise urllib.error.HTTPError(request.full_url, 500, "Server Error", email.message.Message(),
                                         io.BytesIO(b""))
        self.pages_served.append(page)
        self.untils.append(urllib.parse.unquote(urllib.parse.urlparse(request.full_url).query))
        cursor = f"p{page + 1}" if page + 1 < PAGES else None
        body = {"data": [_observation(page, i) for i in range(PER_PAGE)], "meta": {"cursor": cursor}}
        return _Response(json.dumps(body).encode())


def _pull(output, server, **overrides):
    waits: list[float] = []
    kwargs = dict(
        base_url="https://cloud.langfuse.com", public_key="pk", secret_key="sk", count=10_000,
        since=None, until="2026-08-07T00:00:00Z", trace_names=[], tags=[], environment=None,
        route=None, output_path=str(output), sleep=waits.append,
    )
    kwargs.update(overrides)
    with patch("metergraphrelay.providers.langfuse.urllib.request.urlopen", side_effect=server):
        result = pull_langfuse(**kwargs)
    return result, waits


def _ids(output) -> list[str]:
    return [json.loads(line)["request_id"] for line in output.read_text().splitlines()]


EXPECTED = [f"obs-{p}-{i}" for p in range(PAGES) for i in range(PER_PAGE)]


def test_a_rate_limited_pull_completes_with_every_row_once(tmp_path):
    output = tmp_path / "rows.jsonl"
    server = FakeLangfuse()
    (imported, skipped), waits = _pull(output, server)
    assert (imported, skipped) == (PAGES * PER_PAGE, 0)
    assert _ids(output) == EXPECTED
    assert len(waits) == PAGES and all(2.0 <= w <= 2.2 for w in waits)  # Retry-After honoured


def test_a_failed_pull_resumes_from_its_last_completed_page(tmp_path):
    output = tmp_path / "rows.jsonl"
    first = FakeLangfuse(fail_page=3, fail_times=1)
    with pytest.raises(LangfuseAPIError, match="HTTP 500"):
        _pull(output, first, resume=True)
    assert not output.exists()
    assert len((tmp_path / "rows.jsonl.partial").read_text().splitlines()) == 3 * PER_PAGE
    assert json.loads((tmp_path / "rows.jsonl.resume.json").read_text())["cursor"] == "p3"

    second = FakeLangfuse()
    (imported, _), _ = _pull(output, second, resume=True)
    assert second.pages_served == [3, 4]  # pages 0-2 are not fetched again
    assert imported == PAGES * PER_PAGE
    assert _ids(output) == EXPECTED
    assert not (tmp_path / "rows.jsonl.partial").exists()
    assert not (tmp_path / "rows.jsonl.resume.json").exists()


def test_rows_written_after_the_last_saved_page_are_dropped_on_resume(tmp_path):
    output = tmp_path / "rows.jsonl"
    with pytest.raises(LangfuseAPIError):
        _pull(output, FakeLangfuse(fail_page=2, fail_times=1), resume=True)
    partial = tmp_path / "rows.jsonl.partial"
    # A crash mid-page left half a page behind the checkpoint.
    with partial.open("a") as handle:
        handle.write(json.dumps({"request_id": "half-written"}) + "\n")
    _pull(output, FakeLangfuse(), resume=True)
    assert _ids(output) == EXPECTED


def test_a_checkpoint_for_another_query_is_ignored(tmp_path, capsys):
    output = tmp_path / "rows.jsonl"
    with pytest.raises(LangfuseAPIError):
        _pull(output, FakeLangfuse(fail_page=2, fail_times=1), resume=True)
    server = FakeLangfuse()
    _pull(output, server, resume=True, route="another-route")
    assert server.pages_served == list(range(PAGES))
    assert "belongs to a different query" in capsys.readouterr().err
    assert len(_ids(output)) == PAGES * PER_PAGE


def test_without_resume_a_failure_leaves_nothing_behind(tmp_path):
    output = tmp_path / "rows.jsonl"
    with pytest.raises(LangfuseAPIError):
        _pull(output, FakeLangfuse(fail_page=2, fail_times=1))
    assert list(tmp_path.iterdir()) == []


def test_the_cli_resumes_with_the_until_it_started_with(tmp_path, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text("LANGFUSE_PUBLIC_KEY=pk-1\nLANGFUSE_SECRET_KEY=sk-1\n")
    output = tmp_path / "out.jsonl"
    args = ["pull", "langfuse", "--env-file", str(env_file), "--output", str(output), "-n", "10000"]
    first = FakeLangfuse(fail_page=3, fail_times=1, rate_limit=False)
    with patch("metergraphrelay.providers.langfuse.urllib.request.urlopen", side_effect=first):
        assert main(args) == 1
    assert "run the same command again to resume" in capsys.readouterr().err
    started_until = json.loads((tmp_path / "out.jsonl.resume.json").read_text())["until"]

    second = FakeLangfuse(rate_limit=False)
    with patch("metergraphrelay.providers.langfuse.urllib.request.urlopen", side_effect=second):
        assert main(args) == 0
    assert second.untils and all(started_until in q for q in second.untils)
    assert second.pages_served == [3, 4]
    assert len(output.read_text().splitlines()) == PAGES * PER_PAGE


def test_the_cli_no_resume_starts_over(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("LANGFUSE_PUBLIC_KEY=pk-1\nLANGFUSE_SECRET_KEY=sk-1\n")
    output = tmp_path / "out.jsonl"
    args = ["pull", "langfuse", "--env-file", str(env_file), "--output", str(output), "-n", "10000"]
    with patch("metergraphrelay.providers.langfuse.urllib.request.urlopen",
               side_effect=FakeLangfuse(fail_page=3, fail_times=1, rate_limit=False)):
        assert main(args + ["--no-resume"]) == 1
    assert not (tmp_path / "out.jsonl.resume.json").exists()


def test_checkpoint_files_are_private_and_never_followed_through_a_symlink(tmp_path):
    import os
    import stat

    output = tmp_path / "rows.jsonl"
    with pytest.raises(LangfuseAPIError):
        _pull(output, FakeLangfuse(fail_page=2, fail_times=1), resume=True)
    for name in ("rows.jsonl.partial", "rows.jsonl.resume.json"):
        assert stat.S_IMODE(os.stat(tmp_path / name).st_mode) == 0o600

    # A symlinked checkpoint is not trusted: the pull starts over.
    target = tmp_path / "elsewhere.json"
    (tmp_path / "rows.jsonl.resume.json").rename(target)
    (tmp_path / "rows.jsonl.resume.json").symlink_to(target)
    server = FakeLangfuse()
    _pull(output, server, resume=True)
    assert server.pages_served == list(range(PAGES))
    assert _ids(output) == EXPECTED


def test_a_checkpoint_for_another_query_does_not_lend_its_until(tmp_path):
    output = tmp_path / "rows.jsonl"
    with pytest.raises(LangfuseAPIError):
        _pull(output, FakeLangfuse(fail_page=2, fail_times=1), resume=True, until=None)
    stale_until = json.loads((tmp_path / "rows.jsonl.resume.json").read_text())["until"]
    server = FakeLangfuse()
    _pull(output, server, resume=True, until=None, route="another-route")
    assert server.pages_served == list(range(PAGES))
    assert not any(stale_until in q for q in server.untils)


def test_an_explicit_until_that_differs_starts_over(tmp_path):
    output = tmp_path / "rows.jsonl"
    with pytest.raises(LangfuseAPIError):
        _pull(output, FakeLangfuse(fail_page=2, fail_times=1), resume=True)
    server = FakeLangfuse()
    _pull(output, server, resume=True, until="2026-08-08T00:00:00Z")
    assert server.pages_served == list(range(PAGES))


def test_no_resume_clears_an_abandoned_checkpoint(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("LANGFUSE_PUBLIC_KEY=pk-1\nLANGFUSE_SECRET_KEY=sk-1\n")
    output = tmp_path / "out.jsonl"
    args = ["pull", "langfuse", "--env-file", str(env_file), "--output", str(output), "-n", "10000"]
    with patch("metergraphrelay.providers.langfuse.urllib.request.urlopen",
               side_effect=FakeLangfuse(fail_page=3, fail_times=1, rate_limit=False)):
        assert main(args) == 1
    assert (tmp_path / "out.jsonl.resume.json").exists()
    with patch("metergraphrelay.providers.langfuse.urllib.request.urlopen",
               side_effect=FakeLangfuse(rate_limit=False)):
        assert main(args + ["--no-resume"]) == 0
    assert not (tmp_path / "out.jsonl.resume.json").exists()
    assert not (tmp_path / "out.jsonl.partial").exists()
    # A later default run starts fresh, not from the abandoned cursor.
    server = FakeLangfuse(rate_limit=False)
    with patch("metergraphrelay.providers.langfuse.urllib.request.urlopen", side_effect=server):
        assert main(args) == 0
    assert server.pages_served == list(range(PAGES))


def test_a_long_wait_is_slept_in_steps_that_renew_progress(tmp_path):
    sleeps: list[float] = []
    ticks: list[int] = []
    server = FakeLangfuse()
    headers_after = "700"

    def limited(request, timeout=None):
        if not sleeps:
            headers = email.message.Message()
            headers["Retry-After"] = headers_after
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many", headers, io.BytesIO(b""))
        server.rate_limit = False
        return server(request, timeout)

    with patch("metergraphrelay.providers.langfuse.urllib.request.urlopen", side_effect=limited), patch(
        "metergraphrelay.providers.langfuse.random.random", return_value=0.0
    ):
        pull_langfuse(
            base_url="https://cloud.langfuse.com", public_key="pk", secret_key="sk", count=10_000,
            since=None, until="2026-08-07T00:00:00Z", trace_names=[], tags=[], environment=None,
            route=None, output_path=str(tmp_path / "o.jsonl"), sleep=sleeps.append,
            on_progress=lambda: ticks.append(len(sleeps)),
        )
    assert sum(sleeps) == 700.0 and max(sleeps) <= 60.0
    # A progress tick (lease renewal) after every step of the wait.
    assert [t for t in ticks if t <= len(sleeps)][: len(sleeps)] == list(range(1, len(sleeps) + 1))


def test_generator_selectors_reach_both_the_checkpoint_key_and_the_request(tmp_path):
    output = tmp_path / "rows.jsonl"
    server = FakeLangfuse(rate_limit=False)
    _pull(output, server, resume=True,
          metadata=(pair for pair in [("feature", "triage")]),
          observation_types=(t for t in ["GENERATION", "EMBEDDING"]))
    assert server.untils and all("triage" in q for q in server.untils)
    assert _ids(output) == EXPECTED


def test_a_second_pull_of_the_same_output_is_refused_while_one_runs(tmp_path):
    from metergraphrelay.providers import langfuse

    output = tmp_path / "rows.jsonl"
    holder = langfuse._ResumeCheckpoint(str(output), key="k")
    holder.lock()
    try:
        server = FakeLangfuse(rate_limit=False)
        with pytest.raises(LangfuseAPIError, match="another pull is writing"):
            _pull(output, server, resume=True)
        assert server.requests == 0 and not output.exists()
    finally:
        holder.unlock()
    _pull(output, FakeLangfuse(rate_limit=False), resume=True)
    assert _ids(output) == EXPECTED
    assert sorted(p.name for p in tmp_path.iterdir()) == ["rows.jsonl"]
