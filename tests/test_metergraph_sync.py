# tests/test_metergraph_sync.py
import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from metergraphrelay.metergraph_sync import (
    AcquireResult,
    LeaseLostError,
    MeterGraphSyncClient,
    MeterGraphSyncError,
)

BASE = "https://mg.example.com"


def _resp(status, body: bytes = b""):
    r = MagicMock()
    r.status = status
    r.read.return_value = body
    r.__enter__.return_value = r
    r.__exit__.return_value = False
    return r


def _http_error(code, body: bytes = b"{}"):
    return urllib.error.HTTPError(
        url=f"{BASE}/x", code=code, msg="err", hdrs=None, fp=MagicMock(read=lambda: body)
    )


def _client():
    return MeterGraphSyncClient(BASE, "tok-123")


def test_acquire_201_returns_acquired_lease_and_sends_bearer_and_body():
    body = json.dumps(
        {
            "lease_id": "lease-1",
            "checkpoint_version": 7,
            "window_start": "2026-08-19T00:00:00+00:00",
            "window_end": "2026-08-19T01:00:00+00:00",
            "lease_expires_at": "2026-08-19T00:15:00+00:00",
        }
    ).encode()
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(201, body)
        result = _client().acquire(
            source="portkey",
            source_scope="ws-acme",
            initial_since="2026-08-01T00:00:00+00:00",
            max_window_seconds=3600,
        )

    request = mock.call_args.args[0]
    assert request.full_url == f"{BASE}/v1/import-sync/acquire"
    assert request.get_header("Authorization") == "Bearer tok-123"
    assert request.method == "POST"
    sent = json.loads(request.data)
    assert sent == {
        "source": "portkey",
        "source_scope": "ws-acme",
        "initial_since": "2026-08-01T00:00:00+00:00",
        "max_window_seconds": 3600,
    }
    assert result.status == "acquired"
    assert result.lease.lease_id == "lease-1"
    assert result.lease.window_start == "2026-08-19T00:00:00+00:00"
    assert result.lease.window_end == "2026-08-19T01:00:00+00:00"
    assert result.lease.lease_expires_at == "2026-08-19T00:15:00+00:00"


def test_acquire_omits_optional_fields_when_not_given():
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(200, b"{}")
        _client().acquire(source="portkey", source_scope="ws-acme")
    sent = json.loads(mock.call_args.args[0].data)
    assert sent == {"source": "portkey", "source_scope": "ws-acme"}


def test_acquire_200_returns_caught_up():
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(200, b"{}")
        result = _client().acquire(source="portkey", source_scope="ws-acme")
    assert result == AcquireResult(status="caught_up")


def test_acquire_409_returns_busy_with_retry_at():
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.side_effect = _http_error(409, json.dumps({"retry_at": "2026-08-19T00:20:00+00:00"}).encode())
        result = _client().acquire(source="portkey", source_scope="ws-acme")
    assert result.status == "busy"
    assert result.retry_at == "2026-08-19T00:20:00+00:00"


def test_acquire_unexpected_status_raises_sync_error():
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.side_effect = _http_error(500, b"{}")
        with pytest.raises(MeterGraphSyncError, match="500"):
            _client().acquire(source="portkey", source_scope="ws-acme")


@pytest.mark.parametrize("status", [202, 203, 204])
def test_acquire_unexpected_2xx_status_raises_sync_error(status):
    # Only 201 (acquired) and 200 (caught_up) are valid; any other returned
    # status must be surfaced, never silently treated as caught_up.
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(status, b"{}")
        with pytest.raises(MeterGraphSyncError, match=str(status)):
            _client().acquire(source="portkey", source_scope="ws-acme")


@pytest.mark.parametrize("field", ["lease_id", "window_start", "window_end", "lease_expires_at"])
@pytest.mark.parametrize("bad", ["", "   ", None, 7])
def test_acquire_201_rejects_blank_or_nonstring_required_field(field, bad):
    payload = {
        "lease_id": "lease-1",
        "checkpoint_version": 7,
        "window_start": "2026-08-19T00:00:00+00:00",
        "window_end": "2026-08-19T01:00:00+00:00",
        "lease_expires_at": "2026-08-19T00:15:00+00:00",
    }
    payload[field] = bad
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(201, json.dumps(payload).encode())
        with pytest.raises(MeterGraphSyncError, match=field):
            _client().acquire(source="portkey", source_scope="ws-acme")


def test_acquire_201_allows_opaque_checkpoint_version():
    # checkpoint_version is opaque/echoed-only: a null value is acceptable.
    payload = {
        "lease_id": "lease-1",
        "checkpoint_version": None,
        "window_start": "2026-08-19T00:00:00+00:00",
        "window_end": "2026-08-19T01:00:00+00:00",
        "lease_expires_at": "2026-08-19T00:15:00+00:00",
    }
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(201, json.dumps(payload).encode())
        result = _client().acquire(source="portkey", source_scope="ws-acme")
    assert result.status == "acquired"
    assert result.lease.checkpoint_version is None


def test_renew_posts_to_lease_path_and_returns_new_expiry():
    body = json.dumps({"lease_expires_at": "2026-08-19T00:30:00+00:00"}).encode()
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(200, body)
        expires = _client().renew("lease-1")
    request = mock.call_args.args[0]
    assert request.full_url == f"{BASE}/v1/import-sync/leases/lease-1/renew"
    assert request.method == "POST"
    assert expires == "2026-08-19T00:30:00+00:00"


@pytest.mark.parametrize("body", [b"{}", b'{"lease_expires_at": null}', b'{"lease_expires_at": ""}', b'{"lease_expires_at": "   "}', b'{"lease_expires_at": 123}'])
def test_renew_rejects_missing_blank_or_nonstring_expiry(body):
    # A successful renew must yield a usable nonempty expiry string; anything
    # else is a broken contract and must raise, never return ''.
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(200, body)
        with pytest.raises(MeterGraphSyncError, match="lease_expires_at"):
            _client().renew("lease-1")


def test_renew_404_raises_lease_lost():
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.side_effect = _http_error(404, b"{}")
        with pytest.raises(LeaseLostError):
            _client().renew("lease-1")


def test_complete_posts_to_complete_path():
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(200, b"{}")
        _client().complete("lease-1")
    request = mock.call_args.args[0]
    assert request.full_url == f"{BASE}/v1/import-sync/leases/lease-1/complete"
    assert request.method == "POST"


def test_abandon_issues_delete_to_lease_path():
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(200, b"{}")
        _client().abandon("lease-1")
    request = mock.call_args.args[0]
    assert request.full_url == f"{BASE}/v1/import-sync/leases/lease-1"
    assert request.method == "DELETE"


def test_abandon_swallows_lease_lost_as_noop():
    # Abandoning an already-expired/absent lease is not an error worth failing on.
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.side_effect = _http_error(404, b"{}")
        _client().abandon("lease-1")  # must not raise


def test_get_state_builds_query_and_returns_payload():
    body = json.dumps({"source": "portkey", "checkpoint_version": 7}).encode()
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(200, body)
        state = _client().get_state(source="portkey", source_scope="ws-acme")
    request = mock.call_args.args[0]
    assert request.full_url == f"{BASE}/v1/import-sync/state?source=portkey&source_scope=ws-acme"
    assert request.method == "GET"
    assert state["checkpoint_version"] == 7


def test_network_error_raises_sync_error():
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.side_effect = urllib.error.URLError("connection refused")
        with pytest.raises(MeterGraphSyncError, match="connection refused"):
            _client().acquire(source="portkey", source_scope="ws-acme")


# --- deletion check ----------------------------------------------------------

from metergraphrelay.metergraph_sync import (  # noqa: E402
    DeletionCheckUnsupported,
    StaleDeletionSlice,
)


def test_deletions_next_posts_scope_project_and_force():
    body = json.dumps({
        "status": "check", "detail": None, "cursor": None,
        "calls": [{"id": 3, "observation_id": "obs-3"}], "last": True,
    }).encode()
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(200, body)
        result = _client().deletions_next(
            source="langfuse", source_scope="proj", project_id="p1", force=True
        )
    request = mock.call_args.args[0]
    assert request.full_url == f"{BASE}/v1/import-sync/deletions/next"
    assert json.loads(request.data) == {
        "source": "langfuse", "source_scope": "proj", "project_id": "p1", "force": True,
    }
    assert result["calls"] == [{"id": 3, "observation_id": "obs-3"}]


def test_deletions_next_rejects_malformed_calls():
    body = json.dumps({"status": "check", "calls": [{"id": "3"}]}).encode()
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.return_value = _resp(200, body)
        with pytest.raises(MeterGraphSyncError, match="malformed"):
            _client().deletions_next(source="langfuse", source_scope="p", project_id=None, force=False)


def test_deletion_routes_map_404_409_and_other_errors():
    client = _client()
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.side_effect = _http_error(404)
        with pytest.raises(DeletionCheckUnsupported):
            client.deletions_next(source="langfuse", source_scope="p", project_id=None, force=False)
        mock.side_effect = _http_error(409, b'{"detail": "cursor moved"}')
        with pytest.raises(StaleDeletionSlice, match="cursor moved"):
            client.deletions_apply(source="langfuse", source_scope="p", cursor=None,
                                   checked_call_ids=[], missing_call_ids=[])
        mock.side_effect = _http_error(422, b'{"detail": "bad ids"}')
        with pytest.raises(MeterGraphSyncError, match="bad ids"):
            client.deletions_apply(source="langfuse", source_scope="p", cursor=None,
                                   checked_call_ids=[], missing_call_ids=[1])


def test_a_non_json_404_from_a_proxy_still_reads_as_unsupported():
    with patch("metergraphrelay.metergraph_sync.urllib.request.urlopen") as mock:
        mock.side_effect = _http_error(404, b"<html>Not Found</html>")
        with pytest.raises(DeletionCheckUnsupported):
            _client().deletions_next(source="langfuse", source_scope="p", project_id=None, force=False)
        mock.side_effect = _http_error(502, b"<html>Bad Gateway</html>")
        with pytest.raises(MeterGraphSyncError, match="HTTP 502"):
            _client().deletions_next(source="langfuse", source_scope="p", project_id=None, force=False)
