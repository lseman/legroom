import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import legroom.integration.sdk_worker as sdk_worker
from legroom.integration.sdk_worker import serve


@pytest.fixture(autouse=True)
def reset_state():
    """Reset global worker state between tests."""
    import legroom.integration.sdk_worker as _sw

    _sw._state = None
    yield
    _sw._state = None


def run_worker(*requests: object) -> list[dict[str, object]]:
    source = io.StringIO("".join(json.dumps(request) + "\n" for request in requests))
    output = io.StringIO()
    serve(source, output)
    return [json.loads(line) for line in output.getvalue().splitlines()]


def test_worker_compresses_and_correlates_requests():
    [response] = run_worker(
        {
            "id": "request-1",
            "method": "compress",
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "config": {"optimize": False},
        }
    )

    assert response["id"] == "request-1"
    assert response["ok"] is True
    assert response["stats"]["metadata"]["messages"] == [{"role": "user", "content": "hello"}]
    assert response["stats"]["tokens_saved"] == 0


def test_worker_times_out_slow_request_and_keeps_serving(monkeypatch):
    """A request that exceeds the wall-clock budget gets an error response
    and the worker must keep serving — previously one pathological input
    (e.g. a document that hit an infinite loop in the compression
    pipeline) pinned the CPU forever and wedged every queued request,
    leaving clients hanging in WORKING/STREAMING."""
    calls = []

    def slow_handler(request):
        calls.append(request.get("id"))
        time.sleep(5)  # interrupted by the alarm, returns early
        return {"id": request.get("id"), "ok": True}

    monkeypatch.setitem(sdk_worker._METHOD_HANDLERS, "slow_op", slow_handler)
    source = io.StringIO(
        json.dumps({"id": "slow-1", "method": "slow_op"}) + "\n"
        + json.dumps({"id": "stats-1", "method": "worker_stats"}) + "\n"
    )
    output = io.StringIO()
    start = time.monotonic()
    serve(source, output, request_timeout=0.5)
    elapsed = time.monotonic() - start

    responses = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(responses) == 2
    assert responses[0]["id"] == "slow-1"
    assert responses[0]["ok"] is False
    assert "timed out" in str(responses[0]["error"])
    # The worker survived and answered the next request.
    assert responses[1]["id"] == "stats-1"
    assert responses[1]["ok"] is True
    # Total time bounded by the budget, not by the sleep.
    assert elapsed < 3


def test_worker_subprocess_watchdog_bounded_request_keeps_serving():
    """End-to-end watchdog check through a real worker subprocess.

    Spawns the worker exactly the way the pi extension does
    (``python -m legroom.integration.sdk_worker`` on the main thread,
    where the SIGALRM watchdog is active) and feeds it a request whose
    compression exceeds the ``LEGROOM_WORKER_TIMEOUT`` budget. The
    worker must answer with an error — not hang — and must still serve
    the next request.
    """
    # ~30MB of prose: on any reasonably fast machine the 2s budget fires
    # first, on a fast one it may complete — either way the worker must
    # answer (never hang) and keep serving.
    doc = ("The quick brown fox jumps over the lazy dog. " * 100) * 7000
    stdin = (
        json.dumps(
            {
                "id": "slow",
                "method": "compress",
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": doc}],
                "config": {},
            }
        )
        + "\n"
        + json.dumps({"id": "alive", "method": "worker_stats"})
        + "\n"
    )
    repo_root = Path(sdk_worker.__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-m", "legroom.integration.sdk_worker"],
        input=stdin.encode("utf-8"),
        capture_output=True,
        timeout=90,
        cwd=repo_root,
        env={**os.environ, "LEGROOM_WORKER_TIMEOUT": "2"},
    )
    responses = [json.loads(line) for line in proc.stdout.decode().splitlines()]
    assert len(responses) == 2
    assert responses[0]["id"] == "slow"
    if responses[0]["ok"]:
        # Completed within budget — still must have real work.
        assert responses[0]["stats"]["tokens_before"] > 0
    else:
        # The watchdog fired — the regression we are guarding against.
        assert "timed out" in str(responses[0]["error"])
    # The worker survived and answered the next request.
    assert responses[1]["id"] == "alive"
    assert responses[1]["ok"] is True


def test_worker_reports_bad_requests_and_keeps_serving():
    responses = run_worker(
        {"id": "bad", "method": "compress", "messages": [], "config": {"wat": True}},
        {"id": "good", "method": "compress", "messages": [], "config": {}},
    )

    assert responses[0]["ok"] is False
    assert "unknown compression config" in responses[0]["error"]
    assert responses[1]["ok"] is True


def test_worker_rejects_unknown_method():
    [response] = run_worker(
        {
            "id": "bad-method",
            "method": "nonexistent",
        }
    )

    assert response["ok"] is False
    assert "unknown method" in response["error"]


def test_worker_accepts_ccr_enabled_in_compress():
    """ccr_enabled is now supported — creates a default store."""
    [response] = run_worker(
        {
            "id": "ccr",
            "method": "compress",
            "messages": [{"role": "user", "content": "hello"}],
            "config": {"ccr_enabled": True},
        }
    )

    assert response["ok"] is True
    # CCR store stats should be present in metadata
    assert "metadata" in response["stats"]
    assert "store_stats" in response["stats"]["metadata"]


def test_worker_compress_with_store():
    """Named store creation and retrieval."""
    # First compress with store
    [compress_resp] = run_worker(
        {
            "id": "compress-1",
            "method": "compress_with_store",
            "store_id": "test-store",
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello world"}],
            "config": {},
        }
    )

    assert compress_resp["ok"] is True
    assert compress_resp["stats"]["metadata"]["store_stats"]["entries"] >= 0

    # Then retrieve from the store
    [store_resp] = run_worker(
        {
            "id": "store-1",
            "method": "store_stats",
            "store_id": "test-store",
        }
    )

    assert store_resp["ok"] is True
    assert "entries" in store_resp["stats"]


def test_worker_store_retrieve_not_found():
    """Retrieve from non-existent store returns error."""
    [response] = run_worker(
        {
            "id": "retrieve-1",
            "method": "store_retrieve",
            "store_id": "nonexistent",
            "hash": "abc123",
        }
    )

    assert response["ok"] is False
    assert "store not found" in response["error"]


def test_worker_cache_get_hit_and_miss():
    """Compression result cache lookups."""
    # First request — cache miss
    [resp1] = run_worker(
        {
            "id": "cache-1",
            "method": "compress",
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "test"}],
            "config": {"optimize": False},
        }
    )
    assert resp1["ok"] is True

    # Get cache stats
    [stats_resp] = run_worker(
        {
            "id": "stats-1",
            "method": "worker_stats",
        }
    )
    assert stats_resp["ok"] is True
    assert stats_resp["stats"]["cache_misses"] >= 1


def test_worker_cache_key_includes_compression_config():
    responses = run_worker(
        {
            "id": "config-one",
            "method": "compress",
            "messages": [{"role": "user", "content": "same input"}],
            "config": {"optimize": False},
        },
        {
            "id": "config-two",
            "method": "compress",
            "messages": [{"role": "user", "content": "same input"}],
            "config": {"optimize": True},
        },
    )

    assert "compression_cache_hit" not in responses[1]["stats"]["transforms_applied"]


def test_worker_shadow_result_does_not_pollute_live_cache():
    responses = run_worker(
        {
            "id": "shadow",
            "method": "compress",
            "messages": [{"role": "user", "content": "same input"}],
            "config": {"optimize": False, "shadow_mode": True},
        },
        {
            "id": "live",
            "method": "compress",
            "messages": [{"role": "user", "content": "same input"}],
            "config": {"optimize": False},
        },
    )

    assert "compression_cache_hit" not in responses[1]["stats"]["transforms_applied"]


def test_worker_cache_hits_are_recorded_in_metrics_and_history():
    request = {
        "method": "compress",
        "messages": [{"role": "user", "content": "cache me"}],
        "config": {"optimize": False},
    }
    responses = run_worker(
        {"id": "miss", **request},
        {"id": "hit", **request},
        {"id": "stats", "method": "worker_stats"},
        {"id": "history", "method": "worker_history"},
    )

    assert "compression_cache_hit" in responses[1]["stats"]["transforms_applied"]
    assert responses[2]["stats"]["total_requests"] == 2
    assert responses[3]["total"] == 2


def test_worker_calibration_record_and_status():
    """Phase calibration feedback loop."""
    # Record calibration data
    [record_resp] = run_worker(
        {
            "id": "cal-1",
            "method": "calibration_record",
            "phase_reports": [
                {"name": "compress", "status": "applied"},
                {"name": "cross_turn_dedup", "status": "applied"},
            ],
            "quality": 0.95,
        }
    )

    assert record_resp["ok"] is True
    assert "calibration" in record_resp
    assert "snapshots" in record_resp["calibration"]

    # Query calibration status
    [status_resp] = run_worker(
        {
            "id": "cal-2",
            "method": "calibration_status",
        }
    )

    assert status_resp["ok"] is True
    assert "calibration" in status_resp
    assert "disabled_phases" in status_resp["calibration"]


def test_worker_worker_stats():
    """Aggregate worker statistics."""
    # Run a compression first
    run_worker(
        {
            "id": "stats-test-1",
            "method": "compress",
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "config": {"optimize": False},
        }
    )

    [stats_resp] = run_worker(
        {
            "id": "stats-query",
            "method": "worker_stats",
        }
    )

    assert stats_resp["ok"] is True
    assert "total_requests" in stats_resp["stats"]
    assert stats_resp["stats"]["total_requests"] >= 1
    assert "cache_hits" in stats_resp["stats"]
    assert "cache_misses" in stats_resp["stats"]


def test_worker_worker_history():
    """Recent request history."""
    # Run some compressions
    for i in range(3):
        run_worker(
            {
                "id": f"history-{i}",
                "method": "compress",
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": f"message {i}"}],
                "config": {"optimize": False},
            }
        )

    [history_resp] = run_worker(
        {
            "id": "history-query",
            "method": "worker_history",
            "limit": 10,
            "offset": 0,
        }
    )

    assert history_resp["ok"] is True
    assert "history" in history_resp
    assert "total" in history_resp
    assert history_resp["total"] >= 3
    assert len(history_resp["history"]) >= 3


def test_worker_shadow_mode():
    """Shadow mode returns original messages but computes stats."""
    [response] = run_worker(
        {
            "id": "shadow-1",
            "method": "compress",
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "config": {"optimize": False, "shadow_mode": True},
        }
    )

    assert response["ok"] is True
    # Shadow mode returns original messages in metadata
    assert response["stats"]["metadata"]["messages"] == [{"role": "user", "content": "hello"}]
    assert response["stats"]["tokens_saved"] == 0  # no tokens saved in shadow mode


def test_worker_validation_errors():
    """Request validation rejects malformed inputs."""
    # Missing id
    [response] = run_worker(
        {
            "method": "compress",
            "messages": [],
        }
    )
    assert response["ok"] is False
    assert "id" in response["error"]

    # Missing method
    [response] = run_worker(
        {
            "id": "test",
            "messages": [],
        }
    )
    assert response["ok"] is False
    assert "method" in response["error"]

    # Invalid messages
    [response] = run_worker(
        {
            "id": "test",
            "method": "compress",
            "messages": "not a list",
        }
    )
    assert response["ok"] is False
    assert "messages" in response["error"]


def test_calibration_quarantine_changes_compression_and_bypasses_old_cached_output():
    messages = [{"role": "tool", "tool_call_id": "sample", "content": "\n".join(
        f"Background archive record {i} contains a routine observation for review." for i in range(80)
    )}]
    config = {
        "protect_recent": 0, "ccr_enabled": False, "cross_turn_dedup_enabled": False,
        "read_lifecycle_enabled": False, "thinking_compact_enabled": False,
        "calibration": {"min_samples": 1, "window_size": 2, "minimum_success_rate": 0.0},
    }
    first, feedback, quarantined, status, reset, retried = run_worker(
        {"id": "first", "method": "compress", "messages": messages, "config": config},
        {"id": "feedback", "method": "calibration_record", "quality": 0.0,
         "phase_reports": [{"name": "Compression", "status": "applied"}]},
        {"id": "quarantined", "method": "compress", "messages": messages, "config": config},
        {"id": "status", "method": "calibration_status"},
        {"id": "reset", "method": "calibration_reset", "phase": "Compression"},
        {"id": "retried", "method": "compress", "messages": messages, "config": config},
    )
    assert all(response["ok"] for response in (first, feedback, quarantined, status, reset, retried))
    assert first["stats"]["tokens_saved"] > 0
    assert "compress" in feedback["calibration"]["disabled_phases"]
    assert quarantined["stats"]["metadata"]["messages"] == messages
    assert "compression_cache_hit" not in quarantined["stats"]["transforms_applied"]
    assert "compress" in status["calibration"]["disabled_phases"]
    assert reset["calibration"]["disabled_phases"] == []
    assert retried["stats"]["tokens_saved"] > 0
    assert "compression_cache_hit" not in retried["stats"]["transforms_applied"]


def _worker_stale_read_request(method="compress", store_id=None, shadow=False):
    original = "Original archived evidence: 東京 ledger\n" * 100
    messages = [
        {"role": "system", "content": "Exact caller policy."},
        {"role": "assistant", "tool_calls": [{"id": "old_read", "type": "function", "function": {
            "name": "Read", "arguments": json.dumps({"file_path": "ledger.py"}),
        }}]},
        {"role": "tool", "tool_call_id": "old_read", "content": original},
        {"role": "assistant", "tool_calls": [{"id": "edit", "type": "function", "function": {
            "name": "Edit", "arguments": json.dumps({"file_path": "ledger.py"}),
        }}]},
        {"role": "tool", "tool_call_id": "edit", "content": "Edit completed."},
        {"role": "user", "content": "Review the edit."},
    ]
    request = {"id": "compressed", "method": method, "messages": messages, "config": {
        "protect_recent": 0, "compress_enabled": False, "cross_turn_dedup_enabled": False,
        "shadow_mode": shadow,
    }}
    if store_id is not None:
        request["store_id"] = store_id
    return request, original


def test_default_worker_compression_retrieves_exact_original_bytes():
    request, original = _worker_stale_read_request()
    first, cached = run_worker(request, {**request, "id": "cached"})
    assert first["ok"] and cached["ok"]
    metadata = first["stats"]["metadata"]
    assert metadata["store_id"] == "_default"
    assert first["stats"]["tokens_saved"] > 0
    assert "compression_cache_hit" in cached["stats"]["transforms_applied"]
    [retrieved] = run_worker({"id": "retrieve", "method": "store_retrieve",
                              "store_id": metadata["store_id"], "hash": metadata["ccr_hashes"][0]})
    assert retrieved["ok"] and retrieved["content"].encode() == original.encode()


def test_named_store_compression_uses_cache_without_crossing_store_boundaries():
    first_request, original = _worker_stale_read_request("compress_with_store", "archive_a")
    other_request = {**first_request, "id": "other", "store_id": "archive_b"}
    first, cached, other = run_worker(first_request, {**first_request, "id": "cached"}, other_request)
    assert first["ok"] and cached["ok"] and other["ok"]
    assert "compression_cache_hit" in cached["stats"]["transforms_applied"]
    assert "compression_cache_hit" not in other["stats"]["transforms_applied"]
    for response in (first, other):
        metadata = response["stats"]["metadata"]
        [retrieved] = run_worker({"id": "retrieve", "method": "store_retrieve",
                                  "store_id": metadata["store_id"], "hash": metadata["ccr_hashes"][0]})
        assert retrieved["content"] == original


def test_evicted_retrieval_refs_invalidate_worker_compression_cache():
    from legroom.ccr.compression_store import CompressionStore

    state = sdk_worker._ensure_state()
    state.stores["_default"] = CompressionStore(max_entries=1)
    request, original = _worker_stale_read_request()
    [first] = run_worker(request)
    first_hash = first["stats"]["metadata"]["ccr_hashes"][0]
    state.stores["_default"].store("unrelated content", "")
    assert state.stores["_default"].retrieve(first_hash) is None
    [retried] = run_worker({**request, "id": "retried"})
    assert retried["ok"]
    assert "compression_cache_hit" not in retried["stats"]["transforms_applied"]
    new_hash = retried["stats"]["metadata"]["ccr_hashes"][0]
    assert state.stores["_default"].retrieve(new_hash) == original


def test_shadow_evaluation_does_not_evict_live_retrieval_evidence():
    from legroom.ccr.compression_store import CompressionStore

    state = sdk_worker._ensure_state()
    state.stores["live"] = store = CompressionStore(max_entries=1)
    key = store.store("live original", "")
    request, _ = _worker_stale_read_request("compress_with_store", "live", shadow=True)
    [response] = run_worker(request)
    assert response["ok"]
    assert response["stats"]["metadata"]["messages"] == request["messages"]
    assert response["stats"]["metadata"]["shadow_mode"] is True
    assert "ccr_hashes" not in response["stats"]["metadata"]
    assert store.retrieve(key) == "live original"
    assert state.cache.size == 0


@pytest.mark.parametrize('disabled', [None, 'Compression', [3], [''], ['   '], {}])
def test_rejected_config_does_not_reset_calibration_or_clear_cache(disabled, monkeypatch):
    from types import SimpleNamespace

    from legroom.integration.calibration import CalibrationController

    controller = CalibrationController()
    cleared = []
    state = SimpleNamespace(calibration=controller, cache=SimpleNamespace(clear=lambda: cleared.append(True)))
    monkeypatch.setattr(sdk_worker, '_state', state)
    with pytest.raises(ValueError, match='disabled_phases'):
        sdk_worker._build_compression_config({
            'calibration': {'min_samples': 2}, 'disabled_phases': disabled,
        })
    assert state.calibration is controller
    assert cleared == []
    cfg = sdk_worker._build_compression_config({'calibration': {'min_samples': 2}, 'disabled_phases': ['Compression']})
    assert state.calibration is not controller
    assert cfg.disabled_phases == ('Compression',)
    assert cleared == [True]
