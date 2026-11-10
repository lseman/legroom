"""Compression slots cover workers after caller timeout or cancellation."""

import asyncio
import threading

import pytest

from legroom.proxy.proxy_server import LegroomProxy
from legroom.runtime.config import CompressConfig, CompressResult


class _GatedCompressor:
    def __init__(self, *, fail=False):
        self.loop = asyncio.get_running_loop()
        self.started = asyncio.Event()
        self.release = threading.Event()
        self.calls = 0
        self.fail = fail

    def __call__(self, messages, **kwargs):
        self.calls += 1
        self.loop.call_soon_threadsafe(self.started.set)
        if not self.release.wait(timeout=3):
            raise RuntimeError("test did not release worker")
        if self.fail:
            raise RuntimeError("late compression failure")
        return CompressResult(messages, 10, 10, 0, [])


async def _run(proxy, compressor):
    return await proxy._run_compression(
        compressor, [{"role": "user", "content": "Hello"}],
        model="gpt-4o", config=CompressConfig(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_caller", [False, True])
async def test_abandoned_worker_holds_slot_until_thread_completion(cancel_caller):
    proxy = LegroomProxy(max_compression_concurrency=1, compression_timeout=0.05)
    gate = _GatedCompressor()
    first = asyncio.create_task(_run(proxy, gate))
    try:
        await asyncio.wait_for(gate.started.wait(), timeout=1)
        if cancel_caller:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        else:
            with pytest.raises(TimeoutError):
                await first
        assert len(proxy._compression_tasks) == 1
        with pytest.raises(TimeoutError):
            await _run(proxy, gate)
        assert gate.calls == 1  # Queued timeout never submitted another worker.
    finally:
        gate.release.set()
        await asyncio.gather(*proxy._compression_tasks, return_exceptions=True)
        await asyncio.gather(first, return_exceptions=True)
    assert not proxy._compression_tasks
    result = await _run(proxy, gate)
    assert result.tokens_after == 10
    assert gate.calls == 2


@pytest.mark.asyncio
async def test_cancelled_queue_wait_does_not_lose_capacity():
    proxy = LegroomProxy(max_compression_concurrency=1, compression_timeout=0.2)
    gate = _GatedCompressor()
    first = asyncio.create_task(_run(proxy, gate))
    queued = None
    try:
        await asyncio.wait_for(gate.started.wait(), timeout=1)
        queued = asyncio.create_task(_run(proxy, gate))
        await asyncio.sleep(0)
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        assert gate.calls == 1
    finally:
        gate.release.set()
        await asyncio.gather(first, return_exceptions=True)
        if queued is not None:
            await asyncio.gather(queued, return_exceptions=True)
        await asyncio.gather(*proxy._compression_tasks, return_exceptions=True)
    assert not proxy._compression_tasks
    await _run(proxy, gate)
    assert gate.calls == 2


@pytest.mark.asyncio
async def test_late_failure_releases_slot_and_is_observed():
    proxy = LegroomProxy(max_compression_concurrency=1, compression_timeout=0.05)
    gate = _GatedCompressor(fail=True)
    first = asyncio.create_task(_run(proxy, gate))
    worker = None
    try:
        await asyncio.wait_for(gate.started.wait(), timeout=1)
        worker = next(iter(proxy._compression_tasks))
        with pytest.raises(TimeoutError):
            await first
    finally:
        gate.release.set()
        await asyncio.gather(*proxy._compression_tasks, return_exceptions=True)
        await asyncio.gather(first, return_exceptions=True)
    assert not proxy._compression_tasks
    assert isinstance(worker.exception(), RuntimeError)
    gate.fail = False
    await _run(proxy, gate)
    assert gate.calls == 2


@pytest.mark.parametrize("options", [
    {"max_compression_concurrency": 0}, {"max_compression_concurrency": True},
    {"max_compression_concurrency": 1.5}, {"compression_timeout": 0},
    {"compression_timeout": float("inf")}, {"compression_timeout": float("nan")},
    {"compression_timeout": True},
])
def test_worker_limit_settings_reject_invalid_values(options):
    with pytest.raises(ValueError):
        LegroomProxy(**options)


@pytest.mark.asyncio
async def test_timed_out_worker_writes_cannot_evict_live_retrieval_data():
    from legroom.ccr.compression_store import CompressionStore

    proxy = LegroomProxy(max_compression_concurrency=1, compression_timeout=0.05)
    proxy._compression_store = CompressionStore(max_entries=1)
    original = proxy._compression_store.store("live evidence", "short")
    gate = _GatedCompressor()
    written = []

    def speculative(messages, **kwargs):
        result = gate(messages, **kwargs)
        written.append(kwargs["compression_store"].store("late speculative evidence", "short"))
        return result

    first = asyncio.create_task(_run(proxy, speculative))
    try:
        await asyncio.wait_for(gate.started.wait(), timeout=1)
        with pytest.raises(TimeoutError):
            await first
    finally:
        gate.release.set()
        await asyncio.gather(*proxy._compression_tasks, return_exceptions=True)
        await asyncio.gather(first, return_exceptions=True)
    assert len(written) == 1
    assert proxy._compression_store.retrieve(original) == "live evidence"
    assert proxy._compression_store.retrieve(written[0]) is None
    assert proxy._compression_store.get_stats()["evictions"] == 0
