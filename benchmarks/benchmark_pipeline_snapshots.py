"""Measure warm compression latency and peak traced allocations for long histories.

Run from the repository root with python -m benchmarks.benchmark_pipeline_snapshots.
"""

from __future__ import annotations

import statistics
import timeit
import tracemalloc
from typing import Any

from legroom import CompressConfig, compress


def history(kind: str, length: int = 500) -> list[dict[str, Any]]:
    messages = []
    for index in range(length):
        content: Any = str(index)
        if kind == "blocks":
            content = [
                {"type": "text", "text": str(index)},
                {"type": "opaque", "data": {"key": [index]}},
            ]
        elif kind == "repeated":
            content = "OK"
        messages.append({"role": "assistant", "content": content})
    return messages


def benchmark(kind: str) -> None:
    messages = history(kind)
    config = CompressConfig(protect_recent=2)

    def run():
        return compress(messages, config=config)

    assert run().messages == messages
    runs = 4
    samples = [elapsed * 1000 / runs for elapsed in timeit.repeat(run, number=runs, repeat=7)]
    # Keep tracing out of the latency measurement.
    tracemalloc.start()
    try:
        run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(
        f"{kind:10} median {statistics.median(samples):.2f} ms "
        f"({min(samples):.2f}-{max(samples):.2f} ms), peak {peak / 1024:.0f} KiB"
    )


if __name__ == "__main__":
    for case in ("flat", "blocks", "repeated"):
        benchmark(case)
