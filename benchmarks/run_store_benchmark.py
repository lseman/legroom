"""Measure bounded retrieval-store fill, admission, and snapshot costs locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from legroom.ccr.compression_store import CompressionStore  # noqa: E402


def measure(capacity: int, repeat: int, admissions: int) -> dict:
    fills = []
    writes = []
    snapshots = []
    for _ in range(repeat):
        store = CompressionStore(max_entries=capacity, max_bytes=None)
        start = time.perf_counter_ns()
        for index in range(capacity):
            store.store(f"original {index}", "summary")
        fills.append((time.perf_counter_ns() - start) / 1e6)
        for index in range(admissions):
            start = time.perf_counter_ns()
            key = store.store(f"new original {index}", "summary")
            writes.append((time.perf_counter_ns() - start) / 1e3)
            assert store.retrieve(key) == f"new original {index}"
        start = time.perf_counter_ns()
        snapshot = store.fork()
        snapshots.append((time.perf_counter_ns() - start) / 1e6)
        assert snapshot.get_stats()["entries"] == capacity
        assert store.get_stats()["entries"] == capacity
    return {
        "capacity": capacity,
        "fill_ms_p50": statistics.median(fills),
        "full_store_admission_us_p50": statistics.median(writes),
        "snapshot_ms_p50": statistics.median(snapshots),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacities", default="1000,10000")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--admissions", type=int, default=100)
    args = parser.parse_args()
    try:
        capacities = [int(value) for value in args.capacities.split(",")]
    except ValueError:
        parser.error("capacities must be comma-separated positive integers")
    if not capacities or min(capacities) <= 0 or args.repeat <= 0 or args.admissions <= 0:
        parser.error("capacities, repeat, and admissions must be positive")
    source = PROJECT_ROOT / "legroom/ccr/compression_store.py"
    print(json.dumps({
        "schema_version": 1,
        "python_version": platform.python_version(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "repeat": args.repeat,
        "admissions_per_repeat": args.admissions,
        "byte_limit": None,
        "evidence": "local_microbenchmark_not_end_to_end_inference",
        "results": [measure(capacity, args.repeat, args.admissions) for capacity in capacities],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
