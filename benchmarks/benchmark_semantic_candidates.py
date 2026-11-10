"""Compare exact semantic-dedup lexical filtering locally, without inference."""

import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legroom.compressors.semantic_dedup import _LexicalIndex


def scan(documents, threshold):
    known = []
    results = []
    for words in documents:
        results.append([i for i, previous in enumerate(known) if previous and
                        len(words & previous) / len(words | previous) >= threshold ** 2])
        known.append(words)
    return results


def indexed(documents, threshold):
    index = _LexicalIndex()
    results = []
    for i, words in enumerate(documents):
        results.append(index.candidates(words, threshold))
        index.add(i, words)
    return results


def main():
    count, repeat, threshold = 2000, 3, 0.85
    cases = {
        "disjoint": [{f"term_{i}_{j}" for j in range(6)} for i in range(count)],
        "clustered": [{f"term_{i % 50}_{j}" for j in range(6)} for i in range(count)],
        "shared_word": [{"common", *[f"term_{i}_{j}" for j in range(6)]} for i in range(count)],
    }
    rows = []
    for name, documents in cases.items():
        timings = {"scan": [], "indexed": []}
        expected = None
        for _ in range(repeat):
            for label, function in (("scan", scan), ("indexed", indexed)):
                start = time.perf_counter()
                result = function(documents, threshold)
                timings[label].append(time.perf_counter() - start)
                if expected is None:
                    expected = result
                assert result == expected
        rows.append({"case": name, "messages": count,
                     "candidate_pairs": sum(map(len, expected)),
                     "candidate_sha256": hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
                     "seconds": timings,
                     "median_seconds": {key: statistics.median(value) for key, value in timings.items()}})
    source = Path(__file__).resolve().parents[1] / "legroom/compressors/semantic_dedup.py"
    print(json.dumps({"evidence": "local lexical-filter microbenchmark; no model inference or answer-quality measurement",
                      "python": platform.python_version(), "repeat": repeat, "threshold": threshold,
                      "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      "cases": rows}, indent=2))


if __name__ == "__main__":
    main()
