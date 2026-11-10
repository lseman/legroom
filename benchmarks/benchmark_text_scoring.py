"""Measure local sentence-scoring time, temporary memory, and exact score hashes."""

import gc
import hashlib
import json
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legroom.compressors.text_compressor import _score_sentences, _select_mmr

results = {}
for name, sentences in [
    (
        "repeated",
        [
            f"Routine service checkpoint {i} completed with ordinary background discussion and stable request processing."
            for i in range(20000)
        ],
    ),
    ("diverse", [f"word{i} token{i} event{i} detail{i} observation{i}" for i in range(20000)]),
]:
    gc.collect()
    start = time.perf_counter()
    scores = _score_sentences(sentences)
    elapsed = time.perf_counter() - start
    digest = hashlib.sha256(repr(scores).encode()).hexdigest()
    del scores
    gc.collect()
    tracemalloc.start()
    _score_sentences(sentences)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    results[name] = {"seconds": elapsed, "peak_bytes": peak, "scores_sha256": digest}
sentences = [f"Routine checkpoint word{i} shared background discussion." for i in range(50000)]
ranked = [(1.0 - index / 100000, index) for index in range(50000)]
protected = set(range(49000, 50000))
gc.collect()
start = time.perf_counter()
selected = _select_mmr(sentences, ranked, protected, 4000)
elapsed = time.perf_counter() - start
gc.collect()
tracemalloc.start()
_select_mmr(sentences, ranked, protected, 4000)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
results["mmr"] = {
    "seconds": elapsed,
    "peak_bytes": peak,
    "selected_sha256": hashlib.sha256(repr(sorted(selected)).encode()).hexdigest(),
}
print(json.dumps(results))
