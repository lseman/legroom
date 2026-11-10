"""Measure a large failed-baseline invariant-grading case locally."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legroom.analysis.evaluation import _invariant_score

n = 1500
current = {"role": "user", "content": "Continue."}
original = [{"role": "system", "content": f"Policy {i}."} for i in range(n)] + [current]
output = [{"role": "assistant", "content": f"Unrelated {i}."} for i in range(n)] + [current]
start = time.perf_counter()
score = _invariant_score(original, output)
print(
    json.dumps(
        {"messages_per_side": len(original), "score": score, "seconds": time.perf_counter() - start}
    )
)
