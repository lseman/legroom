"""Pathological-input stress harness for the compression pipeline.

Feeds adversarial documents through the real ``compress()`` entry point
(the same path the SDK worker and proxy use) with a wall-clock budget
per case. Any case exceeding the budget is a candidate hang.

Run:  python scripts/stress_pathological.py [--budget 10]
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from typing import Any

from legroom.runtime.compress import compress


class _Budget:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def __enter__(self) -> None:
        def _handler(signum: int, frame: Any) -> None:
            del signum, frame
            raise TimeoutError(f"case exceeded {self.seconds}s budget")

        self._prev = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, self.seconds)

    def __exit__(self, *exc: object) -> bool:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self._prev)
        return False


# ---------------------------------------------------------------------------
# Adversarial document builders
# ---------------------------------------------------------------------------


def yaml_top_level_keys(n: int = 100) -> str:
    """The original hang: many top-level (indent 0) keys."""
    return "\n".join(f"key{i}:" for i in range(n))


def yaml_large_same_key_blocks(n: int = 200, block_chars: int = 1000) -> str:
    """Many same-key blocks of sizeable content -> SequenceMatcher stress."""
    parts = []
    for i in range(n):
        # Distinct but similar filler so similarity is ~0.8-0.9 (the
        # expensive branch — below threshold means full ratio() call).
        filler = "value " + "".join(f"x{c}{i%7}" for c in range(block_chars // 7))
        parts.append(f"item:\n  payload: {filler}")
    return "\n".join(parts)


def yaml_deep_nesting(depth: int = 300) -> str:
    doc = "a: 1\n"
    for i in range(depth):
        doc = f"k{i}:\n" + "  " * 0 + doc.replace("\n", "\n  ")
    return doc


def yaml_flow_stress() -> str:
    """Huge flow-style collection (PyYAML parser stress)."""
    return "[" + ",".join(f'"v{i}"' for i in range(200_000)) + "]"


def markdown_giant_paragraphs() -> str:
    """Three ~60KB single-paragraph blocks -> pairwise SequenceMatcher."""
    para = "word " * 10_000  # ~50KB
    return "\n\n".join([para, para.replace("word ", "word "), para + " tail"])


def markdown_long_list(n: int = 20_000) -> str:
    return "\n".join(f"- item number {i} with some filler text to be realistic" for i in range(n))


def html_many_tags(n: int = 20_000) -> str:
    return "".join(f'<div class="c{i%97}" id="id{i}"><span>text {i}</span></div>' for i in range(n))


def html_unclosed_tags(n: int = 10_000) -> str:
    """Opening tags with no closing tags -> O(n*m) regex scan stress."""
    return "".join(f'<div class="c{i%97}" id="id{i}">text {i} ' for i in range(n))


def csv_many_rows(n: int = 100_000) -> str:
    header = "id,name,value,category,score"
    rows = [f"{i},name{i%500},{i*0.1:.2f},cat{i%50},{i%97}" for i in range(n)]
    return header + "\n" + "\n".join(rows)


def git_diff_many_hunks(n: int = 2_000) -> str:
    parts = ["diff --git a/f.py b/f.py", "index 0000000..1111111 100644"]
    for i in range(n):
        start = i * 100
        parts.append(f"@@ -{start},3 +{start},3 @@")
        parts.append(f" line {start}")
        parts.append(f"-old line {start}")
        parts.append(f"+new line {start}")
        parts.append(f" line {start+2}")
    return "\n".join(parts)


def text_with_braces(chars: int = 2_000_000) -> str:
    """Long plain text sprinkled with '{' -> json span scanner stress."""
    unit = "lorem ipsum dolor sit amet " + "{" * 10
    return (unit * (chars // len(unit)))[:chars]


def text_prose(chars: int = 1_000_000) -> str:
    unit = "The quick brown fox jumps over the lazy dog. " * 10
    return (unit * (chars // len(unit)))[:chars]


def json_huge() -> str:
    """Large JSON document (canonicalizer stress)."""
    items = [f'{{"id": {i}, "name": "item-{i}", "value": {i * 1.5}}}' for i in range(50_000)]
    return "[" + ",".join(items) + "]"


CASES: list[tuple[str, Any]] = [
    ("yaml_top_level_keys", yaml_top_level_keys),
    ("yaml_large_same_key_blocks", yaml_large_same_key_blocks),
    ("yaml_deep_nesting", yaml_deep_nesting),
    ("yaml_flow_stress", yaml_flow_stress),
    ("markdown_giant_paragraphs", markdown_giant_paragraphs),
    ("markdown_long_list", markdown_long_list),
    ("html_many_tags", html_many_tags),
    ("html_unclosed_tags", html_unclosed_tags),
    ("csv_many_rows", csv_many_rows),
    ("git_diff_many_hunks", git_diff_many_hunks),
    ("text_with_braces", text_with_braces),
    ("text_prose", text_prose),
    ("json_huge", json_huge),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=float, default=10.0)
    parser.add_argument("--only", type=str, default="", help="substring filter on case name")
    args = parser.parse_args()

    failures = 0
    for name, builder in CASES:
        if args.only and args.only not in name:
            continue
        doc = builder()
        messages = [
            {"role": "user", "content": f"Analyze this document:\n\n{doc}"},
        ]
        t0 = time.monotonic()
        try:
            with _Budget(args.budget):
                result = compress(messages)
            elapsed = time.monotonic() - t0
            print(
                f"PASS  {name:32s} in={len(doc):>9d}B  "
                f"{elapsed:7.3f}s  tokens {result.tokens_before}->{result.tokens_after}"
            )
        except TimeoutError as exc:
            elapsed = time.monotonic() - t0
            failures += 1
            print(f"FAIL  {name:32s} in={len(doc):>9d}B  {elapsed:7.3f}s  TIMEOUT ({exc})")
        except Exception as exc:  # noqa: BLE001
            elapsed = time.monotonic() - t0
            failures += 1
            print(f"FAIL  {name:32s} in={len(doc):>9d}B  {elapsed:7.3f}s  ERROR {type(exc).__name__}: {exc}")

    print(f"\n{len(CASES) - failures}/{len(CASES)} cases within {args.budget:.0f}s budget")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
