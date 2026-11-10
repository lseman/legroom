"""Recursive JSON routing — finds and compresses embedded JSON spans."""

from __future__ import annotations

import json
from collections.abc import Callable

from .balanced_end import find_balanced_end_bytes
from .literal_regions import has_source_context, skip_literal_region


def route_embedded_json(
    text: str,
    dispatch: Callable[[str], str | None],
    tok: Callable[[str], int] | None = None,
) -> str | None:
    """Find balanced JSON spans in text and route them through a compressor.

    Returns the modified text if any JSON was compressed, or None if
    no compression was needed.
    """
    if not text or not isinstance(text, str):
        return None

    if has_source_context(text):
        return None

    # Skip if already compressed (has markers)
    if _has_ccr_markers(text):
        return None

    barr = bytearray(text.encode("utf-8"))
    spans = _find_json_spans(barr)
    if not spans:
        return None

    # Splice in the UTF-8 encoding (spans are byte offsets) so non-ASCII
    # content before a span cannot shift offsets.
    chunks: list[bytes] = []
    last_end = 0
    compressed_any = False

    for start, end in spans:
        json_span = barr[start:end].decode("utf-8")

        # Try to dispatch through compressor
        dispatch_result = dispatch(json_span)

        if dispatch_result and dispatch_result != json_span:
            chunks.append(bytes(barr[last_end:start]))
            chunks.append(dispatch_result.encode("utf-8"))
            last_end = end
            compressed_any = True

    if not compressed_any:
        return None

    chunks.append(bytes(barr[last_end:]))
    return b"".join(chunks).decode("utf-8")


# ASCII bytes that, when they precede '{' or '[', mark code/templating
# positions rather than JSON (letters and '$'). UTF-8 continuation bytes
# are >= 0x80 so they never match — at worst one bounded extra scan.
_CODE_PRECEDING = (
    frozenset(range(ord("A"), ord("Z") + 1))
    | frozenset(range(ord("a"), ord("z") + 1))
    | {ord("$")}
)

_MAX_JSON_SCAN = 8192

# Budget for failed scan work, in bytes. Brace-heavy non-JSON text (code
# blocks, log noise, template fragments) can contain thousands of
# unbalanced positions; without a cap the scanner runs in O(candidates *
# _MAX_JSON_SCAN). See json_canonicalizer._MAX_FAILED_SCAN_BYTES for the
# full rationale. Legitimate documents are unaffected: a valid JSON span
# is consumed whole, so it never contributes to failed work.
_MAX_FAILED_SCAN_BYTES = 128 * _MAX_JSON_SCAN


def _find_json_spans(barr: bytearray) -> list[tuple[int, int]]:
    """Find balanced JSON spans in an already-encoded UTF-8 buffer.

    Returns **byte offsets**. Two pre-filters skip the expensive
    balanced-end scan + json.loads:
      1. Previous byte is an ASCII letter or '$' — likely
         code/templating, not JSON (e.g. "def foo{bar}", "${x}").
      2. Balanced-end scan capped at 8 KB (real JSON is rarely larger),
         with a total budget for failed scans (see
         ``_MAX_FAILED_SCAN_BYTES``).
    """
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(barr)
    failed_scan_bytes = 0

    while i < n:
        c = barr[i]
        if c in (34, 39, 96, 126):
            literal_end = skip_literal_region(barr, i)
            if literal_end is not None:
                i = literal_end
                continue
        if c == 123 or c == 91:  # '{' or '['
            if i > 0 and barr[i - 1] in _CODE_PRECEDING:
                i += 1
                continue

            end = find_balanced_end_bytes(barr, i, _MAX_JSON_SCAN)
            if end is not None:
                try:
                    json.loads(bytes(barr[i:end]))
                except (json.JSONDecodeError, ValueError):
                    failed_scan_bytes += end - i
                else:
                    spans.append((i, end))
                    i = end
                    continue
            else:
                failed_scan_bytes += min(_MAX_JSON_SCAN, n - i)
            if failed_scan_bytes > _MAX_FAILED_SCAN_BYTES:
                break
        i += 1

    return spans


def _has_ccr_markers(text: str) -> bool:
    """Check if text has CCR compression markers."""
    return "[N items compressed" in text or "<<ccr:" in text
