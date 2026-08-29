"""Numba-accelerated JSON balanced end finder.

This replaces the Python version with a Numba JIT-compiled version that:
1. Processes text as bytes for maximum speed (3.6x faster)
2. Fixes a bug in the original: properly handles both {/} and [/] pairs
3. Includes string-aware parsing (respects quotes and escapes)
"""
from __future__ import annotations

import logging
from collections.abc import Callable

logger = logging.getLogger(__name__)

# Try to import numba; if not available, fall back to Python
try:
    from numba import njit

    @njit(cache=True)
    def _find_balanced_end_numba(barr: bytearray, start: int, max_scan: int) -> int:
        """Find the end of a balanced JSON span starting at start.

        Uses byte-level operations for maximum Numba performance.
        Returns -1 if no balanced end is found.
        """
        n = len(barr)
        if start >= n:
            return -1

        open_ordinal = barr[start]
        if open_ordinal == 123:  # {
            close_ordinal = 125  # }
        elif open_ordinal == 91:  # [
            close_ordinal = 93  # ]
        else:
            return -1

        depth = 0
        in_string = False
        escape_next = False
        limit = min(start + max_scan, n)

        for i in range(start, limit):
            c = barr[i]
            if escape_next:
                escape_next = False
                continue
            if c == 92:  # backslash
                escape_next = True
                continue
            if c == 34 and not escape_next:  # double quote
                in_string = not in_string
                continue
            if in_string:
                continue
            if c == open_ordinal:
                depth += 1
            elif c == close_ordinal:
                depth -= 1
                if depth == 0:
                    return i + 1
        return -1

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

# Python fallback, byte-level (see find_balanced_end_bytes)
def _find_balanced_end_python_bytes(
    barr: bytearray, start: int, max_scan: int
) -> int | None:
    """Byte-level balanced-end finder (Python fallback).

    Mirrors ``_find_balanced_end_numba`` exactly; operates on an
    already-encoded UTF-8 buffer so callers scanning many candidate
    positions in one text do not re-encode per call.
    """
    n = len(barr)
    if start >= n:
        return None

    open_byte = barr[start]
    if open_byte == 123:  # {
        close_byte = 125  # }
    elif open_byte == 91:  # [
        close_byte = 93  # ]
    else:
        return None

    depth = 0
    in_string = False
    escape_next = False
    limit = min(start + max_scan, n)

    for i in range(start, limit):
        c = barr[i]
        if escape_next:
            escape_next = False
            continue
        if c == 92:  # backslash
            escape_next = True
            continue
        if c == 34:  # double quote
            in_string = not in_string
            continue
        if in_string:
            continue
        if c == open_byte:
            depth += 1
        elif c == close_byte:
            depth -= 1
            if depth == 0:
                return i + 1
    return None


# Python fallback (also fixes the original bug)
def _find_balanced_end_python(text: str, start: int, max_scan: int = 2**30) -> int | None:
    """Find the end of a balanced JSON span starting at start.

    ``max_scan`` limits how far ahead we look, preventing O(n) scans
    on deeply nested non-JSON text (code blocks, log lines with
    square brackets, etc.).

    Fixed: properly handles both {/} and [/] pairs (original had a bug
    where [ was matched with } instead of ]).
    """
    if start >= len(text):
        return None

    open_char = text[start]
    if open_char == '{':
        close_char = '}'
    elif open_char == '[':
        close_char = ']'
    else:
        return None

    depth = 0
    in_string = False
    escape_next = False
    limit = min(start + max_scan, len(text))

    for i in range(start, limit):
        c = text[i]

        if escape_next:
            escape_next = False
            continue

        if c == '\\':
            escape_next = True
            continue

        if c == '"' and not escape_next:
            in_string = not in_string
            continue

        if in_string:
            continue

        if c == open_char:
            depth += 1
        elif c == close_char:
            depth -= 1
            if depth == 0:
                return i + 1

    return None


# Pre-compile the balanced-end finder
def _get_balanced_end_finder() -> Callable[[str, int, int], int | None]:
    """Get the best available balanced-end finder."""
    if _HAS_NUMBA:
        # Warm up the JIT
        try:
            _find_balanced_end_numba(bytearray(b'{}'), 0, 10)
            return lambda text, start, max_scan: _find_balanced_end_numba(
                bytearray(text.encode('utf-8')), start, max_scan
            )
        except Exception:  # noqa: BLE001 - Numba exposes backend-specific failures
            logger.warning("Numba balanced-end JIT failed, falling back to Python")
    return _find_balanced_end_python


_balanced_end_finder = _get_balanced_end_finder()


def find_balanced_end_bytes(
    barr: bytearray, start: int, max_scan: int = 2**30
) -> int | None:
    """Find a balanced span end in an already-encoded UTF-8 buffer.

    Hot loops that scan many candidate positions in the same text must
    encode once and call this — the str-level ``find_balanced_end``
    re-encodes the entire text on every call, which turns an O(n) scan
    into O(n * candidate_count).

    Returns the byte offset just past the matching close character,
    or None if no balanced end is found within ``max_scan`` bytes.
    """
    if _HAS_NUMBA:
        end = _find_balanced_end_numba(barr, start, max_scan)
        return None if end < 0 else end
    return _find_balanced_end_python_bytes(barr, start, max_scan)


def find_balanced_end(text: str, start: int, max_scan: int = 2**30) -> int | None:
    """Find the end of a balanced JSON span starting at start.

    Uses Numba when available (3.6x faster), falls back to Python.
    For hot loops over many positions in one text, encode once and call
    ``find_balanced_end_bytes`` instead (avoids re-encoding per call).
    """
    return _balanced_end_finder(text, start, max_scan)
