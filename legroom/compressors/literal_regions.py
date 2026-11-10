"""Conservative exclusions for JSON-looking data inside source literals."""

from __future__ import annotations

import re

_SOURCE_CONTEXT = re.compile(
    r"(?m)^[ \t]*(?:(?:async\s+)?(?:def|class|function|interface|struct|fn)\s+"
    r"|(?:(?:export|const|let|var|static|auto)\s+)*[A-Za-z_$][\w.$]*[ \t]*=)"
)
_PREFIXES = (b'r', b'u', b'b', b'f', b'br', b'rb', b'fr', b'rf')


def has_source_context(text: str) -> bool:
    """Recognized code headers/assignments make whole-text rewriting ambiguous."""
    return _SOURCE_CONTEXT.search(text) is not None


def _word(value: int) -> bool:
    return value >= 128 or value == 95 or 48 <= value <= 57 or 65 <= value <= 90 or 97 <= value <= 122


def _line_start(data: bytearray, position: int) -> bool:
    cursor = position - 1
    while cursor >= 0 and data[cursor] in (32, 9, 13):
        cursor -= 1
    return cursor < 0 or data[cursor] == 10


def skip_literal_region(data: bytearray, start: int) -> int | None:
    """Return the end of a quoted/fenced region, or None for ordinary prose.

    Offsets are UTF-8 byte positions. Unclosed regions preserve the remaining
    source. Apostrophes within words remain prose unless preceded by a source
    string prefix; backslashes escape quote delimiters, not code fences.
    """
    current = data[start]
    if current not in (34, 39, 96, 126):
        return None
    if current == 126 and data[start:start + 3] != b'~~~':
        return None
    if current == 39 and start and start + 1 < len(data) and _word(data[start - 1]) and _word(data[start + 1]):
        before = bytes(data[max(0, start - 3):start]).lower()
        prefixed = any(before.endswith(prefix) and (len(before) == len(prefix) or not _word(before[-len(prefix) - 1]))
                       for prefix in _PREFIXES)
        if not prefixed:
            return None
    width = 1
    if current in (96, 126):
        while start + width < len(data) and data[start + width] == current:
            width += 1
    elif data[start:start + 3] == bytes([current]) * 3:
        width = 3
    delimiter = bytes([current]) * width
    fenced = current in (96, 126) and width >= 3 and _line_start(data, start)
    cursor = start + width
    while True:
        end = data.find(delimiter, cursor)
        if end < 0:
            return len(data)
        if current in (96, 126):
            run_end = end + width
            while run_end < len(data) and data[run_end] == current:
                run_end += 1
            if fenced:
                line_end = data.find(b"\n", run_end)
                if line_end < 0:
                    line_end = len(data)
                if not _line_start(data, end) or data[run_end:line_end].strip(b" \t\r"):
                    cursor = run_end
                    continue
            elif run_end - end != width:
                cursor = run_end
                continue
            return run_end
        backslash = end - 1
        while backslash >= start and data[backslash] == 92:
            backslash -= 1
        if (end - 1 - backslash) % 2 == 0:
            return end + width
        cursor = end + width
