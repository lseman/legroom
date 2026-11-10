"""Reversible repeated-line factoring for patch evidence."""

from __future__ import annotations

import json
import re
from collections import Counter

from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

_MAX_OUTPUT_CHARS = 16 * 1024 * 1024
_MAX_SEGMENTS = 100_000

_DIFF = re.compile(r"^(?:diff --git |diff --cc |diff --combined |@@ |@@@ |--- |\+\+\+ |GIT binary patch)", re.MULTILINE)


def expand_diff(content: str, *, max_output_chars: int = _MAX_OUTPUT_CHARS, max_segments: int = _MAX_SEGMENTS) -> str:
    """Restore a version-1 packed patch byte-for-byte (as a Python string).

    Plain patches pass through. Recognized malformed encodings raise ValueError.
    Bounds apply to decoded characters and dictionary/segment counts.
    """
    if max_output_chars <= 0 or max_segments <= 0:
        raise ValueError("expansion limits must be positive")
    if not content.lstrip().startswith("{"):
        return content
    try:
        packed = json.loads(content)
    except (ValueError, TypeError):
        return content
    if not isinstance(packed, dict) or "_legroom_diff" not in packed:
        return content
    if type(packed["_legroom_diff"]) is not int or packed["_legroom_diff"] != 1:
        raise ValueError("unsupported packed diff version")
    dictionary, segments = packed.get("dictionary"), packed.get("segments")
    if not isinstance(dictionary, list) or not isinstance(segments, list):
        raise ValueError("packed diff requires dictionary and segment arrays")
    if len(dictionary) > max_segments or len(segments) > max_segments:
        raise ValueError("packed diff exceeds segment limit")
    if any(not isinstance(line, str) for line in dictionary):
        raise ValueError("packed diff dictionary entries must be strings")
    result = []
    size = 0
    for segment in segments:
        if isinstance(segment, str):
            text = segment
        elif type(segment) is int and 0 <= segment < len(dictionary):
            text = dictionary[segment]
        else:
            raise ValueError("invalid packed diff dictionary reference")
        size += len(text)
        if size > max_output_chars:
            raise ValueError("packed diff exceeds decoded character limit")
        result.append(text)
    return "".join(result)


class GitDiffCompressor:
    """Factor exact repeated lines without dropping patch evidence.

    Legacy context-removal and hunk-merging options remain accepted but no longer
    change patches. Output is either the untouched patch or a tagged JSON codec;
    use expand_diff before feeding a packed result to patch application tools.
    """

    def __init__(
        self, min_context_lines_between_changes: int = 3,
        max_hunk_merge_distance: int = 50, max_context_lines: int = 2,
    ) -> None:
        self.min_context_lines_between_changes = min_context_lines_between_changes
        self.max_hunk_merge_distance = max_hunk_merge_distance
        self.max_context_lines = max_context_lines

    def compress(self, content: str, source_hint: str = "git_diff", model: str = "gpt-4o") -> CompressOutput:
        before = count_tokens(content, model)
        compressed = content
        representation = "original"
        if len(content) <= _MAX_OUTPUT_CHARS and _DIFF.search(content):
            lines = content.splitlines(keepends=True)
            frequencies = Counter(lines)
            dictionary: list[str] = []
            indices = {}
            for line, frequency in frequencies.items():
                if frequency < 3:
                    continue
                cost = count_tokens(json.dumps(line, ensure_ascii=False), model)
                # Include approximate list/reference overhead; the final exact
                # token gate rejects any candidate that does not actually save.
                reference_cost = count_tokens(str(len(dictionary)), model) + 1
                if (frequency - 1) * cost > frequency * reference_cost + 4:
                    indices[line] = len(dictionary)
                    dictionary.append(line)
            if dictionary:
                segments: list[str | int] = []
                pending = []
                for line in lines:
                    index = indices.get(line)
                    if index is None:
                        pending.append(line)
                    else:
                        if pending:
                            segments.append("".join(pending))
                            pending.clear()
                        segments.append(index)
                if pending:
                    segments.append("".join(pending))
                candidate = json.dumps({
                    "_legroom_diff": 1,
                    "encoding": "Concatenate strings; integers reference zero-based dictionary entries.",
                    "dictionary": dictionary, "segments": segments,
                }, ensure_ascii=False, separators=(",", ":"))
                if (len(dictionary) <= _MAX_SEGMENTS and len(segments) <= _MAX_SEGMENTS
                        and count_tokens(candidate, model) < before):
                    compressed = candidate
                    representation = "line_dictionary_v1"
        return CompressOutput(
            compressed, before, count_tokens(compressed, model), "git_diff_compressor",
            content_type="git_diff", metadata={"representation": representation, "reversible": True},
        )
