"""Reversible repeated-line factoring and opt-in context trimming for patches."""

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


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$", re.DOTALL)


def _hunk_range(consumed: int, count: int) -> str:
    # An empty side names the line before the hunk, as git does.
    start = consumed + 1 if count else consumed
    return str(start) if count == 1 else f"{start},{count}"


def _trim_hunk(header: re.Match[str], body: list[str], context: int) -> list[str]:
    """Split one complete hunk around its changes, like ``git diff -U<context>``."""
    changed = [index for index, line in enumerate(body) if line[:1] in {"+", "-"}]
    keep: set[int] = set()
    for index in changed:
        # Marker lines ("\\ No newline...") are not context and cost no budget.
        for step in (-1, 1):
            cursor, remaining = index + step, context
            while 0 <= cursor < len(body) and remaining:
                keep.add(cursor)
                remaining -= body[cursor][:1] != "\\"
                cursor += step
    keep.update(changed)
    for index, line in enumerate(body):
        if line.startswith("\\"):
            keep.discard(index)
            if index - 1 in keep:
                keep.add(index)

    old_start, old_count, new_start, new_count, section = header.groups()
    # Lines of each file preceding the current position.
    old = int(old_start) - (old_count != "0")
    new = int(new_start) - (new_count != "0")
    result: list[str] = []
    index = 0
    while index < len(body):
        kept = index in keep
        end = index
        while end < len(body) and (end in keep) == kept:
            end += 1
        lines = body[index:end]
        removed = sum(line[:1] not in {"+", "\\"} for line in lines)
        added = sum(line[:1] not in {"-", "\\"} for line in lines)
        if kept:
            # The section heading describes only the original hunk's start.
            suffix = section if not result else "\n"
            result.append(f"@@ -{_hunk_range(old, removed)} +{_hunk_range(new, added)} @@{suffix}")
            result.extend(lines)
        old += removed
        new += added
        index = end
    return result


def _trim_context(content: str, context: int) -> str:
    """Reduce unified-diff context, leaving incomplete or combined hunks as is."""
    # Split on newlines only: patch lines may contain other line separators.
    lines = re.findall(r"[^\n]*\n|[^\n]+", content)
    result: list[str] = []
    index = 0
    while index < len(lines):
        header = _HUNK.match(lines[index])
        if header is None:
            result.append(lines[index])
            index += 1
            continue
        old_left = int(header.group(2) or 1)
        new_left = int(header.group(4) or 1)
        end = index + 1
        # Counts, not prefixes, end a hunk: a removed "-- x" line reads "--- x".
        while end < len(lines) and (old_left > 0 or new_left > 0 or lines[end].startswith("\\")):
            kind = lines[end][:1]
            if kind not in {" ", "+", "-", "\\", "\n"}:
                break
            old_left -= kind in {" ", "-", "\n"}
            new_left -= kind in {" ", "+", "\n"}
            end += 1
        body = lines[index + 1:end]
        complete = old_left == new_left == 0 and any(line[:1] in {"+", "-"} for line in body)
        result.extend(_trim_hunk(header, body, context) if complete else lines[index:end])
        index = end
    return "".join(result)


class GitDiffCompressor:
    """Factor exact repeated lines without dropping patch evidence.

    Output is either a patch or a tagged JSON codec; use expand_diff before
    feeding a packed result to patch application tools. Setting
    ``context_lines`` also drops unchanged lines farther than that from a
    change. This is lossy, but the result remains a valid patch.
    """

    def __init__(self, context_lines: int | None = None) -> None:
        if context_lines is not None and (
            not isinstance(context_lines, int) or isinstance(context_lines, bool) or context_lines < 0
        ):
            raise ValueError("context_lines must be a nonnegative integer or None")
        self.context_lines = context_lines

    def compress(self, content: str, source_hint: str = "git_diff", model: str = "gpt-4o") -> CompressOutput:
        before = count_tokens(content, model)
        compressed = content
        representation = "original"
        trimmed = False
        if self.context_lines is not None:
            candidate = _trim_context(content, self.context_lines)
            candidate_tokens = count_tokens(candidate, model)
            if candidate_tokens < before:
                content = compressed = candidate
                trimmed = True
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
                        and count_tokens(candidate, model) < count_tokens(content, model)):
                    compressed = candidate
                    representation = "line_dictionary_v1"
        return CompressOutput(
            compressed, before, count_tokens(compressed, model), "git_diff_compressor",
            content_type="git_diff", metadata={"representation": representation, "reversible": not trimmed, "context_trimmed": trimmed},
        )
