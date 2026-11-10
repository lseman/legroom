"""JSON canonicalization for llama.cpp KV cache alignment.

llama.cpp's KV cache matches tokenized prefixes byte-for-byte. Two JSON
documents that are semantically identical but differ in key ordering,
whitespace, or numeric formatting will tokenize to different token
sequences — and therefore **bust the KV cache** on every turn.

This module finds JSON spans embedded in message content and re-serializes
them with deterministic formatting so the tokenized output is identical
turn-over-turn:

1. **Key ordering** — all object keys are sorted alphabetically
2. **Whitespace** — compact formatting (no unnecessary spaces/newlines)
3. **Value preservation** — exact number spellings and decoded string values retained

Usage::

    canonicalizer = JsonCanonicalizer()
    result = canonicalizer.canonicalize(text, backend="llama_cpp")
    # result.messages has JSON spans canonicalized; original text preserved otherwise.

The canonicalizer is reversible in the sense that canonicalized JSON parses
back to the same Python object — the transformation is lossless at the
semantic level. It is **not** reversible at the byte level (you cannot
recover the original formatting), which is why it is gated behind the
``llama_cpp`` backend flag.
"""

from __future__ import annotations

import json
from typing import Any

from .balanced_end import find_balanced_end_bytes
from .literal_regions import has_source_context, skip_literal_region
from .tool_schema_canonicalizer import ToolSchemaCanonicalizer

# Minimum JSON size before canonicalization is worth the CPU cost.
# Small JSON fragments (< 30 chars) are unlikely to dominate token counts.
_MIN_CANONICALIZE_BYTES = 30

# Maximum JSON span size to canonicalize. Larger spans are skipped to
# avoid O(n) parsing cost on every message.
_MAX_CANONICALIZE_BYTES = 32768


class JsonCanonicalizeResult:
    """Result of JSON canonicalization."""

    def __init__(
        self,
        messages: list[dict[str, Any]],
        canonicalized_count: int = 0,
        tokens_saved: int = 0,
        tool_call_canonicalized: int = 0,
    ) -> None:
        self.messages = messages
        self.canonicalized_count = canonicalized_count
        self.tokens_saved = tokens_saved
        self.tool_call_canonicalized = tool_call_canonicalized


class JsonCanonicalizer:
    """Finds and canonicalizes JSON spans in message content.

    The canonicalization rules are designed to maximize KV cache reuse
    against llama.cpp's byte-for-byte prefix matching. Rules are applied
    in order and each JSON span is canonicalized independently.
    """

    def __init__(self) -> None:
        self._literal_json = ToolSchemaCanonicalizer()

    def canonicalize(
        self,
        messages: list[dict[str, Any]],
        *,
        backend: str = "openai",
        protected_indices: set[int] | None = None,
    ) -> JsonCanonicalizeResult:
        """Canonicalize JSON in messages and tool call arguments.

        For ``backend="llama_cpp"``, all JSON spans are canonicalized.
        For other backends, this is a no-op (returns messages unchanged)
        because there is no client-visible KV cache to align against.

        Canonicalizes:
        - ``content`` string fields (embedded JSON in text)
        - ``tool_calls[].function.arguments`` (JSON strings in tool calls)

        This is critical for llama.cpp's KV cache: two tool calls with the
        same parsed JSON but different key order tokenize to different
        sequences and bust the cache.

        Messages in ``protected_indices`` skip content canonicalization
        but tool call arguments are canonicalized regardless (they are
        semantically lossless — same parsed JSON, different formatting).

        Args:
            messages: List of message dicts to process.
            backend: Target backend — only ``"llama_cpp"`` triggers
                canonicalization.
            protected_indices: Set of message indices to skip for content.
                Tool call arguments are canonicalized regardless.

        Returns:
            JsonCanonicalizeResult with canonicalized messages and stats.
        """
        if backend != "llama_cpp":
            return JsonCanonicalizeResult(messages=messages)

        protected = protected_indices or set()
        tokens_before = _count_tokens_messages(messages)
        result = list(messages)

        tool_call_canonicalized = 0
        for i, msg in enumerate(result):
            # 1. Canonicalize content strings (skip protected)
            if i not in protected:
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    canonicalized, count = self._canonicalize_text(content)
                    if count > 0:
                        result[i] = {**msg, "content": canonicalized}
                        msg = result[i]  # Update reference to use the copy

            # 2. Canonicalize tool call arguments (always, even for protected)
            # Tool call arguments are semantically lossless — same parsed JSON,
            # different formatting. Canonicalizing them improves KV cache hits
            # without changing the semantic meaning the model receives.
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                # Deep copy tool_calls list and nested dicts to avoid
                # mutating the original message (which the pipeline
                # expects to be unmodified for risk-policy restoration).
                canonical_tool_calls = []
                for call in tool_calls:
                    if not isinstance(call, dict):
                        canonical_tool_calls.append(call)
                        continue
                    # Shallow copy is insufficient — function is a nested dict
                    # that gets mutated in-place. Copy it explicitly.
                    call_copy = {
                        k: dict(v) if k == "function" and isinstance(v, dict) else v
                        for k, v in call.items()
                    }
                    function = call_copy.get("function")
                    if isinstance(function, dict):
                        tool_call_canonicalized += self._canonicalize_function_args(function)
                    canonical_tool_calls.append(call_copy)
                if canonical_tool_calls != list(tool_calls):
                    result[i] = {**msg, "tool_calls": canonical_tool_calls}

        tokens_after = _count_tokens_messages(result)
        canonicalized_count = 0
        for i, msg in enumerate(result):
            orig_content = messages[i].get("content", "")
            new_content = msg.get("content", "")
            if orig_content != new_content and i not in protected:
                canonicalized_count += 1

        return JsonCanonicalizeResult(
            messages=result,
            canonicalized_count=canonicalized_count,
            tokens_saved=tokens_before - tokens_after,
            tool_call_canonicalized=tool_call_canonicalized,
        )

    def _canonicalize_text(self, text: str) -> tuple[str, int]:
        """Find and canonicalize all JSON spans in text.

        Spans are located as byte offsets (see ``_find_json_spans``) and
        spliced in the UTF-8 encoding, so non-ASCII content before a span
        cannot shift offsets.

        Returns (canonicalized_text, count_of_canonicalized_spans).
        """
        if has_source_context(text):
            return text, 0
        spans = _find_json_spans(text)
        if not spans:
            return text, 0

        # Apply canonicalization from end to start to preserve offsets
        result_b = bytearray(text.encode("utf-8"))
        count = 0
        for start, end in reversed(spans):
            if end - start > _MAX_CANONICALIZE_BYTES:
                continue

            original_span = bytes(result_b[start:end]).decode("utf-8")
            canonical_text = self._literal_json.canonicalize_json_string(original_span)
            if canonical_text == original_span:
                continue

            result_b[start:end] = canonical_text.encode("utf-8")
            count += 1

        return result_b.decode("utf-8"), count

    def _canonicalize_value(self, value: Any) -> Any:
        """Canonicalize a parsed JSON value without changing scalar values.

        Return sorted copies of containers while preserving scalar values.
        """
        if isinstance(value, dict):
            # Rebuild with sorted keys
            return {
                k: self._canonicalize_value(v)
                for k, v in sorted(value.items())
            }
        elif isinstance(value, list):
            # Preserve order, canonicalize elements
            return [self._canonicalize_value(item) for item in value]
        elif isinstance(value, str):
            # Normalize string escaping
            return self._normalize_string(value)
        return value

    def _normalize_string(self, text: str) -> str:
        """Preserve literal string values; whitespace can be source evidence."""
        return text

    def _canonicalize_function_args(
        self, function: dict[str, Any]
    ) -> int:
        """Canonicalize JSON arguments in a single tool call function dict.

        Tool call arguments are JSON strings embedded in the tool_calls
        structure. Canonicalizing them ensures that identical semantic
        tool calls produce identical token sequences, maximizing KV cache
        hits.

        Example:
            Before: {"name": "read_file", "arguments": '{"z": 1.0, "a": 2.0}'}
            After:  {"name": "read_file", "arguments": '{"a":2.0,"z":1.0}'}

        Args:
            function: The function dict from a tool call (modified in place).

        Returns:
            1 if arguments were canonicalized, 0 otherwise.
        """
        arguments = function.get("arguments")
        if not isinstance(arguments, str) or not arguments.strip():
            return 0

        canonical_text = self._literal_json.canonicalize_json_string(arguments)

        # Only update if the canonical form differs from the original
        if canonical_text != arguments:
            function["arguments"] = canonical_text
            return 1
        return 0


# ASCII bytes that, when they precede '{' or '[', mark code/templating
# positions rather than JSON (letters and '$' — mirrors the str-level
# ``isalpha()`` pre-filter; UTF-8 continuation bytes are >= 0x80 so they
# never match and simply cost one bounded scan).
_CODE_PRECEDING = (
    frozenset(range(ord("A"), ord("Z") + 1))
    | frozenset(range(ord("a"), ord("z") + 1))
    | {ord("$")}
)

_MAX_JSON_SCAN = 32768

# Budget for failed scan work, in bytes. Each failed balanced-end scan can
# cost up to ``_MAX_JSON_SCAN`` bytes, and brace-heavy non-JSON text (code
# blocks, log noise, template fragments) can contain thousands of such
# positions. Without a cap the scanner runs in O(candidates *
# _MAX_JSON_SCAN) — a 1MB log with 60k stray '{' took >60s. The cap bounds
# the worst case to ~128 full scans (≈4MB scanned, single-digit ms with
# Numba, ≤~50ms on the Python fallback). Legitimate documents are
# unaffected: a valid JSON span is consumed whole (i jumps past it), so it
# never contributes to failed work.
_MAX_FAILED_SCAN_BYTES = 128 * _MAX_JSON_SCAN


def _find_json_spans(text: str) -> list[tuple[int, int]]:
    """Find balanced JSON spans in text.

    Uses the same approach as ``route_embedded_json`` but without
    the compression dispatch — we just need the span boundaries.

    Operates on the UTF-8 encoding and returns **byte offsets**, so a
    non-ASCII character before a span cannot shift the scan (the str-level
    balanced-end finder conflated character and byte offsets).
    """
    spans: list[tuple[int, int]] = []
    barr = bytearray(text.encode("utf-8"))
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
            # Skip code/templating positions
            if i > 0 and barr[i - 1] in _CODE_PRECEDING:
                i += 1
                continue

            end = find_balanced_end_bytes(barr, i, _MAX_JSON_SCAN)
            if end is not None:
                span = bytes(barr[i:end])
                if len(span) >= _MIN_CANONICALIZE_BYTES:
                    try:
                        json.loads(span)
                    except (json.JSONDecodeError, ValueError):
                        failed_scan_bytes += end - i
                    else:
                        spans.append((i, end))
                        i = end
                        continue
                else:
                    # Valid but too small to be worth canonicalizing —
                    # nothing ≥ MIN can nest inside a valid span this
                    # small, so skip past it instead of rescanning.
                    i = end
                    continue
            else:
                failed_scan_bytes += min(_MAX_JSON_SCAN, n - i)
            if failed_scan_bytes > _MAX_FAILED_SCAN_BYTES:
                break
        i += 1

    return spans


def _count_tokens_messages(messages: list[dict[str, Any]]) -> int:
    """Count tokens in messages (inline to avoid circular import)."""
    from ..analysis.tokenizer import count_tokens_messages as _ctm
    return _ctm(messages, "gpt-4o")
