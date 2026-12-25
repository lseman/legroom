"""Opt-in prefix pointers for repeated message content."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from os.path import commonprefix
from typing import Any

import tiktoken

from ..analysis.tokenizer import count_tokens_messages

# Minimum prefix length (chars) before dedup is worth it — short prefixes
# would inflate the output with pointer overhead.
_MIN_PREFIX_BYTES = 100

# Minimum number of messages sharing a prefix before dedup triggers.
_MIN_PREFIX_OCCURRENCES = 2

# Max pointer length budget — pointers longer than this are worse than
# keeping the original text.
_MAX_POINTER_CHARS = 80


@dataclass
class KVOptimizationResult:
    """Result of KV cache optimization."""

    messages: list[dict[str, Any]]
    tokens_before: int
    tokens_after: int
    prefix_dedup_count: int = 0
    prefix_tokens_saved: int = 0
    token_boundary_aligned: int = 0
    transforms_applied: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class KVOptimizer:
    """Keep the first occurrence of a shared prefix as the pointer target."""

    def __init__(
        self,
        min_prefix_bytes: int = _MIN_PREFIX_BYTES,
        min_occurrences: int = _MIN_PREFIX_OCCURRENCES,
        max_pointer_chars: int = _MAX_POINTER_CHARS,
        token_boundary_padding: int = 4,
    ) -> None:
        self._min_prefix_bytes = min_prefix_bytes
        self._min_occurrences = min_occurrences
        self._max_pointer_chars = max_pointer_chars
        # token_boundary_padding remains accepted for constructor compatibility.

    def optimize(
        self,
        messages: list[dict[str, Any]],
        model: str = "gpt-4o",
    ) -> KVOptimizationResult:
        """Apply KV cache optimization to messages.

        Returns a KVOptimizationResult with optimized messages and stats.
        """
        tokens_before = count_tokens_messages(messages, model)
        segments = self._extract_text_segments(messages) if len(messages) >= self._min_occurrences else []
        common_prefixes = self._find_common_prefixes(segments)
        if not common_prefixes:
            return KVOptimizationResult(messages, tokens_before, tokens_before)

        prefix_map: dict[str, str] = {}
        optimized = list(messages)
        for prefix, occurrences in common_prefixes.items():
            first, *later = sorted(occurrences)
            pointer = f"[same prefix as message {first}]"
            prefix_map[prefix] = pointer
            for index in later:
                content = optimized[index].get("content")
                if isinstance(content, str) and content.startswith(prefix) and len(pointer) < len(prefix):
                    optimized[index] = {**optimized[index], "content": pointer + content[len(prefix):]}

        aligned_count = 0
        for i, msg in enumerate(optimized):
            content = msg.get("content", "")
            if isinstance(content, str) and content and not content.startswith("[same prefix as"):
                aligned = self._align_token_boundary(content)
                if aligned != content:
                    optimized[i] = {**msg, "content": aligned}
                    aligned_count += 1

        tokens_after = count_tokens_messages(optimized, model)

        return KVOptimizationResult(
            messages=optimized,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            prefix_dedup_count=len(prefix_map),
            prefix_tokens_saved=tokens_before - tokens_after,
            token_boundary_aligned=aligned_count,
            transforms_applied=["kv_cache_optimization"],
            metadata={
                "prefix_map": prefix_map,
                "common_prefix_count": len(common_prefixes),
            },
        )

    def _extract_text_segments(
        self, messages: list[dict[str, Any]]
    ) -> list[tuple[int, str]]:
        """Extract text content from messages as (index, text) pairs."""
        segments: list[tuple[int, str]] = []
        for i, msg in enumerate(messages):
            content = msg.get("content", "")
            if isinstance(content, str) and content.strip():
                segments.append((i, content))
            elif isinstance(content, list):
                text_parts = [
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                text = " ".join(text_parts)
                if text.strip():
                    segments.append((i, text))
        return segments

    def _find_common_prefixes(self, segments: list[tuple[int, str]]) -> dict[str, set[int]]:
        """Count distinct source messages, even when many pairs share a prefix."""
        groups: dict[str, set[int]] = defaultdict(set)
        for (i, left), (j, right) in combinations(segments, 2):
            prefix = commonprefix((left, right))
            if len(prefix) >= self._min_prefix_bytes:
                groups[prefix].update((i, j))
        return {prefix: indices for prefix, indices in groups.items() if len(indices) >= self._min_occurrences}

    @staticmethod
    def _align_token_boundary(text: str) -> str:
        """Preserve the legacy alignment heuristic using its fixed encoding."""
        encoding = tiktoken.get_encoding("cl100k_base")
        first_tokens = encoding.encode_ordinary(text[:100])
        if not first_tokens:
            return text

        # Decode the first token and check if it matches the start of text
        first_token = encoding.decode([first_tokens[0]])
        if text.startswith(first_token):
            return text  # Already aligned

        # Not aligned — prepend a space to shift to next token boundary
        return " " + text

    def get_stats(self) -> dict[str, Any]:
        """Return optimization statistics."""
        return {
            "min_prefix_bytes": self._min_prefix_bytes,
            "min_occurrences": self._min_occurrences,
            "max_pointer_chars": self._max_pointer_chars,
        }
