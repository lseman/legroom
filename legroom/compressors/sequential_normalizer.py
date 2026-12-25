"""Explicitly lossy display normalization of number patterns.

Line locations, indices, and step/result numbers can be essential evidence.
The default preserves them. ``allow_lossy=True`` opts into pattern replacement
for display use; this utility does not store originals or provide CCR recovery.
It is not an automatic compression-pipeline stage.
"""

from __future__ import annotations

import re

# Keep log lines ahead of row labels so "Line 42" becomes "Line LN".
_REPLACEMENTS = (
    (re.compile(r"(\b\w[\w.]*\.\w+):\d+"), r"\1:LN"),
    (re.compile(r"\[\d+\]"), "[IDX]"),
    (re.compile(r"\b(step|iteration|iter|result|match|hit|found)\s+\d+\b", re.I), r"\1 IDX"),
    (re.compile(r"(\[line[:\s]+|Line\s+)\d+", re.I), r"\1LN"),
    (re.compile(r"\b(Row|Line|Item)\s+\d+\b", re.I), r"\1 IDX"),
)


class SeqNormalizeResult:
    """Result of sequential number normalization."""

    def __init__(
        self,
        text: str,
        normalized_count: int = 0,
        tokens_saved: int = 0,
    ) -> None:
        self.text = text
        self.normalized_count = normalized_count
        self.tokens_saved = tokens_saved


class SequentialNumberNormalizer:
    """Replace recognized number patterns only with explicit acceptance of loss.

    Pattern matching does not establish that a number is irrelevant or that
    multiple occurrences form a sequence. Source values cannot be recovered
    from the generic placeholders produced by the opt-in formatting path.
    """

    def normalize(
        self,
        text: str,
        *,
        backend: str = "openai",
        allow_lossy: bool = False,
    ) -> SeqNormalizeResult:
        """Preserve source unless lossy display formatting is requested."""
        if not isinstance(allow_lossy, bool):
            raise ValueError("allow_lossy must be boolean")
        if backend != "llama_cpp" or not allow_lossy:
            return SeqNormalizeResult(text=text)

        normalized = text
        total_normalized = 0
        for pattern, replacement in _REPLACEMENTS:
            normalized, count = pattern.subn(replacement, normalized)
            total_normalized += count

        # Estimate tokens saved (rough: each normalization saves ~1-3 tokens)
        tokens_saved = max(0, len(text) - len(normalized)) // 10 + total_normalized

        return SeqNormalizeResult(
            text=normalized,
            normalized_count=total_normalized,
            tokens_saved=tokens_saved,
        )
