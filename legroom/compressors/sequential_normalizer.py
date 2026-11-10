"""Explicitly lossy display normalization of number patterns.

Line locations, indices, and step/result numbers can be essential evidence.
The default preserves them. ``allow_lossy=True`` opts into pattern replacement
for display use; this utility does not store originals or provide CCR recovery.
It is not an automatic compression-pipeline stage.
"""

from __future__ import annotations

import re

# Pre-compiled regex patterns
# Line numbers: word:42 (grep results, file references)
_PATTERN_LINE = re.compile(
    r"(\b\w[\w.]*\.\w+):(\d+)"
)

# Array indices: [42]
_PATTERN_INDEX = re.compile(
    r"\[(\d+)\]"
)

# Step/iteration numbers: step 1, iteration 3
_PATTERN_STEP = re.compile(
    r"\b(step|iteration|iter)\s+(\d+)\b",
    re.IGNORECASE,
)

# Result numbers: result 1, match 3
_PATTERN_RESULT = re.compile(
    r"\b(result|match|hit|found)\s+(\d+)\b",
    re.IGNORECASE,
)

# Log line numbers: [line:42], Line 42
_PATTERN_LOG_LINE = re.compile(
    r"(?:\[line[:\s]+|Line\s+)(\d+)",
    re.IGNORECASE,
)

# Table row numbers: Row 1, Row 2
_PATTERN_ROW = re.compile(
    r"\b(Row|Line|Item)\s+(\d+)\b",
    re.IGNORECASE,
)

# Minimum number of sequential occurrences before normalization triggers.
# A single number like "port 8080" is NOT sequential.
_MIN_SEQ_LENGTH = 2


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
        protected_indices: set[int] | None = None,
        allow_lossy: bool = False,
    ) -> SeqNormalizeResult:
        """Preserve source unless lossy display formatting is requested.

        ``protected_indices`` remains accepted for compatibility. No source
        storage or message-level protection is performed by this utility.
        """
        if not isinstance(allow_lossy, bool):
            raise ValueError("allow_lossy must be boolean")
        if backend != "llama_cpp" or not allow_lossy:
            return SeqNormalizeResult(text=text)

        original = text
        normalized = text

        # Apply all normalization patterns in order
        patterns = [
            (self._normalize_line_numbers, "line"),
            (self._normalize_indices, "index"),
            (self._normalize_steps, "step"),
            (self._normalize_results, "result"),
            (self._normalize_log_lines, "log_line"),
            (self._normalize_rows, "row"),
        ]

        total_normalized = 0
        for pattern_fn, _name in patterns:
            normalized, count = pattern_fn(normalized)
            total_normalized += count

        if original == normalized:
            return SeqNormalizeResult(text=normalized, normalized_count=0)

        # Estimate tokens saved (rough: each normalization saves ~1-3 tokens)
        tokens_saved = max(0, len(original) - len(normalized)) // 10 + total_normalized

        return SeqNormalizeResult(
            text=normalized,
            normalized_count=total_normalized,
            tokens_saved=tokens_saved,
        )

    def _normalize_line_numbers(self, text: str) -> tuple[str, int]:
        """Normalize file line numbers: ``file.py:42`` → ``file.py:LN``.

        Matches grep-style output patterns like:
            src/main.py:42: def foo():
            tests/test.py:100: assert True
        """
        count = 0

        def replacer(m: re.Match) -> str:
            nonlocal count
            count += 1
            return f"{m.group(1)}:LN"

        return _PATTERN_LINE.sub(replacer, text), count

    def _normalize_indices(self, text: str) -> tuple[str, int]:
        """Normalize array indices: ``[42]`` → ``[IDX]``.

        Matches JSON array indices and Python list indices:
            [0]: "value"
            items[1]: "another"
        """
        count = 0

        def replacer(m: re.Match) -> str:
            nonlocal count
            count += 1
            return "[IDX]"

        return _PATTERN_INDEX.sub(replacer, text), count

    def _normalize_steps(self, text: str) -> tuple[str, int]:
        """Normalize step/iteration numbers: ``step 1`` → ``step IDX``."""
        count = 0

        def replacer(m: re.Match) -> str:
            nonlocal count
            count += 1
            return f"{m.group(1)} IDX"

        return _PATTERN_STEP.sub(replacer, text), count

    def _normalize_results(self, text: str) -> tuple[str, int]:
        """Normalize result/match numbers: ``result 1`` → ``result IDX``."""
        count = 0

        def replacer(m: re.Match) -> str:
            nonlocal count
            count += 1
            return f"{m.group(1)} IDX"

        return _PATTERN_RESULT.sub(replacer, text), count

    def _normalize_log_lines(self, text: str) -> tuple[str, int]:
        """Normalize log line references: ``[line:42]`` → ``[line:LN]``."""
        count = 0

        def replacer(m: re.Match) -> str:
            nonlocal count
            count += 1
            return m.group(0)[:m.start(1) - m.start(0)] + "LN"

        return _PATTERN_LOG_LINE.sub(replacer, text), count

    def _normalize_rows(self, text: str) -> tuple[str, int]:
        """Normalize row/item numbers: ``Row 1`` → ``Row IDX``."""
        count = 0

        def replacer(m: re.Match) -> str:
            nonlocal count
            count += 1
            return f"{m.group(1)} IDX"

        return _PATTERN_ROW.sub(replacer, text), count
