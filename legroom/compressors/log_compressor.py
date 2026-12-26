"""Log compressor — deduplicates and summarizes log entries.

Two complementary passes:

1. **Exact-run collapse**: consecutive runs of byte-identical lines
   (heartbeat / polling logs) are collapsed to the line plus a count.

2. **Pattern collapse** (structured logs): real log lines almost never
   repeat byte-for-byte — timestamps, request ids, and per-entity fields make
   every line unique, so exact-run collapse alone is a no-op on realistic
   logs. This pass parses the common
   ``[timestamp] LEVEL [tag] message key=value ...`` shape, groups lines by
   (level, tag, message core) with ``key=value`` fields and numbers masked,
   and replaces each group that recurs at least ``min_pattern_count`` times
   with one summary line that keeps the first timestamp and enumerates the
   observed field values.

Lines at a signal level (ERROR / WARN / FATAL / CRITICAL) are always kept
verbatim. Unstructured lines are only subject to exact-run collapse — the
pattern pass never guesses on text it cannot parse.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..analysis.query_relevance import query_evidence_indices
from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

# Levels whose lines are always preserved verbatim — they carry the signal.
_KEEP_LEVELS = frozenset(
    {"ALERT", "CRITICAL", "EMERG", "ERROR", "ERR", "FATAL", "WARN", "WARNING"}
)

# Optional leading timestamp token, an ALL-CAPS level word (optionally
# followed by a colon), then the message.
_LINE_RE = re.compile(r"^(?P<ts>\S+\s+)?(?P<level>[A-Z][A-Z0-9]{1,7})[:\s]+(?P<rest>\S.*)$")
# Full dates may contain a space, and Python logging adds " - logger - LEVEL - ".
_DATED_LINE_RE = re.compile(
    r"^(?P<ts>\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\]?)"
    r"\s+(?:-\s+)?(?:(?P<logger>[\w.\-]+)\s+-\s+)?"
    r"\[?(?P<level>[A-Z][A-Z0-9]{1,7})\]?(?:\s+-\s+|[:\s]+)(?P<rest>\S.*)$"
)
# Standalone numbers in the message, optionally followed by a unit. Digits in
# identifiers, versions, paths, dates and addresses are part of the message.
_NUM_RE = re.compile(
    r"(?<![\w.:/#-])\d+(?:\.\d+)?(?=(?:[mun]?s|%|[KMGT]?i?B)?(?!\w|[.:/-]\w))"
)
# key=value fields anywhere in the message.
_KV_RE = re.compile(r"([A-Za-z_][\w.]*)=(\S+)")
# Optional [tag] prefix of the message.
_TAG_RE = re.compile(r"\[([^\]]+)\]\s+")
_NUMERIC_RE = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class _StructuredLine:
    """A parsed structured log line."""

    index: int
    timestamp: str
    level: str
    tag: str
    core: str
    fields: tuple[tuple[str, str], ...]

    @property
    def signature(self) -> tuple[str, str, str]:
        """Identity for pattern grouping: level, tag, message core."""
        return (self.level, self.tag, self.core)


class LogCompressor:
    """Compresses log content by deduplicating repeated entries.

    Handles both byte-identical runs (``max_repeats``) and recurring
    structured patterns whose fields vary per line (``min_pattern_count``).
    """

    def __init__(
        self,
        max_repeats: int = 5,
        min_pattern_count: int = 3,
        max_enumerated_values: int = 8,
    ) -> None:
        self.max_repeats = max_repeats
        self.min_pattern_count = min_pattern_count
        self.max_enumerated_values = max_enumerated_values

    def compress(
        self, content: str, source_hint: str = "log", model: str = "gpt-4o",
        query_terms: set[str] | None = None,
    ) -> CompressOutput:
        """Compress log content."""
        lines = content.split("\n")
        if len(lines) < 10:
            return self._noop(content, model)

        relevant = query_evidence_indices(lines, query_terms or set())
        # Protect complete rows, including timestamp and field associations.
        protected = {lines[index] for index in relevant}
        # Pass 1: collapse consecutive runs of byte-identical lines.
        collapsed = list(self._collapse_exact_runs(lines, protected))
        # Pass 2: collapse recurring structured patterns (variable fields).
        collapsed = list(self._collapse_patterns(collapsed, protected))
        compressed = "\n".join(collapsed)

        tokens_before = count_tokens(content, model)
        tokens_after = count_tokens(compressed, model)
        if tokens_after >= tokens_before:
            # Never inflate — e.g. short logs where summaries cost as much
            # as the originals.
            return self._noop(content, model)

        return CompressOutput(
            compressed=compressed,
            original_token_count=tokens_before,
            compressed_token_count=tokens_after,
            strategy="log_compressor",
        )

    @staticmethod
    def _noop(content: str, model: str) -> CompressOutput:
        return CompressOutput(
            compressed=content,
            original_token_count=count_tokens(content, model),
            compressed_token_count=count_tokens(content, model),
            strategy="log_compressor",
        )

    def _collapse_exact_runs(self, lines: list[str], protected: set[str] | None = None) -> list[str]:
        """Collapse consecutive runs of identical lines longer than max_repeats."""
        result: list[str] = []
        protected = protected or set()
        i = 0
        n = len(lines)
        while i < n:
            j = i
            while j < n and lines[j] == lines[i]:
                j += 1
            run_length = j - i
            parsed = self._parse_line(lines[i], i)
            keep = lines[i] in protected or (parsed is not None and parsed.level in _KEEP_LEVELS)
            if run_length > self.max_repeats and not keep:
                result.append(lines[i])
                result.append(f"... (repeated {run_length} times)")
            else:
                result.extend(lines[i:j])
            i = j
        return result

    def _collapse_patterns(self, lines: list[str], protected: set[str] | None = None) -> list[str]:
        """Collapse recurring structured patterns into summary lines.

        Each pattern group of size >= min_pattern_count is replaced by a
        single summary line at the position of its first occurrence; later
        occurrences are dropped. Signal-level and unstructured lines pass
        through untouched.
        """
        parsed: list[_StructuredLine | None] = [
            self._parse_line(line, i) for i, line in enumerate(lines)
        ]

        groups: dict[tuple[str, str, str], list[_StructuredLine]] = {}
        protected = protected or set()
        for sl in parsed:
            if sl is None or sl.level in _KEEP_LEVELS or lines[sl.index] in protected:
                continue
            groups.setdefault(sl.signature, []).append(sl)

        replacement: dict[int, str] = {}
        dropped: set[int] = set()
        for members in groups.values():
            if len(members) < self.min_pattern_count:
                continue
            replacement[members[0].index] = self._format_summary(members)
            dropped.update(m.index for m in members[1:])

        result: list[str] = []
        for i, line in enumerate(lines):
            if i in dropped:
                continue
            result.append(replacement.get(i, line))
        return result

    def _parse_line(self, line: str, index: int) -> _StructuredLine | None:
        """Parse one line; return None when it does not look structured."""
        m = _DATED_LINE_RE.match(line) or _LINE_RE.match(line)
        if m is None:
            return None
        rest = m.group("rest")
        tag = m.groupdict().get("logger") or ""
        tag_m = _TAG_RE.match(rest)
        if tag_m is not None:
            tag = f"{tag}] [{tag_m.group(1)}" if tag else tag_m.group(1)
            rest = rest[tag_m.end() :]
        fields = [(m.group(1), m.group(2)) for m in _KV_RE.finditer(rest)]
        core = _WS_RE.sub(" ", _KV_RE.sub(" ", rest)).strip()
        # A literal placeholder in the source would be ambiguous.
        if "{" not in core:
            numbers: list[tuple[str, str]] = []

            def mask(match: re.Match[str]) -> str:
                numbers.append((f"{{{len(numbers) + 1}}}", match.group()))
                return numbers[-1][0]

            core = _NUM_RE.sub(mask, core)
            fields = [*numbers, *fields]
        return _StructuredLine(
            index=index,
            timestamp=(m.group("ts") or "").strip(),
            level=m.group("level"),
            tag=tag,
            core=core,
            fields=tuple(fields),
        )

    def _format_summary(self, members: list[_StructuredLine]) -> str:
        """Render a pattern group as one summary line."""
        first = members[0]
        # Field values across the group, in first-seen key order.
        field_values: dict[str, dict[str, None]] = {}
        for m in members:
            for key, value in m.fields:
                field_values.setdefault(key, {})[value] = None
        core = first.core
        for key in [key for key in field_values if key.startswith("{")]:
            if len(field_values[key]) == 1:
                core = core.replace(key, next(iter(field_values.pop(key))))
        head = f"[{len(members)}x] "
        if first.timestamp:
            head += f"{first.timestamp} "
        head += first.level
        if first.tag:
            head += f" [{first.tag}]"
        if core:
            head += f" {core}"
        parts = [head]
        for key, values in field_values.items():
            distinct = list(values)
            if len(distinct) == 1:
                parts.append(f"{key}={distinct[0]}")
            else:
                shown = ",".join(distinct[: self.max_enumerated_values])
                extra = len(distinct) - self.max_enumerated_values
                if extra > 0:
                    # Outliers are often the point of a numeric field.
                    if all(_NUMERIC_RE.fullmatch(value) for value in distinct):
                        low, high = min(distinct, key=float), max(distinct, key=float)
                        shown += f" (+{extra} more, {low} to {high})"
                    else:
                        shown += f" (+{extra} more)"
                parts.append(f"{key}={shown}")
        return " ".join(parts)
