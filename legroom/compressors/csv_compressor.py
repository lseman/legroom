"""CSV/Tabular compressor — deduplicates and summarizes tabular data.

Strategies:
1. **Row deduplication** — removes identical or near-identical rows.
2. **Column header normalization** — keeps header once, summarizes column names.
3. **Value compression** — truncates long string values, shortens numeric precision.
4. **Group summary** — for large identical groups, shows count + one sample row.
"""

from __future__ import annotations

import csv
import io
import re
from difflib import SequenceMatcher

from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# Detect CSV-like content: lines with pipe/tab/commas and at least 3 columns
_PIPE_DELIMITED = re.compile(r"^\|.*\|.+$", re.MULTILINE)
_TSV = re.compile(r"^[\t].*[\t].+$", re.MULTILINE)
_CSV_HEADER = re.compile(r"^[a-zA-Z_][\w\s,.-]*$,")
_MARKDOWN_TABLE = re.compile(r"^\|.*\|\s*$", re.MULTILINE)


class CSVCompressor:
    """Compresses CSV/tabular content by deduplicating rows and compressing values."""

    def __init__(
        self,
        min_rows_for_dedup: int = 5,
        near_dup_threshold: float = 0.9,
        max_unique_samples: int = 3,
        max_value_chars: int = 40,
    ) -> None:
        self.min_rows_for_dedup = min_rows_for_dedup
        self.near_dup_threshold = near_dup_threshold
        self.max_unique_samples = max_unique_samples
        self.max_value_chars = max_value_chars

    def compress(
        self, content: str, source_hint: str = "csv", model: str = "gpt-4o"
    ) -> CompressOutput:
        """Compress CSV/tabular content."""
        stripped = content.strip()
        if not stripped:
            return CompressOutput(
                compressed="",
                original_token_count=0,
                compressed_token_count=0,
                strategy="csv_compressor",
            )

        tokens_before = count_tokens(content, model)

        # Step 1: Detect delimiter and parse rows
        delimiter, header, rows = self._parse_table(stripped)
        if header is None or rows is None:
            # Not recognizable tabular data — return as-is
            return CompressOutput(
                compressed=stripped,
                original_token_count=tokens_before,
                compressed_token_count=tokens_before,
                strategy="csv_compressor",
            )

        if len(rows) < self.min_rows_for_dedup:
            return CompressOutput(
                compressed=stripped,
                original_token_count=tokens_before,
                compressed_token_count=tokens_before,
                strategy="csv_compressor",
            )

        # Step 2: Group and deduplicate rows
        result = self._deduplicate_rows(header, rows, delimiter)

        tokens_after = count_tokens(result, model)

        return CompressOutput(
            compressed=result,
            original_token_count=tokens_before,
            compressed_token_count=tokens_after,
            strategy="csv_compressor",
        )

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    def _parse_table(
        self, content: str
    ) -> tuple[str, list[str] | None, list[list[str]] | None]:
        """Detect table format and parse into header + rows."""
        lines = content.split("\n")
        non_empty = [line.strip() for line in lines if line.strip()]

        if len(non_empty) < 2:
            return ("", [], None)

        # Detect format
        first = non_empty[0]
        header = None
        rows: list[list[str]] = []
        delimiter = ","

        if "|" in first:
            # Pipe-delimited or Markdown table
            delimiter = "|"
            # Strip leading/trailing pipes
            header = [h.strip() for h in first.strip("|").split("|")]
            for line in non_empty[1:]:
                if re.match(r"^\|[\s\-:]+\|$", line.strip()):
                    continue  # Skip separator row in Markdown tables
                if "|" in line:
                    row = [c.strip() for c in line.strip("|").split("|")]
                    rows.append(row)
        elif "\t" in first and any("\t" in line for line in non_empty[1:4]):
            # TSV
            delimiter = "\t"
            header = first.split("\t")
            for line in non_empty[1:]:
                rows.append(line.split("\t"))
        else:
            # CSV — try to parse with csv module
            try:
                reader = csv.reader(io.StringIO(content))
                all_rows_list = list(reader)
                if len(all_rows_list) >= 2:
                    header = all_rows_list[0]
                    rows = all_rows_list[1:]
                    # Filter out empty rows
                    rows = [r for r in rows if r and any(c.strip() for c in r)]
            except csv.Error:
                # Fall back to simple comma split
                header = [h.strip() for h in first.split(",")]
                for line in non_empty[1:]:
                    rows.append([c.strip() for c in line.split(",")])

        if header and rows:
            return (delimiter, header, rows)
        return ("", [], None)

    # ------------------------------------------------------------------
    # Row deduplication
    # ------------------------------------------------------------------

    def _deduplicate_rows(
        self, header: list[str], rows: list[list[str]], delimiter: str
    ) -> str:
        """Deduplicate rows and produce compressed output."""
        # Normalize row values for comparison
        normalized: list[tuple[str, list[str]]] = []
        for row in rows:
            # Pad or trim to header length
            row = row[: len(header)] if len(row) > len(header) else row + [""] * (
                len(header) - len(row)
            )
            key = self._row_key(row)
            normalized.append((key, row))

        # Group by key
        groups: dict[str, list[list[str]]] = {}
        for key, row in normalized:
            groups.setdefault(key, []).append(row)

        # Separate unique rows from duplicates
        unique_rows: list[list[str]] = []
        # (representative row, count, samples)
        duplicate_groups: list[tuple[list[str], int, list[list[str]]]] = []
        total_duplicate_rows = 0

        for group_rows in groups.values():
            if len(group_rows) <= 1:
                unique_rows.extend(group_rows)
            else:
                total_duplicate_rows += len(group_rows) - 1
                # Take samples (first row is the representative)
                samples: list[list[str]] = []
                seen: set[str] = set()
                for r in group_rows:
                    row_str = ",".join(r)
                    if row_str not in seen and len(samples) < self.max_unique_samples:
                        seen.add(row_str)
                        samples.append(r)
                duplicate_groups.append((group_rows[0], len(group_rows), samples))

        # Build output
        lines = [delimiter.join(h for h in header)]

        for row in unique_rows:
            lines.append(self._format_row(row, header))

        for representative, count, samples in duplicate_groups:
            if count <= self.max_unique_samples:
                # Few enough duplicates to list individually
                for r in samples:
                    lines.append(self._format_row(r, header))
            else:
                # Many duplicates — show one representative + count
                sample_str = self._format_row(samples[0] if samples else representative, header)
                lines.append(f"... ({count} similar rows, sample: {sample_str})")

        if total_duplicate_rows > 0:
            lines.insert(0, f"[{total_duplicate_rows} duplicate rows removed]")

        return "\n".join(lines)

    def _row_key(self, row: list[str]) -> str:
        """Create a comparison key for a row (compressed values)."""
        return "|".join(self._compress_value(v) for v in row)

    def _compress_value(self, value: str) -> str:
        """Compress a single cell value for comparison."""
        if not value:
            return ""
        value = value.strip()
        if len(value) > self.max_value_chars:
            return value[: self.max_value_chars // 2] + "..." + value[-self.max_value_chars // 3 :]
        return value.lower()

    def _format_row(self, row: list[str], header: list[str]) -> str:
        """Format a row for output, compressing long values."""
        formatted = []
        for i, val in enumerate(row):
            if i < len(header):
                compressed = self._compress_value(val)
                formatted.append(compressed)
            else:
                formatted.append(val)
        return "|".join(formatted)

    # ------------------------------------------------------------------
    # Similarity helper (for near-duplicate rows)
    # ------------------------------------------------------------------

    def _similarity(self, a: str, b: str) -> float:
        """Compute string similarity (0.0 = different, 1.0 = identical)."""
        a_clean = a.lower().strip()
        b_clean = b.lower().strip()
        if a_clean == b_clean:
            return 1.0
        if len(a_clean) < 5 or len(b_clean) < 5:
            return 0.0
        return SequenceMatcher(None, a_clean, b_clean).ratio()
