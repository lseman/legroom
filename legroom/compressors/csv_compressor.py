"""Lossless cell-level compression for rectangular CSV, TSV, and pipe tables."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from ..analysis.tokenizer import count_tokens
from .compressor_registry import CompressOutput
from .markdown_compressor import MarkdownCompressor

_DELIMITERS = (",", "\t", "|")


def _write_table(delimiter: str, header: list[str], rows: list[list[str]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def expand_table(
    content: str, *, max_rows: int = 100_000, max_output_chars: int = 16 * 1024 * 1024,
) -> str:
    """Restore a version-1 matrix to delimited text with the exact parsed cells.

    Record quoting and line endings are canonicalized; cell strings, header order,
    row order, and multiplicity remain exact. Other content passes through.
    Expansion limits bound repeated-row and constant-column amplification.
    """
    if max_rows < 1 or max_output_chars < 1:
        raise ValueError("table expansion limits must be positive")
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        return content
    if not isinstance(data, dict) or "_legroom_table" not in data:
        return content
    if type(data["_legroom_table"]) is not int or data["_legroom_table"] != 1:
        raise ValueError("unsupported table encoding")
    delimiter, header = data.get("delimiter"), data.get("header")
    if delimiter not in _DELIMITERS or not isinstance(header, list) or len(header) < 2 or not all(isinstance(value, str) for value in header):
        raise ValueError("invalid table header or delimiter")
    fixed = data.get("fixed", {})
    if not isinstance(fixed, dict) or any(
        not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key
        or not 0 <= int(key) < len(header) or not isinstance(value, str)
        for key, value in fixed.items()
    ):
        raise ValueError("invalid fixed table columns")
    columns = data.get("columns", [index for index in range(len(header)) if str(index) not in fixed])
    if not isinstance(columns, list) or any(type(index) is not int for index in columns):
        raise ValueError("invalid varying table columns")
    if len(set(columns)) != len(columns) or set(columns) & {int(key) for key in fixed} or set(columns) | {int(key) for key in fixed} != set(range(len(header))):
        raise ValueError("table columns must cover the header exactly once")
    encoded = data.get("rows")
    if not isinstance(encoded, list):
        raise ValueError("table rows must be an array")
    rows: list[list[str]] = []
    # Count actual quoting overhead before materializing repeated rows.
    size = len(_write_table(delimiter, header, []))
    if size > max_output_chars:
        raise ValueError("expanded table exceeds character limit")
    for entry in encoded:
        count, values = 1, entry
        if isinstance(entry, dict):
            if set(entry) != {"repeat", "values"} or type(entry["repeat"]) is not int or entry["repeat"] < 2:
                raise ValueError("invalid repeated table row")
            count, values = entry["repeat"], entry["values"]
        if not isinstance(values, list) or len(values) != len(columns) or not all(isinstance(value, str) for value in values):
            raise ValueError("table row width or value type is invalid")
        if len(rows) + count > max_rows:
            raise ValueError("expanded table exceeds row limit")
        row = [fixed.get(str(index), "") for index in range(len(header))]
        for index, value in zip(columns, values, strict=True):
            row[index] = value
        size += count * len(_write_table(delimiter, row, []))
        if size > max_output_chars:
            raise ValueError("expanded table exceeds character limit")
        rows.extend(list(row) for _ in range(count))
    return _write_table(delimiter, header, rows)


def parse_table(content: str) -> tuple[str, list[str] | None, list[list[str]] | None]:
    candidates: list[tuple[str, list[str], list[list[str]]]] = []
    for delimiter in _DELIMITERS:
        try:
            records = list(csv.reader(io.StringIO(content, newline=""), delimiter=delimiter, strict=True))
        except csv.Error:
            continue
        if len(records) < 2 or len(records[0]) < 2 or any(len(row) != len(records[0]) for row in records[1:]):
            continue
        candidates.append((delimiter, records[0], records[1:]))
    return max(candidates, key=lambda value: len(value[1])) if candidates else ("", None, None)

class CSVCompressor:
    """Factor complete cell strings without sampling, rounding, or case folding.

    Legacy constructor tuning arguments remain accepted for compatibility, but
    never permit cell truncation or approximate row merging. Matrices factor
    constants by zero-based column index and preserve consecutive duplicate runs.
    """

    def __init__(
        self, min_rows_for_dedup: int = 5, near_dup_threshold: float = 0.9,
        max_unique_samples: int = 3, max_value_chars: int = 40,
    ) -> None:
        if min_rows_for_dedup < 1:
            raise ValueError("min_rows_for_dedup must be positive")
        self.min_rows_for_dedup = min_rows_for_dedup
        self.near_dup_threshold = near_dup_threshold
        self.max_unique_samples = max_unique_samples
        self.max_value_chars = max_value_chars

    def compress(self, content: str, source_hint: str = "csv", model: str = "gpt-4o") -> CompressOutput:
        before = count_tokens(content, model)
        # Bordered Markdown cells use different escaping/quoting semantics;
        # retain their source via the dedicated Markdown implementation.
        if content.lstrip().startswith("|"):
            markdown = MarkdownCompressor().compress(content, model=model)
            markdown.strategy = "csv_compressor"
            return markdown
        delimiter, header, rows = parse_table(content)
        if header is None or rows is None or len(rows) < self.min_rows_for_dedup:
            return CompressOutput(content, before, before, "csv_compressor")
        fixed = {str(index): rows[0][index] for index in range(len(header))
                 if all(row[index] == rows[0][index] for row in rows[1:])}
        columns = [index for index in range(len(header)) if str(index) not in fixed]
        varying = [[row[index] for index in columns] for row in rows]
        encoded: list[Any] = []
        index = 0
        while index < len(varying):
            end = index + 1
            while end < len(varying) and varying[end] == varying[index]:
                end += 1
            run = {"repeat": end - index, "values": varying[index]}
            literal = varying[index:end]
            if end - index > 1 and count_tokens(json.dumps(run, ensure_ascii=False, separators=(",", ":")), model) < count_tokens(json.dumps(literal, ensure_ascii=False, separators=(",", ":")), model):
                encoded.append(run)
            else:
                encoded.extend(literal)
            index = end
        matrix: dict[str, Any] = {
            "_legroom_table": 1, "delimiter": delimiter, "header": header,
            "columns": columns, "rows": encoded,
        }
        if fixed:
            matrix["fixed"] = fixed
        packed = json.dumps(matrix, ensure_ascii=False, separators=(",", ":"))
        canonical = _write_table(delimiter, header, rows)
        result = min((content, canonical, packed), key=lambda value: count_tokens(value, model))
        after = count_tokens(result, model)
        representation = "matrix_v1" if result == packed else "delimited"
        return CompressOutput(result, before, after, "csv_compressor", metadata={"representation": representation})
