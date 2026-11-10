"""Tests for CSV/Tabular content detection and compression."""

from legroom.compressors.content_detector import ContentDetector
from legroom.compressors.csv_compressor import CSVCompressor


class TestCSVDetector:
    """Tests for CSV/tabular content detection."""

    def test_detects_pipe_delimited(self):
        content = "| Name | Age |\n|------|-----|\n| Alice | 30 |\n| Bob | 25 |"
        detector = ContentDetector()
        assert detector.detect(content) == "csv"

    def test_detects_comma_delimited(self):
        content = "name,age,city\nAlice,30,NYC\nBob,25,LA\nCharlie,35,SF"
        detector = ContentDetector()
        assert detector.detect(content) == "csv"

    def test_detects_tsv(self):
        content = "name\tage\tcity\nAlice\t30\tNYC\nBob\t25\tLA"
        detector = ContentDetector()
        assert detector.detect(content) == "csv"

    def test_does_not_detect_single_column(self):
        content = "name\nAlice\nBob"
        detector = ContentDetector()
        assert detector.detect(content) != "csv"

    def test_does_not_detect_plain_text(self):
        content = "Just some regular text with commas, but not tabular."
        detector = ContentDetector()
        assert detector.detect(content) != "csv"


class TestCSVCompressor:
    """Tests for CSV/tabular content compression."""

    def test_empty_content_returns_empty(self):
        result = CSVCompressor().compress("")
        assert result.compressed == ""
        assert result.tokens_saved == 0

    def test_deduplicates_identical_rows(self):
        header = "Name,Age,City"
        rows = "Alice,30,NYC\n" * 10
        content = f"{header}\n{rows}"
        result = CSVCompressor().compress(content)
        # Should compress duplicate rows
        assert "duplicate" in result.compressed.lower() or result.tokens_saved > 0

    def test_compresses_long_values(self):
        header = "Name|Description"
        long_val = "x" * 100
        content = f"{header}\n| Test | {long_val} |" * 3
        result = CSVCompressor().compress(content)
        # Even malformed/unsupported table layouts must retain full evidence.
        assert long_val in result.compressed

    def test_preserves_unique_rows(self):
        content = "Name|Age\nAlice|30\nBob|25\nCharlie|35"
        result = CSVCompressor().compress(content)
        assert "Alice" in result.compressed
        assert "Bob" in result.compressed
        assert "Charlie" in result.compressed

    def test_small_tables_pass_through(self):
        content = "Name|Age\nAlice|30\nBob|25"
        result = CSVCompressor().compress(content)
        assert result.tokens_saved >= 0

    def test_comma_delimited(self):
        header = "id,name,value"
        rows = f"1,data,{100}\n" * 10
        content = f"{header}\n{rows}"
        result = CSVCompressor().compress(content)
        assert result.tokens_saved >= 0

    def test_tsv_format(self):
        header = "id\tname\tvalue"
        rows = f"1\tdata\t{100}\n" * 10
        content = f"{header}\n{rows}"
        result = CSVCompressor().compress(content)
        assert result.tokens_saved >= 0

    def test_pipeline_integration(self):
        from legroom import CompressConfig, compress

        content = "id|name|value\n" + "|1|test|" * 15
        messages = [{"role": "assistant", "content": content}]
        result = compress(
            messages,
            config=CompressConfig(
                output_shaping=False,
                cache_align_enabled=False,
                cross_turn_dedup_enabled=False,
                read_lifecycle_enabled=False,
                ccr_enabled=False,
            ),
        )
        assert result.tokens_saved >= 0


def _records(content, delimiter=","):
    import csv
    import io

    return list(csv.reader(io.StringIO(content, newline=""), delimiter=delimiter, strict=True))


def _table_text(header, rows, delimiter=","):
    import csv
    import io

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def test_packed_csv_round_trips_complete_cells_order_and_duplicate_counts():
    from legroom.compressors.csv_compressor import expand_table

    header = ["account", "name", "amount", "notes"]
    fixed = "Complete policy: never rotate K73; preserve all exact values. " * 8
    rows = [[fixed, "ALPHA" if i % 2 else "alpha", "001234.45000000000000001", f"entry_{i}, quoted \"value\"\r\n東京"] for i in range(20)]
    rows[7:7] = [rows[6], rows[6], rows[6]]
    content = _table_text(header, rows)
    result = CSVCompressor(max_value_chars=5, max_unique_samples=1).compress(content)
    assert result.tokens_saved > 0
    assert result.metadata["representation"] == "matrix_v1"
    assert _records(expand_table(result.compressed)) == [header, *rows]
    assert fixed in result.compressed


def test_duplicate_headers_and_empty_cell_strings_round_trip_by_position():
    from legroom.compressors.csv_compressor import expand_table

    header = ["id", "id", "notes"]
    rows = [[str(i), "" if i % 2 else "CaseSensitive", "important exact evidence " * 20] for i in range(15)]
    content = _table_text(header, rows)
    result = CSVCompressor().compress(content)
    assert _records(expand_table(result.compressed)) == [header, *rows]


def test_tsv_and_pipe_data_keep_original_cell_values_and_delimiter():
    from legroom.compressors.csv_compressor import expand_table

    for delimiter in ("\t", "|"):
        header = ["id", "note", "policy"]
        rows = [[str(i), " full CaseSensitive value ", "Read-only replica policy " * 10] for i in range(12)]
        content = _table_text(header, rows, delimiter)
        result = CSVCompressor().compress(content)
        assert result.tokens_saved > 0
        assert _records(expand_table(result.compressed), delimiter) == [header, *rows]


def test_malformed_ragged_or_blank_records_pass_through_without_repair():
    cases = [
        "id,name,state\n1,ALPHA,ready,EXTRA\n" * 6,
        'id,name,state\n1,"unclosed field,ready\n',
        "id,name,state\n1,ALPHA,ready\n\n2,BETA,ready\n",
        " Name|Age|City\n" + "| Alice | 30 | NYC |\n" * 10,
    ]
    for content in cases:
        assert CSVCompressor().compress(content).compressed == content


def test_matrix_expansion_limits_and_shape_validation():
    import json

    import pytest

    from legroom.compressors.csv_compressor import expand_table

    base = {"_legroom_table": 1, "delimiter": ",", "header": ["id", "name"],
            "rows": [{"repeat": 1000, "values": ["1", "ExactName"]}]}
    with pytest.raises(ValueError, match="row limit"):
        expand_table(json.dumps(base), max_rows=10)
    with pytest.raises(ValueError, match="character limit"):
        expand_table(json.dumps(base), max_output_chars=100)
    malformed = {**base, "columns": [0, 0]}
    with pytest.raises(ValueError, match="exactly once"):
        expand_table(json.dumps(malformed))
    with pytest.raises(ValueError, match="width"):
        expand_table(json.dumps({**base, "rows": [["missing second cell"]]}))
    assert expand_table("unrecognized content") == "unrecognized content"


def test_pipeline_preserves_literal_escape_sequences_in_structured_cells():
    from legroom import CompressConfig, compress, expand_table

    rows = [[str(i), "\x1b[31mThis escape is data\x1b[0m", "Exact policy evidence " * 12] for i in range(15)]
    source = _table_text(["id", "literal", "policy"], rows)
    result = compress([
        {"role": "tool", "tool_call_id": "table", "content": source},
        {"role": "user", "content": "Review these records."},
    ], config=CompressConfig(protect_recent=0, cross_turn_dedup_enabled=False))
    assert _records(expand_table(result.messages[0]["content"])) == _records(source)
    assert result.tokens_saved > 0


def test_pipeline_routes_quoted_multiline_csv_without_losing_records():
    from legroom import CompressConfig, compress, expand_table

    rows = [[str(i), "first line\nsecond line", "Complete preserved policy " * 15] for i in range(12)]
    source = _table_text(["id", "note", "policy"], rows)
    assert ContentDetector().detect(source) == "csv"
    result = compress([
        {"role": "tool", "tool_call_id": "table", "content": source},
        {"role": "user", "content": "Review the records."},
    ], config=CompressConfig(protect_recent=0, cross_turn_dedup_enabled=False))
    assert _records(expand_table(result.messages[0]["content"])) == _records(source)
    assert result.tokens_saved > 0


def test_versioned_csv_export_round_trips_through_the_full_pipeline():
    import json
    from pathlib import Path

    from legroom import compress, expand_table
    from legroom.analysis.evaluation import EvaluationSuite

    root = Path(__file__).parents[1]
    document = json.loads((root / "benchmarks/fixtures/csv_cell_evidence.json").read_text())
    result = compress(document["messages"])
    assert _records(expand_table(result.messages[2]["content"])) == _records(document["messages"][2]["content"])
    suite = EvaluationSuite.load(root / "benchmarks/suite-v1.json")
    fixture = next(value for value in suite.fixtures if value.name == "csv_cell_evidence")
    assert suite.evaluator.evaluate(fixture, result.messages).passed
    assert result.tokens_saved > 0


def test_repeated_row_selection_uses_actual_compact_serialization_cost():
    import json

    from legroom.analysis.tokenizer import count_tokens
    from legroom.compressors.csv_compressor import expand_table, parse_table

    for delimiter in (",", "\t", "|"):
        source = delimiter.join(("label", "category")) + "\n" + "".join(
            delimiter.join(("alpha beta" if group % 2 == 0 else "gamma delta",
                            "historical archival observation category")) + "\n"
            for group in range(10) for _ in range(3)
        )
        result = CSVCompressor().compress(source)
        matrix = json.loads(result.compressed)
        assert len(matrix['rows']) == 10
        assert all(row['repeat'] == 3 for row in matrix['rows'])
        assert parse_table(expand_table(result.compressed)) == parse_table(source)
        # The prior spaced-JSON estimate left these three-row runs literal.
        literal = {**matrix, 'rows': [row['values'] for row in matrix['rows']
                                     for _ in range(row['repeat'])]}
        old = json.dumps(literal, ensure_ascii=False, separators=(',', ':'))
        assert count_tokens(result.compressed) < count_tokens(old)
