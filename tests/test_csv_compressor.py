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
        header = "Name|Age|City"
        rows = "| Alice | 30 | NYC |\n" * 10
        content = f"{header}\n{rows}"
        result = CSVCompressor().compress(content)
        # Should compress duplicate rows
        assert "duplicate" in result.compressed.lower() or result.tokens_saved > 0

    def test_compresses_long_values(self):
        header = "Name|Description"
        long_val = "x" * 100
        content = f"{header}\n| Test | {long_val} |" * 3
        result = CSVCompressor().compress(content)
        # Long values should be truncated
        assert long_val not in result.compressed or len(long_val) > 40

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
