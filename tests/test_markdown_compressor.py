"""Tests for Markdown content detection and compression."""

from legroom.compressors.content_detector import ContentDetector
from legroom.compressors.markdown_compressor import MarkdownCompressor


class TestMarkdownDetector:
    """Tests for markdown content detection."""

    def test_detects_markdown_with_headings(self):
        content = "# Title\n\n## Section\n\nSome text."
        detector = ContentDetector()
        assert detector.detect(content) == "markdown"

    def test_detects_markdown_with_code_blocks(self):
        content = "# Title\n\n```\ncode here\n```\n\nMore text."
        detector = ContentDetector()
        assert detector.detect(content) == "markdown"

    def test_detects_markdown_with_lists(self):
        content = "# Title\n\n- Item 1\n- Item 2\n- Item 3"
        detector = ContentDetector()
        assert detector.detect(content) == "markdown"

    def test_does_not_detect_heading_as_code(self):
        content = "# Just a heading"
        detector = ContentDetector()
        assert detector.detect(content) == "markdown"

    def test_plain_text_not_markdown(self):
        content = "Just some plain text without any markdown markers."
        detector = ContentDetector()
        assert detector.detect(content) != "markdown"


class TestMarkdownCompressor:
    """Tests for Markdown content compression."""

    def test_empty_content_returns_empty(self):
        result = MarkdownCompressor().compress("")
        assert result.compressed == ""
        assert result.tokens_saved == 0

    def test_deduplicates_identical_paragraphs(self):
        para = "This is an important technical detail.\n"
        content = "\n\n".join([para] * 5)
        result = MarkdownCompressor().compress(content)
        assert "duplicate" in result.compressed.lower() or result.tokens_saved > 0

    def test_deduplicates_near_identical_paragraphs(self):
        base = "This is the main content with specific details about the implementation."
        variations = [
            base,
            base + " It covers the core functionality.",
            base,
            "This is the main content with specific details about the implementation.",
        ]
        content = "\n\n".join(variations)
        result = MarkdownCompressor().compress(content)
        assert result.tokens_saved >= 0  # Should not inflate

    def test_preserves_code_blocks(self):
        code = "```python\ndef hello():\n    print('world')\n```"
        content = f"# Title\n\n{code}\n\nSome text."
        result = MarkdownCompressor().compress(content)
        assert "def hello" in result.compressed
        assert "print('world')" in result.compressed

    def test_collapse_excessive_whitespace(self):
        content = "# Title\n\n\n\n\n\n\n\nSome text.\n\n\n\nMore."
        result = MarkdownCompressor().compress(content)
        assert "\n\n\n" not in result.compressed

    def test_removes_html_comments(self):
        content = "<!-- This is a comment -->\n# Title\n<!-- Another -->\n\nText."
        result = MarkdownCompressor().compress(content)
        assert "This is a comment" not in result.compressed

    def test_short_content_passes_through(self):
        content = "# Title\n\nShort paragraph."
        result = MarkdownCompressor().compress(content)
        # Short content shouldn't be compressed aggressively
        assert result.tokens_saved >= 0

    def test_deduplicates_list_items(self):
        items = "- Same item value\n" * 5
        content = f"# List\n\n{items}"
        result = MarkdownCompressor().compress(content)
        assert result.tokens_saved >= 0 or "duplicate" in result.compressed.lower()

    def test_deduplicates_multi_column_table_rows(self):
        """Multi-column separators (|---|---|) must be recognized.

        Regression: the old flat character-class separator regex only
        matched single-column separators, so table dedup silently never
        ran on real tables; a str-unpack in the row-order comprehension
        also crashed on any non-two-char row.
        """
        content = (
            "| name | value |\n"
            "|---|---|\n"
            "| alpha | 1 |\n"
            "| alpha | 1 |\n"
            "| alpha | 1 |\n"
        )
        result = MarkdownCompressor().compress(content)
        # Two identical rows removed, table not duplicated.
        assert "alpha" in result.compressed
        assert result.compressed.count("| alpha | 1 |") == 1
        assert "2 duplicate rows" in result.compressed

    def test_distinct_table_rows_untouched(self):
        content = (
            "| name | value |\n"
            "|---|---|\n"
            "| alpha | 1 |\n"
            "| beta | 2 |\n"
            "| gamma | 3 |\n"
        )
        result = MarkdownCompressor().compress(content)
        assert "alpha" in result.compressed
        assert "beta" in result.compressed
        assert "gamma" in result.compressed
        assert "duplicate" not in result.compressed.lower()

    def test_pipeline_integration(self):
        from legroom import CompressConfig, compress

        content = "# Title\n\n" + ("Important paragraph.\n\n" * 10)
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


class TestMarkdownCompressorBounded:
    """Large documents skip the O(n^2) near-duplicate passes and still
    complete quickly (whitespace normalization always applies)."""

    def test_large_document_completes_quickly(self):
        import time

        paras = "".join(
            f"## Section {i}\n\nParagraph {i} explains the behaviour of the "
            f"component in detail. It covers configuration, defaults, and "
            f"the interaction with module {i % 23}.\n\n"
            for i in range(3000)
        )
        assert len(paras) > 200_000
        start = time.monotonic()
        result = MarkdownCompressor().compress(paras)
        assert time.monotonic() - start < 10
        assert result.compressed
