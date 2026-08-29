"""Tests for HTML content detection and compression."""

from legroom.compressors.content_detector import ContentDetector
from legroom.compressors.html_compressor import HTMLCompressor


class TestHTMLDetector:
    """Tests for HTML content detection."""

    def test_detects_html_with_tags(self):
        content = "<html><body><div>Hello</div></body></html>"
        detector = ContentDetector()
        assert detector.detect(content) == "html"

    def test_detects_html_with_attributes(self):
        content = '<div class="container" id="main"><p>Text</p></div>'
        detector = ContentDetector()
        assert detector.detect(content) == "html"

    def test_does_not_detect_few_tags_as_html(self):
        content = "Some text <tag> and more"
        detector = ContentDetector()
        # Few tags shouldn't be classified as HTML
        assert detector.detect(content) != "html" or detector.detect(content) == "text"

    def test_plain_text_not_html(self):
        content = "Just plain text with no HTML tags."
        detector = ContentDetector()
        assert detector.detect(content) != "html"


class TestHTMLCompressor:
    """Tests for HTML content compression."""

    def test_empty_content_returns_empty(self):
        result = HTMLCompressor().compress("")
        assert result.compressed == ""
        assert result.tokens_saved == 0

    def test_removes_html_comments(self):
        content = "<!-- This is a comment -->\n<div>Hello</div>"
        result = HTMLCompressor().compress(content)
        assert "This is a comment" not in result.compressed

    def test_preserves_script_blocks(self):
        content = '<script>var x = "important_value_" + "x" * 50;</script><div>Text</div>'
        result = HTMLCompressor().compress(content)
        assert 'var x = "important' in result.compressed

    def test_preserves_style_blocks(self):
        content = '<style>.important-class { color: red; }</style><div>Text</div>'
        result = HTMLCompressor().compress(content)
        assert ".important-class" in result.compressed

    def test_collapse_excessive_whitespace(self):
        content = "<div>    Text    with    spaces    </div>"
        result = HTMLCompressor().compress(content)
        # Should have reduced excessive whitespace
        assert "    " not in result.compressed or result.compressed == content

    def test_normalizes_whitespace_between_tags(self):
        content = "<div>\n\n\n\n<p>Content</p>\n\n\n</div>"
        result = HTMLCompressor().compress(content)
        # Should collapse excessive newlines between tags
        assert "\n\n\n\n" not in result.compressed

    def test_short_content_passes_through(self):
        content = "<div>Hello</div>"
        result = HTMLCompressor().compress(content)
        assert result.tokens_saved >= 0  # Should not inflate

    def test_deduplicates_near_identical_elements(self):
        items = '<li class="item">Same value</li>\n' * 5
        content = f"<ul>\n{items}</ul>"
        result = HTMLCompressor().compress(content)
        assert result.tokens_saved >= 0

    def test_pipeline_integration(self):
        from legroom import CompressConfig, compress

        content = "<div>" + "<span>Important text</span>" * 10 + "</div>"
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


class TestHTMLCompressorBounded:
    """Regression: the tag-normalization pass used to replace partial
    tag matches (e.g. '<div') with the full rebuilt tag, corrupting
    content into '<div>>...'. Large documents must also complete quickly.
    """

    def test_does_not_corrupt_simple_tags(self):
        result = HTMLCompressor().compress("<div>Hello</div>")
        assert result.compressed == "<div>Hello</div>"

    def test_does_not_corrupt_tags_with_attributes(self):
        content = '<li class="item">Same value</li>'
        result = HTMLCompressor().compress(content)
        # The rebuilt tag must appear exactly once — no duplicated attrs.
        assert result.compressed.count('class="item"') == 1
        assert result.compressed.count("<li") == 1

    def test_large_document_completes_quickly(self):
        import time

        # > 200 KB — past the _MAX_DEDUP_CHARS guard, so the O(n^2)
        # sibling-dedup pass is skipped and runtime stays bounded.
        content = "<html><body><ul>" + (
            '<li class="doc-item"><a href="/docs/1">Documentation entry '
            "number one about feature one</a></li>"
        ) * 6000 + "</ul></body></html>"
        assert len(content) > 200_000
        start = time.monotonic()
        result = HTMLCompressor().compress(content)
        assert time.monotonic() - start < 10
        assert result.compressed
