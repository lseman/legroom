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

    def test_preserves_html_comments(self):
        content = "<!-- This is a comment -->\n<div>Hello</div>"
        result = HTMLCompressor().compress(content)
        assert "This is a comment" in result.compressed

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
        assert result.compressed == content

    def test_normalizes_whitespace_between_tags(self):
        content = "<div>\n\n\n\n<p>Content</p>\n\n\n</div>"
        result = HTMLCompressor().compress(content)
        # Inter-element whitespace can be rendered by CSS or inline layout.
        assert result.compressed == content

    def test_short_content_passes_through(self):
        content = "<div>Hello</div>"
        result = HTMLCompressor().compress(content)
        assert result.tokens_saved >= 0  # Should not inflate

    def test_preserves_repeated_elements(self):
        items = '<li class="item">Same value</li>\n' * 5
        content = f"<ul>\n{items}</ul>"
        result = HTMLCompressor().compress(content)
        assert result.compressed == content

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

        # Large repeated markup must remain bounded without pairwise
        # similarity comparisons or deleting repeated elements.
        content = "<html><body><ul>" + (
            '<li class="doc-item"><a href="/docs/1">Documentation entry '
            "number one about feature one</a></li>"
        ) * 6000 + "</ul></body></html>"
        assert len(content) > 200_000
        start = time.monotonic()
        result = HTMLCompressor().compress(content)
        assert time.monotonic() - start < 10
        assert result.compressed


def test_html_tag_compaction_preserves_complete_parser_events():
    from legroom.compressors.html_compressor import _LayoutParser

    content = '''<!DOCTYPE html>
<!-- Keep approval K73 before deployment. -->
<form     id = "checkout"    action = '/submit?x=1&amp;y=2' >
<input     disabled     hidden     name = "token"     value = "do-not-rotate-K73" >
<input     checked     checked     value = 'O"Brien  ALPHA' >
<textarea     name = "literal" >  <div    data-x = "keep">  literal &amp; text  </div>\n</textarea>
<script     type = "application/json" >{"policy":"never   rotate", "key":"__PROTECTED_0__"}</script>
<STYLE>pre { white-space: pre; } /* keep   exact */</STYLE>
<pre>   alpha\t beta\n\n</pre><span>left</span> <span>right</span>
</form>'''
    result = HTMLCompressor().compress(content)
    assert result.tokens_saved > 0
    assert _LayoutParser(result.compressed).events == _LayoutParser(content).events
    for exact in [
        '<!-- Keep approval K73 before deployment. -->',
        '  <div    data-x = "keep">  literal &amp; text  </div>\n',
        '{"policy":"never   rotate", "key":"__PROTECTED_0__"}',
        '<pre>   alpha\t beta\n\n</pre>',
        '<span>left</span> <span>right</span>',
        '''value='O"Brien  ALPHA' ''',
    ]:
        assert exact in result.compressed
    assert result.compressed.count("checked") == 2


def test_html_preserves_similar_and_repeated_elements_in_order():
    items = [
        '<li data-id="A">Deployment is approved.</li>',
        '<li data-id="a">Deployment is NOT approved.</li>',
        '<li data-id="A">Deployment is approved.</li>',
    ]
    content = '<ul     id = "decisions" >' + "\n".join(items * 4) + '</ul>'
    result = HTMLCompressor(near_dup_threshold=0.1).compress(content)
    assert result.compressed.endswith("\n".join(items * 4) + '</ul>')
    assert result.tokens_saved >= 0


def test_html_duplicate_attributes_boolean_attributes_and_quote_values_survive():
    from html.parser import HTMLParser

    class Attributes(HTMLParser):
        def handle_starttag(self, tag, attrs):
            self.attrs = attrs

    content = '''<input     disabled   value = "can't   change"    data-x = 'a"b'   value = "001.234567890123456789" >'''
    result = HTMLCompressor().compress(content)
    before, after = Attributes(), Attributes()
    before.feed(content)
    after.feed(result.compressed)
    assert before.attrs == after.attrs
    assert before.attrs[0] == ("disabled", None)
    assert len([name for name, _ in after.attrs if name == "value"]) == 2
    assert result.tokens_saved > 0


def test_html_preserves_raw_text_rcdata_and_plaintext_tail():
    for tag in ["textarea", "title", "xmp", "iframe", "noembed", "noframes", "noscript", "plaintext"]:
        literal = '<div     data-name = "literal">keep   exact &amp; bytes</div>'
        content = f'<{tag}     id = "evidence" >{literal}</{tag}>'
        result = HTMLCompressor().compress(content)
        assert literal in result.compressed


def test_html_preserves_malformed_source_and_never_inflates():
    for content in ["", "   ", '<div   id="unfinished', '<![broken declaration]>', '<input x=value />']:
        result = HTMLCompressor().compress(content)
        assert result.compressed == content
        assert result.compressed_token_count <= result.original_token_count


def test_html_pipeline_preserves_form_values_comments_and_literal_whitespace():
    from html.parser import HTMLParser

    from legroom import CompressConfig, compress

    class Evidence(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.values = []
            self.text = []
            self.comments = []

        def handle_starttag(self, tag, attrs):
            self.values.append((tag, attrs))

        def handle_data(self, data):
            self.text.append(data)

        def handle_comment(self, data):
            self.comments.append(data)

    content = '''<form     id = "evidence" >
<!-- Do not rotate K73 before approval. -->
<input     disabled     hidden     name = "csrf"     value = "can't   rotate-K73" >
<input     name = "replica"     value = "ALPHA" >
<input     name = "replica"     value = "alpha" >
<pre>  keep\t exact\n\n\x1b[31m literal terminal bytes</pre>
</form>'''
    result = compress([{"role": "assistant", "content": content}], config=CompressConfig(
        protect_recent=0, output_shaping=False, cache_align_enabled=False,
        cross_turn_dedup_enabled=False, read_lifecycle_enabled=False, ccr_enabled=False,
    ))
    before, after = Evidence(), Evidence()
    before.feed(content)
    after.feed(result.messages[0]["content"])
    assert before.values == after.values
    assert before.text == after.text
    assert before.comments == after.comments
    assert result.tokens_saved > 0
