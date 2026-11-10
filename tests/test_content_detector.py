"""Precision tests for ContentDetector.

These guard against the detector misrouting content to a compressor
that would corrupt it (e.g. Python code routed to the CSV compressor
because its lines happen to contain two commas).
"""

from legroom.compressors.content_detector import ContentDetector


class TestYAMLPrecision:
    def test_frontmatter_markdown_is_not_yaml(self):
        content = "---\ntitle: My Doc\n---\n\n# Heading\n\nSome prose text here."
        assert ContentDetector().detect(content) != "yaml"

    def test_prose_with_colons_is_not_yaml(self):
        content = (
            "Note: this sentence has a colon and more words.\n"
            "Another: one here too, with prose continuing on.\n"
            "No structure at all, just plain writing in a paragraph."
        )
        assert ContentDetector().detect(content) != "yaml"

    def test_hrules_do_not_trigger_yaml(self):
        content = "First section of text\n\n---\n\nSecond section of text follows here."
        assert ContentDetector().detect(content) != "yaml"

    def test_list_under_markdown_heading_is_markdown(self):
        content = "# Title\n\n- Item 1\n- Item 2\n- Item 3"
        assert ContentDetector().detect(content) == "markdown"


class TestCSVPrecision:
    def test_python_code_with_calls_is_not_csv(self):
        content = (
            "def process(items, limit, offset):\n"
            "    results = filter_items(items, limit)\n"
            "    return merge(results, offset, limit)\n"
            "class Handler:\n"
            "    def run(self, a, b, c):\n"
            "        return compute(a, b, c)\n"
        )
        assert ContentDetector().detect(content) != "csv"

    def test_json_blobs_are_not_csv(self):
        content = "\n".join(
            f'{{"id": {i}, "name": "item-{i}", "score": {i * 0.1}}}' for i in range(20)
        )
        assert ContentDetector().detect(content) != "csv"

    def test_two_column_pipe_table_is_csv(self):
        content = "| Name | Age |\n|------|-----|\n| Alice | 30 |\n| Bob | 25 |"
        assert ContentDetector().detect(content) == "csv"

    def test_inconsistent_commas_are_not_csv(self):
        # Column counts vary wildly — this is not a table.
        content = "\n".join(
            [
                "a,b,c,d",
                "e,f",
                "g,h,i,j,k,l",
                "m,n,o",
                "p,q,r,s",
            ]
        )
        assert ContentDetector().detect(content) != "csv"


class TestHTMLPrecision:
    def test_few_tags_in_prose_are_not_html(self):
        content = "Some text with <b>bold</b> and an <i>italic</i> word."
        assert ContentDetector().detect(content) != "html"

    def test_html_with_attributes_is_html(self):
        content = '<div class="container" id="main"><p>Text</p></div>'
        assert ContentDetector().detect(content) == "html"


class TestMarkdownPrecision:
    def test_headings_alone_are_markdown(self):
        assert ContentDetector().detect("# Just a heading") == "markdown"

    def test_heading_and_list_are_markdown(self):
        content = "# Title\n\n- Item 1\n- Item 2\n- Item 3"
        assert ContentDetector().detect(content) == "markdown"

    def test_code_with_comments_is_code_not_markdown(self):
        content = "def foo():\n    # do the thing\n    return 1\n"
        assert ContentDetector().detect(content) == "code"


def test_markdown_headings_outrank_comma_rich_prose_and_fenced_logs():
    prose = "# Review\n\n" + ("Collect the report, record its source, preserve the evidence.\n\n" * 20)
    assert ContentDetector().detect(prose) == "markdown"
    log = "# Logs\n\n```text\n2026-08-21T09:00:00Z INFO checkout order_id=ord_1\n```"
    assert ContentDetector().detect(log) == "markdown"


def test_python_module_comments_do_not_turn_valid_code_into_markdown():
    source = "# Module notes\nimport os\n\ndef run():\n    return os.name\n"
    assert ContentDetector().detect(source) == "code"
