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

    def test_preserves_html_comment_evidence(self):
        content = "<!-- This is a comment -->\n# Title\n<!-- Another -->\n\nText."
        result = MarkdownCompressor().compress(content)
        assert "<!-- This is a comment -->" in result.compressed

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


def test_multiple_distinct_fences_never_deduplicate_as_similar_placeholders():
    first = '```python\nfirst = "important"\n```\n'
    second = '```python\nsecond = "different"\n```\n'
    content = "# Examples\n\n" + first + "\n" + second + "\nExplanation."
    result = MarkdownCompressor().compress(content)
    assert first in result.compressed
    assert second in result.compressed
    assert result.compressed.index(first) < result.compressed.index(second)


def test_fenced_whitespace_is_exact_even_in_large_markdown_documents():
    block = '~~~~python\nvalue = """a\n\n\nb   """\n~~~~\n'
    for size in (5, 220_000):
        content = "# Example\n\n" + block + "\n" + "prose " * size
        result = MarkdownCompressor().compress(content)
        assert block in result.compressed
        assert result.tokens_saved >= 0


def test_user_text_cannot_collide_with_internal_code_placeholders():
    marker = "__LEGROOM_CODE_0__"
    block = '```python\nvalue = "original"\n```\n'
    content = f"# Marker examples\n\n{marker}\n\n{block}\n\nFinal notes."
    result = MarkdownCompressor().compress(content)
    assert marker in result.compressed
    assert result.compressed.count('value = "original"') == 1


def test_unterminated_fenced_source_is_never_normalized_as_prose():
    content = '# Example\n\n```python\nvalue = """a\n\n\nb   '
    assert MarkdownCompressor().compress(content).compressed == content


def test_default_dedup_keeps_negation_numbers_identifiers_and_case_distinct():
    paragraphs = [
        "The deployment policy for replica ALPHA must enable the recovery operation after review.",
        "The deployment policy for replica ALPHA must not enable the recovery operation after review.",
        "The deployment policy for replica alpha must enable the recovery operation after review.",
        "The timeout for archive batch_18 must remain at exactly 17003 milliseconds.",
        "The timeout for archive batch_19 must remain at exactly 17004 milliseconds.",
    ]
    result = MarkdownCompressor().compress("# Policies\n\n" + "\n\n".join(paragraphs))
    for paragraph in paragraphs:
        assert paragraph in result.compressed


def test_identical_text_in_distinct_sections_and_ordered_steps_remains_scoped():
    content = (
        "# Replica ALPHA\n\nKeep this replica read-only.\n\n"
        "# Replica BETA\n\nKeep this replica read-only.\n\n"
        "1. Restart the worker.\n2. Restart the worker.\n3. Restart the worker.\n"
    )
    result = MarkdownCompressor().compress(content)
    assert result.compressed.count("Keep this replica read-only.") == 2
    assert "1. Restart the worker.\n2. Restart the worker.\n3. Restart the worker." in result.compressed


def test_mixed_table_rows_keep_values_associations_and_multiplicity():
    rows = [
        "| ALPHA | 17003 | enabled |",
        "| ALPHA | 17003 | enabled |",
        "| ALPHA | 17004 | disabled |",
        "| alpha | 17003 | enabled |",
        "| ALPHA | 17004 | disabled |",
    ]
    result = MarkdownCompressor().compress("| Replica | Timeout | Mode |\n|---|---|---|\n" + "\n".join(rows))
    for row in set(rows):
        assert result.compressed.count(row) == rows.count(row)


def test_root_list_repetition_keeps_explicit_count_but_nested_and_checked_items_survive():
    repeated = "- Repeatedly collect the full audit evidence and record the resulting measurement."
    content = "# Work\n\n" + "\n".join([repeated] * 8)
    result = MarkdownCompressor().compress(content)
    assert repeated in result.compressed
    assert "7 duplicate list items" in result.compressed
    assert result.tokens_saved > 0
    nested = "# Steps\n\n- Parent A\n  - Child\n- Parent B\n  - Child\n- [ ] Review\n- [ ] Review\n- [ ] Review"
    result = MarkdownCompressor().compress(nested)
    assert result.compressed.count("  - Child") == 2
    assert result.compressed.count("- [ ] Review") == 3


def test_comments_indented_source_and_hard_line_breaks_are_preserved():
    comment = "<!-- Never rotate key K73.\n\n\nHidden diagnostic evidence.   -->"
    code = '    value = """first\n\n\n    last line   """\n'
    content = "# Evidence\n\nFirst line  \nSecond line\n\n" + comment + "\n\n" + code
    result = MarkdownCompressor().compress(content)
    assert comment in result.compressed
    assert code in result.compressed
    assert "First line  \nSecond line" in result.compressed


def test_nested_protection_does_not_leave_markers_in_indented_source():
    code = '    value = "<!-- literal comment inside code -->"\n\n'
    result = MarkdownCompressor().compress("# Source\n\n" + code + "Notes.")
    assert code in result.compressed
    assert "__LEGROOM_CODE_" not in result.compressed


def test_nonadjacent_paragraphs_are_not_globally_deduplicated():
    repeated = "Confirm the archive is healthy before continuing."
    content = "\n\n".join(["# Process", repeated, "Perform the migration now.", repeated])
    result = MarkdownCompressor().compress(content)
    assert result.compressed.count(repeated) == 2


def test_approximate_dedup_requires_explicit_opt_in_and_is_labelled_similar():
    paragraphs = [
        "The routine archive report describes the complete background workflow and contains record " + str(i)
        for i in range(3)
    ]
    content = "\n\n".join(paragraphs)
    default = MarkdownCompressor().compress(content)
    assert all(paragraph in default.compressed for paragraph in paragraphs)
    approximate = MarkdownCompressor(near_dup_threshold=0.8).compress(content)
    assert approximate.tokens_saved > 0
    assert "similar paragraphs omitted" in approximate.compressed


def test_placeholder_selection_is_bounded_for_long_existing_marker_prefixes():
    import time

    content = "# Marker reference\n\n__LEGROOM_CODE_" + "_" * 10_000
    started = time.monotonic()
    result = MarkdownCompressor().compress(content)
    assert result.compressed == content
    assert time.monotonic() - started < 2


def test_versioned_markdown_constraints_survive_the_full_pipeline():
    import json
    from pathlib import Path

    from legroom import compress
    from legroom.analysis.evaluation import EvaluationSuite

    root = Path(__file__).parents[1]
    fixture = json.loads((root / "benchmarks/fixtures/markdown_constraints.json").read_text())
    result = compress(fixture["messages"])
    suite = EvaluationSuite.load(root / "benchmarks/suite-v1.json")
    declared = next(value for value in suite.fixtures if value.name == "markdown_constraints")
    assert suite.evaluator.evaluate(declared, result.messages).passed
    assert result.tokens_saved > 0
