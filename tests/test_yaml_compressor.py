"""Tests for YAML content detection and compression."""

import time

from legroom.compressors.content_detector import ContentDetector
from legroom.compressors.yaml_compressor import YAMLCompressor


class TestYAMLDetector:
    """Tests for YAML content detection."""

    def test_detects_yaml_with_doc_start(self):
        content = "---\nkey: value\nanother: thing"
        detector = ContentDetector()
        assert detector.detect(content) == "yaml"

    def test_detects_yaml_with_key_value_pairs(self):
        content = "database:\n  host: localhost\n  port: 5432"
        detector = ContentDetector()
        assert detector.detect(content) == "yaml"

    def test_detects_yaml_with_list(self):
        content = "items:\n  - first\n  - second\n  - third"
        detector = ContentDetector()
        assert detector.detect(content) == "yaml"

    def test_detects_mixed_yaml(self):
        content = "config:\n  setting1: value1\n  setting2: value2\nlist:\n  - a\n  - b"
        detector = ContentDetector()
        assert detector.detect(content) == "yaml"

    def test_does_not_detect_code_as_yaml(self):
        content = "def foo():\n    return True"
        detector = ContentDetector()
        assert detector.detect(content) == "code"

    def test_does_not_detect_plain_text(self):
        content = "Just some plain text without YAML structure."
        detector = ContentDetector()
        assert detector.detect(content) != "yaml"


class TestYAMLCompressor:
    """Tests for YAML content compression."""

    def test_empty_content_returns_empty(self):
        result = YAMLCompressor().compress("")
        assert result.compressed == ""
        assert result.tokens_saved == 0

    def test_preserves_comments(self):
        content = "# This is a comment\nkey: value  # inline comment"
        result = YAMLCompressor().compress(content)
        assert "This is a comment" in result.compressed
        assert "inline comment" in result.compressed

    def test_preserves_mapping_order(self):
        content = "zebra: 1\napple: 2\nmango: 3"
        assert YAMLCompressor().compress(content).compressed == content

    def test_compresses_long_values(self):
        long_val = "x" * 100
        content = f"key: {long_val}\nanother: value"
        result = YAMLCompressor().compress(content)
        assert long_val in result.compressed

    def test_preserves_short_values(self):
        content = "name: Alice\nage: 30\nactive: true"
        result = YAMLCompressor().compress(content)
        assert "Alice" in result.compressed
        assert "30" in result.compressed

    def test_collapse_excessive_whitespace(self):
        content = "key: value\n\n\n\n\n\nanother: thing"
        result = YAMLCompressor().compress(content)
        assert result.compressed_token_count <= result.original_token_count
        assert "key: value" in result.compressed
        assert "another: thing" in result.compressed

    def test_small_yaml_passes_through(self):
        content = "key: value\nother: thing"
        result = YAMLCompressor().compress(content)
        assert result.tokens_saved >= 0

    def test_pipeline_integration(self):
        from legroom import CompressConfig, compress

        content = "config:\n  " + "setting: value\n  " * 10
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


class TestYAMLCompressorHangRegression:
    """The old hand-rolled key sorter infinite-looped on top-level (indent 0)
    keys — the exact input that pinned production workers at ~99% CPU for
    hours and left every queued client request hanging (WORKING/STREAMING).
    """

    def test_top_level_keys_do_not_hang(self):
        blocks = "\n".join(
            f"service_{i}:\n  name: service-{i}\n  port: {8000 + i}\n"
            for i in range(100)
        )
        start = time.monotonic()
        result = YAMLCompressor().compress(blocks)
        assert time.monotonic() - start < 5
        assert result.compressed

    def test_invalid_yaml_returns_without_hanging(self):
        content = "---\nnot: [valid: yaml"
        start = time.monotonic()
        result = YAMLCompressor().compress(content)
        assert time.monotonic() - start < 5
        assert result.compressed


def test_yaml_preserves_documents_aliases_types_and_repeated_items():
    import yaml

    content = """# Do not deploy before approval.
---
base: &base
    enabled: false
    identifier: '00123'
    precise: 1.234567890123456789
copy: *base
items: [ALPHA, alpha, ALPHA]
script: |+
  echo '# keep this'


---
null
---
policy: !DeploymentGuard keep-all-characters
"""
    result = YAMLCompressor(max_string_chars=2).compress(content)
    assert YAMLCompressor._signature(list(yaml.scan(result.compressed))) == YAMLCompressor._signature(list(yaml.scan(content)))
    assert "# Do not deploy before approval." in result.compressed
    assert "echo '# keep this'" in result.compressed
    assert result.compressed_token_count <= result.original_token_count


def test_yaml_preserves_duplicate_keys_and_invalid_source():
    for content in ["key: ALPHA\nkey: alpha\nkey: ALPHA\n", "key: [broken\n"]:
        assert YAMLCompressor().compress(content).compressed == content


def test_yaml_block_scalar_blank_lines_and_trailing_spaces_are_exact():
    content = "script: |+\n    first  \n\n\n    second\n\n\n"
    assert YAMLCompressor().compress(content).compressed == content
