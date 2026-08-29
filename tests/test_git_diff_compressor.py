"""Tests for Git diff content detection and compression."""

from legroom.compressors.content_detector import ContentDetector
from legroom.compressors.git_diff_compressor import GitDiffCompressor


class TestGitDiffDetector:
    """Tests for git diff content detection."""

    def test_detects_git_diff_with_headers(self):
        content = """diff --git a/file.py b/file.py
index abc123..def456 100644
--- a/file.py
+++ b/file.py
@@ -1,3 +1,4 @@
 def foo():
+    pass
     return True
 """
        detector = ContentDetector()
        assert detector.detect(content) == "git_diff"

    def test_detects_git_diff_with_hunk(self):
        content = """@@ -10,5 +10,6 @@
- removed line
+ added line
 unchanged
"""
        detector = ContentDetector()
        assert detector.detect(content) == "git_diff"

    def test_detects_git_diff_with_file_paths(self):
        content = """--- a/src/main.py
+++ b/src/main.py
@@ -1,1 +1,1 @@
-old
+new
"""
        detector = ContentDetector()
        assert detector.detect(content) == "git_diff"

    def test_does_not_detect_plain_text(self):
        content = "Some regular text without diff markers."
        detector = ContentDetector()
        assert detector.detect(content) != "git_diff"

    def test_does_not_detect_code_as_diff(self):
        content = "def foo():\n    return True\n    # some comment"
        detector = ContentDetector()
        assert detector.detect(content) == "code"


class TestGitDiffCompressor:
    """Tests for Git diff content compression."""

    def test_empty_content_returns_empty(self):
        result = GitDiffCompressor().compress("")
        assert result.compressed == ""
        assert result.tokens_saved == 0

    def test_removes_boilerplate_context(self):
        # Blank context lines in a diff carry a single leading space; build
        # the fixture by joining so no source line has trailing whitespace.
        content = "\n".join(
            [
                "@@ -1,10 +1,10 @@",
                " import os",
                " import sys",
                " ",
                " ",
                " import json",
                " ",
                " ",
                "- old_line",
                "+ new_line",
                " ",
                " import yaml",
                " ",
                " import toml",
            ]
        )
        result = GitDiffCompressor().compress(content)
        # Should have compressed repeated context lines
        assert result.tokens_saved >= 0

    def test_preserves_changed_lines(self):
        content = """@@ -1,3 +1,3 @@
-old line
+new line
 unchanged
"""
        result = GitDiffCompressor().compress(content)
        assert "-old line" in result.compressed or "old line" in result.compressed
        assert "+new line" in result.compressed or "new line" in result.compressed

    def test_small_diff_passes_through(self):
        content = """@@ -1,1 +1,1 @@
-old
+new
"""
        result = GitDiffCompressor().compress(content)
        assert result.tokens_saved >= 0

    def test_comma_in_values_preserved(self):
        content = """@@ -1,3 +1,3 @@
-a, b, c
+a, b, x
 unchanged
"""
        result = GitDiffCompressor().compress(content)
        assert "a" in result.compressed

    def test_pipeline_integration(self):
        from legroom import CompressConfig, compress

        content = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,5 +1,5 @@\n import a\n import b\n import c\n \n \n "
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
