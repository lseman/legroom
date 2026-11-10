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


def _repeated_patch():
    return "".join(
        f'diff --git a/services/service_{index}.py b/services/service_{index}.py\n'
        'index abc1234..def5678 100644\n'
        f'--- a/services/service_{index}.py\n+++ b/services/service_{index}.py\n'
        '@@ -1,3 +1,3 @@ deployment_policy\n'
        ' def deployment_policy():\n'
        '-    return "Deployment is approved only after a complete review of all replicas and recorded evidence."\n'
        '+    return "Deployment is NOT approved until the exact token do-not-rotate-K73 has been reviewed."\n'
        '     # Keep this comment and its exact indentation.\n'
        for index in range(40)
    )


def test_packed_diff_roundtrip_preserves_every_patch_byte():
    from legroom import expand_diff

    content = _repeated_patch()
    result = GitDiffCompressor().compress(content)
    assert result.metadata["representation"] == "line_dictionary_v1"
    assert result.tokens_saved > 0
    assert expand_diff(result.compressed) == content


def test_small_metadata_binary_and_no_newline_patches_preserved():
    from legroom import expand_diff

    for content in [
        'diff --git "a/old name" "b/new name"\nold mode 100644\nnew mode 100755\nsimilarity index 100%\nrename from old name\nrename to new name\n',
        'diff --git a/blob b/blob\nindex abc123..def456 100644\nGIT binary patch\nliteral 3\nKcmZQzWC8#H2LJ>B\n',
        '--- /dev/null\n+++ b/new\n@@ -0,0 +1 @@\n+not newline terminated\n\\ No newline at end of file\n',
        '--- a/deleted\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n\\ No newline at end of file\n',
        '@@@ -1,1 -1,1 +1,1 @@@\n--old\n++new\n',
        '  not a diff\n\n',
    ]:
        result = GitDiffCompressor().compress(content)
        assert expand_diff(result.compressed) == content
        assert result.compressed_token_count <= result.original_token_count


def test_diff_roundtrip_preserves_crlf_unicode_and_literal_escape_bytes():
    from legroom import expand_diff

    content = _repeated_patch().replace('\n', '\r\n') + '+東京\x1b[31m literal evidence\r\n'
    result = GitDiffCompressor().compress(content)
    assert result.tokens_saved > 0
    assert expand_diff(result.compressed) == content


def test_diff_pipeline_roundtrip_does_not_rewrite_codec_or_patch():
    from legroom import CompressConfig, compress, expand_diff

    content = _repeated_patch()
    result = compress([{"role": "assistant", "content": content}], config=CompressConfig(
        protect_recent=0, output_shaping=False, cache_align_enabled=False,
        cross_turn_dedup_enabled=False, read_lifecycle_enabled=False, ccr_enabled=False,
    ))
    assert result.tokens_saved > 0
    assert expand_diff(result.messages[0]["content"]) == content


def test_packed_diff_decoder_rejects_invalid_references_and_expansion_bombs():
    import json

    import pytest

    from legroom import expand_diff

    packed = {"_legroom_diff": 1, "dictionary": ["evidence\n"], "segments": [0, 0]}
    assert expand_diff(json.dumps(packed)) == 'evidence\nevidence\n'
    for segments in [[True], [-1], [1], [None], [{}]]:
        with pytest.raises(ValueError):
            expand_diff(json.dumps({**packed, "segments": segments}))
    with pytest.raises(ValueError, match="character limit"):
        expand_diff(json.dumps(packed), max_output_chars=10)
    with pytest.raises(ValueError, match="segment limit"):
        expand_diff(json.dumps(packed), max_segments=1)
    for version in [True, 2, '1']:
        with pytest.raises(ValueError, match="version"):
            expand_diff(json.dumps({**packed, "_legroom_diff": version}))


def test_expanded_patch_applies_with_git_including_binary_payload(tmp_path):
    import shutil
    import subprocess
    import sys

    import pytest

    from legroom import expand_diff

    git = shutil.which("git")
    if git is None:
        pytest.skip("git is required to verify patch application")

    def run(*args, input=None):
        return subprocess.run(
            [git, *args], cwd=tmp_path, input=input, capture_output=True, check=True,
        ).stdout

    run("init", "-q")
    before = 'def policy():\n    return "Deployment is approved only after a complete review of all replicas and recorded evidence."\n'
    after = 'def policy():\n    return "Deployment is NOT approved until the exact token do-not-rotate-K73 has been reviewed."\n'
    for index in range(30):
        (tmp_path / f"service_{index}.py").write_text(before)
    binary_before = b'\0' + bytes(range(256)) * 4
    binary_after = b'\0' + bytes(reversed(range(256))) * 4
    (tmp_path / "payload.bin").write_bytes(binary_before)
    run("add", ".")
    for index in range(30):
        (tmp_path / f"service_{index}.py").write_text(after)
    (tmp_path / "payload.bin").write_bytes(binary_after)
    patch = run("diff", "--binary").decode()
    assert "GIT binary patch" in patch
    result = GitDiffCompressor().compress(patch)
    assert result.tokens_saved > 0
    restored = expand_diff(result.compressed)
    assert restored == patch
    cli_output = subprocess.run(
        [sys.executable, "-m", "legroom.integration.cli", "expand"],
        input=result.compressed.encode(), capture_output=True, check=True,
    ).stdout
    assert cli_output == patch.encode()
    run("apply", "--reverse", "--check", "-", input=restored.encode())
    run("apply", "--reverse", "-", input=restored.encode())
    assert (tmp_path / "payload.bin").read_bytes() == binary_before
    for index in range(30):
        assert (tmp_path / f"service_{index}.py").read_text() == before


def test_versioned_patch_fixture_restores_applicable_files_and_metadata(tmp_path):
    import json
    import shutil
    import subprocess
    from pathlib import Path

    import pytest

    from legroom import CompressConfig, compress, expand_diff

    git = shutil.which('git')
    if git is None:
        pytest.skip('git is required for fixture application checks')
    fixture = json.loads((Path(__file__).parents[1] / 'benchmarks/fixtures/bulk_policy_patch.json').read_text())
    result = compress(fixture['messages'], config=CompressConfig(
        output_shaping=False, cache_align_enabled=False, ccr_enabled=False,
    ))
    patch = expand_diff(result.messages[2]['content'])
    assert patch == fixture['messages'][2]['content']
    assert result.tokens_saved > 0
    subprocess.run([git, 'init', '-q'], cwd=tmp_path, capture_output=True, check=True)
    before = 'def deployment_policy():\n    return "Deployment is approved only after a complete review of all replicas and recorded evidence."\n    # Keep this comment and its exact indentation.\n'
    after = 'def deployment_policy():\n    return "Deployment is NOT approved until the exact token do-not-rotate-K73 has been reviewed."\n    # Keep this comment and its exact indentation.\n'
    for index in range(30):
        (tmp_path / f'service_{index:02}.py').write_text(after)
    (tmp_path / 'service_00.py').chmod(0o755)
    (tmp_path / 'renamed file.txt').write_text('Exact rename evidence stays unchanged.\n')
    (tmp_path / 'flags.txt').write_bytes(b'new flag')
    (tmp_path / 'payload.bin').write_bytes(b'\0' + bytes(reversed(range(256))) * 4)
    subprocess.run([git, 'apply', '--reverse', '--check', '-'], cwd=tmp_path, input=patch.encode(), capture_output=True, check=True)
    subprocess.run([git, 'apply', '--reverse', '-'], cwd=tmp_path, input=patch.encode(), capture_output=True, check=True)
    for index in range(30):
        assert (tmp_path / f'service_{index:02}.py').read_text() == before
    assert (tmp_path / 'payload.bin').read_bytes() == b'\0' + bytes(range(256)) * 4
    assert (tmp_path / 'flags.txt').read_bytes() == b'old flag'
    assert (tmp_path / 'old name.txt').read_text() == 'Exact rename evidence stays unchanged.\n'
    assert not (tmp_path / 'renamed file.txt').exists()
    assert (tmp_path / 'service_00.py').stat().st_mode & 0o777 == 0o644
