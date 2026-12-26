"""Opt-in diff context trimming keeps changes and produces valid patches."""

import random
import shutil
import subprocess

import pytest

from legroom import CompressConfig, compress, expand_diff
from legroom.compressors.git_diff_compressor import GitDiffCompressor, _trim_context


def _git(cwd, *args, **kwargs):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, **kwargs).stdout


def _changes(patch: str) -> list[str]:
    return [line for line in patch.split("\n") if line.startswith(("+", "-"))]


@pytest.mark.skipif(shutil.which("git") is None, reason="git is required")
@pytest.mark.parametrize("context", [0, 1, 2])
def test_trimmed_patches_apply_to_the_same_result(tmp_path, context):
    _git(tmp_path, "init", "-q")
    rng = random.Random(context)
    path = tmp_path / "f.txt"
    for case in range(12):
        old = [f"line {i}" if rng.random() < 0.9 else rng.choice(["", "-- x", "++ y", "a\x0cb"]) for i in range(60)]
        new = list(old)
        for _ in range(rng.randrange(1, 7)):
            at = rng.randrange(len(new))
            replacement = rng.choice([[], [f"edit {rng.random()}"], [new[at], f"added {rng.random()}"]])
            new[at:at + 1] = replacement
        before = ("\n".join(old) + rng.choice(["", "\n"])).encode()
        after = ("\n".join(new) + rng.choice(["", "\n"])).encode()
        path.write_bytes(before)
        _git(tmp_path, "add", "f.txt")
        path.write_bytes(after)
        patch = _git(tmp_path, "diff", "-U5").decode()
        trimmed = _trim_context(patch, context)
        assert _changes(trimmed) == _changes(patch), case
        path.write_bytes(before)
        _git(tmp_path, "apply", "--unidiff-zero", "-", input=trimmed.encode())
        assert path.read_bytes() == after, case


def _patch() -> str:
    context = "".join(f" unchanged_{i} = compute(value_{i})\n" for i in range(3))
    return "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n" + "".join(
        f"@@ -{i * 50 + 1},7 +{i * 50 + 1},7 @@ def f{i}():\n{context}-old_{i}\n+new_{i}\n{context}" for i in range(8)
    )


def test_trimming_is_opt_in_and_not_shared_between_settings():
    messages = [{"role": "tool", "tool_call_id": "d", "content": _patch()}]

    def run(lines):
        return compress(messages, config=CompressConfig(protect_recent=0, diff_context_lines=lines)).messages[0]["content"]

    assert expand_diff(run(None)) == _patch()
    trimmed = expand_diff(run(1))
    assert _changes(trimmed) == _changes(_patch())
    assert "unchanged_1" not in trimmed
    assert "@@ -3,3 +3,3 @@ def f0():" in trimmed
    assert expand_diff(run(None)) == _patch()


@pytest.mark.parametrize("patch", [
    "@@ -1,9 +1,9 @@\n a\n b\n c\n-old\n+new\n",  # truncated
    "@@@ -1,3 -1,3 +1,3 @@@\n  a\n  b\n--c\n++d\n",
])
def test_incomplete_and_combined_hunks_are_unchanged(patch):
    assert _trim_context(patch, 0) == patch


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_invalid_context(value):
    with pytest.raises(ValueError, match="context_lines"):
        GitDiffCompressor(context_lines=value)


def test_patch_with_search_like_lines_is_still_a_diff():
    from legroom.compressors.content_detector import ContentDetector

    assert ContentDetector().detect(_patch() + "+see src/app.py:12: error\n") == "git_diff"
