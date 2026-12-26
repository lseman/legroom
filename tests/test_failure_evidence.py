"""Failures in command output survive selection; repetition does not."""

import pytest

from legroom.compressors.content_router import ContentRouter
from legroom.compressors.text_compressor import TextCompressor, failure_evidence


def _lines(content: str) -> list[str]:
    return [line.strip() for line in content.splitlines()]


@pytest.mark.parametrize(("progress", "tail"), [
    ("tests/test_mod.py::test_case_{i} PASSED", [
        "FAILED tests/test_mod.py::test_x - AssertionError: 3 != 4", "1 failed, 150 passed in 2.1s",
    ]),
    ("step {i} finished", [
        "Traceback (most recent call last):", '  File "train.py", line 88, in <module>', "    main()",
        "KeyError: 'lr'",
    ]),
    ("step {i} finished", [
        "Traceback (most recent call last):", '  File "a.py", line 1, in <module>', "pkg.NotFound: missing",
    ]),
    ("Building object f{i}.o", ["undefined reference to `foo_bar()'", "make: *** [all] Error 2"]),
])
def test_failure_after_progress_output_survives(progress, tail):
    content = "\n".join([*(progress.format(i=i) for i in range(150)), *tail])
    result = ContentRouter().compress(content)
    assert result is not None and result.tokens_saved > 0
    kept = _lines(result.compressed)
    assert all(line.strip() in kept for line in tail)


def test_passing_counts_are_not_failures():
    assert failure_evidence("build finished with 0 errors\nno failures") == set()


def test_repeated_failures_remain_compressible():
    content = "\n".join(f"request {i} failed" for i in range(200))
    assert len(failure_evidence(content)) == 3
    assert ContentRouter().compress(content).tokens_saved > 0


def test_identical_lines_collapse_to_a_count():
    content = "\n".join(["polling"] * 50 + ["ready"])
    result = TextCompressor().compress(content)
    assert result.compressed == "polling\n... (repeated 50 times)\nready"


def test_queried_lines_keep_their_multiplicity():
    content = "\n".join(["polling"] * 50 + ["ready"] * 6)
    result = TextCompressor().compress(content, query_terms={"ready"})
    assert result.compressed.splitlines().count("ready") == 6


@pytest.mark.parametrize("template", [
    "2026-01-02 03:00:{i:02d},120 - app.db - {level} - query {n} done in {ms} ms",
    "2026-01-02 03:00:{i:02d} {level} query {n} done in {ms} ms",
    "[2026-01-02 03:00:{i:02d}] [{level}] query {n} done in {ms} ms",
])
def test_common_log_layouts_group_and_keep_errors(template):
    lines = [template.format(i=i, level="ERROR" if i == 30 else "INFO", n=9000 + i,
                             ms=88000 if i == 40 else i) for i in range(60)]
    result = ContentRouter().compress("\n".join(lines))
    assert result.strategy == "log_compressor"
    assert lines[30] in result.compressed.splitlines()
    assert "[59x]" in result.compressed
    # The outlier is past the enumerated values but remains visible.
    assert "88000" in result.compressed
    assert result.compression_ratio < 0.2


def test_log_numbers_inside_identifiers_are_not_masked():
    lines = [f"2026-01-02 03:00:{i:02d} INFO GET 10.0.0.1:8080 v1.2.3 item-{i % 2}" for i in range(20)]
    compressed = ContentRouter().compress("\n".join(lines)).compressed
    assert "10.0.0.1:8080 v1.2.3 item-0" in compressed
    assert "10.0.0.1:8080 v1.2.3 item-1" in compressed
