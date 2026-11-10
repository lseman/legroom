"""Search evidence must survive path factoring, diagnostics, and routing."""

from legroom import CompressConfig, compress
from legroom.compressors.content_detector import ContentDetector
from legroom.compressors.search_compressor import SearchCompressor


def _rows(path="src/services/checkout/payment_processing.py", count=12):
    return [f"{path}:{i}:process_payment(order_{i}, attempt={i})" for i in range(count)]


def test_single_file_results_compress_without_requiring_second_file():
    content = "\n".join(_rows())
    result = SearchCompressor().compress(content)
    assert result.tokens_saved > 0
    assert "src/services/checkout/payment_processing.py" in result.compressed
    for i in range(12):
        assert f"{i}:" in result.compressed
        assert f"order_{i}" in result.compressed


def test_diagnostics_and_nonmatching_lines_preserved_in_order():
    lines = ["rg: restricted: Permission denied", *_rows(count=6),
             "WARNING: results truncated; 400 matches were not returned", "--",
             *_rows("src/other/payment.py", 6), "Search exited with code 2", ""]
    result = SearchCompressor().compress("\n".join(lines))
    for diagnostic in (lines[0], lines[7], "--", "Search exited with code 2"):
        assert diagnostic in result.compressed.splitlines()
    assert result.compressed.index(lines[0]) < result.compressed.index("order_0")
    assert result.compressed.index("--") < result.compressed.index("src/other/payment.py")
    assert result.compressed.endswith("\n")


def test_hit_order_and_duplicate_counts_preserved():
    rows = _rows(count=4)
    content = "\n".join([rows[3], rows[1], rows[1], rows[0]])
    result = SearchCompressor().compress(content)
    assert result.compressed.index("3:") < result.compressed.index("1:")
    assert result.compressed.count("1:") == 2
    assert result.compressed.index("1:") < result.compressed.index("0:")


def test_query_relevant_hit_remains_complete():
    rows = _rows()
    result = SearchCompressor().compress("\n".join(rows), query_terms={"order_9"})
    assert rows[9] in result.compressed.splitlines()
    assert result.tokens_saved > 0


def test_paths_with_spaces_windows_paths_and_zero_padded_lines():
    rows = [f"C:\\source tree\\checkout service.py:00{i}:payment_{i}" for i in range(6)]
    content = "\n".join(rows)
    assert ContentDetector().detect(content) == "search"
    result = SearchCompressor().compress(content)
    assert result.tokens_saved > 0
    assert "C:\\source tree\\checkout service.py" in result.compressed
    for i in range(6):
        assert f"00{i}: payment_{i}" in result.compressed


def test_never_inflates_or_alters_unsupported_content():
    for content in ("a:1:x\nb:1:y", "no matches\nrg: read failed", ""):
        result = SearchCompressor().compress(content)
        assert result.tokens_saved >= 0
        assert result.compressed == content


def test_pipeline_routes_original_search_rows_and_preserves_diagnostics():
    rows = _rows()
    content = "\n".join(["rg: one subtree unreadable; results incomplete", *rows])
    result = compress([
        {"role": "tool", "tool_call_id": "search", "content": content},
        {"role": "user", "content": "Show order_9 and whether the search is complete."},
    ], config=CompressConfig(protect_recent=0, cross_turn_dedup_enabled=False, ccr_enabled=False))
    assert rows[9] in result.messages[0]["content"].splitlines()
    assert "rg: one subtree unreadable; results incomplete" in result.messages[0]["content"]
    assert result.tokens_saved > 0


def test_prose_timestamps_are_not_interpreted_as_search_rows():
    content = "\n".join(f"Observation at 09:{i:02d}:00 was normal." for i in range(10))
    assert ContentDetector().detect(content) != "search"
    assert SearchCompressor().compress(content).compressed == content


def test_compact_search_layout_preserves_row_values_and_reduces_framing():
    from legroom.analysis.tokenizer import count_tokens

    path = "src/very/long/directory/source.py"
    bodies = ["  alpha=1  ", "beta=2", "\tgamma=3", "delta=4  "]
    numbers = ["003", "001", "001", "007"]
    rows = [f"{path}:{number}:{body}" for number, body in zip(numbers, bodies, strict=True)]
    original = "\n".join(rows)
    previous_layout = "\n".join([path, *[f"  {number}: {body}"
                               for number, body in zip(numbers, bodies, strict=True)]])
    result = SearchCompressor().compress(original)
    compact = "\n".join([path, *[f"{number}: {body}"
                        for number, body in zip(numbers, bodies, strict=True)]])
    assert result.compressed == compact
    assert count_tokens(compact) < count_tokens(previous_layout)
    # Only added framing is removed; source indentation and trailing spaces survive.
    restored = [f"{path}:{line.partition(': ')[0]}:{line.partition(': ')[2]}"
                for line in result.compressed.split("\n")[1:]]
    assert restored == rows
