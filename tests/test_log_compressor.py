"""Tests for log compression: exact-run collapse and structured-pattern collapse."""

from legroom.compressors.log_compressor import LogCompressor


def _structured_log(n_orders: int = 5) -> str:
    """Realistic structured log: per-order INFO cycles plus signal lines.

    Every INFO line is unique (timestamp + order id vary per line), which is
    exactly the case exact-run collapse cannot handle.
    """
    lines = [
        "The checkout service keeps failing intermittently, here are the logs:",
        "",
    ]
    for i in range(1, n_orders + 1):
        for message in (
            f"request received order_id=ord_{i} user=u{i}",
            f"validating cart order_id=ord_{i}",
            f"cart valid order_id=ord_{i}",
            f"charging payment order_id=ord_{i}",
            f"payment succeeded order_id=ord_{i}",
        ):
            lines.append(f"2026-08-21T09:00:{i:02d}Z INFO  [checkout] {message}")
    lines.append(
        "2026-08-21T09:00:09Z ERROR [checkout] payment gateway timeout "
        "order_id=ord_2 attempt=1"
    )
    lines.append(
        "2026-08-21T09:00:09Z ERROR [checkout] payment failed after "
        "max retries order_id=ord_5"
    )
    return "\n".join(lines)


class TestPatternCollapse:
    def test_variable_field_patterns_are_collapsed(self):
        content = _structured_log()
        result = LogCompressor().compress(content)
        assert result.tokens_saved > 0
        # Each of the 5 INFO steps recurs across the 5 orders.
        assert "[5x]" in result.compressed
        # The first occurrence's timestamp anchors the summary.
        assert "2026-08-21T09:00:01Z" in result.compressed

    def test_field_values_are_enumerated(self):
        content = _structured_log()
        result = LogCompressor().compress(content)
        # Every per-order id must survive in the value enumeration.
        for i in range(1, 6):
            assert f"ord_{i}" in result.compressed

    def test_signal_lines_preserved_verbatim(self):
        content = _structured_log()
        result = LogCompressor().compress(content)
        for line in content.split("\n"):
            if "ERROR" in line:
                assert line in result.compressed.split("\n")

    def test_first_timestamp_kept_on_summary(self):
        content = _structured_log()
        result = LogCompressor().compress(content)
        summary = [line for line in result.compressed.split("\n") if line.startswith("[5x]")]
        assert summary
        # Summary anchors on the first occurrence, not the last.
        assert any("09:00:01Z" in line for line in summary)

    def test_rare_patterns_not_collapsed(self):
        # Patterns below min_pattern_count (3) are kept verbatim.
        lines = [
            f"2026-08-21T09:00:0{i}Z INFO [svc] request received order_id=ord_{i}"
            for i in range(2)
        ]
        lines += [
            "2026-08-21T09:01:01Z INFO [svc] one-off event order_id=x",
            "2026-08-21T09:01:02Z INFO [svc] another rare order_id=y",
        ]
        lines += [
            f"2026-08-21T09:01:1{i}Z INFO [svc] filler line i" for i in range(3, 9)
        ]
        content = "\n".join(lines)
        assert len(content.split("\n")) >= 10
        result = LogCompressor().compress(content)
        assert "one-off event" in result.compressed
        assert "request received order_id=ord_0" in result.compressed
        assert "[3x]" not in result.compressed


class TestExactRunCollapse:
    def test_identical_run_collapsed(self):
        lines = ["2026-01-01T00:00:00Z INFO [hb] heartbeat n=1"] * 7
        lines += [f"2026-01-01T00:00:1{i}Z INFO [hb] followup {i}" for i in range(1, 5)]
        content = "\n".join([*lines, "2026-01-01T00:00:10Z INFO [hb] done"])
        result = LogCompressor().compress(content)
        assert "repeated 7 times" in result.compressed
        assert result.compressed.count("heartbeat n=1") == 1

    def test_short_run_untouched(self):
        # Runs of max_repeats or fewer are not collapsed.
        lines = ["2026-01-01T00:00:00Z INFO [hb] heartbeat n=1"] * 5
        content = "\n".join(lines + ["2026-01-01T00:00:1{i}Z INFO [hb] step" for i in range(1, 6)])
        result = LogCompressor().compress(content)
        assert "repeated" not in result.compressed


class TestSafety:
    def test_short_content_unchanged(self):
        content = "\n".join(f"2026-01-01T00:00:0{i}Z INFO [s] line {i}" for i in range(5))
        result = LogCompressor().compress(content)
        assert result.compressed == content
        assert result.tokens_saved == 0

    def test_unstructured_content_unchanged(self):
        # Prose without level words is never pattern-guessed.
        content = "\n".join(
            f"The system was restarted at minute {i} with no incidents reported."
            for i in range(20)
        )
        result = LogCompressor().compress(content)
        assert result.tokens_saved == 0

    def test_never_inflates(self):
        # Every line unique, no recurring pattern: output must not grow.
        lines = [
            f"2026-01-01T00:00:{i:02d}Z INFO [svc] unique event number {i} "
            f"order_id=ord_{i} detail=alpha{i}"
            for i in range(25)
        ]
        content = "\n".join(lines)
        result = LogCompressor().compress(content)
        assert result.compressed_token_count <= result.original_token_count

    def test_value_enumeration_is_capped(self):
        lines = [
            f"2026-01-01T00:00:0{i % 10}Z INFO [svc] request order_id=ord_{i}"
            for i in range(12)
        ]
        content = "\n".join(lines)
        result = LogCompressor().compress(content)
        assert "[12x]" in result.compressed
        assert "+4 more" in result.compressed


def test_query_preserves_complete_row_and_field_relationships():
    from legroom.analysis.query_relevance import extract_query_terms

    lines = [
        f"2026-08-21T09:00:{i:02d}Z INFO [checkout] payment accepted "
        f"order_id=ord_{i} payment_ref=pay_{700 + i} amount={80 + i}"
        for i in range(30)
    ]
    content = "\n".join(lines)
    result = LogCompressor().compress(
        content, query_terms=extract_query_terms("What payment_ref and amount belong to ord_19?")
    )
    assert lines[19] in result.compressed.splitlines()
    assert result.tokens_saved > 0
    assert lines[19] not in LogCompressor().compress(content).compressed.splitlines()


def test_exact_runs_preserve_signal_lines_and_query_rows():
    signal = "2026-08-21T09:00:00Z ERROR [checkout] gateway timeout order_id=ord_19"
    query_row = "2026-08-21T09:00:01Z INFO [checkout] payment order_id=ord_19"
    content = "\n".join([signal] * 7 + [query_row] * 7)
    result = LogCompressor().compress(content, query_terms={"ord_19"})
    assert result.compressed.splitlines().count(signal) == 7
    assert result.compressed.splitlines().count(query_row) == 7


def test_pipeline_preserves_repeated_query_rows_before_run_collapse():
    from legroom import CompressConfig, compress

    line = "2026-08-21T09:00:00Z INFO [checkout] payment order_id=ord_19"
    messages = [
        {"role": "tool", "tool_call_id": "logs", "content": "\n".join([line] * 12)},
        {"role": "user", "content": "Show every payment entry for ord_19."},
    ]
    result = compress(messages, config=CompressConfig(
        protect_recent=0, cross_turn_dedup_enabled=False, ccr_enabled=False,
    ))
    assert result.messages[0]["content"].splitlines().count(line) == 12
