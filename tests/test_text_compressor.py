"""Regression coverage for query evidence and document-specific text ranking."""

import json
import math

from legroom.analysis.query_relevance import extract_query_terms
from legroom.compressors.content_router import ContentRouter
from legroom.compressors.text_compressor import (
    TextCompressor,
    _compute_idf_fast,
    _split_sentences,
)


def _document():
    return "\n".join([
        *[f"Routine background processing completes normally for batch {i}." for i in range(20)],
        "Never enable zephyr: the audit found no supported recovery path!",
        "The kestrel timeout must remain exactly 17003 milliseconds.",
    ])


def test_query_evidence_survives_aggressive_budget():
    evidence = "Never enable zephyr: the audit found no supported recovery path!"
    compressor = TextCompressor(keep_ratio=0.1, min_sentences=1, max_sentences=1)
    assert evidence not in compressor.compress(_document()).compressed
    result = compressor.compress(
        _document(), query_terms=extract_query_terms("Can we enable zephyr?")
    )
    assert evidence in result.compressed
    assert result.tokens_saved > 0


def test_query_evidence_can_exceed_nominal_sentence_budget():
    content = "\n".join(f"Zephyr setting {i} must remain at its current value!" for i in range(12))
    result = TextCompressor(max_sentences=1).compress(content, query_terms={"zephyr"})
    for line in content.splitlines():
        assert line in result.compressed
    assert result.compressed_token_count <= result.original_token_count


def test_sentence_splitting_preserves_punctuation_and_newlines():
    assert _split_sentences("Dr. Smith says stop!\nretry=false\nWhy? Never retry.") == [
        "Dr. Smith says stop!", "retry=false", "Why?", "Never retry."
    ]


def test_idf_depends_on_sentence_distribution_not_just_vocabulary():
    first = _compute_idf_fast(2, [["alpha", "beta"], ["alpha"]])
    second = _compute_idf_fast(2, [["alpha", "beta"], ["beta"]])
    assert first["alpha"] == second["beta"] == 1.0
    assert first["beta"] == second["alpha"] == math.log(3 / 2) + 1


def test_router_recomputes_text_for_each_query():
    router = ContentRouter()
    router._text_compressor = TextCompressor(min_sentences=1, max_sentences=1)
    first = router.compress(_document(), query_terms={"zephyr"})
    second = router.compress(_document(), query_terms={"kestrel"})
    assert first is not None and second is not None
    assert "Never enable zephyr" in first.compressed
    assert "exactly 17003 milliseconds." in second.compressed
    assert first.compressed != second.compressed


def test_query_text_bypasses_llm_summarization():
    router = ContentRouter()

    class UnexpectedCompressor:
        def compress(self, *args, **kwargs):
            raise AssertionError("query evidence must bypass optional lossy compression")

    router._llm_summarizer = UnexpectedCompressor()
    result = router.compress(_document(), query_terms={"zephyr"})
    assert result is not None and "Never enable zephyr" in result.compressed


def test_summary_overhead_never_expands_input():
    result = TextCompressor(min_sentences=1, max_sentences=1).compress("Go! Stop! Wait!")
    assert result.compressed == "Go! Stop! Wait!"


def test_query_json_fast_path_does_not_pollute_unconditioned_cache():
    router = ContentRouter(max_items=3)
    content = json.dumps([{"id": i, "status": "ordinary"} for i in range(100)])
    result = router.compress(content, query_terms={"ordinary"})
    assert result is not None
    assert router.get_stats()["cache_size"] == 0
    unconditioned = router.compress(content)
    fresh = ContentRouter(max_items=3).compress(content)
    assert unconditioned is not None and fresh is not None
    assert unconditioned.compressed == fresh.compressed


def test_archive_query_retains_answer_at_same_compression_budget():
    from pathlib import Path

    from legroom import CompressConfig
    from legroom.analysis.budget import compress_with_budget

    fixture_path = Path(__file__).parents[1] / "benchmarks/fixtures/plain_text_query.json"
    messages = json.loads(fixture_path.read_text())["messages"]
    aware = compress_with_budget(messages, target_budget=1200, min_budget=1)
    unaware = compress_with_budget(
        messages, target_budget=1200, min_budget=1,
        config=CompressConfig(query_aware=False),
    )
    assert "digest_079_8841" in aware.messages[2]["content"]
    assert "digest_079_8841" not in unaware.messages[2]["content"]
    assert aware.budget_met and unaware.budget_met
    assert aware.tokens_after <= 1200 and unaware.tokens_after <= 1200
    assert aware.tokens_saved > 0


def test_omission_markers_show_each_source_gap(monkeypatch):
    from legroom.compressors import text_compressor

    sentences = [
        f"Evidence passage {index} carries its own independent scope and measured observations."
        for index in range(30)
    ]
    monkeypatch.setattr(text_compressor, "_score_sentences", lambda source: [
        (100 if index in {4, 15, 25} else 0, index) for index in range(len(source))
    ])
    result = TextCompressor(keep_ratio=0.1, min_sentences=1, max_sentences=3).compress(
        "\n".join(sentences),
    )
    assert result.compressed.splitlines() == [
        "[~4 sentences omitted]", sentences[4],
        "[~10 sentences omitted]", sentences[15],
        "[~9 sentences omitted]", sentences[25],
        "[~4 sentences omitted]",
    ]
    assert result.tokens_saved > 0


def test_no_gap_marker_between_adjacent_retained_sentences(monkeypatch):
    from legroom.compressors import text_compressor

    sentences = [
        f"Passage {index} includes substantial background information for the archived experiment."
        for index in range(20)
    ]
    monkeypatch.setattr(text_compressor, "_score_sentences", lambda source: [
        (100 if index in {0, 1} else 0, index) for index in range(len(source))
    ])
    result = TextCompressor(keep_ratio=0.1, min_sentences=1, max_sentences=2).compress(
        "\n".join(sentences),
    )
    assert result.compressed.splitlines() == [
        sentences[0], sentences[1], "[~18 sentences omitted]",
    ]


def test_default_retention_ratio_scales_past_fifty_sentences():
    sentences = [
        f"Background observation {index} describes the archived experiment and measured outcomes."
        for index in range(1000)
    ]
    result = TextCompressor(keep_ratio=0.5).compress("\n".join(sentences))
    retained = [line for line in result.compressed.splitlines() if not line.startswith("[~")]
    assert len(retained) == 500
    assert set(retained).issubset(sentences)
    assert result.tokens_saved > 0


def test_full_retention_preserves_original_bytes():
    content = "  Original    spacing.\n\n\nSecond line\twith tabs.  \n" * 120
    result = TextCompressor(keep_ratio=1.0).compress(content)
    assert result.compressed == content
    assert result.tokens_saved == 0


def test_explicit_sentence_cap_still_limits_selection():
    content = "\n".join(
        f"Observation {index} describes detailed background information about the archived experiment."
        for index in range(200)
    )
    result = TextCompressor(keep_ratio=1.0, max_sentences=10).compress(content)
    retained = [line for line in result.compressed.splitlines() if not line.startswith("[~")]
    assert len(retained) == 10
    assert result.tokens_saved > 0


def test_explicit_cap_can_be_lower_than_tiny_document_threshold():
    content = "\n".join(
        f"Observation {index} provides detailed background evidence for this experiment."
        for index in range(20)
    )
    result = TextCompressor(max_sentences=1).compress(content)
    assert len([line for line in result.compressed.splitlines() if not line.startswith("[~")]) == 1


def test_invalid_sentence_limits_rejected():
    import pytest

    for options in [
        {"min_sentences": 0}, {"min_sentences": -1}, {"min_sentences": 1.5},
        {"max_sentences": 0}, {"max_sentences": -1}, {"max_sentences": 1.5},
        {"min_sentences": True}, {"max_sentences": False},
    ]:
        with pytest.raises(ValueError):
            TextCompressor(**options)


def test_mmr_recovers_distinct_constraint_in_same_sentence_budget():
    evidence = 'The key is not changed without approval.'
    background = [
        f'Background checkpoint record_{index} confirms key approval review workflow status remains unchanged.'
        for index in range(20)
    ]
    content = '\n'.join([*background, evidence])
    baseline = TextCompressor(keep_ratio=0.1, min_sentences=1, max_sentences=3).compress(content)
    diverse = TextCompressor(keep_ratio=0.1, min_sentences=1, max_sentences=3, selection_strategy='mmr').compress(content)
    assert evidence not in baseline.compressed
    assert evidence in diverse.compressed
    for result in [baseline, diverse]:
        assert len([line for line in result.compressed.splitlines() if not line.startswith('[~')]) == 2
    assert diverse.compressed_token_count <= baseline.compressed_token_count
    assert diverse.metadata['selection_strategy'] == 'mmr'


def test_mmr_preserves_all_query_evidence_even_above_selection_cap():
    evidence = [f'Zephyr record {index} requires exact approval code K{index}.' for index in range(80)]
    content = '\n'.join([*['Background archive information.' for _ in range(100)], *evidence])
    result = TextCompressor(keep_ratio=0.01, max_sentences=1, selection_strategy='mmr').compress(content, query_terms={'zephyr'})
    assert all(sentence in result.compressed for sentence in evidence)


def test_mmr_selection_is_deterministic_and_fills_large_retention_targets():
    from legroom.compressors.text_compressor import _score_sentences, _select_mmr

    sentences = [f'Background observation {index} has detailed evidence about archived processing.' for index in range(600)]
    scores = sorted(_score_sentences(sentences), reverse=True)
    selected = _select_mmr(sentences, scores, {599}, 300)
    assert len(selected) == 300
    assert 599 in selected
    assert selected == _select_mmr(sentences, scores, {599}, 300)


def test_mmr_configuration_reaches_pipeline():
    from legroom import CompressConfig, compress

    evidence = 'The key is not changed without approval.'
    source = '\n'.join([
        *[f'Background checkpoint record_{index} confirms key approval review workflow status remains unchanged.' for index in range(20)],
        evidence,
    ])
    messages = [{'role': 'assistant', 'content': source}, {'role': 'user', 'content': 'Summarize context.'}]
    config = CompressConfig(text_keep_ratio=0.1, text_selection_strategy='mmr', protect_recent=0,
                            output_shaping=False, cross_turn_dedup_enabled=False,
                            read_lifecycle_enabled=False, ccr_enabled=False)
    result = compress(messages, config=config)
    assert evidence in result.messages[0]['content']
    assert result.tokens_saved > 0


def test_text_selector_rejects_unknown_strategy():
    import pytest

    with pytest.raises(ValueError, match='selection_strategy'):
        TextCompressor(selection_strategy='unknown')


def test_unicode_capitals_cjk_punctuation_and_closing_quotes_split_correctly():
    assert _split_sentences('Первый факт. Следующий факт! Последний вопрос?') == [
        'Первый факт.', 'Следующий факт!', 'Последний вопрос?',
    ]
    assert _split_sentences('Primeiro fato. Água requer cuidado. Órion não deve reiniciar!') == [
        'Primeiro fato.', 'Água requer cuidado.', 'Órion não deve reiniciar!',
    ]
    assert _split_sentences('「東京。」「次の記録！」最後？') == [  # noqa: RUF001
        '「東京。」', '「次の記録！」', '最後？',  # noqa: RUF001
    ]
    assert _split_sentences('He said "Stop." Then he left.') == ['He said "Stop."', 'Then he left.']


def test_cyrillic_paragraph_compression_preserves_exact_query_evidence():
    evidence = 'Операция орёл не должна включаться без разрешения.'
    source = ' '.join([
        *[f'Регулярная проверка записи {index} завершилась без изменений.' for index in range(20)],
        evidence,
    ])
    result = TextCompressor(keep_ratio=0.1, min_sentences=1, max_sentences=3).compress(
        source, query_terms=extract_query_terms('Какие ограничения для операции орёл?'),
    )
    assert evidence in result.compressed
    assert result.tokens_saved > 0
    assert len(_split_sentences(source)) == 21


def test_cjk_paragraph_without_sentence_spaces_preserves_identifier_evidence():
    evidence = '鍵 KEY_K73 は変更禁止です。'
    source = ''.join([
        *[f'通常の記録{index}は変更されていません。' for index in range(20)], evidence,
    ])
    result = TextCompressor(keep_ratio=0.1, min_sentences=1, max_sentences=3).compress(
        source, query_terms=extract_query_terms('KEY_K73'),
    )
    assert len(_split_sentences(source)) == 21
    assert evidence in result.compressed
    assert result.tokens_saved > 0


def test_unicode_splitter_preserves_abbreviations_decimals_and_long_abbreviation_runs():
    assert _split_sentences('Dr. Smith measured 3.14. Next, Prof. Jones checked it.') == [
        'Dr. Smith measured 3.14.', 'Next, Prof. Jones checked it.',
    ]
    assert _split_sentences('E.g. This example stays together. Another sentence follows.') == [
        'E.g. This example stays together.', 'Another sentence follows.',
    ]
    source = 'Dr. ' * 5000 + 'Smith arrived.'
    assert _split_sentences(source) == [source]


def test_unicode_sentence_boundaries_reach_full_pipeline_with_query_retention():
    from legroom import CompressConfig, compress

    documents = [
        (' '.join(f'Регулярная проверка записи {index} завершилась без изменений.' for index in range(20)),
         'Операция орёл не должна включаться без разрешения.', 'орёл', ' '),
        (''.join(f'通常の記録{index}は変更されていません。' for index in range(20)),
         '鍵 KEY_K73 は変更禁止です。', 'KEY_K73', ''),
    ]
    for background, evidence, query, separator in documents:
        source = background + separator + evidence
        messages = [{'role': 'assistant', 'content': source}, {'role': 'user', 'content': query}]
        result = compress(messages, config=CompressConfig(
            text_keep_ratio=0.1, protect_recent=0, output_shaping=False,
            cross_turn_dedup_enabled=False, read_lifecycle_enabled=False, ccr_enabled=False,
        ))
        assert evidence in result.messages[0]['content']
        assert result.messages[-1] == messages[-1]
        assert result.tokens_saved > 0
