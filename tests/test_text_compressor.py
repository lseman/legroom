"""Regression coverage for query evidence and document-specific text ranking."""

import json
import math
import re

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
    router = ContentRouter()
    content = json.dumps([{"id": i, "status": "ordinary"} for i in range(100)])
    result = router.compress(content, query_terms={"ordinary"})
    assert result is not None
    assert router.get_stats()["cache_size"] == 0
    unconditioned = router.compress(content)
    fresh = ContentRouter().compress(content)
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
        "[4 sentences omitted]", sentences[4],
        "[10 sentences omitted]", sentences[15],
        "[9 sentences omitted]", sentences[25],
        "[4 sentences omitted]",
    ]
    assert result.tokens_saved > 0
    from legroom.analysis.tokenizer import count_tokens

    previous_markers = result.compressed.replace("[4 sentences", "[~4 sentences").replace(
        "[10 sentences", "[~10 sentences",
    ).replace("[9 sentences", "[~9 sentences")
    assert count_tokens(result.compressed) == count_tokens(previous_markers) - 4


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
        sentences[0], sentences[1], "[18 sentences omitted]",
    ]


def test_default_retention_ratio_scales_past_fifty_sentences():
    sentences = [
        f"Background observation {index} describes the archived experiment and measured outcomes."
        for index in range(1000)
    ]
    result = TextCompressor(keep_ratio=0.5).compress("\n".join(sentences))
    retained = [line for line in result.compressed.splitlines() if not re.fullmatch(r"\[\d+ sentences omitted\]", line)]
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
    retained = [line for line in result.compressed.splitlines() if not re.fullmatch(r"\[\d+ sentences omitted\]", line)]
    assert len(retained) == 10
    assert result.tokens_saved > 0


def test_explicit_cap_can_be_lower_than_tiny_document_threshold():
    content = "\n".join(
        f"Observation {index} provides detailed background evidence for this experiment."
        for index in range(20)
    )
    result = TextCompressor(max_sentences=1).compress(content)
    assert len([line for line in result.compressed.splitlines() if not re.fullmatch(r"\[\d+ sentences omitted\]", line)]) == 1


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
        assert len([line for line in result.compressed.splitlines() if not re.fullmatch(r"\[\d+ sentences omitted\]", line)]) == 2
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


def test_retained_query_evidence_preserves_literal_spaces_and_tabs():
    evidence = 'Zephyr requires the literal value "north  zone\twest" exactly.'
    content = _document() + "\n" + evidence
    result = TextCompressor(min_sentences=1, max_sentences=1).compress(
        content, query_terms={"zephyr"},
    )
    assert evidence in result.compressed
    assert result.tokens_saved > 0


def test_short_text_preserves_source_layout():
    content = '\tLiteral key: "north  zone\twest".\n\n\n'
    result = TextCompressor().compress(content)
    assert result.compressed == content
    assert result.tokens_saved == 0


def test_all_retained_sentences_preserve_original_layout():
    content = '\tZephyr has a literal "two  spaces".\r\n\r\n\tZephyr keeps\ttabs.\r\n'
    result = TextCompressor(min_sentences=1, max_sentences=1).compress(
        content, query_terms={"zephyr"},
    )
    assert result.compressed == content
    assert result.tokens_saved == 0


def test_pipeline_retains_query_value_whitespace():
    from legroom import CompressConfig, compress

    evidence = 'Zephyr requires the literal value "north  zone\twest" exactly.'
    content = "\n".join([
        *[f"Routine background archive processing completes normally for batch {i}." for i in range(60)],
        evidence,
    ])
    result = compress([
        {"role": "tool", "tool_call_id": "archive", "content": content},
        {"role": "user", "content": "What does Zephyr require?"},
    ], config=CompressConfig(protect_recent=0, ccr_enabled=False))
    assert evidence in result.messages[0]["content"]
    assert len(result.messages[0]["content"]) < len(content)


def test_query_evidence_keeps_following_pronoun_constraints():
    subject = 'Zephyr rollout is scheduled.'
    constraint = 'It must never proceed without KEY_73 approval.'
    continuation = 'Its approval expires after 17 minutes.'
    unrelated = 'Orion rollout requires a separate unrelated review.'
    content = _document() + '\n' + ' '.join([subject, constraint, continuation, unrelated])
    for strategy in ('tfidf', 'mmr'):
        result = TextCompressor(min_sentences=1, max_sentences=1, selection_strategy=strategy).compress(
            content, query_terms={'zephyr'},
        )
        assert subject in result.compressed
        assert constraint in result.compressed
        assert continuation in result.compressed
        assert unrelated not in result.compressed
        assert result.tokens_saved > 0


def test_pronoun_constraint_retention_reaches_pipeline():
    from legroom import CompressConfig, compress

    constraint = 'It must never proceed without KEY_73 approval.'
    source = '\n'.join([
        *[f'Routine background checkpoint {i} completed without changes.' for i in range(40)],
        f'Zephyr rollout is scheduled. {constraint}',
    ])
    result = compress([
        {'role': 'assistant', 'content': source}, {'role': 'user', 'content': 'Zephyr'},
    ], config=CompressConfig(
        protect_recent=0, text_keep_ratio=0.01, ccr_enabled=False,
    ))
    assert constraint in result.messages[0]['content']
    assert result.tokens_saved > 0


def test_pipeline_query_evidence_preserves_literal_escape_bytes_in_native_and_scalar_text():
    from legroom import CompressConfig, compress

    evidence = 'Zephyr literal is \x1b[31mTOKEN_73\x1b[0m exactly.'
    source = '\n'.join([
        *[f'Routine checkpoint {i} completed normally.' for i in range(40)], evidence,
    ])
    for native in (False, True):
        body = [{'type': 'output_text', 'text': source}] if native else source
        messages = [{'role': 'assistant', 'content': body}, {'role': 'user', 'content': 'Find Zephyr literal.'}]
        result = compress(messages, config=CompressConfig(protect_recent=0, ccr_enabled=False))
        output = result.messages[0]['content'][0]['text'] if native else result.messages[0]['content']
        assert evidence in output
        assert result.tokens_saved > 0
        assert result.messages[-1] == messages[-1]


def test_explicit_protection_preserves_escape_bytes_without_query_terms():
    from legroom.runtime.pipeline import CompressPhase

    evidence = 'Literal value is \x1b[31mTOKEN_73\x1b[0m exactly.'
    source = 'Routine background discussion continues.\n' * 40 + evidence
    result = CompressPhase()._compress_single(
        {'role': 'assistant', 'content': source}, set(), 'gpt-4o', protected_sentences={evidence},
    )
    assert evidence in result['content']
    assert len(result['content']) < len(source)


def test_explicit_protection_retains_backward_reference_chain():
    from legroom.compressors.text_compressor import TextCompressor

    anchor = 'Zephyr replica is configured for disaster recovery.'
    chain = ['It remains read-only.', 'Its key rotation requires operator approval.']
    source = '\n'.join([anchor, *chain, *[
        f'Routine checkpoint {i} completed with ordinary background details.' for i in range(40)
    ]])
    for strategy in ('tfidf', 'mmr'):
        result = TextCompressor(keep_ratio=0.01, max_sentences=1, selection_strategy=strategy).compress(
            source, protected_sentences={anchor},
        )
        assert anchor in result.compressed
        assert all(sentence in result.compressed for sentence in chain)
        assert result.tokens_saved > 0


def test_native_blocks_keep_explicit_protection_and_adjacent_reference_chain():
    from legroom.runtime.pipeline import CompressPhase

    anchor = 'Replica is ready.'
    continuation = 'It stays read-only. Its key stays unchanged.'
    background = '\n'.join(f'Routine checkpoint {i} completed with ordinary background details.' for i in range(40))
    for block_type in ('text', 'input_text', 'output_text'):
        for query_terms in (set(), {'unrelated'}):
            message = {'role': 'assistant', 'content': [
                {'type': block_type, 'text': background + '\n' + anchor},
                {'type': block_type, 'text': continuation + '\n' + background},
            ]}
            phase = CompressPhase(text_keep_ratio=0.01)
            phase._router._text_compressor.max_sentences = 1
            result = phase._compress_single(
                message, query_terms, 'gpt-4o', protected_sentences={anchor},
            )
            assert anchor in result['content'][0]['text']
            assert continuation in result['content'][1]['text'].replace('\n', ' ')
            assert sum(len(block['text']) for block in result['content']) < sum(
                len(block['text']) for block in message['content']
            )
            assert [block['type'] for block in result['content']] == [block_type, block_type]


def test_final_routing_cannot_drop_explicit_protection_or_its_reference_chain(monkeypatch):
    from legroom.compressors.compressor_registry import CompressOutput
    from legroom.runtime import pipeline

    anchor = 'Replica is ready.'
    continuation = 'It stays read-only.'
    source = anchor + '\n' + continuation + '\n' + 'Routine background text. ' * 60
    for drop_anchor in (False, True):
        phase = pipeline.CompressPhase()
        routed = 'Routine replacement.' if drop_anchor else anchor
        monkeypatch.setattr(phase._router, 'compress', lambda *args, routed=routed, **kwargs: CompressOutput(
            routed, 1000, 10, 'test_router', content_type='json',
        ))
        result = phase._compress_single(
            {'role': 'assistant', 'content': source}, set(), 'gpt-4o', protected_sentences={anchor},
        )
        assert result['content'] == source


def test_embedded_json_rewrite_cannot_remove_protected_source_text(monkeypatch):
    from legroom.runtime import pipeline

    anchor = 'Replica evidence is {"replica": "B", "mode": "read-only"}.'
    source = anchor + '\n' + 'Routine background discussion continues.\n' * 60
    monkeypatch.setattr(pipeline, 'route_embedded_json', lambda content, dispatch: content.replace('read-only', 'unknown'))
    result = pipeline.CompressPhase()._compress_single(
        {'role': 'assistant', 'content': source}, set(), 'gpt-4o', protected_sentences={anchor},
    )
    assert result['content'] == source


def test_frequent_requested_identifier_retains_all_evidence_despite_rare_distractor():
    from legroom.analysis.query_relevance import extract_query_terms
    from legroom.compressors.text_compressor import TextCompressor

    evidence = [f'batch079 observation {index} requires operator approval.' for index in range(8)]
    source = '\n'.join([*evidence, 'Unrelated errors were observed elsewhere.', 'Background discussion continues.'])
    result = TextCompressor(keep_ratio=0.01, max_sentences=1).compress(
        source, query_terms=extract_query_terms('Summarize batch079 errors'),
    )
    assert all(sentence in result.compressed for sentence in evidence)


def test_bounded_word_sharing_preserves_exact_scoring_and_tie_order():
    import random

    from legroom.compressors.text_compressor import _score_sentences, _tokenize

    randomizer = random.Random(731)
    for vocabulary in (['ordinary', 'shared', 'context', 'not', '東京'], [f'term{i}' for i in range(2000)]):
        sentences = [' '.join(randomizer.choices(vocabulary, k=randomizer.randrange(1, 18))) for _ in range(120)]
        tokens = [_tokenize(sentence) for sentence in sentences]
        idf = _compute_idf_fast(len(sentences), tokens)
        expected = []
        for index, words in enumerate(tokens):
            total = 0.0
            for word in words:
                total += idf[word]
            position = 1 + 0.5 * (1 - index / 30) if index < 30 else 1.0
            length = 0.5 + 0.1 * len(words) if len(words) < 5 else 1.0
            expected.append((total / len(words) * position * length, index))
        assert _score_sentences(sentences) == expected


def test_discourse_prefixed_reference_chain_survives_tight_sentence_cap():
    anchor = 'Zephyr is enabled.'
    for prefix in ('However,', 'But', 'Nevertheless,', 'Therefore,', 'Instead,', 'Otherwise,'):
        constraint = f'{prefix} it must remain read-only.'
        consequence = 'Its key rotation requires operator approval.'
        source = '\n'.join([anchor, constraint, consequence, 'Routine background discussion.\n' * 40])
        for strategy in ('tfidf', 'mmr'):
            result = TextCompressor(keep_ratio=0.01, max_sentences=1, selection_strategy=strategy).compress(
                source, query_terms=extract_query_terms('Zephyr'),
            )
            assert anchor in result.compressed
            assert constraint in result.compressed
            assert consequence in result.compressed
            assert result.tokens_saved > 0


def test_discourse_word_without_backward_reference_does_not_extend_protection():
    from legroom.compressors.text_compressor import _protected_sentence_indices

    sentences = ['Zephyr is enabled.', 'However, Orion runs independently.', 'Its configuration differs.']
    assert _protected_sentence_indices(sentences, {'zephyr'}) == {0}


def test_adaptive_keeps_neighbors_exceptions_and_discontinuities():
    rows = [
        f"Station sensor_{i:03} reports normal status with reading {100 + i}."
        for i in range(60)
    ]
    rows[12] = "Station sensor_012 reports normal status with reading 999."
    rows[44] = "Station sensor_044 requires manual review before restart."
    source = "\n".join(rows)
    query = {"sensor_029"}
    result = TextCompressor(selection_strategy="adaptive").compress(source, query_terms=query)
    baseline = TextCompressor().compress(source, query_terms=query)
    assert result.compressed_token_count < baseline.compressed_token_count
    retained = result.compressed.splitlines()
    for index in (0, 11, 12, 13, 28, 29, 30, 43, 44, 45, 59):
        assert rows[index] in retained
    assert rows[20] not in retained
    assert "sentences omitted]" in result.compressed


def test_adaptive_falls_back_without_evidence_or_predictable_runs():
    numbered = "\n".join(f"Checkpoint row_{i} is awaiting approval." for i in range(50))
    irregular = "\n".join(f"Checkpoint row_{i * i} is awaiting approval." for i in range(50))
    for source, query in (
        (numbered, set()), (numbered, {"missing"}), (numbered, {"approval"}),
        (irregular, {"row_25"}), ("\n".join(numbered.splitlines()[:10]), {"row_4"}),
    ):
        expected = TextCompressor().compress(source, query_terms=query)
        result = TextCompressor(selection_strategy="adaptive").compress(source, query_terms=query)
        assert result.compressed == expected.compressed


def test_adaptive_handles_large_digit_strings_and_noop_ratio():
    digits = "9" * 5000
    source = "\n".join(f"Report entry_{i} confirms status {digits}{i}." for i in range(15))
    result = TextCompressor(selection_strategy="adaptive").compress(source, query_terms={"entry_6"})
    assert "Report entry_6 " in result.compressed
    noop = TextCompressor(selection_strategy="adaptive", keep_ratio=1.0)
    assert noop.compress(source, query_terms={"entry_6"}).compressed == source
