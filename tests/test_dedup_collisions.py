"""Hash collisions must never substitute distinct source evidence."""

from legroom.analysis.cross_turn_dedup import DedupBlock, dedup_blocks


def test_collision_buckets_require_exact_equality_and_keep_first_occurrence(monkeypatch):
    monkeypatch.setattr('legroom.analysis.cross_turn_dedup._fast_hash', lambda content: 'collision')
    first = 'Shared source evidence. ' * 20 + 'Approval KEY_73.'
    second = 'Shared source evidence. ' * 20 + 'Approval KEY_97.'
    blocks = [DedupBlock(i, text) for i, text in enumerate((first, second, second, first))]
    result = dedup_blocks(blocks)
    assert result[0].content == first
    assert result[1].content == second
    assert 'identical to block 1' in result[2].content
    assert 'identical to block 0' in result[3].content
    assert dedup_blocks(blocks[:2])[1].content == result[1].content


def test_pipeline_retains_distinct_evidence_under_hash_collision(monkeypatch):
    from legroom import CompressConfig, compress

    monkeypatch.setattr('legroom.analysis.cross_turn_dedup._fast_hash', lambda content: 'collision')
    background = 'Shared routine source evidence remains available for the audit. ' * 20
    result = compress([
        {'role': 'tool', 'tool_call_id': 'first', 'content': background + 'Approval KEY_73.'},
        {'role': 'tool', 'tool_call_id': 'second', 'content': background + 'Approval KEY_97.'},
        {'role': 'user', 'content': 'Find KEY_97.'},
    ], config=CompressConfig(protect_recent=0, ccr_enabled=False))
    assert 'KEY_97' in result.messages[1]['content']
    assert result.messages[1]['tool_call_id'] == 'second'


def test_duplicate_pointer_must_save_tokens_for_requested_model():
    from legroom.analysis.tokenizer import count_tokens

    cheap = 'x' + ' ' * 210 + 'y'
    valuable = 'Distinct audit evidence must remain available for every deployment review.\n' * 20
    for model in ('gpt-4', 'gpt-4o'):
        texts = [cheap, cheap, valuable, valuable]
        result = dedup_blocks([DedupBlock(i, text) for i, text in enumerate(texts)], model=model)
        assert result[1].content == cheap
        assert 'identical to block 2' in result[3].content
        for original, compressed in zip(texts, result, strict=True):
            assert count_tokens(compressed.content, model) <= count_tokens(original, model)


def test_pipeline_keeps_cheap_duplicates_while_factoring_costly_ones():
    from legroom import CompressConfig, compress

    cheap = 'x' + ' ' * 210 + 'y'
    valuable = 'Distinct audit evidence must remain available for every deployment review.\n' * 20
    messages = [{'role': 'assistant', 'content': text} for text in (cheap, cheap, valuable, valuable)]
    result = compress(messages, config=CompressConfig(
        protect_recent=0, query_aware=False, compress_enabled=False,
        thinking_compact_enabled=False, ccr_enabled=False,
    ))
    assert result.messages[1]['content'] == cheap
    assert 'identical to block 2' in result.messages[3]['content']
    assert result.tokens_saved > 0


def test_pipeline_deduplicates_final_blocks_after_content_rewrites():
    from legroom import CompressConfig, compress

    source = '\n'.join([
        *[f'Routine archive entry {i} completed without changes.' for i in range(40)],
        'Approval KEY_97 is required.',
    ])
    result = compress([
        {'role': 'assistant', 'content': source},
        {'role': 'assistant', 'content': source},
        {'role': 'user', 'content': 'Summarize the archive.'},
    ], config=CompressConfig(protect_recent=0, ccr_enabled=False))
    anchor = result.messages[0]['content']
    assert len(anchor) < len(source)
    assert result.messages[1]['content'] == f'[identical to block 0 — {len(anchor)} chars omitted]'
    applied = [phase['name'] for phase in result.metadata['phase_reports']]
    assert applied.index('cross_turn_dedup') > applied.index('Compression')
    assert applied.index('cross_turn_dedup') > applied.index('thinking_compactor')


def test_final_dedup_indices_include_inserted_retrieval_instructions():
    from legroom import CompressConfig, compress
    from legroom.ccr.compression_store import CompressionStore

    store = CompressionStore()
    key = store.store('original evidence', 'summary')
    source = 'Distinct audit evidence remains available for deployment review.\n' * 60 + f'<<ccr:{key}>>'
    result = compress([
        {'role': 'system', 'content': 'Keep this policy exact.'},
        {'role': 'assistant', 'content': source},
        {'role': 'assistant', 'content': source},
        {'role': 'user', 'content': 'Summarize.'},
    ], config=CompressConfig(
        protect_recent=0, compress_enabled=False, thinking_compact_enabled=False,
    ), compression_store=store)
    assert len(result.messages) == 5
    assert result.messages[1]['content'] == 'Keep this policy exact.'
    assert result.messages[2]['content'] == source
    assert result.messages[3]['content'] == f'[identical to block 2 — {len(source)} chars omitted]'


def test_protected_duplicate_does_not_reject_other_savings():
    from legroom import CompressConfig, compress

    policy = 'Keep these exact policy instructions. ' * 30
    evidence = 'Distinct tool evidence must remain available for audit review. ' * 30
    messages = [
        {'role': 'system', 'content': policy},
        {'role': 'assistant', 'content': evidence},
        {'role': 'assistant', 'content': evidence},
        {'role': 'user', 'content': policy},
    ]
    result = compress(messages, config=CompressConfig(
        protect_recent=0, compress_enabled=False, thinking_compact_enabled=False, ccr_enabled=False,
    ))
    assert result.messages[0] == messages[0]
    assert result.messages[-1] == messages[-1]
    assert 'identical to block 1' in result.messages[2]['content']
    assert next(p for p in result.metadata['phase_reports'] if p['name'] == 'cross_turn_dedup')['status'] == 'applied'


def test_final_dedup_preserves_recent_window_even_without_risk_policy():
    from legroom import CompressConfig, compress

    source = 'Complete source evidence must remain available for review. ' * 30
    messages = [{'role': 'assistant', 'content': source} for _ in range(4)]
    result = compress(messages, config=CompressConfig(
        protect_recent=2, risk_policy_enabled=False, compress_enabled=False,
        thinking_compact_enabled=False, ccr_enabled=False,
    ))
    assert 'identical to block 0' in result.messages[1]['content']
    assert result.messages[-2:] == messages[-2:]
