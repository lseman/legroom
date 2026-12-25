"""Source text may contain tokenizer control-token spellings literally."""

import pytest

from legroom.analysis.tokenizer import count_tokens, count_tokens_messages, get_encoding


@pytest.mark.parametrize('model', ['gpt-4o', 'gpt-4'])
@pytest.mark.parametrize('repeat', [1, 20])
def test_literal_special_spellings_count_as_ordinary_text(model, repeat):
    encoding = get_encoding(model)
    for special in encoding.special_tokens_set:
        text = f'literal {special} evidence ' * repeat
        expected = len(encoding.encode_ordinary(text))
        assert count_tokens(text, model) == expected
        assert count_tokens(text, model) == expected  # Also exercise a cache hit.


def test_structured_messages_can_contain_reserved_token_spellings():
    message = {
        'role': 'assistant', 'content': 'Literal <|endoftext|>.',
        'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {
            'name': 'lookup', 'arguments': '{"literal":"<|endoftext|>"}',
        }}],
    }
    assert count_tokens_messages([message]) > count_tokens(message['content'])


def test_pipeline_keeps_literal_control_spelling_in_query_evidence():
    from legroom import CompressConfig, compress

    evidence = 'Zephyr literal is <|endoftext|> and must remain exact.'
    source = '\n'.join([
        *[f'Routine background processing completes normally for batch {i}.' for i in range(40)],
        evidence,
    ])
    result = compress([
        {'role': 'tool', 'tool_call_id': 'archive', 'content': source},
        {'role': 'user', 'content': 'What is the Zephyr literal?'},
    ], config=CompressConfig(protect_recent=0, ccr_enabled=False))
    assert evidence in result.messages[0]['content']
    assert result.tokens_saved > 0


def test_optional_token_paths_accept_literal_control_spellings():
    from legroom.compressors.token_boundary_aligner import TokenBoundaryAligner
    from legroom.compressors.token_normalizer import TokenNormalizer

    text = 'Literal <|endoftext|> evidence.'
    normalizer = TokenNormalizer()
    for model in ('gpt-4', 'gpt-4o', 'gpt-4'):
        expected = get_encoding(model).encode_ordinary(text)
        verified = normalizer.verify(text, expected, model=model, backend='llama_cpp')
        assert verified.verified
        assert verified.token_count == len(expected)
        assert normalizer.optimize(text, model=model, backend='llama_cpp').text == text
        aligned = TokenBoundaryAligner().align(text, model=model, backend='llama_cpp')
        assert aligned.text == text
        assert aligned.original_tokens == expected


@pytest.mark.parametrize('text', [
    'x="' + ' ' * 200 + '"',
    'x=" \t \t "',
    'a\n\n\n\n\nb',
    'a\r\n\t\t\n  b',
    'cafe\u0301 🦉 literal <|endoftext|>',
])
def test_optional_token_transforms_preserve_source_exactly(text):
    from legroom.compressors.token_boundary_aligner import TokenBoundaryAligner
    from legroom.compressors.token_normalizer import TokenNormalizer

    for model in ('gpt-4', 'gpt-4o'):
        encoding = get_encoding(model)
        tokens = encoding.encode_ordinary(text)
        result = TokenNormalizer().optimize(text, model=model, backend='llama_cpp')
        assert result.text == text
        assert result.token_count == len(tokens)
        assert result.verified
        aligned = TokenBoundaryAligner().align(text, model=model, backend='llama_cpp')
        assert aligned.text == text
        assert aligned.aligned_tokens == tokens
        assert aligned.boundary_shifts == 0
        assert aligned.verified


def test_token_fingerprints_cover_tail_evidence_and_encoding():
    from legroom.compressors.token_normalizer import TokenNormalizer

    normalizer = TokenNormalizer()
    prefix = 'Shared background evidence. ' * 2000
    left = prefix + 'Approval code is KEY_73.'
    right = prefix + 'Approval code is KEY_97.'
    encoding = get_encoding('gpt-4o')
    assert encoding.encode_ordinary(left)[:16] == encoding.encode_ordinary(right)[:16]
    a = normalizer.verify(left, backend='llama_cpp')
    b = normalizer.verify(right, backend='llama_cpp')
    assert a.token_fingerprint != b.token_fingerprint
    assert len(a.token_fingerprint) == 64
    assert normalizer.optimize(left, backend='llama_cpp').token_fingerprint == a.token_fingerprint
    assert normalizer.verify(left, backend='llama_cpp').token_fingerprint == a.token_fingerprint
    # Empty sequences are identical; their representation identities are not.
    assert normalizer.verify('', model='gpt-4', backend='llama_cpp').token_fingerprint != normalizer.verify(
        '', model='gpt-4o', backend='llama_cpp',
    ).token_fingerprint


def test_fingerprint_matches_direct_tokens_with_literal_special_spellings():
    from legroom.compressors.kv_cache_fingerprinter import KVCacheFingerprinter

    fingerprinter = KVCacheFingerprinter()
    text = "literal <|endoftext|> in source"
    for model in ("gpt-4o", "gpt-4", "local-alias"):
        tokens = get_encoding(model).encode_ordinary(text)
        assert fingerprinter.fingerprint(text, model) == fingerprinter.fingerprint_tokens(tokens)
