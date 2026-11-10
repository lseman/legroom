"""Token-cache admission and bounded model alias retention."""

import pytest

from legroom.analysis.tokenizer import _TokenCache, get_encoding


def test_token_cache_disabled_and_replacement_admission():
    disabled = _TokenCache(maxsize=0)
    disabled.put('key', 10)
    assert disabled.get('key') is None
    cache = _TokenCache(maxsize=2)
    cache.put('a', 1)
    cache.put('b', 2)
    cache.put('a', 3)
    cache.put('c', 4)
    assert cache.get('a') == 3
    assert cache.get('b') is None
    assert cache.get('c') == 4


@pytest.mark.parametrize('capacity', [-1, True, 1.5])
def test_invalid_token_cache_capacity(capacity):
    with pytest.raises(ValueError, match='nonnegative integer'):
        _TokenCache(maxsize=capacity)


def test_model_alias_cache_is_bounded_without_changing_encoding_resolution():
    for index in range(300):
        assert get_encoding(f'unknown-local-model-alias-{index}').name == 'cl100k_base'
    assert get_encoding.cache_info().currsize <= 128
    assert get_encoding('gpt-4o').name == 'o200k_base'
    assert get_encoding('gpt-4').name == 'cl100k_base'


def test_equivalent_encoding_aliases_share_counts_but_distinct_encodings_do_not(monkeypatch):
    from legroom.analysis import tokenizer as module

    cache = _TokenCache()
    monkeypatch.setattr(module, 'token_cache', cache)
    text = 'Source evidence with exact values and Unicode 東京. ' * 30
    expected = len(get_encoding('gpt-4').encode_ordinary(text))
    assert module.count_tokens(text, 'gpt-4') == expected
    assert cache.misses == 1
    assert module.count_tokens(text, 'unknown-local-alias') == expected
    assert module.count_tokens(text, 'claude-3-opus') == expected
    assert cache.hits == 2
    native = len(get_encoding('gpt-4o').encode_ordinary(text))
    assert module.count_tokens(text, 'gpt-4o') == native
    assert cache.misses == 2
    assert module.count_tokens(text, 'gpt-4o-mini') == native
    assert cache.hits == 3
