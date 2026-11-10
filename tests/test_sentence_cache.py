"""Sentence cache retention, concurrency, and mutation isolation."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from legroom.compressors import text_compressor
from legroom.compressors.text_compressor import _SentenceSplitCache, _split_sentences


def test_sentence_cache_returns_independent_lists():
    cache = _SentenceSplitCache()
    source = "First sentence. Another sentence!"
    first = cache.split(source)
    first.clear()
    second = cache.split(source)
    assert second == _split_sentences(source)
    second.append("Injected evidence")
    assert cache.split(source) == _split_sentences(source)
    assert cache.stats()["entries"] == 1


def test_byte_limit_preserves_small_cached_results(monkeypatch):
    cache = _SentenceSplitCache(max_bytes=500)
    source = "Small sentence."
    assert cache.split(source) == [source]
    original = text_compressor._split_sentences
    calls = []

    def record(text):
        calls.append(text)
        return original(text)

    monkeypatch.setattr(text_compressor, "_split_sentences", record)
    large = "é" * 2000
    assert cache.split(large) == [large]
    assert cache.split(source) == [source]
    assert calls == [large]
    assert cache.stats()["entries"] == 1
    assert cache.stats()["retained_bytes"] <= 500


@pytest.mark.parametrize("options", [{"max_entries": 2}, {"max_bytes": 500}])
def test_capacity_limit_uses_lru(monkeypatch, options):
    cache = _SentenceSplitCache(**options)
    for source in ["First.", "Second.", "First.", "Third."]:
        cache.split(source)
    original = text_compressor._split_sentences
    calls = []

    def record(text):
        calls.append(text)
        return original(text)

    monkeypatch.setattr(text_compressor, "_split_sentences", record)
    cache.split("First.")
    cache.split("Second.")
    assert calls == ["Second."]
    assert cache.stats()["entries"] == 2


@pytest.mark.parametrize("options", [{"max_entries": 0}, {"max_bytes": 0}])
def test_disabled_cache_does_not_retain(options):
    cache = _SentenceSplitCache(**options)
    assert cache.split("Evidence.") == ["Evidence."]
    assert cache.stats()["entries"] == 0
    assert cache.stats()["retained_bytes"] == 0


@pytest.mark.parametrize("options", [{"max_entries": -1}, {"max_bytes": -1}])
def test_negative_cache_capacity_rejected(options):
    with pytest.raises(ValueError):
        _SentenceSplitCache(**options)


def test_concurrent_splits_preserve_results_and_accounting():
    cache = _SentenceSplitCache(max_entries=5, max_bytes=3000)
    sources = [f"Observation {index}. Next sentence!" for index in range(20)] * 20
    with ThreadPoolExecutor(max_workers=8) as executor:
        actual = list(executor.map(cache.split, sources))
    assert actual == [_split_sentences(source) for source in sources]
    stats = cache.stats()
    assert stats["entries"] <= 5
    assert stats["retained_bytes"] <= 3000
    assert stats["retained_bytes"] == sum(size for _, size in cache._cache.values())
