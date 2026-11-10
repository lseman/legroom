"""Bounded compression cache admission and concurrent accounting."""

import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from legroom.runtime.pipeline import ContentHashCache


def test_cache_byte_limit_and_lru():
    size = sys.getsizeof('a' * 64) + sys.getsizeof('value')
    cache = ContentHashCache(maxsize=10, max_bytes=size * 2)
    cache.put('a', 'value')
    cache.put('b', 'value')
    assert cache.get('a') == 'value'
    cache.put('c', 'value')
    assert cache.get('b') is None
    assert cache.get('a') == cache.get('c') == 'value'
    assert cache.retained_bytes == size * 2
    cache.put('a', 'x' * 10000)
    assert cache.get('a') == 'value'
    cache.clear()
    assert cache.size == cache.retained_bytes == cache.hits == cache.misses == 0


@pytest.mark.parametrize('kwargs', [{'maxsize': 0}, {'max_bytes': 0}])
def test_disabled_cache_does_not_admit(kwargs):
    cache = ContentHashCache(**kwargs)
    cache.put('a', 'value')
    assert cache.get('a') is None
    assert cache.size == cache.retained_bytes == 0


@pytest.mark.parametrize('kwargs', [{'maxsize': -1}, {'max_bytes': -1}, {'maxsize': True}, {'max_bytes': 1.5}])
def test_invalid_capacities(kwargs):
    with pytest.raises(ValueError, match='nonnegative integers'):
        ContentHashCache(**kwargs)


def test_parallel_access_preserves_capacity_and_accounting():
    cache = ContentHashCache(maxsize=7, max_bytes=3000)

    def use(index):
        for n in range(100):
            key = str((index + n) % 20)
            cache.put(key, '🦉' * ((n % 10) + 1))
            cache.get(key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(use, range(8)))
    assert cache.size <= 7
    assert 0 < cache.retained_bytes <= 3000
    assert cache.retained_bytes == sum(size for _, size in cache._cache.values())
    assert cache.hits + cache.misses == 800


def test_cache_namespaces_do_not_alias():
    cache = ContentHashCache()
    cache.put('source', 'one', namespace='model:a')
    cache.put('source', 'two', namespace='model:b')
    assert cache.get('source', namespace='model:a') == 'one'
    assert cache.get('source', namespace='model:b') == 'two'
    assert cache.get('source') is None


def test_reused_and_shared_phases_isolate_model_and_configuration():
    from legroom import CompressConfig
    from legroom.compressors.compressor_registry import CompressOutput
    from legroom.runtime.pipeline import CompressPhase

    calls = []

    class RecordingRouter:
        def __init__(self, label):
            self.label = label

        def compress(self, content, source_hint, model, query_terms):
            calls.append((self.label, model))
            return CompressOutput(self.label + model, 100, 5, 'recording', content_type='json')

    cache = ContentHashCache()
    first = CompressPhase(cache=cache)
    second = CompressPhase(cache=cache, text_keep_ratio=0.1)
    first._router = RecordingRouter('one')
    second._router = RecordingRouter('two')
    source = [{'role': 'assistant', 'content': 'Long ordinary evidence. ' * 100}]
    config = CompressConfig(query_aware=False, protect_recent=0)
    for phase, label, model in [(first, 'one', 'model-a'), (first, 'one', 'model-b'), (second, 'two', 'model-a')]:
        for _ in range(2):
            result = phase.apply(source, config, model=model)
            assert result[0]['content'] == label + model
    assert calls == [('one', 'model-a'), ('one', 'model-b'), ('two', 'model-a')]
