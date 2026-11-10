"""Cache capacity, request isolation, and result fidelity regressions."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from legroom.compressors.compressor_registry import CompressOutput
from legroom.compressors.content_router import CompressionCache, ContentRouter


def test_cache_byte_limit_counts_unicode_and_refreshes_lru():
    cache = CompressionCache(max_size=10, max_bytes=12)
    cache.put("a", "éé")  # Five UTF-8 payload bytes.
    cache.put("b", "xyz")  # Four bytes.
    assert cache.payload_bytes == 9
    assert cache.get("a") == "éé"
    cache.put("c", "123")
    assert cache.get("b") is None
    assert cache.get("a") == "éé"
    assert cache.payload_bytes == 9


def test_oversized_values_bypass_admission_without_flushing_other_keys():
    cache = CompressionCache(max_size=2, max_bytes=10)
    cache.put("a", "kept")
    cache.put("b", "too large for the cache")
    assert len(cache) == 1
    assert cache.get("a") == "kept"
    cache.put("a", "oversized replacement must invalidate old value")
    assert cache.get("a") is None
    assert cache.payload_bytes == 0


@pytest.mark.parametrize("options", [{"max_size": 0}, {"max_bytes": 0}])
def test_zero_capacity_disables_storage(options):
    cache = CompressionCache(**options)
    cache.put("", "")
    assert len(cache) == 0


@pytest.mark.parametrize("options", [{"max_size": -1}, {"max_bytes": -1}])
def test_invalid_capacities_rejected(options):
    with pytest.raises(ValueError):
        CompressionCache(**options)


def test_concurrent_cache_access_keeps_exact_accounting():
    cache = CompressionCache(max_size=5, max_bytes=100)

    def worker(index):
        for iteration in range(40):
            key = str((index + iteration) % 9)
            cache.put(key, "é" * (iteration % 10))
            cache.get(str(index % 9))

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(worker, range(24)))
    assert len(cache) <= 5
    assert cache.payload_bytes <= 100
    assert cache.payload_bytes == sum(
        len(key.encode()) + len(value.encode()) for key, value in cache._cache.items()
    )


def test_router_cache_isolates_model_and_source_hint():
    router = ContentRouter()
    calls = []

    class RecordingText:
        def compress(self, content, source_hint, model, query_terms=None):
            calls.append((model, source_hint))
            return CompressOutput(model + source_hint, 100, 5, "recording", content_type="text")

    router._text_compressor = RecordingText()
    for model, hint in [("model-a", "one"), ("model-b", "one"), ("model-a", "two")]:
        cold = router.compress("Ordinary prose.", source_hint=hint, model=model)
        warm = router.compress("Ordinary prose.", source_hint=hint, model=model)
        assert cold.compressed == warm.compressed == model + hint
        assert cold.content_type == warm.content_type == "text"
        assert warm.strategy == "cached:recording"
    assert len(calls) == 3


def test_router_cache_preserves_metadata_without_mutation_leaks():
    router = ContentRouter()
    source = "def example():\n    result = 1\n    return result\n"
    cold = router.compress(source)
    expected_metadata = dict(cold.metadata)
    assert expected_metadata["validation_policy"] == "python_ast_equivalence"
    cold.metadata["validation_policy"] = "caller mutation"
    warm = router.compress(source)
    assert warm.metadata == expected_metadata
    assert warm.content_type == "code"
    warm.metadata.clear()
    assert router.compress(source).metadata == expected_metadata


def test_router_exposes_payload_capacity_and_bypasses_large_entries():
    router = ContentRouter(cache_max_bytes=1)
    router.compress("Ordinary prose.")
    assert router.get_stats()["cache_size"] == 0
    assert router.get_stats()["cache_payload_bytes"] == 0
    assert router.get_stats()["cache_max_bytes"] == 1
