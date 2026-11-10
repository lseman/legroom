"""Salience cache recency and concurrent bounded admission."""

import hashlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from legroom.compressors import compressor_registry as module


def test_salience_hits_refresh_recency_without_changing_scores(monkeypatch):
    cache = OrderedDict()
    monkeypatch.setattr(module, '_salience_cache', cache)
    monkeypatch.setattr(module, '_SALIENCE_CACHE_MAX', 2)
    a, b, c = ('Distinct source evidence ' + label for label in ('alpha', 'beta', 'gamma'))
    expected = module._compute_salience(a)
    module._compute_salience(b)
    assert module._compute_salience(a) == expected
    module._compute_salience(c)
    assert hashlib.sha256(a.encode()).hexdigest() in cache
    assert hashlib.sha256(b.encode()).hexdigest() not in cache
    cache.clear()
    assert module._compute_salience(a) == expected


def test_parallel_salience_admission_respects_entry_bound(monkeypatch):
    cache = OrderedDict()
    monkeypatch.setattr(module, '_salience_cache', cache)
    monkeypatch.setattr(module, '_SALIENCE_CACHE_MAX', 7)

    def calculate(index):
        for n in range(40):
            score = module._compute_salience(f'Distinct source evidence for archive {(index + n) % 30}. ' * 10)
            assert 0 <= score <= 1
            assert len(cache) <= 7

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(calculate, range(16)))
    assert len(cache) == 7


def test_zero_salience_cache_capacity_disables_admission(monkeypatch):
    cache = OrderedDict()
    monkeypatch.setattr(module, '_salience_cache', cache)
    monkeypatch.setattr(module, '_SALIENCE_CACHE_MAX', 0)
    assert module._compute_salience('Distinct original source evidence.') > 0
    assert not cache


def test_scoring_refactor_preserves_existing_telemetry_values(monkeypatch):
    monkeypatch.setattr(module, '_salience_cache', OrderedDict())
    cases = [
        ('Unique cryptographic approval evidence.', 0.5366),
        ('the and is to for with', 0.08),
        ('Café 東京 source evidence exact.', 0.3257),
        ('alpha beta gamma ' * 20, 0.2073),
        ('archive policy approval ' * 3000, 0.1619),
    ]
    for source, expected in cases:
        assert module._compute_salience(source) == expected
