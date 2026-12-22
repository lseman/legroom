from __future__ import annotations

from copy import deepcopy

import pytest

from legroom import CompressConfig, CompressionStore, compress_planned
from legroom.analysis import planner
from legroom.analysis.tokenizer import count_tokens_messages
from legroom.integration.provider_cache import CachePricing
from legroom.runtime.config import CompressResult


def _install_candidate(monkeypatch, messages):
    def candidate(original, *, model, **kwargs):
        before = count_tokens_messages(original, model)
        after = count_tokens_messages(messages, model)
        return CompressResult(deepcopy(messages), before, after, before - after, ["test"])

    monkeypatch.setattr(planner, "compress", candidate)


def test_warm_prefix_can_make_larger_original_cheaper(monkeypatch):
    messages = [{"role": "tool", "content": "repeated evidence " * 300}]
    shortened = [{"role": "tool", "content": "repeated evidence " * 100}]
    _install_candidate(monkeypatch, shortened)
    result = compress_planned(
        messages,
        pricing=CachePricing(uncached_input=10, cache_read=0.1),
        warm_prefix=messages,
        cached_prefix_tokens=count_tokens_messages(messages),
    )
    assert result.messages == messages
    assert result.metadata["planner"]["selected"] == "identity"
    cold = compress_planned(messages, pricing=CachePricing(uncached_input=10, cache_read=0.1))
    assert cold.messages == shortened


def test_preserved_prefix_keeps_cache_credit_and_budget_overrides_cost(monkeypatch):
    prefix = [{"role": "system", "content": "stable policy " * 100}]
    messages = [*prefix, {"role": "tool", "content": "evidence " * 300}]
    shortened = [*prefix, {"role": "tool", "content": "evidence " * 100}]
    _install_candidate(monkeypatch, shortened)
    cached = count_tokens_messages(prefix)
    result = compress_planned(
        messages,
        pricing=CachePricing(uncached_input=10, cache_read=1),
        warm_prefix=prefix,
        cached_prefix_tokens=cached,
    )
    assert result.metadata["planner"]["candidates"][1]["cached_tokens"] == cached
    _install_candidate(monkeypatch, [{"role": "tool", "content": "small"}])
    forced = compress_planned(
        messages,
        pricing=CachePricing(uncached_input=10, cache_read=0),
        warm_prefix=messages,
        cached_prefix_tokens=count_tokens_messages(messages),
        target_budget=50,
    )
    assert forced.metadata["planner"]["selected"] == "legroom"
    assert forced.metadata["planner"]["budget_met"]


def test_no_feasible_budget_and_ties_are_explicit(monkeypatch):
    messages = [{"role": "user", "content": "retain all of this"}]
    _install_candidate(monkeypatch, messages)
    result = compress_planned(messages, pricing=CachePricing(), target_budget=1)
    assert result.metadata["planner"]["selected"] == "identity"
    assert not result.metadata["planner"]["budget_met"]
    assert any("budget unmet" in warning for warning in result.warnings)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cached_prefix_tokens": True},
        {"cached_prefix_tokens": -1},
        {"cached_prefix_tokens": 10},
        {"target_budget": 0},
        {"target_budget": True},
        {"compression_cost": float("nan")},
        {"compression_cost": -1},
        {"compression_cost": 10**400},
        {"warm_prefix": [{"role": "user", "content": "different"}], "cached_prefix_tokens": 1},
    ],
)
def test_invalid_planning_inputs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        compress_planned([{"role": "user", "content": "hello"}], pricing=CachePricing(), **kwargs)


def test_unselected_candidate_does_not_mutate_live_store(monkeypatch):
    messages = [{"role": "tool", "content": "original " * 300}]
    live = CompressionStore(max_entries=1)
    old = live.store("keep this", "keep")
    snapshot = deepcopy(messages)

    def candidate(original, *, compression_store, **kwargs):
        key = compression_store.store("speculative", "small")
        output = [{"role": "tool", "content": f"<<ccr:{key}>>"}]
        return CompressResult(
            output,
            count_tokens_messages(original),
            count_tokens_messages(output),
            0,
            [],
            metadata={"ccr_hashes": [key]},
        )

    monkeypatch.setattr(planner, "compress", candidate)
    result = compress_planned(
        messages,
        pricing=CachePricing(uncached_input=10, cache_read=0),
        warm_prefix=messages,
        cached_prefix_tokens=count_tokens_messages(messages),
        compression_store=live,
    )
    assert result.metadata["planner"]["selected"] == "identity"
    assert live.retrieve(old) == "keep this"
    assert messages == snapshot
    selected = compress_planned(
        messages, pricing=CachePricing(uncached_input=10), compression_store=live
    )
    assert selected.metadata["planner"]["selected"] == "legroom"
    assert live.retrieve(selected.metadata["ccr_hashes"][0]) == "speculative"


def test_real_pipeline_preserves_config_and_reports_estimates():
    config = CompressConfig(protect_recent=0, ccr_enabled=False)
    messages = [
        {"role": "tool", "content": "\n".join(["same line"] * 100)},
        {"role": "user", "content": "What happened?"},
    ]
    original = deepcopy(messages)
    result = compress_planned(messages, pricing=CachePricing(uncached_input=2), config=config)
    assert result.tokens_after <= result.tokens_before
    assert result.metadata["planner"]["cost_evidence"] == "estimated_next_request_input"
    assert config.protect_recent == 0
    assert messages == original


@pytest.mark.parametrize("price", [True, "2", -1, float("nan"), float("inf"), 10**400])
def test_cache_prices_reject_invalid_values(price):
    with pytest.raises(ValueError, match="finite non-negative"):
        CachePricing(cache_read=price)


def test_publication_failure_rolls_back_with_unmet_budget(monkeypatch):
    live = CompressionStore()

    def candidate(original, *, compression_store, **kwargs):
        key = compression_store.store("original evidence", "small")
        output = [{"role": "tool", "content": f"<<ccr:{key}>>"}]
        return CompressResult(
            output,
            count_tokens_messages(original),
            count_tokens_messages(output),
            0,
            [],
            metadata={"ccr_hashes": [key]},
        )

    monkeypatch.setattr(planner, "compress", candidate)
    monkeypatch.setattr(live, "publish", lambda *args: False)
    messages = [{"role": "tool", "content": "long " * 300}]
    result = compress_planned(
        messages, pricing=CachePricing(uncached_input=2), compression_store=live, target_budget=100
    )
    assert result.messages == messages
    assert result.metadata["planner"]["selected"] == "identity"
    assert not result.metadata["planner"]["budget_met"]
    assert any("could not be published" in warning for warning in result.warnings)
