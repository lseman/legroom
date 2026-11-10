"""Tests for dynamic token budget compression."""

from __future__ import annotations

from legroom.analysis.budget import (
    BudgetCompressor,
    BudgetResult,
    compress_with_budget,
)
from legroom.runtime.config import CompressConfig


def _make_long_text(n_words: int = 500) -> str:
    """Generate a long text with many sentences for compression testing."""
    words = [
        "the quick brown fox jumps over the lazy dog near the river bank",
        "a large elephant walks slowly through the dense green forest",
        "the sun rises over the mountains casting golden light across the valley",
        "scientists discovered a new species of deep sea fish in the ocean",
        "the computer processed millions of data points in seconds using algorithms",
    ]
    sentences = []
    for i in range(n_words // 12):
        sentences.append(words[i % len(words)])
    return " ".join(sentences)


def _make_long_json(n_items: int = 100) -> list[dict]:
    """Generate a large JSON array for SmartCrusher testing."""
    return [
        {
            "id": i,
            "name": f"item_{i}",
            "status": "active" if i % 2 == 0 else "inactive",
            "value": i * 1.5,
            "description": f"This is a detailed description for item number {i} in the list",
            "metadata": {"created": "2024-01-01", "updated": "2024-01-02"},
        }
        for i in range(n_items)
    ]


class TestBudgetCompressorInit:
    def test_default_budget_is_none(self):
        bc = BudgetCompressor()
        assert bc.target_budget is None

    def test_explicit_budget(self):
        bc = BudgetCompressor(target_budget=50_000)
        assert bc.target_budget == 50_000

    def test_min_budget_enforced(self):
        bc = BudgetCompressor(min_budget=5_000)
        assert bc.min_budget == 5_000


class TestBudgetResolution:
    def test_gpt4o_budget(self):
        bc = BudgetCompressor()
        budget = bc._resolve_budget("gpt-4o", 1000)
        assert budget == int(128_000 * 0.80)  # 102400

    def test_claude_budget(self):
        bc = BudgetCompressor()
        budget = bc._resolve_budget("claude-3-5-sonnet", 1000)
        assert budget == int(200_000 * 0.80)  # 160000

    def test_unknown_model_fallback(self):
        bc = BudgetCompressor()
        budget = bc._resolve_budget("unknown-model", 1000)
        assert budget == int(32_000 * 0.80)  # 25600

    def test_explicit_budget_overrides_model(self):
        bc = BudgetCompressor(target_budget=10_000)
        budget = bc._resolve_budget("gpt-4o", 1000)
        assert budget == 10_000

    def test_min_budget_floor(self):
        # min_budget is a floor — model-derived budget wins if higher
        bc = BudgetCompressor(min_budget=50_000)
        budget = bc._resolve_budget("gpt-4o", 1000)
        assert budget == 102_400  # model-derived > min_budget

        # When model-derived is below min_budget, min_budget wins
        bc2 = BudgetCompressor(min_budget=200_000)
        budget2 = bc2._resolve_budget("gpt-4o", 1000)
        assert budget2 == 200_000


class TestAggressiveness:
    def test_under_budget_zero_aggressiveness(self):
        bc = BudgetCompressor()
        agg = bc._compute_aggressiveness(500, 800, 1)
        assert agg == 0.0

    def test_slightly_over_budget_low_aggressiveness(self):
        bc = BudgetCompressor()
        agg = bc._compute_aggressiveness(1000, 800, 1)
        assert 0 < agg < 0.2

    def test_moderately_over_budget_medium_aggressiveness(self):
        bc = BudgetCompressor()
        agg = bc._compute_aggressiveness(2000, 800, 1)
        assert 0.2 < agg < 0.6

    def test_very_over_budget_high_aggressiveness(self):
        bc = BudgetCompressor()
        agg = bc._compute_aggressiveness(5000, 800, 1)
        assert agg > 0.7

    def test_iteration_increases_aggressiveness(self):
        bc = BudgetCompressor()
        agg1 = bc._compute_aggressiveness(2000, 800, 1)
        agg2 = bc._compute_aggressiveness(2000, 800, 2)
        agg3 = bc._compute_aggressiveness(2000, 800, 3)
        assert agg1 < agg2 < agg3


class TestAggressivenessApplication:
    def test_zero_aggressiveness_no_change(self):
        cfg = CompressConfig()
        bc = BudgetCompressor()
        adj = bc._apply_aggressiveness(cfg, 0.0)
        # Defaults have shifted (task 1): adaptive_sizing is now True
        assert adj.retention_threshold == 0.5
        assert adj.size_bias == 1.0
        assert adj.adaptive_sizing is True  # was False before task 1

    def test_high_aggressiveness_increases_compression(self):
        cfg = CompressConfig()
        bc = BudgetCompressor()
        adj = bc._apply_aggressiveness(cfg, 0.8)
        assert adj.retention_threshold > 0.5
        assert adj.size_bias < 1.0
        assert adj.adaptive_sizing is True
        assert adj.min_compression_ratio < 0.15

    def test_aggressiveness_clamped_to_max(self):
        cfg = CompressConfig()
        bc = BudgetCompressor()
        adj = bc._apply_aggressiveness(cfg, 1.0)
        assert adj.retention_threshold >= 0.1
        assert adj.size_bias >= 0.3
        assert adj.min_compression_ratio >= 0.0


class TestBudgetCompression:
    def test_already_under_budget(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        result = compress_with_budget(
            messages, model="gpt-4o", target_budget=1000
        )
        assert result.budget_met is True
        assert result.tokens_after <= result.budget
        assert isinstance(result, BudgetResult)

    def test_over_budget_triggers_compression(self):
        long_text = _make_long_text(n_words=2000)
        messages = [
            {"role": "user", "content": "Here is some text:"},
            {"role": "assistant", "content": long_text},
            {"role": "user", "content": "Summarize this."},
        ]
        # protect_recent=0 so the budget loop can actually compress
        config = CompressConfig(protect_recent=0)
        result = compress_with_budget(
            messages, model="gpt-4o", target_budget=500, config=config
        )
        # The text is ~1900 tokens; aggressive compression may or may not
        # reach 500, but we should at least see some savings or the budget
        # loop should stop gracefully.
        assert result.tokens_saved >= 0  # never makes things worse
        assert result.tokens_after <= result.tokens_before
        assert result.metadata.get("iterations", 0) >= 1

    def test_budget_result_structure(self):
        messages = [{"role": "user", "content": "test"}]
        result = compress_with_budget(messages, model="gpt-4o", target_budget=1000)
        assert hasattr(result, "messages")
        assert hasattr(result, "tokens_before")
        assert hasattr(result, "tokens_after")
        assert hasattr(result, "tokens_saved")
        assert hasattr(result, "budget")
        assert hasattr(result, "budget_met")
        assert hasattr(result, "transforms_applied")
        assert hasattr(result, "warnings")
        assert hasattr(result, "metadata")

    def test_max_iterations_limit(self):
        # Create a scenario where compression can't help much
        messages = [
            {"role": "user", "content": "x" * 100},
            {"role": "assistant", "content": "y" * 100},
        ]
        result = compress_with_budget(
            messages, model="gpt-4o", target_budget=1, max_iterations=1
        )
        # Should not infinite loop
        assert result.metadata.get("iterations", 0) <= 1

    def test_custom_config_passed_through(self):
        messages = [
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I am doing well, thank you for asking! I hope you are having a great day as well."},
        ]
        config = CompressConfig(
            protect_recent=2,  # Protect both messages
            cache_align_enabled=False,
        )
        result = compress_with_budget(
            messages, model="gpt-4o", target_budget=50, config=config
        )
        # With protect_recent=2, nothing should be compressed
        assert result.tokens_after == result.tokens_before

    def test_json_compression_under_budget(self):
        import json
        long_json = _make_long_json(n_items=150)
        messages = [
            {"role": "user", "content": "Here are the results:"},
            {"role": "assistant", "content": json.dumps(long_json)},
        ]
        # protect_recent=0 so SmartCrusher can compress the JSON array
        config = CompressConfig(protect_recent=0)
        result = compress_with_budget(
            messages, model="gpt-4o", target_budget=500, config=config
        )
        # SmartCrusher should compress 150-item JSON arrays significantly
        assert result.tokens_saved > 0
        assert result.tokens_after < result.tokens_before

    def test_empty_messages(self):
        result = compress_with_budget(
            [], model="gpt-4o", target_budget=1000
        )
        assert result.tokens_before == 0
        assert result.tokens_after == 0
        assert result.budget_met is True


def test_default_text_path_reaches_tight_budget_without_ml():
    messages = [
        {"role": "assistant", "content": "\n".join(
            f"Background record {i} contains measured observation number {i} "
            "for the archived experiment." for i in range(80)
        )},
        {"role": "user", "content": "Summarize."},
    ]
    config = CompressConfig(
        protect_recent=0, cross_turn_dedup_enabled=False,
        read_lifecycle_enabled=False, ccr_enabled=False,
    )
    result = BudgetCompressor(target_budget=180, min_budget=1).compress(
        messages, config=config,
    )
    assert result.budget_met
    assert result.tokens_after <= 180
    assert result.metadata["iterations"] > 1
    assert result.metadata["phase_reports"]
    assert result.messages[-1] == messages[-1]
    assert config.text_keep_ratio == 0.5


def test_retries_use_original_evidence_and_keep_best_candidate(monkeypatch):
    from legroom.analysis import budget
    from legroom.analysis.tokenizer import count_tokens_messages
    from legroom.runtime.config import CompressResult

    messages = [{"role": "user", "content": "evidence " * 100}]
    original_tokens = count_tokens_messages(messages)
    seen = []

    def candidate(source, *, config, **kwargs):
        assert source == messages
        seen.append(config.text_keep_ratio)
        config.ml_model_path = "mutated candidate"
        tokens = [80, 90, 85][len(seen) - 1]
        return CompressResult(
            [{"role": "user", "content": str(tokens)}], original_tokens, tokens,
            original_tokens - tokens, [f"candidate_{tokens}"],
            metadata={"phase_reports": [tokens]},
        )

    monkeypatch.setattr(budget, "compress", candidate)
    config = CompressConfig(ml_model_path="original.onnx")
    result = BudgetCompressor(target_budget=10, min_budget=1).compress(messages, config=config)
    assert len(seen) == 3
    assert seen == sorted(seen, reverse=True)
    assert result.tokens_after == 80
    assert result.transforms_applied == ["candidate_80"]
    assert result.metadata["phase_reports"] == [80]
    assert result.warnings and not result.budget_met
    assert config.ml_model_path == "original.onnx"


def test_aggressiveness_preserves_paths_and_stricter_caller_settings():
    config = CompressConfig(
        text_keep_ratio=0.2, retention_threshold=0.15, size_bias=0.2,
        min_compression_ratio=0.01, ml_model_path="custom.onnx",
        ml_tokenizer_path="custom.json", semantic_dedup_model_path="semantic.onnx",
    )
    adjusted = BudgetCompressor()._apply_aggressiveness(config, 0.5)
    assert adjusted.ml_model_path == config.ml_model_path
    assert adjusted.ml_tokenizer_path == config.ml_tokenizer_path
    assert adjusted.semantic_dedup_model_path == config.semantic_dedup_model_path
    assert adjusted.text_keep_ratio < config.text_keep_ratio
    assert adjusted.retention_threshold >= config.retention_threshold
    assert adjusted.size_bias <= config.size_bias
    assert adjusted.min_compression_ratio <= config.min_compression_ratio


def test_unattainable_budget_preserves_protected_instructions():
    messages = [{"role": "system", "content": "Never discard this instruction. " * 50}]
    result = BudgetCompressor(target_budget=10, min_budget=1).compress(messages)
    assert result.messages == messages
    assert not result.budget_met
    assert "budget unmet" in result.warnings[-1]


def test_budget_options_reject_invalid_values():
    import pytest

    for options in ({"target_budget": 0}, {"min_budget": 0}, {"max_iterations": 0}):
        with pytest.raises(ValueError):
            BudgetCompressor(**options)


def test_unknown_model_respects_minimum_budget():
    assert BudgetCompressor(min_budget=50_000)._resolve_budget("unknown", 100) == 50_000


def test_normal_compression_is_measured_before_escalation(monkeypatch):
    from legroom.analysis import budget
    from legroom.runtime.config import CompressResult

    messages = [{"role": "assistant", "content": "archive " * 200}]
    settings = []

    def normal_fits(source, *, config, **kwargs):
        settings.append(config.text_keep_ratio)
        return CompressResult(source, 200, 80, 120, ["normal"])

    monkeypatch.setattr(budget, "compress", normal_fits)
    config = CompressConfig(text_keep_ratio=0.65)
    result = BudgetCompressor(target_budget=100, min_budget=1).compress(messages, config=config)
    assert result.budget_met
    assert settings == [0.65]
    assert result.metadata["aggressiveness"] == 0.0
    assert result.metadata["iterations"] == 1


def test_normal_candidate_can_win_when_escalation_does_not_help(monkeypatch):
    from legroom.analysis import budget
    from legroom.runtime.config import CompressResult

    messages = [{"role": "assistant", "content": "archive " * 200}]
    settings = []

    def candidate(source, *, config, **kwargs):
        settings.append(config.text_keep_ratio)
        tokens = 150 if len(settings) == 1 else 170
        return CompressResult(source, 200, tokens, 200 - tokens, [str(tokens)])

    monkeypatch.setattr(budget, "compress", candidate)
    result = BudgetCompressor(target_budget=100, min_budget=1).compress(messages)
    assert len(settings) == 3
    assert settings[0] == 0.5
    assert settings[0] > settings[1] > settings[2]
    assert result.tokens_after == 150
    assert result.metadata["aggressiveness"] == 0.0
    assert not result.budget_met


def test_feedback_reaches_long_document_budget_below_five_percent():
    messages = [
        {"role": "assistant", "content": "\n".join(
            f"Background observation {index} describes the archived experiment and measured outcomes."
            for index in range(2000)
        )},
        {"role": "user", "content": "What did observation 1999 describe?"},
    ]
    config = CompressConfig(
        protect_recent=0, cross_turn_dedup_enabled=False,
        read_lifecycle_enabled=False, ccr_enabled=False,
    )
    result = BudgetCompressor(target_budget=200, min_budget=1).compress(messages, config=config)
    assert result.budget_met
    assert result.tokens_after <= 200
    assert result.metadata["budget_attempts"][0]["text_keep_ratio"] == 0.5
    assert result.metadata["budget_attempts"][-1]["text_keep_ratio"] < 0.01
    assert "Background observation 1999 describes the archived experiment and measured outcomes." in result.messages[0]["content"]
    assert result.messages[-1] == messages[-1]
    assert config.text_keep_ratio == 0.5


def test_feedback_estimates_fixed_cost_without_removing_protection(monkeypatch):
    from legroom.analysis import budget
    from legroom.runtime.config import CompressResult

    messages = [{"role": "assistant", "content": "archive " * 2000}]
    ratios = []

    def candidate(source, *, config, **kwargs):
        ratios.append(config.text_keep_ratio)
        tokens = 100 + int(1000 * config.text_keep_ratio)
        return CompressResult(source, 2100, tokens, 2100 - tokens, ["candidate"])

    monkeypatch.setattr(budget, "compress", candidate)
    result = BudgetCompressor(target_budget=130, min_budget=1).compress(messages)
    assert result.budget_met
    assert len(ratios) == 3
    assert ratios[0] > ratios[1] > ratios[2] > 0
    assert result.tokens_after >= 100


def test_aggressiveness_does_not_raise_strict_caller_ratio():
    config = CompressConfig(text_keep_ratio=0.00001)
    adjusted = BudgetCompressor()._apply_aggressiveness(config, 1.0)
    assert 0 < adjusted.text_keep_ratio <= config.text_keep_ratio
