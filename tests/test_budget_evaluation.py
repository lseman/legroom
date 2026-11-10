"""Matched budgets must report infeasibility rather than hiding it as quality."""

import json
from copy import deepcopy

import pytest

from legroom import CompressConfig
from legroom.analysis.budget_evaluation import _truncate, run_budget_sweep
from legroom.analysis.evaluation import EvaluationSuite, Fixture, format_markdown
from legroom.analysis.tokenizer import count_tokens_messages


def _suite():
    return EvaluationSuite("budget-test", (Fixture(
        "trace", "tool evidence", [
            {"role": "system", "content": "Keep instructions exact."},
            {"role": "tool", "tool_call_id": "archive", "content": "\n".join(
                f"Background archive entry {i} contains a routine observation for review."
                for i in range(60)
            )},
            {"role": "user", "content": "Summarize."},
        ], ("archive",),
    ),))


def test_sweep_matches_targets_and_reports_actual_budget_adherence():
    suite = _suite()
    original = deepcopy(suite.fixtures[0].messages)
    reports = run_budget_sweep(
        suite, model="gpt-4o", retained_fractions=(0.25, 0.5), repeat=1,
        config=CompressConfig(protect_recent=0, ccr_enabled=False),
    )
    for fraction, report in zip((0.25, 0.5), reports, strict=True):
        assert {point.strategy for point in report.points} == {
            "identity", "legroom_budget", "recent_budget", "head_tail_budget",
        }
        for point in report.points:
            assert point.token_budget == int(point.tokens_before * fraction)
            assert point.budget_met == (point.tokens_after <= point.token_budget)
            assert point.invariant_score == 1
        assert report.points[0].budget_met is False
        assert all(point.budget_met for point in report.points if point.strategy.endswith("tail_budget") or point.strategy == "recent_budget")
        assert "Token-budget adherence" in format_markdown(report)
        assert "source_sha256" in report.metadata
        assert "tiktoken" in report.metadata["dependency_versions"]
    assert suite.fixtures[0].messages == original
    assert reports[0].metadata["corpus_sha256"] == reports[1].metadata["corpus_sha256"]


def test_external_strategy_receives_budget_and_is_scored_without_post_truncation():
    calls = []

    def external(messages, model, budget):
        calls.append((model, budget))
        return messages

    suite = _suite()
    report, = run_budget_sweep(
        suite, model="gpt-4o", retained_fractions=(0.5,), repeat=1,
        additional_strategies={"external": external}, strategy_names=("external",),
    )
    point, = report.points
    assert calls == [("gpt-4o", point.token_budget)]
    assert not point.budget_met
    assert point.tokens_after == point.tokens_before


@pytest.mark.parametrize("mode", ["recent", "head_tail"])
def test_baselines_preserve_unicode_protocol_and_protected_messages(mode):
    messages = [
        {"role": "system", "content": "Important policy " * 10},
        {"role": "tool", "tool_call_id": "archive", "content": "Café 東京 résumé " * 100},
        {"role": "assistant", "content": "recent context"},
        {"role": "user", "content": "Continue."},
    ]
    original = deepcopy(messages)
    budget = count_tokens_messages([{**message, "content": ""} if i == 1 else message
                                    for i, message in enumerate(messages)]) + 80
    result = _truncate(messages, "gpt-4o", budget, CompressConfig(protect_recent=2), mode)
    assert result[0] == original[0]
    assert result[2:] == original[2:]
    assert result[1]["tool_call_id"] == "archive"
    assert "�" not in result[1]["content"]
    assert count_tokens_messages(result) <= budget
    assert messages == original


def test_baselines_preserve_fresh_file_reads_when_budget_is_impossible():
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "read", "type": "function", "function": {
            "name": "Read", "arguments": json.dumps({"file_path": "src/service.py"}),
        }}]},
        {"role": "tool", "tool_call_id": "read", "content": "fresh file contents " * 100},
        {"role": "user", "content": "Continue."},
    ]
    for mode in ("recent", "head_tail"):
        result = _truncate(messages, "gpt-4o", 10, CompressConfig(protect_recent=0), mode)
        assert result == messages
        assert count_tokens_messages(result) > 10


def test_sweep_redacts_api_keys_and_does_not_mutate_configuration():
    config = CompressConfig(llm_api_key="sensitive-secret", protect_recent=0)
    report, = run_budget_sweep(
        _suite(), model="gpt-4o", retained_fractions=(0.5,), repeat=1,
        config=config, strategy_names=("identity",),
    )
    assert "sensitive-secret" not in json.dumps(report.to_dict())
    assert report.metadata["compression_config"]["llm_api_key"] == "[configured]"
    assert config.llm_api_key == "sensitive-secret"


@pytest.mark.parametrize("fractions", [(), (0,), (-0.5,), (1.1,), (float("nan"),), (0.5, 0.5)])
def test_invalid_sweep_fractions_rejected(fractions):
    with pytest.raises(ValueError):
        run_budget_sweep(_suite(), model="gpt-4o", retained_fractions=fractions)


def test_sweep_rejects_unprotected_comparison_and_unknown_strategies():
    with pytest.raises(ValueError, match="risk_policy"):
        run_budget_sweep(_suite(), model="gpt-4o", config=CompressConfig(risk_policy_enabled=False))
    with pytest.raises(ValueError, match="strategy selection"):
        run_budget_sweep(_suite(), model="gpt-4o", strategy_names=("missing",))


def test_model_preset_resolved_before_comparing_protection_rules():
    from legroom.compressors.models import get_profile

    config = CompressConfig(use_model_profile=True, protect_recent=0)
    report, = run_budget_sweep(
        _suite(), model="gpt-4o", retained_fractions=(0.5,), repeat=1,
        config=config, strategy_names=("identity",),
    )
    effective = report.metadata["compression_config"]
    assert effective["protect_recent"] == get_profile("gpt-4o").protect_recent
    assert effective["use_model_profile"] is False
    assert report.metadata["model_profile_resolved"] is True
    assert config.use_model_profile and config.protect_recent == 0


def test_budget_requires_every_trial_to_fit():
    calls = 0

    def external(messages, model, budget):
        nonlocal calls
        calls += 1
        if calls == 1:
            messages.append({"role": "assistant", "content": "extra padding " * 1000})
        return messages

    report, = run_budget_sweep(
        _suite(), model="gpt-4o", retained_fractions=(1.0,), repeat=2,
        additional_strategies={"flaky": external}, strategy_names=("flaky",),
    )
    point, = report.points
    assert point.trials[-1].tokens_after <= point.token_budget
    assert point.trials[0].tokens_after > point.token_budget
    assert not point.budget_met
    assert point.tokens_after == point.trials[0].tokens_after


@pytest.mark.parametrize('options', [
    {'repeat': True}, {'repeat': 1.5}, {'repeat': 0},
    {'retained_fractions': [True]}, {'retained_fractions': ['0.5']},
    {'retained_fractions': [None]}, {'retained_fractions': [float('nan')]},
    {'retained_fractions': [float('inf')]},
    {'strategy_names': []}, {'strategy_names': ['identity', 'identity']},
    {'strategy_names': 'identity'}, {'strategy_names': [[]]},
])
def test_invalid_sweep_options_do_not_execute_suite(monkeypatch, options):
    def unexpected(*args, **kwargs):
        pytest.fail('invalid sweep options must fail before suite execution')

    monkeypatch.setattr(EvaluationSuite, 'run', unexpected)
    with pytest.raises(ValueError):
        run_budget_sweep(_suite(), model='gpt-4o', **options)


def test_baseline_protection_uses_freshness_and_query_without_rewriting_reads():
    from legroom.analysis.budget_evaluation import _protected_indices

    source = 'OLD_CHECKSUM = "digest_7192"\n' + '# Exact historical source.\n' * 80
    prefix = [
        {'role': 'assistant', 'tool_calls': [{'id': 'old', 'function': {'name': 'Read', 'arguments': '{"file_path":"source.py"}'}}]},
        {'role': 'tool', 'tool_call_id': 'old', 'content': source},
        {'role': 'assistant', 'tool_calls': [{'id': 'edit', 'function': {'name': 'Edit', 'arguments': '{"file_path":"source.py"}'}}]},
        {'role': 'tool', 'tool_call_id': 'edit', 'content': 'Edit completed.'},
    ]
    config = CompressConfig(protect_recent=0, ccr_enabled=False)
    relevant = [*prefix, {'role': 'user', 'content': 'What was OLD_CHECKSUM before the edit?'}]
    unrelated = [*prefix, {'role': 'user', 'content': 'Continue with unrelated deployment.'}]
    original = deepcopy(relevant)
    assert 1 in _protected_indices(relevant, config)
    assert 1 not in _protected_indices(unrelated, config)
    assert relevant == original
    for mode in ('recent', 'head_tail'):
        protected = _truncate(relevant, 'gpt-4o', 100, config, mode)
        assert protected[1] == relevant[1]
        assert count_tokens_messages(protected, 'gpt-4o') > 100
        assert _truncate(unrelated, 'gpt-4o', 100, config, mode)[1] != unrelated[1]


def test_budget_reports_known_policy_floor_separately_from_remaining_constraints():
    messages = [
        {'role': 'system', 'content': 'Exact policy evidence. ' * 200},
        {'role': 'assistant', 'content': 'Background discussion. ' * 50},
        {'role': 'user', 'content': 'Summarize.'},
    ]
    suite = EvaluationSuite('floor', (Fixture('policy-heavy', '', messages, ()),))
    reports = run_budget_sweep(suite, model='gpt-4o', retained_fractions=(0.25, 1.0), repeat=1,
                               strategy_names=('identity',))
    for report, exceeds in zip(reports, (True, False), strict=True):
        floor = report.metadata['policy_protection_by_fixture']['policy-heavy']
        assert floor['token_budget'] == report.points[0].token_budget
        assert floor['policy_protected_message_indices'] == [0, 2]
        assert floor['policy_protected_message_tokens'] == count_tokens_messages([messages[0], messages[2]])
        assert floor['policy_protected_messages_exceed_budget'] is exceeds
        assert 'Policy-protected token cost' in format_markdown(report)
        assert f"| policy-heavy | {floor['token_budget']} | {floor['policy_protected_message_tokens']} |" in format_markdown(report)
        assert report.to_dict()['metadata']['policy_protection_by_fixture']['policy-heavy'] == floor
