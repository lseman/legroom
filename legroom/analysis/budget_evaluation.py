"""Matched token-budget comparisons with explicit feasibility and provenance."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Literal

from ..compressors.models import apply_profile
from ..runtime.config import CompressConfig
from ..runtime.ir import Conversation
from ..runtime.risk_policy import RiskPolicy
from .budget import BudgetCompressor, _policy_budget_constraints
from .evaluation import EvaluationReport, EvaluationSuite, Messages, Strategy
from .provenance import config_metadata
from .query_relevance import latest_query_terms
from .read_lifecycle import ReadLifecycleConfig, classify_reads
from .tokenizer import count_tokens_messages, get_encoding

BudgetStrategy = Callable[[Messages, str, int], Messages]


def _protected_indices(messages: Messages, config: CompressConfig) -> set[int]:
    protected = set(RiskPolicy().assess(Conversation.from_mappings(messages)).protected_indices)
    protected.update(range(max(0, len(messages) - max(config.protect_recent, 0)), len(messages)))
    lifecycle = classify_reads(messages, ReadLifecycleConfig(
        compress_stale=config.read_lifecycle_enabled and config.compress_stale,
        compress_superseded=config.read_lifecycle_enabled and config.compress_superseded,
        protect_recent=config.protect_recent, min_size_bytes=config.min_read_lifecycle_bytes,
        query_terms=frozenset(latest_query_terms(messages)) if config.query_aware else frozenset(),
        replace_reads=False,
    ))
    protected.update(index for index, message in enumerate(messages)
                     if isinstance(message.get("tool_call_id"), str)
                     and message["tool_call_id"] in lifecycle.fresh_tool_call_ids)
    return protected


def _truncate(
    messages: Messages, model: str, budget: int, config: CompressConfig,
    mode: Literal["recent", "head_tail"],
) -> Messages:
    """Fit text with token-based truncation, keeping protocol fields intact.

    Both baselines preserve the same system/current/tool-structure/recent-message
    protection as Legroom. Opaque and structured content blocks are not rewritten.
    Search over retained token counts measures full wire estimates, including
    markers and framing. Targets below protected/framing costs remain unmet.
    """
    if count_tokens_messages(messages, model) <= budget:
        return messages
    encoding = get_encoding(model)
    protected = _protected_indices(messages, config)
    tokens = {
        index: encoding.encode(message["content"], disallowed_special=())
        for index, message in enumerate(messages)
        if index not in protected and isinstance(message.get("content"), str)
    }
    total = sum(len(value) for value in tokens.values())
    if not total:
        return messages

    def decode(ids: list[int]) -> str:
        # Token boundaries can bisect UTF-8 characters. Drop incomplete bytes
        # instead of introducing replacement characters into evidence.
        return encoding.decode_bytes(ids).decode("utf-8", errors="ignore")

    def candidate(retained: int) -> Messages:
        output = list(messages)
        remaining = retained
        for index in reversed(tokens):
            ids = tokens[index]
            keep = min(remaining, len(ids)) if mode == "recent" else len(ids) * retained // total
            remaining -= keep
            if keep >= len(ids):
                text = messages[index]["content"]
            elif keep == 0:
                text = ""
            elif mode == "recent":
                text = "[earlier text omitted]\n" + decode(ids[-keep:])
            else:
                head = (keep + 1) // 2
                tail = keep // 2
                text = decode(ids[:head]) + "\n[middle text omitted]\n" + (decode(ids[-tail:]) if tail else "")
            output[index] = {**messages[index], "content": text}
        return output

    # A zero-text candidate establishes the irreducible protocol/protected cost.
    best = candidate(0)
    if count_tokens_messages(best, model) > budget:
        return best
    low, high = 0, total
    while low <= high:
        middle = (low + high) // 2
        output = candidate(middle)
        if count_tokens_messages(output, model) <= budget:
            best = output
            low = middle + 1
        else:
            high = middle - 1
    return best


def run_budget_sweep(
    suite: EvaluationSuite,
    *,
    model: str,
    retained_fractions: Sequence[float] = (0.25, 0.5, 0.75),
    repeat: int = 3,
    config: CompressConfig | None = None,
    additional_strategies: Mapping[str, BudgetStrategy] | None = None,
    strategy_names: Sequence[str] | None = None,
) -> tuple[EvaluationReport, ...]:
    """Compare strategies against the same per-fixture maximum input-token budget.

    Fractions refer to the original full conversation estimate, not text alone.
    Over-budget candidates remain visible and explicitly marked as infeasible;
    they are never silently truncated to make a quality result look competitive.
    Additional external compressors receive (messages, model, target_budget).
    The suite's evaluator is reused, including an explicitly supplied task runner.
    """
    if not isinstance(repeat, int) or isinstance(repeat, bool) or repeat < 1:
        raise ValueError("repeat must be a positive integer")
    fractions = tuple(retained_fractions)
    if not fractions or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1 for value in fractions):
        raise ValueError("retained fractions must be in (0, 1]")
    if len(set(fractions)) != len(fractions):
        raise ValueError("retained fractions must be unique")
    cfg = replace(config) if config is not None else CompressConfig(protect_recent=2, ccr_enabled=False)
    # Resolve explicit presets once so all strategies use the same protected
    # tail and budget retries can adjust the resulting values consistently.
    profile_requested = cfg.use_model_profile
    if profile_requested:
        cfg = apply_profile(model, cfg)
        cfg.use_model_profile = False
    # A fair comparison requires the same immutable message constraints.
    if not cfg.risk_policy_enabled:
        raise ValueError("budget comparisons require risk_policy_enabled=True")
    definitions: dict[str, BudgetStrategy] = {
        "identity": lambda messages, model, budget: messages,
        "legroom_budget": lambda messages, model, budget: BudgetCompressor(
            target_budget=budget, min_budget=1,
        ).compress(messages, model=model, config=cfg).messages,
        "recent_budget": lambda messages, model, budget: _truncate(messages, model, budget, cfg, "recent"),
        "head_tail_budget": lambda messages, model, budget: _truncate(messages, model, budget, cfg, "head_tail"),
    }
    for name, strategy in (additional_strategies or {}).items():
        if name in definitions:
            raise ValueError(f"duplicate budget strategy: {name}")
        definitions[name] = strategy
    if isinstance(strategy_names, (str, bytes)):
        raise ValueError("strategy selection must be a sequence of names")
    selected = tuple(strategy_names) if strategy_names is not None else tuple(definitions)
    if any(not isinstance(name, str) or not name for name in selected):
        raise ValueError("strategy names must be non-empty strings")
    if len(set(selected)) != len(selected):
        raise ValueError("strategy names must be unique")
    if not selected or set(selected) - set(definitions):
        raise ValueError("unknown or empty budget strategy selection")
    reports: list[EvaluationReport] = []
    for fraction in fractions:
        def bind(strategy: BudgetStrategy, retained: float) -> Strategy:
            def run(messages: Messages, model: str) -> Messages:
                budget = max(1, int(count_tokens_messages(messages, model) * retained))
                return strategy(messages, model, budget)
            external_configuration = getattr(strategy, "benchmark_configuration", None)
            if isinstance(external_configuration, dict):
                run.__dict__["benchmark_configuration"] = external_configuration
            return run

        run_suite = EvaluationSuite(
            suite.name, suite.fixtures, evaluator=suite.evaluator,
            strategies={name: bind(definitions[name], fraction) for name in selected},
        )
        report = run_suite.run(model=model, repeat=repeat)
        points = tuple(replace(
            point,
            token_budget=max(1, int(point.tokens_before * fraction)),
            budget_met=point.tokens_after <= max(1, int(point.tokens_before * fraction)),
        ) for point in report.points)
        reports.append(replace(report, points=points, metadata={
            **report.metadata,
            "policy_protection_by_fixture": {
                fixture.name: {
                    "token_budget": max(1, int(count_tokens_messages(fixture.messages, model) * fraction)),
                    **_policy_budget_constraints(
                        fixture.messages, model, max(1, int(count_tokens_messages(fixture.messages, model) * fraction)),
                        risk_policy_enabled=cfg.risk_policy_enabled,
                    ),
                }
                for fixture in suite.fixtures
            },
            "retained_fraction": fraction,
            "model_profile_resolved": profile_requested,
            "budget_basis": "original_full_conversation_token_estimate",
            "compression_config": config_metadata(cfg),
            "repeat": repeat,
            "external_strategies": list(additional_strategies or {}),
        }))
    return tuple(reports)
