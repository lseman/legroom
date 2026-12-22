"""Opt-in cost-aware selection between original and compressed context.

Costs are estimates for the next input request, not predictions of task quality
or total task cost. Cache warmth and current prices must come from the caller.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

from ..ccr.compression_store import CompressionStore
from ..ccr.tool_injection import CCRToolInjector
from ..integration.provider_cache import CachePricing
from ..runtime.compress import compress
from ..runtime.config import CompressConfig, CompressResult
from .tokenizer import count_tokens_messages


def _nonnegative(value: float, name: str) -> None:
    try:
        valid = (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and value >= 0
        )
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite non-negative number")


@dataclass(frozen=True)
class PlannerEstimate:
    strategy: str
    input_tokens: int
    cached_tokens: int
    estimated_input_cost: float
    overhead_cost: float
    budget_met: bool

    @property
    def estimated_cost(self) -> float:
        return self.estimated_input_cost + self.overhead_cost


def compress_planned(
    messages: list[dict[str, Any]],
    *,
    pricing: CachePricing,
    model: str = "gpt-4o",
    config: CompressConfig | None = None,
    warm_prefix: list[dict[str, Any]] | None = None,
    cached_prefix_tokens: int = 0,
    target_budget: int | None = None,
    compression_cost: float = 0.0,
    compression_store: CompressionStore | None = None,
) -> CompressResult:
    """Choose the cheaper candidate, preferring a candidate that fits the budget.

    ``warm_prefix`` is an exact, leading message sequence whose cached token
    count the caller expects to remain reusable for this request. Model, tools,
    request settings and cache scope must also match; this function cannot
    verify server cache residency. A changed prefix receives zero cache credit.
    Prices and ``compression_cost`` use the same currency. The latter is a
    caller-supplied candidate-generation cost, incurred even when identity wins.
    Input token counts exclude tools supplied outside the message sequence.
    Ties preserve the original. If neither candidate fits, return an explicit warning.
    """
    for name in ("uncached_input", "cache_write", "cache_read"):
        _nonnegative(getattr(pricing, name), name)
    _nonnegative(compression_cost, "compression_cost")
    if (
        isinstance(cached_prefix_tokens, bool)
        or not isinstance(cached_prefix_tokens, int)
        or cached_prefix_tokens < 0
    ):
        raise ValueError("cached_prefix_tokens must be a non-negative integer")
    if target_budget is not None and (
        isinstance(target_budget, bool) or not isinstance(target_budget, int) or target_budget <= 0
    ):
        raise ValueError("target_budget must be a positive integer")
    prefix = deepcopy(warm_prefix) if warm_prefix is not None else []

    def serialized(value: Any) -> str:
        # Preserve JSON type distinctions, signed zero and object order.
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    prefix_text = serialized(prefix)
    if cached_prefix_tokens and (not prefix or serialized(messages[: len(prefix)]) != prefix_text):
        raise ValueError("warm_prefix must be an exact leading sequence of the original messages")
    if cached_prefix_tokens > count_tokens_messages(prefix, model):
        raise ValueError("cached_prefix_tokens exceeds the estimated prefix size")

    original_tokens = count_tokens_messages(messages, model)
    original = CompressResult(deepcopy(messages), original_tokens, original_tokens, 0, [])
    staged = compression_store.fork() if compression_store is not None else None
    candidate = compress(deepcopy(messages), model=model, config=config, compression_store=staged)

    def estimate(name: str, result: CompressResult) -> PlannerEstimate:
        unchanged = serialized(result.messages[: len(prefix)]) == prefix_text
        cached = min(cached_prefix_tokens, result.tokens_after) if unchanged else 0
        cost = (
            (result.tokens_after - cached) * pricing.uncached_input + cached * pricing.cache_read
        ) / 1_000_000
        return PlannerEstimate(
            name,
            result.tokens_after,
            cached,
            cost,
            compression_cost,
            target_budget is None or result.tokens_after <= target_budget,
        )

    estimates = [estimate("identity", original), estimate("legroom", candidate)]
    # A hard budget takes precedence over cost. If neither fits, keep the
    # smallest candidate and report failure rather than claiming feasibility.
    fitting = [i for i, entry in enumerate(estimates) if entry.budget_met]
    if fitting:
        selected = min(fitting, key=lambda i: estimates[i].estimated_cost)
    else:
        selected = min(range(2), key=lambda i: estimates[i].input_tokens)
    result = [original, candidate][selected]
    if selected and compression_store is not None and staged is not None:
        references = tuple(
            dict.fromkeys(
                [
                    *candidate.metadata.get("ccr_hashes", ()),
                    *CCRToolInjector().scan_for_markers(candidate.messages, store=staged),
                ]
            )
        )
        if references and not compression_store.publish(staged, references):
            selected, result = 0, original
            result.warnings.append(
                "Planner candidate discarded: retrieval references could not be published."
            )
    if not estimates[selected].budget_met:
        result.warnings.append(
            f"Token budget unmet: {result.tokens_after} tokens remain for a {target_budget}-token budget."
        )
    result.metadata = {
        **result.metadata,
        "planner": {
            "selected": estimates[selected].strategy,
            "budget_met": estimates[selected].budget_met,
            "target_budget": target_budget,
            "cost_evidence": "estimated_next_request_input",
            "candidates": [
                {**asdict(entry), "estimated_cost": entry.estimated_cost} for entry in estimates
            ],
        },
    }
    return result
