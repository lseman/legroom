"""Dynamic token budget compression — budget-aware outer loop.

The existing pipeline compresses content by type (JSON → SmartCrusher,
text → TF-IDF) with no awareness of how much context the model actually
has room for.  This module wraps the pipeline in a budget-aware loop that:

1. Counts total tokens before compression.
2. Determines a target budget (explicit or derived from model context).
3. Runs the pipeline, then checks if the budget is met.
4. If over budget, increases compression aggressiveness and retries.
5. Returns the smallest validated candidate, with an explicit unmet-budget
   warning when protected evidence prevents fitting.

Usage::

    from legroom.analysis.budget import BudgetCompressor

    compressor = BudgetCompressor(
        target_budget=80_000,  # or None to auto-detect from model
    )
    result = compressor.compress(messages, model="gpt-4o")
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Any

from ..ccr.compression_store import CompressionStore
from ..ccr.tool_injection import CCRToolInjector
from ..runtime.compress import compress
from ..runtime.config import CompressConfig, CompressResult
from ..runtime.risk_policy import RiskPolicy
from .tokenizer import _detect_protocol, count_tokens_messages

logger = logging.getLogger(__name__)

# Context window sizes by model family (in tokens).
# Used as the default target when no explicit budget is given.
MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    # OpenAI API model pages verified 2026-11-10; source links in README.
    "gpt-6-astra": 1_050_000,
    "gpt-6.1-sol": 1_050_000,
    "gpt-6.1-terra": 1_050_000,
    "gpt-6-luna": 1_050_000,
    "gpt-5": 400_000,
    "gpt-5-2025-08-07": 400_000,
    "gpt-4.1": 1_047_576,
    "gpt-4.1-2025-04-14": 1_047_576,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-4": 8_192,
    "gpt-4-32k": 32_768,
    "gpt-3.5-turbo": 16_385,
    "gpt-3.5-turbo-16k": 16_385,
    # Anthropic
    "claude-3-5-sonnet": 200_000,
    "claude-3-sonnet": 200_000,
    "claude-3-opus": 200_000,
    "claude-3-haiku": 200_000,
    "claude-2.1": 200_000,
    "claude-2": 100_000,
    "claude-instant-1": 100_000,
}

# Fraction of context window to use as default target budget.
DEFAULT_BUDGET_FRACTION = 0.80

# Maximum iterations the budget loop will retry before giving up.
MAX_BUDGET_ITERATIONS = 3


@dataclass
class BudgetResult:
    """Result of a budget-aware compression run."""

    messages: list[dict[str, Any]]
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    budget: int
    budget_met: bool
    transforms_applied: list[str]
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _policy_budget_constraints(
    messages: list[dict[str, Any]], model: str, budget: int, *, risk_policy_enabled: bool,
) -> dict[str, Any]:
    """Measure policy protection only; other retention costs are additional."""
    protected = RiskPolicy().assess_mappings(messages).protected_indices if risk_policy_enabled else ()
    tokens = count_tokens_messages(
        [messages[index] for index in protected], model, protocol=_detect_protocol(messages),
    )
    return {
        "policy_protected_message_indices": list(protected),
        "policy_protected_message_tokens": tokens,
        "policy_protected_messages_exceed_budget": tokens > budget,
        "remaining_budget_after_policy_protection": max(0, budget - tokens),
    }


class BudgetCompressor:
    """Budget-aware compression that adjusts aggressiveness to hit a token target.

    The compressor runs the existing pipeline iteratively, adjusting
    compression parameters when the budget is not met. Each candidate starts
    from the original conversation, and retries increase aggressiveness without
    weakening message protection or query-evidence retention.

    Parameters:
        target_budget: Maximum tokens for the compressed context.
            If None, derived from the model's context window
            (DEFAULT_BUDGET_FRACTION of the window).
        min_budget: Hard floor — never compress below this many tokens.
            Prevents over-compression of small conversations.
        max_iterations: Max retry iterations (default 3).
    """

    def __init__(
        self,
        target_budget: int | None = None,
        min_budget: int = 1_000,
        max_iterations: int = MAX_BUDGET_ITERATIONS,
    ) -> None:
        for name, value in (("target_budget", target_budget), ("min_budget", min_budget), ("max_iterations", max_iterations)):
            if name == "target_budget" and value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.target_budget = target_budget
        self.min_budget = min_budget
        self.max_iterations = max_iterations

    def _resolve_budget(self, model: str, tokens_before: int) -> int:
        """Resolve the target budget from model context or explicit value."""
        if self.target_budget is not None:
            return max(self.target_budget, self.min_budget)

        context_window = MODEL_CONTEXT_WINDOWS.get(model)
        if context_window is None:
            # Unknown model — use a conservative default
            return max(int(32_000 * DEFAULT_BUDGET_FRACTION), self.min_budget)

        budget = int(context_window * DEFAULT_BUDGET_FRACTION)
        return max(budget, self.min_budget)

    def compress(
        self,
        messages: list[dict[str, Any]],
        model: str = "gpt-4o",
        config: CompressConfig | None = None,
        **kwargs: Any,
    ) -> BudgetResult:
        """Compress messages to fit within the token budget.

        Runs the pipeline iteratively, adjusting compression
        aggressiveness when the budget is not met.
        """
        # Copy before applying overrides: neither a retry nor compress() may
        # mutate the caller's configuration. Keep model paths and future fields.
        base_config = replace(config) if config is not None else CompressConfig()
        for key, value in kwargs.items():
            if key in CompressConfig.__dataclass_fields__:
                setattr(base_config, key, value)
        pipeline_kwargs = {k: v for k, v in kwargs.items() if k not in CompressConfig.__dataclass_fields__}

        for name in ("text_keep_ratio", "retention_threshold", "size_bias"):
            value = getattr(base_config, name)
            try:
                finite = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"{name} must be a finite number")
            if name == "size_bias":
                if value <= 0:
                    raise ValueError("size_bias must be positive")
            elif not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")

        tokens_before = count_tokens_messages(messages, model)
        budget = self._resolve_budget(model, tokens_before)

        budget_constraints = _policy_budget_constraints(
            messages, model, budget, risk_policy_enabled=base_config.risk_policy_enabled,
        )
        policy_protected = budget_constraints["policy_protected_message_indices"]

        live_store = pipeline_kwargs.get("compression_store")
        best_store: CompressionStore | None = None
        best = CompressResult(messages, tokens_before, tokens_before, 0, [])
        attempts: list[dict[str, Any]] = []
        selected_aggressiveness = 0.0
        for iteration in range(1, self.max_iterations + 1):
            # First measure the caller's normal settings. Input length alone
            # cannot predict structural savings, so escalating before this
            # measurement can discard text even when ordinary compaction fits.
            aggressiveness = 0.0 if iteration == 1 or tokens_before <= budget else max(
                self._compute_aggressiveness(tokens_before, budget, iteration),
                (iteration - 1) / max(self.max_iterations - 1, 1),
            )
            adjusted = self._apply_aggressiveness(base_config, aggressiveness)
            if attempts:
                # Use measured output to control sentence retention rather
                # than imposing a fixed 5% minimum on arbitrarily long input.
                # With two decreasing measurements, estimate the fixed cost
                # of framing/protected content using a local affine model.
                previous = attempts[-1]
                fixed_cost = 0.0
                if len(attempts) >= 2:
                    earlier = attempts[-2]
                    ratio_delta = earlier["text_keep_ratio"] - previous["text_keep_ratio"]
                    token_delta = earlier["tokens_after"] - previous["tokens_after"]
                    if ratio_delta > 0 and token_delta > 0:
                        slope = token_delta / ratio_delta
                        fixed_cost = max(0.0, previous["tokens_after"] - slope * previous["text_keep_ratio"])
                reducible = max(previous["tokens_after"] - fixed_cost, 1.0)
                available = max(budget - fixed_cost, 1.0)
                measured_ratio = previous["text_keep_ratio"] * available / reducible * 0.95
                adjusted.text_keep_ratio = min(
                    adjusted.text_keep_ratio, max(1e-6, measured_ratio),
                )
            # Every candidate starts from original evidence. Recompressing a
            # summary compounds loss and can rewrite retrieval/dedup pointers.
            candidate_kwargs = dict(pipeline_kwargs)
            staged_store = live_store.fork() if isinstance(live_store, CompressionStore) else None
            if staged_store is not None:
                candidate_kwargs["compression_store"] = staged_store
            candidate = compress(messages, model=model, config=adjusted, **candidate_kwargs)
            attempts.append({
                "iteration": iteration,
                "aggressiveness": aggressiveness,
                "text_keep_ratio": adjusted.text_keep_ratio,
                "tokens_after": candidate.tokens_after,
                "budget_met": candidate.tokens_after <= budget,
            })
            if candidate.tokens_after <= best.tokens_after:
                best = candidate
                best_store = staged_store
                selected_aggressiveness = aggressiveness
            if best.tokens_after <= budget:
                break
            # No aggressiveness setting can rewrite policy-protected messages.
            # Keep the first validated pass (and its diagnostics), then avoid
            # repeating the same immutable conversation under tighter settings.
            if policy_protected and len(policy_protected) == len(messages):
                break

        publication_warning: str | None = None
        if isinstance(live_store, CompressionStore) and best_store is not None:
            existing_references = CCRToolInjector().scan_for_markers(best.messages, store=live_store)
            references = tuple(dict.fromkeys([*best.metadata.get("ccr_hashes", ()), *existing_references]))
            if references and not live_store.publish(best_store, references):
                best = CompressResult(messages, tokens_before, tokens_before, 0, [])
                selected_aggressiveness = 0.0
                publication_warning = "Budget candidate discarded: retrieval references could not be published."
        warnings = list(best.warnings)
        if publication_warning:
            warnings.append(publication_warning)
        if best.tokens_after > budget:
            warnings.append(
                f"Token budget unmet: {best.tokens_after} tokens remain for a {budget}-token "
                "budget; protected content and retention constraints were preserved."
            )
        return BudgetResult(
            messages=best.messages,
            tokens_before=tokens_before,
            tokens_after=best.tokens_after,
            tokens_saved=tokens_before - best.tokens_after,
            budget=budget,
            budget_met=best.tokens_after <= budget,
            transforms_applied=best.transforms_applied,
            warnings=warnings,
            metadata={
                **best.metadata,
                "iterations": len(attempts),
                "aggressiveness": selected_aggressiveness,
                "budget_attempts": attempts,
                "budget_constraints": budget_constraints,
                "budget_stop_reason": (
                    "retrieval_publication_failed" if publication_warning else
                    "budget_met" if best.tokens_after <= budget else
                    "all_messages_policy_protected" if policy_protected and len(policy_protected) == len(messages) else
                    "iteration_limit"
                ),
            },
        )

    def _compute_aggressiveness(
        self, tokens_before: int, budget: int, iteration: int
    ) -> float:
        """Compute compression aggressiveness for this iteration.

        Returns a value in [0, 1] where 0 = no extra compression,
        1 = maximum compression.  Increases with iteration count and
        with the gap between current tokens and budget.
        """
        # Base aggressiveness from the compression ratio needed
        ratio = tokens_before / budget
        if ratio <= 1.0:
            return 0.0

        # Scale: 10% over budget → 0.1, 2x over → 0.5, 5x over → 0.8
        base = min((ratio - 1.0) / 4.0, 0.8)

        # Iteration multiplier: each iteration gets more aggressive
        iteration_factor = 1.0 + (iteration - 1) * 0.3

        return min(base * iteration_factor, 1.0)

    def _apply_aggressiveness(
        self, config: CompressConfig, aggressiveness: float
    ) -> CompressConfig:
        """Apply aggressiveness by adjusting compression parameters."""
        adjusted = replace(config)

        if aggressiveness <= 0:
            return adjusted

        # Apply relative to caller settings; the default text path needs its
        # own control rather than a threshold only used by optional ML models.
        adjusted.text_keep_ratio = min(config.text_keep_ratio, max(1e-6, config.text_keep_ratio * (1 - 0.9 * aggressiveness)))
        adjusted.retention_threshold = max(config.retention_threshold, config.retention_threshold + (0.95 - config.retention_threshold) * aggressiveness)

        # SmartCrusher: reduce max_items proportionally
        # We pass this through size_bias as a proxy for aggressiveness
        adjusted.size_bias = min(config.size_bias, max(0.3, config.size_bias * (1 - aggressiveness * 0.7)))

        # Enable adaptive sizing if not already enabled
        adjusted.adaptive_sizing = True

        # Lower min_compression_ratio to accept more aggressive compression
        adjusted.min_compression_ratio = max(0.0, config.min_compression_ratio * (1 - aggressiveness * 0.67))

        return adjusted


def compress_with_budget(
    messages: list[dict[str, Any]],
    model: str = "gpt-4o",
    target_budget: int | None = None,
    min_budget: int = 1_000,
    config: CompressConfig | None = None,
    max_iterations: int = MAX_BUDGET_ITERATIONS,
    **kwargs: Any,
) -> BudgetResult:
    """Convenience function for budget-aware compression.

    Args:
        messages: List of message dicts.
        model: Model name for context window detection.
        target_budget: Max tokens for compressed context.
            If None, uses 80% of model's context window.
        min_budget: Hard floor for compression (default 1,000 tokens).
        config: Optional compression configuration overrides.
        max_iterations: Maximum candidate evaluations (default 3).
        **kwargs: Passed through to the underlying compress() call.

    Returns:
        BudgetResult with compressed messages and budget metadata.
    """
    compressor = BudgetCompressor(
        target_budget=target_budget,
        min_budget=min_budget,
        max_iterations=max_iterations,
    )
    return compressor.compress(messages, model=model, config=config, **kwargs)
