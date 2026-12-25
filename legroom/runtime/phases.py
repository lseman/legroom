"""Common execution contract for observable compression phases."""

from __future__ import annotations

import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from math import copysign
from typing import Any, Literal

from ..analysis.tokenizer import _detect_protocol, count_tokens_messages

type Messages = list[dict[str, Any]]
type PhaseStatus = Literal["applied", "skipped", "rejected", "failed"]


@dataclass(frozen=True)
class PhaseContext:
    model: str
    protected_spans: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhaseProposal:
    messages: Messages
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhaseReport:
    name: str
    status: PhaseStatus
    tokens_before: int
    tokens_after: int
    token_delta: int
    protected_spans: tuple[str, ...]
    reversible: bool
    latency_ms: float
    confidence: float
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PhaseOutcome:
    messages: Messages
    report: PhaseReport
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class CallablePhase:
    """A transform and the validation policy for its proposed messages."""

    name: str
    transform: Callable[[Messages], Messages | PhaseProposal]
    reversible: bool = False
    confidence: float = 1.0
    preserve_message_count: bool = True
    allow_inflation: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


def _validate_message_shape(messages: Messages) -> None:
    """Check the runtime container contract without restricting provider fields."""
    if not isinstance(messages, list) or any(not isinstance(message, dict) for message in messages):
        raise TypeError("phase messages must be a list of dictionaries")


def _same_value(left: Any, right: Any) -> bool:
    """Preserve nested provider value types, including bool versus integer."""
    if left is right and type(left) is str:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and left == 0 and right == 0:
        return copysign(1.0, left) == copysign(1.0, right)
    if isinstance(left, dict):
        if len(left) != len(right):
            return False
        for key, value in left.items():
            if key not in right:
                return False
            other = right[key]
            if value is other and type(value) is str:
                continue
            if not _same_value(value, other):
                return False
        return True
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(_same_value(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)


def _protected_message_error(original: Messages, output: Messages, context: PhaseContext) -> str | None:
    indices = sorted({int(span.removeprefix("message:")) for span in context.protected_spans
                      if span.startswith("message:")})
    if any(index < 0 or index >= len(original) for index in indices):
        raise ValueError("protected message index is out of range")
    if len(original) == len(output):
        return next((f"protected message changed: message:{index}" for index in indices
                     if not _same_value(original[index], output[index])), None)
    # Explicit insertion/removal phases may shift indices. Match each protected
    # occurrence once, in order, so equal duplicate messages cannot cover a loss.
    cursor = 0
    for index in indices:
        while cursor < len(output) and not _same_value(output[cursor], original[index]):
            cursor += 1
        if cursor == len(output):
            return f"protected message missing or reordered: message:{index}"
        cursor += 1
    return None


def _protected_tool_results(messages: Messages, identifiers: set[str]) -> list[tuple[str, dict[str, Any]]]:
    results: list[tuple[str, dict[str, Any]]] = []
    for message in messages:
        call_id = message.get("tool_call_id")
        if message.get("role") == "tool" and isinstance(call_id, str) and call_id in identifiers:
            results.append(("chat", message))
        call_id = message.get("call_id")
        if message.get("type") == "function_call_output" and isinstance(call_id, str) and call_id in identifiers:
            results.append(("responses", message))
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                call_id = block.get("tool_use_id")
                if isinstance(call_id, str) and call_id in identifiers:
                    results.append(("anthropic", block))
    return results


def _protected_tool_error(original: Messages, output: Messages, context: PhaseContext) -> str | None:
    identifiers = {span.removeprefix("tool_call:") for span in context.protected_spans
                   if span.startswith("tool_call:")}
    if not identifiers:
        return None
    before = _protected_tool_results(original, identifiers)
    after = _protected_tool_results(output, identifiers)
    if not _same_value(before, after):
        return "protected tool result changed, missing, or reordered"
    return None


def _proposal_count(
    original: Messages, candidate: Messages, model: str, tokens_before: int
) -> tuple[bool, int]:
    """Recount sparse edits under the full conversation's framing rules."""
    if len(candidate) != len(original) or type(candidate) is not type(original):
        return False, count_tokens_messages(candidate, model)

    removed: Messages = []
    added: Messages = []
    # Two subset counts are worthwhile only for a small fraction of edits.
    limit = min(16, len(original) // 4)
    for old, new in zip(original, candidate, strict=True):
        if new is not old and not _same_value(new, old):
            if len(added) >= limit:
                return False, count_tokens_messages(candidate, model)
            removed.append(old)
            added.append(new)
    if not added:
        return True, tokens_before
    protocol = _detect_protocol(original)
    if protocol != _detect_protocol(candidate):
        return False, count_tokens_messages(candidate, model)
    # Both nonempty subsets have equal framing, including the request overhead.
    before = count_tokens_messages(removed, model, protocol=protocol)
    after = count_tokens_messages(added, model, protocol=protocol)
    return False, tokens_before + after - before


def _copy_messages(messages: Messages) -> Messages:
    """Copy flat chat turns cheaply while preserving aliases across the snapshot."""
    if type(messages) is not list:
        return deepcopy(messages)
    result: Messages = []
    memo: dict[int, Any] = {id(messages): result}
    for message in messages:
        if id(message) in memo:
            result.append(memo[id(message)])
        elif type(message) is dict and all(
            type(key) is str and type(value) is str for key, value in message.items()
        ):
            copied = message.copy()
            memo[id(message)] = copied
            result.append(copied)
        else:
            result.append(deepcopy(message, memo))
    return result


class PhaseRunner:
    """Run one transform, validate its result, and report or roll back."""

    def __init__(self, *, strict: bool = False) -> None:
        self.strict = strict

    def run(self, phase: CallablePhase, messages: Messages, context: PhaseContext) -> PhaseOutcome:
        return self._run_counted(
            phase, messages, context, count_tokens_messages(messages, context.model)
        )

    def _run_counted(
        self,
        phase: CallablePhase,
        messages: Messages,
        context: PhaseContext,
        tokens_before: int,
        *,
        applicable: Callable[[Messages], bool] | None = None,
        copy_on_write: bool = False,
    ) -> PhaseOutcome:
        """Run with the validated count from the preceding pipeline phase."""
        started = time.perf_counter()
        # Keep the original as the rollback baseline until validation succeeds.
        output = messages
        tokens_after = tokens_before
        status: PhaseStatus = "skipped"
        error = None
        warnings: tuple[str, ...] = ()
        metadata: dict[str, Any] = {}
        try:
            if applicable is None or applicable(messages):
                # Only internal transforms that replace changed records may share
                # the previous snapshot. Public phases always get an isolated copy.
                proposed = phase.transform(messages if copy_on_write else _copy_messages(messages))
                proposal = (
                    proposed if isinstance(proposed, PhaseProposal) else PhaseProposal(proposed)
                )
                candidate = proposal.messages
                _validate_message_shape(candidate)
                # JSON keys are sorted by the estimator. Equality must still
                # distinguish signed zero and nested bool/int changes.
                unchanged, count = _proposal_count(
                    messages, candidate, context.model, tokens_before
                )
                if phase.preserve_message_count and len(candidate) != len(messages):
                    error = "message count changed"
                elif not phase.allow_inflation and count > tokens_before:
                    error = "token count increased"
                else:
                    error = _protected_message_error(
                        messages, candidate, context
                    ) or _protected_tool_error(messages, candidate, context)
                if error:
                    status = "rejected"
                else:
                    output, tokens_after = candidate, count
                    status = "skipped" if unchanged else "applied"
                warnings = proposal.warnings
                metadata = proposal.metadata
        except Exception as exc:
            if self.strict:
                raise
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            warnings = (f"{phase.name} failed: {error}",)
        report = PhaseReport(
            name=phase.name,
            status=status,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            token_delta=tokens_after - tokens_before,
            protected_spans=context.protected_spans,
            reversible=phase.reversible,
            latency_ms=(time.perf_counter() - started) * 1000,
            confidence=phase.confidence,
            error=error,
            metadata=metadata,
        )
        return PhaseOutcome(output, report, warnings)
