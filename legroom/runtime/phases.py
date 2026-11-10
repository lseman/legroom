"""Common execution contract for observable compression phases."""

from __future__ import annotations

import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from math import copysign
from typing import Any, Literal, Protocol

from ..analysis.tokenizer import count_tokens_messages

Messages = list[dict[str, Any]]
PhaseStatus = Literal["applied", "skipped", "rejected", "failed"]


@dataclass(frozen=True)
class PhaseContext:
    model: str
    protected_spans: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhaseAnalysis:
    tokens_before: int
    message_count: int
    protected_spans: tuple[str, ...]


@dataclass(frozen=True)
class PhaseProposal:
    messages: Messages
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhaseValidation:
    accepted: bool
    reason: str | None = None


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


class CompressionPhase(Protocol):
    """Deep interface implemented by every compression phase adapter."""

    name: str
    reversible: bool
    confidence: float

    def analyze(self, messages: Messages, context: PhaseContext) -> PhaseAnalysis: ...

    def propose(
        self, messages: Messages, context: PhaseContext, analysis: PhaseAnalysis
    ) -> PhaseProposal: ...

    def validate(
        self, original: Messages, proposal: PhaseProposal, context: PhaseContext
    ) -> PhaseValidation: ...

    def apply(self, proposal: PhaseProposal) -> Messages: ...


class CallablePhase:
    """Adapter that brings existing transformation functions behind the contract."""

    def __init__(
        self,
        name: str,
        transform: Callable[[Messages], Messages | PhaseProposal],
        *,
        reversible: bool = False,
        confidence: float = 1.0,
        preserve_message_count: bool = True,
        allow_inflation: bool = False,
    ) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        self.name = name
        self.reversible = reversible
        self.confidence = confidence
        self._transform = transform
        self._preserve_message_count = preserve_message_count
        self._allow_inflation = allow_inflation

    def analyze(self, messages: Messages, context: PhaseContext) -> PhaseAnalysis:
        return PhaseAnalysis(
            count_tokens_messages(messages, context.model),
            len(messages),
            context.protected_spans,
        )

    def propose(
        self, messages: Messages, context: PhaseContext, analysis: PhaseAnalysis
    ) -> PhaseProposal:
        proposed = self._transform(messages)
        return proposed if isinstance(proposed, PhaseProposal) else PhaseProposal(proposed)

    def validate(
        self, original: Messages, proposal: PhaseProposal, context: PhaseContext
    ) -> PhaseValidation:
        if self._preserve_message_count and len(proposal.messages) != len(original):
            return PhaseValidation(False, "message count changed")
        if not self._allow_inflation:
            before = count_tokens_messages(original, context.model)
            after = count_tokens_messages(proposal.messages, context.model)
            if after > before:
                return PhaseValidation(False, "token count increased")
        return PhaseValidation(True)

    def apply(self, proposal: PhaseProposal) -> Messages:
        return proposal.messages


def _validate_message_shape(messages: Messages) -> None:
    """Check the runtime container contract without restricting provider fields."""
    if not isinstance(messages, list) or any(not isinstance(message, dict) for message in messages):
        raise TypeError("phase messages must be a list of dictionaries")


def _same_value(left: Any, right: Any) -> bool:
    """Preserve nested provider value types, including bool versus integer."""
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and left == 0 and right == 0:
        return copysign(1.0, left) == copysign(1.0, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_value(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same_value(a, b) for a, b in zip(left, right, strict=True))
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


class PhaseRunner:
    """Executes the analyze → propose → validate → apply lifecycle."""

    def __init__(self, *, strict: bool = False) -> None:
        self.strict = strict

    def run(
        self, phase: CompressionPhase, messages: Messages, context: PhaseContext
    ) -> PhaseOutcome:
        started = time.perf_counter()
        tokens_before = count_tokens_messages(messages, context.model)
        try:
            # Phase implementations may mutate nested provider payloads. Keep
            # both their working input and validation baseline separate from
            # caller-owned messages so rejection/exception rollback is real.
            baseline = deepcopy(messages)
            working = deepcopy(messages)
            analysis = phase.analyze(working, context)
            proposal = phase.propose(working, context, analysis)
            _validate_message_shape(proposal.messages)
            validation = phase.validate(baseline, proposal, context)
            if validation.accepted:
                output = phase.apply(proposal)
                _validate_message_shape(output)
                error = (_protected_message_error(messages, output, context)
                         or _protected_tool_error(messages, output, context))
                if error is not None:
                    output = messages
                    status: PhaseStatus = "rejected"
                else:
                    status = "skipped" if _same_value(output, messages) else "applied"
            else:
                output = messages
                status = "rejected"
                error = validation.reason
            warnings = proposal.warnings
            metadata = proposal.metadata
            tokens_after = count_tokens_messages(output, context.model)
        except Exception as exc:
            if self.strict:
                raise
            output = messages
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            warnings = (f"{phase.name} failed: {error}",)
            metadata = {}
            tokens_after = tokens_before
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
