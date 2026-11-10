"""Provenance-aware compression safety policy for the typed IR."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .ir import CompressionRisk, Conversation, Provenance, _classify_message


@dataclass(frozen=True)
class RiskAssessment:
    protected_indices: tuple[int, ...]
    labels: tuple[dict[str, Any], ...]

    @property
    def protected_spans(self) -> tuple[str, ...]:
        return tuple(f"message:{index}" for index in self.protected_indices)


class RiskPolicy:
    """Classify once and restore protected messages after every phase."""

    def assess(self, conversation: Conversation) -> RiskAssessment:
        return self._assess((message.provenance, message.risk) for message in conversation.messages)

    def assess_mappings(self, messages: Iterable[Mapping[str, Any]]) -> RiskAssessment:
        """Classify provider mappings without copying or parsing payload blocks."""
        return self._assess(_classify_message(str(message.get("role", "")), message) for message in messages)

    @staticmethod
    def _assess(classifications: Iterable[tuple[Provenance, CompressionRisk]]) -> RiskAssessment:
        protected: set[int] = set()
        labels: list[dict[str, Any]] = []
        latest_user: int | None = None
        for index, (provenance, risk) in enumerate(classifications):
            if risk in {CompressionRisk.IMMUTABLE, CompressionRisk.EXACT}:
                protected.add(index)
            if provenance is Provenance.USER:
                latest_user = index
            labels.append({"index": index, "provenance": provenance.value, "risk": risk.value})
        if latest_user is not None:
            protected.add(latest_user)
        return RiskAssessment(tuple(sorted(protected)), tuple(labels))

    def restore(
        self,
        original: list[dict[str, Any]],
        candidate: list[dict[str, Any]],
        assessment: RiskAssessment,
    ) -> list[dict[str, Any]]:
        if len(candidate) != len(original):
            # Positional restoration cannot safely map shifted messages. A
            # protected conversation must not bypass policy on a shape change.
            return deepcopy(original) if assessment.protected_indices else candidate
        restored = list(candidate)
        for index in assessment.protected_indices:
            restored[index] = deepcopy(original[index])
        return restored
