"""Rolling phase calibration with conservative automatic rollback."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from threading import RLock
from typing import Any


@dataclass(frozen=True)
class CalibrationConfig:
    min_samples: int = 20
    window_size: int = 200
    minimum_success_rate: float = 0.75
    minimum_quality: float = 0.95

    def __post_init__(self) -> None:
        if self.min_samples < 1 or self.window_size < self.min_samples:
            raise ValueError("calibration window must contain min_samples")
        if not 0 <= self.minimum_success_rate <= 1 or not 0 <= self.minimum_quality <= 1:
            raise ValueError("calibration thresholds must be between 0 and 1")


@dataclass(frozen=True)
class CalibrationSnapshot:
    phase: str
    samples: int
    success_rate: float
    success_lower_bound: float
    mean_quality: float | None
    disabled: bool
    quality_samples: int = 0


class CalibrationController:
    """Disable phases whose rolling evidence falls below quality gates."""

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()
        self._lock = RLock()
        self._samples: dict[str, deque[tuple[bool, float | None]]] = defaultdict(
            lambda: deque(maxlen=self.config.window_size)
        )

    def _observation(
        self, report: dict[str, Any], quality: float | None,
    ) -> tuple[str, bool, float | None] | None:
        if quality is not None and (
            isinstance(quality, bool) or not isinstance(quality, (int, float)) or not 0 <= quality <= 1
        ):
            raise ValueError("quality must be a number between 0 and 1")
        if not isinstance(report, dict):
            raise ValueError("calibration reports must be objects")
        status = report.get("status")
        # No-ops and quarantined phases are not exercised transformations.
        if status == "skipped":
            return None
        if status not in {"applied", "rejected", "failed"}:
            raise ValueError("calibration report has an unknown phase status")
        name = _canonical_name(str(report.get("name", "unknown")))
        observed_quality = quality if status == "applied" else None
        successful = status == "applied" and (
            observed_quality is None or observed_quality >= self.config.minimum_quality
        )
        return name, successful, observed_quality

    def record(self, report: dict[str, Any], *, quality: float | None = None) -> None:
        self.record_reports([report], quality=quality)

    def record_reports(
        self, reports: list[dict[str, Any]], *, quality: float | None = None
    ) -> None:
        # Validate a batch before mutating state: malformed feedback cannot
        # leave a partially applied set of phase observations.
        observations = [self._observation(report, quality) for report in reports]
        with self._lock:
            for observation in observations:
                if observation is not None:
                    name, successful, observed_quality = observation
                    self._samples[name].append((successful, observed_quality))

    @property
    def disabled_phases(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(name for name in sorted(self._samples) if self.snapshot(name).disabled)

    def snapshot(self, phase: str) -> CalibrationSnapshot:
        normalized = _canonical_name(phase)
        with self._lock:
            samples = tuple(self._samples.get(normalized, ()))
        count = len(samples)
        successes = sum(success for success, _ in samples)
        rate = successes / count if count else 1.0
        quality_values = [value for _, value in samples if value is not None]
        quality = (
            sum(quality_values) / len(quality_values) if quality_values else None
        )
        lower = _wilson_lower_bound(successes, count)
        disabled = (
            count >= self.config.min_samples
            and (
                lower < self.config.minimum_success_rate
                or (quality is not None and quality < self.config.minimum_quality)
            )
        )
        return CalibrationSnapshot(normalized, count, rate, lower, quality, disabled, len(quality_values))

    def snapshots(self) -> tuple[CalibrationSnapshot, ...]:
        with self._lock:
            return tuple(self.snapshot(name) for name in sorted(self._samples))

    def reset(self, phase: str | None = None) -> None:
        """Explicitly clear evidence to allow a fresh phase evaluation.

        A disabled phase cannot recover merely by reporting skipped work.
        Callers should clear cached candidates before issuing a new probe.
        """
        with self._lock:
            if phase is None:
                self._samples.clear()
            else:
                self._samples.pop(_canonical_name(phase), None)


def _wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total == 0:
        return 1.0
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = proportion + z * z / (2 * total)
    margin = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    )
    return max(0.0, (centre - margin) / denominator)


def _canonical_name(value: str) -> str:
    normalized = value.strip().lower()
    return "compress" if normalized == "compression" else normalized
