"""Compression calibration -- adaptive compression based on outcomes.

Tracks compression outcomes and adjusts strategy aggressiveness
over time. Uses a sliding-window feedback system to learn which
compression strategies work best for different content types.

Usage::

    from legroom.analysis.calibration import (
        CompressionCalibration,
        CompressionOutcome,
    )

    cal = CompressionCalibration(window_size=100)

    # After compression, record the outcome
    cal.record(
        strategy="smart_crusher",
        content_type="json",
        ratio=0.72,
        success=True,
        quality_score=0.95,
    )

    # Get adjusted aggressiveness for a strategy
    aggressiveness = cal.get_aggressiveness("smart_crusher", "json")
"""

from __future__ import annotations

import json
import logging
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class CompressionOutcome:
    """Record of a single compression outcome."""

    strategy: str
    content_type: str
    ratio: float
    success: bool
    quality_score: float
    timestamp: float = field(default_factory=lambda: _now())
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens_saved(self) -> float:
        return (1.0 - self.ratio) * 100 if self.ratio > 0 else 0


def _now() -> float:
    import time
    return time.time()


@dataclass
class CalibrationStats:
    """Aggregated calibration statistics for a strategy+content_type pair."""

    strategy: str
    content_type: str
    sample_count: int = 0
    avg_ratio: float = 1.0
    avg_quality: float = 1.0
    success_rate: float = 1.0
    avg_tokens_saved: float = 0.0
    confidence: float = 0.0  # 0.0 (uninformed) to 1.0 (well-established)

    @property
    def recommended_aggressiveness(self) -> float:
        """Recommended aggressiveness factor (0.0 = no compression, 1.0 = full).

        Derived from success_rate * avg_quality.
        """
        return self.success_rate * self.avg_quality * self.confidence


class CompressionCalibration:
    """Tracks compression outcomes and adjusts strategy aggressiveness.

    Uses a sliding window of recent outcomes to compute per-strategy
    and per-content-type statistics. These statistics inform compression
    aggressiveness: high-quality, successful compressions get higher
    aggressiveness; poor-quality ones get reduced aggressiveness.
    """

    def __init__(
        self,
        window_size: int = 100,
        min_samples_for_confidence: int = 10,
        decay_factor: float = 0.95,
        output_path: str | None = None,
    ) -> None:
        """
        Args:
            window_size: Number of recent outcomes to keep in the sliding window.
            min_samples_for_confidence: Minimum samples needed for high confidence.
            decay_factor: Exponential decay factor for older outcomes.
            output_path: Optional path to save calibration state to disk.
        """
        self.window_size = window_size
        self.min_samples = min_samples_for_confidence
        self.decay_factor = decay_factor
        self.output_path = output_path

        # Sliding windows of outcomes per (strategy, content_type)
        self._outcomes: dict[str, deque[CompressionOutcome]] = defaultdict(
            lambda: deque(maxlen=window_size),
        )
        self._lock = threading.RLock()

        # Global stats
        self._global_outcomes: deque[CompressionOutcome] = deque(
            maxlen=window_size,
        )

        # Load saved state if available
        if output_path:
            self._load(output_path)

    def record(
        self,
        strategy: str,
        content_type: str,
        ratio: float,
        success: bool = True,
        quality_score: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record a compression outcome.

        Args:
            strategy: Compression strategy used (e.g., "smart_crusher").
            content_type: Type of content compressed (e.g., "json").
            ratio: Compression ratio (0.0 = fully compressed, 1.0 = no change).
            success: Whether the compression was successful.
            quality_score: Quality score of the compressed output (0.0-1.0).
            metadata: Optional additional context.
        """
        outcome = CompressionOutcome(
            strategy=strategy,
            content_type=content_type,
            ratio=ratio,
            success=success,
            quality_score=quality_score,
            metadata=metadata or {},
        )

        with self._lock:
            key = f"{strategy}:{content_type}"
            self._outcomes[key].append(outcome)
            self._global_outcomes.append(outcome)

    def record_from_result(
        self,
        strategy: str,
        content_type: str,
        ratio: float,
        success: bool = True,
        quality_score: float = 1.0,
    ) -> None:
        """Record outcome from a CompressResult object.

        Convenience method that extracts fields from legroom's CompressOutput.
        """
        self.record(
            strategy=strategy,
            content_type=content_type,
            ratio=ratio,
            success=success,
            quality_score=quality_score,
        )

    def get_stats(
        self,
        strategy: str,
        content_type: str,
    ) -> CalibrationStats:
        """Get calibration statistics for a strategy+content_type pair.

        Args:
            strategy: Compression strategy name.
            content_type: Content type string.

        Returns:
            CalibrationStats with aggregated metrics and recommended aggressiveness.
        """
        key = f"{strategy}:{content_type}"
        with self._lock:
            outcomes = list(self._outcomes.get(key, []))

        if not outcomes:
            return CalibrationStats(
                strategy=strategy,
                content_type=content_type,
                confidence=0.0,
            )

        # Apply decay weights
        total_weight = 0.0
        weighted_ratio = 0.0
        weighted_quality = 0.0
        success_count = 0

        n = len(outcomes)
        for i, outcome in enumerate(outcomes):
            # Older outcomes have less weight
            weight = self.decay_factor ** (n - 1 - i)
            total_weight += weight
            weighted_ratio += outcome.ratio * weight
            weighted_quality += outcome.quality_score * weight
            if outcome.success:
                success_count += 1

        sample_count = n
        confidence = min(1.0, sample_count / self.min_samples)

        return CalibrationStats(
            strategy=strategy,
            content_type=content_type,
            sample_count=sample_count,
            avg_ratio=weighted_ratio / total_weight if total_weight > 0 else 1.0,
            avg_quality=weighted_quality / total_weight if total_weight > 0 else 1.0,
            success_rate=success_count / sample_count if sample_count > 0 else 1.0,
            avg_tokens_saved=(1.0 - (weighted_ratio / total_weight if total_weight > 0 else 1.0)) * 100,
            confidence=confidence,
        )

    def get_aggressiveness(
        self,
        strategy: str,
        content_type: str,
        default: float = 1.0,
    ) -> float:
        """Get recommended aggressiveness for a strategy+content_type.

        Args:
            strategy: Compression strategy name.
            content_type: Content type string.
            default: Default aggressiveness if no data available.

        Returns:
            Aggressiveness factor (0.0 to 1.0).
        """
        stats = self.get_stats(strategy, content_type)
        if stats.confidence < 0.1:
            return default
        return stats.recommended_aggressiveness

    def get_global_stats(self) -> CalibrationStats:
        """Get overall calibration statistics across all strategies."""
        with self._lock:
            outcomes = list(self._global_outcomes)

        if not outcomes:
            return CalibrationStats(
                strategy="*",
                content_type="*",
                confidence=0.0,
            )

        n = len(outcomes)
        total_weight = 0.0
        weighted_ratio = 0.0
        weighted_quality = 0.0
        success_count = 0

        for i, outcome in enumerate(outcomes):
            weight = self.decay_factor ** (n - 1 - i)
            total_weight += weight
            weighted_ratio += outcome.ratio * weight
            weighted_quality += outcome.quality_score * weight
            if outcome.success:
                success_count += 1

        return CalibrationStats(
            strategy="*",
            content_type="*",
            sample_count=n,
            avg_ratio=weighted_ratio / total_weight if total_weight > 0 else 1.0,
            avg_quality=weighted_quality / total_weight if total_weight > 0 else 1.0,
            success_rate=success_count / n,
            avg_tokens_saved=(1.0 - (weighted_ratio / total_weight if total_weight > 0 else 1.0)) * 100,
            confidence=min(1.0, n / self.min_samples),
        )

    def save(self, path: str | Path | None = None) -> None:
        """Save calibration state to disk."""
        save_path = path or self.output_path
        if not save_path:
            return

        try:
            with self._lock:
                state = {
                    "outcomes": {
                        k: [
                            {
                                "strategy": o.strategy,
                                "content_type": o.content_type,
                                "ratio": o.ratio,
                                "success": o.success,
                                "quality_score": o.quality_score,
                                "timestamp": o.timestamp,
                                "metadata": o.metadata,
                            }
                            for o in outcomes
                        ]
                        for k, outcomes in self._outcomes.items()
                    },
                    "global_outcomes": [
                        {
                            "strategy": o.strategy,
                            "content_type": o.content_type,
                            "ratio": o.ratio,
                            "success": o.success,
                            "quality_score": o.quality_score,
                            "timestamp": o.timestamp,
                            "metadata": o.metadata,
                        }
                        for o in self._global_outcomes
                    ],
                }

            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            Path(save_path).write_text(json.dumps(state, indent=2))
            logger.debug("Calibration state saved to %s", save_path)
        except (OSError, json.JSONDecodeError):
            logger.debug("Failed to save calibration state")

    def _load(self, path: str | Path) -> None:
        """Load calibration state from disk."""
        try:
            state = json.loads(Path(path).read_text())

            with self._lock:
                for key, outcomes_data in state.get("outcomes", {}).items():
                    for od in outcomes_data:
                        outcome = CompressionOutcome(
                            strategy=od["strategy"],
                            content_type=od["content_type"],
                            ratio=od["ratio"],
                            success=od["success"],
                            quality_score=od["quality_score"],
                            timestamp=od.get("timestamp", _now()),
                            metadata=od.get("metadata", {}),
                        )
                        self._outcomes[key].append(outcome)

                for od in state.get("global_outcomes", []):
                    outcome = CompressionOutcome(
                        strategy=od["strategy"],
                        content_type=od["content_type"],
                        ratio=od["ratio"],
                        success=od["success"],
                        quality_score=od["quality_score"],
                        timestamp=od.get("timestamp", _now()),
                        metadata=od.get("metadata", {}),
                    )
                    self._global_outcomes.append(outcome)

            logger.debug("Calibration state loaded from %s", path)
        except (OSError, json.JSONDecodeError):
            logger.debug("Failed to load calibration state from %s", path)
