"""Unmeasured execution outcomes must not become invented quality evidence."""

import json

import pytest

from legroom.analysis.calibration import CompressionCalibration, CompressionOutcome
from legroom.runtime.pipeline import CompressPhase


def test_execution_success_does_not_invent_quality_or_recommendation():
    calibration = CompressionCalibration()
    for _ in range(20):
        calibration.record("text", "text", ratio=0.5)
    stats = calibration.get_stats("text", "text")
    assert stats.sample_count == 20
    assert stats.avg_quality is None
    assert stats.quality_sample_count == 0
    assert stats.quality_confidence == 0
    assert stats.recommended_aggressiveness is None
    assert calibration.get_aggressiveness("text", "text", default=0.4) == 0.4
    assert calibration.get_global_stats().avg_quality is None


def test_quality_statistics_use_only_observed_grades():
    calibration = CompressionCalibration(window_size=10, min_samples_for_confidence=5)
    calibration.record("text", "text", ratio=0.5, quality_score=0.25)
    for _ in range(8):
        calibration.record("text", "text", ratio=0.5)
    stats = calibration.get_stats("text", "text")
    assert stats.avg_quality == pytest.approx(0.25)
    assert stats.quality_sample_count == 1
    assert stats.quality_confidence == pytest.approx(0.2)
    assert stats.recommended_aggressiveness == pytest.approx(0.05)
    for _ in range(2):
        calibration.record("text", "text", ratio=0.5)
    assert calibration.get_stats("text", "text").avg_quality is None


def test_pipeline_records_unmeasured_quality_as_unknown():
    phase = CompressPhase(calibration_enabled=True)
    phase._compress_single({"role": "tool", "content": "Background information. " * 30}, set(), "gpt-4o")
    stats = phase._calibration.get_global_stats()
    assert stats.sample_count == 1
    assert stats.avg_quality is None


def test_quality_state_round_trips_unknown_and_zero_scores(tmp_path):
    path = tmp_path / "calibration.json"
    calibration = CompressionCalibration(output_path=str(path))
    calibration.record("text", "text", 0.5)
    calibration.record("text", "text", 0.4, quality_score=0)
    calibration.save()
    assert json.loads(path.read_text())["schema_version"] == 2
    restored = CompressionCalibration(output_path=str(path))
    stats = restored.get_global_stats()
    assert stats.sample_count == 2
    assert stats.quality_sample_count == 1
    assert stats.avg_quality == 0


def test_legacy_state_does_not_restore_unverifiable_perfect_scores(tmp_path):
    path = tmp_path / "legacy.json"
    record = {"strategy": "text", "content_type": "text", "ratio": 0.5,
              "success": True, "quality_score": 1.0}
    path.write_text(json.dumps({"outcomes": {"text:text": [record]}, "global_outcomes": [record]}))
    calibration = CompressionCalibration(output_path=str(path))
    assert calibration.get_global_stats().sample_count == 1
    assert calibration.get_global_stats().avg_quality is None


@pytest.mark.parametrize("kwargs", [{"ratio": -1}, {"ratio": float("nan")},
                                    {"quality_score": float("inf")}, {"quality_score": True}])
def test_invalid_measurements_are_rejected(kwargs):
    values = {"strategy": "text", "content_type": "text", "ratio": 0.5, "success": True}
    values.update(kwargs)
    with pytest.raises(ValueError):
        CompressionOutcome(**values)


def test_full_compression_reports_one_hundred_percent_saved():
    assert CompressionOutcome("text", "text", ratio=0, success=True).tokens_saved == 100
