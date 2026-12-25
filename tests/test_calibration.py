from __future__ import annotations

from legroom.integration.calibration import CalibrationConfig, CalibrationController


def test_calibration_disables_reliably_failing_phase():
    controller = CalibrationController(
        CalibrationConfig(min_samples=4, window_size=10, minimum_success_rate=0.5)
    )
    for _ in range(4):
        controller.record({"name": "cross_turn_dedup", "status": "failed"})
    snapshot = controller.snapshot("cross_turn_dedup")
    assert snapshot.disabled
    assert controller.disabled_phases == ("cross_turn_dedup",)


def test_calibration_uses_downstream_quality_signal():
    controller = CalibrationController(
        CalibrationConfig(
            min_samples=2,
            window_size=2,
            minimum_success_rate=0.0,
            minimum_quality=0.9,
        )
    )
    controller.record({"name": "compress", "status": "applied"}, quality=0.5)
    controller.record({"name": "compress", "status": "applied"}, quality=0.7)
    assert controller.snapshot("compress").disabled


def test_calibration_does_not_invent_quality_when_evaluator_is_absent():
    controller = CalibrationController(
        CalibrationConfig(min_samples=2, window_size=2, minimum_success_rate=0.0)
    )
    controller.record({"name": "compress", "status": "applied"})
    controller.record({"name": "compress", "status": "skipped"})
    snapshot = controller.snapshot("compress")
    assert snapshot.mean_quality is None
    assert not snapshot.disabled


def test_skipped_reports_cannot_rehabilitate_disabled_phase():
    controller = CalibrationController(CalibrationConfig(min_samples=2, window_size=2))
    for _ in range(2):
        controller.record({"name": "Compression", "status": "failed"})
    for _ in range(50):
        controller.record({"name": "Compression", "status": "skipped",
                           "metadata": {"disabled_by_calibration": True}}, quality=1.0)
    snapshot = controller.snapshot("compress")
    assert snapshot.disabled
    assert snapshot.samples == 2
    assert snapshot.mean_quality is None
    assert snapshot.quality_samples == 0
    controller.reset("Compression")
    assert controller.disabled_phases == ()
    assert controller.snapshot("compress").samples == 0


def test_quality_is_attributed_only_to_applied_phases():
    controller = CalibrationController()
    controller.record_reports([
        {"name": "compress", "status": "applied"},
        {"name": "dedup", "status": "skipped"},
        {"name": "failed", "status": "failed"},
    ], quality=0.0)
    assert controller.snapshot("compress").quality_samples == 1
    assert controller.snapshot("compress").mean_quality == 0.0
    assert controller.snapshot("dedup").samples == 0
    assert controller.snapshot("failed").mean_quality is None


def test_malformed_feedback_batch_does_not_partially_mutate_calibration():
    import pytest

    controller = CalibrationController()
    with pytest.raises(ValueError):
        controller.record_reports([
            {"name": "compress", "status": "applied"},
            {"name": "broken", "status": "invalid"},
        ], quality=0.8)
    assert controller.snapshots() == ()
    with pytest.raises(ValueError):
        controller.record({"name": "compress", "status": "applied"}, quality=True)
