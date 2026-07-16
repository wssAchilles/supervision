from __future__ import annotations

from dataclasses import replace

import pytest
from ops.evidence.utfpr.geometry_interval import (
    GeometryIntervalEvent,
    assess_interval_acceptance,
    evaluate_geometry_intervals,
    finite_sample_radius,
)

_THRESHOLDS = (8.424386653777736, 8.823666832684635)
_IDENTITY_AFFINES = {
    block_id: {lane_id: (1.0, 0.0) for lane_id in ("1", "2", "3")}
    for block_id in ("D0", "D1", "D2", "D3")
}


def test_finite_sample_radius_uses_upper_order_statistic_without_interpolation() -> None:
    values = tuple(float(value) for value in range(1, 11))

    assert finite_sample_radius(values, 0.50) == 6.0
    assert finite_sample_radius(values, 0.90) == 10.0


def test_outer_validation_truth_cannot_change_its_interval_radii() -> None:
    events = _events(per_band_per_block=4)
    shifted = tuple(
        replace(event, gt_speed_kmh=event.gt_speed_kmh + 100.0) if event.block_id == "D0" else event
        for event in events
    )

    original = evaluate_geometry_intervals(
        events,
        outer_lane_affines=_IDENTITY_AFFINES,
        distance_thresholds_m=_THRESHOLDS,
        minimum_calibration_samples_per_band=9,
    )
    changed = evaluate_geometry_intervals(
        shifted,
        outer_lane_affines=_IDENTITY_AFFINES,
        distance_thresholds_m=_THRESHOLDS,
        minimum_calibration_samples_per_band=9,
    )

    assert (
        original["folds"]["D0"]["conditioned_radii_kmh"]
        == changed["folds"]["D0"]["conditioned_radii_kmh"]
    )
    assert all(
        not measurement_id.startswith("D0:")
        for measurement_id in original["folds"]["D0"]["calibration_measurement_ids"]
    )


def test_rejected_point_stays_in_denominator_and_has_no_interval() -> None:
    events = list(_events(per_band_per_block=4))
    events[0] = replace(
        events[0],
        status="rejected",
        reason="no_valid_raw_speed_in_window",
        raw_speed_kmh=None,
    )

    result = evaluate_geometry_intervals(
        events,
        outer_lane_affines=_IDENTITY_AFFINES,
        distance_thresholds_m=_THRESHOLDS,
        minimum_calibration_samples_per_band=9,
    )
    rejected = next(row for row in result["records"] if row["measurement_id"] == "D0:0:0")

    assert result["point_metrics"]["denominator"] == 48
    assert result["point_metrics"]["success_count"] == 47
    assert result["interval_metrics"]["conditioned"]["0.9"]["availability_count"] == 47
    assert rejected["status"] == "rejected"
    assert rejected["point_prediction_kmh"] is None
    assert rejected["intervals"] is None


def test_missing_band_samples_stop_without_global_fallback() -> None:
    with pytest.raises(ValueError, match="requires at least 9 calibration samples"):
        evaluate_geometry_intervals(
            _events(per_band_per_block=2),
            outer_lane_affines=_IDENTITY_AFFINES,
            distance_thresholds_m=_THRESHOLDS,
            minimum_calibration_samples_per_band=9,
        )


def test_raw_nis_failure_cannot_promote_the_speed_algorithm() -> None:
    result = evaluate_geometry_intervals(
        _events(per_band_per_block=4),
        outer_lane_affines=_IDENTITY_AFFINES,
        distance_thresholds_m=_THRESHOLDS,
        minimum_calibration_samples_per_band=9,
    )

    acceptance = assess_interval_acceptance(
        result,
        maximum_overall_coverage_error=0.05,
        p90_mean_width_global_ratio_max=1.05,
        raw_nis_passed=False,
    )

    assert acceptance["raw_nis_gate_passed"] is False
    assert acceptance["speed_algorithm_admitted"] is False
    assert acceptance["may_trigger_set03"] is False


def _events(*, per_band_per_block: int) -> tuple[GeometryIntervalEvent, ...]:
    rows: list[GeometryIntervalEvent] = []
    bands = (("near", 8.0), ("middle", 8.6), ("far", 9.2))
    for block_index, block_id in enumerate(("D0", "D1", "D2", "D3")):
        timestamp_s = 10.0 + 60.0 * block_index
        for band_index, (_, distance_m) in enumerate(bands):
            for item_index in range(per_band_per_block):
                raw = 20.0 + 3.0 * block_index + band_index + 0.2 * item_index
                residual = (-1.0, -0.4, 0.2, 0.8)[item_index % 4]
                rows.append(
                    GeometryIntervalEvent(
                        measurement_id=f"{block_id}:{band_index}:{item_index}",
                        timestamp_s=timestamp_s + item_index * 0.01,
                        block_id=block_id,
                        lane_id=str(band_index + 1),
                        distance_m=distance_m,
                        status="success",
                        reason=None,
                        raw_speed_kmh=raw,
                        gt_speed_kmh=1.02 * raw + residual,
                    )
                )
    return tuple(rows)
