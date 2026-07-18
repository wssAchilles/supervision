from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

import pytest
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
)
from ops.evidence.utfpr.h5_interval_regression.contracts import h5_candidate_specs
from ops.evidence.utfpr.h5_interval_regression.estimation import (
    H5RawPrediction,
    predict_h5_raw_candidate,
)

_POINT_HASH = "a" * 64


def _queue(*, frame_start: int = 0, frame_end: int = 7) -> StructureEvaluationQueue:
    return StructureEvaluationQueue(
        eligible_truth_count=101,
        frozen_associated_count=78,
        eligible_windows=(
            FrozenAssociationWindow(
                dataset_id="utfpr",
                clip="Set01",
                camera_id="set01_camera",
                measurement_id="m-001",
                frame_start=frame_start,
                frame_end=frame_end,
                tracker_id=7,
                component_id=70,
            ),
        ),
        exclusions=(),
        measurement_ids_hash="b" * 64,
    )


def _observations(
    positions: list[float],
    *,
    lane_ids: list[str | None] | None = None,
) -> tuple[MetricObservationV2, ...]:
    lanes = lane_ids or ["1"] * len(positions)
    return tuple(
        MetricObservationV2.from_mapping(
            {
                "schema_version": 2,
                "frame_index": frame_index,
                "timestamp_s": frame_index / 10.0,
                "tracker_id": 7,
                "component_id": 70,
                "class_id": 2,
                "bbox_xyxy": [10.0, 20.0, 30.0, 40.0],
                "detection_confidence": 0.9,
                "ground_contact_point_px": [20.0, 40.0],
                "ground_contact_source": "raw_bbox_bottom_center",
                "ground_contact_sigma_px": [1.0, 2.0],
                "world_point_m": [0.0, longitudinal_position],
                "world_covariance_m2": [[0.04, 0.0], [0.0, 0.04]],
                "lane_id": lane_id,
                "auxiliary_velocity_mps": None,
                "auxiliary_velocity_covariance_m2ps2": None,
                "auxiliary_velocity_confidence": None,
            }
        )
        for frame_index, (longitudinal_position, lane_id) in enumerate(
            zip(positions, lanes, strict=True)
        )
    )


def _candidate(candidate_id: str):
    return next(row for row in h5_candidate_specs() if row.candidate_id == candidate_id)


def test_h5_wls_raw_prediction_is_gt_blind_hash_stable_and_complete() -> None:
    observations = _observations([2.0 * index / 10.0 for index in range(8)])
    candidate = _candidate("h5_covariance_wls_floor0.01")

    first = predict_h5_raw_candidate(
        _queue(),
        observations,
        candidate=candidate,
        point_calibration_hash=_POINT_HASH,
    )
    second = predict_h5_raw_candidate(
        _queue(),
        reversed(observations),
        candidate=candidate,
        point_calibration_hash=_POINT_HASH,
    )

    assert len(first) == 1
    prediction = first[0]
    assert prediction.status == "success"
    assert prediction.raw_speed_kmh == pytest.approx(7.2)
    assert prediction.raw_sigma_kmh is not None
    assert prediction.final_speed_kmh is None
    assert prediction.uncertainty_status == "success"
    assert prediction.covariance_wls_diagnostics is not None
    assert prediction.covariance_wls_diagnostics.weight_sum == pytest.approx(200.0)
    assert prediction.covariance_wls_diagnostics.floor_hit_count == 0
    assert prediction.speed_source_counts == {"interval_regression_covariance_wls": 8}
    assert canonical_hash([row.to_mapping() for row in first]) == canonical_hash(
        [row.to_mapping() for row in second]
    )
    assert all(
        "gt" not in field.name and "truth" not in field.name for field in fields(H5RawPrediction)
    )


def test_h5_ols_and_huber_keep_distinct_uncertainty_contracts() -> None:
    observations = _observations([0.0, 0.2, 0.39, 0.62, 0.79, 1.03, 1.18, 1.43])

    ols = predict_h5_raw_candidate(
        _queue(),
        observations,
        candidate=_candidate("interval_ols_stage_isolated"),
        point_calibration_hash=_POINT_HASH,
    )[0]
    huber = predict_h5_raw_candidate(
        _queue(),
        observations,
        candidate=_candidate("interval_huber_delta0.2"),
        point_calibration_hash=_POINT_HASH,
    )[0]

    assert ols.status == "success"
    assert ols.raw_sigma_kmh is not None
    assert ols.uncertainty_status == "success"
    assert ols.covariance_wls_diagnostics is None
    assert huber.status == "success"
    assert huber.raw_sigma_kmh is None
    assert huber.uncertainty_status == "not_applicable"
    assert huber.uncertainty_reason is None


@pytest.mark.parametrize(
    ("lanes", "reason"),
    ((["1"] * 4 + ["2"] * 4, "mixed_lanes"), ([None] * 8, "unknown_lane")),
)
def test_h5_interval_prediction_rejects_unfrozen_lane_without_truth_fallback(
    lanes: list[str | None],
    reason: str,
) -> None:
    prediction = predict_h5_raw_candidate(
        _queue(),
        _observations([float(index) for index in range(8)], lane_ids=lanes),
        candidate=_candidate("h5_covariance_wls_floor0.01"),
        point_calibration_hash=_POINT_HASH,
    )[0]

    assert prediction.status == "rejected"
    assert prediction.reason == reason
    assert prediction.raw_speed_kmh is None
    assert prediction.uncertainty_status == "not_applicable"


def test_h5_baseline_non_identity_report_preserves_raw_speed_sigma_and_lineage() -> None:
    def report(
        frame_index: int,
        raw_speed: float,
        *,
        support_start: int | None = None,
        support_end: int | None = None,
    ) -> dict[str, Any]:
        raw_sigma = raw_speed / 10.0
        final_speed = 1.5 * raw_speed + 4.0
        return {
            "frame_index": frame_index,
            "active_tracks": [
                {
                    "tracker_id": 7,
                    "lane_id": "1",
                    "physics_valid": True,
                    "raw_position_speed_kmh": raw_speed,
                    "filtered_velocity_speed_kmh": None,
                    "reconstructed_position_speed_kmh": None,
                    "final_speed_kmh": final_speed,
                    "speed_kmh": final_speed,
                    "metric_speed_source": "raw_position",
                    "metric_lineage_valid": True,
                    "metric_lineage_rejection_reason": None,
                    "speed_window_frame_start": (
                        frame_index - 1 if support_start is None else support_start
                    ),
                    "speed_window_frame_end": (frame_index if support_end is None else support_end),
                    "speed_window_duration_s": 1.0 / 30.15,
                    "uncalibrated_speed_kmh": raw_speed,
                    "uncalibrated_speed_uncertainty_kmh": raw_sigma,
                    "speed_uncertainty_kmh": 1.5 * raw_sigma,
                    "speed_calibration_applied": True,
                    "point_calibration_hash": _POINT_HASH,
                }
            ],
        }

    prediction = predict_h5_raw_candidate(
        _queue(frame_start=1, frame_end=2),
        _observations([0.0, 0.2, 0.4]),
        candidate=_candidate("baseline_regression"),
        point_calibration_hash=_POINT_HASH,
        baseline_reports=(report(1, 10.0), report(2, 14.0)),
    )[0]

    assert prediction.status == "success"
    assert prediction.raw_speed_kmh == pytest.approx(12.0)
    assert prediction.raw_sigma_kmh == pytest.approx(1.2)
    assert prediction.final_speed_kmh is None
    assert prediction.raw_estimator == "stage_isolated_raw_position_window_median"
    assert prediction.speed_source_counts == {"raw_position": 2}

    for invalid_report in (
        report(1, 10.0, support_start=-1),
        report(1, 10.0, support_end=2),
    ):
        invalid = predict_h5_raw_candidate(
            _queue(frame_start=1, frame_end=2),
            _observations([0.0, 0.2, 0.4]),
            candidate=_candidate("baseline_regression"),
            point_calibration_hash=_POINT_HASH,
            baseline_reports=(invalid_report, report(2, 14.0)),
        )[0]
        assert invalid.status == "failed"
        assert invalid.reason == "invalid_metric_speed_lineage"


def test_h5_candidate_dispatch_fails_closed() -> None:
    observations = _observations([float(index) for index in range(8)])
    invalid = replace(_candidate("interval_ols_stage_isolated"), candidate_id="unknown")

    with pytest.raises(ValueError, match="frozen H5 candidate"):
        predict_h5_raw_candidate(
            _queue(),
            observations,
            candidate=invalid,
            point_calibration_hash=_POINT_HASH,
        )
    with pytest.raises(ValueError, match="baseline_reports"):
        predict_h5_raw_candidate(
            _queue(),
            observations,
            candidate=_candidate("baseline_regression"),
            point_calibration_hash=_POINT_HASH,
        )
    with pytest.raises(ValueError, match="baseline_reports"):
        predict_h5_raw_candidate(
            _queue(),
            observations,
            candidate=_candidate("interval_ols_stage_isolated"),
            point_calibration_hash=_POINT_HASH,
            baseline_reports=(),
        )
