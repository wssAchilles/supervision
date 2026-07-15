from __future__ import annotations

import numpy as np
import pytest
from domain.motion.router import MotionRouter
from domain.speed.estimator import SpeedEstimator
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    MatchStatus,
    MeasurementLine,
    PredictedCrossingEvent,
    SpeedExperimentProfile,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatcher,
    build_match_metrics,
    build_matching_sensitivity,
    export_legacy_ground_truth_rows,
    predicted_crossing_events_from_frame_reports,
)
from domain.speed.interval_calibration import IntervalCalibration
from domain.speed.trajectory_reconstruction import TrajectoryReconstructor
from domain.speed.view_transformer import ViewTransformer


def truth(**overrides: object) -> SpeedGroundTruthEvent:
    values: dict[str, object] = {
        "dataset_id": "brno",
        "clip": "session1_left.mp4",
        "camera_id": "session1_left",
        "measurement_id": "car-1",
        "measurement_line": "exit",
        "lane_id": "1",
        "timestamp_s": 10.0,
        "frame_index": 500,
        "class_name": "car",
        "gt_speed_kmh": 50.0,
        "source": "lidar_optical_gate",
        "confidence": 1.0,
    }
    values.update(overrides)
    return SpeedGroundTruthEvent(**values)  # type: ignore[arg-type]


def prediction(**overrides: object) -> PredictedCrossingEvent:
    values: dict[str, object] = {
        "clip": "session1_left.mp4",
        "camera_id": "session1_left",
        "measurement_line": "exit",
        "tracker_id": 7,
        "timestamp_s": 10.1,
        "frame_index": 505,
        "class_name": "car",
        "lane_id": "1",
        "predicted_speed_kmh": 52.0,
        "speed_uncertainty_kmh": 2.0,
        "speed_confidence": 0.9,
    }
    values.update(overrides)
    return PredictedCrossingEvent(**values)  # type: ignore[arg-type]


def test_ground_truth_supports_interval_and_anchor_bbox_with_frame_anchor() -> None:
    event = truth(
        timestamp_s=None,
        frame_index=71,
        frame_start=71,
        frame_end=111,
        anchor_bbox_xyxy=(1632.0, 930.0, 1738.0, 965.0),
        eligible_group="utfpr_radar",
    )

    assert event.frame_start == 71
    assert event.frame_end == 111
    assert event.anchor_bbox_xyxy == (1632.0, 930.0, 1738.0, 965.0)
    assert event.eligible_group == "utfpr_radar"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"frame_start": 71}, "frame_start and frame_end"),
        ({"frame_end": 111}, "frame_start and frame_end"),
        ({"frame_start": 111, "frame_end": 71}, "frame_end"),
        (
            {"frame_index": None, "anchor_bbox_xyxy": (0.0, 0.0, 1.0, 1.0)},
            "frame_index",
        ),
        ({"anchor_bbox_xyxy": (0.0, 0.0, 0.0, 1.0)}, "positive area"),
        ({"anchor_bbox_xyxy": (0.0, 0.0, float("nan"), 1.0)}, "finite"),
    ],
)
def test_ground_truth_rejects_invalid_interval_or_anchor_bbox(
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        truth(**overrides)


def test_ground_truth_association_validates_status_contract() -> None:
    association = GroundTruthAssociation(
        dataset_id="utfpr",
        clip="set01_video01",
        camera_id="utfpr_set01",
        measurement_id="Set01:set01_video01:1",
        status=AssociationStatus.ASSOCIATED,
        tracker_id=7,
        spatial_compatible=True,
        temporal_overlap_frames=20,
    )

    assert association.status is AssociationStatus.ASSOCIATED
    with pytest.raises(ValueError, match="tracker_id"):
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="set01_video01",
            camera_id="utfpr_set01",
            measurement_id="missing-track",
            status=AssociationStatus.ASSOCIATED,
            spatial_compatible=True,
            temporal_overlap_frames=20,
        )
    with pytest.raises(ValueError, match="exclusion_reason"):
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="set01_video01",
            camera_id="utfpr_set01",
            measurement_id="ambiguous",
            status=AssociationStatus.AMBIGUOUS,
        )
    with pytest.raises(ValueError, match="must not set tracker_id"):
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="set01_video01",
            camera_id="utfpr_set01",
            measurement_id="unmatched",
            status=AssociationStatus.UNMATCHED,
            tracker_id=7,
            exclusion_reason="no_candidate",
        )


def test_matcher_pairs_compatible_events_once() -> None:
    result = SpeedGroundTruthMatcher(max_time_diff_s=0.5).match(
        [truth(eligible_group="utfpr_radar")],
        [prediction()],
        run_id="run-1",
    )

    assert len(result) == 1
    assert result[0].status is MatchStatus.MATCHED
    assert result[0].measurement_id == "car-1"
    assert result[0].tracker_id == 7
    assert result[0].time_delta_s == 0.1
    assert result[0].eligible_group == "utfpr_radar"


def test_matcher_excludes_ambiguous_and_reports_unmatched_prediction() -> None:
    result = SpeedGroundTruthMatcher(max_time_diff_s=0.5, ambiguity_margin_s=0.05).match(
        [truth()],
        [prediction(timestamp_s=9.99, tracker_id=8), prediction(timestamp_s=10.01)],
        run_id="run-1",
    )

    assert [item.status for item in result].count(MatchStatus.AMBIGUOUS) == 1
    assert [item.status for item in result].count(MatchStatus.UNMATCHED_PREDICTION) == 2


def test_matcher_rejects_lane_class_and_time_mismatches() -> None:
    result = SpeedGroundTruthMatcher(max_time_diff_s=0.5).match(
        [truth()],
        [
            prediction(lane_id="2"),
            prediction(class_name="person"),
            prediction(timestamp_s=11.0),
        ],
        run_id="run-1",
    )

    assert [item.status for item in result].count(MatchStatus.UNMATCHED_TRUTH) == 1
    assert [item.status for item in result].count(MatchStatus.UNMATCHED_PREDICTION) == 3


def test_matcher_accepts_any_official_ground_truth_lane_candidate() -> None:
    result = SpeedGroundTruthMatcher().match(
        [truth(lane_id="1|2")],
        [prediction(lane_id="2")],
        run_id="run-1",
    )

    assert result[0].status is MatchStatus.MATCHED


def test_matcher_maximizes_one_to_one_matches_before_time_cost() -> None:
    result = SpeedGroundTruthMatcher(max_time_diff_s=0.5).match(
        [truth(measurement_id="t1", timestamp_s=0.0), truth(measurement_id="t2", timestamp_s=0.2)],
        [prediction(tracker_id=1, timestamp_s=0.1), prediction(tracker_id=2, timestamp_s=-0.4)],
        run_id="run-1",
    )

    matched = [item for item in result if item.status is MatchStatus.MATCHED]
    assert [(item.measurement_id, item.tracker_id) for item in matched] == [
        ("t1", 2),
        ("t2", 1),
    ]


def test_match_metrics_and_legacy_rows_share_matched_events() -> None:
    matches = SpeedGroundTruthMatcher().match(
        [
            truth(eligible_group="utfpr_radar"),
            truth(
                measurement_id="car-2",
                timestamp_s=20.0,
                gt_speed_kmh=40.0,
                eligible_group="utfpr_radar",
            ),
        ],
        [prediction(), prediction(tracker_id=9, timestamp_s=20.1, predicted_speed_kmh=38.0)],
        run_id="run-1",
    )

    metrics = build_match_metrics(matches)
    rows = export_legacy_ground_truth_rows(matches, frame_window=5)

    assert metrics["matched_count"] == 2
    assert metrics["speed_mae_kmh"] == 2.0
    assert metrics["speed_rmse_kmh"] == 2.0
    assert metrics["p90_interval_coverage"] == 1.0
    assert metrics["uncertainty_calibration_ratio"] == 1.0
    assert metrics["valid_prediction_coverage"] == 1.0
    assert metrics["rejection_rate"] == 0.0
    assert metrics["eligible_truth_count"] == 2
    assert metrics["eligible_truth_coverage"] == 1.0
    assert len(rows) == 2
    assert rows[0]["frame_start"] == 500
    assert rows[0]["frame_end"] == 510


def test_match_metrics_apply_profile_interval_calibration() -> None:
    matches = SpeedGroundTruthMatcher().match(
        [truth(gt_speed_kmh=50.0)],
        [prediction(predicted_speed_kmh=52.0, speed_uncertainty_kmh=1.0)],
        run_id="run-1",
    )

    uncalibrated = build_match_metrics(matches)
    calibrated = build_match_metrics(
        matches,
        interval_calibration=IntervalCalibration(
            p50_radius=1.0,
            p90_radius=2.5,
        ),
    )

    assert uncalibrated["p90_interval_coverage"] == 0.0
    assert calibrated["p50_interval_coverage"] == 0.0
    assert calibrated["p90_interval_coverage"] == 1.0
    assert calibrated["mean_interval_width_kmh"] == 5.0


def test_matching_sensitivity_reports_fixed_thresholds() -> None:
    rows = build_matching_sensitivity(
        [truth()],
        [prediction(timestamp_s=10.4)],
        run_id="run-1",
    )

    assert [row["max_time_diff_s"] for row in rows] == [0.25, 0.5, 1.0]
    assert [row["matched_count"] for row in rows] == [0, 1, 1]


def test_experiment_profiles_are_fixed_and_full_is_default() -> None:
    assert SpeedExperimentProfile.default().name == "full"
    assert SpeedExperimentProfile.named("baseline_regression").use_kalman is False
    assert SpeedExperimentProfile.named("kalman").use_kalman is True
    assert SpeedExperimentProfile.named("adaptive_fusion").use_adaptive_fusion is True
    assert SpeedExperimentProfile.named("adaptive_fusion").use_trajectory_reconstruction is False
    assert SpeedExperimentProfile.named("full").use_tracklet_reassociation is True


def test_speed_estimator_profile_controls_kalman_stage() -> None:
    motion_profile = MotionRouter().route_class(2)
    baseline = SpeedEstimator(
        ViewTransformer(np.eye(3)),
        experiment_profile=SpeedExperimentProfile.named("baseline_regression"),
    )
    kalman = SpeedEstimator(
        ViewTransformer(np.eye(3)),
        experiment_profile=SpeedExperimentProfile.named("kalman"),
    )

    for estimator in (baseline, kalman):
        estimator.update(1, (0.0, 0.0), 0.0, motion_profile=motion_profile)
        estimator.update(1, (10.0, 0.0), 1.0, motion_profile=motion_profile)

    assert baseline._kalman_filters == {}
    assert kalman._kalman_filters


def test_legacy_kalman_rejects_invalid_covariance_before_state_mutation() -> None:
    motion_profile = MotionRouter().route_class(2)
    estimator = SpeedEstimator(
        ViewTransformer(np.eye(3)),
        experiment_profile=SpeedExperimentProfile.named("kalman"),
    )

    with pytest.raises(ValueError, match="shape"):
        estimator.update(
            1,
            (0.0, 0.0),
            0.0,
            motion_profile=motion_profile,
            legacy_kalman_measurement_covariance_m2=[[1.0]],
        )

    assert estimator._histories == {}
    assert estimator._kalman_filters == {}


def test_legacy_kalman_invalid_covariance_keeps_same_frame_retryable() -> None:
    motion_profile = MotionRouter().route_class(2)
    estimator = SpeedEstimator(
        ViewTransformer(np.eye(3)),
        experiment_profile=SpeedExperimentProfile.named("kalman"),
    )
    covariance = [[0.04, 0.0], [0.0, 0.04]]
    estimator.update(
        1,
        (0.0, 0.0),
        0.0,
        motion_profile=motion_profile,
        legacy_kalman_measurement_covariance_m2=covariance,
    )

    with pytest.raises(ValueError, match="shape"):
        estimator.update(
            1,
            (10.0, 0.0),
            1.0,
            motion_profile=motion_profile,
            legacy_kalman_measurement_covariance_m2=[[1.0]],
        )

    assert (
        estimator.update(
            1,
            (10.0, 0.0),
            1.0,
            motion_profile=motion_profile,
            legacy_kalman_measurement_covariance_m2=covariance,
        )
        is not None
    )


def test_trajectory_profile_reports_disabled_offline_stages() -> None:
    profile = SpeedExperimentProfile.named("baseline_regression")

    updated = TrajectoryReconstructor().reconstruct_reports([], experiment_profile=profile)

    assert updated == []
    assert TrajectoryReconstructor().stage_status(profile) == {
        "trajectory_reconstruction": False,
        "fill_short_gaps": False,
        "imm_smoothing": False,
        "tracklet_reassociation": False,
        "confidence_calibration": False,
    }


def test_non_full_profile_does_not_run_offline_trajectory_reconstruction() -> None:
    reports = [
        {
            "frame_index": index,
            "timestamp_sec": float(index),
            "active_tracks": [
                {
                    "tracker_id": 1,
                    "class_id": 2,
                    "speed_kmh": 5.0,
                    "ground_x_m": float(index) * 10.0,
                    "ground_y_m": 0.0,
                }
            ],
        }
        for index in range(3)
    ]

    updated = TrajectoryReconstructor().reconstruct_reports(
        reports,
        experiment_profile=SpeedExperimentProfile.named("adaptive_fusion"),
    )

    assert updated == reports


def test_frame_reports_create_one_interpolated_crossing_event_per_track() -> None:
    reports = [
        {
            "frame_index": 0,
            "timestamp_sec": 0.0,
            "active_tracks": [
                {
                    "tracker_id": 7,
                    "class_name": "car",
                    "xyxy": [-1.0, -2.0, 1.0, 0.0],
                    "speed_kmh": 34.0,
                    "speed_uncertainty_kmh": 2.0,
                    "speed_confidence": 0.8,
                    "physics_valid": True,
                }
            ],
        },
        {
            "frame_index": 10,
            "timestamp_sec": 1.0,
            "active_tracks": [
                {
                    "tracker_id": 7,
                    "class_name": "car",
                    "xyxy": [-1.0, 8.0, 1.0, 10.0],
                    "speed_kmh": 36.0,
                    "speed_uncertainty_kmh": 2.0,
                    "speed_confidence": 0.9,
                    "physics_valid": True,
                }
            ],
        },
    ]

    events = predicted_crossing_events_from_frame_reports(
        reports,
        clip="clip.mp4",
        camera_id="camera-a",
        lines=[MeasurementLine("exit", (-10.0, 5.0), (10.0, 5.0))],
    )

    assert len(events) == 1
    assert events[0].tracker_id == 7
    assert events[0].timestamp_s == 0.5
    assert events[0].frame_index == 5
    assert events[0].predicted_speed_kmh == 35.0
