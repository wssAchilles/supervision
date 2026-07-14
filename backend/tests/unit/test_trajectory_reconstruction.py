from __future__ import annotations

import random

import numpy as np
import pytest
from domain.speed.stability import SpeedStabilityMetrics
from domain.speed.trajectory_reconstruction import TrajectoryPoint, TrajectoryReconstructor


def test_reconstruction_stabilizes_uniform_vehicle_with_position_jitter() -> None:
    rng = random.Random(31)
    reconstructor = TrajectoryReconstructor()
    target_speed_mps = 12.0
    points = [
        TrajectoryPoint(
            report_index=frame_index,
            timestamp_sec=frame_index / 30.0,
            world_x=target_speed_mps * frame_index / 30.0 + rng.uniform(-0.45, 0.45),
            world_y=rng.uniform(-0.10, 0.10),
            raw_speed_kmh=None,
        )
        for frame_index in range(120)
    ]

    reconstructed = reconstructor.reconstruct_track(points, class_id=2)
    speeds = [
        float(item["speed_kmh"]) for item in reconstructed if item.get("speed_kmh") is not None
    ]

    assert speeds[-1] == pytest.approx(target_speed_mps * 3.6, abs=3.0)
    assert reconstructed[-1]["speed_cv"] is not None
    assert float(reconstructed[-1]["speed_cv"]) < 0.12
    assert reconstructed[-1]["stability_label"] == "stable"


def test_reconstruction_repairs_short_outlier_jump_without_polluting_speed() -> None:
    reconstructor = TrajectoryReconstructor()
    target_speed_mps = 1.4
    points: list[TrajectoryPoint] = []
    for frame_index in range(90):
        timestamp = frame_index / 30.0
        jump = 20.0 if 42 <= frame_index <= 44 else 0.0
        points.append(
            TrajectoryPoint(
                report_index=frame_index,
                timestamp_sec=timestamp,
                world_x=target_speed_mps * timestamp + jump,
                world_y=0.0,
                raw_speed_kmh=None,
            )
        )

    reconstructed = reconstructor.reconstruct_track(points, class_id=0)
    speeds = [
        float(item["speed_kmh"]) for item in reconstructed if item.get("speed_kmh") is not None
    ]

    assert speeds[-1] == pytest.approx(target_speed_mps * 3.6, abs=0.8)
    assert max(speeds[35:50]) < 10.0
    assert float(reconstructed[-1]["speed_cv"]) < 0.18


def test_reconstruction_rewrites_frame_reports_with_stability_fields() -> None:
    reconstructor = TrajectoryReconstructor()
    reports = []
    for frame_index in range(60):
        timestamp = frame_index / 30.0
        reports.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": timestamp,
                "active_tracks": [
                    {
                        "tracker_id": 9,
                        "class_id": 2,
                        "speed_kmh": 55.0 if frame_index % 2 == 0 else 35.0,
                        "ground_x_m": 10.0 * timestamp,
                        "ground_y_m": 0.0,
                    }
                ],
            }
        )

    updated = reconstructor.reconstruct_reports(reports)
    track = updated[-1]["active_tracks"][0]

    assert track["raw_speed_kmh"] == 35.0
    assert track["speed_stability_score"] is not None
    assert track["speed_cv"] is not None
    assert track["speed_confidence"] is not None
    assert track["speed_uncertainty_kmh"] is not None
    assert track["speed_confidence_interval_kmh"] is not None
    assert track["physics_confidence"] is not None
    assert track["stability_label"] in {"stable", "variable"}


def test_reconstruction_applies_tracklet_reassociation_summary_and_fields() -> None:
    reports = [
        {
            "frame_index": 0,
            "timestamp_sec": 0.0,
            "active_tracks": [
                {
                    "tracker_id": 1,
                    "class_id": 2,
                    "class_name": "car",
                    "speed_kmh": 36.0,
                    "ground_x_m": 0.0,
                    "ground_y_m": 0.0,
                    "velocity_x_mps": 10.0,
                    "velocity_y_mps": 0.0,
                    "heading_deg": 0.0,
                    "plane_id": "lane_1",
                    "id_switch_risk": 0.0,
                },
            ],
        },
        {
            "frame_index": 1,
            "timestamp_sec": 1.0,
            "active_tracks": [
                {
                    "tracker_id": 1,
                    "class_id": 2,
                    "class_name": "car",
                    "speed_kmh": 36.0,
                    "ground_x_m": 10.0,
                    "ground_y_m": 0.0,
                    "velocity_x_mps": 10.0,
                    "velocity_y_mps": 0.0,
                    "heading_deg": 0.0,
                    "plane_id": "lane_1",
                    "id_switch_risk": 0.0,
                },
            ],
        },
        {"frame_index": 2, "timestamp_sec": 2.0, "active_tracks": []},
        {
            "frame_index": 3,
            "timestamp_sec": 3.0,
            "active_tracks": [
                {
                    "tracker_id": 9,
                    "class_id": 2,
                    "class_name": "car",
                    "speed_kmh": 36.0,
                    "ground_x_m": 30.0,
                    "ground_y_m": 0.0,
                    "velocity_x_mps": 10.0,
                    "velocity_y_mps": 0.0,
                    "heading_deg": 0.0,
                    "plane_id": "lane_1",
                    "id_switch_risk": 0.0,
                },
            ],
        },
        {
            "frame_index": 4,
            "timestamp_sec": 4.0,
            "active_tracks": [
                {
                    "tracker_id": 9,
                    "class_id": 2,
                    "class_name": "car",
                    "speed_kmh": 36.0,
                    "ground_x_m": 40.0,
                    "ground_y_m": 0.0,
                    "velocity_x_mps": 10.0,
                    "velocity_y_mps": 0.0,
                    "heading_deg": 0.0,
                    "plane_id": "lane_1",
                    "id_switch_risk": 0.0,
                },
            ],
        },
    ]

    updated = TrajectoryReconstructor().reconstruct_reports(reports)
    relinked = updated[3]["active_tracks"][0]
    summary = updated[-1]["tracklet_reassociation_summary"]

    assert summary["relinked_count"] == 1
    assert relinked["tracklet_relinked"] is True
    assert relinked["tracklet_parent_id"] == 1
    assert relinked["tracklet_relink_reason"] == "bev_kinematic_reconnect"
    assert relinked["recovery_score"] >= 0.62
    assert relinked["speed_source"] == "tracklet_reassociated_bev_kinematic"
    assert relinked["speed_uncertainty_kmh"] >= 3.0


def test_stable_reconstructed_pedestrian_speed_remains_physics_valid() -> None:
    reconstructor = TrajectoryReconstructor()
    reports = []
    for frame_index in range(60):
        timestamp = frame_index / 25.0
        reports.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": timestamp,
                "active_tracks": [
                    {
                        "tracker_id": 40,
                        "class_id": 0,
                        "class_name": "person",
                        "speed_kmh": 5.0,
                        "speed_confidence": 0.72,
                        "speed_uncertainty_kmh": 0.8,
                        "physics_valid": True,
                        "quality_label": "stable",
                        "ground_x_m": 1.4 * timestamp,
                        "ground_y_m": 0.0,
                        "calibration_confidence": 0.25,
                        "contact_confidence": 0.72,
                        "tracking_confidence": 0.85,
                        "occlusion_confidence": 0.9,
                    }
                ],
            }
        )

    updated = reconstructor.reconstruct_reports(reports)
    track = updated[-1]["active_tracks"][0]

    assert track["speed_kmh"] == pytest.approx(5.04, abs=0.8)
    assert track["quality_label"] == "stable"
    assert track["physics_valid"] is True
    assert track["confidence_rejection_reason"] is None


def test_variable_reconstructed_pedestrian_speed_with_bounded_uncertainty_is_displayable() -> None:
    result = TrajectoryReconstructor._point_result(
        TrajectoryPoint(
            report_index=438,
            timestamp_sec=17.52,
            world_x=1.0,
            world_y=2.0,
            raw_speed_kmh=7.6,
            speed_confidence=0.72,
            speed_uncertainty_kmh=2.5,
            calibration_confidence=0.716667,
            contact_confidence=0.5202,
            tracking_confidence=1.0,
            occlusion_confidence=1.0,
        ),
        0,
        1.0,
        2.0,
        velocity=np.array([2.0, 0.0]),
        speed_kmh=7.6,
        acceleration=None,
        metrics=SpeedStabilityMetrics(
            speed_stability_score=0.39,
            speed_cv=0.33,
            max_speed_jump_kmh=3.0,
            speed_jump_p95_kmh=2.0,
            acceleration_p95_mps2=4.0,
            jerk_p95_mps3=5.0,
            stability_label="unstable_observation",
        ),
    )

    assert result["physics_confidence"] < 0.2
    assert result["physics_valid"] is True
    assert result["quality_label"] == "variable"
    assert result["rejection_reason"] is None
    assert result["confidence_rejection_reason"] is None


def test_pedestrian_speed_with_wide_rts_uncertainty_remains_displayable() -> None:
    result = TrajectoryReconstructor._point_result(
        TrajectoryPoint(
            report_index=24,
            timestamp_sec=0.96,
            world_x=1.0,
            world_y=2.0,
            raw_speed_kmh=9.6,
            speed_confidence=0.33,
            speed_uncertainty_kmh=12.9,
            calibration_confidence=0.65,
            contact_confidence=0.324,
            tracking_confidence=1.0,
            occlusion_confidence=1.0,
        ),
        0,
        1.0,
        2.0,
        velocity=np.array([2.6667, 0.0]),
        speed_kmh=9.6,
        acceleration=None,
        metrics=SpeedStabilityMetrics(
            speed_stability_score=0.27,
            speed_cv=0.92,
            max_speed_jump_kmh=1.7,
            speed_jump_p95_kmh=1.7,
            acceleration_p95_mps2=4.0,
            jerk_p95_mps3=5.0,
            stability_label="unstable_observation",
        ),
    )

    assert result["physics_confidence"] < 0.2
    assert result["physics_valid"] is True
    assert result["quality_label"] == "variable"
    assert result["speed_uncertainty_kmh"] == pytest.approx(18.705)
    assert result["confidence_rejection_reason"] is None


def test_reconstructed_pedestrian_speed_is_capped_to_display_range() -> None:
    result = TrajectoryReconstructor._point_result(
        TrajectoryPoint(
            report_index=31,
            timestamp_sec=1.24,
            world_x=1.0,
            world_y=2.0,
            raw_speed_kmh=24.0,
            speed_confidence=0.72,
            speed_uncertainty_kmh=6.0,
            calibration_confidence=0.65,
            contact_confidence=0.52,
            tracking_confidence=1.0,
            occlusion_confidence=1.0,
        ),
        0,
        1.0,
        2.0,
        velocity=np.array([6.6667, 0.0]),
        speed_kmh=24.0,
        acceleration=None,
        metrics=SpeedStabilityMetrics(
            speed_stability_score=0.42,
            speed_cv=0.2,
            max_speed_jump_kmh=2.0,
            speed_jump_p95_kmh=2.0,
            acceleration_p95_mps2=4.0,
            jerk_p95_mps3=5.0,
            stability_label="stable",
        ),
    )

    assert result["speed_kmh"] == 18.0
    assert result["physics_valid"] is True
    assert result["confidence_rejection_reason"] is None


def test_stable_reconstructed_vehicle_speed_with_low_physics_confidence_is_displayable() -> None:
    reconstructor = TrajectoryReconstructor()
    reports = []
    for frame_index in range(60):
        timestamp = frame_index / 25.0
        reports.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": timestamp,
                "active_tracks": [
                    {
                        "tracker_id": 41,
                        "class_id": 2,
                        "class_name": "car",
                        "speed_kmh": 18.0,
                        "speed_confidence": 0.72,
                        "speed_uncertainty_kmh": 1.8,
                        "physics_valid": True,
                        "quality_label": "stable",
                        "ground_x_m": 5.0 * timestamp,
                        "ground_y_m": 0.0,
                        "calibration_confidence": 0.08,
                        "contact_confidence": 0.72,
                        "tracking_confidence": 0.85,
                        "occlusion_confidence": 0.9,
                    }
                ],
            }
        )

    updated = reconstructor.reconstruct_reports(reports)
    track = updated[-1]["active_tracks"][0]

    assert track["quality_label"] == "stable"
    assert track["physics_confidence"] < 0.2
    assert track["physics_valid"] is True
    assert track["confidence_rejection_reason"] is None
    assert track["speed_source"] == "fixed_lag_rts_refined"
    assert track["speed_validity_score"] > 0.0


def test_reconstructed_vehicle_speed_above_hard_profile_limit_stays_invalid() -> None:
    result = TrajectoryReconstructor._point_result(
        TrajectoryPoint(
            report_index=12,
            timestamp_sec=0.48,
            world_x=1.0,
            world_y=2.0,
            raw_speed_kmh=190.0,
            speed_confidence=0.72,
            speed_uncertainty_kmh=4.0,
            calibration_confidence=0.9,
            contact_confidence=0.8,
            tracking_confidence=0.9,
            occlusion_confidence=0.9,
        ),
        2,
        1.0,
        2.0,
        velocity=np.array([52.8, 0.0]),
        speed_kmh=190.0,
        acceleration=None,
        metrics=SpeedStabilityMetrics(
            speed_stability_score=0.95,
            speed_cv=0.02,
            max_speed_jump_kmh=1.0,
            speed_jump_p95_kmh=1.0,
            acceleration_p95_mps2=1.0,
            jerk_p95_mps3=1.0,
            stability_label="stable",
        ),
    )

    assert result["speed_kmh"] == pytest.approx(190.0)
    assert result["physics_valid"] is False
    assert result["rejection_reason"] == "class_speed_limit"
    assert result["confidence_rejection_reason"] is None


def test_stable_vehicle_rts_posterior_recovers_low_realtime_confidence() -> None:
    result = TrajectoryReconstructor._point_result(
        TrajectoryPoint(
            report_index=42,
            timestamp_sec=1.68,
            world_x=1.0,
            world_y=2.0,
            raw_speed_kmh=None,
            speed_confidence=0.05,
            speed_uncertainty_kmh=42.0,
            calibration_confidence=0.55,
            contact_confidence=0.612,
            tracking_confidence=1.0,
            occlusion_confidence=1.0,
            reconstructed=True,
        ),
        2,
        1.0,
        2.0,
        velocity=np.array([8.3333, 0.0]),
        speed_kmh=30.0,
        acceleration=None,
        metrics=SpeedStabilityMetrics(
            speed_stability_score=0.96,
            speed_cv=0.04,
            max_speed_jump_kmh=2.0,
            speed_jump_p95_kmh=1.5,
            acceleration_p95_mps2=1.0,
            jerk_p95_mps3=1.0,
            stability_label="stable",
        ),
    )

    assert result["speed_confidence"] > 0.45
    assert result["speed_uncertainty_kmh"] < 5.0
    assert result["physics_valid"] is True
    assert result["speed_source"] == "fixed_lag_rts_backfill"


def test_low_speed_vehicle_crawl_uses_absolute_jitter_gate() -> None:
    result = TrajectoryReconstructor._point_result(
        TrajectoryPoint(
            report_index=9,
            timestamp_sec=0.36,
            world_x=1.0,
            world_y=2.0,
            raw_speed_kmh=None,
            speed_confidence=0.05,
            speed_uncertainty_kmh=60.9,
            calibration_confidence=0.55,
            contact_confidence=0.612,
            tracking_confidence=1.0,
            occlusion_confidence=1.0,
            reconstructed=True,
        ),
        2,
        1.0,
        2.0,
        velocity=np.array([0.7, 0.0]),
        speed_kmh=2.52,
        acceleration=None,
        metrics=SpeedStabilityMetrics(
            speed_stability_score=0.43,
            speed_cv=0.5,
            max_speed_jump_kmh=0.1,
            speed_jump_p95_kmh=0.1,
            acceleration_p95_mps2=0.8,
            jerk_p95_mps3=1.0,
            stability_label="unstable_observation",
        ),
    )

    assert result["speed_uncertainty_kmh"] < 4.0
    assert result["physics_valid"] is True
    assert result["quality_label"] == "variable"
    assert result["rejection_reason"] is None


def test_short_two_frame_pedestrian_track_gets_bootstrap_speed() -> None:
    reconstructor = TrajectoryReconstructor()
    reports = []
    for frame_index in (18, 19):
        timestamp = frame_index / 25.0
        reports.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": timestamp,
                "active_tracks": [
                    {
                        "tracker_id": 17,
                        "class_id": 0,
                        "class_name": "person",
                        "speed_kmh": None,
                        "physics_valid": False,
                        "quality_label": "geometry_invalid",
                        "rejection_reason": "far_field_perspective_rejected",
                        "ground_x_m": 6.5 + (frame_index - 18) * 0.015,
                        "ground_y_m": 39.4,
                        "calibration_confidence": 0.72,
                        "contact_confidence": 0.55,
                        "tracking_confidence": 1.0,
                        "occlusion_confidence": 1.0,
                    }
                ],
            }
        )

    updated = reconstructor.reconstruct_reports(reports)

    for report in updated:
        track = report["active_tracks"][0]
        assert track["speed_kmh"] is not None
        assert track["physics_valid"] is True
        assert track["quality_label"] == "variable"
        assert track["stability_label"] == "short_track_bootstrap"
        assert track["reconstructed"] is True
        assert track["rejection_reason"] is None


def test_low_speed_stable_pedestrian_allows_absolute_uncertainty_gate() -> None:
    result = TrajectoryReconstructor._point_result(
        TrajectoryPoint(
            report_index=716,
            timestamp_sec=28.64,
            world_x=1.0,
            world_y=2.0,
            raw_speed_kmh=0.66,
            speed_confidence=0.72,
            speed_uncertainty_kmh=0.5,
            calibration_confidence=0.716667,
            contact_confidence=0.414894,
            tracking_confidence=1.0,
            occlusion_confidence=1.0,
            reconstructed=True,
        ),
        0,
        1.0,
        2.0,
        velocity=np.array([0.1833, 0.0]),
        speed_kmh=0.66,
        acceleration=None,
        metrics=SpeedStabilityMetrics(
            speed_stability_score=0.99,
            speed_cv=0.0,
            max_speed_jump_kmh=0.0,
            speed_jump_p95_kmh=0.0,
            acceleration_p95_mps2=0.0,
            jerk_p95_mps3=0.0,
            stability_label="stable",
        ),
    )

    assert result["physics_valid"] is True
    assert result["quality_label"] == "stable"
    assert result["confidence_rejection_reason"] is None


def test_reconstruction_keeps_reused_tracker_id_classes_separate() -> None:
    reconstructor = TrajectoryReconstructor()
    reports = []
    for frame_index in range(12):
        timestamp = frame_index / 25.0
        class_id = 1 if frame_index < 8 else 0
        reports.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": timestamp,
                "active_tracks": [
                    {
                        "tracker_id": 20,
                        "class_id": class_id,
                        "class_name": "bicycle" if class_id == 1 else "person",
                        "speed_kmh": 1.8,
                        "speed_confidence": 0.72,
                        "speed_uncertainty_kmh": 0.5,
                        "physics_valid": class_id == 1,
                        "quality_label": "stable",
                        "ground_x_m": 13.0 + 0.012 * frame_index,
                        "ground_y_m": 39.0 + 0.016 * frame_index,
                        "calibration_confidence": 0.716667,
                        "contact_confidence": 0.20433 if class_id == 0 else 0.72,
                        "tracking_confidence": 1.0,
                        "occlusion_confidence": 1.0,
                    }
                ],
            }
        )

    updated = reconstructor.reconstruct_reports(reports)
    person_track = updated[-1]["active_tracks"][0]

    assert person_track["class_id"] == 0
    assert person_track["physics_valid"] is True
    assert person_track["confidence_rejection_reason"] is None


def test_reconstruction_marks_missing_short_gap_as_reconstructed() -> None:
    reconstructor = TrajectoryReconstructor()
    reports = []
    for frame_index in range(20):
        timestamp = frame_index / 10.0
        active_tracks = []
        if frame_index not in {9, 10}:
            active_tracks.append(
                {
                    "tracker_id": 13,
                    "class_id": 2,
                    "speed_kmh": 36.0,
                    "ground_x_m": 10.0 * timestamp,
                    "ground_y_m": 0.0,
                }
            )
        reports.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": timestamp,
                "active_tracks": active_tracks,
            }
        )

    updated = reconstructor.reconstruct_reports(reports)

    gap_tracks = [
        track
        for frame_index in (9, 10)
        for track in updated[frame_index]["active_tracks"]
        if track["tracker_id"] == 13
    ]
    assert len(gap_tracks) == 2
    assert all(track["reconstructed"] is True for track in gap_tracks)
    assert all(track["speed_confidence"] is not None for track in gap_tracks)
    assert all(track["speed_uncertainty_kmh"] is not None for track in gap_tracks)
    assert updated[-1]["trajectory_diagnostics"]["reconstructed_ratio"] > 0.0
    assert updated[-1]["trajectory_diagnostics"]["track_fragmentation_count"] >= 1
    assert "low_confidence_ratio" in updated[-1]["trajectory_diagnostics"]


def test_gap_fill_uses_source_frame_index_and_rejects_gap_over_three_frames() -> None:
    reports = []
    for report_index, frame_index in enumerate((0, 1, 50, 51)):
        active_tracks = []
        if report_index != 2:
            active_tracks.append(
                {
                    "tracker_id": 31,
                    "class_id": 2,
                    "speed_kmh": 36.0,
                    "ground_x_m": frame_index / 3.0,
                    "ground_y_m": 0.0,
                    "lane_id": "1",
                    "world_position_covariance": [[0.04, 0.0], [0.0, 0.09]],
                    "detection_confidence": 0.8,
                    "measurement_confidence": 1.0,
                }
            )
        reports.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": frame_index / 30.0,
                "active_tracks": active_tracks,
            }
        )

    updated = TrajectoryReconstructor().reconstruct_reports(reports)

    assert updated[2]["active_tracks"] == []


def test_gap_fill_rejects_lane_transition() -> None:
    reports = []
    for frame_index in range(5):
        active_tracks = []
        if frame_index != 2:
            active_tracks.append(
                {
                    "tracker_id": 32,
                    "class_id": 2,
                    "speed_kmh": 18.0,
                    "ground_x_m": frame_index / 6.0,
                    "ground_y_m": 0.0,
                    "lane_id": "1" if frame_index < 2 else "2",
                    "world_position_covariance": [[0.04, 0.0], [0.0, 0.09]],
                    "detection_confidence": 0.8,
                    "measurement_confidence": 1.0,
                }
            )
        reports.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": frame_index / 30.0,
                "active_tracks": active_tracks,
            }
        )

    updated = TrajectoryReconstructor().reconstruct_reports(reports)

    assert updated[2]["active_tracks"] == []


def test_gap_fill_interpolates_v2_lineage_and_preserves_zero_confidence() -> None:
    reports = []
    for frame_index in range(20):
        active_tracks = []
        if frame_index != 9:
            is_left = frame_index == 8
            is_right = frame_index == 10
            active_tracks.append(
                {
                    "tracker_id": 33,
                    "class_id": 2,
                    "speed_kmh": 36.0,
                    "ground_x_m": frame_index / 3.0,
                    "ground_y_m": 0.0,
                    "lane_id": "1",
                    "world_position_covariance": (
                        [[1.0, 0.0], [0.0, 3.0]]
                        if is_left
                        else [[3.0, 2.0], [2.0, 5.0]]
                        if is_right
                        else [[0.04, 0.0], [0.0, 0.09]]
                    ),
                    "detection_confidence": 0.0 if is_left else 1.0 if is_right else 0.8,
                    "measurement_confidence": 1.0,
                    "calibration_confidence": 0.0 if is_left else 1.0,
                    "contact_confidence": 0.0 if is_left else 1.0,
                    "tracking_confidence": 0.0 if is_left else 1.0,
                    "occlusion_confidence": 0.0 if is_left else 1.0,
                }
            )
        reports.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": frame_index / 30.0,
                "active_tracks": active_tracks,
            }
        )

    updated = TrajectoryReconstructor().reconstruct_reports(reports)

    left = updated[8]["active_tracks"][0]
    gap = updated[9]["active_tracks"][0]
    assert left["detection_confidence"] == 0.0
    assert left["calibration_confidence"] == 0.0
    assert left["contact_confidence"] == 0.0
    assert left["tracking_confidence"] == 0.0
    assert left["occlusion_confidence"] == 0.0
    assert gap["reconstructed"] is True
    assert gap["lane_id"] == "1"
    assert gap["world_position_covariance"] == [[2.0, 1.0], [1.0, 4.0]]
    assert gap["position_covariance"] == [[2.0, 1.0], [1.0, 4.0]]
    assert gap["detection_confidence"] == 0.5
    assert gap["confidence"] == 0.5
    assert gap["measurement_confidence"] == 1.0
    assert gap["calibration_confidence"] == 0.5
    assert gap["contact_confidence"] == 0.5
    assert gap["tracking_confidence"] == 0.5
    assert gap["occlusion_confidence"] == 0.5
    assert (
        updated[-1]["trajectory_diagnostics"]["physics_valid_reconstructed_missing_lineage_count"]
        == 0
    )


def test_trajectory_diagnostics_treats_zero_confidence_as_observed() -> None:
    diagnostics = TrajectoryReconstructor._trajectory_diagnostics(
        [
            {
                "frame_index": 7,
                "active_tracks": [
                    {
                        "tracker_id": 1,
                        "contact_fusion_confidence": 0.0,
                        "speed_confidence_calibrated": 0.0,
                    }
                ],
            }
        ]
    )

    assert diagnostics["contact_fusion_low_confidence_ratio"] == 1.0
    assert diagnostics["calibrated_low_confidence_ratio"] == 1.0
