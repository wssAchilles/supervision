from __future__ import annotations

from copy import deepcopy

import pytest
from domain.speed.evidence import SpeedExperimentProfile
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.utfpr.metric_replay import (
    MetricReplayTuning,
    apply_frozen_lane_affines,
    replay_metric_observations_v2,
)


def _observation(
    *,
    frame_index: int = 10,
    tracker_id: int = 7,
    lane_id: str | None = "1",
    world_point_m: tuple[float, float] = (3.0, 5.0),
) -> MetricObservationV2:
    return MetricObservationV2.from_mapping(
        {
            "schema_version": 2,
            "frame_index": frame_index,
            "timestamp_s": frame_index / 30.15,
            "tracker_id": tracker_id,
            "component_id": tracker_id,
            "class_id": 2,
            "bbox_xyxy": [100.0, 80.0, 140.0, 120.0],
            "detection_confidence": 0.8,
            "ground_contact_point_px": [120.0, 120.0],
            "ground_contact_source": "bbox_bottom",
            "ground_contact_sigma_px": [1.0, 1.0],
            "world_point_m": list(world_point_m),
            "world_covariance_m2": [[0.04, 0.0], [0.0, 0.09]],
            "lane_id": lane_id,
            "auxiliary_velocity_mps": None,
            "auxiliary_velocity_covariance_m2ps2": None,
            "auxiliary_velocity_confidence": None,
        }
    )


def test_v2_replay_preserves_metric_covariance_and_fixed_confidence() -> None:
    observation = _observation()

    result = replay_metric_observations_v2(
        (observation,),
        profile=SpeedExperimentProfile.named("adaptive_fusion"),
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="a" * 64,
        clip="Set01_video01.h264",
        camera_id="utfpr_set01",
    )

    track = result.reports[0]["active_tracks"][0]
    assert result.rejected_trackers == {}
    assert result.reports[0]["frame_index"] == 10
    assert track["ground_x_m"] == 3.0
    assert track["ground_y_m"] == 5.0
    assert track["position_covariance"] == [[0.04, 0.0], [0.0, 0.09]]
    assert track["world_position_covariance"] == [[0.04, 0.0], [0.0, 0.09]]
    assert track["measurement_confidence"] == 1.0
    assert track["detection_confidence"] == 0.8
    assert track["lane_id"] == "1"


def test_v2_replay_rejects_mixed_unknown_and_unfrozen_tracker_lanes() -> None:
    observations = (
        _observation(frame_index=1, tracker_id=1, lane_id="1"),
        _observation(frame_index=2, tracker_id=1, lane_id="2"),
        _observation(frame_index=1, tracker_id=2, lane_id=None),
        _observation(frame_index=1, tracker_id=3, lane_id="9"),
        _observation(frame_index=1, tracker_id=4, lane_id="1"),
        _observation(frame_index=2, tracker_id=4, lane_id="1"),
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("adaptive_fusion"),
        lane_affines={"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (1.0, 0.0)},
        point_calibration_hash="a" * 64,
        clip="Set01_video01.h264",
        camera_id="utfpr_set01",
    )

    assert result.rejected_trackers == {
        1: "mixed_lane",
        2: "unknown_lane",
        3: "unfrozen_lane",
    }
    assert {
        track["tracker_id"] for report in result.reports for track in report["active_tracks"]
    } == {4}


def test_full_v2_replay_applies_lane_affine_after_reconstruction() -> None:
    observations = tuple(
        _observation(
            frame_index=frame_index,
            world_point_m=(3.0 + frame_index * 0.2, 5.0),
        )
        for frame_index in range(1, 16)
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("full"),
        lane_affines={"1": (2.0, 3.0)},
        point_calibration_hash="b" * 64,
        clip="Set01_video01.h264",
        camera_id="utfpr_set01",
    )

    calibrated_tracks = [
        track
        for report in result.reports
        for track in report["active_tracks"]
        if track.get("uncalibrated_speed_kmh") is not None
    ]
    assert calibrated_tracks
    for track in calibrated_tracks:
        assert "trajectory_diagnostics" in result.reports[-1]
        assert track["speed_calibration_applied"] is True
        assert track["point_calibration_hash"] == "b" * 64
        assert track["speed_kmh"] == pytest.approx(2.0 * track["uncalibrated_speed_kmh"] + 3.0)
        if track.get("uncalibrated_speed_uncertainty_kmh") is not None:
            assert track["speed_uncertainty_kmh"] == pytest.approx(
                2.0 * track["uncalibrated_speed_uncertainty_kmh"]
            )


def test_affine_double_application_rejects_without_partial_modification() -> None:
    reports = [
        {
            "frame_index": 1,
            "timestamp_sec": 1.0,
            "active_tracks": [
                {
                    "tracker_id": 1,
                    "lane_id": "1",
                    "speed_kmh": 10.0,
                    "speed_uncertainty_kmh": 2.0,
                },
                {
                    "tracker_id": 2,
                    "lane_id": "1",
                    "speed_kmh": 20.0,
                    "speed_uncertainty_kmh": 3.0,
                    "speed_calibration_applied": True,
                },
            ],
        }
    ]
    original = deepcopy(reports)

    with pytest.raises(ValueError, match="already applied"):
        apply_frozen_lane_affines(
            reports,
            lane_affines={"1": (2.0, 3.0)},
            point_calibration_hash="b" * 64,
        )

    assert reports == original


def test_metric_replay_tuning_rejects_parameters_outside_fixed_search() -> None:
    assert MetricReplayTuning().q_low == 0.05
    assert MetricReplayTuning().velocity_initialization == "zero"
    assert MetricReplayTuning().full_gap_fill_source_frames == 3
    assert not hasattr(MetricReplayTuning(), "covariance_scale")

    with pytest.raises(ValueError, match="q_low"):
        MetricReplayTuning(q_low=0.3)
    with pytest.raises(ValueError, match="velocity_initialization"):
        MetricReplayTuning(velocity_initialization="learned")
    with pytest.raises(ValueError, match="full_gap_fill_source_frames"):
        MetricReplayTuning(full_gap_fill_source_frames=2)
    with pytest.raises(TypeError, match="covariance_scale"):
        MetricReplayTuning(covariance_scale=4.0)  # type: ignore[call-arg]


def test_full_replay_tuning_can_disable_three_source_frame_gap_fill() -> None:
    observations = tuple(
        _observation(
            frame_index=frame_index,
            tracker_id=7,
            world_point_m=(3.0 + frame_index * 0.2, 5.0),
        )
        for frame_index in (1, 2, 4, 5)
    ) + (_observation(frame_index=3, tracker_id=8, world_point_m=(8.0, 5.0)),)
    common = {
        "observations": observations,
        "profile": SpeedExperimentProfile.named("full"),
        "lane_affines": {"1": (1.0, 0.0)},
        "point_calibration_hash": "b" * 64,
        "clip": "Set01_video01.h264",
        "camera_id": "utfpr_set01",
    }

    filled = replay_metric_observations_v2(
        **common,
        tuning=MetricReplayTuning(full_gap_fill_source_frames=3),
    )
    unfilled = replay_metric_observations_v2(
        **common,
        tuning=MetricReplayTuning(full_gap_fill_source_frames=0),
    )

    filled_frame = next(report for report in filled.reports if report["frame_index"] == 3)
    unfilled_frame = next(report for report in unfilled.reports if report["frame_index"] == 3)
    assert {track["tracker_id"] for track in filled_frame["active_tracks"]} == {7, 8}
    assert {track["tracker_id"] for track in unfilled_frame["active_tracks"]} == {8}
