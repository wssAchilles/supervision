from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from domain.speed.estimator import SpeedEstimator
from domain.speed.evidence import SpeedExperimentProfile
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.kalman import (
    KalmanFilter2D,
    KalmanState,
    MeasurementNoise,
)
from domain.speed.uncertainty_propagation import (
    propagate_kalman_velocity_speed_sigma_kmh,
    propagate_position_pair_speed_sigma_kmh,
)
from ops.evidence.utfpr.metric_replay import (
    KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
    STAGE_BOUNDARY_CONTRACT_HASH,
    MetricReplayResult,
    MetricReplayTuning,
    apply_frozen_lane_affines,
    replay_metric_observations_v2,
)


def _observation(
    *,
    frame_index: int = 10,
    timestamp_s: float | None = None,
    tracker_id: int = 7,
    lane_id: str | None = "1",
    world_point_m: tuple[float, float] = (3.0, 5.0),
    world_covariance_m2: tuple[tuple[float, float], tuple[float, float]] = (
        (0.04, 0.0),
        (0.0, 0.09),
    ),
) -> MetricObservationV2:
    return MetricObservationV2.from_mapping(
        {
            "schema_version": 2,
            "frame_index": frame_index,
            "timestamp_s": frame_index / 30.15 if timestamp_s is None else timestamp_s,
            "tracker_id": tracker_id,
            "component_id": tracker_id,
            "class_id": 2,
            "bbox_xyxy": [100.0, 80.0, 140.0, 120.0],
            "detection_confidence": 0.8,
            "ground_contact_point_px": [120.0, 120.0],
            "ground_contact_source": "bbox_bottom",
            "ground_contact_sigma_px": [1.0, 1.0],
            "world_point_m": list(world_point_m),
            "world_covariance_m2": [list(row) for row in world_covariance_m2],
            "lane_id": lane_id,
            "auxiliary_velocity_mps": None,
            "auxiliary_velocity_covariance_m2ps2": None,
            "auxiliary_velocity_confidence": None,
        }
    )


def _covariance_kalman_replay(
    covariance: tuple[tuple[float, float], tuple[float, float]],
    *,
    enabled: bool | None,
) -> MetricReplayResult:
    points = (
        (0.0, 0.0),
        (0.1, 0.0),
        (0.2, 0.0),
        (0.6, 0.0),
        (0.4, 0.0),
        (0.5, 0.0),
        (0.6, 0.0),
        (0.7, 0.0),
    )
    observations = tuple(
        _observation(
            frame_index=frame_index,
            world_point_m=point,
            world_covariance_m2=covariance,
        )
        for frame_index, point in enumerate(points, start=1)
    )
    common = {
        "observations": observations,
        "profile": SpeedExperimentProfile.named("kalman"),
        "lane_affines": {"1": (1.0, 0.0)},
        "point_calibration_hash": "c" * 64,
        "clip": "synthetic",
        "camera_id": "synthetic",
        "tuning": MetricReplayTuning(
            q_low=0.20,
            velocity_initialization="zero",
            full_gap_fill_source_frames=0,
        ),
    }
    if enabled is None:
        return replay_metric_observations_v2(**common)  # type: ignore[arg-type]
    return replay_metric_observations_v2(  # type: ignore[arg-type,call-arg]
        **common,
        covariance_aware_legacy_kalman=enabled,
    )


def _uncalibrated_speeds(result: MetricReplayResult) -> tuple[float, ...]:
    return tuple(
        float(track["uncalibrated_speed_kmh"])
        for report in result.reports
        for track in report["active_tracks"]
        if track.get("uncalibrated_speed_kmh") is not None
    )


def _velocity_x_series(result: MetricReplayResult) -> tuple[float, ...]:
    return tuple(
        float(track["velocity_x_mps"])
        for report in result.reports
        for track in report["active_tracks"]
        if track.get("velocity_x_mps") is not None
    )


def _canonical_reports(result: MetricReplayResult) -> bytes:
    return json.dumps(
        result.reports,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def test_covariance_aware_legacy_kalman_changes_speed_response() -> None:
    low = _covariance_kalman_replay(((0.01, 0.0), (0.0, 0.01)), enabled=True)
    high = _covariance_kalman_replay(((1.0, 0.0), (0.0, 1.0)), enabled=True)

    assert _uncalibrated_speeds(low) != _uncalibrated_speeds(high)
    assert _velocity_x_series(low) != _velocity_x_series(high)


def test_covariance_aware_legacy_kalman_is_default_off() -> None:
    covariance = ((0.04, 0.01), (0.01, 0.09))
    omitted = _covariance_kalman_replay(covariance, enabled=None)
    explicit_false = _covariance_kalman_replay(covariance, enabled=False)
    other_covariance = _covariance_kalman_replay(
        ((1.0, 0.0), (0.0, 1.0)),
        enabled=False,
    )

    assert _canonical_reports(omitted) == _canonical_reports(explicit_false)
    assert _uncalibrated_speeds(omitted) == _uncalibrated_speeds(other_covariance)


def test_covariance_aware_legacy_kalman_uses_full_matrix() -> None:
    low_x = _covariance_kalman_replay(((0.01, 0.0), (0.0, 1.0)), enabled=True)
    high_x = _covariance_kalman_replay(((1.0, 0.0), (0.0, 0.01)), enabled=True)

    assert _uncalibrated_speeds(low_x) != _uncalibrated_speeds(high_x)
    assert _velocity_x_series(low_x) != _velocity_x_series(high_x)


def test_covariance_aware_legacy_kalman_passes_floored_metric_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    covariance = ((0.001, 0.002), (0.002, 0.02))
    captured: list[MeasurementNoise | None] = []
    original_update = KalmanFilter2D.update

    def recording_update(
        self: KalmanFilter2D,
        position: tuple[float, float],
        timestamp_sec: float,
        measurement_noise: MeasurementNoise | None = None,
    ) -> KalmanState:
        captured.append(measurement_noise)
        return original_update(self, position, timestamp_sec, measurement_noise)

    monkeypatch.setattr(KalmanFilter2D, "update", recording_update)
    _covariance_kalman_replay(covariance, enabled=True)

    expected = [[0.01, 0.002], [0.002, 0.02]]
    assert captured
    np.testing.assert_allclose(
        captured,
        [expected] * len(captured),
        rtol=0.0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "profile",
    (
        SpeedExperimentProfile.named("baseline_regression"),
        SpeedExperimentProfile.named("adaptive_fusion"),
        SpeedExperimentProfile.named("full"),
        replace(SpeedExperimentProfile.named("kalman"), use_adaptive_fusion=True),
    ),
)
def test_covariance_aware_legacy_kalman_rejects_other_profiles(
    profile: SpeedExperimentProfile,
) -> None:
    with pytest.raises(ValueError, match="only valid for the canonical kalman profile"):
        replay_metric_observations_v2(
            (_observation(),),
            profile=profile,
            lane_affines={"1": (1.0, 0.0)},
            point_calibration_hash="c" * 64,
            clip="synthetic",
            camera_id="synthetic",
            covariance_aware_legacy_kalman=True,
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
    assert MetricReplayTuning().parallel_process_noise_multiplier == 1.0
    assert not hasattr(MetricReplayTuning(), "covariance_scale")

    with pytest.raises(ValueError, match="q_low"):
        MetricReplayTuning(q_low=0.3)
    with pytest.raises(ValueError, match="velocity_initialization"):
        MetricReplayTuning(velocity_initialization="learned")
    with pytest.raises(ValueError, match="full_gap_fill_source_frames"):
        MetricReplayTuning(full_gap_fill_source_frames=2)
    with pytest.raises(TypeError, match="covariance_scale"):
        MetricReplayTuning(covariance_scale=4.0)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="parallel_process_noise_multiplier"):
        MetricReplayTuning(parallel_process_noise_multiplier=0.5)
    with pytest.raises(ValueError, match="parallel_process_noise_multiplier"):
        MetricReplayTuning(parallel_process_noise_multiplier=2.0)


def test_directional_process_noise_requires_covariance_aware_canonical_kalman() -> None:
    common = {
        "observations": (_observation(),),
        "lane_affines": {"1": (1.0, 0.0)},
        "point_calibration_hash": "c" * 64,
        "clip": "synthetic",
        "camera_id": "synthetic",
        "tuning": MetricReplayTuning(parallel_process_noise_multiplier=4.0),
    }

    with pytest.raises(ValueError, match="covariance-aware canonical kalman"):
        replay_metric_observations_v2(
            **common,
            profile=SpeedExperimentProfile.named("kalman"),
        )
    with pytest.raises(ValueError, match="canonical kalman profile"):
        replay_metric_observations_v2(
            **common,
            profile=SpeedExperimentProfile.named("full"),
            covariance_aware_legacy_kalman=True,
        )


def test_constant_acceleration_replay_is_frozen_and_keeps_six_state_lineage() -> None:
    with pytest.raises(ValueError, match="constant acceleration"):
        MetricReplayTuning(
            q_low=0.10,
            velocity_initialization="zero",
            kalman_motion_model=KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
        )
    with pytest.raises(ValueError, match="constant acceleration"):
        MetricReplayTuning(
            q_low=0.20,
            velocity_initialization="two_point",
            kalman_motion_model=KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
        )
    with pytest.raises(ValueError, match="constant acceleration"):
        MetricReplayTuning(
            q_low=0.20,
            velocity_initialization="zero",
            parallel_process_noise_multiplier=4.0,
            kalman_motion_model=KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
        )

    tuning = MetricReplayTuning(
        q_low=0.20,
        velocity_initialization="zero",
        full_gap_fill_source_frames=0,
        kalman_motion_model=KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
    )
    common = {
        "observations": tuple(
            _observation(
                frame_index=frame_index,
                timestamp_s=frame_index * 0.1,
                world_point_m=(0.05 * frame_index**2, 0.0),
            )
            for frame_index in range(1, 6)
        ),
        "lane_affines": {"1": (1.0, 0.0)},
        "point_calibration_hash": "c" * 64,
        "clip": "synthetic",
        "camera_id": "synthetic",
        "tuning": tuning,
    }
    with pytest.raises(ValueError, match="covariance-aware canonical kalman"):
        replay_metric_observations_v2(
            **common,
            profile=SpeedExperimentProfile.named("kalman"),
        )
    with pytest.raises(ValueError, match="canonical kalman profile"):
        replay_metric_observations_v2(
            **common,
            profile=SpeedExperimentProfile.named("full"),
            covariance_aware_legacy_kalman=True,
        )

    result = replay_metric_observations_v2(
        **common,
        profile=SpeedExperimentProfile.named("kalman"),
        speed_source_policy="filtered_velocity",
        covariance_aware_legacy_kalman=True,
    )
    track = _track_at(result, frame_index=5)
    state_covariance = track["filtered_kalman_state_covariance"]
    assert len(state_covariance) == 6
    assert all(len(row) == 6 for row in state_covariance)
    assert track["filtered_velocity_covariance_m2ps2"] == [
        row[2:4] for row in state_covariance[2:4]
    ]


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


def _track_at(
    result: MetricReplayResult,
    *,
    frame_index: int,
    tracker_id: int = 7,
) -> dict[str, object]:
    report = next(item for item in result.reports if item["frame_index"] == frame_index)
    return next(
        track for track in report["active_tracks"] if int(track["tracker_id"]) == tracker_id
    )


def test_stage_isolated_raw_position_uses_adjacent_source_time_and_one_affine() -> None:
    observations = (
        _observation(
            frame_index=1,
            timestamp_s=1.0,
            world_point_m=(0.0, 0.0),
        ),
        _observation(
            frame_index=4,
            timestamp_s=1.2,
            world_point_m=(0.3, 0.4),
        ),
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("baseline_regression"),
        speed_source_policy="raw_position",
        lane_affines={"1": (2.0, 3.0)},
        point_calibration_hash="d" * 64,
        clip="synthetic",
        camera_id="synthetic",
    )

    first = _track_at(result, frame_index=1)
    assert first["raw_position_speed_kmh"] is None
    assert first["final_speed_kmh"] is None
    assert first["speed_kmh"] is None
    assert first["metric_lineage_valid"] is False
    assert first["speed_calibration_applied"] is False
    assert first["physics_valid"] is False
    assert first["reconstructed"] is False
    for report in result.reports:
        for active_track in report["active_tracks"]:
            assert isinstance(active_track["physics_valid"], bool)
            assert isinstance(active_track["reconstructed"], bool)

    track = _track_at(result, frame_index=4)
    expected_raw = 3.6 * 0.5 / 0.2
    assert track["raw_position_speed_kmh"] == pytest.approx(expected_raw)
    assert track["filtered_velocity_speed_kmh"] is None
    assert track["reconstructed_position_speed_kmh"] is None
    assert track["metric_speed_source"] == "raw_position"
    assert track["speed_window_frame_start"] == 1
    assert track["speed_window_frame_end"] == 4
    assert track["speed_window_duration_s"] == pytest.approx(0.2)
    assert track["uncalibrated_speed_kmh"] == pytest.approx(expected_raw)
    assert track["final_speed_kmh"] == pytest.approx(2.0 * expected_raw + 3.0)
    assert track["speed_kmh"] == track["final_speed_kmh"]
    assert track["raw_position_start_world_covariance_m2"] == [
        [0.04, 0.0],
        [0.0, 0.09],
    ]
    assert track["raw_position_end_world_covariance_m2"] == [
        [0.04, 0.0],
        [0.0, 0.09],
    ]
    expected_sigma = propagate_position_pair_speed_sigma_kmh(
        (0.0, 0.0),
        (0.3, 0.4),
        ((0.04, 0.0), (0.0, 0.09)),
        ((0.04, 0.0), (0.0, 0.09)),
        0.2,
    )
    assert track["raw_position_speed_uncertainty_kmh"] == pytest.approx(expected_sigma)
    assert track["uncalibrated_speed_uncertainty_kmh"] == pytest.approx(expected_sigma)
    assert track["speed_uncertainty_kmh"] == pytest.approx(2.0 * expected_sigma)
    assert result.stage_boundary_contract_hash == STAGE_BOUNDARY_CONTRACT_HASH
    assert STAGE_BOUNDARY_CONTRACT_HASH == (
        "bd3255795e48487bc64bbeba23879789c94fff26a56f383afb15f192e1e96722"
    )


def test_stage_isolated_filtered_velocity_uses_kalman_state_copy() -> None:
    observations = tuple(
        _observation(
            frame_index=frame_index,
            timestamp_s=frame_index * 0.1,
            world_point_m=(frame_index * 0.2, 0.0),
        )
        for frame_index in range(1, 6)
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("kalman"),
        speed_source_policy="filtered_velocity",
        lane_affines={"1": (1.5, 2.0)},
        point_calibration_hash="e" * 64,
        clip="synthetic",
        camera_id="synthetic",
        tuning=MetricReplayTuning(velocity_initialization="two_point"),
    )

    track = _track_at(result, frame_index=5)
    velocity = track["filtered_velocity_mps"]
    covariance = track["filtered_velocity_covariance_m2ps2"]
    assert isinstance(velocity, list) and len(velocity) == 2
    assert isinstance(covariance, list)
    assert len(covariance) == 2 and all(len(row) == 2 for row in covariance)
    expected = math.hypot(float(velocity[0]), float(velocity[1])) * 3.6
    assert track["filtered_velocity_speed_kmh"] == pytest.approx(expected)
    assert track["metric_speed_source"] == "filtered_velocity"
    assert track["speed_window_frame_start"] == 1
    assert track["speed_window_frame_end"] == 5
    assert track["speed_window_duration_s"] == pytest.approx(0.4)
    assert track["final_speed_kmh"] == pytest.approx(1.5 * expected + 2.0)
    expected_sigma = propagate_kalman_velocity_speed_sigma_kmh(
        velocity,
        covariance,
    )
    assert track["filtered_velocity_speed_uncertainty_kmh"] == pytest.approx(expected_sigma)
    assert track["uncalibrated_speed_uncertainty_kmh"] == pytest.approx(expected_sigma)
    assert track["speed_uncertainty_kmh"] == pytest.approx(1.5 * expected_sigma)


def test_filtered_velocity_lineage_survives_subthreshold_observation() -> None:
    observations = (
        _observation(frame_index=1, timestamp_s=0.1, world_point_m=(0.0, 0.0)),
        _observation(frame_index=2, timestamp_s=0.2, world_point_m=(0.05, 0.0)),
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("kalman"),
        speed_source_policy="filtered_velocity",
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="e" * 64,
        clip="synthetic",
        camera_id="synthetic",
        tuning=MetricReplayTuning(velocity_initialization="two_point"),
    )

    track = _track_at(result, frame_index=2)
    assert track["filtered_velocity_speed_kmh"] is not None
    assert track["metric_speed_source"] == "filtered_velocity"
    assert track["metric_lineage_valid"] is True
    assert track["speed_window_frame_start"] == 1
    assert track["speed_window_frame_end"] == 2
    assert track["speed_window_duration_s"] == pytest.approx(0.1)
    assert track["final_speed_kmh"] is not None


def test_filtered_velocity_covariance_is_exact_kalman_velocity_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_get_state = SpeedEstimator.get_filtered_kalman_state
    full_covariance = np.array(
        [
            [101.0, 102.0, 103.0, 104.0],
            [102.0, 105.0, 106.0, 107.0],
            [103.0, 106.0, 11.0, 6.0],
            [104.0, 107.0, 6.0, 13.0],
        ],
        dtype=np.float64,
    )

    def fixed_covariance_state(
        self: SpeedEstimator,
        tracker_id: int,
        *,
        timestamp_sec: float | None = None,
    ) -> KalmanState | None:
        state = original_get_state(self, tracker_id, timestamp_sec=timestamp_sec)
        return None if state is None else replace(state, covariance=full_covariance.copy())

    monkeypatch.setattr(
        SpeedEstimator,
        "get_filtered_kalman_state",
        fixed_covariance_state,
    )
    observations = tuple(
        _observation(
            frame_index=frame_index,
            timestamp_s=frame_index * 0.1,
            world_point_m=(frame_index * 0.2, 0.0),
        )
        for frame_index in range(1, 4)
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("kalman"),
        speed_source_policy="filtered_velocity",
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="e" * 64,
        clip="synthetic",
        camera_id="synthetic",
    )

    assert _track_at(result, frame_index=3)["filtered_velocity_covariance_m2ps2"] == [
        [11.0, 6.0],
        [6.0, 13.0],
    ]


def test_full_reconstruction_keeps_the_estimator_speed_it_replaces() -> None:
    xs = (0.0, 0.2, 0.1, 0.8, 0.4, 1.3, 0.7, 1.6, 1.0, 2.0, 1.2, 2.4, 1.4)
    observations = tuple(
        _observation(
            frame_index=frame_index,
            timestamp_s=frame_index * 0.1,
            world_point_m=(x, 0.0),
        )
        for frame_index, x in enumerate(xs, start=1)
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("full"),
        speed_source_policy="reconstructed_position",
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="e" * 64,
        clip="synthetic",
        camera_id="synthetic",
    )

    track = _track_at(result, frame_index=len(xs))
    assert track["filtered_velocity_speed_kmh"] != pytest.approx(
        track["reconstructed_position_speed_kmh"]
    )
    assert track["uncalibrated_speed_kmh"] == track["reconstructed_position_speed_kmh"]
    assert track["final_speed_kmh"] == track["reconstructed_position_speed_kmh"]


def test_stage_isolated_full_marks_gap_and_reconstruction_support() -> None:
    observations = tuple(
        _observation(
            frame_index=frame_index,
            timestamp_s=frame_index * 0.1,
            tracker_id=7,
            world_point_m=(frame_index * 0.2, 0.0),
        )
        for frame_index in (1, 2, 4, 5)
    ) + (
        _observation(
            frame_index=3,
            timestamp_s=0.3,
            tracker_id=8,
            world_point_m=(8.0, 0.0),
        ),
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("full"),
        speed_source_policy="reconstructed_position",
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="f" * 64,
        clip="synthetic",
        camera_id="synthetic",
        tuning=MetricReplayTuning(full_gap_fill_source_frames=3),
    )

    source = _track_at(result, frame_index=4)
    assert source["metric_speed_source"] == "reconstructed_position"
    assert source["speed_window_frame_start"] == 1
    assert source["speed_window_frame_end"] == 5
    assert source["speed_window_duration_s"] == pytest.approx(0.4)
    assert source["speed_source"] in {
        "fixed_lag_rts_refined",
        "fixed_lag_rts_backfill",
    }
    assert float(source["reconstructed_position_speed_uncertainty_kmh"]) > 0.0
    assert source["uncalibrated_speed_uncertainty_kmh"] == pytest.approx(
        source["reconstructed_position_speed_uncertainty_kmh"]
    )

    gap = _track_at(result, frame_index=3)
    assert gap["reconstructed"] is True
    assert gap["raw_position_speed_kmh"] is None
    assert gap["filtered_velocity_speed_kmh"] is None
    assert gap["reconstructed_position_speed_kmh"] == pytest.approx(gap["uncalibrated_speed_kmh"])
    assert gap["metric_speed_source"] == "reconstructed_gap_fill"
    assert gap["speed_window_frame_start"] == 2
    assert gap["speed_window_frame_end"] == 4
    assert gap["speed_window_duration_s"] == pytest.approx(0.2)
    assert float(gap["reconstructed_position_speed_uncertainty_kmh"]) > 0.0


def test_full_replay_preserves_pre_reconstruction_nis_gate_status() -> None:
    observations = tuple(
        _observation(
            frame_index=frame_index,
            timestamp_s=frame_index * 0.1,
            world_point_m=(
                frame_index * 0.1 if frame_index < 11 else 1.0 + (frame_index - 10) * 2.0,
                0.0,
            ),
            world_covariance_m2=((0.0001, 0.0), (0.0, 0.0001)),
        )
        for frame_index in range(1, 13)
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("full"),
        speed_source_policy="reconstructed_position",
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="a" * 64,
        clip="synthetic",
        camera_id="synthetic",
    )

    gated = _track_at(result, frame_index=11)
    assert float(gated["innovation_nis"]) > 9.21
    assert gated["metric_nis_gate_status"] == "rejected"
    assert gated["rejection_reason"] != "mahalanobis_gate"


def test_replay_does_not_reuse_stale_nis_gate_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_get_record = SpeedEstimator.get_record

    def stale_record(self: SpeedEstimator, tracker_id: int):  # type: ignore[no-untyped-def]
        record = original_get_record(self, tracker_id)
        return (
            None
            if record is None
            else replace(
                record,
                timestamp_sec=record.timestamp_sec - 1.0,
                innovation_nis=2.0,
                rejection_reason=None,
            )
        )

    monkeypatch.setattr(SpeedEstimator, "get_record", stale_record)
    result = replay_metric_observations_v2(
        (
            _observation(frame_index=1, timestamp_s=0.1, world_point_m=(0.0, 0.0)),
            _observation(frame_index=2, timestamp_s=0.2, world_point_m=(0.1, 0.0)),
        ),
        profile=SpeedExperimentProfile.named("kalman"),
        speed_source_policy="filtered_velocity",
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="a" * 64,
        clip="synthetic",
        camera_id="synthetic",
    )

    assert _track_at(result, frame_index=2)["metric_nis_gate_status"] == "unavailable"


def test_stage_isolated_lineage_fails_closed_for_invalid_window() -> None:
    observations = (
        _observation(frame_index=1, timestamp_s=1.0, world_point_m=(0.0, 0.0)),
        _observation(frame_index=2, timestamp_s=1.0, world_point_m=(1.0, 0.0)),
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("baseline_regression"),
        speed_source_policy="raw_position",
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="a" * 64,
        clip="synthetic",
        camera_id="synthetic",
    )

    track = _track_at(result, frame_index=2)
    assert track["raw_position_speed_kmh"] is None
    assert track["metric_lineage_valid"] is False
    assert track["metric_lineage_rejection_reason"] == "missing_source_speed"
    assert track["final_speed_kmh"] is None
    assert track["speed_kmh"] is None


def test_raw_position_is_preserved_before_speed_gate_rejection() -> None:
    observations = (
        _observation(frame_index=1, timestamp_s=0.1, world_point_m=(0.0, 0.0)),
        _observation(frame_index=2, timestamp_s=0.2, world_point_m=(0.1, 0.0)),
        _observation(frame_index=3, timestamp_s=0.3, world_point_m=(100.0, 0.0)),
    )

    result = replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("baseline_regression"),
        speed_source_policy="raw_position",
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="a" * 64,
        clip="synthetic",
        camera_id="synthetic",
    )

    track = _track_at(result, frame_index=3)
    assert track["raw_position_speed_kmh"] == pytest.approx(3596.4)
    assert track["metric_lineage_rejection_reason"] == "physics_gate"
    assert track["uncalibrated_speed_kmh"] is None
    assert track["final_speed_kmh"] is None
    assert track["speed_kmh"] is None


def test_stage_isolated_replay_is_deterministic_and_rejects_unknown_policy() -> None:
    observations = tuple(
        _observation(
            frame_index=frame_index,
            timestamp_s=frame_index * 0.1,
            world_point_m=(frame_index * 0.1, 0.0),
        )
        for frame_index in range(1, 5)
    )
    kwargs = {
        "observations": observations,
        "profile": SpeedExperimentProfile.named("kalman"),
        "speed_source_policy": "filtered_velocity",
        "lane_affines": {"1": (1.0, 0.0)},
        "point_calibration_hash": "a" * 64,
        "clip": "synthetic",
        "camera_id": "synthetic",
        "tuning": MetricReplayTuning(parallel_process_noise_multiplier=4.0),
        "covariance_aware_legacy_kalman": True,
    }

    first = replay_metric_observations_v2(**kwargs)  # type: ignore[arg-type]
    second = replay_metric_observations_v2(**kwargs)  # type: ignore[arg-type]
    assert _canonical_reports(first) == _canonical_reports(second)

    with pytest.raises(ValueError, match="speed_source_policy"):
        replay_metric_observations_v2(  # type: ignore[call-overload]
            observations,
            profile=SpeedExperimentProfile.named("kalman"),
            speed_source_policy="legacy_estimator",
            lane_affines={"1": (1.0, 0.0)},
            point_calibration_hash="a" * 64,
            clip="synthetic",
            camera_id="synthetic",
        )


@pytest.mark.parametrize(
    ("profile_name", "policy"),
    (
        ("baseline_regression", "filtered_velocity"),
        ("kalman", "raw_position"),
        ("full", "filtered_velocity"),
        ("adaptive_fusion", "raw_position"),
        ("adaptive_fusion", "filtered_velocity"),
        ("adaptive_fusion", "reconstructed_position"),
    ),
)
def test_stage_isolated_policy_profile_matrix_is_closed(
    profile_name: str,
    policy: str,
) -> None:
    with pytest.raises(ValueError, match="speed_source_policy"):
        replay_metric_observations_v2(
            (_observation(),),
            profile=SpeedExperimentProfile.named(profile_name),
            speed_source_policy=policy,
            lane_affines={"1": (1.0, 0.0)},
            point_calibration_hash="a" * 64,
            clip="synthetic",
            camera_id="synthetic",
        )


@pytest.mark.parametrize(
    ("profile_name", "policy", "changed_flag"),
    (
        ("baseline_regression", "raw_position", "use_kalman"),
        ("kalman", "filtered_velocity", "use_kalman"),
        ("full", "reconstructed_position", "use_trajectory_reconstruction"),
    ),
)
def test_stage_isolated_policy_rejects_noncanonical_profile_flags(
    profile_name: str,
    policy: str,
    changed_flag: str,
) -> None:
    canonical = SpeedExperimentProfile.named(profile_name)
    changed = replace(canonical, **{changed_flag: not getattr(canonical, changed_flag)})

    with pytest.raises(ValueError, match="speed_source_policy"):
        replay_metric_observations_v2(
            (_observation(),),
            profile=changed,
            speed_source_policy=policy,
            lane_affines={"1": (1.0, 0.0)},
            point_calibration_hash="a" * 64,
            clip="synthetic",
            camera_id="synthetic",
        )


def test_omitted_stage_policy_matches_explicit_none() -> None:
    observations = tuple(
        _observation(
            frame_index=frame_index,
            timestamp_s=frame_index * 0.1,
            world_point_m=(frame_index * 0.1, 0.0),
        )
        for frame_index in range(1, 5)
    )
    common = {
        "observations": observations,
        "profile": SpeedExperimentProfile.named("kalman"),
        "lane_affines": {"1": (1.0, 0.0)},
        "point_calibration_hash": "a" * 64,
        "clip": "synthetic",
        "camera_id": "synthetic",
    }

    omitted = replay_metric_observations_v2(**common)  # type: ignore[arg-type]
    explicit_none = replay_metric_observations_v2(  # type: ignore[arg-type]
        **common,
        speed_source_policy=None,
    )
    assert _canonical_reports(omitted) == _canonical_reports(explicit_none)
