from __future__ import annotations

import math
from inspect import signature
from types import SimpleNamespace

import pytest
from domain.speed import estimator as estimator_module
from domain.speed import kalman as kalman_module
from domain.speed.estimator import SpeedEstimator
from domain.speed.evidence import SpeedExperimentProfile
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.kalman import (
    LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M,
    ConstantAccelerationKalmanFilter2D,
    KalmanMeasurementPrediction,
    KalmanState,
    MeasurementNoise,
    MetricGroundSpeedFilter,
    floor_measurement_covariance,
    kalman_config_for_motion_profile,
)
from ops.evidence.utfpr import metric_nis
from ops.evidence.utfpr.metric_nis import summarize_post_gate_nis, summarize_pre_gate_nis
from ops.evidence.utfpr.metric_replay import MetricReplayTuning, replay_metric_observations_v2


def test_legacy_kalman_default_position_rmse_is_shared() -> None:
    shared_default = getattr(
        kalman_module,
        "LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M",
        None,
    )
    estimator_default = signature(SpeedEstimator).parameters["position_rmse_m"].default

    assert shared_default is not None
    assert estimator_default == shared_default
    assert getattr(metric_nis, "LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M", None) == shared_default


def test_covariance_scale_changes_only_pre_gate_nis_diagnostics() -> None:
    observations = tuple(
        _observation(
            frame_index=frame_index,
            world_y=frame_index * 0.2 + (0.08 if frame_index % 2 else -0.08),
        )
        for frame_index in range(20)
    )

    scale_one = summarize_pre_gate_nis(
        observations,
        frame_windows_by_tracker={7: (0, 19)},
        q_low=0.2,
        velocity_initialization="zero",
        covariance_scale=1.0,
    )
    scale_four = summarize_pre_gate_nis(
        observations,
        frame_windows_by_tracker={7: (0, 19)},
        q_low=0.2,
        velocity_initialization="zero",
        covariance_scale=4.0,
    )

    assert scale_one.sample_count == scale_four.sample_count == 19
    assert scale_four.mean < scale_one.mean
    assert scale_four.p95 < scale_one.p95
    assert scale_four.above_9_21_ratio <= scale_one.above_9_21_ratio


def test_pre_gate_nis_uses_directional_process_noise_multiplier() -> None:
    observations = tuple(
        _observation(
            frame_index=frame_index,
            world_y=frame_index * 0.2 + (0.08 if frame_index % 2 else -0.08),
        )
        for frame_index in range(20)
    )
    common = {
        "frame_windows_by_tracker": {7: (0, 19)},
        "q_low": 0.2,
        "velocity_initialization": "zero",
        "covariance_scale": 1.0,
    }

    isotropic = summarize_pre_gate_nis(
        observations,
        **common,
        parallel_process_noise_multiplier=1.0,
    )
    directional = summarize_pre_gate_nis(
        observations,
        **common,
        parallel_process_noise_multiplier=4.0,
    )
    repeated = summarize_pre_gate_nis(
        observations,
        **common,
        parallel_process_noise_multiplier=4.0,
    )

    assert directional != isotropic
    assert repeated == directional
    with pytest.raises(ValueError, match="parallel_process_noise_multiplier"):
        summarize_pre_gate_nis(
            observations,
            **common,
            parallel_process_noise_multiplier=2.0,
        )


def test_pre_gate_nis_constant_acceleration_matches_existing_filter_semantics() -> None:
    observations = tuple(
        _observation(frame_index=frame_index, world_y=0.04 * frame_index**2)
        for frame_index in range(8)
    )
    summary = summarize_pre_gate_nis(
        observations,
        frame_windows_by_tracker={7: (0, 7)},
        q_low=0.20,
        velocity_initialization="zero",
        covariance_scale=1.0,
        kalman_motion_model="constant_acceleration_existing_v1",
    )

    tracker_filter = ConstantAccelerationKalmanFilter2D(
        kalman_config_for_motion_profile(
            "low",
            low_process_noise=0.20,
            velocity_initialization="zero",
            parallel_process_noise_multiplier=1.0,
        )
    )
    values: list[float] = []
    for row in observations:
        covariance = floor_measurement_covariance(
            row.world_covariance_m2,
            LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M**2,
        ).tolist()
        if tracker_filter.state is not None:
            values.append(
                tracker_filter.predict_measurement(
                    row.world_point_m,
                    row.timestamp_s,
                    measurement_noise=covariance,
                ).mahalanobis_d2
            )
        tracker_filter.update(
            row.world_point_m,
            row.timestamp_s,
            measurement_noise=covariance,
        )

    assert summary.sample_count == len(values)
    assert summary.mean == pytest.approx(sum(values) / len(values))
    assert summary.p95 == pytest.approx(metric_nis._percentile(values, 0.95))


def test_replay_and_pre_gate_nis_share_constant_acceleration_numeric_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observations = tuple(
        _observation(frame_index=frame_index, world_y=0.04 * frame_index**2)
        for frame_index in range(8)
    )
    created: list[ConstantAccelerationKalmanFilter2D] = []
    original_factory = estimator_module.build_frozen_legacy_kalman_filter

    def recording_factory(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        tracker_filter = original_factory(*args, **kwargs)
        if isinstance(tracker_filter, ConstantAccelerationKalmanFilter2D):
            created.append(tracker_filter)
        return tracker_filter

    monkeypatch.setattr(estimator_module, "build_frozen_legacy_kalman_filter", recording_factory)
    monkeypatch.setattr(metric_nis, "build_frozen_legacy_kalman_filter", recording_factory)

    replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("kalman"),
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="c" * 64,
        clip="synthetic",
        camera_id="synthetic",
        tuning=MetricReplayTuning(
            q_low=0.20,
            velocity_initialization="zero",
            full_gap_fill_source_frames=0,
            kalman_motion_model="constant_acceleration_existing_v1",
        ),
        covariance_aware_legacy_kalman=True,
        speed_source_policy="filtered_velocity",
    )
    summarize_pre_gate_nis(
        observations,
        frame_windows_by_tracker={7: (0, 7)},
        q_low=0.20,
        velocity_initialization="zero",
        covariance_scale=1.0,
        kalman_motion_model="constant_acceleration_existing_v1",
    )

    assert len(created) == 2
    replay_state = created[0].state
    nis_state = created[1].state
    assert replay_state is not None and nis_state is not None
    assert replay_state.position == pytest.approx(nis_state.position)
    assert replay_state.velocity_mps == pytest.approx(nis_state.velocity_mps)
    assert replay_state.acceleration_mps2 == pytest.approx(nis_state.acceleration_mps2)
    assert replay_state.covariance == pytest.approx(nis_state.covariance)


def test_pre_gate_nis_floors_covariance_before_scaling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    covariance = ((0.001, 0.002), (0.002, 0.02))
    captured: list[MeasurementNoise | None] = []
    original_update = MetricGroundSpeedFilter.update
    original_predict = MetricGroundSpeedFilter.predict_measurement

    def recording_update(
        self: MetricGroundSpeedFilter,
        position: tuple[float, float],
        timestamp_sec: float,
        measurement_noise: MeasurementNoise | None = None,
    ) -> KalmanState:
        captured.append(measurement_noise)
        return original_update(self, position, timestamp_sec, measurement_noise)

    def recording_predict(
        self: MetricGroundSpeedFilter,
        position: tuple[float, float],
        timestamp_sec: float,
        measurement_noise: MeasurementNoise | None = None,
    ) -> KalmanMeasurementPrediction:
        captured.append(measurement_noise)
        return original_predict(self, position, timestamp_sec, measurement_noise)

    monkeypatch.setattr(MetricGroundSpeedFilter, "update", recording_update)
    monkeypatch.setattr(MetricGroundSpeedFilter, "predict_measurement", recording_predict)

    summarize_pre_gate_nis(
        (
            _observation(frame_index=0, world_y=0.0, world_covariance_m2=covariance),
            _observation(frame_index=1, world_y=0.2, world_covariance_m2=covariance),
        ),
        frame_windows_by_tracker={7: (0, 1)},
        q_low=0.2,
        velocity_initialization="zero",
        covariance_scale=4.0,
    )

    floor = kalman_module.LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M**2
    expected = [[floor * 4.0, 0.008], [0.008, 0.08]]
    assert captured == [expected, expected, expected]


def test_nis_replays_warmup_but_counts_only_the_fixed_window() -> None:
    observations = tuple(
        _observation(frame_index=frame_index, world_y=frame_index * 0.2)
        for frame_index in range(20)
    )
    arguments = {
        "frame_windows_by_tracker": {7: (10, 19)},
        "q_low": 0.2,
        "velocity_initialization": "zero",
        "covariance_scale": 1.0,
    }

    scoped = summarize_pre_gate_nis(observations, **arguments)
    with_post_window_outlier = summarize_pre_gate_nis(
        (*observations, _observation(frame_index=20, world_y=1000.0)),
        **arguments,
    )

    assert scoped.sample_count == 10
    assert with_post_window_outlier == scoped


def test_post_gate_nis_summarizes_explicit_admitted_and_rejected_samples() -> None:
    summary = summarize_post_gate_nis(
        admitted_nis=(1.0, 2.0, 3.0),
        rejected_nis=(10.0, 12.0),
    )

    assert summary.admitted.sample_count == 3
    assert summary.admitted.mean == 2.0
    assert summary.admitted.p95 == 2.9
    assert summary.admitted.above_9_21_ratio == 0.0
    assert summary.rejected.sample_count == 2
    assert summary.rejected.mean == 11.0
    assert summary.rejected.p95 == 11.9
    assert summary.rejected.above_9_21_ratio == 1.0


def test_covariance_scale_remains_pre_gate_diagnostic_only() -> None:
    assert "covariance_scale" in signature(summarize_pre_gate_nis).parameters
    assert "covariance_scale" not in signature(summarize_post_gate_nis).parameters


def test_pre_gate_nis_counts_non_finite_predictions_as_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "ops.evidence.utfpr.metric_nis.MetricGroundSpeedFilter.predict_measurement",
        lambda *args, **kwargs: SimpleNamespace(mahalanobis_d2=math.nan),
    )

    summary = summarize_pre_gate_nis(
        (
            _observation(frame_index=0, world_y=0.0),
            _observation(frame_index=1, world_y=0.2),
        ),
        frame_windows_by_tracker={7: (0, 1)},
        q_low=0.2,
        velocity_initialization="zero",
        covariance_scale=1.0,
    )

    assert summary.sample_count == 0
    assert summary.invalid_count == 1
    assert summary.mean is None


def _observation(
    *,
    frame_index: int,
    world_y: float,
    world_covariance_m2: tuple[tuple[float, float], tuple[float, float]] = (
        (0.01, 0.0),
        (0.0, 0.01),
    ),
) -> MetricObservationV2:
    return MetricObservationV2.from_mapping(
        {
            "schema_version": 2,
            "frame_index": frame_index,
            "timestamp_s": frame_index / 30.15,
            "tracker_id": 7,
            "component_id": 7,
            "class_id": 2,
            "bbox_xyxy": [100.0, 80.0, 140.0, 120.0],
            "detection_confidence": 0.8,
            "ground_contact_point_px": [120.0, 120.0],
            "ground_contact_source": "bbox_bottom",
            "ground_contact_sigma_px": [1.0, 1.0],
            "world_point_m": [3.0, world_y],
            "world_covariance_m2": [list(row) for row in world_covariance_m2],
            "lane_id": "1",
            "auxiliary_velocity_mps": None,
            "auxiliary_velocity_covariance_m2ps2": None,
            "auxiliary_velocity_confidence": None,
        }
    )
