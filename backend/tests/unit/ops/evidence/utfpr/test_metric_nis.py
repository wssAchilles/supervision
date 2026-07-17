from __future__ import annotations

import math
from inspect import signature
from types import SimpleNamespace

import pytest
from domain.speed import kalman as kalman_module
from domain.speed.estimator import SpeedEstimator
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.kalman import (
    KalmanMeasurementPrediction,
    KalmanState,
    MeasurementNoise,
    MetricGroundSpeedFilter,
)
from ops.evidence.utfpr import metric_nis
from ops.evidence.utfpr.metric_nis import summarize_post_gate_nis, summarize_pre_gate_nis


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
