from __future__ import annotations

import numpy as np
import pytest
from domain.speed.estimator import SpeedEstimator
from domain.speed.evidence import SpeedExperimentProfile
from domain.speed.view_transformer import ViewTransformer


def test_filtered_kalman_state_is_a_read_only_snapshot() -> None:
    estimator = SpeedEstimator(
        ViewTransformer(np.eye(3, dtype=np.float64)),
        experiment_profile=SpeedExperimentProfile.named("kalman"),
    )
    estimator.update(7, (0.0, 0.0), 0.0, process_noise="low")
    estimator.update(7, (1.0, 0.0), 1.0, process_noise="low")

    first = estimator.get_filtered_kalman_state(7)
    assert first is not None
    assert first.covariance.shape == (4, 4)
    first.covariance[2, 2] = 999.0

    second = estimator.get_filtered_kalman_state(7)
    assert second is not None
    assert second.covariance[2, 2] != 999.0
    assert estimator.get_filtered_kalman_state(7, timestamp_sec=1.0) is not None
    assert estimator.get_filtered_kalman_state(7, timestamp_sec=2.0) is None
    assert estimator.get_filtered_kalman_state(999) is None


def test_legacy_kalman_advances_on_subthreshold_displacement() -> None:
    estimator = SpeedEstimator(
        ViewTransformer(np.eye(3, dtype=np.float64)),
        smoothing_window=1,
        min_displacement_m=0.1,
        experiment_profile=SpeedExperimentProfile.named("kalman"),
        kalman_velocity_initialization="two_point",
    )
    estimator.update(7, (0.0, 0.0), 0.0, process_noise="low")

    speed = estimator.update(7, (0.05, 0.0), 1.0, process_noise="low")

    state = estimator.get_filtered_kalman_state(7, timestamp_sec=1.0)
    record = estimator.get_record(7)
    assert state is not None
    assert record is not None
    assert speed == pytest.approx(state.speed_kmh)
    assert record.velocity_x_mps == pytest.approx(state.velocity_mps[0])
    assert record.velocity_y_mps == pytest.approx(state.velocity_mps[1])


def test_legacy_kalman_motion_model_defaults_to_cv_and_can_select_existing_ca() -> None:
    transformer = ViewTransformer(np.eye(3, dtype=np.float64))
    cv = SpeedEstimator(transformer, experiment_profile=SpeedExperimentProfile.named("kalman"))
    ca = SpeedEstimator(
        transformer,
        experiment_profile=SpeedExperimentProfile.named("kalman"),
        kalman_low_process_noise=0.20,
        kalman_motion_model="constant_acceleration_existing_v1",
    )

    cv.update(7, (0.0, 0.0), 0.0, process_noise="low")
    cv.update(7, (1.0, 0.0), 1.0, process_noise="low")
    for timestamp, point in ((0.0, (0.0, 0.0)), (1.0, (1.0, 0.0))):
        ca.update(
            7,
            point,
            timestamp,
            process_noise="low",
            legacy_kalman_measurement_covariance_m2=[[0.01, 0.0], [0.0, 0.01]],
        )

    cv_state = cv.get_filtered_kalman_state(7)
    ca_state = ca.get_filtered_kalman_state(7)
    assert cv_state is not None and cv_state.covariance.shape == (4, 4)
    assert ca_state is not None and ca_state.covariance.shape == (6, 6)

    with pytest.raises(ValueError, match="kalman_motion_model"):
        SpeedEstimator(transformer, kalman_motion_model="imm")

    invalid_q = SpeedEstimator(
        transformer,
        experiment_profile=SpeedExperimentProfile.named("kalman"),
        kalman_motion_model="constant_acceleration_existing_v1",
    )
    with pytest.raises(ValueError, match="constant acceleration.*frozen"):
        invalid_q.update(
            8,
            (0.0, 0.0),
            0.0,
            process_noise="low",
            legacy_kalman_measurement_covariance_m2=[[0.01, 0.0], [0.0, 0.01]],
        )

    with pytest.raises(ValueError, match="measurement covariance"):
        ca.update(9, (0.0, 0.0), 0.0, process_noise="low")

    noncanonical = SpeedEstimator(
        transformer,
        experiment_profile=SpeedExperimentProfile.named("full"),
        kalman_low_process_noise=0.20,
        kalman_motion_model="constant_acceleration_existing_v1",
    )
    with pytest.raises(ValueError, match="canonical kalman"):
        noncanonical.update(
            10,
            (0.0, 0.0),
            0.0,
            process_noise="low",
            legacy_kalman_measurement_covariance_m2=[[0.01, 0.0], [0.0, 0.01]],
        )
