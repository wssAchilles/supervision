from __future__ import annotations

import numpy as np
import pytest
from domain.speed.kalman import (
    KalmanFilter2D,
    floor_measurement_covariance,
    kalman_config_for_motion_profile,
)


def test_floor_measurement_covariance_symmetrizes_and_floors_diagonal() -> None:
    covariance = floor_measurement_covariance(
        [[-0.5, 0.002], [0.004, 0.02]],
        variance_floor=0.01,
    )

    np.testing.assert_allclose(
        covariance,
        [[0.01, 0.003], [0.003, 0.02]],
        rtol=0.0,
        atol=1e-15,
    )


def test_floor_measurement_covariance_repairs_minimum_eigenvalue() -> None:
    covariance = floor_measurement_covariance(
        [[0.001, 0.02], [0.02, 0.001]],
        variance_floor=0.01,
    )

    np.testing.assert_allclose(
        covariance,
        [[0.020000001, 0.02], [0.02, 0.020000001]],
        rtol=0.0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "covariance",
    (
        [[0.01]],
        [[np.nan, 0.0], [0.0, 0.01]],
        [[np.inf, 0.0], [0.0, 0.01]],
    ),
)
def test_floor_measurement_covariance_rejects_invalid_matrix(
    covariance: list[list[float]],
) -> None:
    with pytest.raises(ValueError):
        floor_measurement_covariance(covariance, variance_floor=0.01)


@pytest.mark.parametrize("variance_floor", (0.0, -0.01, np.nan, np.inf))
def test_floor_measurement_covariance_rejects_invalid_floor(variance_floor: float) -> None:
    with pytest.raises(ValueError):
        floor_measurement_covariance(
            [[0.01, 0.0], [0.0, 0.01]],
            variance_floor=variance_floor,
        )


def test_global_kalman_matrix_noise_does_not_apply_runtime_variance_floor() -> None:
    tracker = KalmanFilter2D(kalman_config_for_motion_profile("low"))

    prediction = tracker.predict_measurement(
        (0.0, 0.0),
        0.0,
        measurement_noise=[[0.001, 0.0], [0.0, 0.002]],
    )

    np.testing.assert_allclose(
        prediction.innovation_covariance,
        [[10.001, 0.0], [0.0, 10.002]],
        rtol=0.0,
        atol=1e-15,
    )


def test_anisotropic_measurement_covariance_reduces_matching_axis_nis() -> None:
    low_y_noise = KalmanFilter2D(kalman_config_for_motion_profile("low"))
    high_y_noise = KalmanFilter2D(kalman_config_for_motion_profile("low"))
    for index in range(4):
        position = (float(index), 0.0)
        low_y_noise.update(position, float(index), measurement_noise=0.05)
        high_y_noise.update(position, float(index), measurement_noise=0.05)

    low_prediction = low_y_noise.predict_measurement(
        (4.0, 5.0),
        4.0,
        measurement_noise=[[0.05, 0.0], [0.0, 0.05]],
    )
    high_prediction = high_y_noise.predict_measurement(
        (4.0, 5.0),
        4.0,
        measurement_noise=[[0.05, 0.0], [0.0, 25.0]],
    )

    assert high_prediction.mahalanobis_d2 < low_prediction.mahalanobis_d2
    assert high_prediction.innovation_covariance[1, 1] > low_prediction.innovation_covariance[1, 1]


def test_numpy_measurement_covariance_updates_filter() -> None:
    tracker = KalmanFilter2D(kalman_config_for_motion_profile("low"))
    tracker.update((0.0, 0.0), 0.0)

    state = tracker.update(
        (1.0, 0.0),
        1.0,
        measurement_noise=np.array([[0.1, 0.0], [0.0, 2.0]], dtype=np.float64),
    )

    assert state.position[0] > 0.0
