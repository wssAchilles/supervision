from __future__ import annotations

import numpy as np
import pytest
from domain.speed.kalman import KalmanConfig, KalmanFilter2D, kalman_config_for_motion_profile


def test_kalman_filter_converges_on_uniform_vehicle_speed() -> None:
    config = kalman_config_for_motion_profile("low")
    tracker = KalmanFilter2D(config)

    states = [tracker.update((float(index), 0.0), timestamp_sec=float(index)) for index in range(8)]

    assert states[-1].speed_kmh == pytest.approx(3.6, abs=0.35)
    assert states[-1].velocity_mps[0] == pytest.approx(1.0, abs=0.1)
    assert states[-1].speed_confidence > 0.75


def test_high_process_noise_responds_faster_than_vehicle_profile_to_turning_motion() -> None:
    vehicle_filter = KalmanFilter2D(kalman_config_for_motion_profile("low"))
    pedestrian_filter = KalmanFilter2D(kalman_config_for_motion_profile("high"))
    positions = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 2.0), (2.0, 4.0)]

    vehicle_states = [
        vehicle_filter.update(position, timestamp_sec=float(index))
        for index, position in enumerate(positions)
    ]
    pedestrian_states = [
        pedestrian_filter.update(position, timestamp_sec=float(index))
        for index, position in enumerate(positions)
    ]

    assert pedestrian_states[-1].velocity_mps[1] > vehicle_states[-1].velocity_mps[1]
    assert pedestrian_states[-1].position[1] > vehicle_states[-1].position[1]


def test_kalman_filter_keeps_static_target_near_zero_speed() -> None:
    tracker = KalmanFilter2D(kalman_config_for_motion_profile("low"))

    states = [tracker.update((10.0, 5.0), timestamp_sec=float(index)) for index in range(6)]

    assert states[-1].speed_kmh == pytest.approx(0.0, abs=0.05)


def test_low_process_noise_and_velocity_initialization_are_explicit() -> None:
    zero = KalmanFilter2D(
        kalman_config_for_motion_profile(
            "low",
            low_process_noise=0.2,
            velocity_initialization="zero",
        )
    )
    two_point = KalmanFilter2D(
        kalman_config_for_motion_profile(
            "low",
            low_process_noise=0.2,
            velocity_initialization="two_point",
        )
    )

    zero.update((0.0, 0.0), timestamp_sec=0.0)
    two_point.update((0.0, 0.0), timestamp_sec=0.0)
    zero_state = zero.update((1.0, 0.0), timestamp_sec=1.0)
    two_point_state = two_point.update((1.0, 0.0), timestamp_sec=1.0)

    assert zero.config.process_noise == 0.2
    assert zero.config.velocity_initialization == "zero"
    assert two_point_state.velocity_mps[0] == pytest.approx(1.0)
    assert two_point_state.velocity_mps[0] > zero_state.velocity_mps[0]


def test_parallel_multiplier_one_preserves_h2_process_covariance_bytes() -> None:
    tracker = KalmanFilter2D(KalmanConfig(process_noise=0.2, measurement_noise=0.25))
    expected = (
        np.array(
            [
                [0.25, 0.0, 0.5, 0.0],
                [0.0, 0.25, 0.0, 0.5],
                [0.5, 0.0, 1.0, 0.0],
                [0.0, 0.5, 0.0, 1.0],
            ],
            dtype=float,
        )
        * 0.2
    )

    actual = tracker._process_noise_matrix(1.0, (3.0, 4.0))

    assert actual.tobytes() == expected.tobytes()


def test_parallel_process_covariance_is_directional_psd_and_zero_speed_falls_back() -> None:
    tracker = KalmanFilter2D(
        KalmanConfig(
            process_noise=0.2,
            measurement_noise=0.25,
            parallel_process_noise_multiplier=4.0,
        )
    )

    directional = tracker._process_noise_matrix(1.0, (3.0, 0.0))
    isotropic = tracker._process_noise_matrix(1.0, (0.0, 0.0))

    assert directional[2, 2] == pytest.approx(4.0 * directional[3, 3])
    np.testing.assert_array_equal(directional, directional.T)
    assert np.linalg.eigvalsh(directional).min() >= -1e-12
    np.testing.assert_array_equal(
        isotropic,
        KalmanFilter2D(KalmanConfig(0.2, 0.25))._process_noise_matrix(
            1.0,
            (0.0, 0.0),
        ),
    )


def test_two_point_direction_ignores_the_current_observation() -> None:
    def second_update_covariance(position: tuple[float, float]) -> np.ndarray:
        tracker = KalmanFilter2D(
            KalmanConfig(
                process_noise=0.2,
                measurement_noise=0.25,
                velocity_initialization="two_point",
                parallel_process_noise_multiplier=4.0,
            )
        )
        tracker.update((0.0, 0.0), timestamp_sec=0.0)
        return tracker.update(position, timestamp_sec=1.0).covariance

    np.testing.assert_array_equal(
        second_update_covariance((1.0, 0.0)),
        second_update_covariance((0.0, 1.0)),
    )


@pytest.mark.parametrize("multiplier", (0.5, float("nan"), float("inf")))
def test_parallel_process_noise_multiplier_fails_closed(multiplier: float) -> None:
    with pytest.raises(ValueError, match="parallel_process_noise_multiplier"):
        KalmanConfig(
            process_noise=0.2,
            measurement_noise=0.25,
            parallel_process_noise_multiplier=multiplier,
        )
