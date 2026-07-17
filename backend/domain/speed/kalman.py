from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M = 0.1
MeasurementNoise: TypeAlias = float | list[list[float]] | NDArray[np.float64]


def floor_measurement_covariance(
    measurement_covariance: ArrayLike,
    variance_floor: float,
) -> NDArray[np.float64]:
    try:
        floor = float(variance_floor)
    except (TypeError, ValueError) as exc:
        raise ValueError("variance_floor must be a positive finite value") from exc
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("variance_floor must be a positive finite value")
    try:
        noise = np.asarray(measurement_covariance, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("measurement covariance must be a numeric 2x2 matrix") from exc
    if noise.shape != (2, 2):
        raise ValueError("measurement covariance must have shape (2, 2)")
    if not np.all(np.isfinite(noise)):
        raise ValueError("measurement covariance must be finite")
    covariance = ((noise + noise.T) * 0.5).astype(np.float64)
    covariance[0, 0] = max(float(covariance[0, 0]), floor)
    covariance[1, 1] = max(float(covariance[1, 1]), floor)
    min_eigenvalue = float(np.min(np.linalg.eigvalsh(covariance)))
    if min_eigenvalue < 1e-9:
        covariance += np.eye(2, dtype=np.float64) * (1e-9 - min_eigenvalue)
    return covariance


def _measurement_noise_matrix(
    measurement_noise: MeasurementNoise | None,
    default_measurement_noise: float,
) -> NDArray[np.float64]:
    if measurement_noise is None:
        return np.eye(2, dtype=np.float64) * float(default_measurement_noise)
    noise = np.asarray(measurement_noise, dtype=np.float64)
    if noise.ndim == 0:
        return np.eye(2, dtype=np.float64) * max(float(noise), 1e-6)
    if noise.shape != (2, 2):
        raise ValueError("measurement_noise matrix must have shape (2, 2)")
    covariance = ((noise + noise.T) * 0.5).astype(np.float64)
    covariance[0, 0] = max(float(covariance[0, 0]), 1e-6)
    covariance[1, 1] = max(float(covariance[1, 1]), 1e-6)
    min_eigenvalue = float(np.min(np.linalg.eigvalsh(covariance)))
    if min_eigenvalue < 1e-9:
        covariance = covariance + np.eye(2, dtype=np.float64) * (1e-9 - min_eigenvalue)
    return covariance


@dataclass(frozen=True)
class KalmanConfig:
    process_noise: float
    measurement_noise: float
    initial_position_variance: float = 10.0
    initial_velocity_variance: float = 10.0
    velocity_initialization: str = "zero"
    parallel_process_noise_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if self.velocity_initialization not in {"zero", "two_point"}:
            raise ValueError("velocity_initialization must be zero or two_point")
        if (
            not np.isfinite(self.parallel_process_noise_multiplier)
            or self.parallel_process_noise_multiplier < 1.0
        ):
            raise ValueError("parallel_process_noise_multiplier must be finite and at least 1")


@dataclass(frozen=True)
class KalmanState:
    position: tuple[float, float]
    velocity_mps: tuple[float, float]
    speed_kmh: float
    covariance: NDArray[np.float64]
    speed_confidence: float
    acceleration_mps2: float | None = None


@dataclass(frozen=True)
class KalmanMeasurementPrediction:
    predicted_position: tuple[float, float]
    innovation: NDArray[np.float64]
    innovation_covariance: NDArray[np.float64]
    mahalanobis_d2: float
    covariance_solver: str
    confidence_penalty: float = 0.0


class KalmanFilter2D:
    def __init__(self, config: KalmanConfig) -> None:
        self.config = config
        self._state: NDArray[np.float64] | None = None
        self._covariance: NDArray[np.float64] | None = None
        self._last_timestamp: float | None = None
        self._last_measurement: tuple[float, float] | None = None
        self._two_point_initialized = False

    @property
    def state(self) -> KalmanState | None:
        if self._state is None or self._covariance is None:
            return None
        return self._to_state()

    def update(
        self,
        position: tuple[float, float],
        timestamp_sec: float,
        measurement_noise: MeasurementNoise | None = None,
    ) -> KalmanState:
        measurement = np.array([[position[0]], [position[1]]], dtype=float)
        if self._state is None:
            self._state = np.array([[position[0]], [position[1]], [0.0], [0.0]], dtype=float)
            self._covariance = np.diag(
                [
                    self.config.initial_position_variance,
                    self.config.initial_position_variance,
                    self.config.initial_velocity_variance,
                    self.config.initial_velocity_variance,
                ]
            ).astype(np.float64)
            self._last_timestamp = timestamp_sec
            self._last_measurement = position
            return self._to_state()

        if self._last_timestamp is None or self._covariance is None:
            raise RuntimeError("kalman filter was not initialized correctly")

        delta_t = timestamp_sec - self._last_timestamp
        if delta_t <= 0:
            return self._to_state()

        process_noise_velocity = (
            float(self._state[2, 0]),
            float(self._state[3, 0]),
        )
        if (
            self.config.velocity_initialization == "two_point"
            and not self._two_point_initialized
            and self._last_measurement is not None
        ):
            self._state[2, 0] = (position[0] - self._last_measurement[0]) / delta_t
            self._state[3, 0] = (position[1] - self._last_measurement[1]) / delta_t
            self._two_point_initialized = True

        transition = self._transition_matrix(delta_t)
        process_noise = self._process_noise_matrix(delta_t, process_noise_velocity)
        predicted_state = transition @ self._state
        predicted_covariance = transition @ self._covariance @ transition.T + process_noise

        observation = self._observation_matrix()
        measurement_noise_matrix = self._measurement_noise_matrix(measurement_noise)
        innovation = measurement - observation @ predicted_state
        innovation_covariance = (
            observation @ predicted_covariance @ observation.T + measurement_noise_matrix
        )
        kalman_gain = predicted_covariance @ observation.T @ np.linalg.inv(innovation_covariance)

        self._state = predicted_state + kalman_gain @ innovation
        identity: NDArray[np.float64] = np.eye(4, dtype=float)
        self._covariance = (identity - kalman_gain @ observation) @ predicted_covariance
        if self._last_measurement is not None:
            measured_velocity = (
                (position[0] - self._last_measurement[0]) / delta_t,
                (position[1] - self._last_measurement[1]) / delta_t,
            )
            blend = min(0.95, self.config.process_noise / (self.config.process_noise + 1.0))
            self._state[2, 0] = (1.0 - blend) * self._state[2, 0] + blend * measured_velocity[0]
            self._state[3, 0] = (1.0 - blend) * self._state[3, 0] + blend * measured_velocity[1]
        self._last_timestamp = timestamp_sec
        self._last_measurement = position
        return self._to_state()

    def predict_measurement(
        self,
        position: tuple[float, float],
        timestamp_sec: float,
        measurement_noise: MeasurementNoise | None = None,
    ) -> KalmanMeasurementPrediction:
        measurement = np.array([[position[0]], [position[1]]], dtype=float)
        observation = self._observation_matrix()
        if self._state is None or self._covariance is None or self._last_timestamp is None:
            innovation_covariance = np.eye(
                2, dtype=np.float64
            ) * self.config.initial_position_variance + self._measurement_noise_matrix(
                measurement_noise
            )
            return KalmanMeasurementPrediction(
                predicted_position=position,
                innovation=np.zeros((2, 1), dtype=np.float64),
                innovation_covariance=innovation_covariance,
                mahalanobis_d2=0.0,
                covariance_solver="uninitialized",
            )
        delta_t = timestamp_sec - self._last_timestamp
        if delta_t <= 0:
            predicted_position = observation @ self._state
            innovation_covariance = (
                observation @ self._covariance @ observation.T
                + self._measurement_noise_matrix(measurement_noise)
            )
            innovation = measurement - predicted_position
            mahalanobis_d2, solver, penalty = self._mahalanobis_d2(
                innovation,
                innovation_covariance,
            )
            return KalmanMeasurementPrediction(
                predicted_position=(
                    float(predicted_position[0, 0]),
                    float(predicted_position[1, 0]),
                ),
                innovation=innovation.astype(np.float64),
                innovation_covariance=innovation_covariance.astype(np.float64),
                mahalanobis_d2=mahalanobis_d2,
                covariance_solver=solver,
                confidence_penalty=penalty,
            )
        transition = self._transition_matrix(delta_t)
        predicted_state = transition @ self._state
        predicted_covariance = (
            transition @ self._covariance @ transition.T
            + self._process_noise_matrix(
                delta_t,
                (float(self._state[2, 0]), float(self._state[3, 0])),
            )
        )
        predicted_position = observation @ predicted_state
        innovation = measurement - predicted_position
        innovation_covariance = (
            observation @ predicted_covariance @ observation.T
            + self._measurement_noise_matrix(measurement_noise)
        )
        mahalanobis_d2, solver, penalty = self._mahalanobis_d2(
            innovation,
            innovation_covariance,
        )
        return KalmanMeasurementPrediction(
            predicted_position=(
                float(predicted_position[0, 0]),
                float(predicted_position[1, 0]),
            ),
            innovation=innovation.astype(np.float64),
            innovation_covariance=innovation_covariance.astype(np.float64),
            mahalanobis_d2=mahalanobis_d2,
            covariance_solver=solver,
            confidence_penalty=penalty,
        )

    @staticmethod
    def _transition_matrix(delta_t: float) -> NDArray[np.float64]:
        return np.array(
            [
                [1.0, 0.0, delta_t, 0.0],
                [0.0, 1.0, 0.0, delta_t],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _observation_matrix() -> NDArray[np.float64]:
        return np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            dtype=np.float64,
        )

    def _measurement_noise_matrix(
        self,
        measurement_noise: MeasurementNoise | None = None,
    ) -> NDArray[np.float64]:
        return _measurement_noise_matrix(measurement_noise, self.config.measurement_noise)

    @staticmethod
    def _mahalanobis_d2(
        innovation: NDArray[np.float64],
        innovation_covariance: NDArray[np.float64],
    ) -> tuple[float, str, float]:
        penalty = 0.0
        solver = "solve"
        try:
            if np.linalg.cond(innovation_covariance) > 1e10:
                raise np.linalg.LinAlgError("ill-conditioned innovation covariance")
            solved = np.linalg.solve(innovation_covariance, innovation)
        except np.linalg.LinAlgError:
            penalty = 0.15
            solver = "jittered_solve"
            jittered = innovation_covariance + np.eye(2, dtype=np.float64) * 1e-6
            try:
                solved = np.linalg.solve(jittered, innovation)
            except np.linalg.LinAlgError:
                penalty = 0.3
                solver = "pinv"
                solved = np.linalg.pinv(jittered) @ innovation
        value = float((innovation.T @ solved)[0, 0])
        return max(0.0, value), solver, penalty

    def _process_noise_matrix(
        self,
        delta_t: float,
        velocity_mps: tuple[float, float],
    ) -> NDArray[np.float64]:
        dt2 = delta_t**2
        dt3 = delta_t**3
        dt4 = delta_t**4
        q = self.config.process_noise
        isotropic = (
            np.array(
                [
                    [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
                    [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
                    [dt3 / 2.0, 0.0, dt2, 0.0],
                    [0.0, dt3 / 2.0, 0.0, dt2],
                ],
                dtype=float,
            )
            * q
        )
        multiplier = self.config.parallel_process_noise_multiplier
        if multiplier == 1.0:
            return isotropic
        speed = float(np.hypot(*velocity_mps))
        if not np.isfinite(speed) or speed <= 1e-9:
            return isotropic
        direction = np.asarray(velocity_mps, dtype=np.float64) / speed
        acceleration_covariance = q * (
            np.eye(2, dtype=np.float64) + (multiplier - 1.0) * np.outer(direction, direction)
        )
        return np.block(
            [
                [dt4 / 4.0 * acceleration_covariance, dt3 / 2.0 * acceleration_covariance],
                [dt3 / 2.0 * acceleration_covariance, dt2 * acceleration_covariance],
            ]
        ).astype(np.float64)

    def _to_state(self) -> KalmanState:
        if self._state is None or self._covariance is None:
            raise RuntimeError("kalman filter has no state")
        vx = float(self._state[2, 0])
        vy = float(self._state[3, 0])
        speed_kmh = (vx**2 + vy**2) ** 0.5 * 3.6
        velocity_variance = max(float(self._covariance[2, 2] + self._covariance[3, 3]), 0.0)
        speed_confidence = 1.0 / (1.0 + 0.5 * velocity_variance**0.5)
        return KalmanState(
            position=(float(self._state[0, 0]), float(self._state[1, 0])),
            velocity_mps=(vx, vy),
            speed_kmh=float(speed_kmh),
            covariance=self._covariance.copy(),
            speed_confidence=float(max(0.0, min(1.0, speed_confidence))),
        )


class MetricGroundSpeedFilter(KalmanFilter2D):
    """Constant-velocity ground-plane speed filter using metric position covariance."""


class ConstantAccelerationKalmanFilter2D:
    def __init__(self, config: KalmanConfig) -> None:
        self.config = config
        self._state: NDArray[np.float64] | None = None
        self._covariance: NDArray[np.float64] | None = None
        self._last_timestamp: float | None = None

    @property
    def state(self) -> KalmanState | None:
        if self._state is None or self._covariance is None:
            return None
        return self._to_state()

    def update(
        self,
        position: tuple[float, float],
        timestamp_sec: float,
        measurement_noise: MeasurementNoise | None = None,
    ) -> KalmanState:
        measurement = np.array([[position[0]], [position[1]]], dtype=np.float64)
        if self._state is None:
            self._state = np.array(
                [[position[0]], [position[1]], [0.0], [0.0], [0.0], [0.0]],
                dtype=np.float64,
            )
            self._covariance = np.diag([10.0, 10.0, 10.0, 10.0, 4.0, 4.0]).astype(np.float64)
            self._last_timestamp = timestamp_sec
            return self._to_state()
        if self._last_timestamp is None or self._covariance is None:
            raise RuntimeError("constant acceleration filter was not initialized correctly")
        delta_t = timestamp_sec - self._last_timestamp
        if delta_t <= 0:
            return self._to_state()

        transition = self._transition_matrix(delta_t)
        predicted_state = transition @ self._state
        predicted_covariance = (
            transition @ self._covariance @ transition.T + self._process_noise_matrix(delta_t)
        )
        observation = self._observation_matrix()
        measurement_covariance = self._measurement_noise_matrix(measurement_noise)
        innovation = measurement - observation @ predicted_state
        innovation_covariance = (
            observation @ predicted_covariance @ observation.T + measurement_covariance
        )
        kalman_gain = predicted_covariance @ observation.T @ np.linalg.pinv(innovation_covariance)
        self._state = predicted_state + kalman_gain @ innovation
        self._covariance = (
            np.eye(6, dtype=np.float64) - kalman_gain @ observation
        ) @ predicted_covariance
        self._last_timestamp = timestamp_sec
        return self._to_state()

    def predict_measurement(
        self,
        position: tuple[float, float],
        timestamp_sec: float,
        measurement_noise: MeasurementNoise | None = None,
    ) -> KalmanMeasurementPrediction:
        measurement = np.array([[position[0]], [position[1]]], dtype=np.float64)
        observation = self._observation_matrix()
        if self._state is None or self._covariance is None or self._last_timestamp is None:
            covariance = np.eye(2, dtype=np.float64) * (
                self.config.initial_position_variance
            ) + self._measurement_noise_matrix(measurement_noise)
            return KalmanMeasurementPrediction(
                predicted_position=position,
                innovation=np.zeros((2, 1), dtype=np.float64),
                innovation_covariance=covariance,
                mahalanobis_d2=0.0,
                covariance_solver="uninitialized",
            )
        delta_t = max(timestamp_sec - self._last_timestamp, 0.0)
        transition = self._transition_matrix(delta_t)
        predicted_state = transition @ self._state
        predicted_covariance = (
            transition @ self._covariance @ transition.T + self._process_noise_matrix(delta_t)
        )
        predicted_position = observation @ predicted_state
        innovation = measurement - predicted_position
        innovation_covariance = (
            observation @ predicted_covariance @ observation.T
            + self._measurement_noise_matrix(measurement_noise)
        )
        mahalanobis_d2, solver, penalty = KalmanFilter2D._mahalanobis_d2(
            innovation,
            innovation_covariance,
        )
        return KalmanMeasurementPrediction(
            predicted_position=(
                float(predicted_position[0, 0]),
                float(predicted_position[1, 0]),
            ),
            innovation=innovation,
            innovation_covariance=innovation_covariance,
            mahalanobis_d2=mahalanobis_d2,
            covariance_solver=solver,
            confidence_penalty=penalty,
        )

    @staticmethod
    def _transition_matrix(delta_t: float) -> NDArray[np.float64]:
        half_dt2 = 0.5 * delta_t**2
        return np.array(
            [
                [1.0, 0.0, delta_t, 0.0, half_dt2, 0.0],
                [0.0, 1.0, 0.0, delta_t, 0.0, half_dt2],
                [0.0, 0.0, 1.0, 0.0, delta_t, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, delta_t],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _observation_matrix() -> NDArray[np.float64]:
        return np.array(
            [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
            dtype=np.float64,
        )

    def _process_noise_matrix(self, delta_t: float) -> NDArray[np.float64]:
        q = self.config.process_noise
        return (
            np.diag(
                [
                    delta_t**4 / 4.0,
                    delta_t**4 / 4.0,
                    delta_t**2,
                    delta_t**2,
                    max(delta_t, 1e-3),
                    max(delta_t, 1e-3),
                ]
            ).astype(np.float64)
            * q
        )

    def _measurement_noise_matrix(
        self,
        measurement_noise: MeasurementNoise | None = None,
    ) -> NDArray[np.float64]:
        return _measurement_noise_matrix(measurement_noise, self.config.measurement_noise)

    def _to_state(self) -> KalmanState:
        if self._state is None or self._covariance is None:
            raise RuntimeError("constant acceleration filter has no state")
        vx = float(self._state[2, 0])
        vy = float(self._state[3, 0])
        ax = float(self._state[4, 0])
        ay = float(self._state[5, 0])
        speed_kmh = (vx**2 + vy**2) ** 0.5 * 3.6
        velocity_variance = max(float(self._covariance[2, 2] + self._covariance[3, 3]), 0.0)
        speed_confidence = 1.0 / (1.0 + 0.5 * velocity_variance**0.5)
        return KalmanState(
            position=(float(self._state[0, 0]), float(self._state[1, 0])),
            velocity_mps=(vx, vy),
            speed_kmh=float(speed_kmh),
            covariance=self._covariance.copy(),
            speed_confidence=float(max(0.0, min(1.0, speed_confidence))),
            acceleration_mps2=float((ax**2 + ay**2) ** 0.5),
        )


def kalman_config_for_motion_profile(
    process_noise: str,
    *,
    low_process_noise: float = 0.05,
    velocity_initialization: str = "zero",
    parallel_process_noise_multiplier: float = 1.0,
) -> KalmanConfig:
    if not np.isfinite(low_process_noise) or low_process_noise <= 0.0:
        raise ValueError("low_process_noise must be a positive finite value")
    if process_noise == "low":
        return KalmanConfig(
            process_noise=float(low_process_noise),
            measurement_noise=0.25,
            velocity_initialization=velocity_initialization,
            parallel_process_noise_multiplier=parallel_process_noise_multiplier,
        )
    if process_noise == "high":
        return KalmanConfig(
            process_noise=4.0,
            measurement_noise=0.15,
            velocity_initialization=velocity_initialization,
            parallel_process_noise_multiplier=parallel_process_noise_multiplier,
        )
    return KalmanConfig(
        process_noise=0.5,
        measurement_noise=0.25,
        velocity_initialization=velocity_initialization,
        parallel_process_noise_multiplier=parallel_process_noise_multiplier,
    )
