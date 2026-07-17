from __future__ import annotations

import hashlib
import json
import math
from numbers import Real
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Covariance2x2: TypeAlias = tuple[tuple[float, float], tuple[float, float]]

_PSD_NEGATIVE_TOLERANCE = 1e-9

UNCERTAINTY_MODEL_ID = "offline_covariance_delta_method_stage_support_v1"
UNCERTAINTY_FORMULA_CONTRACT = {
    "affine_sigma": "abs(slope)*sigma",
    "filtered_velocity_covariance": "kalman_state_covariance_vx_vy_block",
    "filtered_velocity_formula": "3.6*sqrt(unit_v.T@P_vv@unit_v)",
    "position_pair_formula": "3.6*sqrt(unit_d.T@(Sigma0+Sigma1)@unit_d/dt^2)",
    "raw_position_support": "adjacent_metric_observation_v2_source_points",
    "reconstructed_position_covariance": "carried_or_convex_interpolated_source_covariance",
    "reconstructed_position_support": "adjacent_reconstructed_points_approximation",
    "schema_version": 1,
    "timestamp_uncertainty_s": 0,
    "zero_vector_direction": "largest_covariance_eigenvalue",
}
UNCERTAINTY_FORMULA_HASH = hashlib.sha256(
    json.dumps(
        UNCERTAINTY_FORMULA_CONTRACT,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
).hexdigest()


def validate_and_symmetrize_covariance_2x2(
    covariance: object,
    *,
    label: str = "covariance",
) -> Covariance2x2:
    """Validate an offline 2D covariance and deterministically correct roundoff."""
    matrix = _finite_matrix_2x2(covariance, label)
    symmetric = (matrix + matrix.T) * 0.5
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    minimum = float(eigenvalues[0])
    if minimum < -_PSD_NEGATIVE_TOLERANCE:
        raise ValueError(f"{label} must be positive-semidefinite")
    if minimum < 0.0:
        corrected_eigenvalues = np.maximum(eigenvalues, 0.0)
        symmetric = eigenvectors @ np.diag(corrected_eigenvalues) @ eigenvectors.T
        symmetric = (symmetric + symmetric.T) * 0.5
    return _as_covariance_tuple(symmetric)


def propagate_position_pair_speed_sigma_kmh(
    start_position_m: object,
    end_position_m: object,
    start_world_covariance_m2: object,
    end_world_covariance_m2: object,
    delta_t_s: float,
) -> float:
    """Propagate two independent world-position covariances to speed sigma."""
    delta_t = _finite_real(delta_t_s, "delta_t_s")
    if delta_t <= 0.0:
        raise ValueError("delta_t_s must be positive")
    start = _finite_vector_2d(start_position_m, "start_position_m")
    end = _finite_vector_2d(end_position_m, "end_position_m")
    start_covariance = np.asarray(
        validate_and_symmetrize_covariance_2x2(
            start_world_covariance_m2,
            label="start_world_covariance_m2",
        ),
        dtype=np.float64,
    )
    end_covariance = np.asarray(
        validate_and_symmetrize_covariance_2x2(
            end_world_covariance_m2,
            label="end_world_covariance_m2",
        ),
        dtype=np.float64,
    )
    displacement = end - start
    variance = _directional_variance(displacement, start_covariance + end_covariance)
    return float(3.6 * math.sqrt(variance / delta_t**2))


def propagate_kalman_velocity_speed_sigma_kmh(
    velocity_mps: object,
    kalman_velocity_covariance_m2ps2: object,
) -> float:
    """Propagate the explicit Kalman [vx, vy] covariance to speed sigma."""
    velocity = _finite_vector_2d(velocity_mps, "velocity_mps")
    covariance = np.asarray(
        validate_and_symmetrize_covariance_2x2(
            kalman_velocity_covariance_m2ps2,
            label="kalman_velocity_covariance_m2ps2",
        ),
        dtype=np.float64,
    )
    variance = _directional_variance(velocity, covariance)
    return float(3.6 * math.sqrt(variance))


def propagate_affine_sigma(
    sigma: float,
    slope: float,
    offset: float = 0.0,
) -> float:
    """Propagate sigma through y = slope * x + offset."""
    input_sigma = _finite_real(sigma, "sigma")
    if input_sigma < 0.0:
        raise ValueError("sigma must be non-negative")
    finite_slope = _finite_real(slope, "slope")
    _finite_real(offset, "offset")
    return float(abs(finite_slope) * input_sigma)


def interpolate_covariance_2x2(
    left_covariance: object,
    right_covariance: object,
    ratio: float,
) -> Covariance2x2:
    """Return the deterministic convex interpolation of two offline covariances."""
    weight = _finite_real(ratio, "ratio")
    if not 0.0 <= weight <= 1.0:
        raise ValueError("ratio must be within [0, 1]")
    left = np.asarray(
        validate_and_symmetrize_covariance_2x2(left_covariance, label="left_covariance"),
        dtype=np.float64,
    )
    right = np.asarray(
        validate_and_symmetrize_covariance_2x2(right_covariance, label="right_covariance"),
        dtype=np.float64,
    )
    return _as_covariance_tuple((1.0 - weight) * left + weight * right)


def _directional_variance(
    vector: NDArray[np.float64],
    covariance: NDArray[np.float64],
) -> float:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return max(float(np.linalg.eigvalsh(covariance)[-1]), 0.0)
    direction = vector / norm
    return max(float(direction @ covariance @ direction), 0.0)


def _finite_matrix_2x2(value: object, label: str) -> NDArray[np.float64]:
    try:
        matrix = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a numeric finite 2x2 matrix") from exc
    if matrix.shape != (2, 2):
        raise ValueError(f"{label} must be a numeric finite 2x2 matrix")
    return np.asarray(
        [_finite_real(item, label) for item in matrix.flat],
        dtype=np.float64,
    ).reshape(2, 2)


def _finite_vector_2d(value: object, label: str) -> NDArray[np.float64]:
    try:
        vector = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain two finite numbers") from exc
    if vector.shape != (2,):
        raise ValueError(f"{label} must contain two finite numbers")
    return np.asarray([_finite_real(item, label) for item in vector], dtype=np.float64)


def _finite_real(value: object, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.integer, np.floating),
    ):
        raise ValueError(f"{label} must contain finite real numbers")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must contain finite real numbers")
    return result


def _as_covariance_tuple(matrix: NDArray[np.float64]) -> Covariance2x2:
    return (
        (float(matrix[0, 0]), float(matrix[0, 1])),
        (float(matrix[1, 0]), float(matrix[1, 1])),
    )
