from __future__ import annotations

import math

import numpy as np
import pytest
from domain.speed.uncertainty_propagation import (
    UNCERTAINTY_FORMULA_CONTRACT,
    UNCERTAINTY_FORMULA_HASH,
    UNCERTAINTY_MODEL_ID,
    interpolate_covariance_2x2,
    propagate_affine_sigma,
    propagate_kalman_velocity_speed_sigma_kmh,
    propagate_position_pair_speed_sigma_kmh,
    validate_and_symmetrize_covariance_2x2,
)


def test_offline_uncertainty_formula_contract_is_stable_and_stage_explicit() -> None:
    assert UNCERTAINTY_MODEL_ID == "offline_covariance_delta_method_stage_support_v1"
    assert UNCERTAINTY_FORMULA_HASH == (
        "483f1033c4aed6dd80c226035286c5b377e91e5f4064ef83a0b5ef5b93b58de3"
    )
    assert (
        UNCERTAINTY_FORMULA_CONTRACT["reconstructed_position_support"]
        == "adjacent_reconstructed_points_approximation"
    )
    assert UNCERTAINTY_FORMULA_CONTRACT["timestamp_uncertainty_s"] == 0


@pytest.mark.parametrize(
    "covariance",
    [
        [[1.0, 0.0]],
        [[1.0, 0.0], [0.0, float("nan")]],
        [[1.0, "not-numeric"], [0.0, 1.0]],
        [[1.0, 0.0], [0.0, -1e-8]],
    ],
)
def test_covariance_validation_rejects_invalid_or_non_psd_values(
    covariance: object,
) -> None:
    with pytest.raises(ValueError):
        validate_and_symmetrize_covariance_2x2(covariance)


def test_covariance_validation_symmetrizes_and_clamps_tiny_negative_eigenvalue() -> None:
    symmetrized = validate_and_symmetrize_covariance_2x2([[1.0, 0.2], [0.0, 1.0]])
    corrected = validate_and_symmetrize_covariance_2x2([[1.0, 0.0], [0.0, -5e-10]])
    symmetric_matrix = np.asarray(symmetrized, dtype=np.float64)
    matrix = np.asarray(corrected, dtype=np.float64)

    np.testing.assert_allclose(symmetric_matrix, [[1.0, 0.1], [0.1, 1.0]])
    assert float(np.min(np.linalg.eigvalsh(matrix))) >= -1e-15


@pytest.mark.parametrize("delta_t_s", [0.0, -0.1])
def test_position_pair_propagation_rejects_non_positive_delta_t(delta_t_s: float) -> None:
    with pytest.raises(ValueError, match="delta_t_s must be positive"):
        propagate_position_pair_speed_sigma_kmh(
            (0.0, 0.0),
            (1.0, 0.0),
            [[0.01, 0.0], [0.0, 0.01]],
            [[0.01, 0.0], [0.0, 0.01]],
            delta_t_s,
        )


def test_position_pair_propagation_matches_delta_method() -> None:
    sigma = propagate_position_pair_speed_sigma_kmh(
        (0.0, 0.0),
        (3.0, 0.0),
        [[0.04, 0.0], [0.0, 0.09]],
        [[0.01, 0.0], [0.0, 0.16]],
        2.0,
    )

    assert sigma == pytest.approx(3.6 * math.sqrt(0.05 / 2.0**2))


def test_zero_displacement_and_velocity_use_finite_conservative_direction() -> None:
    position_sigma = propagate_position_pair_speed_sigma_kmh(
        (2.0, 3.0),
        (2.0, 3.0),
        [[0.04, 0.0], [0.0, 0.09]],
        [[0.01, 0.0], [0.0, 0.16]],
        2.0,
    )
    velocity_sigma = propagate_kalman_velocity_speed_sigma_kmh(
        (0.0, 0.0),
        [[0.04, 0.0], [0.0, 0.09]],
    )

    assert position_sigma == pytest.approx(3.6 * math.sqrt(0.25 / 2.0**2))
    assert velocity_sigma == pytest.approx(3.6 * math.sqrt(0.09))
    assert math.isfinite(position_sigma)
    assert math.isfinite(velocity_sigma)


def test_velocity_propagation_matches_speed_delta_method() -> None:
    sigma = propagate_kalman_velocity_speed_sigma_kmh(
        (0.0, 4.0),
        [[0.04, 0.01], [0.01, 0.09]],
    )

    assert sigma == pytest.approx(3.6 * math.sqrt(0.09))


def test_covariance_increase_makes_speed_sigma_nondecreasing() -> None:
    position_low = propagate_position_pair_speed_sigma_kmh(
        (0.0, 0.0),
        (1.0, 1.0),
        [[0.01, 0.0], [0.0, 0.01]],
        [[0.01, 0.0], [0.0, 0.01]],
        1.0,
    )
    position_high = propagate_position_pair_speed_sigma_kmh(
        (0.0, 0.0),
        (1.0, 1.0),
        [[0.04, 0.0], [0.0, 0.04]],
        [[0.04, 0.0], [0.0, 0.04]],
        1.0,
    )
    velocity_low = propagate_kalman_velocity_speed_sigma_kmh(
        (1.0, 1.0),
        [[0.01, 0.0], [0.0, 0.01]],
    )
    velocity_high = propagate_kalman_velocity_speed_sigma_kmh(
        (1.0, 1.0),
        [[0.04, 0.0], [0.0, 0.04]],
    )

    assert position_high >= position_low
    assert velocity_high >= velocity_low


def test_affine_sigma_uses_absolute_slope_and_ignores_offset() -> None:
    without_offset = propagate_affine_sigma(1.5, slope=-2.0)
    with_offset = propagate_affine_sigma(1.5, slope=-2.0, offset=1000.0)

    assert without_offset == pytest.approx(3.0)
    assert with_offset == without_offset


def test_covariance_interpolation_is_convex_and_deterministic() -> None:
    arguments = (
        [[1.0, 0.2], [0.2, 2.0]],
        [[3.0, 0.6], [0.6, 6.0]],
        0.25,
    )

    first = interpolate_covariance_2x2(*arguments)
    second = interpolate_covariance_2x2(*arguments)

    np.testing.assert_allclose(first, ((1.5, 0.3), (0.3, 3.0)))
    assert second == first
