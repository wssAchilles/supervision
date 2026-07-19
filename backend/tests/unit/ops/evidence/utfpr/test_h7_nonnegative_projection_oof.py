from __future__ import annotations

import math

import pytest
from ops.evidence.utfpr.h7_nonnegative_projection_oof.calibration import (
    FROZEN_LANE_UNIVERSE,
    SignedAffineSample,
    apply_signed_affine_once,
    fit_signed_lane_affine,
    project_nonnegative_once,
)
from ops.evidence.utfpr.h7_nonnegative_projection_oof.contracts import (
    FIXED_DENOMINATOR,
    canonical_output_hash,
)
from ops.evidence.utfpr.h7_nonnegative_projection_oof.evaluation import (
    OOFRow,
    evaluate_validation_rows,
    fit_nested_fold,
    strict_order_statistic,
    strict_order_statistics,
)
from ops.evidence.utfpr.h7_nonnegative_projection_oof.runner import (
    _adjudicate,
    _not_worse,
)


def _samples() -> tuple[SignedAffineSample, ...]:
    return tuple(
        SignedAffineSample(
            measurement_id=f"{lane}-{i}",
            lane_id=lane,
            raw_speed_kmh=x,
            gt_speed_kmh=y,
        )
        for lane, scale in (("1", 1.2), ("2", 0.8), ("3", 1.5))
        for i, (x, y) in enumerate(((10.0, scale * 10.0), (20.0, scale * 20.0)))
    )


def test_signed_affine_fits_all_frozen_lanes_without_fallback() -> None:
    fit = fit_signed_lane_affine(reversed(_samples()))

    assert tuple(fit.lane_affines) == FROZEN_LANE_UNIVERSE
    assert dict(fit.parameters)["1"] == pytest.approx((1.2, 0.0))
    assert fit.fallbacks == ()


@pytest.mark.parametrize(
    "rows",
    [
        _samples()[:-2],
        _samples() + (_samples()[0],),
    ],
)
def test_signed_affine_fails_closed_for_lane_contract(rows: tuple[SignedAffineSample, ...]) -> None:
    with pytest.raises(ValueError):
        fit_signed_lane_affine(rows)


def test_signed_affine_rejects_constant_x_and_nonfinite_values() -> None:
    rows = list(_samples())
    rows[0] = SignedAffineSample("1-a", "1", 10.0, 10.0)
    rows[1] = SignedAffineSample("1-b", "1", 10.0, 11.0)
    with pytest.raises(ValueError, match="distinct"):
        fit_signed_lane_affine(rows)

    rows[1] = SignedAffineSample("1-b", "1", 20.0, math.inf)
    with pytest.raises(ValueError, match="finite"):
        fit_signed_lane_affine(rows)


def test_projection_preserves_negative_signed_value_and_rejects_second_application() -> None:
    result = project_nonnegative_once(-2.0)

    assert result.signed_speed_kmh == -2.0
    assert result.projected_speed_kmh == 0.0
    assert result.projection_count == 1
    assert result.negative_before is True
    with pytest.raises(ValueError, match="already applied"):
        project_nonnegative_once(
            result.projected_speed_kmh,
            projection_count=result.projection_count,
        )


def test_affine_sigma_uses_abs_slope_exactly_once() -> None:
    fit = fit_signed_lane_affine(_samples())
    signed, sigma = apply_signed_affine_once(10.0, 2.0, "1", fit)

    assert signed == pytest.approx(12.0)
    assert sigma == pytest.approx(2.4)
    with pytest.raises(ValueError, match="already applied"):
        apply_signed_affine_once(
            10.0,
            2.0,
            "1",
            fit,
            signed_speed_kmh=signed,
            final_sigma_kmh=sigma,
        )


def test_nested_fold_rejects_training_validation_id_overlap() -> None:
    row = OOFRow("m-1", "1", 10.0, 1.0, 10.0)
    with pytest.raises(ValueError, match="overlap"):
        fit_nested_fold((row,), (row,))


def test_strict_order_statistic_checks_rank() -> None:
    assert strict_order_statistic((3.0, 1.0, 2.0), 0.5) == 2.0
    assert set(strict_order_statistics(tuple(range(1, 10)))) == {0.5, 0.9}
    with pytest.raises(ValueError, match="rank"):
        strict_order_statistic((1.0,), 0.9)


def test_output_hash_is_canonical_and_fixed_denominator_is_frozen() -> None:
    assert FIXED_DENOMINATOR == 72
    left = ({"measurement_id": "b", "value": 2}, {"measurement_id": "a", "value": 1})
    right = tuple(reversed(left))
    assert canonical_output_hash(left) == canonical_output_hash(right)


def test_uncertainty_failure_preserves_projected_point() -> None:
    fit = fit_signed_lane_affine(_samples())

    row = evaluate_validation_rows((OOFRow("m-1", "1", 10.0, None, 12.0),), fit)[0]

    assert row.projected_speed_kmh == pytest.approx(12.0)
    assert row.final_sigma_kmh is None
    assert row.score is None


def test_adjudication_uses_real_retained_metrics_for_every_scope() -> None:
    passing = {"mae_kmh": 1.0, "rmse_kmh": 1.0}
    worse = {"mae_kmh": 1.1, "rmse_kmh": 1.0}
    candidate = {
        scope: dict(passing) for scope in ("pooled", "D0", "D1", "D2", "D3", "lane_1", "mature")
    }
    retained = {scope: dict(passing) for scope in candidate}
    candidate["D2"] = worse
    intervals = {
        "interval_success_count": 72,
        "uncertainty_failure_count": 0,
        "calibration_failure_count": 0,
        "P50": {"coverage_count": 35},
        "P90": {"coverage_count": 64},
    }

    result = _adjudicate(candidate, retained, intervals)

    assert result["point_scope_checks"]["D2"] is False
    assert result["point_model_status"] == "failed"
    assert result["promotion_status"] == "not_admitted"
    assert result["retained_winner_candidate_id"] == "interval_ols_stage_isolated"
    assert _not_worse({}, passing) is False
