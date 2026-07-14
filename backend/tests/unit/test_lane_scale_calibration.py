from __future__ import annotations

import math

import pytest
from domain.speed.lane_scale_calibration import (
    LaneScaleCalibrationMode,
    LaneScaleCalibrationSample,
    fit_lane_speed_calibration,
)


def _sample(
    measurement_id: str,
    lane_id: str,
    predicted: float,
    truth: float,
) -> LaneScaleCalibrationSample:
    return LaneScaleCalibrationSample(
        measurement_id=measurement_id,
        lane_id=lane_id,
        predicted_speed_kmh=predicted,
        gt_speed_kmh=truth,
    )


def test_global_scale_is_fitted_through_the_origin() -> None:
    fit = fit_lane_speed_calibration(
        [
            _sample("a", "1", 10.0, 11.0),
            _sample("b", "2", 20.0, 22.0),
        ],
        mode=LaneScaleCalibrationMode.GLOBAL,
    )

    assert fit.global_scale == pytest.approx(1.1)
    assert fit.lane_scales == ()
    assert fit.scale_for("1") == pytest.approx(1.1)
    assert fit.apply(10.0, "1") == pytest.approx(11.0)
    assert fit.sample_count == 2


def test_lane_scale_is_shrunk_toward_the_training_global_scale() -> None:
    fit = fit_lane_speed_calibration(
        [
            _sample("a", "1", 10.0, 12.0),
            _sample("b", "1", 10.0, 12.0),
            _sample("c", "2", 10.0, 10.0),
            _sample("d", "2", 10.0, 10.0),
        ],
        mode=LaneScaleCalibrationMode.SHRUNK_PER_LANE,
        shrinkage_strength=2.0,
    )

    assert fit.global_scale == pytest.approx(1.1)
    assert dict(fit.lane_scales) == pytest.approx({"1": 1.15, "2": 1.05})
    assert fit.scale_for("missing") == pytest.approx(1.1)
    assert fit.apply(10.0, "1") == pytest.approx(11.5)
    assert fit.lane_sample_counts == (("1", 2), ("2", 2))


def test_per_lane_affine_fits_slope_and_offset() -> None:
    fit = fit_lane_speed_calibration(
        [
            _sample("a", "1", 1.0, 5.0),
            _sample("b", "1", 2.0, 7.0),
            _sample("c", "1", 3.0, 9.0),
            _sample("d", "2", 10.0, 15.0),
            _sample("e", "2", 20.0, 20.0),
            _sample("f", "2", 30.0, 25.0),
        ],
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
        required_lane_ids=("missing", "2", "1"),
    )

    assert dict(fit.lane_affines) == pytest.approx(
        {
            "1": (2.0, 3.0),
            "2": (0.5, 10.0),
            "missing": (fit.global_scale, 0.0),
        }
    )
    assert fit.lane_affine_fallbacks == (("missing", "fewer_than_two_samples"),)
    assert dict(fit.lane_sample_counts)["missing"] == 0
    assert fit.apply(4.0, "1") == pytest.approx(11.0)
    assert fit.apply(40.0, "2") == pytest.approx(30.0)
    assert fit.apply(4.0, "missing") == pytest.approx(4.0 * fit.global_scale)


def test_per_lane_affine_uses_explicit_deterministic_fallbacks() -> None:
    fit = fit_lane_speed_calibration(
        [
            _sample("a", "sparse", 10.0, 15.0),
            _sample("b", "constant", 20.0, 25.0),
            _sample("c", "constant", 20.0, 30.0),
            _sample("d", "stable", 30.0, 35.0),
            _sample("e", "stable", 40.0, 45.0),
        ],
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
    )

    assert dict(fit.lane_affine_fallbacks) == {
        "constant": "constant_prediction",
        "sparse": "fewer_than_two_samples",
    }
    assert dict(fit.lane_affines)["constant"] == pytest.approx((fit.global_scale, 0.0))
    assert dict(fit.lane_affines)["sparse"] == pytest.approx((fit.global_scale, 0.0))


@pytest.mark.parametrize(
    "invalid_sample",
    [
        ("a", "", 10.0, 11.0),
        ("a", "1", 0.0, 11.0),
        ("a", "1", float("nan"), 11.0),
        ("a", "1", 10.0, float("inf")),
    ],
)
def test_sample_rejects_invalid_training_values(
    invalid_sample: tuple[str, str, float, float],
) -> None:
    with pytest.raises(ValueError):
        _sample(*invalid_sample)


def test_fit_rejects_duplicate_training_measurements() -> None:
    samples = [
        _sample("duplicate", "1", 10.0, 11.0),
        _sample("duplicate", "2", 20.0, 22.0),
    ]

    with pytest.raises(ValueError, match="measurement_id"):
        fit_lane_speed_calibration(samples, mode=LaneScaleCalibrationMode.GLOBAL)


def test_fit_rejects_empty_training_or_invalid_shrinkage() -> None:
    with pytest.raises(ValueError, match="training sample"):
        fit_lane_speed_calibration([], mode=LaneScaleCalibrationMode.GLOBAL)
    with pytest.raises(ValueError, match="shrinkage_strength"):
        fit_lane_speed_calibration(
            [_sample("a", "1", 10.0, 11.0)],
            mode=LaneScaleCalibrationMode.SHRUNK_PER_LANE,
            shrinkage_strength=-1.0,
        )
    with pytest.raises(ValueError, match="does not use"):
        fit_lane_speed_calibration(
            [_sample("a", "1", 10.0, 11.0)],
            mode=LaneScaleCalibrationMode.GLOBAL,
            shrinkage_strength=1.0,
        )


def test_fit_is_exactly_invariant_to_training_iteration_order() -> None:
    samples = [_sample("large", "1", 1e8, 1e8)] + [
        _sample(f"small-{index:03d}", "1", 1.0, 2.0) for index in range(100)
    ]

    forward = fit_lane_speed_calibration(
        samples,
        mode=LaneScaleCalibrationMode.SHRUNK_PER_LANE,
        shrinkage_strength=2.0,
    )
    reverse = fit_lane_speed_calibration(
        reversed(samples),
        mode=LaneScaleCalibrationMode.SHRUNK_PER_LANE,
        shrinkage_strength=2.0,
    )

    assert forward == reverse


def test_affine_fit_is_exactly_invariant_to_training_iteration_order() -> None:
    samples = [
        _sample(f"lane-1-{index:03d}", "1", float(index), 1.25 * index + 3.0)
        for index in range(1, 101)
    ] + [
        _sample(f"lane-2-{index:03d}", "2", float(index), 0.75 * index + 5.0)
        for index in range(1, 101)
    ]

    forward = fit_lane_speed_calibration(
        samples,
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
    )
    reverse = fit_lane_speed_calibration(
        reversed(samples),
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
    )

    assert forward == reverse


def test_large_finite_shrinkage_keeps_lane_scale_finite() -> None:
    fit = fit_lane_speed_calibration(
        [_sample("a", "1", 1.0, 2.0)],
        mode=LaneScaleCalibrationMode.SHRUNK_PER_LANE,
        shrinkage_strength=1e308,
    )

    scale = fit.scale_for("1")
    assert math.isfinite(scale)
    assert scale == pytest.approx(2.0)


def test_affine_rejects_shrinkage_and_non_finite_parameters() -> None:
    with pytest.raises(ValueError, match="does not use shrinkage_strength"):
        fit_lane_speed_calibration(
            [_sample("a", "1", 10.0, 11.0)],
            mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
            shrinkage_strength=1.0,
        )

    with pytest.raises(ValueError, match="affine parameters must be finite"):
        fit_lane_speed_calibration(
            [
                _sample("baseline", "0", 1.0, 1.0),
                _sample("extreme-a", "1", 1e-308, 1.0),
                _sample("extreme-b", "1", 2e-308, 1e308),
            ],
            mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
        )
