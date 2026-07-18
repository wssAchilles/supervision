from __future__ import annotations

import pytest
from domain.speed.lane_scale_calibration import (
    LaneScaleCalibrationMode,
    LaneScaleCalibrationSample,
    LaneSpeedCalibration,
    fit_lane_speed_calibration,
)
from ops.evidence.utfpr.h6_positive_scale_calibration import (
    apply_positive_scale_speed_and_sigma,
    fit_positive_lane_scales,
)


def test_free_affine_can_predict_negative_speed() -> None:
    calibration = fit_lane_speed_calibration(
        (
            LaneScaleCalibrationSample("m-1", "1", 10.0, 10.0),
            LaneScaleCalibrationSample("m-2", "1", 20.0, 30.0),
        ),
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
        required_lane_ids=("1",),
    )

    assert calibration.apply(2.0, "1") == pytest.approx(-6.0)


def _positive_samples() -> tuple[LaneScaleCalibrationSample, ...]:
    return (
        LaneScaleCalibrationSample("m-1", "1", 10.0, 12.0),
        LaneScaleCalibrationSample("m-2", "1", 20.0, 24.0),
        LaneScaleCalibrationSample("m-3", "2", 10.0, 8.0),
        LaneScaleCalibrationSample("m-4", "2", 20.0, 16.0),
        LaneScaleCalibrationSample("m-5", "3", 10.0, 15.0),
        LaneScaleCalibrationSample("m-6", "3", 20.0, 30.0),
    )


def test_h6_reuses_zero_shrinkage_closed_form_with_zero_intercept() -> None:
    calibration = fit_positive_lane_scales(reversed(_positive_samples()))

    assert calibration.mode is LaneScaleCalibrationMode.SHRUNK_PER_LANE
    assert calibration.shrinkage_strength == 0.0
    assert dict(calibration.lane_scales) == pytest.approx({"1": 1.2, "2": 0.8, "3": 1.5})
    assert calibration.lane_affines == ()


def test_h6_rejects_missing_lane_and_bypasses_global_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="frozen lanes"):
        fit_positive_lane_scales(_positive_samples()[:-2])

    calibration = fit_positive_lane_scales(_positive_samples())
    monkeypatch.setattr(
        LaneSpeedCalibration,
        "scale_for",
        lambda *_args: (_ for _ in ()).throw(AssertionError("global fallback used")),
    )

    assert apply_positive_scale_speed_and_sigma(10.0, 2.0, "1", calibration) == pytest.approx(
        (12.0, 2.4)
    )
    with pytest.raises(ValueError, match="strict scale"):
        apply_positive_scale_speed_and_sigma(10.0, 2.0, "missing", calibration)


@pytest.mark.parametrize("field", ("predicted_speed_kmh", "gt_speed_kmh"))
def test_h6_fit_rejects_non_positive_or_non_finite_training_values(field: str) -> None:
    rows = list(_positive_samples())
    object.__setattr__(rows[0], field, -1.0)

    with pytest.raises(ValueError, match="strictly positive"):
        fit_positive_lane_scales(rows)


def test_h6_speed_and_sigma_are_scaled_exactly_once() -> None:
    calibration = fit_positive_lane_scales(_positive_samples())

    assert apply_positive_scale_speed_and_sigma(10.0, 2.0, "3", calibration) == pytest.approx(
        (15.0, 3.0)
    )
    with pytest.raises(ValueError, match="already applied"):
        apply_positive_scale_speed_and_sigma(
            10.0,
            2.0,
            "3",
            calibration,
            final_speed_kmh=15.0,
        )
    with pytest.raises(ValueError, match="sigma scale was already applied"):
        apply_positive_scale_speed_and_sigma(
            10.0,
            2.0,
            "3",
            calibration,
            final_sigma_kmh=3.0,
        )


@pytest.mark.parametrize("value", (0.0, -1.0, float("nan"), float("inf")))
def test_h6_rejects_non_positive_or_non_finite_application(value: float) -> None:
    calibration = fit_positive_lane_scales(_positive_samples())

    with pytest.raises(ValueError, match="finite and positive"):
        apply_positive_scale_speed_and_sigma(value, 1.0, "1", calibration)
