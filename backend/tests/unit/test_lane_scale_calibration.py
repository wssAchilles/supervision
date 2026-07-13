from __future__ import annotations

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
    assert fit.lane_sample_counts == (("1", 2), ("2", 2))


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
