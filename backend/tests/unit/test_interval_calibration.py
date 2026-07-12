from __future__ import annotations

import math

import pytest


def test_interval_calibration_preserves_ordered_radii() -> None:
    from domain.speed.interval_calibration import IntervalCalibration

    calibration = IntervalCalibration(p50_radius=0.75, p90_radius=1.8)

    assert calibration.p50_radius == 0.75
    assert calibration.p90_radius == 1.8


@pytest.mark.parametrize(
    ("p50_radius", "p90_radius", "message"),
    [
        (True, 1.0, "p50_radius must be a finite number"),
        (0.5, False, "p90_radius must be a finite number"),
        (math.nan, 1.0, "p50_radius must be a finite number"),
        (0.5, math.inf, "p90_radius must be a finite number"),
        (10**1000, 1.0, "p50_radius must be a finite number"),
        (-0.1, 1.0, "p50_radius must be non-negative"),
        (0.5, -0.1, "p90_radius must be non-negative"),
        (1.1, 1.0, "p50_radius must not exceed p90_radius"),
    ],
)
def test_interval_calibration_rejects_invalid_radii(
    p50_radius: object,
    p90_radius: object,
    message: str,
) -> None:
    from domain.speed.interval_calibration import IntervalCalibration

    with pytest.raises(ValueError, match=message):
        IntervalCalibration(p50_radius=p50_radius, p90_radius=p90_radius)  # type: ignore[arg-type]
