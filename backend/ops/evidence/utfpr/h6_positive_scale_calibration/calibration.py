from __future__ import annotations

import math
from collections.abc import Iterable

from domain.speed.lane_scale_calibration import (
    LaneScaleCalibrationMode,
    LaneScaleCalibrationSample,
    LaneSpeedCalibration,
    fit_lane_speed_calibration,
)

H6_CANDIDATE_ID = "h6_physical_positive_scale_oof_v1"
FROZEN_LANE_UNIVERSE = ("1", "2", "3")


def fit_positive_lane_scales(
    samples: Iterable[LaneScaleCalibrationSample],
) -> LaneSpeedCalibration:
    rows = tuple(samples)
    if not rows or any(not isinstance(row, LaneScaleCalibrationSample) for row in rows):
        raise ValueError("H6 requires positive finite lane calibration samples")
    if any(
        not _is_positive_finite(row.predicted_speed_kmh)
        or not _is_positive_finite(row.gt_speed_kmh)
        for row in rows
    ):
        raise ValueError("H6 training x and y must be finite and strictly positive")
    lanes = tuple(sorted({row.lane_id for row in rows}))
    if lanes != FROZEN_LANE_UNIVERSE:
        raise ValueError("H6 training fold must cover frozen lanes 1, 2, and 3 exactly")

    calibration = fit_lane_speed_calibration(
        rows,
        mode=LaneScaleCalibrationMode.SHRUNK_PER_LANE,
        shrinkage_strength=0.0,
    )
    scales = dict(calibration.lane_scales)
    if (
        calibration.mode is not LaneScaleCalibrationMode.SHRUNK_PER_LANE
        or calibration.shrinkage_strength != 0.0
        or tuple(sorted(scales)) != FROZEN_LANE_UNIVERSE
        or any(not math.isfinite(scale) or scale <= 0.0 for scale in scales.values())
    ):
        raise ValueError("H6 lane scale fit violates the positive through-origin contract")
    return calibration


def lane_scale_strict(calibration: LaneSpeedCalibration, lane_id: str) -> float:
    if (
        calibration.mode is not LaneScaleCalibrationMode.SHRUNK_PER_LANE
        or calibration.shrinkage_strength != 0.0
    ):
        raise ValueError("H6 requires zero-shrinkage per-lane scale calibration")
    scales = dict(calibration.lane_scales)
    if tuple(sorted(scales)) != FROZEN_LANE_UNIVERSE or lane_id not in scales:
        raise ValueError(f"H6 calibration has no strict scale for lane {lane_id}")
    scale = scales[lane_id]
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"H6 lane {lane_id} scale must be finite and positive")
    return scale


def apply_positive_scale_speed_and_sigma(
    raw_speed_kmh: float,
    raw_sigma_kmh: float,
    lane_id: str,
    calibration: LaneSpeedCalibration,
    *,
    final_speed_kmh: float | None = None,
    final_sigma_kmh: float | None = None,
) -> tuple[float, float]:
    final_speed = apply_positive_scale_speed(
        raw_speed_kmh,
        lane_id,
        calibration,
        final_speed_kmh=final_speed_kmh,
    )
    final_sigma = apply_positive_scale_sigma(
        raw_sigma_kmh,
        lane_id,
        calibration,
        final_sigma_kmh=final_sigma_kmh,
    )
    return final_speed, final_sigma


def apply_positive_scale_speed(
    raw_speed_kmh: float,
    lane_id: str,
    calibration: LaneSpeedCalibration,
    *,
    final_speed_kmh: float | None = None,
) -> float:
    if final_speed_kmh is not None:
        raise ValueError("H6 positive scale was already applied")
    raw_speed = _positive_finite(raw_speed_kmh, "raw_speed_kmh")
    scale = lane_scale_strict(calibration, lane_id)
    return _positive_finite(scale * raw_speed, "final_speed_kmh")


def apply_positive_scale_sigma(
    raw_sigma_kmh: float,
    lane_id: str,
    calibration: LaneSpeedCalibration,
    *,
    final_sigma_kmh: float | None = None,
) -> float:
    if final_sigma_kmh is not None:
        raise ValueError("H6 positive sigma scale was already applied")
    raw_sigma = _positive_finite(raw_sigma_kmh, "raw_sigma_kmh")
    scale = lane_scale_strict(calibration, lane_id)
    return _positive_finite(scale * raw_sigma, "final_sigma_kmh")


def _positive_finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite and positive")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{label} must be finite and positive")
    return number


def _is_positive_finite(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0.0
    )
