from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class LaneScaleCalibrationMode(StrEnum):
    GLOBAL = "global"
    SHRUNK_PER_LANE = "shrunk_per_lane"


@dataclass(frozen=True)
class LaneScaleCalibrationSample:
    measurement_id: str
    lane_id: str
    predicted_speed_kmh: float
    gt_speed_kmh: float

    def __post_init__(self) -> None:
        measurement_id = _non_empty_string(self.measurement_id, "measurement_id")
        lane_id = _non_empty_string(self.lane_id, "lane_id")
        predicted = _positive_finite(self.predicted_speed_kmh, "predicted_speed_kmh")
        truth = _positive_finite(self.gt_speed_kmh, "gt_speed_kmh")
        object.__setattr__(self, "measurement_id", measurement_id)
        object.__setattr__(self, "lane_id", lane_id)
        object.__setattr__(self, "predicted_speed_kmh", predicted)
        object.__setattr__(self, "gt_speed_kmh", truth)


@dataclass(frozen=True)
class LaneSpeedCalibration:
    mode: LaneScaleCalibrationMode
    global_scale: float
    lane_scales: tuple[tuple[str, float], ...]
    lane_sample_counts: tuple[tuple[str, int], ...]
    sample_count: int
    shrinkage_strength: float

    def scale_for(self, lane_id: str | None) -> float:
        if lane_id is not None:
            scale = dict(self.lane_scales).get(str(lane_id))
            if scale is not None:
                return scale
        return self.global_scale


def fit_lane_speed_calibration(
    samples: Iterable[LaneScaleCalibrationSample],
    *,
    mode: LaneScaleCalibrationMode,
    shrinkage_strength: float = 0.0,
) -> LaneSpeedCalibration:
    """Fit scale only from the training cohort supplied by the caller."""
    if not isinstance(mode, LaneScaleCalibrationMode):
        raise ValueError("mode must be a LaneScaleCalibrationMode")
    shrinkage = _non_negative_finite(shrinkage_strength, "shrinkage_strength")
    if mode is LaneScaleCalibrationMode.GLOBAL and shrinkage != 0.0:
        raise ValueError("global calibration does not use shrinkage_strength")
    rows = tuple(samples)
    if not rows:
        raise ValueError("at least one training sample is required")
    if any(not isinstance(row, LaneScaleCalibrationSample) for row in rows):
        raise TypeError("training samples must be LaneScaleCalibrationSample values")
    measurement_ids = [row.measurement_id for row in rows]
    if len(measurement_ids) != len(set(measurement_ids)):
        raise ValueError("training measurement_id values must be unique")

    global_scale = _least_squares_scale(rows)
    by_lane: dict[str, list[LaneScaleCalibrationSample]] = {}
    for row in rows:
        by_lane.setdefault(row.lane_id, []).append(row)
    counts = tuple(sorted((lane_id, len(lane_rows)) for lane_id, lane_rows in by_lane.items()))

    lane_scales: tuple[tuple[str, float], ...] = ()
    if mode is LaneScaleCalibrationMode.SHRUNK_PER_LANE:
        lane_scales = tuple(
            sorted(
                (
                    lane_id,
                    (len(lane_rows) * _least_squares_scale(lane_rows) + shrinkage * global_scale)
                    / (len(lane_rows) + shrinkage),
                )
                for lane_id, lane_rows in by_lane.items()
            )
        )
    return LaneSpeedCalibration(
        mode=mode,
        global_scale=global_scale,
        lane_scales=lane_scales,
        lane_sample_counts=counts,
        sample_count=len(rows),
        shrinkage_strength=shrinkage,
    )


def _least_squares_scale(samples: Iterable[LaneScaleCalibrationSample]) -> float:
    rows = tuple(samples)
    denominator = sum(row.predicted_speed_kmh**2 for row in rows)
    scale = sum(row.predicted_speed_kmh * row.gt_speed_kmh for row in rows) / denominator
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("fitted lane speed scale must be finite and positive")
    return scale


def _non_empty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _positive_finite(value: object, label: str) -> float:
    number = _non_negative_finite(value, label)
    if number <= 0.0:
        raise ValueError(f"{label} must be positive")
    return number


def _non_negative_finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return number
