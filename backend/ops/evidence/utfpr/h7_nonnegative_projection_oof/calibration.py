from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass

FROZEN_LANE_UNIVERSE = ("1", "2", "3")


@dataclass(frozen=True)
class SignedAffineSample:
    measurement_id: str
    lane_id: str
    raw_speed_kmh: float
    gt_speed_kmh: float


@dataclass(frozen=True)
class SignedAffineCalibration:
    lane_affines: tuple[str, ...]
    parameters: tuple[tuple[str, tuple[float, float]], ...]
    sample_counts: tuple[tuple[str, int], ...]
    fallbacks: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ProjectionResult:
    signed_speed_kmh: float
    projected_speed_kmh: float
    projection_count: int
    negative_before: bool
    zero_after: bool


def fit_signed_lane_affine(
    samples: Iterable[SignedAffineSample],
    *,
    lane_universe: tuple[str, ...] = FROZEN_LANE_UNIVERSE,
) -> SignedAffineCalibration:
    rows = tuple(samples)
    if tuple(sorted(lane_universe)) != FROZEN_LANE_UNIVERSE:
        raise ValueError("H7 lane universe is frozen to lanes 1, 2, and 3")
    if not rows:
        raise ValueError("signed affine training requires samples")
    if any(not isinstance(row, SignedAffineSample) for row in rows):
        raise TypeError("signed affine training requires SignedAffineSample values")
    ids = tuple(row.measurement_id for row in rows)
    if len(ids) != len(set(ids)):
        raise ValueError("training measurement IDs must be unique")
    if set(row.lane_id for row in rows) != set(lane_universe):
        raise ValueError("signed affine training must cover frozen lanes")

    by_lane: dict[str, list[SignedAffineSample]] = {lane: [] for lane in lane_universe}
    for row in rows:
        if row.lane_id not in by_lane:
            raise ValueError("unknown lane in signed affine training")
        if not _positive_finite(row.raw_speed_kmh) or not _nonnegative_finite(row.gt_speed_kmh):
            raise ValueError("signed affine training values must be finite with positive raw speed")
        by_lane[row.lane_id].append(row)

    parameters: list[tuple[str, tuple[float, float]]] = []
    counts: list[tuple[str, int]] = []
    for lane in lane_universe:
        lane_rows = by_lane[lane]
        if len(lane_rows) < 2:
            raise ValueError(f"lane {lane} requires at least two samples")
        if len({row.raw_speed_kmh for row in lane_rows}) < 2:
            raise ValueError(f"lane {lane} requires distinct raw x values")
        result = statistics.linear_regression(
            [row.raw_speed_kmh for row in lane_rows],
            [row.gt_speed_kmh for row in lane_rows],
        )
        slope = _finite(result.slope, "signed affine slope")
        offset = _finite(result.intercept, "signed affine offset")
        parameters.append((lane, (slope, offset)))
        counts.append((lane, len(lane_rows)))
    return SignedAffineCalibration(tuple(lane_universe), tuple(parameters), tuple(counts))


def apply_signed_affine_once(
    raw_speed_kmh: float,
    raw_sigma_kmh: float,
    lane_id: str,
    calibration: SignedAffineCalibration,
    *,
    signed_speed_kmh: float | None = None,
    final_sigma_kmh: float | None = None,
) -> tuple[float, float]:
    if signed_speed_kmh is not None or final_sigma_kmh is not None:
        raise ValueError("signed affine and sigma were already applied")
    return (
        apply_signed_speed_once(raw_speed_kmh, lane_id, calibration),
        apply_signed_sigma_once(raw_sigma_kmh, lane_id, calibration),
    )


def apply_signed_speed_once(
    raw_speed_kmh: float,
    lane_id: str,
    calibration: SignedAffineCalibration,
    *,
    signed_speed_kmh: float | None = None,
) -> float:
    if signed_speed_kmh is not None:
        raise ValueError("signed affine was already applied")
    slope, offset = _affine_for_lane(lane_id, calibration)
    raw_speed = _positive_finite(raw_speed_kmh, "raw_speed_kmh")
    return _finite(slope * raw_speed + offset, "signed_final_speed_kmh")


def apply_signed_sigma_once(
    raw_sigma_kmh: float,
    lane_id: str,
    calibration: SignedAffineCalibration,
    *,
    final_sigma_kmh: float | None = None,
) -> float:
    if final_sigma_kmh is not None:
        raise ValueError("affine sigma was already applied")
    slope, _ = _affine_for_lane(lane_id, calibration)
    raw_sigma = _positive_finite(raw_sigma_kmh, "raw_sigma_kmh")
    return _positive_finite(abs(slope) * raw_sigma, "final_sigma_kmh")


def project_nonnegative_once(
    signed_speed_kmh: float,
    *,
    projection_count: int = 0,
) -> ProjectionResult:
    if projection_count != 0:
        raise ValueError("nonnegative projection was already applied")
    signed = _finite(signed_speed_kmh, "signed_speed_kmh")
    projected = max(0.0, signed)
    return ProjectionResult(
        signed_speed_kmh=signed,
        projected_speed_kmh=projected,
        projection_count=1,
        negative_before=signed < 0.0,
        zero_after=projected == 0.0,
    )


def _affine_for_lane(
    lane_id: str,
    calibration: SignedAffineCalibration,
) -> tuple[float, float]:
    affine = dict(calibration.parameters).get(lane_id)
    if affine is None or tuple(calibration.lane_affines) != FROZEN_LANE_UNIVERSE:
        raise ValueError(f"calibration has no strict affine for lane {lane_id}")
    return affine


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _positive_finite(value: object, label: str = "value") -> float:
    number = _finite(value, label)
    if number <= 0.0:
        raise ValueError(f"{label} must be finite and positive")
    return number


def _nonnegative_finite(value: object, label: str = "value") -> float:
    number = _finite(value, label)
    if number < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return number
