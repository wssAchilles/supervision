from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

from ops.evidence.core import canonical_hash

from .calibration import (
    SignedAffineCalibration,
    SignedAffineSample,
    apply_signed_sigma_once,
    apply_signed_speed_once,
    fit_signed_lane_affine,
    project_nonnegative_once,
)
from .contracts import canonical_output_hash


@dataclass(frozen=True)
class OOFRow:
    measurement_id: str
    lane_id: str
    raw_speed_kmh: float
    raw_sigma_kmh: float | None
    gt_speed_kmh: float


class UncertaintyFailure(ValueError):
    pass


@dataclass(frozen=True)
class ProjectedOOFRow:
    measurement_id: str
    lane_id: str
    raw_speed_kmh: float
    raw_sigma_kmh: float | None
    gt_speed_kmh: float
    signed_speed_kmh: float
    projected_speed_kmh: float
    final_sigma_kmh: float | None
    score: float | None
    projection_count: int
    negative_before_projection: bool
    zero_after_projection: bool
    p50_lower_kmh: float | None = None
    p50_upper_kmh: float | None = None
    p90_lower_kmh: float | None = None
    p90_upper_kmh: float | None = None
    p50_lower_support_clipping_count: int = 0
    p90_lower_support_clipping_count: int = 0
    interval_lower_kmh: float | None = None
    interval_upper_kmh: float | None = None

    def to_mapping(self) -> dict[str, object]:
        return {
            "measurement_id": self.measurement_id,
            "lane_id": self.lane_id,
            "raw_speed_kmh": self.raw_speed_kmh,
            "raw_sigma_kmh": self.raw_sigma_kmh,
            "gt_speed_kmh": self.gt_speed_kmh,
            "signed_speed_kmh": self.signed_speed_kmh,
            "projected_speed_kmh": self.projected_speed_kmh,
            "final_sigma_kmh": self.final_sigma_kmh,
            "score": self.score,
            "projection_count": self.projection_count,
            "negative_before_projection": self.negative_before_projection,
            "zero_after_projection": self.zero_after_projection,
            "p50_lower_kmh": self.p50_lower_kmh,
            "p50_upper_kmh": self.p50_upper_kmh,
            "p90_lower_kmh": self.p90_lower_kmh,
            "p90_upper_kmh": self.p90_upper_kmh,
            "p50_lower_support_clipping_count": self.p50_lower_support_clipping_count,
            "p90_lower_support_clipping_count": self.p90_lower_support_clipping_count,
            "interval_lower_kmh": self.interval_lower_kmh,
            "interval_upper_kmh": self.interval_upper_kmh,
        }


@dataclass(frozen=True)
class NestedFoldEvaluation:
    training_measurement_ids: tuple[str, ...]
    validation_measurement_ids: tuple[str, ...]
    calibration: SignedAffineCalibration
    validation_rows: tuple[ProjectedOOFRow, ...]
    calibration_hash: str
    predictions_hash: str


def fit_nested_fold(
    training_rows: Iterable[OOFRow],
    validation_rows: Iterable[OOFRow],
) -> NestedFoldEvaluation:
    training = _sorted_unique_rows(training_rows, "training")
    validation = _sorted_unique_rows(validation_rows, "validation")
    training_ids = {row.measurement_id for row in training}
    validation_ids = {row.measurement_id for row in validation}
    if training_ids & validation_ids:
        raise ValueError("training and validation measurement IDs overlap")
    calibration = fit_signed_lane_affine(
        SignedAffineSample(
            measurement_id=row.measurement_id,
            lane_id=row.lane_id,
            raw_speed_kmh=row.raw_speed_kmh,
            gt_speed_kmh=row.gt_speed_kmh,
        )
        for row in training
    )
    projected = evaluate_validation_rows(validation, calibration)
    return NestedFoldEvaluation(
        training_measurement_ids=tuple(row.measurement_id for row in training),
        validation_measurement_ids=tuple(row.measurement_id for row in validation),
        calibration=calibration,
        validation_rows=projected,
        calibration_hash=canonical_hash(calibration.parameters),
        predictions_hash=canonical_output_hash(row.to_mapping() for row in projected),
    )


def evaluate_validation_rows(
    validation_rows: Iterable[OOFRow],
    calibration: SignedAffineCalibration,
    *,
    multipliers: Mapping[float, float] | None = None,
) -> tuple[ProjectedOOFRow, ...]:
    points = evaluate_point_rows(validation_rows, calibration)
    result: list[ProjectedOOFRow] = []
    for point in points:
        try:
            result.append(evaluate_interval_for_projected_point(point, calibration, multipliers))
        except UncertaintyFailure:
            result.append(point)
    return tuple(result)


def evaluate_point_rows(
    validation_rows: Iterable[OOFRow],
    calibration: SignedAffineCalibration,
) -> tuple[ProjectedOOFRow, ...]:
    rows = _sorted_unique_rows(validation_rows, "validation")
    result: list[ProjectedOOFRow] = []
    for row in rows:
        _nonnegative_finite(row.gt_speed_kmh, "gt_speed_kmh")
        signed = apply_signed_speed_once(
            row.raw_speed_kmh,
            row.lane_id,
            calibration,
        )
        projection = project_nonnegative_once(signed)
        result.append(
            ProjectedOOFRow(
                measurement_id=row.measurement_id,
                lane_id=row.lane_id,
                raw_speed_kmh=row.raw_speed_kmh,
                raw_sigma_kmh=row.raw_sigma_kmh,
                gt_speed_kmh=row.gt_speed_kmh,
                signed_speed_kmh=projection.signed_speed_kmh,
                projected_speed_kmh=projection.projected_speed_kmh,
                final_sigma_kmh=None,
                score=None,
                projection_count=projection.projection_count,
                negative_before_projection=projection.negative_before,
                zero_after_projection=projection.zero_after,
            )
        )
    return tuple(result)


def evaluate_interval_for_projected_point(
    point: ProjectedOOFRow,
    calibration: SignedAffineCalibration,
    multipliers: Mapping[float, float] | None,
) -> ProjectedOOFRow:
    if point.raw_sigma_kmh is None:
        raise UncertaintyFailure("raw_sigma_kmh is required for interval evaluation")
    try:
        sigma = apply_signed_sigma_once(
            point.raw_sigma_kmh,
            point.lane_id,
            calibration,
        )
    except (TypeError, ValueError) as exc:
        raise UncertaintyFailure(str(exc)) from exc
    score = abs(point.projected_speed_kmh - point.gt_speed_kmh) / sigma
    if not math.isfinite(score):
        raise UncertaintyFailure("projected score must be finite")
    evaluated_point = replace(point, final_sigma_kmh=sigma, score=score)
    if multipliers is None:
        return evaluated_point
    if set(multipliers) != {0.5, 0.9} or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
        for value in multipliers.values()
    ):
        raise ValueError("interval multipliers require finite non-negative p50 and p90")
    p50_lower, p50_upper, p50_clipping = interval_bounds(
        point.projected_speed_kmh,
        sigma,
        float(multipliers[0.5]),
    )
    p90_lower, p90_upper, p90_clipping = interval_bounds(
        point.projected_speed_kmh,
        sigma,
        float(multipliers[0.9]),
    )
    if any(not math.isfinite(bound) for bound in (p50_lower, p50_upper, p90_lower, p90_upper)):
        return evaluated_point
    return replace(
        evaluated_point,
        p50_lower_kmh=p50_lower,
        p50_upper_kmh=p50_upper,
        p90_lower_kmh=p90_lower,
        p90_upper_kmh=p90_upper,
        p50_lower_support_clipping_count=p50_clipping,
        p90_lower_support_clipping_count=p90_clipping,
        interval_lower_kmh=p50_lower,
        interval_upper_kmh=p50_upper,
    )


def interval_bounds(
    projected_speed_kmh: float,
    final_sigma_kmh: float,
    multiplier: float,
) -> tuple[float, float, int]:
    projected = _finite(projected_speed_kmh, "projected_speed_kmh")
    sigma = _positive_finite(final_sigma_kmh, "final_sigma_kmh")
    factor = _nonnegative_finite(multiplier, "multiplier")
    raw_lower = projected - factor * sigma
    lower = max(0.0, raw_lower)
    return lower, projected + factor * sigma, int(raw_lower < 0.0)


def strict_order_statistic(scores: Iterable[float], quantile: float) -> float:
    values = tuple(float(score) for score in scores)
    if not values or any(not math.isfinite(score) or score < 0.0 for score in values):
        raise ValueError("calibration scores must be finite and non-negative")
    if not math.isfinite(quantile) or not 0.0 < quantile < 1.0:
        raise ValueError("calibration quantile must be between zero and one")
    rank = math.ceil((len(values) + 1) * quantile)
    if rank < 1 or rank > len(values):
        raise ValueError("calibration order-statistic rank is out of range")
    return sorted(values)[rank - 1]


def strict_order_statistics(
    scores: Iterable[float], quantiles: Iterable[float] = (0.5, 0.9)
) -> dict[float, float]:
    values = tuple(scores)
    return {
        float(quantile): strict_order_statistic(values, float(quantile)) for quantile in quantiles
    }


def _sorted_unique_rows(rows: Iterable[OOFRow], label: str) -> tuple[OOFRow, ...]:
    unsorted = tuple(rows)
    if any(not isinstance(row, OOFRow) for row in unsorted):
        raise TypeError(f"{label} rows must be OOFRow values")
    result = tuple(sorted(unsorted, key=lambda row: row.measurement_id))
    if not result:
        raise ValueError(f"{label} rows must not be empty")
    ids = tuple(row.measurement_id for row in result)
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label} measurement IDs must be unique")
    return result


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _positive_finite(value: object, label: str) -> float:
    number = _finite(value, label)
    if number <= 0.0:
        raise ValueError(f"{label} must be finite and positive")
    return number


def _nonnegative_finite(value: object, label: str) -> float:
    number = _finite(value, label)
    if number < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return number
