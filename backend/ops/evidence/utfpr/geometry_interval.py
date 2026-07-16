from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from domain.speed.lane_scale_calibration import (
    LaneScaleCalibrationMode,
    LaneScaleCalibrationSample,
    fit_lane_speed_calibration,
)

from ops.evidence.utfpr.tuning import (
    assign_set01_block,
    build_nested_folds,
    is_training_event_for_fold,
)

_QUANTILES = (0.5, 0.9)
_STATUSES = frozenset({"success", "rejected", "failed"})


@dataclass(frozen=True)
class GeometryIntervalEvent:
    measurement_id: str
    timestamp_s: float
    block_id: str
    lane_id: str | None
    distance_m: float
    status: str
    reason: str | None
    raw_speed_kmh: float | None
    gt_speed_kmh: float

    def __post_init__(self) -> None:
        if not isinstance(self.measurement_id, str) or not self.measurement_id.strip():
            raise ValueError("measurement_id must be a non-empty string")
        timestamp = _finite(self.timestamp_s, "timestamp_s")
        if timestamp < 0.0 or assign_set01_block(timestamp) != self.block_id:
            raise ValueError("block_id must match the Set01 timestamp")
        _finite(self.distance_m, "distance_m")
        truth = _finite(self.gt_speed_kmh, "gt_speed_kmh")
        if truth < 0.0:
            raise ValueError("gt_speed_kmh must be non-negative")
        if self.status not in _STATUSES:
            raise ValueError("status must be success, rejected, or failed")
        if self.status == "success":
            if self.reason is not None:
                raise ValueError("successful event must not have a reason")
            if not isinstance(self.lane_id, str) or not self.lane_id.strip():
                raise ValueError("successful event requires a lane_id")
            speed = _finite(self.raw_speed_kmh, "raw_speed_kmh")
            if speed <= 0.0:
                raise ValueError("successful event requires positive raw_speed_kmh")
        elif self.reason is None or self.raw_speed_kmh is not None:
            raise ValueError("unsuccessful event requires a reason and no raw speed")


def finite_sample_radius(values: Iterable[float], probability: float) -> float:
    rows = tuple(sorted(_finite(value, "nonconformity") for value in values))
    if not rows:
        raise ValueError("finite-sample quantile requires at least one value")
    if not math.isfinite(probability) or not 0.0 < probability < 1.0:
        raise ValueError("probability must be between zero and one")
    rank = min(len(rows), math.ceil((len(rows) + 1) * probability))
    return float(rows[rank - 1])


def evaluate_geometry_intervals(
    events: Iterable[GeometryIntervalEvent],
    *,
    outer_lane_affines: Mapping[str, Mapping[str, tuple[float, float]]],
    distance_thresholds_m: tuple[float, float],
    minimum_calibration_samples_per_band: int,
) -> dict[str, object]:
    rows = tuple(sorted(events, key=lambda row: row.measurement_id))
    if not rows or any(not isinstance(row, GeometryIntervalEvent) for row in rows):
        raise ValueError("events must contain GeometryIntervalEvent values")
    if len({row.measurement_id for row in rows}) != len(rows):
        raise ValueError("measurement_id values must be unique")
    thresholds = _thresholds(distance_thresholds_m)
    if (
        isinstance(minimum_calibration_samples_per_band, bool)
        or not isinstance(minimum_calibration_samples_per_band, int)
        or minimum_calibration_samples_per_band <= 0
    ):
        raise ValueError("minimum calibration samples must be a positive integer")

    folds: dict[str, object] = {}
    records: list[dict[str, object]] = []
    for outer_fold in build_nested_folds():
        outer_affines = _lane_affines(
            outer_lane_affines.get(outer_fold.validation_block),
            f"outer fold {outer_fold.validation_block}",
        )
        calibration_rows: list[tuple[str, str, float]] = []
        for inner_fold in outer_fold.inner_folds:
            inner_training = tuple(
                row
                for row in rows
                if row.status == "success"
                and is_training_event_for_fold(row.timestamp_s, inner_fold)
            )
            inner_affines = _fit_lane_affines(inner_training)
            inner_validation = tuple(
                row
                for row in rows
                if row.status == "success"
                and row.block_id == inner_fold.validation_block
                and is_training_event_for_fold(row.timestamp_s, outer_fold)
            )
            for row in inner_validation:
                prediction = _apply_lane_affine(row, inner_affines)
                calibration_rows.append(
                    (
                        row.measurement_id,
                        _distance_band(row.distance_m, thresholds),
                        abs(prediction - row.gt_speed_kmh),
                    )
                )
        if len({row[0] for row in calibration_rows}) != len(calibration_rows):
            raise ValueError("inner calibration residuals must be cross-fitted once")

        conditioned: dict[str, dict[str, float]] = {}
        for band in ("near", "middle", "far"):
            band_values = tuple(value for _, label, value in calibration_rows if label == band)
            if len(band_values) < minimum_calibration_samples_per_band:
                raise ValueError(
                    f"{outer_fold.validation_block}/{band} requires at least "
                    f"{minimum_calibration_samples_per_band} calibration samples"
                )
            conditioned[band] = {
                _quantile_key(probability): finite_sample_radius(band_values, probability)
                for probability in _QUANTILES
            }
        global_values = tuple(value for _, _, value in calibration_rows)
        global_radii = {
            _quantile_key(probability): finite_sample_radius(global_values, probability)
            for probability in _QUANTILES
        }

        for row in rows:
            if row.block_id != outer_fold.validation_block:
                continue
            band = _distance_band(row.distance_m, thresholds)
            if row.status != "success":
                records.append(
                    {
                        "measurement_id": row.measurement_id,
                        "block_id": row.block_id,
                        "distance_band": band,
                        "status": row.status,
                        "reason": row.reason,
                        "point_prediction_kmh": None,
                        "gt_speed_kmh": row.gt_speed_kmh,
                        "intervals": None,
                    }
                )
                continue
            prediction = _apply_lane_affine(row, outer_affines)
            intervals: dict[str, object] = {}
            for method, radii in (
                ("conditioned", conditioned[band]),
                ("global", global_radii),
            ):
                intervals[method] = {
                    key: _interval_mapping(prediction, row.gt_speed_kmh, radius)
                    for key, radius in radii.items()
                }
            records.append(
                {
                    "measurement_id": row.measurement_id,
                    "block_id": row.block_id,
                    "distance_band": band,
                    "status": row.status,
                    "reason": None,
                    "point_prediction_kmh": prediction,
                    "gt_speed_kmh": row.gt_speed_kmh,
                    "intervals": intervals,
                }
            )
        folds[outer_fold.validation_block] = {
            "calibration_measurement_ids": sorted(row[0] for row in calibration_rows),
            "conditioned_radii_kmh": conditioned,
            "global_radii_kmh": global_radii,
        }

    ordered_records = tuple(sorted(records, key=lambda row: str(row["measurement_id"])))
    if len(ordered_records) != len(rows):
        raise ValueError("outer folds must preserve the fixed denominator")
    return {
        "point_metrics": _point_metrics(ordered_records),
        "interval_metrics": _interval_metrics(ordered_records),
        "folds": folds,
        "records": ordered_records,
    }


def assess_interval_acceptance(
    evaluation: Mapping[str, object],
    *,
    maximum_overall_coverage_error: float,
    p90_mean_width_global_ratio_max: float,
    raw_nis_passed: bool,
) -> dict[str, object]:
    tolerance = _finite(maximum_overall_coverage_error, "coverage tolerance")
    width_limit = _finite(p90_mean_width_global_ratio_max, "P90 width ratio limit")
    if not 0.0 <= tolerance < 1.0:
        raise ValueError("coverage tolerance must be between zero and one")
    if width_limit < 1.0:
        raise ValueError("P90 width ratio limit must be at least one")
    if not isinstance(raw_nis_passed, bool):
        raise TypeError("raw_nis_passed must be a boolean")

    point_metrics = _as_mapping(evaluation.get("point_metrics"), "point metrics")
    interval_metrics = _as_mapping(evaluation.get("interval_metrics"), "interval metrics")
    conditioned = _as_mapping(interval_metrics.get("conditioned"), "conditioned metrics")
    global_metrics = _as_mapping(interval_metrics.get("global"), "global metrics")
    success_count = _integer(point_metrics["success_count"], "success count")

    availability_passed = True
    overall_coverage_passed = True
    wilson_by_block_passed = True
    wilson_by_band_passed = True
    weighted_band_passed = True
    weighted_errors: dict[str, object] = {}
    for probability in _QUANTILES:
        key = _quantile_key(probability)
        conditioned_row = _as_mapping(conditioned.get(key), f"conditioned P{key}")
        global_row = _as_mapping(global_metrics.get(key), f"global P{key}")
        availability_passed = availability_passed and (
            _integer(conditioned_row["availability_count"], "conditioned availability")
            == success_count
            and _integer(global_row["availability_count"], "global availability") == success_count
        )
        coverage = _finite(conditioned_row["coverage"], "conditioned coverage")
        overall_coverage_passed = overall_coverage_passed and (
            abs(coverage - probability) <= tolerance
        )
        conditioned_blocks = _as_mapping(conditioned_row.get("by_block"), "block metrics")
        conditioned_bands = _as_mapping(conditioned_row.get("by_band"), "band metrics")
        wilson_by_block_passed = wilson_by_block_passed and all(
            bool(_as_mapping(value, "block metric")["wilson_contains_nominal"])
            for value in conditioned_blocks.values()
        )
        wilson_by_band_passed = wilson_by_band_passed and all(
            bool(_as_mapping(value, "band metric")["wilson_contains_nominal"])
            for value in conditioned_bands.values()
        )
        conditioned_error = _weighted_group_calibration_error(
            conditioned_bands,
            probability,
        )
        global_error = _weighted_group_calibration_error(
            _as_mapping(global_row.get("by_band"), "global band metrics"),
            probability,
        )
        weighted_band_passed = weighted_band_passed and conditioned_error <= global_error
        weighted_errors[key] = {
            "conditioned": conditioned_error,
            "global": global_error,
        }

    conditioned_p90 = _as_mapping(conditioned.get("0.9"), "conditioned P90")
    global_p90 = _as_mapping(global_metrics.get("0.9"), "global P90")
    width_ratio = _finite(conditioned_p90["mean_width_kmh"], "conditioned P90 width") / _finite(
        global_p90["mean_width_kmh"], "global P90 width"
    )
    width_passed = width_ratio <= width_limit
    gates = {
        "interval_availability": availability_passed,
        "overall_coverage": overall_coverage_passed,
        "wilson_by_block": wilson_by_block_passed,
        "wilson_by_band": wilson_by_band_passed,
        "weighted_band_calibration_error": weighted_band_passed,
        "p90_mean_width": width_passed,
    }
    return {
        "claim_scope": "predictive_interval_only",
        "gates": gates,
        "predictive_interval_gates_passed": all(gates.values()),
        "raw_nis_gate_passed": raw_nis_passed,
        "weighted_band_calibration_error": weighted_errors,
        "p90_mean_width_global_ratio": width_ratio,
        "speed_algorithm_admitted": False,
        "may_trigger_set03": False,
    }


def _fit_lane_affines(
    events: tuple[GeometryIntervalEvent, ...],
) -> dict[str, tuple[float, float]]:
    if not events:
        raise ValueError("inner point calibration requires training events")
    lanes = tuple(sorted({str(row.lane_id) for row in events}))
    fit = fit_lane_speed_calibration(
        (
            LaneScaleCalibrationSample(
                measurement_id=row.measurement_id,
                lane_id=str(row.lane_id),
                predicted_speed_kmh=_event_raw_speed(row),
                gt_speed_kmh=row.gt_speed_kmh,
            )
            for row in events
        ),
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
        required_lane_ids=lanes,
    )
    if fit.lane_affine_fallbacks:
        raise ValueError("inner point calibration forbids lane affine fallback")
    return dict(fit.lane_affines)


def _apply_lane_affine(
    event: GeometryIntervalEvent,
    affines: Mapping[str, tuple[float, float]],
) -> float:
    assert event.lane_id is not None and event.raw_speed_kmh is not None
    try:
        slope, offset = affines[event.lane_id]
    except KeyError as exc:
        raise ValueError(f"missing lane affine for lane {event.lane_id}") from exc
    prediction = slope * event.raw_speed_kmh + offset
    return _finite(prediction, "point prediction")


def _lane_affines(
    value: Mapping[str, tuple[float, float]] | None,
    label: str,
) -> dict[str, tuple[float, float]]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{label} requires lane affines")
    result: dict[str, tuple[float, float]] = {}
    for lane_id, affine in value.items():
        if not isinstance(lane_id, str) or not lane_id:
            raise ValueError(f"{label} lane IDs must be non-empty strings")
        if not isinstance(affine, tuple) or len(affine) != 2:
            raise ValueError(f"{label} lane affine must contain slope and offset")
        result[lane_id] = (
            _finite(affine[0], "affine slope"),
            _finite(affine[1], "affine offset"),
        )
    return result


def _interval_mapping(
    prediction: float,
    truth: float,
    radius: float,
) -> dict[str, float | bool]:
    lower = max(0.0, prediction - radius)
    upper = prediction + radius
    return {
        "radius_kmh": radius,
        "lower_kmh": lower,
        "upper_kmh": upper,
        "covered": lower <= truth <= upper,
    }


def _point_metrics(records: tuple[dict[str, object], ...]) -> dict[str, int | float | None]:
    successful = tuple(row for row in records if row["status"] == "success")
    errors = tuple(
        _finite(row["point_prediction_kmh"], "point prediction")
        - _finite(row["gt_speed_kmh"], "ground truth speed")
        for row in successful
    )
    denominator = len(records)
    return {
        "denominator": denominator,
        "n": len(errors),
        "success_count": len(successful),
        "rejected_count": sum(row["status"] == "rejected" for row in records),
        "failed_count": sum(row["status"] == "failed" for row in records),
        "coverage": len(errors) / denominator,
        "mae_kmh": statistics.fmean(abs(value) for value in errors) if errors else None,
        "rmse_kmh": math.sqrt(statistics.fmean(value * value for value in errors))
        if errors
        else None,
    }


def _interval_metrics(records: tuple[dict[str, object], ...]) -> dict[str, object]:
    result: dict[str, object] = {}
    for method in ("conditioned", "global"):
        by_quantile: dict[str, object] = {}
        for probability in _QUANTILES:
            key = _quantile_key(probability)
            available = tuple(row for row in records if row["intervals"] is not None)
            covered = sum(bool(_interval(row, method, key)["covered"]) for row in available)
            widths = tuple(
                _finite(_interval(row, method, key)["upper_kmh"], "interval upper")
                - _finite(_interval(row, method, key)["lower_kmh"], "interval lower")
                for row in available
            )
            by_quantile[key] = {
                "denominator": len(records),
                "availability_count": len(available),
                "availability": len(available) / len(records),
                "covered_count": covered,
                "coverage": covered / len(available) if available else None,
                "effective_coverage": covered / len(records),
                "mean_width_kmh": statistics.fmean(widths) if widths else None,
                "median_width_kmh": statistics.median(widths) if widths else None,
                "by_block": _group_interval_metrics(
                    available, "block_id", method, key, probability
                ),
                "by_band": _group_interval_metrics(
                    available, "distance_band", method, key, probability
                ),
            }
        result[method] = by_quantile
    return result


def _group_interval_metrics(
    records: tuple[dict[str, object], ...],
    field_name: str,
    method: str,
    quantile_key: str,
    probability: float,
) -> dict[str, object]:
    groups: dict[str, object] = {}
    for label in sorted({str(row[field_name]) for row in records}):
        selected = tuple(row for row in records if str(row[field_name]) == label)
        covered = sum(bool(_interval(row, method, quantile_key)["covered"]) for row in selected)
        lower, upper = _wilson_interval(covered, len(selected))
        groups[label] = {
            "n": len(selected),
            "covered_count": covered,
            "coverage": covered / len(selected),
            "wilson95": [lower, upper],
            "wilson_contains_nominal": lower <= probability <= upper,
        }
    return groups


def _interval(
    record: Mapping[str, object],
    method: str,
    quantile_key: str,
) -> Mapping[str, object]:
    intervals = record["intervals"]
    assert isinstance(intervals, Mapping)
    method_intervals = intervals[method]
    assert isinstance(method_intervals, Mapping)
    interval = method_intervals[quantile_key]
    assert isinstance(interval, Mapping)
    return interval


def _wilson_interval(successes: int, count: int) -> tuple[float, float]:
    if count <= 0:
        raise ValueError("Wilson interval requires at least one sample")
    z = 1.959963984540054
    rate = successes / count
    denominator = 1.0 + z * z / count
    center = (rate + z * z / (2.0 * count)) / denominator
    radius = (
        z * math.sqrt(rate * (1.0 - rate) / count + z * z / (4.0 * count * count)) / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def _weighted_group_calibration_error(
    groups: Mapping[str, object],
    probability: float,
) -> float:
    rows = tuple(_as_mapping(value, "group metric") for value in groups.values())
    count = sum(_integer(row["n"], "group count") for row in rows)
    if count <= 0:
        raise ValueError("weighted calibration error requires samples")
    return (
        sum(
            _integer(row["n"], "group count")
            * abs(_finite(row["coverage"], "group coverage") - probability)
            for row in rows
        )
        / count
    )


def _distance_band(value: float, thresholds: tuple[float, float]) -> str:
    if value <= thresholds[0]:
        return "near"
    if value <= thresholds[1]:
        return "middle"
    return "far"


def _thresholds(values: tuple[float, float]) -> tuple[float, float]:
    if not isinstance(values, tuple) or len(values) != 2:
        raise ValueError("distance thresholds must contain two values")
    lower, upper = (_finite(value, "distance threshold") for value in values)
    if lower >= upper:
        raise ValueError("distance thresholds must be strictly increasing")
    return lower, upper


def _quantile_key(probability: float) -> str:
    return f"{probability:g}"


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _event_raw_speed(event: GeometryIntervalEvent) -> float:
    if event.raw_speed_kmh is None:
        raise ValueError("successful calibration event requires raw speed")
    return event.raw_speed_kmh


def _as_mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value
