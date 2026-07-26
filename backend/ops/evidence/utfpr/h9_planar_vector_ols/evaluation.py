from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, TypeVar, cast

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h7_nonnegative_projection_oof.calibration import (
    SignedAffineSample,
    fit_signed_lane_affine,
)
from ops.evidence.utfpr.h9_planar_vector_ols.contracts import H9RawPrediction
from ops.evidence.utfpr.h9_planar_vector_ols.folds import (
    H9_COMMON_COHORT_COUNT,
    H9_FOLD_IDS,
    H9FoldContractError,
    H9FoldRecord,
    H9StructureWindow,
    verify_h9_fold_records,
)
from ops.evidence.utfpr.h9_planar_vector_ols.receipts import H9_PRIMARY_HYPOTHESIS

H9_COMPARATOR_CANDIDATE_ID = "interval_ols_stage_isolated"
H9_LANE_IDS = ("1", "2", "3")
H9_EVALUATION_SCOPES = ("pooled", *H9_FOLD_IDS, "lane_1", "mature")
H9_AFFINE_SOURCE = "h7_fit_signed_lane_affine@526e55b8716fb8d2a582e3d50cfb9eb6903db1c1"
H9_TOLERANCE = 1.0e-9


class H9EvaluationError(ValueError):
    """A post-seal H9 evaluation input or invariant is invalid."""


class _HasMeasurementId(Protocol):
    @property
    def measurement_id(self) -> str: ...


_MeasurementRow = TypeVar("_MeasurementRow", bound=_HasMeasurementId)


@dataclass(frozen=True, slots=True)
class H9Truth:
    measurement_id: str
    gt_speed_kmh: float

    def __post_init__(self) -> None:
        _text(self.measurement_id, "measurement_id")
        object.__setattr__(
            self,
            "gt_speed_kmh",
            _nonnegative_finite(self.gt_speed_kmh, "gt_speed_kmh"),
        )


@dataclass(frozen=True, slots=True)
class H9Scope:
    measurement_id: str
    lane_id: str
    block_id: str
    distance_stratum: str
    track_age_stratum: str

    def __post_init__(self) -> None:
        _text(self.measurement_id, "measurement_id")
        if self.lane_id not in H9_LANE_IDS:
            raise H9EvaluationError("lane_id is outside the frozen lane universe")
        if self.block_id not in H9_FOLD_IDS:
            raise H9EvaluationError("block_id is outside the frozen Set01 blocks")
        _text(self.distance_stratum, "distance_stratum")
        _text(self.track_age_stratum, "track_age_stratum")


@dataclass(frozen=True, slots=True)
class H9ComparatorPrediction:
    measurement_id: str
    candidate_id: str
    raw_speed_kmh: float
    final_speed_kmh: float

    def __post_init__(self) -> None:
        _text(self.measurement_id, "measurement_id")
        if self.candidate_id != H9_COMPARATOR_CANDIDATE_ID:
            raise H9EvaluationError("comparator candidate ID drifted")
        object.__setattr__(
            self,
            "raw_speed_kmh",
            _nonnegative_finite(self.raw_speed_kmh, "raw_speed_kmh"),
        )
        object.__setattr__(
            self,
            "final_speed_kmh",
            _nonnegative_finite(self.final_speed_kmh, "final_speed_kmh"),
        )


@dataclass(frozen=True, slots=True)
class H9OOFPrediction:
    measurement_id: str
    validation_block: str
    lane_id: str
    gt_speed_kmh: float
    beta_x_mps: float
    beta_y_mps: float
    raw_speed_kmh: float
    raw_status: str
    raw_reason: str | None
    oof_affine_parameters_hash: str
    affine_slope: float | None
    affine_offset: float | None
    final_speed_kmh: float | None
    final_status: str
    final_reason: str | None
    raw_signed_error_kmh: float
    final_signed_error_kmh: float | None
    selection_hash: str

    def to_mapping(self) -> dict[str, object]:
        return {
            "measurement_id": self.measurement_id,
            "candidate_id": H9_PRIMARY_HYPOTHESIS,
            "validation_block": self.validation_block,
            "lane_id": self.lane_id,
            "gt_speed_kmh": self.gt_speed_kmh,
            "beta_x_mps": self.beta_x_mps,
            "beta_y_mps": self.beta_y_mps,
            "raw_speed_kmh": self.raw_speed_kmh,
            "raw_status": self.raw_status,
            "raw_reason": self.raw_reason,
            "oof_affine_parameters_hash": self.oof_affine_parameters_hash,
            "affine_slope": self.affine_slope,
            "affine_offset": self.affine_offset,
            "final_speed_kmh": self.final_speed_kmh,
            "final_status": self.final_status,
            "final_reason": self.final_reason,
            "raw_signed_error_kmh": self.raw_signed_error_kmh,
            "final_signed_error_kmh": self.final_signed_error_kmh,
            "selection_hash": self.selection_hash,
        }


@dataclass(frozen=True, slots=True)
class H9EvaluationResult:
    predictions: tuple[H9OOFPrediction, ...]
    fold_affines: tuple[Mapping[str, object], ...]
    candidate_metrics: Mapping[str, object]
    stratified_metrics: Mapping[str, object]
    numerical_admission_predicates: Mapping[str, bool]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "fold_affines",
            tuple(_freeze_mapping(record) for record in self.fold_affines),
        )
        object.__setattr__(self, "candidate_metrics", _freeze_mapping(self.candidate_metrics))
        object.__setattr__(
            self,
            "stratified_metrics",
            _freeze_mapping(self.stratified_metrics),
        )
        object.__setattr__(
            self,
            "numerical_admission_predicates",
            MappingProxyType(dict(self.numerical_admission_predicates)),
        )

    def to_artifacts(self) -> dict[str, object]:
        """Return detached JSON values for canonical artifact hashing."""

        return {
            "predictions": [row.to_mapping() for row in self.predictions],
            "fold_affines": _thaw_value(self.fold_affines),
            "candidate_metrics": _thaw_value(self.candidate_metrics),
            "stratified_metrics": _thaw_value(self.stratified_metrics),
            "numerical_admission_predicates": _thaw_value(self.numerical_admission_predicates),
        }


def evaluate_h9_oof(
    raw_predictions: Sequence[H9RawPrediction],
    folds: Sequence[H9FoldRecord],
    truths: Sequence[H9Truth],
    scopes: Sequence[H9Scope],
    comparator_predictions: Sequence[H9ComparatorPrediction],
    structure_windows: Sequence[H9StructureWindow],
    expected_measurement_ids_hash: str,
    expected_structure_payload_hash: str,
) -> H9EvaluationResult:
    """Evaluate frozen H9 raw predictions with purged OOF signed lane affine."""

    raw_by_id = _unique_exact(raw_predictions, H9RawPrediction, "raw predictions")
    truth_by_id = _unique_exact(truths, H9Truth, "truths")
    scope_by_id = _unique_exact(scopes, H9Scope, "scopes")
    comparator_by_id = _unique_exact(
        comparator_predictions,
        H9ComparatorPrediction,
        "comparator predictions",
    )
    expected_ids = set(raw_by_id)
    if len(expected_ids) != H9_COMMON_COHORT_COUNT:
        raise H9EvaluationError("H9 evaluation requires the fixed 72-event cohort")
    for label, values in (
        ("truth", truth_by_id),
        ("scope", scope_by_id),
        ("comparator", comparator_by_id),
    ):
        if set(values) != expected_ids:
            raise H9EvaluationError(f"{label} IDs do not equal the raw cohort")

    try:
        verify_h9_fold_records(
            structure_windows,
            folds,
            expected_measurement_ids_hash=expected_measurement_ids_hash,
            expected_structure_payload_hash=expected_structure_payload_hash,
        )
    except H9FoldContractError as exc:
        raise H9EvaluationError(str(exc)) from exc
    fold_values = tuple(folds)
    validation_ids = [
        measurement_id
        for record in fold_values
        for measurement_id in record.validation_measurement_ids
    ]
    if len(validation_ids) != H9_COMMON_COHORT_COUNT or set(validation_ids) != expected_ids:
        raise H9EvaluationError("fold validation union does not equal the raw cohort")
    if len(validation_ids) != len(set(validation_ids)):
        raise H9EvaluationError("each event must be validation exactly once")

    predictions: list[H9OOFPrediction] = []
    affine_records: list[Mapping[str, object]] = []
    for fold in fold_values:
        for measurement_id in fold.validation_measurement_ids:
            if scope_by_id[measurement_id].block_id != fold.validation_block:
                raise H9EvaluationError("scope block disagrees with frozen fold membership")
        affine_record, lane_parameters = _fit_fold_affine(
            fold,
            raw_by_id,
            truth_by_id,
            scope_by_id,
        )
        affine_records.append(affine_record)
        affine_hash = cast(str, affine_record["oof_affine_parameters_hash"])
        for measurement_id in fold.validation_measurement_ids:
            raw = raw_by_id[measurement_id]
            truth = truth_by_id[measurement_id]
            scope = scope_by_id[measurement_id]
            raw_error = raw.raw_speed_kmh - truth.gt_speed_kmh
            if lane_parameters is None:
                predictions.append(
                    _failed_final_prediction(
                        raw,
                        truth,
                        scope,
                        fold.validation_block,
                        raw_error,
                        affine_hash,
                        "fold_affine_failure",
                    )
                )
                continue
            slope, offset = lane_parameters[scope.lane_id]
            final_speed = slope * raw.raw_speed_kmh + offset
            if not math.isfinite(final_speed) or final_speed < 0.0:
                predictions.append(
                    _failed_final_prediction(
                        raw,
                        truth,
                        scope,
                        fold.validation_block,
                        raw_error,
                        affine_hash,
                        "negative_or_nonfinite_final_speed",
                        slope=slope,
                        offset=offset,
                    )
                )
                continue
            predictions.append(
                H9OOFPrediction(
                    measurement_id=measurement_id,
                    validation_block=fold.validation_block,
                    lane_id=scope.lane_id,
                    gt_speed_kmh=truth.gt_speed_kmh,
                    beta_x_mps=raw.beta_x_mps,
                    beta_y_mps=raw.beta_y_mps,
                    raw_speed_kmh=raw.raw_speed_kmh,
                    raw_status="success",
                    raw_reason=None,
                    oof_affine_parameters_hash=affine_hash,
                    affine_slope=slope,
                    affine_offset=offset,
                    final_speed_kmh=final_speed,
                    final_status="success",
                    final_reason=None,
                    raw_signed_error_kmh=raw_error,
                    final_signed_error_kmh=final_speed - truth.gt_speed_kmh,
                    selection_hash=raw.selection_hash,
                )
            )

    ordered_predictions = tuple(sorted(predictions, key=lambda row: row.measurement_id))
    candidate_metrics, stratified_metrics = _metric_artifacts(
        ordered_predictions,
        comparator_by_id,
        scope_by_id,
        truth_by_id,
    )
    predicates = _numerical_admission_predicates(
        ordered_predictions,
        candidate_metrics,
        stratified_metrics,
    )
    return H9EvaluationResult(
        predictions=ordered_predictions,
        fold_affines=tuple(affine_records),
        candidate_metrics=candidate_metrics,
        stratified_metrics=stratified_metrics,
        numerical_admission_predicates=predicates,
    )


def _fit_fold_affine(
    fold: H9FoldRecord,
    raw_by_id: Mapping[str, H9RawPrediction],
    truth_by_id: Mapping[str, H9Truth],
    scope_by_id: Mapping[str, H9Scope],
) -> tuple[Mapping[str, object], Mapping[str, tuple[float, float]] | None]:
    training_ids = fold.training_measurement_ids
    if any(raw_by_id[measurement_id].raw_speed_kmh == 0.0 for measurement_id in training_ids):
        return _failed_affine_record(fold, "fold_affine_failure_zero_raw_speed")
    try:
        calibration = fit_signed_lane_affine(
            SignedAffineSample(
                measurement_id=measurement_id,
                lane_id=scope_by_id[measurement_id].lane_id,
                raw_speed_kmh=raw_by_id[measurement_id].raw_speed_kmh,
                gt_speed_kmh=truth_by_id[measurement_id].gt_speed_kmh,
            )
            for measurement_id in training_ids
        )
    except (TypeError, ValueError):
        return _failed_affine_record(fold, "fold_affine_failure")

    parameters = {lane: values for lane, values in calibration.parameters}
    counts = {lane: count for lane, count in calibration.sample_counts}
    if set(parameters) != set(H9_LANE_IDS) or set(counts) != set(H9_LANE_IDS):
        raise H9EvaluationError("affine helper returned an incomplete lane universe")
    lane_parameters = {
        lane: {
            "slope": parameters[lane][0],
            "offset": parameters[lane][1],
            "training_sample_count": counts[lane],
        }
        for lane in H9_LANE_IDS
    }
    parameter_hash = canonical_hash(
        {
            "oof_affine_fit_source": H9_AFFINE_SOURCE,
            "lane_parameters": lane_parameters,
        }
    )
    record: Mapping[str, object] = {
        "candidate_id": H9_PRIMARY_HYPOTHESIS,
        "validation_block": fold.validation_block,
        "training_measurement_ids_hash": fold.training_measurement_ids_hash,
        "validation_measurement_ids_hash": fold.validation_measurement_ids_hash,
        "purged_measurement_ids_hash": fold.purged_measurement_ids_hash,
        "oof_affine_parameters_hash": parameter_hash,
        "oof_affine_fit_source": H9_AFFINE_SOURCE,
        "lane_parameters": lane_parameters,
    }
    return record, parameters


def _failed_affine_record(
    fold: H9FoldRecord,
    reason: str,
) -> tuple[Mapping[str, object], None]:
    parameter_hash = canonical_hash(
        {
            "oof_affine_fit_source": reason,
            "lane_parameters": None,
        }
    )
    return (
        {
            "candidate_id": H9_PRIMARY_HYPOTHESIS,
            "validation_block": fold.validation_block,
            "training_measurement_ids_hash": fold.training_measurement_ids_hash,
            "validation_measurement_ids_hash": fold.validation_measurement_ids_hash,
            "purged_measurement_ids_hash": fold.purged_measurement_ids_hash,
            "oof_affine_parameters_hash": parameter_hash,
            "oof_affine_fit_source": reason,
            "lane_parameters": None,
        },
        None,
    )


def _failed_final_prediction(
    raw: H9RawPrediction,
    truth: H9Truth,
    scope: H9Scope,
    validation_block: str,
    raw_error: float,
    affine_hash: str,
    reason: str,
    *,
    slope: float | None = None,
    offset: float | None = None,
) -> H9OOFPrediction:
    return H9OOFPrediction(
        measurement_id=raw.measurement_id,
        validation_block=validation_block,
        lane_id=scope.lane_id,
        gt_speed_kmh=truth.gt_speed_kmh,
        beta_x_mps=raw.beta_x_mps,
        beta_y_mps=raw.beta_y_mps,
        raw_speed_kmh=raw.raw_speed_kmh,
        raw_status="success",
        raw_reason=None,
        oof_affine_parameters_hash=affine_hash,
        affine_slope=slope,
        affine_offset=offset,
        final_speed_kmh=None,
        final_status="failed",
        final_reason=reason,
        raw_signed_error_kmh=raw_error,
        final_signed_error_kmh=None,
        selection_hash=raw.selection_hash,
    )


def _metric_artifacts(
    predictions: tuple[H9OOFPrediction, ...],
    comparator_by_id: Mapping[str, H9ComparatorPrediction],
    scope_by_id: Mapping[str, H9Scope],
    truth_by_id: Mapping[str, H9Truth],
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    prediction_by_id = {row.measurement_id: row for row in predictions}
    scopes: dict[str, Mapping[str, object]] = {}
    for scope_name in H9_EVALUATION_SCOPES:
        ids = tuple(
            row.measurement_id
            for row in predictions
            if _in_scope(scope_by_id[row.measurement_id], scope_name)
        )
        candidate_raw_errors = {
            measurement_id: prediction_by_id[measurement_id].raw_signed_error_kmh
            for measurement_id in ids
        }
        candidate_final_errors = {
            measurement_id: prediction_by_id[measurement_id].final_signed_error_kmh
            for measurement_id in ids
            if prediction_by_id[measurement_id].final_signed_error_kmh is not None
        }
        comparator_raw_errors = {
            measurement_id: (
                comparator_by_id[measurement_id].raw_speed_kmh
                - truth_by_id[measurement_id].gt_speed_kmh
            )
            for measurement_id in ids
        }
        comparator_final_errors = {
            measurement_id: (
                comparator_by_id[measurement_id].final_speed_kmh
                - truth_by_id[measurement_id].gt_speed_kmh
            )
            for measurement_id in ids
        }
        scopes[scope_name] = {
            "measurement_ids_hash": canonical_hash(list(ids)),
            "candidate": {
                "raw": _point_metrics(candidate_raw_errors, ids),
                "final": _point_metrics(candidate_final_errors, ids),
            },
            "comparator": {
                "raw": _point_metrics(comparator_raw_errors, ids),
                "final": _point_metrics(comparator_final_errors, ids),
            },
        }
    common = {
        "schema_version": 1,
        "stage_id": "utfpr_h9_planar_vector_interval_ols_v1",
        "candidate_id": H9_PRIMARY_HYPOTHESIS,
        "comparator_candidate_id": H9_COMPARATOR_CANDIDATE_ID,
    }
    return (
        {
            **common,
            "fixed_denominator": H9_COMMON_COHORT_COUNT,
            "scopes": {name: scopes[name] for name in ("pooled", *H9_FOLD_IDS)},
        },
        {
            **common,
            "scopes": {name: scopes[name] for name in ("lane_1", "mature")},
        },
    )


def _point_metrics(
    errors_by_id: Mapping[str, float | None],
    denominator_ids: tuple[str, ...],
) -> Mapping[str, object]:
    error_values: list[float] = []
    for measurement_id in denominator_ids:
        value = errors_by_id.get(measurement_id)
        if value is not None:
            error_values.append(value)
    errors = tuple(error_values)
    absolute = tuple(abs(error) for error in errors)
    success_count = len(errors)
    denominator = len(denominator_ids)
    failure_count = denominator - success_count
    return {
        "denominator": denominator,
        "success_count": success_count,
        "rejection_count": 0,
        "failure_count": failure_count,
        "fixed_denominator_coverage": (success_count / denominator if denominator else 0.0),
        "mae_kmh": statistics.fmean(absolute) if absolute else None,
        "rmse_kmh": (
            math.sqrt(statistics.fmean(error * error for error in errors)) if errors else None
        ),
        "median_ae_kmh": statistics.median(absolute) if absolute else None,
        "p95_ae_kmh": _percentile(absolute, 0.95) if absolute else None,
        "signed_bias_kmh": statistics.fmean(errors) if errors else None,
    }


def _numerical_admission_predicates(
    predictions: tuple[H9OOFPrediction, ...],
    candidate_metrics: Mapping[str, object],
    stratified_metrics: Mapping[str, object],
) -> Mapping[str, bool]:
    raw_success = sum(row.raw_status == "success" for row in predictions)
    final_success = sum(row.final_status == "success" for row in predictions)
    scope_records = {
        **cast(Mapping[str, Mapping[str, object]], candidate_metrics["scopes"]),
        **cast(Mapping[str, Mapping[str, object]], stratified_metrics["scopes"]),
    }
    comparisons: list[bool] = []
    for scope_name in H9_EVALUATION_SCOPES:
        scope = scope_records[scope_name]
        candidate = cast(Mapping[str, Mapping[str, object]], scope["candidate"])
        comparator = cast(Mapping[str, Mapping[str, object]], scope["comparator"])
        for stage in ("raw", "final"):
            candidate_stage = candidate[stage]
            comparator_stage = comparator[stage]
            same_cohort = _same_complete_cohort(candidate_stage, comparator_stage)
            for metric in ("mae_kmh", "rmse_kmh"):
                candidate_value = candidate_stage[metric]
                comparator_value = comparator_stage[metric]
                comparable = type(candidate_value) in (int, float) and type(comparator_value) in (
                    int,
                    float,
                )
                comparisons.append(
                    same_cohort
                    and comparable
                    and float(cast(int | float, candidate_value))
                    <= float(cast(int | float, comparator_value)) + H9_TOLERANCE
                )
    pooled = scope_records["pooled"]
    pooled_candidate = cast(Mapping[str, Mapping[str, object]], pooled["candidate"])
    pooled_comparator = cast(Mapping[str, Mapping[str, object]], pooled["comparator"])
    return {
        "raw_success_72_of_72": raw_success == H9_COMMON_COHORT_COUNT,
        "final_success_72_of_72": final_success == H9_COMMON_COHORT_COUNT,
        "all_28_scope_mae_rmse_non_degraded": len(comparisons) == 28 and all(comparisons),
        "pooled_raw_mae_or_rmse_strict_improvement": _strict_pooled_improvement(
            pooled_candidate["raw"],
            pooled_comparator["raw"],
        ),
        "pooled_final_mae_or_rmse_strict_improvement": _strict_pooled_improvement(
            pooled_candidate["final"],
            pooled_comparator["final"],
        ),
    }


def _strict_pooled_improvement(
    candidate: Mapping[str, object],
    comparator: Mapping[str, object],
) -> bool:
    if not _same_complete_cohort(candidate, comparator):
        return False
    for metric in ("mae_kmh", "rmse_kmh"):
        candidate_value = candidate[metric]
        comparator_value = comparator[metric]
        if (
            type(candidate_value) in (int, float)
            and type(comparator_value) in (int, float)
            and float(cast(int | float, candidate_value))
            < float(cast(int | float, comparator_value)) - H9_TOLERANCE
        ):
            return True
    return False


def _same_complete_cohort(
    candidate: Mapping[str, object],
    comparator: Mapping[str, object],
) -> bool:
    values = (
        candidate.get("success_count"),
        candidate.get("denominator"),
        comparator.get("success_count"),
        comparator.get("denominator"),
    )
    return all(type(value) is int for value in values) and len(set(values)) == 1


def _in_scope(scope: H9Scope, scope_name: str) -> bool:
    if scope_name == "pooled":
        return True
    if scope_name in H9_FOLD_IDS:
        return scope.block_id == scope_name
    if scope_name == "lane_1":
        return scope.lane_id == "1"
    if scope_name == "mature":
        return scope.track_age_stratum == "mature"
    raise H9EvaluationError(f"unknown evaluation scope: {scope_name}")


def _unique_exact(
    values: Sequence[_MeasurementRow],
    expected_type: type[_MeasurementRow],
    label: str,
) -> dict[str, _MeasurementRow]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise H9EvaluationError(f"{label} must be a sequence")
    rows = tuple(values)
    if len(rows) != H9_COMMON_COHORT_COUNT:
        raise H9EvaluationError(f"{label} must contain exactly 72 values")
    if any(type(row) is not expected_type for row in rows):
        raise H9EvaluationError(f"{label} contains an invalid concrete type")
    result = {row.measurement_id: row for row in rows}
    if len(result) != len(rows):
        raise H9EvaluationError(f"{label} measurement IDs must be unique")
    return result


def _percentile(values: tuple[float, ...], quantile: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _text(value: object, label: str) -> str:
    if type(value) is not str or not value:
        raise H9EvaluationError(f"{label} must be nonempty exact text")
    return cast(str, value)


def _nonnegative_finite(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise H9EvaluationError(f"{label} must be a finite number")
    number = float(cast(int | float, value))
    if not math.isfinite(number) or number < 0.0:
        raise H9EvaluationError(f"{label} must be finite and nonnegative")
    return 0.0 if number == 0.0 else number


def _freeze_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: _freeze_value(nested) for key, nested in value.items()})


def _freeze_value(value: object) -> object:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value


def _thaw_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw_value(nested) for key, nested in value.items()}
    if isinstance(value, tuple):
        return [_thaw_value(item) for item in value]
    return value
