from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

from domain.speed.evidence import SpeedGroundTruthEvent
from domain.speed.lane_scale_calibration import LaneScaleCalibrationSample, LaneSpeedCalibration

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.evaluation_queue import FrozenAssociationWindow, StructureEvaluationQueue
from ops.evidence.utfpr.h5_interval_regression.estimation import H5RawPrediction
from ops.evidence.utfpr.h5_interval_regression.evaluation import (
    _block_for,
    _is_training_row,
    _metrics_not_worse,
    _point_metrics,
    _truth_by_queue,
    fixed_denominator_interval_metrics,
    strict_order_statistic,
)
from ops.evidence.utfpr.tuning import (
    InnerFold,
    OuterFold,
    build_nested_folds,
)

from .calibration import (
    FROZEN_LANE_UNIVERSE,
    H6_CANDIDATE_ID,
    apply_positive_scale_sigma,
    apply_positive_scale_speed,
    apply_positive_scale_speed_and_sigma,
    fit_positive_lane_scales,
)

REQUIRED_POINT_SCOPES = ("pooled", "D0", "D1", "D2", "D3", "lane_1", "mature")


class H6ScientificFeasibilityError(ValueError):
    pass


@dataclass(frozen=True)
class H6FoldLaneSupport:
    fold_kind: str
    outer_validation_block: str
    validation_block: str
    training_measurement_ids: tuple[str, ...]
    training_measurement_ids_hash: str
    validation_measurement_ids: tuple[str, ...]
    lane_sample_counts: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class H6InnerFoldEvaluation:
    candidate_id: str
    outer_validation_block: str
    validation_block: str
    training_measurement_ids: tuple[str, ...]
    training_measurement_ids_hash: str
    validation_measurement_ids: tuple[str, ...]
    lane_sample_counts: tuple[tuple[str, int], ...]
    lane_scales: tuple[tuple[str, float], ...]
    scale_parameters_hash: str
    fit_source: str
    score_measurement_ids: tuple[str, ...]
    scores_hash: str


@dataclass(frozen=True)
class H6FoldEvaluation:
    candidate_id: str
    validation_block: str
    training_measurement_ids: tuple[str, ...]
    training_measurement_ids_hash: str
    validation_measurement_ids: tuple[str, ...]
    lane_sample_counts: tuple[tuple[str, int], ...]
    lane_scales: tuple[tuple[str, float], ...]
    scale_parameters_hash: str
    fit_source: str
    inner_folds: tuple[H6InnerFoldEvaluation, ...]
    calibration_status: str
    calibration_reason: str | None
    calibration_sample_count: int
    p50_multiplier: float | None
    p90_multiplier: float | None


@dataclass(frozen=True)
class H6OOFMeasurement:
    candidate_id: str
    measurement_id: str
    validation_block: str
    lane_id: str | None
    status: str
    reason: str | None
    raw_speed_kmh: float | None
    raw_sigma_kmh: float | None
    final_speed_kmh: float | None
    final_sigma_kmh: float | None
    gt_speed_kmh: float
    signed_error_kmh: float | None
    interval_status: str
    interval_reason: str | None
    p50_lower_kmh: float | None
    p50_upper_kmh: float | None
    p90_lower_kmh: float | None
    p90_upper_kmh: float | None
    scale_application_count: int

    def to_mapping(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class H6CandidateEvaluation:
    candidate_id: str
    oof_predictions: tuple[H6OOFMeasurement, ...]
    folds: tuple[H6FoldEvaluation, ...]
    point_metrics: Mapping[str, object]
    block_metrics: Mapping[str, object]
    interval_diagnostics: Mapping[str, object]


@dataclass(frozen=True)
class _IntervalCalibration:
    status: str
    reason: str | None
    sample_count: int
    p50_multiplier: float | None
    p90_multiplier: float | None
    inner_folds: tuple[H6InnerFoldEvaluation, ...]


def preflight_fold_lane_support(
    predictions: Iterable[H5RawPrediction],
) -> tuple[H6FoldLaneSupport, ...]:
    rows = tuple(sorted(predictions, key=lambda row: row.measurement_id))
    _require_h6_rows(rows)
    records: list[H6FoldLaneSupport] = []
    for outer in build_nested_folds():
        records.append(_lane_support_record(rows, outer, outer))
        for inner in outer.inner_folds:
            records.append(_lane_support_record(rows, inner, outer))
    return tuple(records)


def fit_training_positive_scale(
    rows: Iterable[H5RawPrediction],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
) -> LaneSpeedCalibration:
    training = tuple(rows)
    _require_training_rows(training)
    samples: list[LaneScaleCalibrationSample] = []
    for row in training:
        assert row.lane_id is not None and row.raw_speed_kmh is not None
        truth = truth_by_id.get(row.measurement_id)
        if truth is None:
            raise ValueError("H6 training truth is missing")
        try:
            samples.append(
                LaneScaleCalibrationSample(
                    measurement_id=row.measurement_id,
                    lane_id=row.lane_id,
                    predicted_speed_kmh=row.raw_speed_kmh,
                    gt_speed_kmh=truth.gt_speed_kmh,
                )
            )
        except ValueError as exc:
            raise H6ScientificFeasibilityError(str(exc)) from exc
    try:
        return fit_positive_lane_scales(samples)
    except ValueError as exc:
        raise H6ScientificFeasibilityError(str(exc)) from exc


def scale_parameters_hash(calibration: LaneSpeedCalibration) -> str:
    return canonical_hash(
        [
            {"lane_id": lane_id, "scale": scale, "intercept": 0.0}
            for lane_id, scale in calibration.lane_scales
        ]
    )


def evaluate_h6_candidate(
    queue: StructureEvaluationQueue,
    predictions: Iterable[H5RawPrediction],
    truth_events: Iterable[SpeedGroundTruthEvent],
) -> H6CandidateEvaluation:
    rows = tuple(sorted(predictions, key=lambda row: row.measurement_id))
    expected_ids = tuple(sorted(window.measurement_id for window in queue.eligible_windows))
    if not rows or tuple(row.measurement_id for row in rows) != expected_ids:
        raise ValueError("H6 evaluation requires one prediction per fixed queue measurement")
    _require_h6_rows(rows)
    window_by_id = {window.measurement_id: window for window in queue.eligible_windows}
    _require_queue_windows(rows, window_by_id)
    truth_by_id = _truth_by_queue(
        window_by_id,
        truth_events,
        expected_total_count=queue.eligible_truth_count,
    )
    preflight_fold_lane_support(rows)

    folds: list[H6FoldEvaluation] = []
    oof_by_id: dict[str, H6OOFMeasurement] = {}
    for fold in build_nested_folds():
        training = tuple(row for row in rows if _is_training_row(row, fold))
        validation = tuple(row for row in rows if _block_for(row) == fold.validation_block)
        calibration = fit_training_positive_scale(training, truth_by_id)
        interval = _fit_nested_interval_calibration(rows, truth_by_id, fold)
        for row in validation:
            measurement = _build_oof_measurement(
                row,
                truth_by_id[row.measurement_id],
                calibration,
                interval,
            )
            if measurement.measurement_id in oof_by_id:
                raise ValueError("H6 OOF measurement was evaluated more than once")
            oof_by_id[measurement.measurement_id] = measurement
        training_ids = tuple(row.measurement_id for row in training)
        validation_ids = tuple(row.measurement_id for row in validation)
        folds.append(
            H6FoldEvaluation(
                candidate_id=H6_CANDIDATE_ID,
                validation_block=fold.validation_block,
                training_measurement_ids=training_ids,
                training_measurement_ids_hash=canonical_hash(list(training_ids)),
                validation_measurement_ids=validation_ids,
                lane_sample_counts=calibration.lane_sample_counts,
                lane_scales=calibration.lane_scales,
                scale_parameters_hash=scale_parameters_hash(calibration),
                fit_source="set01_purged_outer_training_truth",
                inner_folds=interval.inner_folds,
                calibration_status=interval.status,
                calibration_reason=interval.reason,
                calibration_sample_count=interval.sample_count,
                p50_multiplier=interval.p50_multiplier,
                p90_multiplier=interval.p90_multiplier,
            )
        )
    if set(oof_by_id) != set(expected_ids):
        raise ValueError("H6 OOF folds do not cover the fixed queue")
    oof = tuple(oof_by_id[measurement_id] for measurement_id in expected_ids)
    block_metrics = {
        block_id: point_metrics(
            (row for row in oof if row.validation_block == block_id),
            denominator=sum(row.validation_block == block_id for row in oof),
        )
        for block_id in ("D0", "D1", "D2", "D3")
    }
    return H6CandidateEvaluation(
        candidate_id=H6_CANDIDATE_ID,
        oof_predictions=oof,
        folds=tuple(folds),
        point_metrics=point_metrics(oof, denominator=len(expected_ids)),
        block_metrics=block_metrics,
        interval_diagnostics=fixed_denominator_interval_diagnostics(
            oof,
            denominator=len(expected_ids),
        ),
    )


def point_metrics(
    rows: Iterable[H6OOFMeasurement],
    *,
    denominator: int,
) -> dict[str, object]:
    result = _point_metrics(rows, denominator=denominator)  # type: ignore[arg-type]
    result["signed_bias_kmh"] = result.pop("bias_kmh")
    return result


def fixed_denominator_interval_diagnostics(
    rows: Iterable[H6OOFMeasurement],
    *,
    denominator: int,
) -> dict[str, object]:
    result = fixed_denominator_interval_metrics(  # type: ignore[arg-type]
        rows,
        denominator=denominator,
    )
    return {"role": "descriptive_not_h6_selection", **result}


def adjudicate_h6(
    evaluation: H6CandidateEvaluation,
    stratified_metrics: Mapping[str, object],
    control_candidate_metrics: Mapping[str, object],
    control_block_metrics: Mapping[str, object],
    control_stratified_metrics: Mapping[str, object],
    *,
    research_artifact_hashes_complete: bool,
    raw_prediction_invariance_passed: bool,
    output_hashes_complete: bool,
    tolerance: float = 1e-9,
) -> dict[str, object]:
    if evaluation.candidate_id != H6_CANDIDATE_ID:
        raise ValueError("unknown H6 candidate")
    candidate_scopes = _candidate_point_scopes(evaluation, stratified_metrics)
    control_scopes = _control_point_scopes(
        control_candidate_metrics,
        control_block_metrics,
        control_stratified_metrics,
    )
    scope_checks = {
        scope: _metrics_not_worse(candidate_scopes[scope], control_scopes[scope], tolerance)
        for scope in REQUIRED_POINT_SCOPES
    }
    interval = evaluation.interval_diagnostics
    fold_hashes_complete = _fold_hashes_complete(evaluation.folds)
    checks = {
        "research_artifact_hashes_complete": research_artifact_hashes_complete,
        "raw_prediction_invariance_passed": raw_prediction_invariance_passed,
        "all_outer_and_inner_training_folds_cover_frozen_lane_universe": (
            len(evaluation.folds) == 4
            and all(
                tuple(lane for lane, _count in fold.lane_sample_counts) == FROZEN_LANE_UNIVERSE
                and len(fold.inner_folds) == 3
                and all(
                    tuple(lane for lane, _count in inner.lane_sample_counts) == FROZEN_LANE_UNIVERSE
                    for inner in fold.inner_folds
                )
                for fold in evaluation.folds
            )
        ),
        "point_success_72_of_72": (
            evaluation.point_metrics.get("denominator") == 72
            and evaluation.point_metrics.get("success_count") == 72
            and evaluation.point_metrics.get("rejected_count") == 0
            and evaluation.point_metrics.get("failed_count") == 0
        ),
        "all_final_speeds_finite_and_strictly_positive": sum(
            row.final_speed_kmh is not None
            and math.isfinite(row.final_speed_kmh)
            and row.final_speed_kmh > 0.0
            and row.scale_application_count == 1
            for row in evaluation.oof_predictions
        )
        == 72,
        "all_point_scopes_not_worse": all(scope_checks.values()),
        "uncertainty_failure_zero": interval.get("uncertainty_failure_count") == 0,
        "calibration_failure_zero": interval.get("calibration_failure_count") == 0,
        "all_output_and_fold_hashes_complete": output_hashes_complete and fold_hashes_complete,
    }
    admitted = all(checks.values())
    return {
        "candidate_id": H6_CANDIDATE_ID,
        "promotion_status": ("admitted_as_retained_point_method" if admitted else "not_admitted"),
        "point_scope_checks": scope_checks,
        "admission_checks": checks,
        "interval_diagnostic_role": "descriptive_not_h6_selection",
        "interval_numeric_values_used_for_selection": False,
        "may_trigger_set03": False,
        "retained_winner_candidate_id": (
            H6_CANDIDATE_ID if admitted else "interval_ols_stage_isolated"
        ),
        "stop_reason": (
            "all_set01_gates_passed_retained_point_only" if admitted else "set01_gate_failed"
        ),
    }


def feasibility_negative_adjudication(reason: str) -> dict[str, object]:
    if not reason:
        raise ValueError("H6 feasibility reason must not be empty")
    return {
        "candidate_id": H6_CANDIDATE_ID,
        "promotion_status": "not_admitted",
        "point_scope_checks": {},
        "admission_checks": {"scientific_feasibility": False},
        "interval_diagnostic_role": "descriptive_not_h6_selection",
        "interval_numeric_values_used_for_selection": False,
        "may_trigger_set03": False,
        "retained_winner_candidate_id": "interval_ols_stage_isolated",
        "stop_reason": "feasibility_negative_not_run",
        "feasibility_reason": reason,
    }


def _lane_support_record(
    rows: tuple[H5RawPrediction, ...],
    fold: OuterFold | InnerFold,
    outer: OuterFold,
) -> H6FoldLaneSupport:
    training = tuple(row for row in rows if _is_training_row(row, fold))
    if isinstance(fold, OuterFold):
        validation = tuple(row for row in rows if _block_for(row) == fold.validation_block)
        fold_kind = "outer"
    else:
        validation = tuple(
            row
            for row in rows
            if _block_for(row) == fold.validation_block and _is_training_row(row, outer)
        )
        fold_kind = "inner"
    _require_training_rows(training)
    training_ids = tuple(row.measurement_id for row in training)
    validation_ids = tuple(row.measurement_id for row in validation)
    if set(training_ids) & set(validation_ids):
        raise ValueError("H6 fold training and validation IDs overlap")
    counts = Counter(row.lane_id for row in training)
    lane_counts = tuple((lane, counts[lane]) for lane in FROZEN_LANE_UNIVERSE)
    if any(count <= 0 for _lane, count in lane_counts):
        raise ValueError("H6 training fold is missing a frozen lane")
    return H6FoldLaneSupport(
        fold_kind=fold_kind,
        outer_validation_block=outer.validation_block,
        validation_block=fold.validation_block,
        training_measurement_ids=training_ids,
        training_measurement_ids_hash=canonical_hash(list(training_ids)),
        validation_measurement_ids=validation_ids,
        lane_sample_counts=lane_counts,
    )


def _fit_nested_interval_calibration(
    rows: tuple[H5RawPrediction, ...],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
    outer: OuterFold,
) -> _IntervalCalibration:
    scores: list[float] = []
    score_ids: list[str] = []
    records: list[H6InnerFoldEvaluation] = []
    try:
        for inner in outer.inner_folds:
            training = tuple(row for row in rows if _is_training_row(row, inner))
            validation = tuple(
                row
                for row in rows
                if _block_for(row) == inner.validation_block and _is_training_row(row, outer)
            )
            calibration = fit_training_positive_scale(training, truth_by_id)
            inner_scores = tuple(
                _standardized_score(row, truth_by_id[row.measurement_id], calibration)
                for row in validation
            )
            training_ids = tuple(row.measurement_id for row in training)
            validation_ids = tuple(row.measurement_id for row in validation)
            inner_score_ids = tuple(row.measurement_id for row in validation)
            scores.extend(inner_scores)
            score_ids.extend(inner_score_ids)
            records.append(
                H6InnerFoldEvaluation(
                    candidate_id=H6_CANDIDATE_ID,
                    outer_validation_block=outer.validation_block,
                    validation_block=inner.validation_block,
                    training_measurement_ids=training_ids,
                    training_measurement_ids_hash=canonical_hash(list(training_ids)),
                    validation_measurement_ids=validation_ids,
                    lane_sample_counts=calibration.lane_sample_counts,
                    lane_scales=calibration.lane_scales,
                    scale_parameters_hash=scale_parameters_hash(calibration),
                    fit_source="set01_purged_inner_training_truth",
                    score_measurement_ids=inner_score_ids,
                    scores_hash=canonical_hash(
                        [
                            {"measurement_id": measurement_id, "score": score}
                            for measurement_id, score in zip(
                                inner_score_ids,
                                inner_scores,
                                strict=True,
                            )
                        ]
                    ),
                )
            )
        if len(score_ids) != len(set(score_ids)):
            raise ValueError("H6 calibration measurement evaluated more than once")
        p50 = strict_order_statistic(scores, 0.50)
        p90 = strict_order_statistic(scores, 0.90)
    except H6ScientificFeasibilityError:
        raise
    except ValueError as exc:
        return _IntervalCalibration("failed", str(exc), len(scores), None, None, tuple(records))
    return _IntervalCalibration("success", None, len(scores), p50, p90, tuple(records))


def _standardized_score(
    row: H5RawPrediction,
    truth: SpeedGroundTruthEvent,
    calibration: LaneSpeedCalibration,
) -> float:
    if (
        row.status != "success"
        or row.uncertainty_status != "success"
        or row.raw_speed_kmh is None
        or row.raw_sigma_kmh is None
        or row.lane_id is None
    ):
        raise ValueError("H6 interval diagnostic cohort is incomplete")
    final_speed, final_sigma = apply_positive_scale_speed_and_sigma(
        row.raw_speed_kmh,
        row.raw_sigma_kmh,
        row.lane_id,
        calibration,
        final_speed_kmh=row.final_speed_kmh,
    )
    score = abs(truth.gt_speed_kmh - final_speed) / final_sigma
    if not math.isfinite(score):
        raise ValueError("H6 interval diagnostic score must be finite")
    return score


def _build_oof_measurement(
    row: H5RawPrediction,
    truth: SpeedGroundTruthEvent,
    calibration: LaneSpeedCalibration,
    interval: _IntervalCalibration,
) -> H6OOFMeasurement:
    block = _block_for(row)
    if row.status != "success" or row.raw_speed_kmh is None or row.lane_id is None:
        return _failed_measurement(row, truth, block, row.reason or "point_failure")
    try:
        final_speed = apply_positive_scale_speed(
            row.raw_speed_kmh,
            row.lane_id,
            calibration,
            final_speed_kmh=row.final_speed_kmh,
        )
    except ValueError as exc:
        return _failed_measurement(row, truth, block, str(exc))
    signed_error = final_speed - truth.gt_speed_kmh
    if row.uncertainty_status != "success" or row.raw_sigma_kmh is None:
        return _point_only_measurement(
            row,
            truth,
            block,
            final_speed,
            signed_error,
            final_sigma=None,
            interval_reason="uncertainty_failure",
        )
    final_sigma = apply_positive_scale_sigma(
        row.raw_sigma_kmh,
        row.lane_id,
        calibration,
    )
    if (
        interval.status != "success"
        or interval.p50_multiplier is None
        or interval.p90_multiplier is None
    ):
        return _point_only_measurement(
            row,
            truth,
            block,
            final_speed,
            signed_error,
            final_sigma=final_sigma,
            interval_reason="calibration_failure",
        )
    p50_radius = interval.p50_multiplier * final_sigma
    p90_radius = interval.p90_multiplier * final_sigma
    return H6OOFMeasurement(
        candidate_id=H6_CANDIDATE_ID,
        measurement_id=row.measurement_id,
        validation_block=block,
        lane_id=row.lane_id,
        status="success",
        reason=None,
        raw_speed_kmh=row.raw_speed_kmh,
        raw_sigma_kmh=row.raw_sigma_kmh,
        final_speed_kmh=final_speed,
        final_sigma_kmh=final_sigma,
        gt_speed_kmh=truth.gt_speed_kmh,
        signed_error_kmh=signed_error,
        interval_status="success",
        interval_reason=None,
        p50_lower_kmh=final_speed - p50_radius,
        p50_upper_kmh=final_speed + p50_radius,
        p90_lower_kmh=final_speed - p90_radius,
        p90_upper_kmh=final_speed + p90_radius,
        scale_application_count=1,
    )


def _point_only_measurement(
    row: H5RawPrediction,
    truth: SpeedGroundTruthEvent,
    block: str,
    final_speed: float,
    signed_error: float,
    *,
    final_sigma: float | None,
    interval_reason: str,
) -> H6OOFMeasurement:
    return H6OOFMeasurement(
        candidate_id=H6_CANDIDATE_ID,
        measurement_id=row.measurement_id,
        validation_block=block,
        lane_id=row.lane_id,
        status="success",
        reason=None,
        raw_speed_kmh=row.raw_speed_kmh,
        raw_sigma_kmh=row.raw_sigma_kmh,
        final_speed_kmh=final_speed,
        final_sigma_kmh=final_sigma,
        gt_speed_kmh=truth.gt_speed_kmh,
        signed_error_kmh=signed_error,
        interval_status="failed",
        interval_reason=interval_reason,
        p50_lower_kmh=None,
        p50_upper_kmh=None,
        p90_lower_kmh=None,
        p90_upper_kmh=None,
        scale_application_count=1,
    )


def _failed_measurement(
    row: H5RawPrediction,
    truth: SpeedGroundTruthEvent,
    block: str,
    reason: str,
) -> H6OOFMeasurement:
    return H6OOFMeasurement(
        candidate_id=H6_CANDIDATE_ID,
        measurement_id=row.measurement_id,
        validation_block=block,
        lane_id=row.lane_id,
        status="failed" if row.status == "success" else row.status,
        reason=reason,
        raw_speed_kmh=row.raw_speed_kmh,
        raw_sigma_kmh=row.raw_sigma_kmh,
        final_speed_kmh=None,
        final_sigma_kmh=None,
        gt_speed_kmh=truth.gt_speed_kmh,
        signed_error_kmh=None,
        interval_status="failed",
        interval_reason="point_failure",
        p50_lower_kmh=None,
        p50_upper_kmh=None,
        p90_lower_kmh=None,
        p90_upper_kmh=None,
        scale_application_count=0,
    )


def _candidate_point_scopes(
    evaluation: H6CandidateEvaluation,
    stratified: Mapping[str, object],
) -> dict[str, Mapping[str, object]]:
    candidates = _mapping(stratified.get("candidates"), "H6 stratified candidates")
    candidate = _mapping(candidates.get(H6_CANDIDATE_ID), "H6 stratified metrics")
    lane = _mapping(candidate.get("lane_id"), "H6 lane strata")
    age = _mapping(candidate.get("track_age"), "H6 track-age strata")
    scopes: dict[str, Mapping[str, object]] = {"pooled": evaluation.point_metrics}
    for block in ("D0", "D1", "D2", "D3"):
        scopes[block] = _mapping(evaluation.block_metrics.get(block), f"H6 block {block}")
    scopes["lane_1"] = _mapping(lane.get("1"), "H6 lane 1")
    scopes["mature"] = _mapping(age.get("mature"), "H6 mature")
    return scopes


def _control_point_scopes(
    candidate_metrics: Mapping[str, object],
    block_metrics: Mapping[str, object],
    stratified: Mapping[str, object],
) -> dict[str, Mapping[str, object]]:
    control_id = "interval_ols_stage_isolated"
    control_candidate = _mapping(candidate_metrics.get(control_id), "H5 control candidate")
    control_blocks = _mapping(block_metrics.get(control_id), "H5 control blocks")
    stratified_candidates = _mapping(stratified.get("candidates"), "H5 stratified candidates")
    control_strata = _mapping(stratified_candidates.get(control_id), "H5 control strata")
    lane = _mapping(control_strata.get("lane_id"), "H5 control lane strata")
    age = _mapping(control_strata.get("track_age"), "H5 control track-age strata")
    scopes: dict[str, Mapping[str, object]] = {
        "pooled": _mapping(control_candidate.get("point"), "H5 control point")
    }
    for block in ("D0", "D1", "D2", "D3"):
        scopes[block] = _mapping(control_blocks.get(block), f"H5 control block {block}")
    scopes["lane_1"] = _mapping(lane.get("1"), "H5 control lane 1")
    scopes["mature"] = _mapping(age.get("mature"), "H5 control mature")
    return scopes


def _fold_hashes_complete(folds: tuple[H6FoldEvaluation, ...]) -> bool:
    hashes = [
        value
        for fold in folds
        for value in (fold.training_measurement_ids_hash, fold.scale_parameters_hash)
    ]
    hashes.extend(
        value
        for fold in folds
        for inner in fold.inner_folds
        for value in (
            inner.training_measurement_ids_hash,
            inner.scale_parameters_hash,
            inner.scores_hash,
        )
    )
    return bool(hashes) and all(
        len(value) == 64 and all(character in "0123456789abcdef" for character in value)
        for value in hashes
    )


def _require_h6_rows(rows: tuple[H5RawPrediction, ...]) -> None:
    if not rows or any(row.candidate_id != H6_CANDIDATE_ID for row in rows):
        raise ValueError("unknown H6 candidate")
    measurement_ids = tuple(row.measurement_id for row in rows)
    if len(measurement_ids) != len(set(measurement_ids)):
        raise ValueError("H6 predictions contain duplicate measurement IDs")


def _require_training_rows(rows: tuple[H5RawPrediction, ...]) -> None:
    if not rows:
        raise H6ScientificFeasibilityError("H6 positive scale has no training measurements")
    if any(
        row.status != "success"
        or row.raw_speed_kmh is None
        or not math.isfinite(row.raw_speed_kmh)
        or row.raw_speed_kmh <= 0.0
        or row.lane_id not in FROZEN_LANE_UNIVERSE
        or row.uncertainty_status != "success"
        or row.raw_sigma_kmh is None
        or not math.isfinite(row.raw_sigma_kmh)
        or row.raw_sigma_kmh <= 0.0
        for row in rows
    ):
        raise H6ScientificFeasibilityError(
            "H6 positive scale training contains invalid point, uncertainty, or lane"
        )
    lanes = tuple(sorted({row.lane_id for row in rows}))
    if lanes != FROZEN_LANE_UNIVERSE:
        raise H6ScientificFeasibilityError("H6 training fold is missing a frozen lane")


def _require_queue_windows(
    rows: tuple[H5RawPrediction, ...],
    window_by_id: Mapping[str, FrozenAssociationWindow],
) -> None:
    for row in rows:
        window = window_by_id[row.measurement_id]
        if (
            row.dataset_id,
            row.clip,
            row.camera_id,
            row.frame_start,
            row.frame_end,
            row.tracker_id,
            row.component_id,
        ) != (
            window.dataset_id,
            window.clip,
            window.camera_id,
            window.frame_start,
            window.frame_end,
            window.tracker_id,
            window.component_id,
        ):
            raise ValueError("H6 prediction differs from the fixed queue window")


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value
