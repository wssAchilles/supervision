from __future__ import annotations

import math
import random
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

from domain.speed.evidence import SpeedGroundTruthEvent
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.lane_scale_calibration import (
    LaneScaleCalibrationMode,
    LaneScaleCalibrationSample,
    LaneSpeedCalibration,
    fit_lane_speed_calibration,
)
from domain.speed.uncertainty_propagation import propagate_affine_sigma
from scipy.stats import chi2

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.evaluation_queue import FrozenAssociationWindow, StructureEvaluationQueue
from ops.evidence.utfpr.tuning import (
    InnerFold,
    OuterFold,
    assign_set01_block,
    build_nested_folds,
    is_training_event_for_fold,
    measurement_midpoint_s,
)

from .contracts import (
    H5_DISTANCE_THRESHOLDS_M,
    H5_TRACK_AGE_THRESHOLDS_SOURCE_FRAMES,
    h5_candidate_specs,
)
from .estimation import H5RawPrediction


@dataclass(frozen=True)
class H5OOFMeasurement:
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

    def to_mapping(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class H5InnerFoldEvaluation:
    candidate_id: str
    validation_block: str
    training_measurement_ids: tuple[str, ...]
    training_measurement_ids_hash: str
    validation_measurement_ids: tuple[str, ...]
    oof_affine_parameters: tuple[tuple[str, tuple[float, float]], ...]
    oof_affine_parameters_hash: str
    oof_affine_fit_source: str
    score_measurement_ids: tuple[str, ...]
    scores_hash: str


@dataclass(frozen=True)
class H5FoldEvaluation:
    candidate_id: str
    validation_block: str
    training_measurement_ids: tuple[str, ...]
    training_measurement_ids_hash: str
    validation_measurement_ids: tuple[str, ...]
    oof_affine_parameters: tuple[tuple[str, tuple[float, float]], ...]
    oof_affine_parameters_hash: str
    oof_affine_fit_source: str
    inner_folds: tuple[H5InnerFoldEvaluation, ...]
    calibration_status: str
    calibration_reason: str | None
    calibration_sample_count: int
    p50_multiplier: float | None
    p90_multiplier: float | None


@dataclass(frozen=True)
class H5CandidateEvaluation:
    candidate_id: str
    oof_predictions: tuple[H5OOFMeasurement, ...]
    folds: tuple[H5FoldEvaluation, ...]
    point_metrics: Mapping[str, object]
    block_metrics: Mapping[str, object]
    interval_metrics: Mapping[str, object]


@dataclass(frozen=True)
class _IntervalCalibration:
    status: str
    reason: str | None
    sample_count: int
    p50_multiplier: float | None
    p90_multiplier: float | None
    inner_folds: tuple[H5InnerFoldEvaluation, ...]


def evaluate_h5_candidate(
    queue: StructureEvaluationQueue,
    predictions: Iterable[H5RawPrediction],
    truth_events: Iterable[SpeedGroundTruthEvent],
) -> H5CandidateEvaluation:
    rows = tuple(sorted(predictions, key=lambda row: row.measurement_id))
    expected_ids = tuple(sorted(window.measurement_id for window in queue.eligible_windows))
    if not rows or tuple(row.measurement_id for row in rows) != expected_ids:
        raise ValueError("H5 evaluation requires one prediction per fixed queue measurement")
    candidate_id = rows[0].candidate_id
    if any(row.candidate_id != candidate_id for row in rows):
        raise ValueError("H5 evaluation cannot mix candidates")
    window_by_id = {window.measurement_id: window for window in queue.eligible_windows}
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
            raise ValueError("H5 prediction differs from the fixed queue window")
    truth_by_id = _truth_by_queue(
        window_by_id,
        truth_events,
        expected_total_count=queue.eligible_truth_count,
    )

    folds: list[H5FoldEvaluation] = []
    oof_by_id: dict[str, H5OOFMeasurement] = {}
    for fold in build_nested_folds():
        training = tuple(row for row in rows if _is_training_row(row, fold))
        validation = tuple(row for row in rows if _block_for(row) == fold.validation_block)
        training_ids = tuple(row.measurement_id for row in training)
        validation_ids = tuple(row.measurement_id for row in validation)
        try:
            outer_affine = _fit_training_affine(training, truth_by_id)
        except ValueError:
            outer_affine = None
        interval_calibration = (
            _fit_nested_interval_calibration(rows, truth_by_id, fold)
            if candidate_id != "interval_huber_delta0.2"
            else _IntervalCalibration("not_applicable", None, 0, None, None, ())
        )
        affine_parameters = outer_affine.lane_affines if outer_affine is not None else ()
        for row in validation:
            measurement = _build_oof_measurement(
                row,
                truth_by_id[row.measurement_id],
                outer_affine,
                interval_calibration,
            )
            if measurement.measurement_id in oof_by_id:
                raise ValueError("H5 OOF measurement was evaluated more than once")
            oof_by_id[measurement.measurement_id] = measurement
        folds.append(
            H5FoldEvaluation(
                candidate_id=candidate_id,
                validation_block=fold.validation_block,
                training_measurement_ids=training_ids,
                training_measurement_ids_hash=canonical_hash(list(training_ids)),
                validation_measurement_ids=validation_ids,
                oof_affine_parameters=affine_parameters,
                oof_affine_parameters_hash=_affine_hash(affine_parameters),
                oof_affine_fit_source="set01_purged_outer_training_truth",
                inner_folds=interval_calibration.inner_folds,
                calibration_status=interval_calibration.status,
                calibration_reason=interval_calibration.reason,
                calibration_sample_count=interval_calibration.sample_count,
                p50_multiplier=interval_calibration.p50_multiplier,
                p90_multiplier=interval_calibration.p90_multiplier,
            )
        )
    if set(oof_by_id) != set(expected_ids):
        raise ValueError("H5 OOF folds do not cover the fixed queue")
    oof = tuple(oof_by_id[measurement_id] for measurement_id in expected_ids)
    block_metrics = {
        block_id: _point_metrics(
            tuple(row for row in oof if row.validation_block == block_id),
            denominator=sum(row.validation_block == block_id for row in oof),
        )
        for block_id in ("D0", "D1", "D2", "D3")
    }
    return H5CandidateEvaluation(
        candidate_id=candidate_id,
        oof_predictions=oof,
        folds=tuple(folds),
        point_metrics=_point_metrics(oof, denominator=len(expected_ids)),
        block_metrics=block_metrics,
        interval_metrics=fixed_denominator_interval_metrics(oof, denominator=len(expected_ids)),
    )


def strict_order_statistic(scores: Iterable[float], quantile: float) -> float:
    values = tuple(float(score) for score in scores)
    if not values or any(not math.isfinite(score) or score < 0.0 for score in values):
        raise ValueError("calibration scores must be finite and non-negative")
    if not math.isfinite(quantile) or not 0.0 < quantile < 1.0:
        raise ValueError("calibration quantile must be between zero and one")
    rank = math.ceil((len(values) + 1) * quantile)
    if rank > len(values):
        raise ValueError("calibration order-statistic rank exceeds sample count")
    return sorted(values)[rank - 1]


def apply_affine_speed_and_sigma(
    raw_speed_kmh: float,
    raw_sigma_kmh: float,
    lane_id: str,
    calibration: LaneSpeedCalibration,
) -> tuple[float, float]:
    affine = dict(calibration.lane_affines).get(lane_id)
    if affine is None:
        raise ValueError(f"unseen lane in OOF affine: {lane_id}")
    raw_speed = _finite_non_negative(raw_speed_kmh, "raw_speed_kmh")
    raw_sigma = _finite_positive(raw_sigma_kmh, "raw_sigma_kmh")
    slope, offset = affine
    final_speed = _finite_non_negative(slope * raw_speed + offset, "final_speed_kmh")
    final_sigma = propagate_affine_sigma(raw_sigma, slope, offset)
    return final_speed, _finite_positive(final_sigma, "final_sigma_kmh")


def aggregate_wls_residuals(
    predictions: Iterable[H5RawPrediction],
) -> dict[str, object]:
    rows = tuple(predictions)
    if not rows:
        raise ValueError("WLS residual aggregation requires predictions")
    grouped: dict[str, list[H5RawPrediction]] = {}
    for row in rows:
        if row.candidate_id != "h5_covariance_wls_floor0.01":
            raise ValueError("WLS residual aggregation accepts only the H5 primary candidate")
        block_id = assign_set01_block(measurement_midpoint_s(row.frame_start, row.frame_end))
        grouped.setdefault(block_id, []).append(row)
    blocks = {
        block_id: _aggregate_wls_group(block_rows)
        for block_id, block_rows in sorted(grouped.items())
    }
    return {
        "aggregation": "sum_event_q_and_degrees_of_freedom",
        "pooled_refit": False,
        "blocks": blocks,
        "pooled": _aggregate_wls_group(rows),
    }


def fixed_denominator_interval_metrics(
    rows: Iterable[H5OOFMeasurement],
    *,
    denominator: int,
) -> dict[str, object]:
    measurements = tuple(rows)
    if isinstance(denominator, bool) or denominator <= 0 or len(measurements) != denominator:
        raise ValueError("interval metrics require the complete fixed denominator")
    available = tuple(row for row in measurements if _interval_is_complete(row))
    uncertainty_failures = sum(
        row.interval_status == "failed" and row.interval_reason == "uncertainty_failure"
        for row in measurements
    )
    calibration_failures = sum(
        row.interval_status == "failed" and row.interval_reason == "calibration_failure"
        for row in measurements
    )
    result: dict[str, object] = {
        "denominator": denominator,
        "interval_available_count": len(available),
        "uncertainty_failure_count": uncertainty_failures,
        "calibration_failure_count": calibration_failures,
    }
    for label, nominal, lower_name, upper_name in (
        ("P50", 0.50, "p50_lower_kmh", "p50_upper_kmh"),
        ("P90", 0.90, "p90_lower_kmh", "p90_upper_kmh"),
    ):
        coverage_count = sum(
            float(getattr(row, lower_name)) <= row.gt_speed_kmh <= float(getattr(row, upper_name))
            for row in available
        )
        widths = tuple(
            float(getattr(row, upper_name)) - float(getattr(row, lower_name)) for row in available
        )
        result[label] = {
            "nominal_coverage": nominal,
            "coverage_count": coverage_count,
            "fixed_denominator_coverage": coverage_count / denominator,
            "coverage_shortfall": max(0.0, nominal - coverage_count / denominator),
            "mean_width_kmh": (
                sum(widths) / denominator if len(available) == denominator else None
            ),
        }
    return result


def interval_pareto_status(
    primary: Mapping[str, object],
    comparator: Mapping[str, object],
    *,
    tolerance: float = 1e-9,
) -> str:
    improved = False
    for label, nominal in (("P50", 0.50), ("P90", 0.90)):
        primary_row = primary.get(label)
        comparator_row = comparator.get(label)
        if not isinstance(primary_row, Mapping) or not isinstance(comparator_row, Mapping):
            return "undefined"
        primary_coverage = _optional_finite(primary_row.get("fixed_denominator_coverage"))
        comparator_coverage = _optional_finite(comparator_row.get("fixed_denominator_coverage"))
        primary_width = _optional_finite(primary_row.get("mean_width_kmh"))
        comparator_width = _optional_finite(comparator_row.get("mean_width_kmh"))
        if None in (primary_coverage, comparator_coverage, primary_width, comparator_width):
            return "undefined"
        assert primary_coverage is not None
        assert comparator_coverage is not None
        assert primary_width is not None
        assert comparator_width is not None
        primary_shortfall = max(0.0, nominal - primary_coverage)
        comparator_shortfall = max(0.0, nominal - comparator_coverage)
        if primary_shortfall > comparator_shortfall + tolerance:
            return "failed"
        if primary_width > comparator_width + tolerance:
            return "failed"
        improved = improved or primary_shortfall < comparator_shortfall - tolerance
        improved = improved or primary_width < comparator_width - tolerance
    return "passed" if improved else "failed"


def cluster_bootstrap_metrics(rows: Iterable[H5OOFMeasurement]) -> dict[str, object]:
    grouped: dict[str, list[H5OOFMeasurement]] = {}
    frozen_rows = tuple(rows)
    for row in sorted(
        frozen_rows, key=lambda value: (value.validation_block, value.measurement_id)
    ):
        grouped.setdefault(row.validation_block, []).append(row)
    cluster_ids = ("D0", "D1", "D2", "D3")
    if tuple(sorted(grouped)) != cluster_ids or any(not grouped[block] for block in cluster_ids):
        raise ValueError("cluster bootstrap requires four complete non-empty Set01 blocks")
    interval_complete = all(_interval_is_complete(row) for row in frozen_rows)
    rng = random.Random(0)
    samples: dict[str, list[float]] = {
        "mae_kmh": [],
        "rmse_kmh": [],
        "p50_coverage": [],
        "p90_coverage": [],
        "p50_mean_width_kmh": [],
        "p90_mean_width_kmh": [],
    }
    for _ in range(10000):
        selected = tuple(rng.choice(cluster_ids) for _ in cluster_ids)
        sample = tuple(row for block_id in selected for row in grouped[block_id])
        errors = tuple(row.signed_error_kmh for row in sample if row.signed_error_kmh is not None)
        if not errors:
            raise ValueError("cluster bootstrap point sample has no successful predictions")
        samples["mae_kmh"].append(statistics.fmean(abs(error) for error in errors))
        samples["rmse_kmh"].append(math.sqrt(statistics.fmean(error * error for error in errors)))
        for label, lower_name, upper_name in (
            ("p50", "p50_lower_kmh", "p50_upper_kmh"),
            ("p90", "p90_lower_kmh", "p90_upper_kmh"),
        ):
            if interval_complete:
                covered = sum(
                    float(getattr(row, lower_name))
                    <= row.gt_speed_kmh
                    <= float(getattr(row, upper_name))
                    for row in sample
                )
                widths = tuple(
                    float(getattr(row, upper_name)) - float(getattr(row, lower_name))
                    for row in sample
                )
                samples[f"{label}_coverage"].append(covered / len(sample))
                samples[f"{label}_mean_width_kmh"].append(statistics.fmean(widths))
    return {
        "iterations": 10000,
        "seed": 0,
        "cluster_ids": list(cluster_ids),
        "interval_bootstrap_status": (
            "available" if interval_complete else "unavailable_fixed_denominator_failure"
        ),
        "interval_valid_iterations": 10000 if interval_complete else 0,
        **{
            f"{name}_95ci": _confidence_interval(values) if values else None
            for name, values in samples.items()
        },
    }


def adjudicate_h5(
    evaluations: Iterable[H5CandidateEvaluation],
    residual_diagnostics: Mapping[str, object],
    stratified_metrics: Mapping[str, object],
    *,
    tolerance: float = 1e-9,
) -> dict[str, object]:
    rows = tuple(evaluations)
    candidate_ids = tuple(row.candidate_id for row in rows)
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("H5 adjudication rejects duplicate candidate IDs")
    frozen_ids = {candidate.candidate_id for candidate in h5_candidate_specs()}
    if len(rows) != 4 or set(candidate_ids) != frozen_ids:
        raise ValueError("H5 adjudication requires exactly four frozen candidates")
    by_id = {row.candidate_id: row for row in rows}
    baseline = by_id["baseline_regression"]
    ols = by_id["interval_ols_stage_isolated"]
    primary = by_id["h5_covariance_wls_floor0.01"]
    point_checks = {
        "fixed_72_success": primary.point_metrics.get("success_count") == 72,
        "historical_pooled_not_worse": _historical_not_worse(primary.point_metrics, tolerance),
        "baseline_scopes_not_worse": _all_scopes_not_worse(
            primary,
            baseline,
            stratified_metrics,
            tolerance,
        ),
        "ols_pooled_not_worse_and_one_better": _pooled_not_worse_and_one_better(
            primary.point_metrics,
            ols.point_metrics,
            tolerance,
        ),
    }
    point_passed = all(point_checks.values())
    residual_passed = _residual_gate_passed(residual_diagnostics)
    pareto = interval_pareto_status(
        primary.interval_metrics,
        ols.interval_metrics,
        tolerance=tolerance,
    )
    p50 = _metric_mapping(primary.interval_metrics, "P50")
    p90 = _metric_mapping(primary.interval_metrics, "P90")
    p50_count = _optional_non_negative_int(p50.get("coverage_count"))
    p90_count = _optional_non_negative_int(p90.get("coverage_count"))
    interval_checks = {
        "residual_reference": residual_passed,
        "uncertainty_failure_zero": primary.interval_metrics.get("uncertainty_failure_count") == 0,
        "calibration_failure_zero": primary.interval_metrics.get("calibration_failure_count") == 0,
        "p50_minimum_count": p50_count is not None and p50_count >= 35,
        "p90_minimum_count": p90_count is not None and p90_count >= 64,
        "interval_pareto": pareto == "passed",
    }
    interval_passed = all(interval_checks.values())
    admitted = point_passed and interval_passed
    if admitted:
        winner = "h5_covariance_wls_floor0.01"
        selection_reason = "h5_all_preregistered_gates_passed"
    elif _ols_is_retained(ols, baseline, stratified_metrics, tolerance):
        winner = "interval_ols_stage_isolated"
        selection_reason = "h5_not_admitted_ols_point_gates_passed"
    else:
        winner = "baseline_regression"
        selection_reason = "h5_not_admitted_ols_not_retained"
    contract = {
        "point_checks": point_checks,
        "interval_checks": interval_checks,
        "interval_pareto_status": pareto,
        "retained_winner_candidate_id": winner,
        "retained_winner_selection_reason": selection_reason,
    }
    return {
        "promotion_status": "admitted" if admitted else "not_admitted",
        "point_model_status": "passed" if point_passed else "failed",
        "interval_model_status": "passed" if interval_passed else "failed",
        **contract,
        "retained_winner_contract_hash": canonical_hash(contract),
        "may_trigger_set03": admitted,
    }


def build_stratified_point_metrics(
    queue: StructureEvaluationQueue,
    observations: Iterable[MetricObservationV2],
    evaluations: Iterable[H5CandidateEvaluation],
    *,
    distance_thresholds_m: tuple[float, float],
    track_age_thresholds_source_frames: tuple[float, float],
) -> dict[str, object]:
    if (
        distance_thresholds_m != H5_DISTANCE_THRESHOLDS_M
        or track_age_thresholds_source_frames != H5_TRACK_AGE_THRESHOLDS_SOURCE_FRAMES
    ):
        raise ValueError("H5 stratification thresholds differ from the frozen contract")
    rows = tuple(observations)
    first_frame_by_tracker: dict[int, int] = {}
    for row in rows:
        first_frame_by_tracker[row.tracker_id] = min(
            first_frame_by_tracker.get(row.tracker_id, row.frame_index),
            row.frame_index,
        )
    strata: dict[str, dict[str, str]] = {}
    for window in queue.eligible_windows:
        window_rows = tuple(
            row
            for row in rows
            if row.tracker_id == window.tracker_id
            and row.component_id == window.component_id
            and window.frame_start <= row.frame_index <= window.frame_end
        )
        if not window_rows or any(row.lane_id is None for row in window_rows):
            raise ValueError("H5 strata require complete V2 lane observations")
        lane_ids = {str(row.lane_id) for row in window_rows}
        if len(lane_ids) != 1:
            raise ValueError("H5 strata reject mixed V2 lanes")
        if window.tracker_id not in first_frame_by_tracker:
            raise ValueError("H5 strata cannot determine track age")
        distance = statistics.median(row.world_point_m[1] for row in window_rows)
        track_age = window.frame_start - first_frame_by_tracker[window.tracker_id]
        strata[window.measurement_id] = {
            "lane_id": next(iter(lane_ids)),
            "distance": _band(
                float(distance),
                distance_thresholds_m,
                ("low_y", "mid_y", "high_y"),
            ),
            "track_age": _band(
                float(track_age),
                track_age_thresholds_source_frames,
                ("young", "middle", "mature"),
            ),
        }
    candidates: dict[str, object] = {}
    for evaluation in evaluations:
        by_id = {row.measurement_id: row for row in evaluation.oof_predictions}
        if set(by_id) != set(strata):
            raise ValueError("H5 strata and OOF predictions differ")
        dimensions: dict[str, object] = {}
        for dimension in ("lane_id", "distance", "track_age"):
            groups: dict[str, dict[str, object]] = {}
            for label in sorted({values[dimension] for values in strata.values()}):
                selected = tuple(
                    by_id[measurement_id]
                    for measurement_id, values in strata.items()
                    if values[dimension] == label
                )
                groups[label] = _point_metrics(selected, denominator=len(selected))
            if sum(
                _required_non_negative_int(group.get("denominator")) for group in groups.values()
            ) != len(strata):
                raise ValueError(f"{dimension} strata do not preserve the fixed denominator")
            dimensions[dimension] = groups
        candidates[evaluation.candidate_id] = dimensions
    return {
        "denominator": len(strata),
        "distance_thresholds_m": list(distance_thresholds_m),
        "track_age_thresholds_source_frames": list(track_age_thresholds_source_frames),
        "candidates": dict(sorted(candidates.items())),
    }


def _fit_nested_interval_calibration(
    rows: tuple[H5RawPrediction, ...],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
    outer_fold: OuterFold,
) -> _IntervalCalibration:
    scores: list[float] = []
    score_ids: list[str] = []
    records: list[H5InnerFoldEvaluation] = []
    for inner_fold in outer_fold.inner_folds:
        training = tuple(row for row in rows if _is_training_row(row, inner_fold))
        validation = tuple(
            row
            for row in rows
            if _block_for(row) == inner_fold.validation_block and _is_training_row(row, outer_fold)
        )
        training_ids = tuple(row.measurement_id for row in training)
        validation_ids = tuple(row.measurement_id for row in validation)
        try:
            affine = _fit_training_affine(training, truth_by_id)
            inner_scores = tuple(
                _standardized_score(row, truth_by_id[row.measurement_id], affine)
                for row in validation
            )
        except ValueError as exc:
            return _IntervalCalibration("failed", str(exc), len(scores), None, None, tuple(records))
        inner_score_ids = tuple(row.measurement_id for row in validation)
        scores.extend(inner_scores)
        score_ids.extend(inner_score_ids)
        records.append(
            H5InnerFoldEvaluation(
                candidate_id=rows[0].candidate_id,
                validation_block=inner_fold.validation_block,
                training_measurement_ids=training_ids,
                training_measurement_ids_hash=canonical_hash(list(training_ids)),
                validation_measurement_ids=validation_ids,
                oof_affine_parameters=affine.lane_affines,
                oof_affine_parameters_hash=_affine_hash(affine.lane_affines),
                oof_affine_fit_source="set01_purged_inner_training_truth",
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
        return _IntervalCalibration(
            "failed",
            "calibration measurement evaluated more than once",
            len(scores),
            None,
            None,
            tuple(records),
        )
    try:
        p50 = strict_order_statistic(scores, 0.50)
        p90 = strict_order_statistic(scores, 0.90)
    except ValueError as exc:
        return _IntervalCalibration("failed", str(exc), len(scores), None, None, tuple(records))
    return _IntervalCalibration("success", None, len(scores), p50, p90, tuple(records))


def _fit_training_affine(
    rows: tuple[H5RawPrediction, ...],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
) -> LaneSpeedCalibration:
    if not rows:
        raise ValueError("OOF affine has no training measurements")
    if any(
        row.status != "success"
        or row.raw_speed_kmh is None
        or row.raw_speed_kmh <= 0.0
        or row.lane_id is None
        for row in rows
    ):
        raise ValueError("OOF affine training contains point failure")
    samples_list: list[LaneScaleCalibrationSample] = []
    for row in rows:
        assert row.raw_speed_kmh is not None and row.lane_id is not None
        samples_list.append(
            LaneScaleCalibrationSample(
                measurement_id=row.measurement_id,
                lane_id=row.lane_id,
                predicted_speed_kmh=row.raw_speed_kmh,
                gt_speed_kmh=truth_by_id[row.measurement_id].gt_speed_kmh,
            )
        )
    samples = tuple(samples_list)
    training_lanes = tuple(sorted({sample.lane_id for sample in samples}))
    return fit_lane_speed_calibration(
        samples,
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
        shrinkage_strength=0.0,
        required_lane_ids=training_lanes,
    )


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
        raise ValueError("calibration cohort contains point or uncertainty failure")
    final_speed, final_sigma = apply_affine_speed_and_sigma(
        row.raw_speed_kmh,
        row.raw_sigma_kmh,
        row.lane_id,
        calibration,
    )
    score = abs(truth.gt_speed_kmh - final_speed) / final_sigma
    if not math.isfinite(score):
        raise ValueError("calibration score must be finite")
    return score


def _build_oof_measurement(
    row: H5RawPrediction,
    truth: SpeedGroundTruthEvent,
    calibration: LaneSpeedCalibration | None,
    interval_calibration: _IntervalCalibration,
) -> H5OOFMeasurement:
    block = _block_for(row)
    if (
        calibration is None
        or row.status != "success"
        or row.raw_speed_kmh is None
        or row.lane_id is None
    ):
        reason = "oof_affine_failure" if calibration is None else row.reason or "point_failure"
        return _failed_oof_measurement(row, truth, block, reason)
    affine = dict(calibration.lane_affines).get(row.lane_id)
    if affine is None:
        return _failed_oof_measurement(row, truth, block, "unseen_validation_lane")
    slope, offset = affine
    final_speed = slope * row.raw_speed_kmh + offset
    if not math.isfinite(final_speed) or final_speed < 0.0:
        return _failed_oof_measurement(row, truth, block, "invalid_oof_speed")
    signed_error = final_speed - truth.gt_speed_kmh
    if row.uncertainty_status == "not_applicable":
        return _successful_point_measurement(
            row,
            truth,
            block,
            final_speed,
            signed_error,
            final_sigma=None,
            interval_status="not_applicable",
            interval_reason=None,
        )
    if row.uncertainty_status != "success" or row.raw_sigma_kmh is None:
        return _successful_point_measurement(
            row,
            truth,
            block,
            final_speed,
            signed_error,
            final_sigma=None,
            interval_status="failed",
            interval_reason="uncertainty_failure",
        )
    final_sigma = propagate_affine_sigma(row.raw_sigma_kmh, slope, offset)
    if not math.isfinite(final_sigma) or final_sigma <= 0.0:
        return _successful_point_measurement(
            row,
            truth,
            block,
            final_speed,
            signed_error,
            final_sigma=None,
            interval_status="failed",
            interval_reason="uncertainty_failure",
        )
    if (
        interval_calibration.status != "success"
        or interval_calibration.p50_multiplier is None
        or interval_calibration.p90_multiplier is None
    ):
        return _successful_point_measurement(
            row,
            truth,
            block,
            final_speed,
            signed_error,
            final_sigma=final_sigma,
            interval_status="failed",
            interval_reason="calibration_failure",
        )
    p50_radius = interval_calibration.p50_multiplier * final_sigma
    p90_radius = interval_calibration.p90_multiplier * final_sigma
    return H5OOFMeasurement(
        candidate_id=row.candidate_id,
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
    )


def _successful_point_measurement(
    row: H5RawPrediction,
    truth: SpeedGroundTruthEvent,
    block: str,
    final_speed: float,
    signed_error: float,
    *,
    final_sigma: float | None,
    interval_status: str,
    interval_reason: str | None,
) -> H5OOFMeasurement:
    return H5OOFMeasurement(
        candidate_id=row.candidate_id,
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
        interval_status=interval_status,
        interval_reason=interval_reason,
        p50_lower_kmh=None,
        p50_upper_kmh=None,
        p90_lower_kmh=None,
        p90_upper_kmh=None,
    )


def _failed_oof_measurement(
    row: H5RawPrediction,
    truth: SpeedGroundTruthEvent,
    block: str,
    reason: str,
) -> H5OOFMeasurement:
    return H5OOFMeasurement(
        candidate_id=row.candidate_id,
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
    )


def _point_metrics(
    rows: Iterable[H5OOFMeasurement],
    *,
    denominator: int,
) -> dict[str, object]:
    measurements = tuple(rows)
    errors = tuple(row.signed_error_kmh for row in measurements if row.signed_error_kmh is not None)
    absolute = tuple(abs(error) for error in errors)
    rejected = sum(row.status == "rejected" for row in measurements)
    failed = sum(row.status == "failed" for row in measurements)
    return {
        "denominator": denominator,
        "n": len(errors),
        "success_count": len(errors),
        "rejected_count": rejected,
        "failed_count": failed,
        "coverage": len(errors) / denominator if denominator else 0.0,
        "mae_kmh": statistics.fmean(absolute) if absolute else None,
        "rmse_kmh": (
            math.sqrt(statistics.fmean(error * error for error in errors)) if errors else None
        ),
        "median_ae_kmh": statistics.median(absolute) if absolute else None,
        "p95_ae_kmh": _percentile(absolute, 0.95) if absolute else None,
        "bias_kmh": statistics.fmean(errors) if errors else None,
    }


def _truth_by_queue(
    window_by_id: Mapping[str, FrozenAssociationWindow],
    truth_events: Iterable[SpeedGroundTruthEvent],
    *,
    expected_total_count: int,
) -> dict[str, SpeedGroundTruthEvent]:
    rows = tuple(truth_events)
    if any(not isinstance(row, SpeedGroundTruthEvent) for row in rows):
        raise TypeError("H5 truth cohort must contain SpeedGroundTruthEvent values")
    measurement_ids = tuple(row.measurement_id for row in rows)
    if len(measurement_ids) != expected_total_count:
        raise ValueError("H5 truth cohort count differs from eligible truth count")
    if len(measurement_ids) != len(set(measurement_ids)):
        raise ValueError("H5 truth cohort contains duplicate measurement IDs")
    if not set(window_by_id).issubset(set(measurement_ids)):
        raise ValueError("H5 truth cohort differs from the fixed queue")
    result = {row.measurement_id: row for row in rows if row.measurement_id in window_by_id}
    for measurement_id, truth in result.items():
        window = window_by_id[measurement_id]
        for field_name in ("dataset_id", "clip", "camera_id", "frame_start", "frame_end"):
            if getattr(truth, field_name) != getattr(window, field_name):
                raise ValueError("H5 truth window differs from the fixed queue window")
    return result


def _block_for(row: H5RawPrediction) -> str:
    return assign_set01_block(measurement_midpoint_s(row.frame_start, row.frame_end))


def _is_training_row(row: H5RawPrediction, fold: OuterFold | InnerFold) -> bool:
    return is_training_event_for_fold(
        measurement_midpoint_s(row.frame_start, row.frame_end),
        fold,
    )


def _affine_hash(affines: tuple[tuple[str, tuple[float, float]], ...]) -> str:
    return canonical_hash(
        [
            {"lane_id": lane_id, "slope": parameters[0], "offset": parameters[1]}
            for lane_id, parameters in affines
        ]
    )


def _percentile(values: tuple[float, ...], quantile: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _confidence_interval(values: list[float]) -> dict[str, float]:
    frozen = tuple(values)
    return {
        "lower": _percentile(frozen, 0.025),
        "upper": _percentile(frozen, 0.975),
    }


def _residual_gate_passed(payload: Mapping[str, object]) -> bool:
    pooled = payload.get("pooled")
    blocks = payload.get("blocks")
    if not isinstance(pooled, Mapping) or not isinstance(blocks, Mapping):
        return False
    if (
        payload.get("aggregation") != "sum_event_q_and_degrees_of_freedom"
        or payload.get("pooled_refit") is not False
        or set(blocks) != {"D0", "D1", "D2", "D3"}
    ):
        return False
    pooled_count = _optional_non_negative_int(pooled.get("event_count"))
    pooled_q = _optional_finite(pooled.get("q"))
    pooled_dof = _optional_non_negative_int(pooled.get("degrees_of_freedom"))
    if pooled_count != 72 or pooled_q is None or pooled_dof is None or pooled_dof <= 0:
        return False
    block_counts = []
    block_q = []
    block_dof = []
    for block_id in ("D0", "D1", "D2", "D3"):
        block = blocks.get(block_id)
        if not isinstance(block, Mapping):
            return False
        count = _optional_non_negative_int(block.get("event_count"))
        q = _optional_finite(block.get("q"))
        dof = _optional_non_negative_int(block.get("degrees_of_freedom"))
        if count is None or count <= 0 or q is None or dof is None or dof <= 0:
            return False
        block_counts.append(count)
        block_q.append(q)
        block_dof.append(dof)
        if block.get("reference_status") != "passed":
            return False
    if (
        sum(block_counts) != pooled_count
        or not math.isclose(sum(block_q), pooled_q, rel_tol=0.0, abs_tol=1e-9)
        or sum(block_dof) != pooled_dof
    ):
        return False
    if pooled.get("reference_status") != "passed":
        return False
    return True


def _historical_not_worse(metrics: Mapping[str, object], tolerance: float) -> bool:
    mae = _optional_finite(metrics.get("mae_kmh"))
    rmse = _optional_finite(metrics.get("rmse_kmh"))
    return (
        mae is not None
        and rmse is not None
        and mae <= 1.055941 + tolerance
        and rmse <= 1.326043 + tolerance
    )


def _all_scopes_not_worse(
    candidate: H5CandidateEvaluation,
    baseline: H5CandidateEvaluation,
    stratified: Mapping[str, object],
    tolerance: float,
) -> bool:
    candidate_scopes = _point_scopes(candidate, stratified)
    baseline_scopes = _point_scopes(baseline, stratified)
    return all(
        _metrics_not_worse(candidate_scopes[scope], baseline_scopes[scope], tolerance)
        for scope in candidate_scopes
    )


def _point_scopes(
    evaluation: H5CandidateEvaluation,
    stratified: Mapping[str, object],
) -> dict[str, Mapping[str, object]]:
    candidates = stratified.get("candidates")
    if not isinstance(candidates, Mapping):
        raise ValueError("stratified metrics lack candidates")
    candidate_strata = candidates.get(evaluation.candidate_id)
    if not isinstance(candidate_strata, Mapping):
        raise ValueError(f"missing stratified metrics for {evaluation.candidate_id}")
    lane = candidate_strata.get("lane_id")
    age = candidate_strata.get("track_age")
    if not isinstance(lane, Mapping) or not isinstance(age, Mapping):
        raise ValueError("stratified metrics lack lane_id or track_age")
    lane_1 = lane.get("1")
    mature = age.get("mature")
    if not isinstance(lane_1, Mapping) or not isinstance(mature, Mapping):
        raise ValueError("stratified metrics lack lane 1 or mature scope")
    scopes: dict[str, Mapping[str, object]] = {"pooled": evaluation.point_metrics}
    for block_id in ("D0", "D1", "D2", "D3"):
        block = evaluation.block_metrics.get(block_id)
        if not isinstance(block, Mapping):
            raise ValueError(f"missing point metrics for block {block_id}")
        scopes[block_id] = block
    scopes["lane_1"] = lane_1
    scopes["mature"] = mature
    return scopes


def _pooled_not_worse_and_one_better(
    candidate: Mapping[str, object],
    comparator: Mapping[str, object],
    tolerance: float,
) -> bool:
    if not _metrics_not_worse(candidate, comparator, tolerance):
        return False
    candidate_mae = _optional_finite(candidate.get("mae_kmh"))
    candidate_rmse = _optional_finite(candidate.get("rmse_kmh"))
    comparator_mae = _optional_finite(comparator.get("mae_kmh"))
    comparator_rmse = _optional_finite(comparator.get("rmse_kmh"))
    assert candidate_mae is not None and candidate_rmse is not None
    assert comparator_mae is not None and comparator_rmse is not None
    return (
        candidate_mae < comparator_mae - tolerance or candidate_rmse < comparator_rmse - tolerance
    )


def _metrics_not_worse(
    candidate: Mapping[str, object],
    comparator: Mapping[str, object],
    tolerance: float,
) -> bool:
    candidate_mae = _optional_finite(candidate.get("mae_kmh"))
    candidate_rmse = _optional_finite(candidate.get("rmse_kmh"))
    comparator_mae = _optional_finite(comparator.get("mae_kmh"))
    comparator_rmse = _optional_finite(comparator.get("rmse_kmh"))
    return (
        candidate_mae is not None
        and candidate_rmse is not None
        and comparator_mae is not None
        and comparator_rmse is not None
        and candidate_mae <= comparator_mae + tolerance
        and candidate_rmse <= comparator_rmse + tolerance
    )


def _ols_is_retained(
    ols: H5CandidateEvaluation,
    baseline: H5CandidateEvaluation,
    stratified: Mapping[str, object],
    tolerance: float,
) -> bool:
    return (
        ols.point_metrics.get("success_count") == 72
        and _historical_not_worse(ols.point_metrics, tolerance)
        and _all_scopes_not_worse(ols, baseline, stratified, tolerance)
    )


def _metric_mapping(payload: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        return {}
    return value


def _band(
    value: float,
    thresholds: tuple[float, float],
    labels: tuple[str, str, str],
) -> str:
    if value <= thresholds[0]:
        return labels[0]
    if value <= thresholds[1]:
        return labels[1]
    return labels[2]


def _aggregate_wls_group(rows: Iterable[H5RawPrediction]) -> dict[str, object]:
    predictions = tuple(sorted(rows, key=lambda row: row.measurement_id))
    diagnostics = tuple(row.covariance_wls_diagnostics for row in predictions)
    if any(
        row.status != "success" or diagnostic is None
        for row, diagnostic in zip(predictions, diagnostics, strict=True)
    ):
        return _failed_residual_group(len(predictions), "missing_event_diagnostics")
    present = tuple(diagnostic for diagnostic in diagnostics if diagnostic is not None)
    q = sum(diagnostic.residual_q for diagnostic in present)
    degrees_of_freedom = sum(diagnostic.residual_degrees_of_freedom for diagnostic in present)
    weight_sum = sum(diagnostic.weight_sum for diagnostic in present)
    squared_weight_sum = sum(diagnostic.squared_weight_sum for diagnostic in present)
    max_weight = max(diagnostic.max_weight for diagnostic in present)
    sample_count = sum(row.sample_count for row in predictions)
    floor_hit_count = sum(diagnostic.floor_hit_count for diagnostic in present)
    if (
        degrees_of_freedom <= 0
        or sample_count <= 0
        or not all(
            math.isfinite(value) and value >= 0.0
            for value in (q, weight_sum, squared_weight_sum, max_weight)
        )
        or weight_sum <= 0.0
        or squared_weight_sum <= 0.0
        or max_weight <= 0.0
        or floor_hit_count < 0
        or floor_hit_count > sample_count
    ):
        return _failed_residual_group(len(predictions), "invalid_event_diagnostics")
    lower = float(chi2.ppf(0.005, degrees_of_freedom))
    upper = float(chi2.ppf(0.995, degrees_of_freedom))
    passed = math.isfinite(lower) and math.isfinite(upper) and lower <= q <= upper
    return {
        "event_count": len(predictions),
        "sample_count": sample_count,
        "q": q,
        "degrees_of_freedom": degrees_of_freedom,
        "reduced_chi2": q / degrees_of_freedom,
        "effective_n": weight_sum * weight_sum / squared_weight_sum,
        "max_weight_share": max_weight / weight_sum,
        "floor_hit_rate": floor_hit_count / sample_count,
        "reference_lower": lower,
        "reference_upper": upper,
        "reference_status": "passed" if passed else "failed",
        "failure_reason": None if passed else "outside_two_sided_99_percent_reference",
    }


def _failed_residual_group(event_count: int, reason: str) -> dict[str, object]:
    return {
        "event_count": event_count,
        "sample_count": None,
        "q": None,
        "degrees_of_freedom": None,
        "reduced_chi2": None,
        "effective_n": None,
        "max_weight_share": None,
        "floor_hit_rate": None,
        "reference_lower": None,
        "reference_upper": None,
        "reference_status": "failed",
        "failure_reason": reason,
    }


def _interval_is_complete(row: H5OOFMeasurement) -> bool:
    values = (
        row.p50_lower_kmh,
        row.p50_upper_kmh,
        row.p90_lower_kmh,
        row.p90_upper_kmh,
    )
    return row.interval_status == "success" and all(
        value is not None and math.isfinite(value) for value in values
    )


def _finite_non_negative(value: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return result


def _finite_positive(value: float, label: str) -> float:
    result = _finite_non_negative(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be positive")
    return result


def _optional_finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _optional_non_negative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _required_non_negative_int(value: object) -> int:
    result = _optional_non_negative_int(value)
    if result is None:
        raise ValueError("metric count must be a non-negative integer")
    return result
