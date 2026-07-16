from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import ClassVar, cast

from domain.speed.evidence import (
    MatchStatus,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
    build_match_metrics,
)
from domain.speed.interval_calibration import IntervalCalibration
from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
)
from ops.evidence.utfpr.interval_validation.reporting import IntervalPrediction
from ops.evidence.utfpr.metric_development.runner import DevelopmentPrediction

__all__ = [
    "LockedMethodEvaluation",
    "LockedPrediction",
    "cluster_bootstrap_ci",
    "cluster_bootstrap_ci_many",
    "evaluate_locked_method",
]

_BOOTSTRAP_ITERATIONS = 10_000
_BOOTSTRAP_SEED = 0
_LOCKED_METHODS = frozenset({"interval_ols", "baseline_regression"})
_POINT_METRIC_ALIASES = {
    "mae_kmh": "speed_mae_kmh",
    "rmse_kmh": "speed_rmse_kmh",
    "median_absolute_error_kmh": "speed_median_ae_kmh",
    "p95_absolute_error_kmh": "speed_p95_ae_kmh",
    "signed_bias_kmh": "signed_bias_kmh",
    "within_3_kmh": "within_3_kmh_ratio",
    "within_5_kmh": "within_5_kmh_ratio",
    "within_10_kmh": "within_10_kmh_ratio",
}


@dataclass(frozen=True)
class LockedPrediction:
    method: str
    dataset_id: str
    clip: str
    camera_id: str
    measurement_id: str
    frame_start: int
    frame_end: int
    tracker_id: int
    status: str
    reason: str | None
    lane_id: str | None
    raw_speed_kmh: float | None
    predicted_speed_kmh: float | None
    speed_uncertainty_kmh: float | None
    sample_count: int
    point_calibration_hash: str | None = None
    interval_calibration_profile: str | None = None
    interval_calibration_sha256: str | None = None
    interval_calibration_input_hash: str | None = None

    VALID_STATUSES: ClassVar[frozenset[str]] = frozenset({"success", "rejected", "failed"})

    def __post_init__(self) -> None:
        for field_name in ("method", "dataset_id", "clip", "camera_id", "measurement_id"):
            _text(getattr(self, field_name), field_name)
        if type(self.frame_start) is not int or type(self.frame_end) is not int:
            raise ValueError("prediction frame bounds must be integers")
        if self.frame_start < 0 or self.frame_end < self.frame_start:
            raise ValueError("prediction frame bounds are invalid")
        if type(self.tracker_id) is not int or self.tracker_id < 0:
            raise ValueError("prediction tracker_id must be a non-negative integer")
        if type(self.sample_count) is not int or self.sample_count < 0:
            raise ValueError("prediction sample_count must be a non-negative integer")
        if self.status not in self.VALID_STATUSES:
            raise ValueError("prediction status is invalid")
        _prediction_provenance(
            self.method,
            self.point_calibration_hash,
            self.interval_calibration_profile,
            self.interval_calibration_sha256,
            self.interval_calibration_input_hash,
        )
        if self.lane_id is not None:
            _text(self.lane_id, "prediction lane_id")
        if self.status == "success":
            if self.reason is not None or self.lane_id is None:
                raise ValueError("successful prediction has invalid status fields")
            _non_negative(self.raw_speed_kmh, "raw_speed_kmh")
            _non_negative(self.predicted_speed_kmh, "predicted_speed_kmh")
            if self.method == "baseline_regression" and self.speed_uncertainty_kmh is not None:
                raise ValueError("baseline_regression forbids speed uncertainty")
            if self.method == "interval_ols" and self.speed_uncertainty_kmh is None:
                raise ValueError("interval_ols successful prediction requires speed uncertainty")
            if self.speed_uncertainty_kmh is not None:
                _non_negative(self.speed_uncertainty_kmh, "speed_uncertainty_kmh")
        elif (
            not isinstance(self.reason, str)
            or not self.reason.strip()
            or self.raw_speed_kmh is not None
            or self.predicted_speed_kmh is not None
            or self.speed_uncertainty_kmh is not None
        ):
            raise ValueError("unsuccessful prediction has invalid status fields")

    @classmethod
    def from_interval_prediction(
        cls,
        prediction: IntervalPrediction,
        *,
        interval_calibration_sha256: str,
        interval_calibration_input_hash: str,
    ) -> LockedPrediction:
        if not isinstance(prediction, IntervalPrediction):
            raise TypeError("prediction must be an IntervalPrediction")
        return cls(
            method=prediction.candidate_id,
            dataset_id=prediction.dataset_id,
            clip=prediction.clip,
            camera_id=prediction.camera_id,
            measurement_id=prediction.measurement_id,
            frame_start=prediction.frame_start,
            frame_end=prediction.frame_end,
            tracker_id=prediction.tracker_id,
            status=prediction.status,
            reason=prediction.reason,
            lane_id=prediction.lane_id,
            raw_speed_kmh=prediction.raw_speed_kmh,
            predicted_speed_kmh=prediction.predicted_speed_kmh,
            speed_uncertainty_kmh=prediction.speed_uncertainty_kmh,
            sample_count=prediction.sample_count,
            interval_calibration_profile="interval_ols",
            interval_calibration_sha256=interval_calibration_sha256,
            interval_calibration_input_hash=interval_calibration_input_hash,
        )

    @classmethod
    def from_development_prediction(cls, prediction: DevelopmentPrediction) -> LockedPrediction:
        if not isinstance(prediction, DevelopmentPrediction):
            raise TypeError("prediction must be a DevelopmentPrediction")
        return cls(
            method=prediction.candidate_id,
            dataset_id=prediction.dataset_id,
            clip=prediction.clip,
            camera_id=prediction.camera_id,
            measurement_id=prediction.measurement_id,
            frame_start=prediction.frame_start,
            frame_end=prediction.frame_end,
            tracker_id=prediction.tracker_id,
            status=prediction.status,
            reason=prediction.reason,
            lane_id=prediction.lane_id,
            raw_speed_kmh=prediction.raw_speed_kmh,
            predicted_speed_kmh=prediction.calibrated_speed_kmh,
            speed_uncertainty_kmh=None,
            sample_count=prediction.sample_count,
            point_calibration_hash=prediction.point_calibration_hash,
        )

    def to_mapping(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LockedMethodEvaluation:
    method: str
    point_calibration_hash: str | None
    interval_calibration_profile: str | None
    interval_calibration_sha256: str | None
    interval_calibration_input_hash: str | None
    eligible_truth_count: int
    frozen_associated_count: int
    structure_eligible_count: int
    predictions: tuple[LockedPrediction, ...]
    matches: tuple[SpeedGroundTruthMatch, ...]
    metrics: Mapping[str, object]
    block_metrics: Mapping[str, object]
    stratified_metrics: Mapping[str, object]

    def __post_init__(self) -> None:
        expected = _prediction_provenance(
            self.method,
            self.point_calibration_hash,
            self.interval_calibration_profile,
            self.interval_calibration_sha256,
            self.interval_calibration_input_hash,
        )
        if any(
            (
                row.method,
                row.point_calibration_hash,
                row.interval_calibration_profile,
                row.interval_calibration_sha256,
                row.interval_calibration_input_hash,
            )
            != expected
            for row in self.predictions
        ):
            raise ValueError("prediction provenance differs from evaluation")
        object.__setattr__(self, "metrics", _freeze_mapping(self.metrics, "metrics"))
        object.__setattr__(
            self,
            "block_metrics",
            _freeze_mapping(self.block_metrics, "block_metrics"),
        )
        object.__setattr__(
            self,
            "stratified_metrics",
            _freeze_mapping(self.stratified_metrics, "stratified_metrics"),
        )


def evaluate_locked_method(
    truth_events: Iterable[SpeedGroundTruthEvent],
    queue: StructureEvaluationQueue,
    observations: Iterable[MetricObservationV2],
    predictions: Iterable[LockedPrediction],
    *,
    set_id: str,
    run_id: str,
    method: str,
    point_calibration_hash: str | None = None,
    interval_calibration: IntervalCalibration | None = None,
    interval_calibration_profile: str | None = None,
    interval_calibration_sha256: str | None = None,
    interval_calibration_input_hash: str | None = None,
    fps: float = 30.15,
    distance_thresholds_m: tuple[float, float] = (8.424386653777736, 8.823666832684635),
    track_age_thresholds_source_frames: tuple[float, float] = (0.0, 4.0),
) -> LockedMethodEvaluation:
    if not isinstance(queue, StructureEvaluationQueue):
        raise TypeError("queue must be a StructureEvaluationQueue")
    provenance = _evaluation_provenance(
        method,
        point_calibration_hash,
        interval_calibration,
        interval_calibration_profile,
        interval_calibration_sha256,
        interval_calibration_input_hash,
    )
    (
        selected_method,
        selected_point_hash,
        selected_interval_profile,
        selected_interval_sha256,
        selected_interval_input_hash,
    ) = provenance
    test_set = _text(set_id, "set_id")
    run = _text(run_id, "run_id")
    frame_rate = _positive(fps, "fps")
    distance_thresholds = _thresholds(distance_thresholds_m, "distance thresholds")
    age_thresholds = _thresholds(
        track_age_thresholds_source_frames,
        "track age thresholds",
    )
    observation_rows = tuple(observations)
    if any(not isinstance(row, MetricObservationV2) for row in observation_rows):
        raise TypeError("observations must contain MetricObservationV2 rows")

    windows = _queue_windows(queue)
    stream_identities = {(window.dataset_id, window.clip, window.camera_id) for window in windows}
    if len(stream_identities) > 1:
        raise ValueError("method evaluation requires a single dataset/clip/camera stream")
    normalized_predictions = _validate_predictions(
        windows,
        predictions,
        method=selected_method,
        point_calibration_hash=selected_point_hash,
        interval_calibration_profile=selected_interval_profile,
        interval_calibration_sha256=selected_interval_sha256,
        interval_calibration_input_hash=selected_interval_input_hash,
    )
    truths = _truths_by_measurement(
        truth_events,
        windows,
        set_id=test_set,
        eligible_truth_count=queue.eligible_truth_count,
    )
    if not {row.measurement_id for row in queue.exclusions} <= truths.keys():
        raise ValueError("structure queue exclusion measurement IDs are absent from truth cohort")
    lane_and_strata = _measurement_strata(
        windows,
        normalized_predictions,
        observation_rows,
        distance_thresholds,
        age_thresholds,
    )

    matches = tuple(
        _match(
            truths[prediction.measurement_id],
            prediction,
            lane_and_strata[prediction.measurement_id]["lane_id"],
            set_id=test_set,
            run_id=run,
        )
        for prediction in normalized_predictions
    )
    metrics = _fixed_denominator_metrics(matches, normalized_predictions, interval_calibration)
    block_metrics = _block_metrics(
        windows,
        matches,
        normalized_predictions,
        set_id=test_set,
        fps=frame_rate,
        interval_calibration=interval_calibration,
    )
    stratified_metrics = _stratified_metrics(
        lane_and_strata,
        matches,
        normalized_predictions,
        interval_calibration,
    )
    return LockedMethodEvaluation(
        method=selected_method,
        point_calibration_hash=selected_point_hash,
        interval_calibration_profile=selected_interval_profile,
        interval_calibration_sha256=selected_interval_sha256,
        interval_calibration_input_hash=selected_interval_input_hash,
        eligible_truth_count=queue.eligible_truth_count,
        frozen_associated_count=queue.frozen_associated_count,
        structure_eligible_count=queue.structure_eligible_count,
        predictions=normalized_predictions,
        matches=matches,
        metrics=metrics,
        block_metrics=block_metrics,
        stratified_metrics=stratified_metrics,
    )


def cluster_bootstrap_ci(
    matches: Iterable[SpeedGroundTruthMatch],
    queue: StructureEvaluationQueue,
    *,
    set_id: str,
    fps: float = 30.15,
    iterations: int = _BOOTSTRAP_ITERATIONS,
    seed: int = _BOOTSTRAP_SEED,
) -> dict[str, object]:
    return cluster_bootstrap_ci_many(
        ((set_id, matches, queue),),
        fps=fps,
        iterations=iterations,
        seed=seed,
    )


def cluster_bootstrap_ci_many(
    cohorts: Iterable[tuple[str, Iterable[SpeedGroundTruthMatch], StructureEvaluationQueue]],
    *,
    fps: float = 30.15,
    iterations: int = _BOOTSTRAP_ITERATIONS,
    seed: int = _BOOTSTRAP_SEED,
) -> dict[str, object]:
    if type(iterations) is not int or iterations != _BOOTSTRAP_ITERATIONS:
        raise ValueError("cluster bootstrap iterations must be 10000")
    if type(seed) is not int or seed != _BOOTSTRAP_SEED:
        raise ValueError("cluster bootstrap seed must be 0")
    frame_rate = _positive(fps, "fps")
    grouped: dict[str, list[SpeedGroundTruthMatch]] = {}
    seen_sets: set[str] = set()
    seen_windows: set[tuple[object, ...]] = set()
    for set_id, matches, queue in cohorts:
        test_set = _text(set_id, "set_id")
        if test_set in seen_sets:
            raise ValueError("cluster bootstrap set IDs must be unique")
        seen_sets.add(test_set)
        if not isinstance(queue, StructureEvaluationQueue):
            raise TypeError("queue must be a StructureEvaluationQueue")
        windows = _queue_windows(queue)
        rows = _validate_matches(windows, matches, set_id=test_set)
        row_by_id = {row.measurement_id: row for row in rows}
        for window in windows:
            identity = (
                window.clip,
                window.camera_id,
                window.tracker_id,
                window.frame_start,
                window.frame_end,
            )
            if identity in seen_windows:
                raise ValueError("duplicate cluster bootstrap physical window")
            seen_windows.add(identity)
            grouped.setdefault(_block_id(window, test_set, frame_rate), []).append(
                row_by_id[window.measurement_id]
            )
    block_ids = tuple(sorted(grouped))
    summaries = tuple(_bootstrap_summary(grouped[block_id]) for block_id in block_ids)
    if not any(summary[1] for summary in summaries):
        raise ValueError("cluster bootstrap requires at least one successful prediction")

    rng = random.Random(seed)
    mae_values: list[float] = []
    rmse_values: list[float] = []
    bias_values: list[float] = []
    coverage_values: list[float] = []
    for _ in range(iterations):
        selected = tuple(summaries[rng.randrange(len(summaries))] for _ in summaries)
        denominator = sum(summary[0] for summary in selected)
        n = sum(summary[1] for summary in selected)
        coverage_values.append(n / denominator)
        if n:
            absolute_sum = sum(summary[2] for summary in selected)
            square_sum = sum(summary[3] for summary in selected)
            signed_sum = sum(summary[4] for summary in selected)
            mae_values.append(absolute_sum / n)
            rmse_values.append(math.sqrt(square_sum / n))
            bias_values.append(signed_sum / n)

    mae_ci = _ci95(mae_values)
    rmse_ci = _ci95(rmse_values)
    bias_ci = _ci95(bias_values)
    coverage_ci = _ci95(coverage_values)
    return {
        "n": sum(summary[1] for summary in summaries),
        "common_cohort_count": sum(summary[0] for summary in summaries),
        "block_ids": block_ids,
        "cluster_count": len(block_ids),
        "cluster_bootstrap_iterations": iterations,
        "cluster_bootstrap_seed": seed,
        "mae_kmh_ci95": mae_ci,
        "rmse_kmh_ci95": rmse_ci,
        "bias_kmh_ci95": bias_ci,
        "coverage_ci95": coverage_ci,
        "speed_mae_kmh_ci95": mae_ci,
        "speed_rmse_kmh_ci95": rmse_ci,
        "signed_bias_kmh_ci95": bias_ci,
        "fixed_denominator_coverage_ci95": coverage_ci,
    }


def _queue_windows(queue: StructureEvaluationQueue) -> tuple[FrozenAssociationWindow, ...]:
    windows = tuple(sorted(queue.eligible_windows, key=lambda row: row.measurement_id))
    measurement_ids = [window.measurement_id for window in windows]
    if len(set(measurement_ids)) != len(windows):
        raise ValueError("structure queue measurement IDs must be unique")
    if canonical_hash(measurement_ids) != queue.measurement_ids_hash:
        raise ValueError("structure queue measurement_ids_hash differs from eligible windows")
    if (
        type(queue.eligible_truth_count) is not int
        or type(queue.frozen_associated_count) is not int
        or queue.eligible_truth_count < 0
        or queue.frozen_associated_count < 0
        or queue.eligible_truth_count < queue.frozen_associated_count
    ):
        raise ValueError("structure queue waterfall counts are invalid")
    exclusion_ids = [row.measurement_id for row in queue.exclusions]
    if (
        len(set(exclusion_ids)) != len(exclusion_ids)
        or set(measurement_ids) & set(exclusion_ids)
        or len(windows) + len(exclusion_ids) != queue.frozen_associated_count
    ):
        raise ValueError("structure queue eligible/exclusion partition is invalid")
    return windows


def _validate_predictions(
    windows: Sequence[FrozenAssociationWindow],
    predictions: Iterable[LockedPrediction],
    *,
    method: str,
    point_calibration_hash: str | None,
    interval_calibration_profile: str | None,
    interval_calibration_sha256: str | None,
    interval_calibration_input_hash: str | None,
) -> tuple[LockedPrediction, ...]:
    rows = tuple(predictions)
    if any(not isinstance(row, LockedPrediction) for row in rows):
        raise TypeError("predictions must contain LockedPrediction rows")
    expected_ids = {window.measurement_id for window in windows}
    actual_ids = [row.measurement_id for row in rows]
    if len(set(actual_ids)) != len(actual_ids) or not set(actual_ids) <= expected_ids:
        raise ValueError("predictions require exactly one prediction per queue measurement")
    expected_provenance = (
        method,
        point_calibration_hash,
        interval_calibration_profile,
        interval_calibration_sha256,
        interval_calibration_input_hash,
    )
    if any(
        (
            row.method,
            row.point_calibration_hash,
            row.interval_calibration_profile,
            row.interval_calibration_sha256,
            row.interval_calibration_input_hash,
        )
        != expected_provenance
        for row in rows
    ):
        raise ValueError("prediction provenance differs from method evaluation")
    prediction_by_id = {row.measurement_id: row for row in rows}
    for window in windows:
        prediction_by_id.setdefault(
            window.measurement_id,
            LockedPrediction(
                method=method,
                dataset_id=window.dataset_id,
                clip=window.clip,
                camera_id=window.camera_id,
                measurement_id=window.measurement_id,
                frame_start=window.frame_start,
                frame_end=window.frame_end,
                tracker_id=window.tracker_id,
                status="failed",
                reason="missing_prediction",
                lane_id=None,
                raw_speed_kmh=None,
                predicted_speed_kmh=None,
                speed_uncertainty_kmh=None,
                sample_count=0,
                point_calibration_hash=point_calibration_hash,
                interval_calibration_profile=interval_calibration_profile,
                interval_calibration_sha256=interval_calibration_sha256,
                interval_calibration_input_hash=interval_calibration_input_hash,
            ),
        )
    window_by_id = {window.measurement_id: window for window in windows}
    ordered = tuple(prediction_by_id[measurement_id] for measurement_id in sorted(expected_ids))
    for prediction in ordered:
        window = window_by_id[prediction.measurement_id]
        if (
            prediction.dataset_id,
            prediction.clip,
            prediction.camera_id,
            prediction.frame_start,
            prediction.frame_end,
            prediction.tracker_id,
        ) != (
            window.dataset_id,
            window.clip,
            window.camera_id,
            window.frame_start,
            window.frame_end,
            window.tracker_id,
        ):
            raise ValueError("prediction physical-window identity differs from queue")
    return ordered


def _truths_by_measurement(
    truth_events: Iterable[SpeedGroundTruthEvent],
    windows: Sequence[FrozenAssociationWindow],
    *,
    set_id: str,
    eligible_truth_count: int,
) -> dict[str, SpeedGroundTruthEvent]:
    rows = tuple(truth_events)
    if any(not isinstance(truth, SpeedGroundTruthEvent) for truth in rows):
        raise TypeError("truth_events must contain SpeedGroundTruthEvent rows")
    if len(rows) != eligible_truth_count:
        raise ValueError("eligible truth count differs from the fixed waterfall")
    if any(truth.eligible_group != set_id for truth in rows):
        raise ValueError("truth eligible_group differs from set_id")
    measurement_ids = [truth.measurement_id for truth in rows]
    if len(set(measurement_ids)) != len(measurement_ids):
        raise ValueError("eligible truth measurement IDs must be unique")
    physical_identities = [
        (
            truth.dataset_id,
            truth.clip,
            truth.camera_id,
            truth.frame_start,
            truth.frame_end,
        )
        for truth in rows
    ]
    if any(truth.frame_start is None or truth.frame_end is None for truth in rows):
        raise ValueError("eligible truth events require physical frame bounds")
    if len(set(physical_identities)) != len(physical_identities):
        raise ValueError("eligible truth physical windows must be unique")

    expected = {window.measurement_id for window in windows}
    truths = {truth.measurement_id: truth for truth in rows}
    if not expected <= truths.keys():
        raise ValueError("truth events require exactly one row per queue measurement")
    for window in windows:
        truth = truths[window.measurement_id]
        if (
            truth.dataset_id,
            truth.clip,
            truth.camera_id,
            truth.frame_start,
            truth.frame_end,
        ) != (
            window.dataset_id,
            window.clip,
            window.camera_id,
            window.frame_start,
            window.frame_end,
        ):
            raise ValueError("truth physical-window identity differs from queue")
    return truths


def _measurement_strata(
    windows: Sequence[FrozenAssociationWindow],
    predictions: Sequence[LockedPrediction],
    observations: Sequence[MetricObservationV2],
    distance_thresholds: tuple[float, float],
    age_thresholds: tuple[float, float],
) -> dict[str, dict[str, str]]:
    first_frame_by_tracker: dict[int, int] = {}
    for row in observations:
        first_frame_by_tracker[row.tracker_id] = min(
            row.frame_index,
            first_frame_by_tracker.get(row.tracker_id, row.frame_index),
        )
    prediction_by_id = {row.measurement_id: row for row in predictions}
    result: dict[str, dict[str, str]] = {}
    for window in windows:
        rows = _rows_for_window(observations, window)
        if not rows:
            raise ValueError(f"queue measurement {window.measurement_id} has no V2 observations")
        lane_ids = {row.lane_id for row in rows}
        if len(lane_ids) != 1 or None in lane_ids:
            raise ValueError("queue measurement requires one non-null V2 lane")
        lane_id = next(iter(lane_ids))
        assert lane_id is not None
        prediction_lane = prediction_by_id[window.measurement_id].lane_id
        if prediction_lane is not None and prediction_lane != lane_id:
            raise ValueError("prediction lane differs from V2 observations")
        result[window.measurement_id] = {
            "lane_id": lane_id,
            "distance": _band(
                statistics.median(row.world_point_m[1] for row in rows),
                distance_thresholds,
                ("low_y", "mid_y", "high_y"),
            ),
            "track_age": _band(
                window.frame_start - first_frame_by_tracker[window.tracker_id],
                age_thresholds,
                ("new", "established", "mature"),
            ),
        }
    return result


def _rows_for_window(
    observations: Sequence[MetricObservationV2],
    window: FrozenAssociationWindow,
) -> tuple[MetricObservationV2, ...]:
    return tuple(
        row
        for row in observations
        if row.tracker_id == window.tracker_id
        and row.component_id == window.component_id
        and window.frame_start <= row.frame_index <= window.frame_end
    )


def _match(
    truth: SpeedGroundTruthEvent,
    prediction: LockedPrediction,
    lane_id: str,
    *,
    set_id: str,
    run_id: str,
) -> SpeedGroundTruthMatch:
    success = prediction.status == "success"
    return SpeedGroundTruthMatch(
        run_id=run_id,
        status=MatchStatus.MATCHED if success else MatchStatus.UNMATCHED_TRUTH,
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_line=truth.measurement_line,
        measurement_id=truth.measurement_id,
        tracker_id=prediction.tracker_id,
        gt_speed_kmh=truth.gt_speed_kmh,
        predicted_speed_kmh=prediction.predicted_speed_kmh if success else None,
        class_name=truth.class_name,
        lane_id=lane_id,
        speed_uncertainty_kmh=prediction.speed_uncertainty_kmh if success else None,
        exclusion_reason=prediction.reason,
        eligible_group=set_id,
    )


def _fixed_denominator_metrics(
    matches: Sequence[SpeedGroundTruthMatch],
    predictions: Sequence[LockedPrediction],
    interval_calibration: IntervalCalibration | None,
) -> dict[str, object]:
    metrics = build_match_metrics(matches, interval_calibration=interval_calibration)
    if interval_calibration is None:
        for field_name in (
            "p50_interval_coverage",
            "p90_interval_coverage",
            "mean_interval_width_kmh",
        ):
            metrics.pop(field_name, None)
    metrics.update(
        {
            contract_name: metrics.get(source_name)
            for contract_name, source_name in _POINT_METRIC_ALIASES.items()
        }
    )
    denominator = len(predictions)
    success_count = sum(row.status == "success" for row in predictions)
    rejected_count = sum(row.status == "rejected" for row in predictions)
    failed_count = sum(row.status == "failed" for row in predictions)
    rmse = metrics.get("speed_rmse_kmh")
    mean_uncertainty = metrics.get("mean_predicted_uncertainty_kmh")
    uncertainty_to_rmse = (
        float(mean_uncertainty) / max(float(rmse), 1e-9)
        if isinstance(mean_uncertainty, int | float) and isinstance(rmse, int | float)
        else None
    )
    metrics.update(
        {
            "n": success_count,
            "common_cohort_count": denominator,
            "prediction_success_count": success_count,
            "prediction_rejected_count": rejected_count,
            "prediction_failed_count": failed_count,
            "prediction_rejection_reason_counts": dict(
                sorted(
                    Counter(row.reason for row in predictions if row.status == "rejected").items()
                )
            ),
            "prediction_failure_reason_counts": dict(
                sorted(Counter(row.reason for row in predictions if row.status == "failed").items())
            ),
            "fixed_denominator_coverage": success_count / denominator if denominator else None,
            "fixed_denominator_rejection_rate": rejected_count / denominator
            if denominator
            else None,
            "fixed_denominator_failure_rate": failed_count / denominator if denominator else None,
        }
    )
    if interval_calibration is not None:
        metrics.update(
            {
                "p50_coverage": metrics.get("p50_interval_coverage"),
                "p90_coverage": metrics.get("p90_interval_coverage"),
                "mean_interval_width_kmh": metrics.get("mean_interval_width_kmh"),
                "uncertainty_to_rmse_ratio": uncertainty_to_rmse,
            }
        )
    return metrics


def _block_metrics(
    windows: Sequence[FrozenAssociationWindow],
    matches: Sequence[SpeedGroundTruthMatch],
    predictions: Sequence[LockedPrediction],
    *,
    set_id: str,
    fps: float,
    interval_calibration: IntervalCalibration | None,
) -> dict[str, object]:
    grouped: dict[str, set[str]] = {}
    for window in windows:
        grouped.setdefault(_block_id(window, set_id, fps), set()).add(window.measurement_id)
    blocks = {
        block_id: _metrics_for_ids(ids, matches, predictions, interval_calibration)
        for block_id, ids in sorted(grouped.items())
    }
    macro_fields = (
        "mae_kmh",
        "rmse_kmh",
        "median_absolute_error_kmh",
        "p95_absolute_error_kmh",
        "within_3_kmh",
        "within_5_kmh",
        "within_10_kmh",
        "speed_mae_kmh",
        "speed_rmse_kmh",
        "speed_median_ae_kmh",
        "speed_p95_ae_kmh",
        "signed_bias_kmh",
        "fixed_denominator_coverage",
        "fixed_denominator_rejection_rate",
        "fixed_denominator_failure_rate",
        "p50_interval_coverage",
        "p90_interval_coverage",
        "p50_coverage",
        "p90_coverage",
        "mean_interval_width_kmh",
        "uncertainty_to_rmse_ratio",
    )
    block_macro = {
        field: statistics.fmean(
            float(cast(int | float, block[field]))
            for block in blocks.values()
            if block.get(field) is not None
        )
        for field in macro_fields
        if any(block.get(field) is not None for block in blocks.values())
    }
    return {"blocks": blocks, "block_macro": block_macro, "block_count": len(blocks)}


def _stratified_metrics(
    strata: Mapping[str, Mapping[str, str]],
    matches: Sequence[SpeedGroundTruthMatch],
    predictions: Sequence[LockedPrediction],
    interval_calibration: IntervalCalibration | None,
) -> dict[str, object]:
    result: dict[str, object] = {}
    for dimension in ("lane_id", "distance", "track_age"):
        grouped: dict[str, set[str]] = {}
        for measurement_id, values in strata.items():
            grouped.setdefault(values[dimension], set()).add(measurement_id)
        groups = {
            group: _metrics_for_ids(ids, matches, predictions, interval_calibration)
            for group, ids in sorted(grouped.items())
        }
        if sum(len(ids) for ids in grouped.values()) != len(predictions):
            raise ValueError(f"{dimension} strata changed the fixed denominator")
        result[dimension] = groups
    return result


def _metrics_for_ids(
    measurement_ids: set[str],
    matches: Sequence[SpeedGroundTruthMatch],
    predictions: Sequence[LockedPrediction],
    interval_calibration: IntervalCalibration | None,
) -> dict[str, object]:
    return _fixed_denominator_metrics(
        [row for row in matches if row.measurement_id in measurement_ids],
        [row for row in predictions if row.measurement_id in measurement_ids],
        interval_calibration,
    )


def _validate_matches(
    windows: Sequence[FrozenAssociationWindow],
    matches: Iterable[SpeedGroundTruthMatch],
    *,
    set_id: str,
) -> tuple[SpeedGroundTruthMatch, ...]:
    rows = tuple(matches)
    if any(not isinstance(row, SpeedGroundTruthMatch) for row in rows):
        raise TypeError("matches must contain SpeedGroundTruthMatch rows")
    expected_ids = tuple(window.measurement_id for window in windows)
    actual_ids = tuple(sorted(row.measurement_id for row in rows if row.measurement_id is not None))
    if (
        len(actual_ids) != len(rows)
        or actual_ids != expected_ids
        or len(set(actual_ids)) != len(actual_ids)
    ):
        raise ValueError("matches require exactly one result per queue measurement")
    row_by_id = {row.measurement_id: row for row in rows}
    for window in windows:
        row = row_by_id[window.measurement_id]
        if row.eligible_group != set_id:
            raise ValueError("match eligible_group differs from set_id")
        if (
            row.clip,
            row.camera_id,
            row.tracker_id,
        ) != (
            window.clip,
            window.camera_id,
            window.tracker_id,
        ) or any(
            frame is not None and not window.frame_start <= frame <= window.frame_end
            for frame in (row.truth_frame_index, row.predicted_frame_index)
        ):
            raise ValueError("match physical identity differs from queue")
    return rows


def _bootstrap_summary(
    matches: Sequence[SpeedGroundTruthMatch],
) -> tuple[int, int, float, float, float]:
    errors = tuple(
        float(row.predicted_speed_kmh) - float(row.gt_speed_kmh)
        for row in matches
        if row.status is MatchStatus.MATCHED
        and row.predicted_speed_kmh is not None
        and row.gt_speed_kmh is not None
    )
    return (
        len(matches),
        len(errors),
        sum(abs(value) for value in errors),
        sum(value * value for value in errors),
        sum(errors),
    )


def _block_id(window: FrozenAssociationWindow, set_id: str, fps: float) -> str:
    midpoint_s = (window.frame_start + window.frame_end) / (2.0 * fps)
    start_s = math.floor(midpoint_s / 60.0) * 60
    return (
        f"{set_id}:{window.dataset_id}:{window.clip}:{window.camera_id}:"
        f"{start_s:06d}-{start_s + 60:06d}"
    )


def _ci95(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("bootstrap confidence interval has no finite samples")
    ordered = sorted(values)
    return (_quantile(ordered, 0.025), _quantile(ordered, 0.975))


def _quantile(ordered: Sequence[float], quantile: float) -> float:
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _thresholds(value: tuple[float, float], label: str) -> tuple[float, float]:
    result = (_finite(value[0], label), _finite(value[1], label))
    if result[0] > result[1]:
        raise ValueError(f"{label} must be ordered")
    return result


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


def _freeze_mapping(value: Mapping[str, object], label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{label} must be a string-keyed mapping")
    return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})


def _freeze_json(value: object) -> object:
    if isinstance(value, Mapping):
        return _freeze_mapping(value, "nested metric value")
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value.strip()


def _evaluation_provenance(
    method: object,
    point_calibration_hash: object,
    interval_calibration: object,
    interval_calibration_profile: object,
    interval_calibration_sha256: object,
    interval_calibration_input_hash: object,
) -> tuple[str, str | None, str | None, str | None, str | None]:
    selected_method = _locked_method(method)
    if selected_method == "baseline_regression":
        if interval_calibration is not None:
            raise ValueError("baseline_regression forbids interval calibration")
    elif interval_calibration is None:
        raise ValueError("interval_ols requires frozen IntervalCalibration")
    elif not isinstance(interval_calibration, IntervalCalibration):
        raise TypeError("interval_calibration must be an IntervalCalibration")
    return _prediction_provenance(
        selected_method,
        point_calibration_hash,
        interval_calibration_profile,
        interval_calibration_sha256,
        interval_calibration_input_hash,
    )


def _prediction_provenance(
    method: object,
    point_calibration_hash: object,
    interval_calibration_profile: object,
    interval_calibration_sha256: object,
    interval_calibration_input_hash: object,
) -> tuple[str, str | None, str | None, str | None, str | None]:
    selected_method = _locked_method(method)
    if selected_method == "baseline_regression":
        if any(
            value is not None
            for value in (
                interval_calibration_profile,
                interval_calibration_sha256,
                interval_calibration_input_hash,
            )
        ):
            raise ValueError("baseline_regression forbids interval calibration provenance")
        return (
            selected_method,
            _sha256(point_calibration_hash, "point_calibration_hash"),
            None,
            None,
            None,
        )
    if point_calibration_hash is not None:
        raise ValueError("interval_ols forbids point_calibration_hash")
    if interval_calibration_profile != "interval_ols":
        raise ValueError("interval calibration profile must be interval_ols")
    return (
        selected_method,
        None,
        "interval_ols",
        _sha256(interval_calibration_sha256, "interval_calibration_sha256"),
        _sha256(interval_calibration_input_hash, "interval_calibration_input_hash"),
    )


def _locked_method(value: object) -> str:
    if not isinstance(value, str) or value not in _LOCKED_METHODS:
        raise ValueError(f"unknown locked method: {value}")
    return value


def _sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return value


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _positive(value: object, label: str) -> float:
    result = _finite(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be positive")
    return result


def _non_negative(value: object, label: str) -> float:
    result = _finite(value, label)
    if result < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return result
