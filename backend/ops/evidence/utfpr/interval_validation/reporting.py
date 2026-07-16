from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import statistics
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from domain.speed.evidence import (
    GroundTruthAssociation,
    MatchStatus,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
    build_match_metrics,
)
from domain.speed.interval_calibration import (
    IntervalCalibrationSample,
    build_set03_calibration_blocks,
    fit_interval_calibration_for_profile,
)
from domain.speed.interval_estimation import (
    IntervalSpeedMethod,
    IntervalSpeedMethodConfig,
    MetricObservationV2,
    estimate_interval_speed,
)

from ops.evidence.core import canonical_hash, sha256_file
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
    build_structure_evaluation_queue,
    freeze_association_windows,
)
from ops.evidence.utfpr.tuning_run.artifact_io import json_bytes, load_json_mapping

__all__ = [
    "IntervalPrediction",
    "Set03PointEvaluation",
    "compare_set03_point_metrics",
    "evaluate_set03_inputs",
    "fail_attempt_marker",
    "fit_set03_interval_calibration",
    "predict_interval_ols",
    "publish_set03_result",
]


@dataclass(frozen=True)
class IntervalPrediction:
    candidate_id: str
    dataset_id: str
    clip: str
    camera_id: str
    measurement_id: str
    frame_start: int
    frame_end: int
    tracker_id: int
    component_id: int
    status: str
    reason: str | None
    lane_id: str | None
    raw_speed_kmh: float | None
    predicted_speed_kmh: float | None
    raw_speed_uncertainty_kmh: float | None
    speed_uncertainty_kmh: float | None
    sample_count: int

    def to_mapping(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "dataset_id": self.dataset_id,
            "clip": self.clip,
            "camera_id": self.camera_id,
            "measurement_id": self.measurement_id,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "tracker_id": self.tracker_id,
            "component_id": self.component_id,
            "status": self.status,
            "reason": self.reason,
            "lane_id": self.lane_id,
            "raw_speed_kmh": self.raw_speed_kmh,
            "predicted_speed_kmh": self.predicted_speed_kmh,
            "raw_speed_uncertainty_kmh": self.raw_speed_uncertainty_kmh,
            "speed_uncertainty_kmh": self.speed_uncertainty_kmh,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class Set03PointEvaluation:
    queue: StructureEvaluationQueue
    predictions: tuple[IntervalPrediction, ...]
    matches: tuple[SpeedGroundTruthMatch, ...]
    metrics: dict[str, object]
    block_metrics: dict[str, object]
    stratified_metrics: dict[str, object]


def evaluate_set03_inputs(
    truth_events: Iterable[SpeedGroundTruthEvent],
    associations: Iterable[GroundTruthAssociation],
    observations: Iterable[MetricObservationV2],
    *,
    lane_affines: Mapping[str, tuple[float, float]],
    run_id: str,
    expected_eligible_truth_count: int,
    expected_associated_count: int,
    expected_structure_count: int,
    expected_measurement_ids_hash: str,
    fps: float = 30.15,
    distance_thresholds_m: tuple[float, float] = (8.424386653777736, 8.823666832684635),
    track_age_thresholds_source_frames: tuple[float, float] = (0.0, 4.0),
) -> Set03PointEvaluation:
    truths = tuple(truth_events)
    association_rows = tuple(associations)
    observation_rows = tuple(observations)
    frozen = freeze_association_windows(truths, association_rows)
    queue = build_structure_evaluation_queue(frozen, observation_rows)
    if (
        queue.eligible_truth_count != expected_eligible_truth_count
        or queue.frozen_associated_count != expected_associated_count
        or queue.structure_eligible_count != expected_structure_count
        or queue.measurement_ids_hash != expected_measurement_ids_hash
    ):
        raise ValueError("Set03 structure differs from the frozen cohort")
    predictions = predict_interval_ols(queue, observation_rows, lane_affines=lane_affines)
    queue_ids = tuple(window.measurement_id for window in queue.eligible_windows)
    if tuple(prediction.measurement_id for prediction in predictions) != tuple(
        sorted(queue_ids)
    ) or len({prediction.measurement_id for prediction in predictions}) != len(queue_ids):
        raise ValueError("Set03 predictions differ from the fixed structure cohort")
    truth_by_id = {truth.measurement_id: truth for truth in truths}
    if len(truth_by_id) != len(truths):
        raise ValueError("Set03 truth measurement IDs must be unique")
    run = _text(run_id, "run_id")
    matches: list[SpeedGroundTruthMatch] = []
    for prediction in predictions:
        truth = truth_by_id[prediction.measurement_id]
        success = prediction.status == "success"
        matches.append(
            SpeedGroundTruthMatch(
                run_id=run,
                status=MatchStatus.MATCHED if success else MatchStatus.UNMATCHED_TRUTH,
                clip=truth.clip,
                camera_id=truth.camera_id,
                measurement_line=truth.measurement_line,
                measurement_id=truth.measurement_id,
                tracker_id=prediction.tracker_id,
                gt_speed_kmh=truth.gt_speed_kmh,
                predicted_speed_kmh=prediction.predicted_speed_kmh if success else None,
                class_name=truth.class_name,
                lane_id=prediction.lane_id,
                speed_uncertainty_kmh=prediction.speed_uncertainty_kmh if success else None,
                exclusion_reason=prediction.reason,
                eligible_group=truth.eligible_group,
            )
        )
    metrics = _fixed_denominator_metrics(matches, predictions)
    block_metrics = _block_metrics(queue, matches, predictions, fps)
    stratified_metrics = _stratified_metrics(
        queue,
        observation_rows,
        matches,
        predictions,
        distance_thresholds_m,
        track_age_thresholds_source_frames,
    )
    return Set03PointEvaluation(
        queue=queue,
        predictions=predictions,
        matches=tuple(matches),
        metrics=metrics,
        block_metrics=block_metrics,
        stratified_metrics=stratified_metrics,
    )


def fit_set03_interval_calibration(
    evaluation: Set03PointEvaluation,
    *,
    fps: float = 30.15,
    cluster_bootstrap_iterations: int = 10_000,
    cluster_bootstrap_seed: int = 0,
) -> dict[str, object]:
    matches = evaluation.matches
    queue = evaluation.queue
    frame_rate = _finite(fps, "fps")
    windows = {window.measurement_id: window for window in queue.eligible_windows}
    samples: list[IntervalCalibrationSample] = []
    input_rows: list[dict[str, object]] = []
    for match in matches:
        if (
            match.status is not MatchStatus.MATCHED
            or match.measurement_id is None
            or match.gt_speed_kmh is None
            or match.predicted_speed_kmh is None
            or match.speed_uncertainty_kmh is None
            or match.speed_uncertainty_kmh <= 0.0
        ):
            continue
        window = windows[match.measurement_id]
        timestamp_s = (window.frame_start + window.frame_end) / (2.0 * frame_rate)
        samples.append(
            IntervalCalibrationSample(
                profile="interval_ols",
                timestamp_s=timestamp_s,
                gt_speed_kmh=match.gt_speed_kmh,
                predicted_speed_kmh=match.predicted_speed_kmh,
                speed_uncertainty_kmh=match.speed_uncertainty_kmh,
            )
        )
        input_rows.append(
            {
                "measurement_id": match.measurement_id,
                "timestamp_s": timestamp_s,
                "gt_speed_kmh": match.gt_speed_kmh,
                "predicted_speed_kmh": match.predicted_speed_kmh,
                "speed_uncertainty_kmh": match.speed_uncertainty_kmh,
            }
        )
    input_rows.sort(key=lambda row: str(row["measurement_id"]))
    blocks = build_set03_calibration_blocks(samples)
    fit = fit_interval_calibration_for_profile(
        blocks,
        profile="interval_ols",
        cluster_bootstrap_iterations=cluster_bootstrap_iterations,
        cluster_bootstrap_seed=cluster_bootstrap_seed,
    )
    calibrated_metrics = build_match_metrics(matches, interval_calibration=fit.calibration)
    return {
        **asdict(fit),
        "calibration_input_hash": canonical_hash(input_rows),
        "block_sample_counts": {
            block.block_id: len(block.normalized_absolute_residuals) for block in blocks
        },
        "same_split_calibration": True,
        "diagnostic_only": True,
        "for_locked_test_application": True,
        "same_split_coverage": {
            "p50": calibrated_metrics.get("p50_interval_coverage"),
            "p90": calibrated_metrics.get("p90_interval_coverage"),
            "mean_interval_width_kmh": calibrated_metrics.get("mean_interval_width_kmh"),
        },
    }


def compare_set03_point_metrics(
    candidate_metrics: Mapping[str, object],
    baseline_metrics: Mapping[str, object],
    *,
    candidate_measurement_ids_hash: str,
    baseline_measurement_ids_hash: str,
) -> dict[str, object]:
    summaries: list[dict[str, int | float]] = []
    for label, metrics in (
        ("candidate", candidate_metrics),
        ("historical baseline", baseline_metrics),
    ):
        denominator = metrics.get("common_cohort_count")
        if type(denominator) is not int or denominator <= 0:
            raise ValueError(f"{label} denominator must be a positive integer")
        mae = _finite(metrics.get("speed_mae_kmh"), f"{label} MAE")
        rmse = _finite(metrics.get("speed_rmse_kmh"), f"{label} RMSE")
        coverage = _finite(
            metrics.get("fixed_denominator_coverage"),
            f"{label} coverage",
        )
        if mae < 0.0 or rmse < 0.0 or not 0.0 <= coverage <= 1.0:
            raise ValueError(f"{label} point metrics are outside their valid ranges")
        summaries.append(
            {
                "common_cohort_count": denominator,
                "speed_mae_kmh": mae,
                "speed_rmse_kmh": rmse,
                "fixed_denominator_coverage": coverage,
            }
        )
    candidate, baseline = summaries
    if candidate["common_cohort_count"] != baseline["common_cohort_count"]:
        raise ValueError("candidate and historical baseline denominators differ")
    candidate_hash = _sha256(
        candidate_measurement_ids_hash,
        "candidate_measurement_ids_hash",
    )
    baseline_hash = _sha256(
        baseline_measurement_ids_hash,
        "baseline_measurement_ids_hash",
    )
    if candidate_hash != baseline_hash:
        raise ValueError("candidate and historical baseline measurement ID hashes differ")
    deltas = {
        field: candidate[field] - baseline[field]
        for field in (
            "speed_mae_kmh",
            "speed_rmse_kmh",
            "fixed_denominator_coverage",
        )
    }
    requirements = {
        "mae_strictly_lower": candidate["speed_mae_kmh"] < baseline["speed_mae_kmh"],
        "rmse_strictly_lower": candidate["speed_rmse_kmh"] < baseline["speed_rmse_kmh"],
        "coverage_not_lower": candidate["fixed_denominator_coverage"]
        >= baseline["fixed_denominator_coverage"],
    }
    return {
        "common_cohort_count": candidate["common_cohort_count"],
        "measurement_ids_hash": candidate_hash,
        "candidate_metrics": candidate,
        "historical_baseline_metrics": baseline,
        "deltas": deltas,
        "advance_requirements": requirements,
        "advanced": all(requirements.values()),
    }


def publish_set03_result(
    output_path: Path,
    marker_path: Path,
    *,
    manifest_base: Mapping[str, object],
    evaluation: Set03PointEvaluation,
    interval_calibration: Mapping[str, object],
    comparison: Mapping[str, object],
) -> Path:
    output = Path(output_path)
    marker = Path(marker_path)
    attempt = load_json_mapping(marker.read_bytes(), "attempt marker")
    if attempt.get("status") != "started":
        raise ValueError("attempt marker must be in started state")
    expected_identity = {
        "run_id": manifest_base.get("run_id"),
        "candidate_config_hash": manifest_base.get("candidate_config_sha256"),
        "git_commit": manifest_base.get("git_commit"),
        "dependency_lock_hash": manifest_base.get("dependency_lock_hash"),
    }
    if any(attempt.get(key) != value for key, value in expected_identity.items()):
        raise ValueError("attempt marker identity differs from the result manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        structure_queue = _structure_queue_mapping(evaluation.queue)
        payloads = {
            "block_metrics.json": json_bytes(evaluation.block_metrics),
            "comparison.json": json_bytes(comparison),
            "interval_calibration.json": json_bytes(interval_calibration),
            "match_results.jsonl": _jsonl_bytes(asdict(match) for match in evaluation.matches),
            "metrics.json": json_bytes(evaluation.metrics),
            "predictions.jsonl": _jsonl_bytes(
                prediction.to_mapping() for prediction in evaluation.predictions
            ),
            "stratified_metrics.json": json_bytes(evaluation.stratified_metrics),
            "structure_queue.json": json_bytes(structure_queue),
        }
        for name, content in payloads.items():
            _write_durable(temporary / name, content)
        output_hashes = {name: sha256_file(temporary / name) for name in sorted(payloads)}
        manifest = {
            **dict(manifest_base),
            "structure_queue_hash": canonical_hash(structure_queue),
            "output_file_hashes": output_hashes,
            "result_contract_hash": canonical_hash(
                {
                    "run_id": manifest_base.get("run_id"),
                    "candidate_config_sha256": manifest_base.get("candidate_config_sha256"),
                    "measurement_ids_hash": evaluation.queue.measurement_ids_hash,
                    "structure_queue_hash": canonical_hash(structure_queue),
                    "output_file_hashes": output_hashes,
                }
            ),
        }
        manifest_bytes = json_bytes(manifest)
        _write_durable(temporary / "manifest.json", manifest_bytes)
        rename_directory_noreplace(temporary, output)
        _fsync_directory(output.parent)
        _complete_attempt_marker(
            marker,
            attempt,
            hashlib.sha256(manifest_bytes).hexdigest(),
        )
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return output


def _structure_queue_mapping(queue: StructureEvaluationQueue) -> dict[str, object]:
    return {
        "eligible_truth_count": queue.eligible_truth_count,
        "frozen_associated_count": queue.frozen_associated_count,
        "structure_eligible_count": queue.structure_eligible_count,
        "eligible_windows": [asdict(window) for window in queue.eligible_windows],
        "exclusions": [asdict(exclusion) for exclusion in queue.exclusions],
        "exclusion_counts": queue.exclusion_counts,
        "measurement_ids_hash": queue.measurement_ids_hash,
        "fixed_conditions": dict(queue.fixed_conditions),
    }


def _jsonl_bytes(rows: Iterable[Mapping[str, object]]) -> bytes:
    return b"".join(
        (
            json.dumps(dict(row), sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
        ).encode("utf-8")
        for row in rows
    )


def _write_durable(path: Path, content: bytes) -> None:
    with path.open("xb") as destination:
        destination.write(content)
        destination.flush()
        os.fsync(destination.fileno())


def _complete_attempt_marker(
    marker: Path,
    attempt: Mapping[str, object],
    manifest_sha256: str,
) -> None:
    payload = json_bytes(
        {
            **dict(attempt),
            "status": "completed",
            "manifest_sha256": _sha256(manifest_sha256, "manifest_sha256"),
        }
    )
    _replace_attempt_marker(marker, payload)


def fail_attempt_marker(
    marker_path: Path,
    error: Exception,
    *,
    phase: str,
) -> None:
    marker = Path(marker_path)
    attempt = load_json_mapping(marker.read_bytes(), "attempt marker")
    if attempt.get("status") != "started":
        raise ValueError("attempt marker must be in started state")
    message = str(error) or type(error).__name__
    payload = json_bytes(
        {
            **dict(attempt),
            "status": "failed",
            "failed_at": datetime.now(UTC).isoformat(),
            "phase": _text(phase, "failure phase"),
            "failure_type": type(error).__name__,
            "failure_message": message,
        }
    )
    _replace_attempt_marker(marker, payload)


def _replace_attempt_marker(marker: Path, payload: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{marker.name}.",
        dir=marker.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, marker)
        _fsync_directory(marker.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fixed_denominator_metrics(
    matches: Sequence[SpeedGroundTruthMatch],
    predictions: Sequence[IntervalPrediction],
) -> dict[str, object]:
    denominator = len(predictions)
    success_count = sum(prediction.status == "success" for prediction in predictions)
    rejected_count = sum(prediction.status == "rejected" for prediction in predictions)
    failed_count = sum(prediction.status == "failed" for prediction in predictions)
    metrics = build_match_metrics(matches)
    metrics.update(
        {
            "common_cohort_count": denominator,
            "prediction_success_count": success_count,
            "prediction_rejected_count": rejected_count,
            "prediction_failed_count": failed_count,
            "fixed_denominator_coverage": success_count / denominator,
            "fixed_denominator_rejection_rate": rejected_count / denominator,
            "fixed_denominator_failure_rate": failed_count / denominator,
        }
    )
    return metrics


def _block_metrics(
    queue: StructureEvaluationQueue,
    matches: Sequence[SpeedGroundTruthMatch],
    predictions: Sequence[IntervalPrediction],
    fps: float,
) -> dict[str, object]:
    frame_rate = _finite(fps, "fps")
    if frame_rate <= 0.0:
        raise ValueError("fps must be positive")
    grouped: dict[str, set[str]] = {}
    for window in queue.eligible_windows:
        midpoint_s = (window.frame_start + window.frame_end) / (2.0 * frame_rate)
        start_s = math.floor(midpoint_s / 60.0) * 60
        grouped.setdefault(f"Set03:{start_s:06d}-{start_s + 60:06d}", set()).add(
            window.measurement_id
        )
    blocks = {
        block_id: _metrics_for_ids(ids, matches, predictions)
        for block_id, ids in sorted(grouped.items())
    }
    macro_fields = (
        "speed_mae_kmh",
        "speed_rmse_kmh",
        "speed_median_ae_kmh",
        "speed_p95_ae_kmh",
        "signed_bias_kmh",
        "fixed_denominator_coverage",
        "fixed_denominator_rejection_rate",
        "fixed_denominator_failure_rate",
    )
    block_macro = {
        field: statistics.fmean(
            _finite(block[field], field)
            for block in blocks.values()
            if block.get(field) is not None
        )
        for field in macro_fields
        if any(block.get(field) is not None for block in blocks.values())
    }
    return {"blocks": blocks, "block_macro": block_macro, "block_count": len(blocks)}


def _stratified_metrics(
    queue: StructureEvaluationQueue,
    observations: Sequence[MetricObservationV2],
    matches: Sequence[SpeedGroundTruthMatch],
    predictions: Sequence[IntervalPrediction],
    distance_thresholds_m: tuple[float, float],
    track_age_thresholds_source_frames: tuple[float, float],
) -> dict[str, object]:
    distance_thresholds = _ordered_thresholds(distance_thresholds_m, "distance thresholds")
    age_thresholds = _ordered_thresholds(
        track_age_thresholds_source_frames,
        "track age thresholds",
    )
    first_frame_by_tracker: dict[int, int] = {}
    for row in observations:
        first_frame_by_tracker[row.tracker_id] = min(
            row.frame_index,
            first_frame_by_tracker.get(row.tracker_id, row.frame_index),
        )
    prediction_by_id = {row.measurement_id: row for row in predictions}
    strata: dict[str, dict[str, str]] = {}
    for window in queue.eligible_windows:
        rows = [
            row
            for row in observations
            if row.tracker_id == window.tracker_id
            and row.component_id == window.component_id
            and window.frame_start <= row.frame_index <= window.frame_end
        ]
        prediction = prediction_by_id[window.measurement_id]
        strata[window.measurement_id] = {
            "lane_id": prediction.lane_id or "unknown",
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
    result: dict[str, object] = {}
    for dimension in ("lane_id", "distance", "track_age"):
        grouped: dict[str, set[str]] = {}
        for measurement_id, values in strata.items():
            grouped.setdefault(values[dimension], set()).add(measurement_id)
        groups = {
            name: _metrics_for_ids(ids, matches, predictions)
            for name, ids in sorted(grouped.items())
        }
        if sum(cast(int, group["common_cohort_count"]) for group in groups.values()) != len(
            predictions
        ):
            raise ValueError(f"Set03 {dimension} strata changed the fixed denominator")
        result[dimension] = groups
    return result


def _metrics_for_ids(
    measurement_ids: set[str],
    matches: Sequence[SpeedGroundTruthMatch],
    predictions: Sequence[IntervalPrediction],
) -> dict[str, object]:
    return _fixed_denominator_metrics(
        [row for row in matches if row.measurement_id in measurement_ids],
        [row for row in predictions if row.measurement_id in measurement_ids],
    )


def _ordered_thresholds(value: tuple[float, float], label: str) -> tuple[float, float]:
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


def predict_interval_ols(
    queue: StructureEvaluationQueue,
    observations: Iterable[MetricObservationV2],
    *,
    lane_affines: Mapping[str, tuple[float, float]],
) -> tuple[IntervalPrediction, ...]:
    if not isinstance(queue, StructureEvaluationQueue):
        raise TypeError("queue must be a StructureEvaluationQueue")
    rows = tuple(observations)
    if any(not isinstance(row, MetricObservationV2) for row in rows):
        raise TypeError("observations must contain MetricObservationV2 values")
    windows = tuple(sorted(queue.eligible_windows, key=lambda row: row.measurement_id))
    if len({window.measurement_id for window in windows}) != len(windows):
        raise ValueError("structure queue measurement IDs must be unique")
    affines = {
        _text(lane_id, "lane affine ID"): (
            _finite(affine[0], f"lane {lane_id} affine slope"),
            _finite(affine[1], f"lane {lane_id} affine offset"),
        )
        for lane_id, affine in lane_affines.items()
    }
    config = IntervalSpeedMethodConfig(
        method=IntervalSpeedMethod.OLS,
        longitudinal_axis=(0.0, 1.0),
        min_samples=int(queue.fixed_conditions["min_samples"]),
        min_span_s=float(queue.fixed_conditions["min_span_s"]),
        min_frame_coverage=float(queue.fixed_conditions["min_frame_coverage"]),
        max_frame_gap=int(queue.fixed_conditions["max_source_frame_gap"]),
        lane_speed_scales=(),
    )
    predictions: list[IntervalPrediction] = []
    for window in windows:
        window_rows = tuple(
            row
            for row in rows
            if row.tracker_id == window.tracker_id
            and row.component_id == window.component_id
            and window.frame_start <= row.frame_index <= window.frame_end
        )
        lane_ids = {row.lane_id for row in window_rows}
        lane_id: str | None = None
        if not lane_ids or lane_ids == {None}:
            predictions.append(_excluded_prediction(window, "rejected", "unknown_lane", None))
            continue
        if None in lane_ids or len(lane_ids) != 1:
            predictions.append(_excluded_prediction(window, "rejected", "mixed_lane", None))
            continue
        lane_id = next(iter(lane_ids))
        assert lane_id is not None
        if lane_id not in affines:
            predictions.append(_excluded_prediction(window, "rejected", "unfrozen_lane", lane_id))
            continue
        estimate = estimate_interval_speed(
            window_rows,
            frame_start=window.frame_start,
            frame_end=window.frame_end,
            tracker_ids=(window.tracker_id,),
            component_id=window.component_id,
            config=config,
        )
        if estimate.predicted_speed_kmh is None:
            reason = (
                estimate.exclusion_reason.value
                if estimate.exclusion_reason is not None
                else "interval_estimation_failed"
            )
            predictions.append(
                _excluded_prediction(
                    window,
                    "failed",
                    reason,
                    lane_id,
                    sample_count=estimate.sample_count,
                )
            )
            continue
        raw_speed = estimate.predicted_speed_kmh
        if raw_speed <= 0.0:
            predictions.append(
                _excluded_prediction(
                    window,
                    "failed",
                    "non_positive_raw_speed",
                    lane_id,
                    sample_count=estimate.sample_count,
                )
            )
            continue
        slope, offset = affines[lane_id]
        calibrated_speed = slope * raw_speed + offset
        if not math.isfinite(calibrated_speed) or calibrated_speed <= 0.0:
            predictions.append(
                _excluded_prediction(
                    window,
                    "failed",
                    "non_positive_calibrated_speed",
                    lane_id,
                    sample_count=estimate.sample_count,
                )
            )
            continue
        raw_uncertainty = estimate.speed_uncertainty_kmh
        calibrated_uncertainty = (
            abs(slope) * raw_uncertainty if raw_uncertainty is not None else None
        )
        predictions.append(
            IntervalPrediction(
                candidate_id="interval_ols",
                dataset_id=window.dataset_id,
                clip=window.clip,
                camera_id=window.camera_id,
                measurement_id=window.measurement_id,
                frame_start=window.frame_start,
                frame_end=window.frame_end,
                tracker_id=window.tracker_id,
                component_id=window.component_id,
                status="success",
                reason=None,
                lane_id=lane_id,
                raw_speed_kmh=raw_speed,
                predicted_speed_kmh=calibrated_speed,
                raw_speed_uncertainty_kmh=raw_uncertainty,
                speed_uncertainty_kmh=calibrated_uncertainty,
                sample_count=estimate.sample_count,
            )
        )
    return tuple(predictions)


def _excluded_prediction(
    window: FrozenAssociationWindow,
    status: str,
    reason: str,
    lane_id: str | None,
    *,
    sample_count: int = 0,
) -> IntervalPrediction:
    return IntervalPrediction(
        candidate_id="interval_ols",
        dataset_id=window.dataset_id,
        clip=window.clip,
        camera_id=window.camera_id,
        measurement_id=window.measurement_id,
        frame_start=window.frame_start,
        frame_end=window.frame_end,
        tracker_id=window.tracker_id,
        component_id=window.component_id,
        status=status,
        reason=reason,
        lane_id=lane_id,
        raw_speed_kmh=None,
        predicted_speed_kmh=None,
        raw_speed_uncertainty_kmh=None,
        speed_uncertainty_kmh=None,
        sample_count=sample_count,
    )


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value.strip()


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _positive_integer(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _non_negative_integer(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _threshold_pair(value: object, label: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} must contain exactly two values")
    return (_finite(value[0], label), _finite(value[1], label))


def _required_mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping")
    return value


def _repository_path(root: Path, value: object, label: str) -> Path:
    relative = Path(_text(value, label))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be repository-relative")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"{label} must stay inside the repository")
    return resolved


def _sha256(value: object, label: str) -> str:
    result = _text(value, label)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return result


def _git_commit(value: object) -> str:
    result = _text(value, "git_commit")
    if len(result) not in {40, 64} or any(
        character not in "0123456789abcdef" for character in result
    ):
        raise ValueError("git_commit must be a full hexadecimal object ID")
    return result
