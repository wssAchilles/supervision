"""Set01-only lane-conditioned pre-gate NIS covariance-scale experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import statistics
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml
from domain.motion.router import MotionRouter
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.kalman import MetricGroundSpeedFilter, kalman_config_for_motion_profile

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_associations_csv,
    load_truth_events_csv,
    repository_provenance,
    sha256_file,
)
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.utfpr.evaluation_queue import StructureEvaluationQueue
from ops.evidence.utfpr.metric_development.runner import (
    CandidateOOFEvaluation,
    OOFFoldResult,
    OOFMeasurement,
    Set01MetricDevelopmentConfig,
    _artifact_lane_affines,
    _block_macro,
    _load_development_config,
    _measurement_metrics,
    _stratified_payload,
    _validate_point_calibration_source,
    aggregate_profile_predictions,
    build_structure_evaluation_queue,
    development_candidates,
    evaluate_oof_candidate,
    freeze_association_windows,
)
from ops.evidence.utfpr.metric_observation_cache import load_metric_observation_cache
from ops.evidence.utfpr.metric_replay import replay_metric_observations_v2
from ops.evidence.utfpr.tuning import (
    assign_set01_block,
    build_nested_folds,
    is_training_event_for_fold,
    measurement_midpoint_s,
)
from ops.evidence.utfpr.tuning_run.point_calibration import load_point_calibration_artifact

_PROTOCOL_SHA256 = "4fb20166c32af86ccb0513943989ab4fa510c9103378e448ad63d0e3086749da"
_DENOMINATOR = 72
_MEASUREMENT_IDS_HASH = "fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214"
_TAIL_PROBABILITY = 0.975
_NIS_TARGET_P95 = 5.99
_MIN_SCALE = 0.5
_MAX_SCALE = 2.0
_LANES = ("1", "2", "3")
_SOURCE_CANDIDATE_ID = "kalman_q0.20_zero"
_EXPERIMENT_ID = "kalman_q0.20_zero_lane_tail_scale_v1"
_SOURCE_FILES = {
    "development_manifest_sha256": "manifest.json",
    "structure_queue_sha256": "structure_queue.json",
    "predictions_sha256": "predictions.jsonl",
    "block_metrics_sha256": "block_metrics.json",
    "candidate_metrics_sha256": "candidate_metrics.json",
    "nis_diagnostics_sha256": "nis_diagnostics.json",
}


@dataclass(frozen=True)
class LaneTailScaleConfig:
    config_path: Path
    config_sha256: str
    repo_root: Path
    claim_scope: str
    development_dir: Path
    source_hashes: dict[str, str]
    truth_events_path: Path
    truth_events_sha256: str
    metric_cache_path: Path
    metric_cache_hash: str
    metric_observation_projection_hash: str
    point_calibration_path: Path
    point_calibration_sha256: str
    point_calibration_hash: str
    output_path: Path
    distance_thresholds_m: tuple[float, float]
    track_age_thresholds: tuple[float, float]


@dataclass(frozen=True)
class FrozenTailFold:
    validation_block: str
    training_measurement_ids: tuple[str, ...]
    validation_measurement_ids: tuple[str, ...]


def load_lane_tail_scale_config(config_path: Path, repo_root: Path) -> LaneTailScaleConfig:
    content = config_path.read_bytes()
    payload = _mapping(yaml.safe_load(content), "lane tail scale config")
    if (
        payload.get("dataset_id") != "utfpr"
        or payload.get("set_id") != "Set01"
        or payload.get("split") != "dev"
    ):
        raise ValueError("lane tail scale accepts only utfpr/Set01/dev")
    access = _mapping(payload.get("dataset_access"), "dataset access")
    if access != {"allowed": ["Set01"], "forbidden": ["Set02", "Set03", "Set04", "Set05"]}:
        raise ValueError("lane tail scale permits only Set01 access")
    config_sha256 = hashlib.sha256(content).hexdigest()
    if config_sha256 != _PROTOCOL_SHA256:
        raise ValueError("lane tail scale config differs from frozen protocol")

    root = repo_root.resolve()
    inputs = _mapping(payload.get("inputs"), "inputs")
    paths = {
        "development_dir": _repo_path(root, inputs.get("development_dir"), "development_dir"),
        "truth_events_path": _repo_path(root, inputs.get("truth_events_path"), "truth_events_path"),
        "metric_cache_path": _repo_path(root, inputs.get("metric_cache_path"), "metric_cache_path"),
        "point_calibration_path": _repo_path(
            root, inputs.get("point_calibration_path"), "point_calibration_path"
        ),
        "output_path": _repo_path(root, payload.get("output_path"), "output_path"),
    }
    for label, path in paths.items():
        _require_set01_path(path, label)
    fixed = _mapping(payload.get("fixed_queue"), "fixed queue")
    if (
        fixed.get("eligible_truth_count") != 101
        or fixed.get("frozen_associated_count") != 78
        or fixed.get("common_cohort_count") != _DENOMINATOR
        or fixed.get("measurement_ids_hash") != _MEASUREMENT_IDS_HASH
    ):
        raise ValueError("lane tail scale requires the frozen 101/78/72 queue")
    point = _mapping(payload.get("frozen_point_candidate"), "point candidate")
    if (
        point.get("candidate_id") != "kalman_q0.20_zero"
        or point.get("profile") != "kalman"
        or point.get("q_low") != 0.20
        or point.get("velocity_initialization") != "zero"
        or point.get("full_gap_fill_source_frames") != 0
    ):
        raise ValueError("lane tail scale point candidate differs from protocol")
    protocol = _mapping(payload.get("evaluation"), "evaluation")
    strata = _mapping(protocol.get("frozen_strata"), "frozen strata")
    distance_thresholds = _two_floats(strata.get("distance_thresholds_m"), "distance thresholds")
    age_thresholds = _two_floats(
        strata.get("track_age_thresholds_source_frames"), "track age thresholds"
    )
    return LaneTailScaleConfig(
        config_path=config_path.resolve(),
        config_sha256=config_sha256,
        repo_root=root,
        claim_scope=_text(payload.get("claim_scope"), "claim_scope"),
        development_dir=paths["development_dir"],
        source_hashes={key: _sha(inputs.get(key), key) for key in _SOURCE_FILES},
        truth_events_path=paths["truth_events_path"],
        truth_events_sha256=_sha(inputs.get("truth_events_sha256"), "truth_events_sha256"),
        metric_cache_path=paths["metric_cache_path"],
        metric_cache_hash=_sha(inputs.get("metric_cache_hash"), "metric_cache_hash"),
        metric_observation_projection_hash=_sha(
            inputs.get("metric_observation_projection_hash"),
            "metric_observation_projection_hash",
        ),
        point_calibration_path=paths["point_calibration_path"],
        point_calibration_sha256=_sha(
            inputs.get("point_calibration_sha256"), "point_calibration_sha256"
        ),
        point_calibration_hash=_sha(inputs.get("point_calibration_hash"), "point_calibration_hash"),
        output_path=paths["output_path"],
        distance_thresholds_m=distance_thresholds,
        track_age_thresholds=age_thresholds,
    )


def finite_sample_tail_rank(sample_count: int) -> int:
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count <= 0:
        raise ValueError("sample_count must be a positive integer")
    return min(sample_count, math.ceil((sample_count + 1) * _TAIL_PROBABILITY))


def lane_tail_scale(values: Iterable[float]) -> float:
    rows = sorted(_finite(value, "NIS") for value in values)
    if not rows:
        raise ValueError("lane NIS values must not be empty")
    rank = finite_sample_tail_rank(len(rows))
    return float(min(_MAX_SCALE, max(_MIN_SCALE, rows[rank - 1] / _NIS_TARGET_P95)))


def validate_fold_tracker_isolation(
    training_trackers: Mapping[int, str], validation_trackers: Mapping[int, str]
) -> None:
    overlap = set(training_trackers).intersection(validation_trackers)
    if overlap:
        raise ValueError("training and validation trackers overlap")


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value.strip()


def _sha(value: object, label: str) -> str:
    text = _text(value, label)
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return text


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _two_floats(value: object, label: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} must contain two values")
    result = (_finite(value[0], label), _finite(value[1], label))
    if result[0] > result[1]:
        raise ValueError(f"{label} must be ordered")
    return result


def _repo_path(root: Path, value: object, label: str) -> Path:
    path = (root / _text(value, label)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must stay inside repository") from exc
    return path


def _require_set01_path(path: Path, label: str) -> None:
    parts = tuple(part.casefold() for part in path.parts)
    if not any("set01" in part for part in parts) or any(
        marker in part for part in parts for marker in ("set02", "set03", "set04", "set05")
    ):
        raise ValueError(f"{label} must reference Set01 only")


def _read_verified(path: Path, expected_sha256: str) -> bytes:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"{path.name} SHA256 differs from frozen protocol")
    return content


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _json_payload(content: bytes, label: str) -> dict[str, Any]:
    value = json.loads(content)
    return _mapping(value, label)


def _queue_ids(payload: Mapping[str, Any]) -> tuple[str, ...]:
    values = payload.get("measurement_ids")
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError("structure queue measurement IDs are invalid")
    result = tuple(values)
    if (
        len(result) != _DENOMINATOR
        or len(set(result)) != _DENOMINATOR
        or canonical_hash(list(result)) != _MEASUREMENT_IDS_HASH
        or payload.get("structure_eligible_count") != _DENOMINATOR
        or payload.get("eligible_truth_count") != 101
        or payload.get("frozen_associated_count") != 78
    ):
        raise ValueError("structure queue differs from frozen 101/78/72 queue")
    return result


def _selected_prediction_rows(
    content: bytes,
    candidate_id: str,
    measurement_ids: Sequence[str],
) -> tuple[dict[str, Any], ...]:
    wanted = set(measurement_ids)
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    selected = [
        _mapping(row, "prediction row")
        for row in rows
        if row.get("candidate_id") == candidate_id and row.get("measurement_id") in wanted
    ]
    selected.sort(key=lambda row: str(row.get("measurement_id")))
    if tuple(str(row.get("measurement_id")) for row in selected) != tuple(sorted(measurement_ids)):
        raise ValueError(f"{candidate_id} predictions do not cover the frozen queue")
    if len({int(row["tracker_id"]) for row in selected}) != _DENOMINATOR:
        raise ValueError("frozen queue requires one unique tracker per measurement")
    return tuple(selected)


def _source_manifest_matches(config: LaneTailScaleConfig, manifest: Mapping[str, Any]) -> None:
    if (
        manifest.get("artifact_kind") != "utfpr_set01_metric_development"
        or manifest.get("dataset_id") != "utfpr"
        or manifest.get("set_id") != "Set01"
        or manifest.get("split") != "dev"
        or manifest.get("observation_cache_hash") != config.metric_cache_hash
    ):
        raise ValueError("source development manifest differs from frozen Set01 identity")
    hashes = _mapping(manifest.get("source_hashes"), "source manifest hashes")
    if (
        hashes.get("truth_events_sha256") != config.truth_events_sha256
        or hashes.get("metric_cache_hash") != config.metric_cache_hash
        or hashes.get("metric_observation_projection_hash")
        != config.metric_observation_projection_hash
    ):
        raise ValueError("source manifest truth/cache/projection hash differs from protocol")
    outputs = _mapping(manifest.get("output_hashes"), "source output hashes")
    for key, filename in _SOURCE_FILES.items():
        if (
            key != "development_manifest_sha256"
            and outputs.get(filename) != config.source_hashes[key]
        ):
            raise ValueError(f"source manifest does not bind {filename}")


def _prediction_by_id(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    result = {str(row["measurement_id"]): row for row in rows}
    if len(result) != _DENOMINATOR:
        raise ValueError("prediction rows must be unique over the frozen queue")
    return result


def _observations_by_tracker(
    observations: Iterable[MetricObservationV2],
) -> dict[int, tuple[MetricObservationV2, ...]]:
    grouped: dict[int, list[MetricObservationV2]] = defaultdict(list)
    for row in observations:
        if not isinstance(row, MetricObservationV2):
            raise TypeError("metric cache must contain MetricObservationV2 rows")
        grouped[row.tracker_id].append(row)
    return {
        tracker_id: tuple(sorted(rows, key=lambda row: (row.frame_index, row.timestamp_s)))
        for tracker_id, rows in grouped.items()
    }


def _window_lane(
    rows: Sequence[MetricObservationV2],
    prediction: Mapping[str, Any],
) -> str:
    lanes = {row.lane_id for row in rows}
    if len(lanes) != 1 or None in lanes:
        raise ValueError("lane tail scale rejects mixed or unknown V2 lane")
    lane = next(iter(lanes))
    if lane is None:
        raise ValueError("lane tail scale rejects unknown V2 lane")
    if str(prediction.get("lane_id")) != lane:
        raise ValueError("prediction lane differs from V2 lane")
    if lane not in _LANES:
        raise ValueError("lane tail scale rejects unfrozen lane")
    return lane


def _filter_for_row(row: MetricObservationV2) -> MetricGroundSpeedFilter:
    router = MotionRouter()
    return MetricGroundSpeedFilter(
        kalman_config_for_motion_profile(
            router.route_class(row.class_id).process_noise,
            low_process_noise=0.20,
            velocity_initialization="zero",
        )
    )


def _window_nis(
    prediction: Mapping[str, Any],
    rows: Sequence[MetricObservationV2],
    *,
    covariance_scale: float = 1.0,
) -> tuple[float, ...]:
    if covariance_scale <= 0.0 or not math.isfinite(covariance_scale):
        raise ValueError("covariance_scale must be positive and finite")
    frame_start = int(prediction["frame_start"])
    frame_end = int(prediction["frame_end"])
    if frame_end < frame_start:
        raise ValueError("prediction frame window is invalid")
    tracker_filter: MetricGroundSpeedFilter | None = None
    values: list[float] = []
    for row in rows:
        covariance = [
            [float(value) * covariance_scale for value in covariance_row]
            for covariance_row in row.world_covariance_m2
        ]
        if tracker_filter is None:
            tracker_filter = _filter_for_row(row)
            tracker_filter.update(row.world_point_m, row.timestamp_s, measurement_noise=covariance)
            continue
        prediction_result = tracker_filter.predict_measurement(
            row.world_point_m,
            row.timestamp_s,
            measurement_noise=covariance,
        )
        if frame_start <= row.frame_index <= frame_end and math.isfinite(
            prediction_result.mahalanobis_d2
        ):
            values.append(float(prediction_result.mahalanobis_d2))
        # Deliberately update after every innovation, including high-NIS rows.
        tracker_filter.update(row.world_point_m, row.timestamp_s, measurement_noise=covariance)
    return tuple(values)


def _fit_fold_scales(
    training_ids: Sequence[str],
    predictions: Mapping[str, Mapping[str, Any]],
    observations_by_tracker: Mapping[int, Sequence[MetricObservationV2]],
) -> tuple[dict[str, float], dict[str, int], dict[str, int]]:
    lane_values: dict[str, list[float]] = {lane: [] for lane in _LANES}
    lane_events: dict[str, int] = {lane: 0 for lane in _LANES}
    training_trackers: dict[int, str] = {}
    for measurement_id in training_ids:
        prediction = predictions[measurement_id]
        tracker_id = int(prediction["tracker_id"])
        if tracker_id in training_trackers:
            raise ValueError("training tracker is reused by multiple measurements")
        rows = observations_by_tracker.get(tracker_id)
        if not rows:
            raise ValueError("training tracker has no V2 observations")
        lane = _window_lane(rows, prediction)
        training_trackers[tracker_id] = lane
        values = _window_nis(prediction, rows)
        if not values:
            raise ValueError("training tracker has no finite physical-window NIS")
        lane_events[lane] += 1
        lane_values[lane].extend(values)
    scales: dict[str, float] = {}
    for lane in _LANES:
        if lane_events[lane] < 9 or len(lane_values[lane]) < 100:
            raise ValueError(f"lane {lane} lacks the frozen minimum training sample count")
        scales[lane] = lane_tail_scale(lane_values[lane])
    return scales, lane_events, {lane: len(values) for lane, values in lane_values.items()}


def _scale_observations(
    observations: Sequence[MetricObservationV2],
    validation_ids: Sequence[str],
    predictions: Mapping[str, Mapping[str, Any]],
    scales: Mapping[str, float],
    observations_by_tracker: Mapping[int, Sequence[MetricObservationV2]],
) -> tuple[MetricObservationV2, ...]:
    validation_trackers: dict[int, str] = {}
    for measurement_id in validation_ids:
        prediction = predictions[measurement_id]
        tracker_id = int(prediction["tracker_id"])
        if tracker_id in validation_trackers:
            raise ValueError("validation tracker is reused by multiple measurements")
        lane = _window_lane(observations_by_tracker.get(tracker_id, ()), prediction)
        validation_trackers[tracker_id] = lane
    scaled: list[MetricObservationV2] = []
    for row in observations:
        validation_lane = validation_trackers.get(row.tracker_id)
        if validation_lane is None:
            scaled.append(row)
            continue
        scale = _finite(scales.get(validation_lane), f"scale for lane {validation_lane}")
        covariance = row.world_covariance_m2
        scaled.append(
            replace(
                row,
                world_covariance_m2=(
                    (
                        float(covariance[0][0]) * scale,
                        float(covariance[0][1]) * scale,
                    ),
                    (
                        float(covariance[1][0]) * scale,
                        float(covariance[1][1]) * scale,
                    ),
                ),
            )
        )
    return tuple(scaled)


def _structural_predictions(
    queue: StructureEvaluationQueue,
) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    trackers: set[int] = set()
    for window in queue.eligible_windows:
        measurement_id = str(window.measurement_id)
        tracker_id = int(window.tracker_id)
        if measurement_id in result or tracker_id in trackers:
            raise ValueError("frozen queue requires one-to-one measurement and tracker IDs")
        result[measurement_id] = {
            "measurement_id": measurement_id,
            "clip": str(window.clip),
            "camera_id": str(window.camera_id),
            "frame_start": int(window.frame_start),
            "frame_end": int(window.frame_end),
            "tracker_id": tracker_id,
        }
        trackers.add(tracker_id)
    if len(result) != _DENOMINATOR:
        raise ValueError("frozen queue structural prediction count differs from 72")
    return result


def _source_folds(
    block_metrics: Mapping[str, Any],
    structural_predictions: Mapping[str, Mapping[str, Any]],
) -> tuple[FrozenTailFold, ...]:
    candidates = _mapping(block_metrics.get("candidates"), "block metric candidates")
    candidate = _mapping(candidates.get(_SOURCE_CANDIDATE_ID), "source candidate blocks")
    raw_folds = candidate.get("folds")
    if not isinstance(raw_folds, list):
        raise ValueError("source candidate folds must be a list")
    by_block: dict[str, Mapping[str, Any]] = {}
    for raw_fold in raw_folds:
        source_fold = _mapping(raw_fold, "source fold")
        block_id = _text(source_fold.get("validation_block"), "validation block")
        if block_id in by_block:
            raise ValueError("source candidate repeats a validation block")
        by_block[block_id] = source_fold

    ordered_ids = tuple(sorted(structural_predictions))
    result: list[FrozenTailFold] = []
    for fold in build_nested_folds():
        source = by_block.get(fold.validation_block)
        if source is None:
            raise ValueError("source candidate is missing a frozen fold")
        expected_training = tuple(
            measurement_id
            for measurement_id in ordered_ids
            if is_training_event_for_fold(
                measurement_midpoint_s(
                    int(structural_predictions[measurement_id]["frame_start"]),
                    int(structural_predictions[measurement_id]["frame_end"]),
                ),
                fold,
            )
        )
        expected_validation = tuple(
            measurement_id
            for measurement_id in ordered_ids
            if assign_set01_block(
                measurement_midpoint_s(
                    int(structural_predictions[measurement_id]["frame_start"]),
                    int(structural_predictions[measurement_id]["frame_end"]),
                )
            )
            == fold.validation_block
        )
        actual_training = _string_sequence(
            source.get("training_measurement_ids"),
            "source training measurement IDs",
        )
        actual_validation = _string_sequence(
            source.get("validation_measurement_ids"),
            "source validation measurement IDs",
        )
        if actual_training != expected_training or actual_validation != expected_validation:
            raise ValueError("source fold membership differs from frozen blocked OOF protocol")
        result.append(
            FrozenTailFold(
                validation_block=fold.validation_block,
                training_measurement_ids=expected_training,
                validation_measurement_ids=expected_validation,
            )
        )
    if set(by_block) != {row.validation_block for row in result}:
        raise ValueError("source candidate contains an unexpected fold")
    return tuple(result)


def _string_sequence(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be a list of strings")
    result = tuple(value)
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must not contain duplicates")
    return result


def _nis_summary(values: Iterable[float]) -> dict[str, object]:
    rows = tuple(_finite(value, "validation NIS") for value in values)
    if not rows:
        return {
            "sample_count": 0,
            "mean": None,
            "p95": None,
            "above_9_21_ratio": None,
        }
    return {
        "sample_count": len(rows),
        "mean": statistics.fmean(rows),
        "p95": _linear_percentile(rows, 0.95),
        "above_9_21_ratio": sum(value > 9.21 for value in rows) / len(rows),
    }


def _linear_percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("percentile values must not be empty")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between zero and one")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _baseline_metrics(
    candidate_metrics: Mapping[str, Any],
    block_metrics: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    candidate_rows = _mapping(candidate_metrics.get("candidates"), "candidate metrics")
    baseline = _mapping(candidate_rows.get("baseline_regression"), "baseline candidate")
    pooled = _mapping(baseline.get("pooled_oof"), "baseline pooled OOF")
    block_rows = _mapping(block_metrics.get("candidates"), "block metric candidates")
    baseline_blocks = _mapping(
        _mapping(block_rows.get("baseline_regression"), "baseline block candidate").get("blocks"),
        "baseline blocks",
    )
    return pooled, baseline_blocks


def _metric_gate(
    treatment_pooled: Mapping[str, object],
    treatment_blocks: Mapping[str, object],
    baseline_pooled: Mapping[str, Any],
    baseline_blocks: Mapping[str, Any],
) -> dict[str, object]:
    treatment_mae = _optional_metric(treatment_pooled, "mae_kmh")
    treatment_rmse = _optional_metric(treatment_pooled, "rmse_kmh")
    treatment_coverage = _optional_metric(treatment_pooled, "coverage")
    checks = {
        "mae_strictly_below_baseline": treatment_mae is not None
        and treatment_mae < _required_metric(baseline_pooled, "mae_kmh"),
        "rmse_strictly_below_baseline": treatment_rmse is not None
        and treatment_rmse < _required_metric(baseline_pooled, "rmse_kmh"),
        "coverage_not_below_baseline": treatment_coverage is not None
        and treatment_coverage >= _required_metric(baseline_pooled, "coverage"),
        "fixed_denominator_72": treatment_pooled.get("denominator") == _DENOMINATOR,
    }
    treatment_block_rows = treatment_blocks.get("blocks")
    for block_id in ("D0", "D1", "D2", "D3"):
        treatment = (
            treatment_block_rows.get(block_id)
            if isinstance(treatment_block_rows, Mapping)
            else None
        )
        baseline = _mapping(baseline_blocks.get(block_id), f"baseline block {block_id}")
        treatment_mapping = treatment if isinstance(treatment, Mapping) else None
        treatment_block_mae = (
            _optional_metric(treatment_mapping, "mae_kmh")
            if treatment_mapping is not None
            else None
        )
        treatment_block_rmse = (
            _optional_metric(treatment_mapping, "rmse_kmh")
            if treatment_mapping is not None
            else None
        )
        checks[f"{block_id}_mae_not_above_baseline"] = treatment_block_mae is not None and (
            treatment_block_mae <= _required_metric(baseline, "mae_kmh")
        )
        checks[f"{block_id}_rmse_not_above_baseline"] = treatment_block_rmse is not None and (
            treatment_block_rmse <= _required_metric(baseline, "rmse_kmh")
        )
    return {"passed": all(checks.values()), "checks": checks}


def _nis_gate(summary: Mapping[str, object]) -> dict[str, object]:
    mean = _optional_metric(summary, "mean")
    p95 = _optional_metric(summary, "p95")
    tail = _optional_metric(summary, "above_9_21_ratio")
    checks = {
        "mean_between_1_and_3": mean is not None and 1.0 <= mean <= 3.0,
        "p95_not_above_5_99": p95 is not None and p95 <= 5.99,
        "above_9_21_ratio_not_above_1_percent": tail is not None and tail <= 0.01,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _required_metric(payload: Mapping[str, object], field_name: str) -> float:
    return _finite(payload.get(field_name), field_name)


def _optional_metric(payload: Mapping[str, object], field_name: str) -> float | None:
    value = payload.get(field_name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _combine_fold_evaluations(
    queue: StructureEvaluationQueue,
    fold_evaluations: Sequence[CandidateOOFEvaluation],
    validation_blocks: Sequence[str],
    *,
    diagnostic_kind: str = "fold_consistent_lane_tail_scale_resubstitution_diagnostic",
) -> CandidateOOFEvaluation:
    if len(fold_evaluations) != len(validation_blocks):
        raise ValueError("one fold evaluation is required for each validation block")
    selected: dict[str, OOFMeasurement] = {}
    selected_folds: list[OOFFoldResult] = []
    diagnostics: list[Mapping[str, object]] = []
    for evaluation, block_id in zip(fold_evaluations, validation_blocks, strict=True):
        target = next(
            (fold for fold in evaluation.folds if fold.validation_block == block_id),
            None,
        )
        if target is None:
            raise ValueError(f"fold evaluation is missing validation block {block_id}")
        validation_ids = set(target.validation_measurement_ids)
        for row in evaluation.oof_predictions:
            if row.measurement_id not in validation_ids:
                continue
            if row.measurement_id in selected:
                raise ValueError("fold evaluations repeat a validation measurement")
            selected[row.measurement_id] = row
        selected_folds.append(target)
        diagnostics.append(evaluation.resubstitution_diagnostic)
    expected = {window.measurement_id for window in queue.eligible_windows}
    if set(selected) != expected:
        raise ValueError("fold evaluations do not cover the fixed queue")
    oof_predictions = tuple(selected[key] for key in sorted(selected))
    block_metrics = {
        "blocks": {
            fold.validation_block: dict(fold.metrics)
            for fold in sorted(selected_folds, key=lambda row: row.validation_block)
        },
        "macro": _block_macro(selected_folds),
    }
    return CandidateOOFEvaluation(
        candidate_id=fold_evaluations[0].candidate_id,
        oof_predictions=oof_predictions,
        folds=tuple(sorted(selected_folds, key=lambda row: row.validation_block)),
        pooled_metrics=_measurement_metrics(oof_predictions, _DENOMINATOR),
        block_metrics=block_metrics,
        resubstitution_diagnostic={
            "kind": diagnostic_kind,
            "selection_eligible": False,
            "fold_diagnostics": diagnostics,
        },
    )


def _oof_predictions_payload(evaluation: CandidateOOFEvaluation) -> bytes:
    rows = evaluation.oof_predictions
    return b"".join(
        _json_bytes(
            {
                "measurement_id": row.measurement_id,
                "validation_block": row.validation_block,
                "status": row.status,
                "reason": row.reason,
                "lane_id": row.lane_id,
                "raw_speed_kmh": row.raw_speed_kmh,
                "predicted_speed_kmh": row.predicted_speed_kmh,
                "gt_speed_kmh": row.gt_speed_kmh,
                "signed_error_kmh": row.signed_error_kmh,
            }
        )
        for row in rows
    )


def _verify_static_inputs(
    config: LaneTailScaleConfig,
) -> tuple[
    dict[str, bytes],
    Mapping[str, Any],
    Mapping[str, Any],
    Mapping[str, Any],
]:
    source_bytes = {
        key: _read_verified(config.development_dir / filename, config.source_hashes[key])
        for key, filename in _SOURCE_FILES.items()
    }
    source_manifest = _json_payload(
        source_bytes["development_manifest_sha256"],
        "source development manifest",
    )
    _source_manifest_matches(config, source_manifest)
    queue_payload = _json_payload(source_bytes["structure_queue_sha256"], "structure queue")
    _queue_ids(queue_payload)
    candidate_metrics = _json_payload(
        source_bytes["candidate_metrics_sha256"],
        "candidate metrics",
    )
    block_metrics = _json_payload(source_bytes["block_metrics_sha256"], "block metrics")
    _read_verified(config.truth_events_path, config.truth_events_sha256)
    _read_verified(config.point_calibration_path, config.point_calibration_sha256)
    return source_bytes, source_manifest, candidate_metrics, block_metrics


def _development_source_config(
    config: LaneTailScaleConfig,
    source_manifest: Mapping[str, Any],
) -> Set01MetricDevelopmentConfig:
    raw_path = Path(_text(source_manifest.get("config_path"), "source config path"))
    source_config_path = config.repo_root / "data/tests" / raw_path.name
    _require_set01_path(source_config_path, "source development config")
    development = _load_development_config(source_config_path, config.repo_root)
    if development.config_sha256 != source_manifest.get("config_sha256"):
        raise ValueError("source development config SHA256 differs from manifest")
    expected = (
        (development.truth_events_path, config.truth_events_path),
        (development.metric_cache_path, config.metric_cache_path),
        (development.point_calibration_path, config.point_calibration_path),
    )
    if any(left.resolve() != right.resolve() for left, right in expected):
        raise ValueError("source development paths differ from frozen lane-tail protocol")
    if (
        development.truth_events_sha256 != config.truth_events_sha256
        or development.metric_cache_hash != config.metric_cache_hash
        or development.metric_observation_projection_hash
        != config.metric_observation_projection_hash
        or development.point_calibration_sha256 != config.point_calibration_sha256
        or development.point_calibration_hash != config.point_calibration_hash
        or development.common_cohort_count != _DENOMINATOR
        or development.measurement_ids_hash != _MEASUREMENT_IDS_HASH
    ):
        raise ValueError("source development contract differs from lane-tail protocol")
    return development


def _publish_outputs(output_path: Path, payloads: Mapping[str, bytes]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.", dir=output_path.parent))
    try:
        for name, content in payloads.items():
            (temporary / name).write_bytes(content)
        rename_directory_noreplace(temporary, output_path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def run_set01_lane_tail_scale(config_path: Path, repo_root: Path) -> Path:
    config = load_lane_tail_scale_config(config_path, repo_root)
    if config.output_path.exists():
        raise FileExistsError(config.output_path)

    _source_bytes, source_manifest, candidate_metrics, block_metrics = _verify_static_inputs(config)
    development = _development_source_config(config, source_manifest)
    if sha256_file(development.bundle_manifest_path) != development.bundle_manifest_sha256:
        raise ValueError("Set01 bundle manifest SHA256 mismatch")
    if (
        association_artifact_hash(development.associations_path)
        != development.association_artifact_hash
    ):
        raise ValueError("Set01 association artifact hash mismatch")

    truths = tuple(load_truth_events_csv(config.truth_events_path))
    associations = tuple(load_ground_truth_associations_csv(development.associations_path))
    if len(truths) != 101 or any(
        truth.dataset_id != "utfpr" or truth.eligible_group != "Set01" for truth in truths
    ):
        raise ValueError("Set01 eligible truth cohort differs from the frozen protocol")
    cache = load_metric_observation_cache(
        config.metric_cache_path,
        expected_metric_cache_hash=config.metric_cache_hash,
    )
    if (
        cache.manifest.get("set_id") != "Set01"
        or cache.manifest.get("split") != "dev"
        or cache.manifest.get("metric_observation_projection_hash")
        != config.metric_observation_projection_hash
    ):
        raise ValueError("Set01 V2 metric cache identity differs from the frozen protocol")
    point_calibration = load_point_calibration_artifact(
        config.point_calibration_path,
        expected_sha256=config.point_calibration_sha256,
        expected_artifact_hash=config.point_calibration_hash,
    )
    _validate_point_calibration_source(point_calibration, cache.manifest)
    lane_affines = _artifact_lane_affines(point_calibration)

    queue = build_structure_evaluation_queue(
        freeze_association_windows(truths, associations),
        cache.observations,
    )
    if (
        queue.eligible_truth_count != 101
        or queue.frozen_associated_count != 78
        or queue.structure_eligible_count != _DENOMINATOR
        or queue.measurement_ids_hash != _MEASUREMENT_IDS_HASH
    ):
        raise ValueError("rebuilt Set01 structure queue differs from frozen 101/78/72 protocol")
    structural_predictions = _structural_predictions(queue)
    observations_by_tracker = _observations_by_tracker(cache.observations)
    for measurement_id, prediction in structural_predictions.items():
        tracker_id = int(prediction["tracker_id"])
        rows = observations_by_tracker.get(tracker_id, ())
        structural_predictions[measurement_id] = {
            **prediction,
            "lane_id": _window_lane(
                rows, {**prediction, "lane_id": rows[0].lane_id if rows else None}
            ),
        }
    folds = _source_folds(block_metrics, structural_predictions)
    candidate = next(
        item for item in development_candidates() if item.candidate_id == _SOURCE_CANDIDATE_ID
    )
    if (
        candidate.kind.value != "kalman"
        or candidate.q_low != 0.20
        or candidate.velocity_initialization != "zero"
        or candidate.gap_fill_source_frames != 0
    ):
        raise ValueError("frozen lane-tail candidate is not kalman q0.20 zero without gap fill")

    fold_evaluations: list[CandidateOOFEvaluation] = []
    validation_blocks: list[str] = []
    validation_measurements: set[str] = set()
    fold_audits: list[dict[str, object]] = []
    overall_nis: list[float] = []
    nis_by_block: dict[str, list[float]] = defaultdict(list)
    nis_by_lane: dict[str, list[float]] = defaultdict(list)
    first_window = queue.eligible_windows[0]
    for fold in folds:
        block_id = fold.validation_block
        training_ids = fold.training_measurement_ids
        validation_ids = fold.validation_measurement_ids
        training_trackers = {
            int(structural_predictions[measurement_id]["tracker_id"]): measurement_id
            for measurement_id in training_ids
        }
        validation_trackers = {
            int(structural_predictions[measurement_id]["tracker_id"]): measurement_id
            for measurement_id in validation_ids
        }
        validate_fold_tracker_isolation(training_trackers, validation_trackers)
        scales, training_event_counts, training_innovation_counts = _fit_fold_scales(
            training_ids,
            structural_predictions,
            observations_by_tracker,
        )
        scaled_observations = _scale_observations(
            cache.observations,
            tuple(structural_predictions),
            structural_predictions,
            scales,
            observations_by_tracker,
        )
        replay = replay_metric_observations_v2(
            scaled_observations,
            profile=candidate.profile(),
            lane_affines=lane_affines,
            point_calibration_hash=config.point_calibration_hash,
            clip=first_window.clip,
            camera_id=first_window.camera_id,
            tuning=candidate.replay_tuning(),
        )
        fold_predictions = aggregate_profile_predictions(
            queue,
            scaled_observations,
            replay.reports,
            candidate=candidate,
            lane_affines=lane_affines,
            point_calibration_hash=config.point_calibration_hash,
        )
        fold_predictions_for_eval = tuple(
            replace(row, candidate_id=_EXPERIMENT_ID) for row in fold_predictions
        )
        fold_evaluations.append(
            evaluate_oof_candidate(
                queue,
                fold_predictions_for_eval,
                scaled_observations,
                truths,
            )
        )
        validation_blocks.append(block_id)
        prediction_rows = {row.measurement_id: row for row in fold_predictions}
        fold_nis: list[float] = []
        for measurement_id in validation_ids:
            if measurement_id in validation_measurements:
                raise ValueError("validation measurement was evaluated more than once")
            if measurement_id not in prediction_rows:
                raise ValueError("fold replay omitted a validation measurement")
            validation_measurements.add(measurement_id)
            structure = structural_predictions[measurement_id]
            tracker_id = int(structure["tracker_id"])
            lane_id = str(structure["lane_id"])
            values = _window_nis(
                structure,
                observations_by_tracker[tracker_id],
                covariance_scale=scales[lane_id],
            )
            if not values:
                raise ValueError("validation tracker has no finite scaled physical-window NIS")
            fold_nis.extend(values)
            overall_nis.extend(values)
            nis_by_block[block_id].extend(values)
            nis_by_lane[lane_id].extend(values)
        fold_audits.append(
            {
                "validation_block": block_id,
                "training_measurement_ids": list(training_ids),
                "validation_measurement_ids": list(validation_ids),
                "lane_scales": dict(sorted(scales.items())),
                "training_event_counts_by_lane": dict(sorted(training_event_counts.items())),
                "training_innovation_counts_by_lane": dict(
                    sorted(training_innovation_counts.items())
                ),
                "validation_nis": _nis_summary(fold_nis),
            }
        )

    if validation_measurements != set(structural_predictions):
        raise ValueError("blocked folds do not cover the fixed 72-event queue")
    evaluation = _combine_fold_evaluations(queue, fold_evaluations, validation_blocks)
    baseline_pooled, baseline_blocks = _baseline_metrics(candidate_metrics, block_metrics)
    point_gate = _metric_gate(
        evaluation.pooled_metrics,
        evaluation.block_metrics,
        baseline_pooled,
        baseline_blocks,
    )
    overall_nis_summary = _nis_summary(overall_nis)
    nis_gate = _nis_gate(overall_nis_summary)
    hypothesis_passed = point_gate["passed"] is True and nis_gate["passed"] is True

    audit = {
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_lane_tail_scale_audit",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "claim_scope": config.claim_scope,
        "experiment_id": _EXPERIMENT_ID,
        "fixed_denominator": _DENOMINATOR,
        "eligible_truth_count": 101,
        "frozen_associated_count": 78,
        "measurement_ids_hash": _MEASUREMENT_IDS_HASH,
        "folds": fold_audits,
        "point_metrics": {
            "baseline_regression": dict(baseline_pooled),
            _EXPERIMENT_ID: dict(evaluation.pooled_metrics),
            "treatment_blocks": dict(evaluation.block_metrics),
            "baseline_blocks": dict(baseline_blocks),
        },
        "nis_diagnostics": {
            "overall": overall_nis_summary,
            "by_validation_block": {
                key: _nis_summary(value) for key, value in sorted(nis_by_block.items())
            },
            "by_lane": {key: _nis_summary(value) for key, value in sorted(nis_by_lane.items())},
        },
        "gates": {
            "point": point_gate,
            "nis": nis_gate,
            "hypothesis_passed": hypothesis_passed,
        },
        "selection_eligible": False,
        "may_trigger_set03": False,
        "promotion_reason": "preregistered_set01_only_hypothesis_requires_review",
    }
    stratified = _stratified_payload(
        development,
        queue,
        cache.observations,
        (evaluation,),
    )
    payloads = {
        "audit.json": _json_bytes(audit),
        "predictions.jsonl": _oof_predictions_payload(evaluation),
        "stratified_metrics.json": _json_bytes(stratified),
    }
    output_hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()
    }
    dataset_paths = (
        config.config_path,
        *(config.development_dir / filename for filename in _SOURCE_FILES.values()),
        config.truth_events_path,
        development.associations_path,
        config.metric_cache_path / "metric_cache_manifest.json",
        config.metric_cache_path / "metric_observations.jsonl",
        config.point_calibration_path,
    )
    provenance = repository_provenance(
        config.repo_root,
        config={
            "config_sha256": config.config_sha256,
            "experiment_id": _EXPERIMENT_ID,
            "fixed_denominator": _DENOMINATOR,
        },
        dataset_paths=dataset_paths,
        observation_cache_hash=config.metric_cache_hash,
        command=(
            "PYTHONPATH=backend uv run --locked python -m "
            "ops.evidence.utfpr.lane_tail_scale_run "
            f"--config {config.config_path} --repo-root {config.repo_root}"
        ),
        random_seed=0,
    )
    manifest = {
        **provenance,
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_lane_tail_scale",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "claim_scope": config.claim_scope,
        "config_path": str(config.config_path),
        "config_sha256": config.config_sha256,
        "source_hashes": {
            **dict(sorted(config.source_hashes.items())),
            "truth_events_sha256": config.truth_events_sha256,
            "metric_cache_hash": config.metric_cache_hash,
            "metric_observation_projection_hash": config.metric_observation_projection_hash,
            "point_calibration_sha256": config.point_calibration_sha256,
            "point_calibration_hash": config.point_calibration_hash,
        },
        "fixed_denominator": _DENOMINATOR,
        "measurement_ids_hash": _MEASUREMENT_IDS_HASH,
        "hypothesis_passed": hypothesis_passed,
        "selection_eligible": False,
        "may_trigger_set03": False,
        "output_hashes": output_hashes,
    }

    for key, filename in _SOURCE_FILES.items():
        if (
            hashlib.sha256((config.development_dir / filename).read_bytes()).hexdigest()
            != config.source_hashes[key]
        ):
            raise ValueError("source development output changed during the experiment")
    if (
        hashlib.sha256(config.truth_events_path.read_bytes()).hexdigest()
        != config.truth_events_sha256
    ):
        raise ValueError("truth events changed during the experiment")
    if (
        hashlib.sha256(config.point_calibration_path.read_bytes()).hexdigest()
        != config.point_calibration_sha256
    ):
        raise ValueError("point calibration changed during the experiment")
    _publish_outputs(config.output_path, {**payloads, "manifest.json": _json_bytes(manifest)})
    return config.output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the preregistered Set01 lane-conditioned tail covariance audit."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[5],
    )
    args = parser.parse_args(argv)
    output_path = run_set01_lane_tail_scale(args.config, args.repo_root)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
