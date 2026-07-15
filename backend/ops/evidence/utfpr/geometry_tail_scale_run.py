"""Set01-only geometry-conditioned pre-gate NIS covariance-scale experiment."""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml
from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.core import (
    association_artifact_hash,
    load_ground_truth_associations_csv,
    load_truth_events_csv,
    repository_provenance,
    sha256_file,
)
from ops.evidence.utfpr import lane_tail_scale_run as lane
from ops.evidence.utfpr.metric_development.runner import (
    CandidateOOFEvaluation,
    _artifact_lane_affines,
    _band,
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
from ops.evidence.utfpr.tuning_run.point_calibration import load_point_calibration_artifact

_PROTOCOL_SHA256 = "ef217c6c5b7cdd69b4936726c3878b72be41c209ea324aa83613096d4e738ae6"
_EXPERIMENT_ID = "kalman_q0.20_zero_geometry_tail_scale_v1"
_BANDS = ("low", "mid", "high")
_LANE_TAIL_EXPERIMENT_ID = "kalman_q0.20_zero_lane_tail_scale_v1"


@dataclass(frozen=True)
class GeometryTailScaleConfig(lane.LaneTailScaleConfig):
    lane_tail_audit_path: Path
    lane_tail_audit_sha256: str


def load_geometry_tail_scale_config(config_path: Path, repo_root: Path) -> GeometryTailScaleConfig:
    content = config_path.read_bytes()
    payload = lane._mapping(yaml.safe_load(content), "geometry tail scale config")
    if (
        payload.get("dataset_id") != "utfpr"
        or payload.get("set_id") != "Set01"
        or payload.get("split") != "dev"
    ):
        raise ValueError("geometry tail scale accepts only utfpr/Set01/dev")
    access = lane._mapping(payload.get("dataset_access"), "dataset access")
    if access != {"allowed": ["Set01"], "forbidden": ["Set02", "Set03", "Set04", "Set05"]}:
        raise ValueError("geometry tail scale permits only Set01 access")
    config_sha256 = hashlib.sha256(content).hexdigest()
    if config_sha256 != _PROTOCOL_SHA256:
        raise ValueError("geometry tail scale config differs from frozen protocol")

    root = repo_root.resolve()
    inputs = lane._mapping(payload.get("inputs"), "inputs")
    paths = {
        "development_dir": lane._repo_path(root, inputs.get("development_dir"), "development_dir"),
        "truth_events_path": lane._repo_path(
            root, inputs.get("truth_events_path"), "truth_events_path"
        ),
        "metric_cache_path": lane._repo_path(
            root, inputs.get("metric_cache_path"), "metric_cache_path"
        ),
        "point_calibration_path": lane._repo_path(
            root, inputs.get("point_calibration_path"), "point_calibration_path"
        ),
        "lane_tail_audit_path": lane._repo_path(
            root, inputs.get("lane_tail_audit_path"), "lane_tail_audit_path"
        ),
        "output_path": lane._repo_path(root, payload.get("output_path"), "output_path"),
    }
    for label, path in paths.items():
        lane._require_set01_path(path, label)
    fixed = lane._mapping(payload.get("fixed_queue"), "fixed queue")
    if (
        fixed.get("eligible_truth_count") != 101
        or fixed.get("frozen_associated_count") != 78
        or fixed.get("common_cohort_count") != lane._DENOMINATOR
        or fixed.get("measurement_ids_hash") != lane._MEASUREMENT_IDS_HASH
    ):
        raise ValueError("geometry tail scale requires the frozen 101/78/72 queue")
    point = lane._mapping(payload.get("frozen_point_candidate"), "point candidate")
    if (
        point.get("candidate_id") != lane._SOURCE_CANDIDATE_ID
        or point.get("profile") != "kalman"
        or point.get("q_low") != 0.20
        or point.get("velocity_initialization") != "zero"
        or point.get("full_gap_fill_source_frames") != 0
    ):
        raise ValueError("geometry tail scale point candidate differs from protocol")
    feature = lane._mapping(payload.get("conditioning_feature"), "conditioning feature")
    if (
        feature.get("name") != "median_world_y_m_inclusive_window"
        or feature.get("source") != "metric_observation_v2.world_point_m[1]"
        or feature.get("bands") != list(_BANDS)
        or feature.get("boundary_rule")
        != "low_if_less_or_equal_first_mid_if_less_or_equal_second_else_high"
    ):
        raise ValueError("geometry tail scale conditioning feature differs from protocol")
    thresholds = lane._two_floats(feature.get("thresholds_m"), "distance thresholds")
    return GeometryTailScaleConfig(
        config_path=config_path.resolve(),
        config_sha256=config_sha256,
        repo_root=root,
        claim_scope=lane._text(payload.get("claim_scope"), "claim_scope"),
        development_dir=paths["development_dir"],
        source_hashes={key: lane._sha(inputs.get(key), key) for key in lane._SOURCE_FILES},
        truth_events_path=paths["truth_events_path"],
        truth_events_sha256=lane._sha(inputs.get("truth_events_sha256"), "truth_events_sha256"),
        metric_cache_path=paths["metric_cache_path"],
        metric_cache_hash=lane._sha(inputs.get("metric_cache_hash"), "metric_cache_hash"),
        metric_observation_projection_hash=lane._sha(
            inputs.get("metric_observation_projection_hash"),
            "metric_observation_projection_hash",
        ),
        point_calibration_path=paths["point_calibration_path"],
        point_calibration_sha256=lane._sha(
            inputs.get("point_calibration_sha256"), "point_calibration_sha256"
        ),
        point_calibration_hash=lane._sha(
            inputs.get("point_calibration_hash"), "point_calibration_hash"
        ),
        output_path=paths["output_path"],
        distance_thresholds_m=thresholds,
        track_age_thresholds=(0.0, 4.0),
        lane_tail_audit_path=paths["lane_tail_audit_path"],
        lane_tail_audit_sha256=lane._sha(
            inputs.get("lane_tail_audit_sha256"), "lane_tail_audit_sha256"
        ),
    )


def distance_band_for_window(
    rows: Sequence[MetricObservationV2],
    prediction: Mapping[str, Any],
    thresholds: tuple[float, float],
) -> str:
    frame_start = int(prediction["frame_start"])
    frame_end = int(prediction["frame_end"])
    if frame_end < frame_start:
        raise ValueError("prediction frame window is invalid")
    values = [
        float(row.world_point_m[1]) for row in rows if frame_start <= row.frame_index <= frame_end
    ]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("geometry tail scale requires finite V2 world-y in the physical window")
    return _band(float(statistics.median(values)), thresholds, _BANDS)


def _conditions_by_measurement(
    predictions: Mapping[str, Mapping[str, Any]],
    observations_by_tracker: Mapping[int, Sequence[MetricObservationV2]],
    thresholds: tuple[float, float],
) -> dict[str, str]:
    result: dict[str, str] = {}
    for measurement_id, prediction in predictions.items():
        tracker_id = int(prediction["tracker_id"])
        rows = observations_by_tracker.get(tracker_id)
        if not rows:
            raise ValueError("fixed-queue tracker has no V2 observations")
        result[measurement_id] = distance_band_for_window(rows, prediction, thresholds)
    return result


def _fit_fold_scales(
    training_ids: Sequence[str],
    predictions: Mapping[str, Mapping[str, Any]],
    observations_by_tracker: Mapping[int, Sequence[MetricObservationV2]],
    condition_by_measurement: Mapping[str, str],
) -> tuple[dict[str, float], dict[str, int], dict[str, int]]:
    values_by_band: dict[str, list[float]] = {band: [] for band in _BANDS}
    events_by_band: dict[str, int] = {band: 0 for band in _BANDS}
    training_trackers: set[int] = set()
    for measurement_id in training_ids:
        prediction = predictions[measurement_id]
        tracker_id = int(prediction["tracker_id"])
        if tracker_id in training_trackers:
            raise ValueError("training tracker is reused by multiple measurements")
        training_trackers.add(tracker_id)
        rows = observations_by_tracker.get(tracker_id)
        if not rows:
            raise ValueError("training tracker has no V2 observations")
        band = condition_by_measurement.get(measurement_id)
        if band not in _BANDS:
            raise ValueError("training measurement has no frozen distance band")
        nis = lane._window_nis(prediction, rows)
        if not nis:
            raise ValueError("training tracker has no finite physical-window NIS")
        events_by_band[band] += 1
        values_by_band[band].extend(nis)
    scales: dict[str, float] = {}
    for band in _BANDS:
        if events_by_band[band] < 9 or len(values_by_band[band]) < 100:
            raise ValueError(f"distance band {band} lacks the frozen training sample count")
        scales[band] = lane.lane_tail_scale(values_by_band[band])
    return scales, events_by_band, {band: len(values) for band, values in values_by_band.items()}


def _scale_observations(
    observations: Sequence[MetricObservationV2],
    measurement_ids: Sequence[str],
    predictions: Mapping[str, Mapping[str, Any]],
    condition_by_measurement: Mapping[str, str],
    scales: Mapping[str, float],
) -> tuple[MetricObservationV2, ...]:
    tracker_bands: dict[int, str] = {}
    for measurement_id in measurement_ids:
        tracker_id = int(predictions[measurement_id]["tracker_id"])
        if tracker_id in tracker_bands:
            raise ValueError("fixed-queue tracker is reused by multiple measurements")
        band = condition_by_measurement.get(measurement_id)
        if band not in _BANDS:
            raise ValueError("fixed-queue measurement has no frozen distance band")
        tracker_bands[tracker_id] = band
    scaled: list[MetricObservationV2] = []
    for row in observations:
        band = tracker_bands.get(row.tracker_id)
        if band is None:
            scaled.append(row)
            continue
        scale = lane._finite(scales.get(band), f"scale for distance band {band}")
        covariance = row.world_covariance_m2
        scaled.append(
            replace(
                row,
                world_covariance_m2=(
                    (float(covariance[0][0]) * scale, float(covariance[0][1]) * scale),
                    (float(covariance[1][0]) * scale, float(covariance[1][1]) * scale),
                ),
            )
        )
    return tuple(scaled)


def _load_lane_tail_comparator(config: GeometryTailScaleConfig) -> dict[str, Mapping[str, Any]]:
    content = lane._read_verified(config.lane_tail_audit_path, config.lane_tail_audit_sha256)
    audit = lane._json_payload(content, "lane-tail comparator audit")
    if (
        audit.get("artifact_kind") != "utfpr_set01_lane_tail_scale_audit"
        or audit.get("dataset_id") != "utfpr"
        or audit.get("set_id") != "Set01"
        or audit.get("split") != "dev"
        or audit.get("experiment_id") != _LANE_TAIL_EXPERIMENT_ID
        or audit.get("fixed_denominator") != lane._DENOMINATOR
        or audit.get("measurement_ids_hash") != lane._MEASUREMENT_IDS_HASH
        or audit.get("selection_eligible") is not False
        or audit.get("may_trigger_set03") is not False
    ):
        raise ValueError("lane-tail comparator identity differs from the frozen protocol")
    point_metrics = lane._mapping(audit.get("point_metrics"), "lane-tail point metrics")
    point = lane._mapping(point_metrics.get(_LANE_TAIL_EXPERIMENT_ID), "lane-tail treatment")
    diagnostics = lane._mapping(audit.get("nis_diagnostics"), "lane-tail NIS diagnostics")
    nis = lane._mapping(diagnostics.get("overall"), "lane-tail overall NIS")
    return {"point": point, "nis": nis}


def _replacement_gate(
    treatment_point: Mapping[str, object],
    treatment_nis: Mapping[str, object],
    comparator: Mapping[str, Mapping[str, Any]],
) -> dict[str, object]:
    point = comparator["point"]
    nis = comparator["nis"]
    checks = {
        "mae_not_above_lane_tail_scale": lane._required_metric(treatment_point, "mae_kmh")
        <= lane._required_metric(point, "mae_kmh"),
        "rmse_not_above_lane_tail_scale": lane._required_metric(treatment_point, "rmse_kmh")
        <= lane._required_metric(point, "rmse_kmh"),
        "coverage_not_below_lane_tail_scale": lane._required_metric(treatment_point, "coverage")
        >= lane._required_metric(point, "coverage"),
        "overall_nis_p95_not_above_lane_tail_scale": lane._required_metric(treatment_nis, "p95")
        <= lane._required_metric(nis, "p95"),
        "overall_nis_tail_not_above_lane_tail_scale": lane._required_metric(
            treatment_nis, "above_9_21_ratio"
        )
        <= lane._required_metric(nis, "above_9_21_ratio"),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _distance_band_nis_gate(values_by_band: Mapping[str, Sequence[float]]) -> dict[str, object]:
    summaries = {band: lane._nis_summary(values_by_band.get(band, ())) for band in _BANDS}
    checks: dict[str, bool] = {}
    for band, summary in summaries.items():
        p95 = lane._optional_metric(summary, "p95")
        tail = lane._optional_metric(summary, "above_9_21_ratio")
        checks[f"{band}_p95_not_above_5_99"] = p95 is not None and p95 <= 5.99
        checks[f"{band}_tail_not_above_1_percent"] = tail is not None and tail <= 0.01
    return {"passed": all(checks.values()), "checks": checks, "summaries": summaries}


def _verify_file_snapshot(snapshot: Mapping[str, object]) -> None:
    for raw_path, expected_hash in snapshot.items():
        path = Path(raw_path)
        if (
            not isinstance(expected_hash, str)
            or not path.is_file()
            or sha256_file(path) != expected_hash
        ):
            raise ValueError(f"input changed during the experiment: {path}")


def run_set01_geometry_tail_scale(config_path: Path, repo_root: Path) -> Path:
    config = load_geometry_tail_scale_config(config_path, repo_root)
    if config.output_path.exists():
        raise FileExistsError(config.output_path)
    comparator = _load_lane_tail_comparator(config)
    _source_bytes, source_manifest, candidate_metrics, block_metrics = lane._verify_static_inputs(
        config
    )
    development = lane._development_source_config(config, source_manifest)
    dataset_paths = (
        config.config_path,
        *(config.development_dir / filename for filename in lane._SOURCE_FILES.values()),
        development.bundle_manifest_path,
        config.truth_events_path,
        development.associations_path,
        config.metric_cache_path / "metric_cache_manifest.json",
        config.metric_cache_path / "metric_observations.jsonl",
        config.point_calibration_path,
        config.lane_tail_audit_path,
    )
    provenance = repository_provenance(
        config.repo_root,
        config={
            "config_sha256": config.config_sha256,
            "experiment_id": _EXPERIMENT_ID,
            "fixed_denominator": lane._DENOMINATOR,
        },
        dataset_paths=dataset_paths,
        observation_cache_hash=config.metric_cache_hash,
        command=(
            "PYTHONPATH=backend uv run --locked python -m "
            "ops.evidence.utfpr.geometry_tail_scale_run "
            f"--config {config.config_path} --repo-root {config.repo_root}"
        ),
        random_seed=0,
    )
    dataset_snapshot = lane._mapping(provenance.get("dataset_file_hashes"), "dataset file hashes")
    if set(dataset_snapshot) != {str(path) for path in dataset_paths}:
        raise ValueError("provenance snapshot does not cover every frozen input")
    expected_file_hashes = {
        str(config.config_path): config.config_sha256,
        **{
            str(config.development_dir / filename): config.source_hashes[key]
            for key, filename in lane._SOURCE_FILES.items()
        },
        str(development.bundle_manifest_path): development.bundle_manifest_sha256,
        str(config.truth_events_path): config.truth_events_sha256,
        str(config.point_calibration_path): config.point_calibration_sha256,
        str(config.lane_tail_audit_path): config.lane_tail_audit_sha256,
    }
    if any(
        dataset_snapshot.get(path) != expected for path, expected in expected_file_hashes.items()
    ):
        raise ValueError("provenance snapshot differs from a frozen input hash")
    dependency_lock_hash = provenance.get("dependency_lock_hash")
    if not isinstance(dependency_lock_hash, str):
        raise ValueError("dependency lock hash is required")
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
        freeze_association_windows(truths, associations), cache.observations
    )
    if (
        queue.eligible_truth_count != 101
        or queue.frozen_associated_count != 78
        or queue.structure_eligible_count != lane._DENOMINATOR
        or queue.measurement_ids_hash != lane._MEASUREMENT_IDS_HASH
    ):
        raise ValueError("rebuilt Set01 structure queue differs from frozen 101/78/72 protocol")
    structural_predictions = lane._structural_predictions(queue)
    observations_by_tracker = lane._observations_by_tracker(cache.observations)
    for measurement_id, prediction in structural_predictions.items():
        tracker_id = int(prediction["tracker_id"])
        rows = observations_by_tracker.get(tracker_id, ())
        structural_predictions[measurement_id] = {
            **prediction,
            "lane_id": lane._window_lane(
                rows, {**prediction, "lane_id": rows[0].lane_id if rows else None}
            ),
        }
    condition_by_measurement = _conditions_by_measurement(
        structural_predictions,
        observations_by_tracker,
        config.distance_thresholds_m,
    )
    folds = lane._source_folds(block_metrics, structural_predictions)
    candidate = next(
        item for item in development_candidates() if item.candidate_id == lane._SOURCE_CANDIDATE_ID
    )
    if (
        candidate.kind.value != "kalman"
        or candidate.q_low != 0.20
        or candidate.velocity_initialization != "zero"
        or candidate.gap_fill_source_frames != 0
    ):
        raise ValueError("frozen geometry-tail candidate is not kalman q0.20 zero")

    fold_evaluations: list[CandidateOOFEvaluation] = []
    validation_blocks: list[str] = []
    validation_measurements: set[str] = set()
    fold_audits: list[dict[str, object]] = []
    overall_nis: list[float] = []
    nis_by_block: dict[str, list[float]] = defaultdict(list)
    nis_by_band: dict[str, list[float]] = defaultdict(list)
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
        lane.validate_fold_tracker_isolation(training_trackers, validation_trackers)
        scales, training_event_counts, training_innovation_counts = _fit_fold_scales(
            training_ids,
            structural_predictions,
            observations_by_tracker,
            condition_by_measurement,
        )
        scaled_observations = _scale_observations(
            cache.observations,
            tuple(structural_predictions),
            structural_predictions,
            condition_by_measurement,
            scales,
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
            band = condition_by_measurement[measurement_id]
            values = lane._window_nis(
                structure,
                observations_by_tracker[tracker_id],
                covariance_scale=scales[band],
            )
            if not values:
                raise ValueError("validation tracker has no finite scaled physical-window NIS")
            fold_nis.extend(values)
            overall_nis.extend(values)
            nis_by_block[block_id].extend(values)
            nis_by_band[band].extend(values)
        fold_audits.append(
            {
                "validation_block": block_id,
                "training_measurement_ids": list(training_ids),
                "validation_measurement_ids": list(validation_ids),
                "distance_band_scales": dict(sorted(scales.items())),
                "training_event_counts_by_distance_band": dict(
                    sorted(training_event_counts.items())
                ),
                "training_innovation_counts_by_distance_band": dict(
                    sorted(training_innovation_counts.items())
                ),
                "scale_at_bound_counts": {
                    "minimum": sum(value == lane._MIN_SCALE for value in scales.values()),
                    "maximum": sum(value == lane._MAX_SCALE for value in scales.values()),
                },
                "validation_nis": lane._nis_summary(fold_nis),
            }
        )

    if validation_measurements != set(structural_predictions):
        raise ValueError("blocked folds do not cover the fixed 72-event queue")
    evaluation = lane._combine_fold_evaluations(
        queue,
        fold_evaluations,
        validation_blocks,
        diagnostic_kind="fold_consistent_geometry_tail_scale_resubstitution_diagnostic",
    )
    baseline_pooled, baseline_blocks = lane._baseline_metrics(candidate_metrics, block_metrics)
    point_gate = lane._metric_gate(
        evaluation.pooled_metrics,
        evaluation.block_metrics,
        baseline_pooled,
        baseline_blocks,
    )
    overall_nis_summary = lane._nis_summary(overall_nis)
    nis_gate = lane._nis_gate(overall_nis_summary)
    band_nis_gate = _distance_band_nis_gate(nis_by_band)
    replacement_gate = _replacement_gate(
        evaluation.pooled_metrics,
        overall_nis_summary,
        comparator,
    )
    hypothesis_passed = all(
        gate["passed"] is True for gate in (point_gate, nis_gate, band_nis_gate, replacement_gate)
    )

    audit = {
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_geometry_tail_scale_audit",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "claim_scope": config.claim_scope,
        "experiment_id": _EXPERIMENT_ID,
        "fixed_denominator": lane._DENOMINATOR,
        "eligible_truth_count": 101,
        "frozen_associated_count": 78,
        "measurement_ids_hash": lane._MEASUREMENT_IDS_HASH,
        "conditioning": {
            "feature": "median_world_y_m_inclusive_window",
            "thresholds_m": list(config.distance_thresholds_m),
            "boundary_rule": "less_or_equal",
        },
        "folds": fold_audits,
        "point_metrics": {
            "baseline_regression": dict(baseline_pooled),
            _LANE_TAIL_EXPERIMENT_ID: dict(comparator["point"]),
            _EXPERIMENT_ID: dict(evaluation.pooled_metrics),
            "treatment_blocks": dict(evaluation.block_metrics),
            "baseline_blocks": dict(baseline_blocks),
        },
        "nis_diagnostics": {
            "overall": overall_nis_summary,
            "lane_tail_comparator": dict(comparator["nis"]),
            "by_validation_block": {
                key: lane._nis_summary(value) for key, value in sorted(nis_by_block.items())
            },
            "by_distance_band": {
                key: lane._nis_summary(value) for key, value in sorted(nis_by_band.items())
            },
        },
        "gates": {
            "point": point_gate,
            "nis": nis_gate,
            "distance_band_nis": band_nis_gate,
            "replacement": replacement_gate,
            "hypothesis_passed": hypothesis_passed,
        },
        "selection_eligible": False,
        "may_trigger_set03": False,
        "promotion_reason": "sequential_set01_only_hypothesis_requires_review",
    }
    stratified = _stratified_payload(development, queue, cache.observations, (evaluation,))
    payloads = {
        "audit.json": lane._json_bytes(audit),
        "predictions.jsonl": lane._oof_predictions_payload(evaluation),
        "stratified_metrics.json": lane._json_bytes(stratified),
    }
    output_hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()
    }
    manifest = {
        **provenance,
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_geometry_tail_scale",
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
            "lane_tail_audit_sha256": config.lane_tail_audit_sha256,
        },
        "fixed_denominator": lane._DENOMINATOR,
        "measurement_ids_hash": lane._MEASUREMENT_IDS_HASH,
        "hypothesis_passed": hypothesis_passed,
        "selection_eligible": False,
        "may_trigger_set03": False,
        "output_hashes": output_hashes,
    }
    _verify_file_snapshot(dataset_snapshot)
    if sha256_file(config.repo_root / "uv.lock") != dependency_lock_hash:
        raise ValueError("dependency lock changed during the experiment")
    lane._publish_outputs(
        config.output_path,
        {**payloads, "manifest.json": lane._json_bytes(manifest)},
    )
    return config.output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the preregistered Set01 geometry-conditioned tail covariance audit."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[4],
    )
    args = parser.parse_args(argv)
    print(run_set01_geometry_tail_scale(args.config, args.repo_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
