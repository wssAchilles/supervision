from __future__ import annotations

import json
import math
import shutil
import stat
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_associations_csv,
    load_truth_events_csv,
    repository_provenance,
    sha256_file,
)
from ops.evidence.utfpr.evaluation_queue import (
    build_structure_evaluation_queue,
    freeze_association_windows,
)
from ops.evidence.utfpr.locked_test.publisher import publish_directory_noreplace
from ops.evidence.utfpr.metric_development.runner import (
    _artifact_lane_affines,
    _validate_point_calibration_source,
    _verify_local_asset_receipt,
    stage_isolated_candidates,
)
from ops.evidence.utfpr.metric_observation_cache.io import load_metric_observation_cache
from ops.evidence.utfpr.metric_replay import replay_metric_observations_v2
from ops.evidence.utfpr.tuning_run.point_calibration import load_point_calibration_artifact

from .contracts import (
    H5IntervalRegressionConfig,
    h5_candidate_specs,
    load_h5_interval_regression_config,
)
from .estimation import H5RawPrediction, predict_h5_raw_candidate
from .evaluation import (
    H5CandidateEvaluation,
    adjudicate_h5,
    aggregate_wls_residuals,
    build_stratified_point_metrics,
    cluster_bootstrap_metrics,
    evaluate_h5_candidate,
)

_CACHE_ROWS_NAME = "metric_observations.jsonl"
_CACHE_MANIFEST_NAME = "metric_cache_manifest.json"
_OUTPUT_NAMES = (
    "historical_interval_audit.json",
    "structure_queue.json",
    "predictions.jsonl",
    "candidate_metrics.json",
    "block_metrics.json",
    "stratified_metrics.json",
    "residual_diagnostics.json",
    "interval_calibration.json",
    "lineage_audit.json",
    "ledger.json",
    "manifest.json",
)
_H5_SPEED_SOURCES = {
    "baseline_regression": "raw_position",
    "interval_ols_stage_isolated": "interval_regression_ols",
    "interval_huber_delta0.2": "interval_regression_huber",
    "h5_covariance_wls_floor0.01": "interval_regression_covariance_wls",
}
_EVENT_RESIDUAL_CONTRACT = {
    "fit_unit": "measurement_event",
    "residual": "e_i=z_i-(beta_0+beta_1*t_i)",
    "q_event": "sum_i(e_i^2/v_i)",
    "degrees_of_freedom": "n_event-2",
    "known_covariance": True,
}
_BLOCK_AGGREGATION_CONTRACT = {
    "aggregation": "sum_event_q_and_degrees_of_freedom",
    "pooled_refit_forbidden": True,
    "block_ids": ["D0", "D1", "D2", "D3"],
    "pooled_q": "sum_block_q",
    "pooled_degrees_of_freedom": "sum_block_degrees_of_freedom",
}


def run_set01_h5(
    config_path: Path,
    *,
    repo_root: Path,
    command: str = "",
) -> dict[str, object]:
    config = load_h5_interval_regression_config(config_path, repo_root)
    assets = _preflight_assets(config)
    truth_events = load_truth_events_csv(assets["truth_events_path"])
    associations = load_ground_truth_associations_csv(assets["associations_path"])
    cache_artifact = load_metric_observation_cache(
        assets["metric_cache_path"],
        expected_metric_cache_hash=_text(config.inputs, "metric_cache_hash"),
    )
    observations = tuple(cache_artifact.observations)
    cache_manifest = dict(cache_artifact.manifest)
    point_artifact = load_point_calibration_artifact(
        assets["point_calibration_path"],
        expected_sha256=_text(config.inputs, "point_calibration_sha256"),
        expected_artifact_hash=_text(config.inputs, "point_calibration_hash"),
    )
    _validate_point_calibration_source(point_artifact, cache_manifest)
    lane_affines = _artifact_lane_affines(point_artifact)

    frozen = freeze_association_windows(truth_events, associations)
    queue = build_structure_evaluation_queue(frozen, observations)
    _require_queue_counts(config, queue)
    if not queue.eligible_windows:
        raise ValueError("H5 Set01 queue is empty")
    clips = {window.clip for window in queue.eligible_windows}
    cameras = {window.camera_id for window in queue.eligible_windows}
    if len(clips) != 1 or len(cameras) != 1:
        raise ValueError("H5 runner requires one frozen Set01 clip and camera")

    baseline_candidate = next(
        candidate
        for candidate in stage_isolated_candidates()
        if candidate.candidate_id == "baseline_regression"
    )
    replay = replay_metric_observations_v2(
        observations,
        profile=baseline_candidate.profile(),
        lane_affines=lane_affines,
        point_calibration_hash=_text(config.inputs, "point_calibration_hash"),
        clip=next(iter(clips)),
        camera_id=next(iter(cameras)),
        tuning=baseline_candidate.replay_tuning(),
        speed_source_policy="raw_position",
    )
    candidate_predictions: dict[str, tuple[H5RawPrediction, ...]] = {}
    for candidate in h5_candidate_specs():
        candidate_predictions[candidate.candidate_id] = predict_h5_raw_candidate(
            queue,
            observations,
            candidate=candidate,
            point_calibration_hash=_text(config.inputs, "point_calibration_hash"),
            baseline_reports=replay.reports
            if candidate.candidate_id == "baseline_regression"
            else None,
        )

    evaluations = tuple(
        evaluate_h5_candidate(queue, candidate_predictions[candidate.candidate_id], truth_events)
        for candidate in h5_candidate_specs()
    )
    thresholds = config.stratification_protocol
    stratified = build_stratified_point_metrics(
        queue,
        observations,
        evaluations,
        distance_thresholds_m=_threshold_pair(thresholds, "distance_thresholds_m"),
        track_age_thresholds_source_frames=_threshold_pair(
            thresholds, "track_age_thresholds_source_frames"
        ),
    )
    h5_predictions = candidate_predictions["h5_covariance_wls_floor0.01"]
    residual = aggregate_wls_residuals(h5_predictions)
    adjudication = adjudicate_h5(evaluations, residual, stratified)

    bootstrap = {
        evaluation.candidate_id: cluster_bootstrap_metrics(evaluation.oof_predictions)
        for evaluation in evaluations
    }
    candidate_metrics = {
        evaluation.candidate_id: {
            "point": _jsonable(evaluation.point_metrics),
            "interval": _jsonable(evaluation.interval_metrics),
            "bootstrap": _jsonable(bootstrap[evaluation.candidate_id]),
        }
        for evaluation in evaluations
    }
    block_metrics = {
        evaluation.candidate_id: _jsonable(evaluation.block_metrics) for evaluation in evaluations
    }
    interval_calibration = {
        evaluation.candidate_id: {
            "folds": _jsonable([asdict(fold) for fold in evaluation.folds]),
            "bootstrap": _jsonable(bootstrap[evaluation.candidate_id]),
        }
        for evaluation in evaluations
    }
    lineage = _lineage_audit(candidate_predictions, replay)
    historical_audit = _historical_interval_audit(config, evaluations, queue)
    structure_payload = _structure_mapping(queue)
    truth_window_hash = canonical_hash(
        [
            _jsonable(asdict(truth))
            for truth in sorted(truth_events, key=lambda row: row.measurement_id)
            if truth.measurement_id in {window.measurement_id for window in queue.eligible_windows}
        ]
    )

    output_payloads: dict[str, object] = {
        "historical_interval_audit.json": historical_audit,
        "structure_queue.json": structure_payload,
        "predictions.jsonl": _prediction_lines(candidate_predictions),
        "candidate_metrics.json": candidate_metrics,
        "block_metrics.json": block_metrics,
        "stratified_metrics.json": _jsonable(stratified),
        "residual_diagnostics.json": _jsonable(residual),
        "interval_calibration.json": interval_calibration,
        "lineage_audit.json": lineage,
    }
    output_parent = config.output_path.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    if config.output_path.exists():
        raise FileExistsError(f"H5 output already exists: {config.output_path}")
    staging = Path(tempfile.mkdtemp(prefix=".set01_h5_interval_", dir=output_parent))
    try:
        for name, payload in output_payloads.items():
            if name == "predictions.jsonl":
                (staging / name).write_bytes(cast(bytes, payload))
            else:
                (staging / name).write_bytes(_json_bytes(payload))
        pre_ledger_hashes = {name: sha256_file(staging / name) for name in output_payloads}
        ledger = {
            "schema_version": 1,
            "artifact_kind": "utfpr_set01_h5_interval_regression_ledger",
            "candidate_ids": [candidate.candidate_id for candidate in h5_candidate_specs()],
            "candidate_grid_hash": _text(config.candidate_protocol, "candidate_grid_hash"),
            "queue_hash": queue.measurement_ids_hash,
            "truth_window_hash": truth_window_hash,
            "pre_ledger_output_hashes": pre_ledger_hashes,
            **dict(adjudication),
        }
        (staging / "ledger.json").write_bytes(_json_bytes(ledger))
        output_hashes = {
            name: sha256_file(staging / name) for name in (*output_payloads.keys(), "ledger.json")
        }
        manifest = _manifest(
            config,
            queue,
            cache_manifest,
            replay,
            candidate_predictions,
            evaluations,
            adjudication,
            output_hashes,
            truth_window_hash,
            canonical_hash(historical_audit),
            command,
        )
        (staging / "manifest.json").write_bytes(_json_bytes(manifest))
        if tuple(sorted(path.name for path in staging.iterdir())) != tuple(sorted(_OUTPUT_NAMES)):
            raise ValueError("H5 output filename set differs from the frozen contract")
        publish_directory_noreplace(staging, config.output_path)
        staging = None  # type: ignore[assignment]
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)
    return {
        "output_path": str(config.output_path),
        "promotion_status": adjudication["promotion_status"],
        "may_trigger_set03": adjudication["may_trigger_set03"],
        "retained_winner_candidate_id": adjudication["retained_winner_candidate_id"],
        "output_hashes": output_hashes,
    }


def _preflight_assets(config: H5IntervalRegressionConfig) -> dict[str, Path]:
    inputs = config.inputs
    paths: dict[str, Path] = {}
    for field_name in (
        "bundle_manifest_path",
        "truth_events_path",
        "associations_path",
        "point_calibration_path",
        "local_asset_receipt_path",
    ):
        paths[field_name] = _safe_input_path(
            config.repo_root,
            _text(inputs, field_name),
            field_name,
            directory=False,
        )
    paths["metric_cache_path"] = _safe_input_path(
        config.repo_root,
        _text(inputs, "metric_cache_path"),
        "metric_cache_path",
        directory=True,
    )
    _verify_file_hash(paths["bundle_manifest_path"], _text(inputs, "bundle_manifest_sha256"))
    _verify_file_hash(paths["truth_events_path"], _text(inputs, "truth_events_sha256"))
    _verify_file_hash(paths["associations_path"], _text(inputs, "associations_sha256"))
    _verify_file_hash(paths["point_calibration_path"], _text(inputs, "point_calibration_sha256"))
    _verify_file_hash(
        paths["local_asset_receipt_path"], _text(inputs, "local_asset_receipt_sha256")
    )
    cache_manifest_path = _safe_child(paths["metric_cache_path"], _CACHE_MANIFEST_NAME)
    cache_rows_path = _safe_child(paths["metric_cache_path"], _CACHE_ROWS_NAME)
    _verify_file_hash(cache_manifest_path, _text(inputs, "metric_cache_manifest_sha256"))
    _verify_file_hash(cache_rows_path, _text(inputs, "metric_observation_rows_sha256"))
    adapter = SimpleNamespace(
        local_asset_receipt_path=paths["local_asset_receipt_path"],
        local_asset_set_hash=_text(inputs, "local_asset_set_hash"),
        primary_candidate_id="h5_covariance_wls_floor0.01",
        repo_root=config.repo_root,
    )
    _verify_local_asset_receipt(cast(Any, adapter))
    if association_artifact_hash(paths["associations_path"]) != _text(
        inputs, "association_artifact_hash"
    ):
        raise ValueError("association artifact hash differs from H5 contract")
    return paths


def _safe_input_path(repo_root: Path, raw: str, label: str, *, directory: bool) -> Path:
    folded = raw.casefold().replace("\\", "/")
    if any(marker in folded for marker in ("set02", "set03", "set04", "set05", "locked")):
        raise ValueError(f"{label} references a forbidden UTFPR namespace")
    relative = Path(raw)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be a relative path without traversal")
    current = repo_root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{label} contains a symbolic link")
    if directory:
        if not current.is_dir():
            raise ValueError(f"{label} must be a directory")
    elif not current.is_file() or stat.S_ISLNK(current.stat().st_mode):
        raise ValueError(f"{label} must be a regular file")
    return current


def _safe_child(parent: Path, name: str) -> Path:
    path = parent / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"cache child is not a regular file: {name}")
    return path


def _verify_file_hash(path: Path, expected: str) -> None:
    if sha256_file(path) != expected:
        raise ValueError(f"asset SHA256 mismatch: {path}")


def _require_queue_counts(config: H5IntervalRegressionConfig, queue: Any) -> None:
    expected = config.fixed_queue
    if (
        queue.eligible_truth_count != expected["eligible_truth_count"]
        or queue.frozen_associated_count != expected["frozen_associated_count"]
        or queue.structure_eligible_count != expected["common_cohort_count"]
        or queue.measurement_ids_hash != expected["measurement_ids_hash"]
    ):
        raise ValueError("H5 structure queue differs from the frozen 101/78/72 contract")


def _structure_mapping(queue: Any) -> dict[str, object]:
    return {
        "eligible_truth_count": queue.eligible_truth_count,
        "frozen_associated_count": queue.frozen_associated_count,
        "common_cohort_count": queue.structure_eligible_count,
        "measurement_ids_hash": queue.measurement_ids_hash,
        "windows": [_jsonable(asdict(window)) for window in queue.eligible_windows],
        "exclusions": [_jsonable(asdict(item)) for item in queue.exclusions],
        "fixed_conditions": _jsonable(queue.fixed_conditions),
    }


def _prediction_lines(
    predictions: Mapping[str, tuple[H5RawPrediction, ...]],
) -> bytes:
    lines = []
    for candidate_id in sorted(predictions):
        for prediction in sorted(predictions[candidate_id], key=lambda row: row.measurement_id):
            lines.append(
                json.dumps(
                    _jsonable(prediction.to_mapping()),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _lineage_audit(
    predictions: Mapping[str, tuple[H5RawPrediction, ...]],
    replay: Any,
) -> dict[str, object]:
    candidates: dict[str, object] = {}
    for candidate_id, rows in sorted(predictions.items()):
        statuses: dict[str, int] = {}
        uncertainty: dict[str, int] = {}
        source_counts = _source_counts(rows)
        for row in rows:
            statuses[row.status] = statuses.get(row.status, 0) + 1
            uncertainty[row.uncertainty_status] = uncertainty.get(row.uncertainty_status, 0) + 1
        candidates[candidate_id] = {
            "status_counts": dict(sorted(statuses.items())),
            "uncertainty_status_counts": dict(sorted(uncertainty.items())),
            "speed_source_counts": dict(sorted(source_counts.items())),
            "source_completeness_counts": _source_completeness(rows),
            "raw_prediction_hash": canonical_hash(
                [
                    _jsonable(row.to_mapping())
                    for row in sorted(rows, key=lambda row: row.measurement_id)
                ]
            ),
        }
    return {
        "speed_lineage_schema_version": replay.speed_lineage_schema_version,
        "stage_boundary_contract_hash": replay.stage_boundary_contract_hash,
        "candidates": candidates,
        "truth_used_before_this_artifact": False,
    }


def _source_counts(rows: Iterable[H5RawPrediction]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        for source, count in row.speed_source_counts.items():
            counts[source] = counts.get(source, 0) + count
    return dict(sorted(counts.items()))


def _source_completeness(rows: Iterable[H5RawPrediction]) -> dict[str, int]:
    frozen = tuple(rows)
    return {
        "prediction_rows": len(frozen),
        "predictions_with_source": sum(bool(row.speed_source_counts) for row in frozen),
        "selected_source_frames": sum(sum(row.speed_source_counts.values()) for row in frozen),
        "rows_without_source": sum(not row.speed_source_counts for row in frozen),
    }


def _historical_interval_audit(
    config: H5IntervalRegressionConfig,
    evaluations: Iterable[H5CandidateEvaluation],
    queue: Any,
) -> dict[str, object]:
    return {
        "status": "historical_exploratory_not_comparable",
        "reason": "old interval numbers used a different candidate and OOF contract",
        "old_candidate_grid_hash": _text(
            config.candidate_protocol, "legacy_27_candidate_grid_hash"
        ),
        "old_candidate_grid_hash_scope": "legacy_27_candidate_grid",
        "new_candidate_namespace": _text(config.candidate_protocol, "namespace"),
        "legacy_27_candidate_grid_hash": _text(
            config.candidate_protocol, "legacy_27_candidate_grid_hash"
        ),
        "legacy_19_candidate_grid_hash": _text(
            config.candidate_protocol, "legacy_19_candidate_grid_hash"
        ),
        "point_calibration_hash": _text(config.inputs, "point_calibration_hash"),
        "queue_hash": queue.measurement_ids_hash,
        "oof_fold_contract_hash": canonical_hash(_jsonable(config.fold_protocol)),
        "uncertainty_formula_hash": canonical_hash(_jsonable(config.residual_protocol)),
        "current_candidates": [evaluation.candidate_id for evaluation in evaluations],
        "historical_ols_mae_kmh": 0.682315,
        "historical_ols_rmse_kmh": 0.924291,
        "historical_huber_mae_kmh": 0.685842,
        "historical_huber_rmse_kmh": 0.923349,
    }


def _manifest(
    config: H5IntervalRegressionConfig,
    queue: Any,
    cache_manifest: Mapping[str, object],
    replay: Any,
    predictions: Mapping[str, tuple[H5RawPrediction, ...]],
    evaluations: Iterable[H5CandidateEvaluation],
    adjudication: Mapping[str, object],
    output_hashes: Mapping[str, str],
    truth_window_hash: str,
    historical_audit_hash: str,
    command: str,
) -> dict[str, object]:
    candidate_protocol = config.candidate_protocol
    evaluation_rows = tuple(evaluations)
    calibration_hash = canonical_hash(
        [_jsonable(asdict(fold)) for evaluation in evaluation_rows for fold in evaluation.folds]
    )
    oof_affine_hash = canonical_hash(
        [
            {
                "candidate_id": fold.candidate_id,
                "validation_block": fold.validation_block,
                "oof_affine_parameters_hash": fold.oof_affine_parameters_hash,
            }
            for evaluation in evaluation_rows
            for fold in evaluation.folds
        ]
    )
    primary_evaluation = next(
        evaluation
        for evaluation in evaluation_rows
        if evaluation.candidate_id == "h5_covariance_wls_floor0.01"
    )
    provenance = repository_provenance(
        config.repo_root,
        config={"config_sha256": config.config_sha256},
        dataset_paths=(),
        observation_cache_hash=_text(config.inputs, "metric_cache_hash"),
        command=command,
        random_seed=0,
        include_asset_hashes=False,
    )
    return {
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_h5_interval_regression",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "run_id": f"set01_h5_interval_regression_v1_{config.config_sha256[:12]}",
        "candidate_namespace": _text(candidate_protocol, "namespace"),
        "candidate_grid_hash": _text(candidate_protocol, "candidate_grid_hash"),
        "candidate_ids": [candidate.candidate_id for candidate in h5_candidate_specs()],
        "candidate_specs": [_jsonable(asdict(candidate)) for candidate in h5_candidate_specs()],
        "legacy_grid_hashes": {
            "27": _text(candidate_protocol, "legacy_27_candidate_grid_hash"),
            "19": _text(candidate_protocol, "legacy_19_candidate_grid_hash"),
        },
        "configuration_hash": config.config_sha256,
        "fixed_queue": _structure_mapping(queue),
        "observation_cache_hash": _text(config.inputs, "metric_cache_hash"),
        "metric_observation_projection_hash": _text(
            config.inputs, "metric_observation_projection_hash"
        ),
        "association_hash": _text(config.inputs, "association_artifact_hash"),
        "truth_window_hash": truth_window_hash,
        "queue_hash": queue.measurement_ids_hash,
        "structure_measurement_ids_hash": queue.measurement_ids_hash,
        "point_calibration_hash": _text(config.inputs, "point_calibration_hash"),
        "local_asset_receipt_sha256": _text(config.inputs, "local_asset_receipt_sha256"),
        "structural_conditions": _jsonable(config.structural_conditions),
        "stratification_protocol": _jsonable(config.stratification_protocol),
        "speed_lineage_schema_version": replay.speed_lineage_schema_version,
        "stage_boundary_contract_hash": replay.stage_boundary_contract_hash,
        "speed_source_policy": {
            candidate_id: _H5_SPEED_SOURCES[candidate_id]
            for candidate_id in sorted(_H5_SPEED_SOURCES)
        },
        "candidate_final_speed_source": {
            candidate_id: _H5_SPEED_SOURCES[candidate_id]
            for candidate_id in sorted(_H5_SPEED_SOURCES)
        },
        "speed_source_counts": {
            candidate_id: _jsonable(_source_counts(predictions[candidate_id]))
            for candidate_id in sorted(predictions)
        },
        "source_completeness_counts": {
            candidate_id: _source_completeness(predictions[candidate_id])
            for candidate_id in sorted(predictions)
        },
        "uncertainty_model_id": "h5_known_covariance_and_candidate_specific_sigma",
        "covariance_floor_m2": 0.01,
        "uncertainty_formula_hash": canonical_hash(_jsonable(config.residual_protocol)),
        "uncertainty_calibration_split": _text(config.calibration_protocol, "split"),
        "event_residual_contract_hash": canonical_hash(_EVENT_RESIDUAL_CONTRACT),
        "block_aggregation_contract_hash": canonical_hash(_BLOCK_AGGREGATION_CONTRACT),
        "event_residual_contract": _EVENT_RESIDUAL_CONTRACT,
        "block_aggregation_contract": _BLOCK_AGGREGATION_CONTRACT,
        "observation_covariance_assumption": _text(
            candidate_protocol, "observation_covariance_assumption"
        ),
        "oof_fold_contract_hash": canonical_hash(_jsonable(config.fold_protocol)),
        "calibration_hash": calibration_hash,
        "oof_affine_hash": oof_affine_hash,
        "point_success": primary_evaluation.point_metrics.get("success_count"),
        "uncertainty_failure": primary_evaluation.interval_metrics.get("uncertainty_failure_count"),
        "calibration_failure": primary_evaluation.interval_metrics.get("calibration_failure_count"),
        "pre_gate_nis_hash": None,
        "post_gate_nis_hash": None,
        "point_model_status": adjudication["point_model_status"],
        "interval_model_status": adjudication["interval_model_status"],
        "interval_pareto_status": adjudication["interval_pareto_status"],
        "promotion_status": adjudication["promotion_status"],
        "may_trigger_set03": adjudication["may_trigger_set03"],
        "retained_winner_candidate_id": adjudication["retained_winner_candidate_id"],
        "retained_winner_contract_hash": adjudication["retained_winner_contract_hash"],
        "controlled_non_blind_validation": False,
        "historical_set03_exists": True,
        "historical_comparability": "historical_exploratory_not_comparable",
        "historical_interval_audit_hash": historical_audit_hash,
        "set03_accessed": False,
        "set02_set04_set05_accessed": False,
        "output_hashes": dict(sorted(output_hashes.items())),
        "stop_reason": (
            "h5_admitted" if adjudication["promotion_status"] == "admitted" else "h5_not_admitted"
        ),
        "repository_provenance": _jsonable(provenance),
    }


def _text(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"H5 contract field {key} must be a non-empty string")
    return value


def _threshold_pair(mapping: Mapping[str, object], key: str) -> tuple[float, float]:
    value = mapping.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"H5 threshold field {key} must contain exactly two values")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise ValueError(f"H5 threshold field {key} contains a non-numeric value")
    converted = (float(value[0]), float(value[1]))
    if any(not math.isfinite(item) for item in converted):
        raise ValueError(f"H5 threshold field {key} contains a non-finite value")
    return converted


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _jsonable(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(cast(Any, value)))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "value") and isinstance(value.value, str):
        return value.value
    return value


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the frozen UTFPR Set01 H5 evaluation")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    args = parser.parse_args()
    result = run_set01_h5(
        args.config,
        repo_root=args.repo_root,
        command=(
            "PYTHONPATH=backend uv run --locked python -m ops.evidence.utfpr.h5_interval_regression"
        ),
    )
    print(json.dumps(_jsonable(result), ensure_ascii=False, sort_keys=True))
