from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, cast

from ops.evidence.core import (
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
from ops.evidence.utfpr.h5_interval_regression.contracts import (
    load_h5_interval_regression_config,
)
from ops.evidence.utfpr.h5_interval_regression.evaluation import (
    build_stratified_point_metrics,
    cluster_bootstrap_metrics,
)
from ops.evidence.utfpr.h5_interval_regression.runner import (
    _preflight_assets as _h5_preflight_assets,
)
from ops.evidence.utfpr.h5_interval_regression.runner import (
    _require_queue_counts as _h5_require_queue_counts,
)
from ops.evidence.utfpr.h5_interval_regression.runner import (
    _structure_mapping,
)
from ops.evidence.utfpr.locked_test.publisher import publish_directory_noreplace
from ops.evidence.utfpr.metric_observation_cache.io import load_metric_observation_cache

from .calibration import H6_CANDIDATE_ID
from .contracts import (
    H5_BLOCK_METRICS_SHA256,
    H5_CANDIDATE_METRICS_SHA256,
    H5_CONFIG_SHA256,
    H5_MANIFEST_SHA256,
    H5_PREDICTIONS_SHA256,
    H5_STRATIFIED_METRICS_SHA256,
    REQUIRED_OUTPUT_FILES,
    H6PositiveScaleConfig,
    load_h6_positive_scale_config,
)
from .estimation import (
    RAW_PROJECTION_FIELDS,
    assert_raw_prediction_invariance,
    predict_h6_raw_candidate,
)
from .evaluation import (
    H6CandidateEvaluation,
    H6ScientificFeasibilityError,
    adjudicate_h6,
    evaluate_h6_candidate,
    feasibility_negative_adjudication,
)

_RESEARCH_ARTIFACT_NAMES = ("literature_review", "idea_to_code_matrix", "preregistration")


def run_set01_h6(
    config_path: Path,
    *,
    repo_root: Path,
    command: str = "",
) -> dict[str, object]:
    config = load_h6_positive_scale_config(config_path, repo_root)
    research_hashes = _preflight_research_artifacts(config)
    research_hashes_complete = _research_artifact_hashes_complete(research_hashes)
    source_paths = _preflight_sources(config)
    h5_config_path = source_paths["h5_config_path"]
    if sha256_file(h5_config_path) != H5_CONFIG_SHA256:
        raise ValueError("H5 source config SHA256 differs from the frozen contract")
    h5_config = load_h5_interval_regression_config(h5_config_path, repo_root)
    h5_manifest = _read_json(source_paths["h5_manifest_path"])
    h5_assets = _h5_preflight_assets(h5_config)
    truth_events = load_truth_events_csv(h5_assets["truth_events_path"])
    associations = load_ground_truth_associations_csv(h5_assets["associations_path"])
    cache_artifact = load_metric_observation_cache(
        h5_assets["metric_cache_path"],
        expected_metric_cache_hash=str(h5_config.inputs["metric_cache_hash"]),
    )
    observations = tuple(cache_artifact.observations)
    frozen = freeze_association_windows(truth_events, associations)
    queue = build_structure_evaluation_queue(frozen, observations)
    _h5_require_queue_counts(h5_config, queue)
    truth_window_hash = _truth_window_hash(truth_events, queue)
    _verify_h5_lineage_bindings(config, h5_config, h5_manifest, queue, truth_window_hash)
    raw_rows = predict_h6_raw_candidate(
        queue,
        observations,
        point_calibration_hash=str(h5_config.inputs["point_calibration_hash"]),
    )
    reference_rows = _read_reference_ols_rows(source_paths["h5_predictions_path"])
    raw_projection_hash = assert_raw_prediction_invariance(raw_rows, reference_rows)
    try:
        evaluation = evaluate_h6_candidate(queue, raw_rows, truth_events)
    except H6ScientificFeasibilityError as exc:
        adjudication = feasibility_negative_adjudication(str(exc))
        payloads = _feasibility_negative_payloads(
            config,
            queue,
            raw_rows,
            h5_manifest,
            raw_projection_hash,
            truth_window_hash,
            research_hashes,
            str(exc),
        )
        output_hashes = _publish_outputs(
            config.output_path,
            payloads,
            adjudication,
            command,
            repo_root=config.repo_root,
            configuration_hash=config.config_sha256,
        )
        return {
            "output_path": str(config.output_path),
            "promotion_status": "not_admitted",
            "may_trigger_set03": False,
            "retained_winner_candidate_id": "interval_ols_stage_isolated",
            "stop_reason": "feasibility_negative_not_run",
            "output_hashes": output_hashes,
        }
    stratified = build_stratified_point_metrics(
        queue,
        observations,
        (cast(Any, evaluation),),
        distance_thresholds_m=(8.424386653777736, 8.823666832684635),
        track_age_thresholds_source_frames=(0.0, 4.0),
    )
    bootstrap = cluster_bootstrap_metrics(cast(Any, evaluation.oof_predictions))
    control_candidate_metrics = _read_json(source_paths["h5_candidate_metrics_path"])
    control_block_metrics = _read_json(source_paths["h5_block_metrics_path"])
    control_stratified_metrics = _read_json(source_paths["h5_stratified_metrics_path"])
    adjudication = adjudicate_h6(
        evaluation,
        stratified,
        control_candidate_metrics,
        control_block_metrics,
        control_stratified_metrics,
        research_artifact_hashes_complete=research_hashes_complete,
        raw_prediction_invariance_passed=True,
        output_hashes_complete=True,
    )
    payloads = _output_payloads(
        config,
        queue,
        evaluation,
        stratified,
        bootstrap,
        raw_projection_hash,
        raw_rows,
        h5_manifest,
        adjudication,
        truth_window_hash,
        research_hashes,
    )
    output_hashes = _publish_outputs(
        config.output_path,
        payloads,
        adjudication,
        command,
        repo_root=config.repo_root,
        configuration_hash=config.config_sha256,
    )
    return {
        "output_path": str(config.output_path),
        "promotion_status": adjudication["promotion_status"],
        "may_trigger_set03": False,
        "retained_winner_candidate_id": adjudication["retained_winner_candidate_id"],
        "output_hashes": output_hashes,
    }


def _preflight_sources(config: H6PositiveScaleConfig) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for field_name in (
        "h5_config_path",
        "h5_manifest_path",
        "h5_predictions_path",
        "h5_candidate_metrics_path",
        "h5_block_metrics_path",
        "h5_stratified_metrics_path",
    ):
        raw = config.sources[field_name]
        if not isinstance(raw, str):
            raise ValueError(f"H6 source path {field_name} is invalid")
        relative = Path(raw)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"H6 source path {field_name} is not relative")
        path = config.repo_root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"H6 source path {field_name} is not a regular file")
        paths[field_name] = path
    expected = {
        "h5_manifest_path": H5_MANIFEST_SHA256,
        "h5_predictions_path": H5_PREDICTIONS_SHA256,
        "h5_candidate_metrics_path": H5_CANDIDATE_METRICS_SHA256,
        "h5_block_metrics_path": H5_BLOCK_METRICS_SHA256,
        "h5_stratified_metrics_path": H5_STRATIFIED_METRICS_SHA256,
    }
    for field_name, digest in expected.items():
        if sha256_file(paths[field_name]) != digest:
            raise ValueError(f"H6 source artifact SHA256 mismatch: {field_name}")
    return paths


def _preflight_research_artifacts(config: H6PositiveScaleConfig) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for name in _RESEARCH_ARTIFACT_NAMES:
        path_field = f"{name}_path"
        digest_field = f"{name}_sha256"
        raw_path = config.research_gate[path_field]
        expected = config.research_gate[digest_field]
        if not isinstance(raw_path, str) or not isinstance(expected, str):
            raise ValueError(f"H6 research artifact contract is invalid: {name}")
        path = _safe_relative_file(config.repo_root, raw_path, path_field)
        digest = sha256_file(path)
        if digest != expected:
            raise ValueError(f"H6 research artifact SHA256 mismatch: {name}")
        hashes[name] = digest
    return hashes


def _research_artifact_hashes_complete(hashes: Mapping[str, str]) -> bool:
    return tuple(sorted(hashes)) == tuple(sorted(_RESEARCH_ARTIFACT_NAMES)) and all(
        len(digest) == 64 and all(character in "0123456789abcdef" for character in digest)
        for digest in hashes.values()
    )


def _safe_relative_file(repo_root: Path, raw_path: str, label: str) -> Path:
    relative = Path(raw_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be a relative path without traversal")
    current = repo_root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"{label} contains a symbolic link")
    if not current.is_file():
        raise ValueError(f"{label} must be a regular file")
    return current


def _truth_window_hash(truth_events: Iterable[Any], queue: Any) -> str:
    ids = {window.measurement_id for window in queue.eligible_windows}
    return canonical_hash(
        [
            _jsonable(asdict(truth))
            for truth in sorted(truth_events, key=lambda row: row.measurement_id)
            if truth.measurement_id in ids
        ]
    )


def _verify_h5_lineage_bindings(
    config: H6PositiveScaleConfig,
    h5_config: Any,
    h5_manifest: Mapping[str, object],
    queue: Any,
    truth_window_hash: str,
) -> None:
    if h5_manifest.get("promotion_status") != "not_admitted":
        raise ValueError("H5 retained artifact must remain not_admitted")
    frozen = config.frozen_inputs
    for manifest_field, frozen_field in (
        ("association_hash", "association_hash"),
        ("observation_cache_hash", "observation_cache_hash"),
        ("truth_window_hash", "truth_window_hash"),
        ("point_calibration_hash", "point_calibration_hash"),
        ("candidate_grid_hash", "h5_candidate_grid_hash"),
        ("oof_fold_contract_hash", "h5_oof_fold_contract_hash"),
        ("calibration_hash", "h5_calibration_hash"),
        ("retained_winner_contract_hash", "h5_retained_winner_contract_hash"),
    ):
        if h5_manifest.get(manifest_field) != frozen[frozen_field]:
            raise ValueError(f"H5 lineage binding drifted: {manifest_field}")
    if h5_manifest.get("queue_hash") != queue.measurement_ids_hash:
        raise ValueError("H5 queue hash differs from the frozen queue")
    if h5_manifest.get("speed_lineage_schema_version") != frozen["speed_lineage_schema_version"]:
        raise ValueError("H5 speed lineage schema version drifted")
    if h5_manifest.get("stage_boundary_contract_hash") != frozen["stage_boundary_contract_hash"]:
        raise ValueError("H5 stage boundary contract hash drifted")
    speed_policies = h5_manifest.get("speed_source_policy")
    if (
        not isinstance(speed_policies, Mapping)
        or speed_policies.get("interval_ols_stage_isolated") != frozen["speed_source_policy"]
    ):
        raise ValueError("H5 retained OLS speed source policy drifted")
    if truth_window_hash != frozen["truth_window_hash"]:
        raise ValueError("H6 truth window hash differs from the frozen contract")
    input_pairs = (
        ("association_artifact_hash", "association_hash"),
        ("metric_cache_hash", "observation_cache_hash"),
        ("point_calibration_hash", "point_calibration_hash"),
    )
    for h5_field, frozen_field in input_pairs:
        if h5_config.inputs.get(h5_field) != frozen[frozen_field]:
            raise ValueError(f"H5 input binding drifted: {h5_field}")
    if h5_config.candidate_protocol.get("candidate_grid_hash") != frozen["h5_candidate_grid_hash"]:
        raise ValueError("H5 candidate grid hash differs from the frozen contract")
    if _jsonable(h5_config.structural_conditions) != _jsonable(config.structural_conditions):
        raise ValueError("H6 structural conditions differ from H5")
    queue_conditions = queue.fixed_conditions
    for field_name in ("min_samples", "min_span_s", "min_frame_coverage", "max_source_frame_gap"):
        if queue_conditions.get(field_name) != config.structural_conditions[field_name]:
            raise ValueError(f"H6 structural condition drifted: {field_name}")


def _read_reference_ols_rows(path: Path) -> tuple[Mapping[str, object], ...]:
    rows: list[Mapping[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("H5 predictions JSONL row must be an object")
        if value.get("candidate_id") == "interval_ols_stage_isolated":
            rows.append(value)
    if len(rows) != 72:
        raise ValueError("verified H5 retained OLS reference must contain 72 rows")
    return tuple(rows)


def _output_payloads(
    config: H6PositiveScaleConfig,
    queue: Any,
    evaluation: H6CandidateEvaluation,
    stratified: Mapping[str, object],
    bootstrap: Mapping[str, object],
    raw_projection_hash: str,
    raw_rows: Iterable[Any],
    h5_manifest: Mapping[str, object],
    adjudication: Mapping[str, object],
    truth_window_hash: str,
    research_hashes: Mapping[str, str],
) -> dict[str, Any]:
    folds = [asdict(fold) for fold in evaluation.folds]
    raw_predictions = tuple(raw_rows)
    return {
        "structure_queue.json": _structure_mapping(queue),
        "predictions.jsonl": _prediction_lines(evaluation, raw_predictions),
        "point_metrics.json": {
            "candidate_id": H6_CANDIDATE_ID,
            "fixed_denominator": 72,
            "point": evaluation.point_metrics,
        },
        "block_metrics.json": {H6_CANDIDATE_ID: evaluation.block_metrics},
        "stratified_metrics.json": _jsonable(stratified),
        "interval_diagnostics.json": {
            **cast(dict[str, Any], _jsonable(evaluation.interval_diagnostics)),
            "bootstrap": _jsonable(bootstrap),
        },
        "fold_calibrations.json": {"candidate_id": H6_CANDIDATE_ID, "folds": _jsonable(folds)},
        "lineage_audit.json": {
            "candidate_id": H6_CANDIDATE_ID,
            "research_artifact_hashes": dict(research_hashes),
            "research_artifact_hashes_complete": _research_artifact_hashes_complete(
                research_hashes
            ),
            "raw_prediction_projection_sha256": raw_projection_hash,
            "truth_window_hash": truth_window_hash,
            "frozen_inputs": _jsonable(config.frozen_inputs),
            "structural_conditions": _jsonable(config.structural_conditions),
            "positive_scale_contract_hash": canonical_hash(
                _jsonable(config.positive_scale_contract)
            ),
            "fold_protocol_hash": canonical_hash(_jsonable(config.fold_protocol)),
            "uncertainty_contract_hash": canonical_hash(_jsonable(config.interval_diagnostics)),
            "reference_candidate_id": "interval_ols_stage_isolated",
            "truth_used_by_raw_estimator": False,
            "truth_used_for_oof_training": True,
            "source_completeness": {
                "raw_prediction_rows": len(raw_predictions),
                "raw_rows_with_source": sum(
                    bool(row.speed_source_counts) for row in raw_predictions
                ),
                "selected_source_frames": sum(
                    sum(row.speed_source_counts.values()) for row in raw_predictions
                ),
                "oof_rows": len(evaluation.oof_predictions),
                "outer_fold_count": len(evaluation.folds),
                "inner_fold_count": sum(len(fold.inner_folds) for fold in evaluation.folds),
            },
            "set_access": {
                "set01_accessed": True,
                "set03_accessed": False,
                "set02_set04_set05_accessed": False,
                "tumtraf_accessed": False,
                "infra_3drc_accessed": False,
            },
            "scale_application_count": {
                "one": sum(row.scale_application_count == 1 for row in evaluation.oof_predictions),
                "zero": sum(row.scale_application_count == 0 for row in evaluation.oof_predictions),
            },
            "speed_source_policy": config.frozen_inputs["speed_source_policy"],
            "speed_source_counts": _source_counts(raw_predictions),
            "speed_lineage_schema_version": h5_manifest["speed_lineage_schema_version"],
            "stage_boundary_contract_hash": h5_manifest["stage_boundary_contract_hash"],
        },
    }


def _source_counts(rows: Iterable[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        for source, count in row.speed_source_counts.items():
            counts[source] = counts.get(source, 0) + count
    return dict(sorted(counts.items()))


def _feasibility_negative_payloads(
    config: H6PositiveScaleConfig,
    queue: Any,
    raw_rows: Iterable[Any],
    h5_manifest: Mapping[str, object],
    raw_projection_hash: str,
    truth_window_hash: str,
    research_hashes: Mapping[str, str],
    reason: str,
) -> dict[str, Any]:
    rows = tuple(raw_rows)
    not_run = {"status": "feasibility_negative_not_run", "reason": reason}
    point = {
        **not_run,
        "denominator": 72,
        "n": 0,
        "success_count": 0,
        "rejected_count": 0,
        "failed_count": 0,
        "coverage": 0.0,
        "mae_kmh": None,
        "rmse_kmh": None,
        "median_ae_kmh": None,
        "p95_ae_kmh": None,
        "signed_bias_kmh": None,
    }
    return {
        "structure_queue.json": _structure_mapping(queue),
        "predictions.jsonl": _raw_prediction_lines(rows),
        "point_metrics.json": {
            "candidate_id": H6_CANDIDATE_ID,
            "fixed_denominator": 72,
            "point": point,
        },
        "block_metrics.json": {
            H6_CANDIDATE_ID: {
                block_id: {**not_run, "denominator": None} for block_id in ("D0", "D1", "D2", "D3")
            }
        },
        "stratified_metrics.json": {**not_run, "candidate_id": H6_CANDIDATE_ID},
        "interval_diagnostics.json": {
            **not_run,
            "role": "descriptive_not_h6_selection",
            "denominator": 72,
            "uncertainty_failure_count": None,
            "calibration_failure_count": None,
        },
        "fold_calibrations.json": {
            **not_run,
            "candidate_id": H6_CANDIDATE_ID,
            "folds": [],
        },
        "lineage_audit.json": {
            "candidate_id": H6_CANDIDATE_ID,
            "research_artifact_hashes": dict(research_hashes),
            "research_artifact_hashes_complete": _research_artifact_hashes_complete(
                research_hashes
            ),
            "raw_prediction_projection_sha256": raw_projection_hash,
            "truth_window_hash": truth_window_hash,
            "frozen_inputs": _jsonable(config.frozen_inputs),
            "structural_conditions": _jsonable(config.structural_conditions),
            "positive_scale_contract_hash": canonical_hash(
                _jsonable(config.positive_scale_contract)
            ),
            "fold_protocol_hash": canonical_hash(_jsonable(config.fold_protocol)),
            "uncertainty_contract_hash": canonical_hash(_jsonable(config.interval_diagnostics)),
            "reference_candidate_id": "interval_ols_stage_isolated",
            "truth_used_by_raw_estimator": False,
            "truth_used_for_oof_training": False,
            "source_completeness": {
                "raw_prediction_rows": len(rows),
                "raw_rows_with_source": sum(bool(row.speed_source_counts) for row in rows),
                "selected_source_frames": sum(
                    sum(row.speed_source_counts.values()) for row in rows
                ),
                "oof_rows": 0,
                "outer_fold_count": 0,
                "inner_fold_count": 0,
            },
            "set_access": {
                "set01_accessed": True,
                "set03_accessed": False,
                "set02_set04_set05_accessed": False,
                "tumtraf_accessed": False,
                "infra_3drc_accessed": False,
            },
            "scale_application_count": {"one": 0, "zero": len(rows)},
            "speed_source_policy": config.frozen_inputs["speed_source_policy"],
            "speed_source_counts": _source_counts(rows),
            "speed_lineage_schema_version": h5_manifest["speed_lineage_schema_version"],
            "stage_boundary_contract_hash": h5_manifest["stage_boundary_contract_hash"],
        },
    }


def _raw_prediction_lines(rows: Iterable[Any]) -> bytes:
    return (
        "\n".join(
            json.dumps(
                _jsonable(row.to_mapping()),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for row in sorted(rows, key=lambda row: row.measurement_id)
        )
        + "\n"
    ).encode("utf-8")


def _publish_outputs(
    output_path: Path,
    payloads: Mapping[str, Any],
    adjudication: Mapping[str, object],
    command: str,
    *,
    repo_root: Path,
    configuration_hash: str,
) -> dict[str, str]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"H6 output already exists: {output_path}")
    staging = Path(tempfile.mkdtemp(prefix=".set01_h6_positive_scale_", dir=output_path.parent))
    try:
        for name, payload in payloads.items():
            if name == "predictions.jsonl":
                (staging / name).write_bytes(cast(bytes, payload))
            else:
                (staging / name).write_bytes(_json_bytes(payload))
        pre_ledger_hashes = {name: sha256_file(staging / name) for name in payloads}
        ledger = {
            "schema_version": 1,
            "artifact_kind": "utfpr_set01_h6_physical_positive_scale_oof_v1_ledger",
            "candidate_id": H6_CANDIDATE_ID,
            "research_artifact_hashes_complete": payloads["lineage_audit.json"][
                "research_artifact_hashes_complete"
            ],
            "pre_ledger_output_hashes": pre_ledger_hashes,
            **dict(adjudication),
        }
        (staging / "ledger.json").write_bytes(_json_bytes(ledger))
        output_hashes = {
            name: sha256_file(staging / name) for name in (*payloads.keys(), "ledger.json")
        }
        manifest = {
            "schema_version": 1,
            "artifact_kind": "utfpr_set01_h6_physical_positive_scale_oof_v1",
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "split": "dev",
            "candidate_id": H6_CANDIDATE_ID,
            "candidate_namespace": H6_CANDIDATE_ID,
            "configuration_hash": configuration_hash,
            "research_artifact_hashes": payloads["lineage_audit.json"]["research_artifact_hashes"],
            "research_artifact_hashes_complete": payloads["lineage_audit.json"][
                "research_artifact_hashes_complete"
            ],
            "structural_conditions": payloads["lineage_audit.json"]["structural_conditions"],
            "frozen_inputs": payloads["lineage_audit.json"]["frozen_inputs"],
            "h5_status_must_remain": "not_admitted",
            "raw_estimator": "frozen_interval_ols_stage_isolated",
            "calibration_model": "per_lane_positive_scale_through_origin",
            "frozen_point_calibration_parameters_applied": False,
            "point_calibration_role": "lineage_hash_only_not_applied_to_h6_raw_or_final_speed",
            "interval_numeric_diagnostics_only": True,
            "truth_used_by_raw_estimator": False,
            "truth_used_for_oof_training": payloads["lineage_audit.json"][
                "truth_used_for_oof_training"
            ],
            "speed_source_policy": payloads["lineage_audit.json"]["speed_source_policy"],
            "speed_source_counts": payloads["lineage_audit.json"]["speed_source_counts"],
            "speed_lineage_schema_version": payloads["lineage_audit.json"][
                "speed_lineage_schema_version"
            ],
            "stage_boundary_contract_hash": payloads["lineage_audit.json"][
                "stage_boundary_contract_hash"
            ],
            "h5_source_artifact_hashes": {
                "manifest": H5_MANIFEST_SHA256,
                "predictions": H5_PREDICTIONS_SHA256,
                "candidate_metrics": H5_CANDIDATE_METRICS_SHA256,
                "block_metrics": H5_BLOCK_METRICS_SHA256,
                "stratified_metrics": H5_STRATIFIED_METRICS_SHA256,
            },
            "raw_prediction_projection_sha256": payloads["lineage_audit.json"][
                "raw_prediction_projection_sha256"
            ],
            "association_hash": payloads["lineage_audit.json"]["frozen_inputs"]["association_hash"],
            "observation_cache_hash": payloads["lineage_audit.json"]["frozen_inputs"][
                "observation_cache_hash"
            ],
            "truth_window_hash": payloads["lineage_audit.json"]["truth_window_hash"],
            "queue_hash": payloads["structure_queue.json"]["measurement_ids_hash"],
            "structure_measurement_ids_hash": payloads["structure_queue.json"][
                "measurement_ids_hash"
            ],
            "point_calibration_hash": payloads["lineage_audit.json"]["frozen_inputs"][
                "point_calibration_hash"
            ],
            "lane_scale_contract_hash": payloads["lineage_audit.json"][
                "positive_scale_contract_hash"
            ],
            "oof_fold_contract_hash": payloads["lineage_audit.json"]["fold_protocol_hash"],
            "uncertainty_formula_hash": payloads["lineage_audit.json"]["uncertainty_contract_hash"],
            "calibration_hash": canonical_hash(payloads["fold_calibrations.json"]),
            "source_completeness": payloads["lineage_audit.json"]["source_completeness"],
            "set_access": payloads["lineage_audit.json"]["set_access"],
            "fixed_queue": _jsonable(payloads["structure_queue.json"]),
            "point_success": payloads["point_metrics.json"]["point"]["success_count"],
            "uncertainty_failure": payloads["interval_diagnostics.json"][
                "uncertainty_failure_count"
            ],
            "calibration_failure": payloads["interval_diagnostics.json"][
                "calibration_failure_count"
            ],
            "promotion_status": adjudication["promotion_status"],
            "may_trigger_set03": False,
            "retained_winner_candidate_id": adjudication["retained_winner_candidate_id"],
            "stop_reason": adjudication["stop_reason"],
            "output_hashes": dict(sorted(output_hashes.items())),
            "repository_provenance": _jsonable(
                repository_provenance(
                    repo_root,
                    config={"config_sha256": configuration_hash},
                    dataset_paths=(),
                    observation_cache_hash=payloads["lineage_audit.json"]["frozen_inputs"][
                        "observation_cache_hash"
                    ],
                    command=command,
                    random_seed=0,
                    include_asset_hashes=True,
                )
            ),
        }
        (staging / "manifest.json").write_bytes(_json_bytes(manifest))
        if tuple(sorted(path.name for path in staging.iterdir())) != tuple(
            sorted(REQUIRED_OUTPUT_FILES)
        ):
            raise ValueError("H6 output filename set differs from the frozen contract")
        publish_directory_noreplace(staging, output_path)
        staging = None  # type: ignore[assignment]
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)
    return output_hashes


def _prediction_lines(
    evaluation: H6CandidateEvaluation,
    raw_rows: Iterable[Any],
) -> bytes:
    raw_by_id = {row.measurement_id: row for row in raw_rows}
    oof_ids = {row.measurement_id for row in evaluation.oof_predictions}
    if set(raw_by_id) != oof_ids:
        raise ValueError("H6 raw and OOF prediction IDs differ")
    return (
        "\n".join(
            json.dumps(
                _jsonable(_output_prediction_mapping(raw_by_id[row.measurement_id], row)),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for row in sorted(evaluation.oof_predictions, key=lambda row: row.measurement_id)
        )
        + "\n"
    ).encode("utf-8")


def _output_prediction_mapping(raw: Any, oof: Any) -> dict[str, object]:
    oof_payload = oof.to_mapping()
    oof_payload["oof_status"] = oof_payload.pop("status")
    oof_payload["oof_reason"] = oof_payload.pop("reason")
    for field_name in RAW_PROJECTION_FIELDS:
        oof_payload.pop(field_name, None)
    return {**raw.to_mapping(), **oof_payload}


def _read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON artifact must be an object: {path}")
    return value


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

    parser = argparse.ArgumentParser(description="Run the frozen UTFPR Set01 H6 evaluation")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    args = parser.parse_args()
    result = run_set01_h6(
        args.config,
        repo_root=args.repo_root,
        command=(
            "PYTHONPATH=backend uv run --locked python -m "
            "ops.evidence.utfpr.h6_positive_scale_calibration"
        ),
    )
    print(json.dumps(_jsonable(result), ensure_ascii=False, sort_keys=True))
