from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import stat
import statistics
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import yaml
from domain.speed.evidence import SpeedGroundTruthEvent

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
from ops.evidence.utfpr.h5_interval_regression.contracts import (
    H5_DISTANCE_THRESHOLDS_M,
    H5_TRACK_AGE_THRESHOLDS_SOURCE_FRAMES,
    h5_candidate_specs,
)
from ops.evidence.utfpr.h5_interval_regression.estimation import (
    H5RawPrediction,
    predict_h5_raw_candidate,
)
from ops.evidence.utfpr.h5_interval_regression.evaluation import (
    H5CandidateEvaluation,
    H5OOFMeasurement,
    build_stratified_point_metrics,
    cluster_bootstrap_metrics,
    evaluate_h5_candidate,
)
from ops.evidence.utfpr.h6_positive_scale_calibration.estimation import (
    RAW_PROJECTION_FIELDS,
    RAW_PROJECTION_SHA256,
    canonical_raw_projection_hash,
)
from ops.evidence.utfpr.locked_test.publisher import publish_directory_noreplace
from ops.evidence.utfpr.metric_observation_cache.io import load_metric_observation_cache
from ops.evidence.utfpr.tuning import (
    assign_set01_block,
    build_nested_folds,
    is_training_event_for_fold,
    measurement_midpoint_s,
)
from ops.evidence.utfpr.tuning_run.point_calibration import load_point_calibration_artifact

from .calibration import SignedAffineSample, fit_signed_lane_affine
from .contracts import (
    CANONICAL_HASH_ALGORITHM,
    FIXED_DENOMINATOR,
    H7_CANDIDATE_ID,
    H7_STAGE_ID,
    REQUIRED_OUTPUT_FILES,
)
from .evaluation import (
    OOFRow,
    ProjectedOOFRow,
    evaluate_validation_rows,
    strict_order_statistics,
)

_FORBIDDEN_MARKERS = ("set02", "set03", "set04", "set05", "tumtraf", "infra-3drc")
_BLOCKS = ("D0", "D1", "D2", "D3")
_CONFIG_RELATIVE_PATH = Path(
    "docs/superpowers/evidence/utfpr_h7_nonnegative_projection_oof_v1/preregistration.yaml"
)
_OFFICIAL_CONFIG_PATH = _CONFIG_RELATIVE_PATH
_OFFICIAL_CONFIG_SHA256 = "e0a6c4944dfa370e025c3dfabc32245c317ffbf56d0c30fb53305c29c37554b0"
_RESEARCH_RECEIPT_RELATIVE_PATH = Path("data/tests/utfpr_h7_research_gate_receipt_v1.json")
_DETERMINISM_RECEIPT_RELATIVE_PATH = Path("data/tests/utfpr_h7_deterministic_rerun_receipt_v1.json")
_STRUCTURE_AUDIT_RELATIVE_PATH = Path("data/tests/utfpr_h7_set01_structure_audit_v1.json")
_OUTPUT_RELATIVE_PATH = Path("data/outputs/evidence/utfpr/set01_h7_nonnegative_projection_oof_v1")
_PREDECESSOR_RELATIVE_PATHS = {
    "h5_manifest_path": Path(
        "data/outputs/evidence/utfpr/set01_h5_interval_regression_v1/manifest.json"
    ),
    "h6_config_path": Path("data/tests/utfpr_set01_h6_physical_positive_scale_oof_v1.yaml"),
    "h6_manifest_path": Path(
        "data/outputs/evidence/utfpr/set01_h6_physical_positive_scale_oof_v1/manifest.json"
    ),
    "h6_ledger_path": Path(
        "data/outputs/evidence/utfpr/set01_h6_physical_positive_scale_oof_v1/ledger.json"
    ),
    "h6_preregistration_path": Path(
        "docs/superpowers/evidence/utfpr_h6_physical_positive_scale_oof_v1/preregistration.yaml"
    ),
    "h6_result_document_path": Path(
        "docs/superpowers/evidence/2026-07-18-utfpr-h6-positive-scale-result.md"
    ),
    "h6_deterministic_receipt_path": Path(
        "docs/superpowers/evidence/utfpr_h6_physical_positive_scale_oof_v1/"
        "deterministic_rerun_receipt_v1.json"
    ),
}
_PREDECESSOR_HASH_KEYS = {
    "h5_manifest_path": "h5_manifest_hash",
    "h6_config_path": "h6_config_hash",
    "h6_manifest_path": "h6_manifest_hash",
    "h6_ledger_path": "h6_ledger_hash",
    "h6_preregistration_path": "h6_preregistration_hash",
    "h6_result_document_path": "h6_result_document_hash",
    "h6_deterministic_receipt_path": "h6_deterministic_receipt_hash",
}
_RESEARCH_RECEIPT_SHA256 = "9f8cc55262ed63245028965a579dacfdda1b998deb7d007f10292c9713f20760"
_RESEARCH_SOURCE_COMMIT = "a43b68cf851a1814d6bdc82162bf8d1f82eb92e2"
_REFERENCE_CANDIDATE_ID = "interval_ols_stage_isolated"
_REQUIRED_POINT_SCOPES = ("pooled", *_BLOCKS, "lane_1", "mature")


def run_set01_h7(
    config_path: Path,
    *,
    repo_root: Path,
    command: str = "",
) -> dict[str, object]:
    _reject_forbidden_path_string(str(config_path), "config_path", allow_absolute=True)
    repo_root = _safe_repo_root(repo_root)
    config_path = _official_config_path(repo_root, config_path)
    config = _load_config(config_path, repo_root)
    gate = _verify_research_gate(repo_root, config_path, config)
    paths = _allowed_paths(repo_root, config)
    _verify_inputs(repo_root, paths, config)

    output_dir = repo_root / _OUTPUT_RELATIVE_PATH
    receipt_path = repo_root / _DETERMINISM_RECEIPT_RELATIVE_PATH
    if output_dir.exists():
        raise FileExistsError(f"H7 output already exists: {output_dir}")
    if receipt_path.exists():
        raise FileExistsError(f"H7 deterministic receipt already exists: {receipt_path}")

    provenance = repository_provenance(
        repo_root,
        config={"config_sha256": sha256_file(config_path)},
        dataset_paths=(),
        observation_cache_hash=_text(config["frozen_inputs"], "observation_cache_hash"),
        command=command,
        random_seed=0,
        include_asset_hashes=True,
    )
    if provenance.get("git_dirty") is not False:
        raise ValueError("H7 Set01 run requires a clean implementation commit")

    truth_events = load_truth_events_csv(paths["truth_events_path"])
    associations = load_ground_truth_associations_csv(paths["associations_path"])
    cache = load_metric_observation_cache(
        paths["metric_cache_path"],
        expected_metric_cache_hash=_text(config["frozen_inputs"], "observation_cache_hash"),
    )
    observations = tuple(cache.observations)
    load_point_calibration_artifact(
        paths["point_calibration_path"],
        expected_sha256=_text(
            _mapping(config["frozen_inputs"], "source_file_hashes"),
            "point_calibration_sha256",
        ),
        expected_artifact_hash=_text(config["frozen_inputs"], "point_calibration_hash"),
    )
    frozen = freeze_association_windows(truth_events, associations)
    queue = build_structure_evaluation_queue(frozen, observations)
    _require_queue(queue, config)
    structure = _read_json(_safe_repo_path(repo_root, _STRUCTURE_AUDIT_RELATIVE_PATH, kind="file"))
    first_payloads, first_promotion = _compute_h7_payloads(
        config,
        queue,
        observations,
        truth_events,
        structure,
    )
    second_payloads, second_promotion = _compute_h7_payloads(
        config,
        queue,
        observations,
        truth_events,
        structure,
    )
    if first_promotion != second_promotion:
        raise ValueError("H7 deterministic rerun changed adjudication")

    first_lineage = _mapping(first_payloads, "lineage_audit.json")
    ledger = {
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_h7_nonnegative_projection_oof_v1_ledger",
        "stage_id": H7_STAGE_ID,
        "candidate_id": H7_CANDIDATE_ID,
        **first_promotion,
        "may_trigger_set03": False,
        "raw_point_projection_hash": _text(first_lineage, "raw_point_projection_hash"),
        "pre_ledger_output_hashes": _payload_hashes(first_payloads),
    }
    first_files = _payload_bytes({**first_payloads, "ledger.json": ledger})
    second_files = _payload_bytes({**second_payloads, "ledger.json": ledger})
    receipt = _determinism_receipt(first_files, second_files)
    if receipt["byte_identical"] is not True:
        raise ValueError("H7 deterministic rerun changed scientific outputs")

    receipt = {
        **receipt,
        "schema_version": 1,
        "artifact_kind": "utfpr_h7_deterministic_rerun_receipt_v1",
        "stage_id": H7_STAGE_ID,
        "source_commit": provenance["git_commit"],
        "configuration_sha256": sha256_file(config_path),
        "comparison_scope": "full_set01_evaluation_pipeline_same_process_same_inputs",
        "manifest_excluded_from_hash_cycle": True,
        "all_scientific_files_byte_identical": True,
        "set_access": _set_access_receipt(),
    }
    receipt_bytes = _json_bytes(receipt)
    receipt_sha256 = hashlib.sha256(receipt_bytes).hexdigest()
    manifest = _manifest(
        repo_root=repo_root,
        config=config,
        config_path=config_path,
        gate=gate,
        payloads=first_payloads,
        promotion=first_promotion,
        output_hashes=_string_mapping(receipt, "first_output_hashes"),
        deterministic_receipt_sha256=receipt_sha256,
        provenance=provenance,
    )

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_created = False
    try:
        _write_bytes_noreplace(receipt_path, receipt_bytes)
        receipt_created = True
        _publish_bytes(
            output_dir,
            {**first_files, "manifest.json": _json_bytes(manifest)},
        )
    except BaseException:
        if receipt_created and receipt_path.exists() and not output_dir.exists():
            receipt_path.unlink()
        raise
    return {
        "manifest": manifest,
        "ledger": ledger,
        "output_path": str(output_dir),
        "deterministic_receipt_path": str(receipt_path),
    }


def _official_config_path(repo_root: Path, supplied: Path) -> Path:
    _reject_forbidden_path_string(str(supplied), "config_path", allow_absolute=True)
    expected = Path(os.path.abspath(repo_root / _OFFICIAL_CONFIG_PATH))
    actual = Path(os.path.abspath(supplied if supplied.is_absolute() else repo_root / supplied))
    if actual != expected:
        raise ValueError("H7 accepts only the versioned official preregistration")
    _reject_symbolic_link_components(expected, repo_root)
    if not expected.is_file():
        raise ValueError("H7 official preregistration is not a regular file")
    return expected


def _load_config(path: Path, repo_root: Path) -> dict[str, Any]:
    path = _official_config_path(repo_root, path)
    if sha256_file(path) != _OFFICIAL_CONFIG_SHA256:
        raise ValueError("H7 official config SHA256 mismatch")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("stage_id") != H7_STAGE_ID:
        raise ValueError("H7 config stage_id mismatch")
    if payload.get("candidate_namespace") != H7_STAGE_ID:
        raise ValueError("H7 candidate namespace mismatch")
    expected_structure = {
        "min_samples": 8,
        "min_span_s": 0.4,
        "min_frame_coverage": 0.5,
        "max_source_frame_gap": 20,
        "fps": 30.15,
        "longitudinal_axis": [0.0, 1.0],
    }
    if payload.get("structural_conditions") != expected_structure:
        raise ValueError("H7 structural conditions drifted")
    _validate_raw_projection_fields(payload)
    outputs = _mapping(payload, "outputs")
    if outputs.get("root") != str(_OUTPUT_RELATIVE_PATH):
        raise ValueError("H7 output path drifted")
    if tuple(outputs.get("files", ())) != REQUIRED_OUTPUT_FILES:
        raise ValueError("H7 output filename contract drifted")
    return payload


def _validate_raw_projection_fields(config: Mapping[str, Any]) -> None:
    raw_fields = _mapping(config, "frozen_inputs").get("raw_projection_fields")
    if (
        not isinstance(raw_fields, list)
        or any(not isinstance(field, str) for field in raw_fields)
        or len(raw_fields) != len(RAW_PROJECTION_FIELDS)
        or len(set(raw_fields)) != len(raw_fields)
        or set(raw_fields) != set(RAW_PROJECTION_FIELDS)
    ):
        raise ValueError("H7 raw projection fields differ from the exact frozen set")


def _reject_forbidden_path_string(
    value: str,
    label: str,
    *,
    allow_absolute: bool = False,
) -> None:
    if not value or "\x00" in value:
        raise ValueError(f"H7 {label} is empty or invalid")
    lowered = value.casefold()
    if any(marker in lowered for marker in _FORBIDDEN_MARKERS):
        raise ValueError(f"H7 {label} contains a forbidden dataset marker")
    path = Path(value)
    if any(part == ".." for part in path.parts):
        raise ValueError(f"H7 {label} cannot contain parent traversal")
    if path.is_absolute() and not allow_absolute:
        raise ValueError(f"H7 {label} must be repository-relative")


def _safe_repo_path(
    repo_root: Path,
    value: str | Path,
    kind: str = "path",
) -> Path:
    raw = str(value)
    _reject_forbidden_path_string(raw, kind)
    root = Path(os.path.abspath(repo_root))
    path = Path(os.path.abspath(root / Path(raw)))
    if os.path.commonpath((str(root), str(path))) != str(root):
        raise ValueError(f"H7 {kind} escapes the repository")
    _reject_symbolic_link_components(path, root)
    if kind == "file" and not path.is_file():
        raise ValueError(f"H7 file is not a regular file: {value}")
    if kind == "directory" and not path.is_dir():
        raise ValueError(f"H7 directory is not a directory: {value}")
    return path


def _safe_repo_root(repo_root: Path) -> Path:
    _reject_forbidden_path_string(str(repo_root), "repo_root", allow_absolute=True)
    absolute = Path(os.path.abspath(repo_root))
    current = Path(absolute.anchor)
    components = [current]
    for part in absolute.parts[1:]:
        current /= part
        components.append(current)
    for component in components:
        try:
            mode = component.lstat().st_mode
        except OSError as exc:
            raise ValueError(f"H7 repo_root component is unavailable: {component}") from exc
        if stat.S_ISLNK(mode):
            raise ValueError(f"H7 repo_root contains a symbolic link: {component}")
    resolved = absolute.resolve(strict=True)
    if resolved != absolute:
        raise ValueError("H7 repo_root changed during symbolic-link validation")
    if not resolved.is_dir():
        raise ValueError("H7 repo_root is not a directory")
    return resolved


def _reject_symbolic_link_components(path: Path, repo_root: Path) -> None:
    root = Path(os.path.abspath(repo_root))
    target = Path(os.path.abspath(path))
    if os.path.commonpath((str(root), str(target))) != str(root):
        raise ValueError("H7 path escapes the repository")
    relative = target.relative_to(root)
    current = root
    for part in relative.parts:
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode):
            raise ValueError(f"H7 path contains a symbolic link: {current}")


def _verify_research_gate(
    repo_root: Path,
    config_path: Path,
    config: Mapping[str, Any],
) -> dict[str, object]:
    research = _mapping(config, "research_gate")
    if research.get("hash_binding_receipt_path") != str(_RESEARCH_RECEIPT_RELATIVE_PATH):
        raise ValueError("H7 research receipt path drifted")
    gate_path = _safe_repo_path(repo_root, _RESEARCH_RECEIPT_RELATIVE_PATH, kind="file")
    if sha256_file(gate_path) != _RESEARCH_RECEIPT_SHA256:
        raise ValueError("H7 research receipt hash drifted")
    gate = _read_json(gate_path)
    if gate.get("implementation_authorized") is not True or gate.get("review_status") != "passed":
        raise ValueError("H7 research gate has not authorized implementation")
    if gate.get("source_commit") != _RESEARCH_SOURCE_COMMIT:
        raise ValueError("H7 research source commit drifted")

    expected_paths = {
        str(research["literature_review_path"]),
        str(research["idea_to_code_matrix_path"]),
        str(_CONFIG_RELATIVE_PATH),
    }
    artifacts = gate.get("research_artifacts")
    if (
        not isinstance(artifacts, list)
        or {str(item.get("path")) for item in artifacts if isinstance(item, Mapping)}
        != expected_paths
    ):
        raise ValueError("H7 research artifact set drifted")
    for item in artifacts:
        if not isinstance(item, Mapping):
            raise ValueError("H7 research artifact receipt row is invalid")
        relative = Path(_text(item, "path"))
        path = _safe_repo_path(repo_root, relative, kind="file")
        if sha256_file(path) != _text(item, "sha256"):
            raise ValueError(f"H7 research artifact hash drifted: {path}")
    preregistration = next(
        item for item in artifacts if item.get("path") == str(_CONFIG_RELATIVE_PATH)
    )
    if preregistration.get("sha256") != sha256_file(config_path):
        raise ValueError("H7 runtime config is not bound by the research receipt")

    audit = _mapping(gate, "structure_audit")
    if audit.get("path") != str(_STRUCTURE_AUDIT_RELATIVE_PATH):
        raise ValueError("H7 structure audit path drifted")
    audit_path = _safe_repo_path(repo_root, _STRUCTURE_AUDIT_RELATIVE_PATH, kind="file")
    if sha256_file(audit_path) != _text(audit, "sha256"):
        raise ValueError("H7 structure audit hash drifted")
    return gate


def _allowed_paths(repo_root: Path, config: Mapping[str, Any]) -> dict[str, Path]:
    raw = _mapping(config, "frozen_inputs")
    result: dict[str, Path] = {}
    for key in (
        "bundle_manifest_path",
        "truth_events_path",
        "associations_path",
        "metric_cache_path",
        "point_calibration_path",
        "local_asset_receipt_path",
        "h5_raw_projection_path",
    ):
        relative = Path(_text(raw, key))
        result[key] = _safe_repo_path(
            repo_root,
            relative,
            kind="directory" if key == "metric_cache_path" else "file",
        )
    for key, relative in _PREDECESSOR_RELATIVE_PATHS.items():
        result[key] = _safe_repo_path(repo_root, relative, kind="file")
    return result


def _verify_inputs(
    repo_root: Path,
    paths: Mapping[str, Path],
    config: Mapping[str, Any],
) -> None:
    frozen_inputs = _mapping(config, "frozen_inputs")
    if sha256_file(paths["h5_raw_projection_path"]) != _text(
        frozen_inputs,
        "h5_reference_predictions_sha256",
    ):
        raise ValueError("H7 H5 reference predictions SHA256 mismatch")
    _verify_predecessor_evidence(paths, frozen_inputs)
    expected = _mapping(frozen_inputs, "source_file_hashes")
    for key, hash_key in (
        ("bundle_manifest_path", "bundle_manifest_sha256"),
        ("truth_events_path", "truth_events_sha256"),
        ("associations_path", "associations_sha256"),
        ("point_calibration_path", "point_calibration_sha256"),
        ("local_asset_receipt_path", "local_asset_receipt_sha256"),
    ):
        if sha256_file(paths[key]) != _text(expected, hash_key):
            raise ValueError(f"H7 input hash mismatch: {key}")
    cache_manifest = _safe_repo_path(
        repo_root,
        paths["metric_cache_path"].relative_to(repo_root) / "metric_cache_manifest.json",
        kind="file",
    )
    if sha256_file(cache_manifest) != _text(expected, "metric_cache_manifest_sha256"):
        raise ValueError("H7 metric cache manifest hash mismatch")
    if association_artifact_hash(paths["associations_path"]) != _text(
        frozen_inputs,
        "association_hash",
    ):
        raise ValueError("H7 association hash mismatch")


def _verify_predecessor_evidence(
    paths: Mapping[str, Path],
    frozen_inputs: Mapping[str, Any],
) -> None:
    for path_key, hash_key in _PREDECESSOR_HASH_KEYS.items():
        if sha256_file(paths[path_key]) != _text(frozen_inputs, hash_key):
            raise ValueError(f"H7 predecessor SHA256 mismatch: {path_key}")

    expected_fields = {
        "h5_manifest_path": {
            "promotion_status": _text(frozen_inputs, "h5_status"),
            "candidate_grid_hash": _text(frozen_inputs, "h5_candidate_grid_hash"),
            "retained_winner_contract_hash": _text(
                frozen_inputs,
                "h5_retained_winner_contract_hash",
            ),
            "retained_winner_candidate_id": _text(frozen_inputs, "retained_winner"),
            "may_trigger_set03": False,
        },
        "h6_manifest_path": {
            "promotion_status": _text(frozen_inputs, "h6_status"),
            "configuration_hash": sha256_file(paths["h6_config_path"]),
            "retained_winner_candidate_id": _text(frozen_inputs, "retained_winner"),
            "may_trigger_set03": False,
        },
        "h6_ledger_path": {
            "promotion_status": _text(frozen_inputs, "h6_status"),
            "retained_winner_candidate_id": _text(frozen_inputs, "retained_winner"),
            "may_trigger_set03": False,
        },
    }
    for path_key, expected in expected_fields.items():
        payload = _read_json(paths[path_key])
        if any(
            payload.get(field) is not value
            if isinstance(value, bool)
            else payload.get(field) != value
            for field, value in expected.items()
        ):
            raise ValueError(f"H7 predecessor semantic mismatch: {path_key}")


def _require_queue(queue: Any, config: Mapping[str, Any]) -> None:
    fixed = _mapping(_mapping(config, "frozen_inputs"), "queue")
    if (
        queue.eligible_truth_count != 101
        or queue.frozen_associated_count != 78
        or len(queue.eligible_windows) != FIXED_DENOMINATOR
        or fixed.get("eligible_truth_count") != 101
        or fixed.get("frozen_associated_count") != 78
        or fixed.get("common_cohort_count") != FIXED_DENOMINATOR
        or queue.measurement_ids_hash != fixed.get("measurement_ids_hash")
    ):
        raise ValueError("H7 fixed queue must preserve 101 -> 78 -> 72")


def _compute_h7_payloads(
    config: Mapping[str, Any],
    queue: Any,
    observations: tuple[Any, ...],
    truth_events: tuple[SpeedGroundTruthEvent, ...] | list[SpeedGroundTruthEvent],
    structure: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    truth_by_id = _truth_by_id(truth_events, queue)
    raw_rows = _raw_predictions(config, queue, observations)
    raw_projection_hash = canonical_raw_projection_hash(raw_rows)
    expected_raw_hash = _text(_mapping(config, "frozen_inputs"), "h5_raw_projection_hash")
    if raw_projection_hash != expected_raw_hash or raw_projection_hash != RAW_PROJECTION_SHA256:
        raise ValueError("H5 retained OLS raw projection hash drifted")

    events, fold_records = _evaluate_folds(queue, raw_rows, truth_by_id)
    _validate_event_contract(events)
    retained_evaluation = evaluate_h5_candidate(queue, raw_rows, truth_events)
    candidate_point = _point_metrics(events, FIXED_DENOMINATOR)
    candidate_blocks = _block_metrics(events)
    intervals = _interval_metrics(events)
    candidate_evaluation = H5CandidateEvaluation(
        candidate_id=H7_CANDIDATE_ID,
        oof_predictions=_h5_measurements(events),
        folds=(),
        point_metrics=candidate_point,
        block_metrics=candidate_blocks,
        interval_metrics=intervals,
    )
    point_metrics = {
        H7_CANDIDATE_ID: candidate_point,
        _REFERENCE_CANDIDATE_ID: dict(retained_evaluation.point_metrics),
    }
    block_metrics = {
        H7_CANDIDATE_ID: candidate_blocks,
        _REFERENCE_CANDIDATE_ID: {
            block: dict(_mapping(retained_evaluation.block_metrics, block)) for block in _BLOCKS
        },
    }
    strata_labels = _strata_labels(queue, observations)
    stratified = build_stratified_point_metrics(
        queue,
        observations,
        (candidate_evaluation, retained_evaluation),
        distance_thresholds_m=H5_DISTANCE_THRESHOLDS_M,
        track_age_thresholds_source_frames=H5_TRACK_AGE_THRESHOLDS_SOURCE_FRAMES,
    )
    if stratified.get("denominator") != FIXED_DENOMINATOR:
        raise ValueError("H7 stratified metrics must preserve the fixed 72-event denominator")
    candidate_scopes = _point_scopes(
        H7_CANDIDATE_ID,
        point_metrics,
        block_metrics,
        stratified,
    )
    reference_scopes = _point_scopes(
        _REFERENCE_CANDIDATE_ID,
        point_metrics,
        block_metrics,
        stratified,
    )
    promotion = _adjudicate(candidate_scopes, reference_scopes, intervals)
    bootstrap = _bootstrap(events)
    payloads: dict[str, object] = {
        "predictions.jsonl": _jsonl(events),
        "fold_calibrations.json": {
            "candidate_id": H7_CANDIDATE_ID,
            "folds": fold_records,
        },
        "interval_diagnostics.json": {
            "candidate_id": H7_CANDIDATE_ID,
            "metrics": intervals,
            "bootstrap": bootstrap,
        },
        "point_metrics.json": {
            "fixed_denominator": FIXED_DENOMINATOR,
            "candidates": point_metrics,
        },
        "block_metrics.json": block_metrics,
        "stratified_metrics.json": stratified,
        "lineage_audit.json": _lineage(
            events,
            raw_rows,
            raw_projection_hash,
            strata_labels,
        ),
        "structure_audit.json": dict(structure),
    }
    return payloads, promotion


def _raw_predictions(
    config: Mapping[str, Any],
    queue: Any,
    observations: tuple[Any, ...],
) -> tuple[H5RawPrediction, ...]:
    retained = next(
        candidate
        for candidate in h5_candidate_specs()
        if candidate.candidate_id == _REFERENCE_CANDIDATE_ID
    )
    rows = predict_h5_raw_candidate(
        queue,
        observations,
        candidate=retained,
        point_calibration_hash=_text(
            _mapping(config, "frozen_inputs"),
            "point_calibration_hash",
        ),
    )
    ids = tuple(row.measurement_id for row in rows)
    if len(rows) != FIXED_DENOMINATOR or len(ids) != len(set(ids)):
        raise ValueError("H7 raw predictions do not preserve the fixed queue")
    return rows


def _evaluate_folds(
    queue: Any,
    raw_rows: tuple[H5RawPrediction, ...],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
) -> tuple[tuple[dict[str, object], ...], list[dict[str, object]]]:
    raw_by_id = {row.measurement_id: row for row in raw_rows}
    midpoint_by_id = {
        window.measurement_id: measurement_midpoint_s(window.frame_start, window.frame_end)
        for window in queue.eligible_windows
    }
    oof_by_id: dict[str, dict[str, object]] = {}
    fold_records: list[dict[str, object]] = []
    for outer in build_nested_folds():
        outer_training_ids = {
            measurement_id
            for measurement_id, midpoint in midpoint_by_id.items()
            if is_training_event_for_fold(midpoint, outer)
        }
        outer_validation_ids = {
            measurement_id
            for measurement_id, midpoint in midpoint_by_id.items()
            if assign_set01_block(midpoint) == outer.validation_block
        }
        _validate_fold_partition(
            outer_training_ids,
            outer_validation_ids,
            label=f"outer {outer.validation_block}",
        )

        multipliers, inner_records, interval_error, score_count = _fit_inner_calibration(
            outer,
            outer_training_ids,
            midpoint_by_id,
            raw_by_id,
            truth_by_id,
        )
        outer_parameters: tuple[tuple[str, tuple[float, float]], ...] = ()
        point_error: str | None = None
        try:
            outer_train = _oof_rows(outer_training_ids, raw_by_id, truth_by_id)
            outer_validation = _oof_rows(outer_validation_ids, raw_by_id, truth_by_id)
            outer_calibration = fit_signed_lane_affine(_affine_samples(outer_train))
            outer_parameters = outer_calibration.parameters
            projected = evaluate_validation_rows(
                outer_validation,
                outer_calibration,
                multipliers=multipliers,
            )
            for row in projected:
                if row.measurement_id in oof_by_id:
                    raise ValueError("H7 OOF measurement was evaluated more than once")
                oof_by_id[row.measurement_id] = _event_mapping(
                    raw_by_id[row.measurement_id],
                    row,
                    validation_block=outer.validation_block,
                    interval_calibration_error=interval_error,
                )
        except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
            point_error = str(exc)
            for measurement_id in sorted(outer_validation_ids):
                oof_by_id[measurement_id] = _failed_event_mapping(
                    raw_by_id[measurement_id],
                    truth_by_id[measurement_id],
                    validation_block=outer.validation_block,
                    detail=point_error,
                )

        fold_records.append(
            {
                "validation_block": outer.validation_block,
                "training_measurement_ids": sorted(outer_training_ids),
                "training_measurement_ids_hash": canonical_hash(sorted(outer_training_ids)),
                "validation_measurement_ids": sorted(outer_validation_ids),
                "oof_affine_parameters": list(outer_parameters),
                "oof_affine_parameters_hash": canonical_hash(outer_parameters),
                "oof_affine_fit_source": "set01_purged_outer_training_truth",
                "point_calibration_status": "failed" if point_error else "success",
                "point_calibration_reason": point_error,
                "interval_calibration_status": "failed" if interval_error else "success",
                "interval_calibration_reason": interval_error,
                "calibration_sample_count": score_count,
                "p50_multiplier": multipliers.get(0.5) if multipliers else None,
                "p90_multiplier": multipliers.get(0.9) if multipliers else None,
                "inner_folds": inner_records,
            }
        )

    expected_ids = tuple(sorted(raw_by_id))
    if tuple(sorted(oof_by_id)) != expected_ids:
        raise ValueError("H7 OOF folds do not cover the fixed 72-event queue")
    return tuple(oof_by_id[measurement_id] for measurement_id in expected_ids), fold_records


def _fit_inner_calibration(
    outer: Any,
    outer_training_ids: set[str],
    midpoint_by_id: Mapping[str, float],
    raw_by_id: Mapping[str, H5RawPrediction],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
) -> tuple[dict[float, float] | None, list[dict[str, object]], str | None, int]:
    scores: list[float] = []
    records: list[dict[str, object]] = []
    try:
        for inner in outer.inner_folds:
            training_ids = {
                measurement_id
                for measurement_id in outer_training_ids
                if is_training_event_for_fold(midpoint_by_id[measurement_id], inner)
            }
            validation_ids = {
                measurement_id
                for measurement_id in outer_training_ids
                if assign_set01_block(midpoint_by_id[measurement_id]) == inner.validation_block
            }
            _validate_fold_partition(
                training_ids,
                validation_ids,
                label=f"inner {outer.validation_block}/{inner.validation_block}",
            )
            calibration = fit_signed_lane_affine(
                _affine_samples(_oof_rows(training_ids, raw_by_id, truth_by_id))
            )
            projected = evaluate_validation_rows(
                _oof_rows(validation_ids, raw_by_id, truth_by_id),
                calibration,
            )
            fold_score_rows: list[float] = []
            for row in projected:
                if row.score is None:
                    raise ValueError("inner fold uncertainty failure")
                fold_score_rows.append(row.score)
            fold_scores = tuple(fold_score_rows)
            scores.extend(fold_scores)
            records.append(
                {
                    "validation_block": inner.validation_block,
                    "training_measurement_ids": sorted(training_ids),
                    "training_measurement_ids_hash": canonical_hash(sorted(training_ids)),
                    "validation_measurement_ids": sorted(validation_ids),
                    "oof_affine_parameters": list(calibration.parameters),
                    "oof_affine_parameters_hash": canonical_hash(calibration.parameters),
                    "score_measurement_ids": [row.measurement_id for row in projected],
                    "scores_hash": canonical_hash(
                        [
                            {"measurement_id": row.measurement_id, "score": row.score}
                            for row in projected
                        ]
                    ),
                }
            )
        return strict_order_statistics(scores, (0.5, 0.9)), records, None, len(scores)
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        return None, records, str(exc), len(scores)


def _truth_by_id(
    truth_events: Iterable[SpeedGroundTruthEvent],
    queue: Any,
) -> dict[str, SpeedGroundTruthEvent]:
    ids = {window.measurement_id for window in queue.eligible_windows}
    rows = {row.measurement_id: row for row in truth_events if row.measurement_id in ids}
    if set(rows) != ids:
        raise ValueError("H7 truth events do not cover fixed queue")
    if any(not math.isfinite(row.gt_speed_kmh) or row.gt_speed_kmh < 0.0 for row in rows.values()):
        raise ValueError("H7 truth speeds must be finite and non-negative")
    return rows


def _oof_rows(
    ids: Iterable[str],
    raw_by_id: Mapping[str, H5RawPrediction],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
) -> tuple[OOFRow, ...]:
    rows: list[OOFRow] = []
    for measurement_id in sorted(ids):
        raw = raw_by_id[measurement_id]
        if raw.status != "success" or raw.lane_id is None or raw.raw_speed_kmh is None:
            raise ValueError("H7 raw point failure")
        sigma = raw.raw_sigma_kmh if raw.uncertainty_status == "success" else None
        rows.append(
            OOFRow(
                measurement_id,
                raw.lane_id,
                raw.raw_speed_kmh,
                sigma,
                truth_by_id[measurement_id].gt_speed_kmh,
            )
        )
    return tuple(rows)


def _affine_samples(rows: Iterable[OOFRow]) -> tuple[SignedAffineSample, ...]:
    return tuple(
        SignedAffineSample(
            row.measurement_id,
            row.lane_id,
            row.raw_speed_kmh,
            row.gt_speed_kmh,
        )
        for row in rows
    )


def _event_mapping(
    raw: H5RawPrediction,
    projected: ProjectedOOFRow,
    *,
    validation_block: str,
    interval_calibration_error: str | None,
) -> dict[str, object]:
    if projected.final_sigma_kmh is None:
        interval_reason = "uncertainty_failure"
    elif interval_calibration_error is not None:
        interval_reason = "calibration_failure"
    elif any(
        value is None
        for value in (
            projected.p50_lower_kmh,
            projected.p50_upper_kmh,
            projected.p90_lower_kmh,
            projected.p90_upper_kmh,
        )
    ):
        interval_reason = "nonfinite_interval"
    else:
        interval_reason = None
    return {
        "measurement_id": raw.measurement_id,
        "candidate_id": H7_CANDIDATE_ID,
        "validation_block": validation_block,
        "lane_id": projected.lane_id,
        "point_status": "success",
        "point_reason": None,
        "raw_speed_kmh": projected.raw_speed_kmh,
        "raw_sigma_kmh": projected.raw_sigma_kmh,
        "signed_final_speed_kmh": projected.signed_speed_kmh,
        "projected_final_speed_kmh": projected.projected_speed_kmh,
        "final_sigma_kmh": projected.final_sigma_kmh,
        "gt_speed_kmh": projected.gt_speed_kmh,
        "signed_error_kmh": projected.projected_speed_kmh - projected.gt_speed_kmh,
        "score": projected.score,
        "projection_count": projected.projection_count,
        "negative_before_projection": projected.negative_before_projection,
        "zero_after_projection": projected.zero_after_projection,
        "p50_lower_kmh": projected.p50_lower_kmh,
        "p50_upper_kmh": projected.p50_upper_kmh,
        "p90_lower_kmh": projected.p90_lower_kmh,
        "p90_upper_kmh": projected.p90_upper_kmh,
        "p50_lower_support_clipping_count": projected.p50_lower_support_clipping_count,
        "p90_lower_support_clipping_count": projected.p90_lower_support_clipping_count,
        "interval_status": "success" if interval_reason is None else "failed",
        "interval_reason": interval_reason,
    }


def _failed_event_mapping(
    raw: H5RawPrediction,
    truth: SpeedGroundTruthEvent,
    *,
    validation_block: str,
    detail: str,
) -> dict[str, object]:
    return {
        "measurement_id": raw.measurement_id,
        "candidate_id": H7_CANDIDATE_ID,
        "validation_block": validation_block,
        "lane_id": raw.lane_id,
        "point_status": "failed",
        "point_reason": detail,
        "raw_speed_kmh": raw.raw_speed_kmh,
        "raw_sigma_kmh": raw.raw_sigma_kmh,
        "signed_final_speed_kmh": None,
        "projected_final_speed_kmh": None,
        "final_sigma_kmh": None,
        "gt_speed_kmh": truth.gt_speed_kmh,
        "signed_error_kmh": None,
        "score": None,
        "projection_count": 0,
        "negative_before_projection": False,
        "zero_after_projection": False,
        "p50_lower_kmh": None,
        "p50_upper_kmh": None,
        "p90_lower_kmh": None,
        "p90_upper_kmh": None,
        "p50_lower_support_clipping_count": 0,
        "p90_lower_support_clipping_count": 0,
        "interval_status": "failed",
        "interval_reason": "point_failure",
    }


def _validate_fold_partition(
    training_ids: Iterable[str],
    validation_ids: Iterable[str],
    *,
    label: str,
) -> None:
    training = set(training_ids)
    validation = set(validation_ids)
    if training & validation:
        raise ValueError(f"{label} training/validation overlap")
    if not training or not validation:
        raise ValueError(f"{label} requires non-empty training and validation partitions")


def _point_metrics(
    rows: Iterable[Mapping[str, object]],
    denominator: int,
) -> dict[str, object]:
    frozen = tuple(rows)
    if isinstance(denominator, bool) or denominator < 0 or len(frozen) != denominator:
        raise ValueError("H7 point metrics denominator mismatch")
    successful_errors: list[float] = []
    for row in frozen:
        error = _finite_float(row.get("signed_error_kmh"))
        if row.get("point_status") == "success" and error is not None:
            successful_errors.append(error)
    errors = tuple(successful_errors)
    rejections = sum(row.get("point_status") == "rejected" for row in frozen)
    failures = denominator - len(errors) - rejections
    abs_errors = tuple(abs(error) for error in errors)
    return {
        "denominator": denominator,
        "success_count": len(errors),
        "rejection_count": rejections,
        "failure_count": failures,
        "fixed_denominator_coverage": len(errors) / denominator if denominator else None,
        "mae_kmh": statistics.fmean(abs_errors) if errors else None,
        "rmse_kmh": math.sqrt(statistics.fmean(error * error for error in errors))
        if errors
        else None,
        "median_ae_kmh": statistics.median(abs_errors) if errors else None,
        "p95_ae_kmh": _percentile(abs_errors, 0.95),
        "signed_bias_kmh": statistics.fmean(errors) if errors else None,
    }


def _block_metrics(
    rows: Iterable[Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    frozen = tuple(rows)
    grouped = {
        block: tuple(row for row in frozen if row.get("validation_block") == block)
        for block in _BLOCKS
    }
    if len(frozen) != FIXED_DENOMINATOR or any(not grouped[block] for block in _BLOCKS):
        raise ValueError("H7 block metrics require all 72 rows across D0-D3")
    if sum(len(grouped[block]) for block in _BLOCKS) != FIXED_DENOMINATOR:
        raise ValueError("H7 block metrics contain an unknown validation block")
    return {block: _point_metrics(grouped[block], len(grouped[block])) for block in _BLOCKS}


def _strata_labels(queue: Any, observations: Iterable[Any]) -> dict[str, dict[str, str]]:
    rows = tuple(observations)
    first_frame_by_tracker: dict[int, int] = {}
    for row in rows:
        first_frame_by_tracker[row.tracker_id] = min(
            first_frame_by_tracker.get(row.tracker_id, row.frame_index),
            row.frame_index,
        )
    labels: dict[str, dict[str, str]] = {}
    for window in queue.eligible_windows:
        window_rows = tuple(
            row
            for row in rows
            if row.tracker_id == window.tracker_id
            and row.component_id == window.component_id
            and window.frame_start <= row.frame_index <= window.frame_end
        )
        if not window_rows or any(
            row.lane_id is None or isinstance(row.lane_id, bool) for row in window_rows
        ):
            raise ValueError("H7 strata require complete lane metadata")
        lane_ids = {str(row.lane_id) for row in window_rows}
        if len(lane_ids) != 1 or not lane_ids <= {"1", "2", "3"}:
            raise ValueError("H7 strata reject mixed or unknown lanes")
        if window.tracker_id not in first_frame_by_tracker:
            raise ValueError("H7 strata cannot determine track age")
        try:
            distance = float(statistics.median(row.world_point_m[1] for row in window_rows))
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError("H7 strata require valid world positions") from exc
        if not math.isfinite(distance):
            raise ValueError("H7 strata distance must be finite")
        track_age = window.frame_start - first_frame_by_tracker[window.tracker_id]
        labels[window.measurement_id] = {
            "lane_id": next(iter(lane_ids)),
            "distance": _band_label(
                distance,
                H5_DISTANCE_THRESHOLDS_M,
                ("low_y", "mid_y", "high_y"),
            ),
            "track_age": _band_label(
                float(track_age),
                H5_TRACK_AGE_THRESHOLDS_SOURCE_FRAMES,
                ("young", "middle", "mature"),
            ),
        }
    if len(labels) != FIXED_DENOMINATOR and len(queue.eligible_windows) == FIXED_DENOMINATOR:
        raise ValueError("H7 strata labels do not preserve the fixed queue")
    return dict(sorted(labels.items()))


def _band_label(
    value: float,
    thresholds: tuple[float, float],
    labels: tuple[str, str, str],
) -> str:
    if value <= thresholds[0]:
        return labels[0]
    if value <= thresholds[1]:
        return labels[1]
    return labels[2]


def _point_scopes(
    candidate_id: str,
    point_metrics: Mapping[str, object],
    block_metrics: Mapping[str, object],
    stratified: Mapping[str, object],
) -> dict[str, Mapping[str, object]]:
    point = _mapping(point_metrics, candidate_id)
    blocks = _mapping(block_metrics, candidate_id)
    candidate_strata = _mapping(_mapping(stratified, "candidates"), candidate_id)
    lane = _mapping(candidate_strata, "lane_id")
    age = _mapping(candidate_strata, "track_age")
    scopes: dict[str, Mapping[str, object]] = {"pooled": point}
    for block in _BLOCKS:
        scopes[block] = _mapping(blocks, block)
    scopes["lane_1"] = _mapping(lane, "1")
    scopes["mature"] = _mapping(age, "mature")
    return scopes


def _interval_metrics(rows: Iterable[Mapping[str, object]]) -> dict[str, object]:
    frozen = tuple(rows)
    _validate_event_contract(frozen)
    successes = tuple(row for row in frozen if row.get("interval_status") == "success")
    reason_counts = {
        reason: sum(row.get("interval_reason") == reason for row in frozen)
        for reason in (
            "point_failure",
            "uncertainty_failure",
            "calibration_failure",
            "nonfinite_interval",
        )
    }
    clipping_rows = [
        {
            "measurement_id": row["measurement_id"],
            "p50_lower_support_clipping_count": row["p50_lower_support_clipping_count"],
            "p90_lower_support_clipping_count": row["p90_lower_support_clipping_count"],
        }
        for row in frozen
    ]
    result: dict[str, object] = {
        "fixed_denominator": FIXED_DENOMINATOR,
        "interval_success_count": len(successes),
        "interval_failure_count": FIXED_DENOMINATOR - len(successes),
        **{f"{reason}_count": count for reason, count in reason_counts.items()},
        "projection_count": sum(
            _required_non_negative_int(row, "projection_count") for row in frozen
        ),
        "negative_before_projection_count": sum(
            row.get("negative_before_projection") is True for row in frozen
        ),
        "zero_after_projection_count": sum(
            row.get("zero_after_projection") is True for row in frozen
        ),
        "p50_lower_support_clipping_count": sum(
            _required_non_negative_int(row, "p50_lower_support_clipping_count") for row in frozen
        ),
        "p90_lower_support_clipping_count": sum(
            _required_non_negative_int(row, "p90_lower_support_clipping_count") for row in frozen
        ),
        "interval_lower_support_clipping_count": sum(
            _required_non_negative_int(row, "p50_lower_support_clipping_count")
            + _required_non_negative_int(row, "p90_lower_support_clipping_count")
            for row in frozen
        ),
        "interval_lower_support_clipping_hash": canonical_hash(clipping_rows),
    }
    for label in ("p50", "p90"):
        lower = f"{label}_lower_kmh"
        upper = f"{label}_upper_kmh"
        covered = sum(
            _required_finite_float(row, lower)
            <= _required_finite_float(row, "gt_speed_kmh")
            <= _required_finite_float(row, upper)
            for row in successes
        )
        widths = tuple(
            _required_finite_float(row, upper) - _required_finite_float(row, lower)
            for row in successes
        )
        nominal = 0.5 if label == "p50" else 0.9
        result[label.upper()] = {
            "coverage_count": covered,
            "fixed_denominator_coverage": covered / FIXED_DENOMINATOR,
            "coverage_shortfall": max(0.0, nominal - covered / FIXED_DENOMINATOR),
            "mean_width_kmh": statistics.fmean(widths)
            if len(widths) == FIXED_DENOMINATOR
            else None,
        }
    if sum(reason_counts.values()) != result["interval_failure_count"]:
        raise ValueError("H7 interval failure categories do not sum to 72")
    return result


def _validate_event_contract(rows: Iterable[Mapping[str, object]]) -> None:
    frozen = tuple(rows)
    ids = tuple(row.get("measurement_id") for row in frozen)
    if (
        len(frozen) != FIXED_DENOMINATOR
        or any(not isinstance(value, str) or not value for value in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("H7 events require 72 unique measurement IDs")
    interval_reasons = {
        "point_failure",
        "uncertainty_failure",
        "calibration_failure",
        "nonfinite_interval",
    }
    for row in frozen:
        point_status = row.get("point_status")
        interval_status = row.get("interval_status")
        if point_status not in {"success", "rejected", "failed"}:
            raise ValueError("H7 point status is invalid")
        if interval_status not in {"success", "failed"}:
            raise ValueError("H7 interval status is invalid")
        if point_status == "success":
            if row.get("projection_count") != 1 or not _finite_number(row.get("signed_error_kmh")):
                raise ValueError("H7 successful point requires one projection and finite error")
        elif row.get("projection_count") != 0:
            raise ValueError("H7 failed point cannot apply the projection")
        reason = row.get("interval_reason")
        if interval_status == "success":
            if reason is not None or any(
                not _finite_number(row.get(name))
                for name in (
                    "final_sigma_kmh",
                    "p50_lower_kmh",
                    "p50_upper_kmh",
                    "p90_lower_kmh",
                    "p90_upper_kmh",
                )
            ):
                raise ValueError("H7 successful interval is incomplete")
        elif reason not in interval_reasons:
            raise ValueError("H7 interval failure reason is invalid")
        if point_status != "success" and reason != "point_failure":
            raise ValueError("H7 point failure must own the interval failure category")
        if point_status == "success" and reason == "point_failure":
            raise ValueError("H7 point and interval failure categories conflict")


def _h5_measurements(
    rows: Iterable[Mapping[str, object]],
) -> tuple[H5OOFMeasurement, ...]:
    frozen = tuple(rows)
    _validate_event_contract(frozen)
    return tuple(
        H5OOFMeasurement(
            candidate_id=H7_CANDIDATE_ID,
            measurement_id=_required_text_value(row, "measurement_id"),
            validation_block=_required_text_value(row, "validation_block"),
            lane_id=_optional_text_value(row, "lane_id"),
            status=_required_text_value(row, "point_status"),
            reason=_optional_text_value(row, "point_reason"),
            raw_speed_kmh=_optional_finite_float(row, "raw_speed_kmh"),
            raw_sigma_kmh=_optional_finite_float(row, "raw_sigma_kmh"),
            final_speed_kmh=_optional_finite_float(row, "projected_final_speed_kmh"),
            final_sigma_kmh=_optional_finite_float(row, "final_sigma_kmh"),
            gt_speed_kmh=_required_finite_float(row, "gt_speed_kmh"),
            signed_error_kmh=_optional_finite_float(row, "signed_error_kmh"),
            interval_status=_required_text_value(row, "interval_status"),
            interval_reason=_optional_text_value(row, "interval_reason"),
            p50_lower_kmh=_optional_finite_float(row, "p50_lower_kmh"),
            p50_upper_kmh=_optional_finite_float(row, "p50_upper_kmh"),
            p90_lower_kmh=_optional_finite_float(row, "p90_lower_kmh"),
            p90_upper_kmh=_optional_finite_float(row, "p90_upper_kmh"),
        )
        for row in frozen
    )


def _adjudicate(
    candidate_scopes: Mapping[str, Mapping[str, object]],
    reference_scopes: Mapping[str, Mapping[str, object]],
    intervals: Mapping[str, object],
) -> dict[str, object]:
    scope_checks = {
        scope: _same_cohort(
            candidate_scopes.get(scope, {}),
            reference_scopes.get(scope, {}),
        )
        and _not_worse(
            candidate_scopes.get(scope, {}),
            reference_scopes.get(scope, {}),
        )
        for scope in _REQUIRED_POINT_SCOPES
    }
    pooled = candidate_scopes.get("pooled", {})
    success_count = pooled.get("success_count", FIXED_DENOMINATOR)
    point_complete = _count_equals(success_count, FIXED_DENOMINATOR)
    point_passed = point_complete and all(scope_checks.values())
    p50 = intervals.get("P50")
    p90 = intervals.get("P90")
    interval_checks = {
        "complete": _count_equals(intervals.get("interval_success_count"), FIXED_DENOMINATOR),
        "uncertainty_failure_zero": _count_equals(intervals.get("uncertainty_failure_count"), 0),
        "calibration_failure_zero": _count_equals(intervals.get("calibration_failure_count"), 0),
        "p50_coverage": isinstance(p50, Mapping) and _count_at_least(p50.get("coverage_count"), 35),
        "p90_coverage": isinstance(p90, Mapping) and _count_at_least(p90.get("coverage_count"), 64),
    }
    interval_passed = all(interval_checks.values())
    admitted = point_passed and interval_passed
    return {
        "promotion_status": "admitted" if admitted else "not_admitted",
        "point_model_status": "passed" if point_passed else "failed",
        "interval_model_status": "passed" if interval_passed else "failed",
        "point_scope_checks": scope_checks,
        "interval_checks": interval_checks,
        "retained_winner_candidate_id": (H7_CANDIDATE_ID if admitted else _REFERENCE_CANDIDATE_ID),
        "stop_reason": "set01_gate_passed" if admitted else "set01_gate_failed",
        "may_trigger_set03": False,
    }


def _same_cohort(
    candidate: Mapping[str, object],
    reference: Mapping[str, object],
) -> bool:
    if "denominator" not in candidate and "denominator" not in reference:
        return True
    left = candidate.get("denominator")
    right = reference.get("denominator")
    return (
        isinstance(left, int)
        and not isinstance(left, bool)
        and isinstance(right, int)
        and not isinstance(right, bool)
        and left == right
        and left > 0
    )


def _not_worse(candidate: Mapping[str, object], reference: Mapping[str, object]) -> bool:
    cm = _finite_float(candidate.get("mae_kmh"))
    cr = _finite_float(reference.get("mae_kmh"))
    cx = _finite_float(candidate.get("rmse_kmh"))
    rx = _finite_float(reference.get("rmse_kmh"))
    if cm is None or cr is None or cx is None or rx is None:
        return False
    return cm <= cr + 1e-9 and cx <= rx + 1e-9


def _bootstrap(rows: Iterable[Mapping[str, object]]) -> dict[str, object]:
    frozen = tuple(rows)
    errors_complete = len(frozen) == FIXED_DENOMINATOR and all(
        _finite_number(row.get("signed_error_kmh")) for row in frozen
    )
    if not errors_complete:
        return {
            "status": "unavailable",
            "reason": "point_incomplete",
            "iterations": 10000,
            "seed": 0,
            "cluster_ids": list(_BLOCKS),
            "interval_bootstrap_status": "unavailable_fixed_denominator_failure",
            "interval_valid_iterations": 0,
            "mae_kmh_95ci": None,
            "rmse_kmh_95ci": None,
            "p50_coverage_95ci": None,
            "p90_coverage_95ci": None,
            "p50_mean_width_kmh_95ci": None,
            "p90_mean_width_kmh_95ci": None,
        }
    result = cluster_bootstrap_metrics(_h5_measurements(frozen))
    return {"status": "available", "reason": None, **result}


def _manifest(
    *,
    repo_root: Path,
    config: Mapping[str, Any],
    config_path: Path,
    gate: Mapping[str, object],
    payloads: Mapping[str, object],
    promotion: Mapping[str, object],
    output_hashes: Mapping[str, str],
    deterministic_receipt_sha256: str,
    provenance: Mapping[str, object],
) -> dict[str, object]:
    frozen_inputs = _mapping(config, "frozen_inputs")
    candidate = _mapping(config, "candidate")
    intervals_config = _mapping(config, "interval_protocol")
    point_payload = _mapping(payloads, "point_metrics.json")
    point = _mapping(_mapping(point_payload, "candidates"), H7_CANDIDATE_ID)
    interval_payload = _mapping(payloads, "interval_diagnostics.json")
    intervals = _mapping(interval_payload, "metrics")
    folds = _mapping(payloads, "fold_calibrations.json")
    lineage = _mapping(payloads, "lineage_audit.json")
    manifest = {
        "schema_version": 1,
        "stage_id": H7_STAGE_ID,
        "candidate_namespace": H7_STAGE_ID,
        "primary_candidate_id": H7_CANDIDATE_ID,
        "research_gate_receipt_sha256": _RESEARCH_RECEIPT_SHA256,
        "source_commit": _text(provenance, "git_commit"),
        "research_gate_source_commit": _text(gate, "source_commit"),
        "config_sha256": sha256_file(config_path),
        "queue_hash": _mapping(frozen_inputs, "queue").get("measurement_ids_hash"),
        "observation_cache_hash": frozen_inputs.get("observation_cache_hash"),
        "association_hash": frozen_inputs.get("association_hash"),
        "truth_window_hash": frozen_inputs.get("truth_window_hash"),
        "h5_status": frozen_inputs.get("h5_status"),
        "h6_status": frozen_inputs.get("h6_status"),
        "h5_rejudgment_forbidden": frozen_inputs.get("h5_rejudgment_forbidden"),
        "h6_rejudgment_forbidden": frozen_inputs.get("h6_rejudgment_forbidden"),
        "raw_projection_hash_algorithm": CANONICAL_HASH_ALGORITHM,
        "raw_projection_fields": list(RAW_PROJECTION_FIELDS),
        "raw_point_projection_hash": lineage.get("raw_point_projection_hash"),
        "fold_contract_hash": canonical_hash(_mapping(config, "fold_protocol")),
        "fold_calibration_hash": canonical_hash(folds),
        "projection_formula_hash": canonical_hash(candidate.get("projection")),
        "sigma_formula_hash": canonical_hash(candidate.get("sigma_policy")),
        "projection_states": list(intervals_config.get("projection_states", ())),
        "projection_counts": {
            key: intervals.get(key)
            for key in (
                "projection_count",
                "negative_before_projection_count",
                "zero_after_projection_count",
            )
        },
        "point_counts": {
            key: point.get(key)
            for key in (
                "denominator",
                "success_count",
                "rejection_count",
                "failure_count",
            )
        },
        "interval_counts": {
            key: intervals.get(key)
            for key in (
                "fixed_denominator",
                "interval_success_count",
                "interval_failure_count",
                "point_failure_count",
                "uncertainty_failure_count",
                "calibration_failure_count",
                "nonfinite_interval_count",
            )
        },
        "interval_lower_support_clipping_count": intervals.get(
            "interval_lower_support_clipping_count"
        ),
        "interval_lower_support_clipping_hash": intervals.get(
            "interval_lower_support_clipping_hash"
        ),
        "interval_failure_reason_enum": list(
            intervals_config.get("interval_failure_categories", ())
        ),
        "fixed_denominator": FIXED_DENOMINATOR,
        "output_hashes": dict(sorted(output_hashes.items())),
        "stop_reason": promotion.get("stop_reason"),
        "promotion_status": promotion.get("promotion_status"),
        "retained_winner_candidate_id": promotion.get("retained_winner_candidate_id"),
        "may_trigger_set03": False,
        "deterministic_rerun_receipt_sha256": deterministic_receipt_sha256,
        "deterministic_output_hashes": dict(sorted(output_hashes.items())),
        "set_access": _set_access_receipt(),
        "repository_provenance": _jsonable(provenance),
        "repo_root": str(repo_root),
    }
    required = _mapping(config, "manifest_contract").get("required_fields")
    if (
        not isinstance(required, list)
        or any(not isinstance(field, str) for field in required)
        or any(field not in manifest for field in required)
    ):
        raise ValueError("H7 manifest does not satisfy every preregistered field")
    return manifest


def _lineage(
    rows: Iterable[Mapping[str, object]],
    raw_rows: Iterable[H5RawPrediction],
    raw_hash: str,
    strata_labels: Mapping[str, Mapping[str, str]],
) -> dict[str, object]:
    frozen = tuple(rows)
    raw = tuple(raw_rows)
    if len(raw) != FIXED_DENOMINATOR:
        raise ValueError("H7 raw lineage requires 72 rows")
    for row in raw:
        mapping = row.to_mapping()
        if any(field not in mapping for field in RAW_PROJECTION_FIELDS):
            raise ValueError("H7 raw projection payload misses a frozen field")
    clipping_rows = [
        {
            "measurement_id": row["measurement_id"],
            "p50": row["p50_lower_support_clipping_count"],
            "p90": row["p90_lower_support_clipping_count"],
        }
        for row in frozen
    ]
    return {
        "raw_point_projection_hash": raw_hash,
        "raw_projection_fields": list(RAW_PROJECTION_FIELDS),
        "raw_projection_row_count": len(raw),
        "projected_point_hash": canonical_hash(
            [
                {
                    key: row[key]
                    for key in (
                        "measurement_id",
                        "signed_final_speed_kmh",
                        "projected_final_speed_kmh",
                        "point_status",
                    )
                }
                for row in frozen
            ]
        ),
        "projection_count_total": sum(
            _required_non_negative_int(row, "projection_count") for row in frozen
        ),
        "projection_counts_hash": canonical_hash(
            [
                {
                    "measurement_id": row["measurement_id"],
                    "projection_count": row["projection_count"],
                    "negative_before_projection": row["negative_before_projection"],
                    "zero_after_projection": row["zero_after_projection"],
                }
                for row in frozen
            ]
        ),
        "interval_lower_support_clipping_count": sum(
            _required_non_negative_int(row, "p50_lower_support_clipping_count")
            + _required_non_negative_int(row, "p90_lower_support_clipping_count")
            for row in frozen
        ),
        "interval_lower_support_clipping_hash": canonical_hash(clipping_rows),
        "all_success_projection_count_one": all(
            row.get("point_status") != "success" or row.get("projection_count") == 1
            for row in frozen
        ),
        "strata_labels_hash": canonical_hash(strata_labels),
        "set_access": _set_access_receipt(),
    }


def _jsonl(rows: Iterable[Mapping[str, object]]) -> bytes:
    ordered = sorted(rows, key=lambda row: str(row.get("measurement_id", "")))
    return (
        "\n".join(
            json.dumps(
                _jsonable(row),
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            for row in ordered
        )
        + "\n"
    ).encode("utf-8")


def _percentile(values: Iterable[float], quantile: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    index = min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _finite_number(value: object) -> bool:
    return _finite_float(value) is not None


def _finite_float(value: object) -> float | None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        return None
    return float(value)


def _required_finite_float(mapping: Mapping[str, object], key: str) -> float:
    value = _finite_float(mapping.get(key))
    if value is None:
        raise ValueError(f"H7 field must be finite: {key}")
    return value


def _optional_finite_float(
    mapping: Mapping[str, object],
    key: str,
) -> float | None:
    raw = mapping.get(key)
    if raw is None:
        return None
    value = _finite_float(raw)
    if value is None:
        raise ValueError(f"H7 optional field must be finite when present: {key}")
    return value


def _required_non_negative_int(mapping: Mapping[str, object], key: str) -> int:
    value = mapping.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"H7 field must be a non-negative integer: {key}")
    return value


def _required_text_value(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"H7 field must be non-empty text: {key}")
    return value


def _optional_text_value(mapping: Mapping[str, object], key: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"H7 optional field must be non-empty text when present: {key}")
    return value


def _count_equals(value: object, expected: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == expected


def _count_at_least(value: object, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _mapping(mapping: Mapping[str, object], key: str) -> Mapping[str, Any]:
    value = mapping.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"missing mapping field: {key}")
    result: dict[str, Any] = {}
    for item_key, item_value in value.items():
        if not isinstance(item_key, str):
            raise ValueError(f"mapping field has a non-text key: {key}")
        result[item_key] = item_value
    return result


def _string_mapping(mapping: Mapping[str, object], key: str) -> dict[str, str]:
    value = _mapping(mapping, key)
    result: dict[str, str] = {}
    for item_key, item_value in value.items():
        if not isinstance(item_value, str) or not item_value:
            raise ValueError(f"mapping field must contain non-empty text values: {key}")
        result[item_key] = item_value
    return result


def _text(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"missing text field: {key}")
    return value


def _read_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"H7 JSON artifact is unreadable: {path}") from exc
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"H7 JSON artifact must be an object: {path}")
    return value


def _jsonable(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _payload_bytes(payloads: Mapping[str, object]) -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    for name in sorted(payloads):
        payload = payloads[name]
        result[name] = payload if isinstance(payload, bytes) else _json_bytes(payload)
    return result


def _payload_hashes(payloads: Mapping[str, object]) -> dict[str, str]:
    return {
        name: hashlib.sha256(payload).hexdigest()
        for name, payload in _payload_bytes(payloads).items()
    }


def _payloads_byte_identical(
    first: Mapping[str, object],
    second: Mapping[str, object],
) -> bool:
    return _payload_bytes(first) == _payload_bytes(second)


def _determinism_receipt(
    first: Mapping[str, object],
    second: Mapping[str, object],
) -> dict[str, object]:
    first_bytes = _payload_bytes(first)
    second_bytes = _payload_bytes(second)
    return {
        "computation_count": 2,
        "byte_identical": first_bytes == second_bytes,
        "first_output_hashes": _payload_hashes(first_bytes),
        "second_output_hashes": _payload_hashes(second_bytes),
    }


def _set_access_receipt() -> dict[str, bool]:
    return {
        "set01_accessed": True,
        "set03_accessed": False,
        "set02_set04_set05_accessed": False,
        "tumtraf_accessed": False,
        "infra_3drc_accessed": False,
    }


def _write_bytes_noreplace(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(descriptor)


def _publish_bytes(output_path: Path, files: Mapping[str, bytes]) -> None:
    if tuple(sorted(files)) != tuple(sorted(REQUIRED_OUTPUT_FILES)):
        raise ValueError("H7 output filename set differs from the frozen 10-file contract")
    if any(not isinstance(payload, bytes) for payload in files.values()):
        raise TypeError("H7 published payloads must already be bytes")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        output_path.lstat()
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(f"H7 output already exists: {output_path}")
    staging: Path | None = Path(
        tempfile.mkdtemp(prefix=".set01_h7_nonnegative_", dir=output_path.parent)
    )
    try:
        if staging is None:
            raise RuntimeError("H7 staging directory was not created")
        staging_path = staging
        for name in sorted(files):
            _write_bytes_noreplace(staging_path / name, files[name])
        publish_directory_noreplace(staging_path, output_path)
        staging = None
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UTFPR H7 Set01 nonnegative OOF projection")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    result = run_set01_h7(args.config, repo_root=args.repo_root)
    print(json.dumps(result["ledger"], ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
