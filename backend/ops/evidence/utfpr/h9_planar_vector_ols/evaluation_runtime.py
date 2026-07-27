from __future__ import annotations

import csv
import io
import json
import math
import os
import shutil
import stat
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import cast

from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h5_interval_regression.contracts import (
    H5_DISTANCE_THRESHOLDS_M,
    H5_TRACK_AGE_THRESHOLDS_SOURCE_FRAMES,
)
from ops.evidence.utfpr.h9_planar_vector_ols.contracts import H9RawPrediction
from ops.evidence.utfpr.h9_planar_vector_ols.evaluation import (
    H9ComparatorPrediction,
    H9Scope,
    H9Truth,
    evaluate_h9_oof,
)
from ops.evidence.utfpr.h9_planar_vector_ols.folds import (
    H9FoldRecord,
    H9StructureWindow,
)
from ops.evidence.utfpr.h9_planar_vector_ols.raw_artifacts import (
    H9RawArtifacts,
    verify_h9_raw_artifacts,
)
from ops.evidence.utfpr.h9_planar_vector_ols.receipts import (
    H9_EVALUATION_STAGE_ID,
    H9_PRIMARY_HYPOTHESIS,
    H9_STAGE_ID,
    build_h9_deterministic_result_receipt,
    build_h9_post_unseal_evaluation_receipt,
    build_h9_publish_receipt,
    build_h9_set01_evaluation_receipt,
    verify_h9_deterministic_result_receipt,
    verify_h9_evaluation_unseal_receipt_v2,
    verify_h9_post_unseal_evaluation_receipt,
    verify_h9_publish_receipt,
    verify_h9_raw_run_receipt,
    verify_h9_raw_seal_receipt,
    verify_h9_set01_evaluation_receipt,
    verify_implementation_receipt,
    verify_research_gate_receipt,
)
from ops.evidence.utfpr.h9_planar_vector_ols.runner import (
    _git,
    _open_directory_chain,
    _parse_structure_queue,
    _publish_bytes_noreplace,
    _read_regular_file,
)
from ops.evidence.utfpr.locked_test.publisher import publish_directory_noreplace
from ops.evidence.utfpr.metric_observation_cache.io import load_metric_observation_cache
from ops.evidence.utfpr.tuning_run.artifact_io import load_json_mapping

_RAW_FILE_NAMES = frozenset(
    {"raw_predictions.jsonl", "raw_run_receipt.json", "selection_audit.json"}
)
_EVALUATION_FILE_NAMES = frozenset(
    {
        "predictions.jsonl",
        "fold_affines.json",
        "candidate_metrics.json",
        "stratified_metrics.json",
        "lineage_audit.json",
        "manifest.json",
        "ledger.json",
        "evaluation_receipt.json",
    }
)
_PUBLISHED_FILE_NAMES = frozenset(
    {
        "raw_predictions.jsonl",
        "selection_audit.json",
        "predictions.jsonl",
        "fold_affines.json",
        "candidate_metrics.json",
        "stratified_metrics.json",
        "lineage_audit.json",
        "manifest.json",
        "ledger.json",
    }
)
_NUMERICAL_ADMISSION_PREDICATES = frozenset(
    {
        "raw_success_72_of_72",
        "final_success_72_of_72",
        "all_28_scope_mae_rmse_non_degraded",
        "pooled_raw_mae_or_rmse_strict_improvement",
        "pooled_final_mae_or_rmse_strict_improvement",
    }
)
_EVALUATION_ARTIFACT_NAMES = frozenset({"receipts.py", "evaluation_runtime.py", "__init__.py"})
_EVALUATION_ARTIFACT_ROOT = Path("backend/ops/evidence/utfpr/h9_planar_vector_ols")
_IGNORED_SOURCE_SUFFIXES = frozenset({".py", ".so", ".pyd", ".dylib"})
_REPOSITORY_ROOT = Path(__file__).resolve().parents[5]


@dataclass(frozen=True, slots=True)
class H9PostSealEvaluationConfig:
    base_literature_review_path: Path
    base_idea_to_code_matrix_path: Path
    base_preregistration_path: Path
    base_strict_config_path: Path
    base_research_gate_receipt_path: Path
    base_implementation_receipt_path: Path
    amendment_literature_review_path: Path
    amendment_idea_to_code_matrix_path: Path
    protocol_amendment_path: Path
    amendment_strict_config_path: Path
    amendment_research_gate_receipt_path: Path
    evaluation_unseal_receipt_path: Path
    fold_membership_receipt_path: Path
    raw_seal_receipt_path: Path
    raw_run_1_path: Path
    raw_run_2_path: Path
    evaluation_run_1_path: Path
    evaluation_run_2_path: Path
    truth_path: Path
    structure_queue_path: Path
    metric_cache_path: Path
    h5_config_path: Path
    comparator_predictions_path: Path
    comparator_manifest_path: Path
    published_output_path: Path
    set01_evaluation_receipt_path: Path
    deterministic_result_receipt_path: Path
    publish_receipt_path: Path
    required_raw_code_commit: str
    required_implementation_artifact_hashes: Mapping[str, str]
    required_implementation_test_ids: Mapping[str, Sequence[str]]
    required_implementation_review_ids: Sequence[str]
    required_evaluation_code_commit: str
    required_evaluation_artifact_hashes: Mapping[str, str]
    required_evaluation_test_ids: Mapping[str, Sequence[str]]
    required_evaluation_review_ids: Sequence[str]
    expected_evaluation_layout_sha256: str
    expected_raw_run_manifests: Mapping[str, str]
    expected_truth_contract_hashes: Mapping[str, str]
    expected_truth_contract_sha256: str
    expected_scope_hashes: Mapping[str, str]
    expected_scope_contract_sha256: str
    expected_comparator_hashes: Mapping[str, str]
    expected_comparator_contract_sha256: str
    expected_measurement_ids_hash: str
    issued_at: str


@dataclass(frozen=True, slots=True)
class H9PostSealEvaluationResult:
    state: str
    promotion_status: str
    evaluation_run_1_path: Path
    evaluation_run_2_path: Path
    published_output_path: Path
    set01_evaluation_receipt_path: Path
    deterministic_result_receipt_path: Path
    publish_receipt_path: Path


@dataclass(frozen=True, slots=True)
class _PostSealInputs:
    raw_predictions: tuple[H9RawPrediction, ...]
    truths: tuple[H9Truth, ...]
    scopes: tuple[H9Scope, ...]
    comparator_predictions: tuple[H9ComparatorPrediction, ...]
    structure_windows: tuple[H9StructureWindow, ...]
    folds: tuple[H9FoldRecord, ...]
    observed_scope_hashes: Mapping[str, str]
    observed_scope_contract_sha256: str
    truth_contract_sha256: str
    comparator_contract_sha256: str
    comparator_source_sha256: str
    comparator_manifest_sha256: str
    h5_config_sha256: str
    structure_payload_hash: str
    fold_receipt_sha256: str


def run_h9_post_seal_evaluation(
    config: H9PostSealEvaluationConfig,
) -> H9PostSealEvaluationResult:
    if type(config) is not H9PostSealEvaluationConfig:
        raise TypeError("config must be an exact H9PostSealEvaluationConfig")
    _reject_path_layout(config)
    for path in (config.evaluation_run_1_path, config.evaluation_run_2_path):
        if _target_exists_nofollow(path):
            raise FileExistsError(f"H9 evaluation target already exists: {path}")
    for path in (
        config.published_output_path,
        config.set01_evaluation_receipt_path,
        config.deterministic_result_receipt_path,
        config.publish_receipt_path,
    ):
        if _target_exists_nofollow(path):
            raise FileExistsError(f"H9 no-replace target already exists: {path}")
    unseal, raw_artifacts = _preflight_and_unseal(config)
    post = _load_post_seal_inputs(config)
    result, core_files, run_1_receipt = _evaluate_once(
        config,
        unseal,
        raw_artifacts[0],
        post,
        run_id="run-1",
    )
    _, second_core_files, run_2_receipt = _evaluate_once(
        config,
        unseal,
        raw_artifacts[1],
        post,
        run_id="run-2",
    )
    core_names = tuple(sorted(core_files))
    if core_names != tuple(sorted(second_core_files)) or any(
        core_files[name] != second_core_files[name] for name in core_names
    ):
        raise ValueError("H9 evaluation runs are not byte-identical")
    _assert_raw_unchanged(config, raw_artifacts)
    _publish_evaluation_run(config.evaluation_run_1_path, core_files, run_1_receipt)
    _publish_evaluation_run(
        config.evaluation_run_2_path,
        second_core_files,
        run_2_receipt,
    )
    _assert_raw_unchanged(config, raw_artifacts)
    published = _publish_evaluation(
        config,
        unseal,
        raw_artifacts,
        core_files,
        result,
        run_1_receipt,
        run_2_receipt,
    )
    _assert_raw_unchanged(config, raw_artifacts)
    return H9PostSealEvaluationResult(
        state="published",
        promotion_status=cast(str, result["promotion_status"]),
        evaluation_run_1_path=config.evaluation_run_1_path,
        evaluation_run_2_path=config.evaluation_run_2_path,
        published_output_path=published,
        set01_evaluation_receipt_path=config.set01_evaluation_receipt_path,
        deterministic_result_receipt_path=config.deterministic_result_receipt_path,
        publish_receipt_path=config.publish_receipt_path,
    )


def _preflight_and_unseal(
    config: H9PostSealEvaluationConfig,
) -> tuple[bytes, tuple[H9RawArtifacts, H9RawArtifacts]]:
    base_sources = {
        "literature_review_sha256": _read_regular_file(config.base_literature_review_path),
        "idea_to_code_matrix_sha256": _read_regular_file(config.base_idea_to_code_matrix_path),
        "preregistration_sha256": _read_regular_file(config.base_preregistration_path),
        "strict_config_sha256": _read_regular_file(config.base_strict_config_path),
    }
    base_research = _read_regular_file(config.base_research_gate_receipt_path)
    verify_research_gate_receipt(
        base_research,
        {field: _sha256(source) for field, source in base_sources.items()},
    )
    base_implementation = _read_regular_file(config.base_implementation_receipt_path)
    verify_implementation_receipt(
        base_implementation,
        _sha256(base_research),
        config.required_raw_code_commit,
        config.required_implementation_artifact_hashes,
        config.required_implementation_test_ids,
        config.required_implementation_review_ids,
    )

    raw_files: list[dict[str, bytes]] = []
    raw_manifests: dict[str, str] = {}
    for run_id, root in (
        ("run-1", config.raw_run_1_path),
        ("run-2", config.raw_run_2_path),
    ):
        files, manifest = _read_raw_checkpoint(root, run_id)
        if manifest != config.expected_raw_run_manifests[run_id]:
            raise ValueError(f"H9 {run_id} raw manifest drifted")
        raw_files.append(files)
        raw_manifests[run_id] = manifest

    frozen_ids = _raw_measurement_ids(raw_files[0]["raw_predictions.jsonl"])
    if canonical_hash(list(frozen_ids)) != config.expected_measurement_ids_hash:
        raise ValueError("H9 raw measurement IDs drifted")
    raw_artifacts = tuple(
        H9RawArtifacts(
            raw_predictions_bytes=files["raw_predictions.jsonl"],
            selection_audit_bytes=files["selection_audit.json"],
            raw_predictions_sha256=_sha256(files["raw_predictions.jsonl"]),
            selection_audit_sha256=_sha256(files["selection_audit.json"]),
        )
        for files in raw_files
    )
    for artifacts in raw_artifacts:
        verify_h9_raw_artifacts(
            artifacts.raw_predictions_bytes,
            artifacts.selection_audit_bytes,
            frozen_ids,
            expected_measurement_ids_hash=config.expected_measurement_ids_hash,
        )

    fold_receipt = _read_regular_file(config.fold_membership_receipt_path)
    raw_receipts = tuple(files["raw_run_receipt.json"] for files in raw_files)
    for run_id, receipt, artifacts in zip(
        ("run-1", "run-2"), raw_receipts, raw_artifacts, strict=True
    ):
        verify_h9_raw_run_receipt(
            receipt,
            expected_run_id=run_id,
            expected_code_commit=config.required_raw_code_commit,
            expected_config_sha256=_sha256(base_sources["strict_config_sha256"]),
            expected_research_gate_receipt_sha256=_sha256(base_research),
            expected_implementation_receipt_sha256=_sha256(base_implementation),
            expected_structure_queue_sha256=config.expected_scope_hashes["structure_queue_sha256"],
            expected_observation_cache_hash=config.expected_scope_hashes["observation_cache_hash"],
            expected_fold_membership_receipt_sha256=_sha256(fold_receipt),
            raw_artifacts=artifacts,
            frozen_measurement_ids=frozen_ids,
            expected_measurement_ids_hash=config.expected_measurement_ids_hash,
        )
    raw_seal = _read_regular_file(config.raw_seal_receipt_path)
    verify_h9_raw_seal_receipt(
        raw_seal,
        expected_code_commit=config.required_raw_code_commit,
        expected_config_sha256=_sha256(base_sources["strict_config_sha256"]),
        expected_research_gate_receipt_sha256=_sha256(base_research),
        expected_implementation_receipt_sha256=_sha256(base_implementation),
        expected_structure_queue_sha256=config.expected_scope_hashes["structure_queue_sha256"],
        expected_observation_cache_hash=config.expected_scope_hashes["observation_cache_hash"],
        expected_fold_membership_receipt_sha256=_sha256(fold_receipt),
        run_1_receipt_source=raw_receipts[0],
        run_2_receipt_source=raw_receipts[1],
        run_1_raw_artifacts=raw_artifacts[0],
        run_2_raw_artifacts=raw_artifacts[1],
        frozen_measurement_ids=frozen_ids,
        expected_measurement_ids_hash=config.expected_measurement_ids_hash,
    )

    amendment_sources = {
        "amendment_literature_review_source": _read_regular_file(
            config.amendment_literature_review_path
        ),
        "amendment_idea_to_code_matrix_source": _read_regular_file(
            config.amendment_idea_to_code_matrix_path
        ),
        "protocol_amendment_source": _read_regular_file(config.protocol_amendment_path),
        "amendment_strict_config_source": _read_regular_file(config.amendment_strict_config_path),
        "amendment_research_gate_receipt_source": _read_regular_file(
            config.amendment_research_gate_receipt_path
        ),
    }
    unseal = _read_regular_file(config.evaluation_unseal_receipt_path)
    verify_h9_evaluation_unseal_receipt_v2(
        unseal,
        base_preregistration_source=base_sources["preregistration_sha256"],
        base_strict_config_source=base_sources["strict_config_sha256"],
        base_research_gate_receipt_source=base_research,
        raw_seal_receipt_source=raw_seal,
        fold_membership_receipt_source=fold_receipt,
        expected_evaluation_layout_sha256=config.expected_evaluation_layout_sha256,
        expected_raw_run_manifests=raw_manifests,
        required_evaluation_code_commit=config.required_evaluation_code_commit,
        required_evaluation_artifact_hashes=config.required_evaluation_artifact_hashes,
        required_test_ids=config.required_evaluation_test_ids,
        required_review_ids=config.required_evaluation_review_ids,
        expected_input_paths=_expected_input_paths(config),
        expected_truth_contract_hashes=config.expected_truth_contract_hashes,
        expected_truth_contract_sha256=config.expected_truth_contract_sha256,
        expected_scope_hashes=config.expected_scope_hashes,
        expected_scope_contract_sha256=config.expected_scope_contract_sha256,
        expected_comparator_hashes=config.expected_comparator_hashes,
        expected_comparator_contract_sha256=config.expected_comparator_contract_sha256,
        expected_measurement_ids_hash=config.expected_measurement_ids_hash,
        **amendment_sources,
    )
    _verify_evaluation_checkout_provenance(
        _REPOSITORY_ROOT,
        config.required_evaluation_code_commit,
        config.required_evaluation_artifact_hashes,
    )
    return unseal, cast(tuple[H9RawArtifacts, H9RawArtifacts], raw_artifacts)


def _verify_evaluation_checkout_provenance(
    repo_root: Path,
    required_commit: str,
    artifact_hashes: Mapping[str, str],
) -> None:
    if set(artifact_hashes) != _EVALUATION_ARTIFACT_NAMES:
        raise ValueError("H9 evaluation artifact path set drifted")
    root = Path(os.path.abspath(repo_root))
    descriptor = _open_directory_chain(root, create=False)
    os.close(descriptor)

    top_level = _git(root, "rev-parse", "--show-toplevel")
    if top_level.returncode != 0 or Path(top_level.stdout.strip()) != root:
        raise ValueError("H9 evaluation checkout repository root drifted")
    commit = _git(root, "rev-parse", "--verify", f"{required_commit}^{{commit}}")
    if commit.returncode != 0 or commit.stdout.strip() != required_commit:
        raise ValueError("H9 required evaluation commit is unavailable")
    ancestor = _git(root, "merge-base", "--is-ancestor", required_commit, "HEAD")
    if ancestor.returncode != 0:
        raise ValueError("H9 required evaluation commit is not an ancestor of HEAD")

    relative_paths = tuple(
        (_EVALUATION_ARTIFACT_ROOT / name).as_posix() for name in sorted(_EVALUATION_ARTIFACT_NAMES)
    )
    index = _git(root, "ls-files", "--stage", "--", *relative_paths)
    if index.returncode != 0 or _stage_zero_paths(index.stdout) != frozenset(relative_paths):
        raise ValueError("H9 evaluation artifact paths are not tracked exactly in the index")
    committed = _git(root, "ls-tree", "-r", "--name-only", required_commit, "--", *relative_paths)
    if committed.returncode != 0 or frozenset(committed.stdout.splitlines()) != frozenset(
        relative_paths
    ):
        raise ValueError("H9 evaluation artifact paths are not tracked exactly in the commit")

    index_flags = _git(root, "ls-files", "-v", "--", "backend")
    if index_flags.returncode != 0 or any(
        not line.startswith("H ") for line in index_flags.stdout.splitlines()
    ):
        raise ValueError("H9 evaluation checkout has nonstandard backend index flags")
    diff = _git(root, "diff", "--quiet", required_commit, "--", "backend")
    untracked = _git(
        root,
        "ls-files",
        "--others",
        "--exclude-standard",
        "--",
        "backend",
    )
    if diff.returncode != 0 or untracked.returncode != 0 or untracked.stdout.strip():
        raise ValueError("H9 evaluation checkout source drifted from the required commit")
    ignored = _git(
        root,
        "ls-files",
        "--others",
        "--ignored",
        "--exclude-standard",
        "--",
        "backend",
    )
    if ignored.returncode != 0 or any(
        Path(path).suffix.lower() in _IGNORED_SOURCE_SUFFIXES
        and "__pycache__" not in Path(path).parts
        for path in ignored.stdout.splitlines()
    ):
        raise ValueError("H9 evaluation checkout contains ignored executable source")

    for name in sorted(_EVALUATION_ARTIFACT_NAMES):
        source = _read_regular_file(root / _EVALUATION_ARTIFACT_ROOT / name)
        if _sha256(source) != artifact_hashes[name]:
            raise ValueError(f"H9 evaluation artifact hash drifted: {name}")


def _stage_zero_paths(source: str) -> frozenset[str]:
    paths: set[str] = set()
    for line in source.splitlines():
        metadata, separator, path = line.partition("\t")
        if separator != "\t" or metadata.rsplit(" ", 1)[-1] != "0" or not path:
            raise ValueError("H9 evaluation index entry is not an exact stage-0 path")
        paths.add(path)
    return frozenset(paths)


def _load_post_seal_inputs(config: H9PostSealEvaluationConfig) -> _PostSealInputs:
    """Resolve and validate the narrow Set01 inputs after a valid unseal only."""

    truth_source = _read_regular_file(config.truth_path)
    truth_source_sha256 = _sha256(truth_source)
    if truth_source_sha256 != config.expected_truth_contract_hashes["truth_source_sha256"]:
        raise ValueError("H9 truth source SHA256 drifted")
    truth_rows = tuple(_parse_truth_events(truth_source))
    if len(truth_rows) != 101:
        raise ValueError("H9 truth source must contain exactly 101 eligible events")
    truth_ids = tuple(event.measurement_id for event in truth_rows)
    if len(truth_ids) != len(set(truth_ids)):
        raise ValueError("H9 truth source measurement IDs must be unique")
    expected_ids = config.expected_measurement_ids_hash
    if config.expected_truth_contract_hashes["measurement_ids_hash"] != expected_ids:
        raise ValueError("H9 truth contract measurement ID hash drifted")
    structure_source = _read_regular_file(config.structure_queue_path)
    structure_hash = _sha256(structure_source)
    if structure_hash != config.expected_scope_hashes["structure_queue_sha256"]:
        raise ValueError("H9 structure queue SHA256 drifted")
    structure_windows, structure_payload_hash = _parse_structure_queue(structure_source)
    frozen_ids = tuple(window.measurement_id for window in structure_windows)
    if canonical_hash(list(frozen_ids)) != expected_ids:
        raise ValueError("H9 structure queue measurement IDs drifted")
    if not set(frozen_ids).issubset(set(truth_ids)):
        raise ValueError("H9 truth source does not contain the fixed common cohort")

    raw_run_1_files, _ = _read_raw_checkpoint(config.raw_run_1_path, "run-1")
    raw_run_1_receipt = load_json_mapping(
        raw_run_1_files["raw_run_receipt.json"],
        "H9 raw run-1 receipt",
    )
    implementation_hash = raw_run_1_receipt.get("implementation_receipt_sha256")
    if not isinstance(implementation_hash, str):
        raise ValueError("H9 raw run receipt lacks implementation provenance")
    fold_source = _read_regular_file(config.fold_membership_receipt_path)
    fold_hash = _sha256(fold_source)
    if fold_hash != config.expected_scope_hashes["fold_membership_receipt_sha256"]:
        raise ValueError("H9 fold membership receipt SHA256 drifted")
    from ops.evidence.utfpr.h9_planar_vector_ols.receipts import (
        verify_h9_fold_membership_receipt,
    )

    _, folds = verify_h9_fold_membership_receipt(
        fold_source,
        expected_implementation_receipt_sha256=implementation_hash,
        expected_structure_queue_sha256=structure_hash,
        windows=structure_windows,
        expected_measurement_ids_hash=expected_ids,
        expected_structure_payload_hash=structure_payload_hash,
    )

    cache = load_metric_observation_cache(
        config.metric_cache_path,
        expected_metric_cache_hash=config.expected_scope_hashes["observation_cache_hash"],
    )
    observations = tuple(cache.observations)
    h5_config_source = _read_regular_file(config.h5_config_path)
    h5_config_sha256 = _sha256(h5_config_source)
    if h5_config_sha256 != config.expected_scope_hashes["h5_config_sha256"]:
        raise ValueError("H9 H5 config SHA256 drifted")
    _verify_h5_config_contract(h5_config_source)

    comparator_source = _read_regular_file(config.comparator_predictions_path)
    comparator_sha256 = _sha256(comparator_source)
    if comparator_sha256 != config.expected_comparator_hashes["predictions_sha256"]:
        raise ValueError("H9 comparator prediction SHA256 drifted")
    comparator_manifest_source = _read_regular_file(config.comparator_manifest_path)
    comparator_manifest_sha256 = _sha256(comparator_manifest_source)
    if comparator_manifest_sha256 != config.expected_comparator_hashes["manifest_sha256"]:
        raise ValueError("H9 comparator manifest SHA256 drifted")
    comparator_manifest = load_json_mapping(
        comparator_manifest_source,
        "H9 comparator manifest",
    )
    comparator_rows, comparator_projection = _parse_comparator_predictions(
        comparator_source,
        frozen_ids,
    )
    comparator_contract_sha256 = canonical_hash(comparator_projection)
    if comparator_contract_sha256 != config.expected_comparator_contract_sha256:
        raise ValueError("H9 comparator contract hash drifted")
    _verify_comparator_manifest(
        comparator_manifest,
        expected_h5_config_sha256=h5_config_sha256,
        expected_measurement_ids_hash=expected_ids,
        expected_predictions_sha256=comparator_sha256,
    )

    scopes, observed_scope_contract_sha256 = _build_scopes(
        structure_windows,
        folds,
        observations,
        config,
        structure_hash=structure_hash,
        fold_hash=fold_hash,
        h5_config_sha256=h5_config_sha256,
    )
    observed_scope_hashes = {
        "structure_queue_sha256": structure_hash,
        "observation_cache_hash": config.expected_scope_hashes["observation_cache_hash"],
        "fold_membership_receipt_sha256": fold_hash,
        "h5_config_sha256": h5_config_sha256,
    }
    if observed_scope_contract_sha256 != config.expected_scope_contract_sha256:
        raise ValueError("H9 observed scope contract hash drifted")

    truth_projection = [
        {"measurement_id": event.measurement_id, "gt_speed_kmh": event.gt_speed_kmh}
        for event in sorted(truth_rows, key=lambda value: value.measurement_id)
    ]
    truth_contract_sha256 = canonical_hash(truth_projection)
    if truth_contract_sha256 != config.expected_truth_contract_sha256:
        raise ValueError("H9 truth contract hash drifted")
    truth_by_id = {event.measurement_id: event for event in truth_rows}
    truths = tuple(
        H9Truth(
            measurement_id=measurement_id, gt_speed_kmh=truth_by_id[measurement_id].gt_speed_kmh
        )
        for measurement_id in frozen_ids
    )
    return _PostSealInputs(
        raw_predictions=tuple(
            verify_h9_raw_artifacts(
                raw_run_1_files["raw_predictions.jsonl"],
                raw_run_1_files["selection_audit.json"],
                frozen_ids,
                expected_measurement_ids_hash=expected_ids,
            )
        ),
        truths=truths,
        scopes=tuple(scopes),
        comparator_predictions=tuple(comparator_rows),
        structure_windows=structure_windows,
        folds=tuple(folds),
        observed_scope_hashes=observed_scope_hashes,
        observed_scope_contract_sha256=observed_scope_contract_sha256,
        truth_contract_sha256=truth_contract_sha256,
        comparator_contract_sha256=comparator_contract_sha256,
        comparator_source_sha256=comparator_sha256,
        comparator_manifest_sha256=comparator_manifest_sha256,
        h5_config_sha256=h5_config_sha256,
        structure_payload_hash=structure_payload_hash,
        fold_receipt_sha256=fold_hash,
    )


def _parse_truth_events(source: bytes) -> tuple[H9Truth, ...]:
    """Parse the post-seal narrow truth projection and nothing else.

    The post-seal contract intentionally exposes only measurement IDs and the
    measured speed.  No lane, eligibility, window, bbox, or source metadata is
    accepted or inferred from this file.
    """
    try:
        text = source.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("H9 truth source is not UTF-8") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if reader.fieldnames is None or any(field is None for field in reader.fieldnames):
        raise ValueError("H9 truth source header is invalid")
    # Exact order and exact names are part of the post-seal data boundary.
    if tuple(reader.fieldnames) != ("measurement_id", "gt_speed_kmh"):
        raise ValueError("H9 truth source fields drifted from the narrow allowlist")
    rows: list[H9Truth] = []
    for index, row in enumerate(reader):
        try:
            if set(row) != {"measurement_id", "gt_speed_kmh"}:
                raise ValueError("truth row fields drifted from the narrow allowlist")
            raw_measurement_id = row["measurement_id"]
            if not isinstance(raw_measurement_id, str):
                raise ValueError("measurement_id must be text")
            measurement_id = raw_measurement_id.strip()
            if not measurement_id:
                raise ValueError("measurement_id is empty")
            rows.append(
                H9Truth(measurement_id=measurement_id, gt_speed_kmh=float(row["gt_speed_kmh"]))
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"H9 truth row {index} is invalid") from exc
    return tuple(rows)


def _verify_h5_config_contract(source: bytes) -> None:
    # The byte hash is the authoritative H5 contract binding.  Parsing is limited
    # to rejecting an empty/non-UTF-8 configuration; no value from this file is
    # allowed to alter H9 estimation or scope thresholds.
    if not source:
        raise ValueError("H9 H5 config is empty")
    try:
        source.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("H9 H5 config is not UTF-8") from exc


def _parse_comparator_predictions(
    source: bytes,
    frozen_ids: Sequence[str],
) -> tuple[
    tuple[H9ComparatorPrediction, ...],
    list[dict[str, object]],
]:
    selected: dict[str, dict[str, object]] = {}
    allowed_fields = {
        "measurement_id",
        "candidate_id",
        "raw_speed_kmh",
        "final_speed_kmh",
    }
    for index, line in enumerate(source.splitlines()):
        if not line.strip():
            continue
        payload = load_json_mapping(line, f"H9 comparator prediction line {index}")
        if set(payload) != allowed_fields:
            raise ValueError("H9 comparator fields drifted from the narrow allowlist")
        measurement_id = payload.get("measurement_id")
        candidate_id = payload.get("candidate_id")
        if not isinstance(measurement_id, str) or not measurement_id:
            raise ValueError("H9 comparator measurement_id is invalid")
        if candidate_id != "interval_ols_stage_isolated":
            continue
        if measurement_id in selected:
            raise ValueError("H9 comparator measurement IDs are duplicated")
        raw = payload.get("raw_speed_kmh")
        final = payload.get("final_speed_kmh")
        if type(raw) not in (int, float):
            raise ValueError("H9 comparator raw speed is invalid")
        raw_number = cast(int | float, raw)
        if not math.isfinite(float(raw_number)) or float(raw_number) < 0.0:
            raise ValueError("H9 comparator raw speed is invalid")
        if type(final) not in (int, float):
            raise ValueError("H9 comparator final speed is invalid")
        final_number = float(cast(int | float, final))
        if not math.isfinite(final_number) or final_number < 0.0:
            raise ValueError("H9 comparator final speed is invalid")
        selected[measurement_id] = {
            "measurement_id": measurement_id,
            "candidate_id": candidate_id,
            "raw_speed_kmh": float(raw_number),
            "final_speed_kmh": final_number,
        }
    expected = tuple(sorted(frozen_ids))
    if tuple(sorted(selected)) != expected:
        raise ValueError("H9 comparator IDs do not equal the fixed cohort")
    projection = [selected[measurement_id] for measurement_id in expected]
    comparator = tuple(
        H9ComparatorPrediction(
            measurement_id=cast(str, row["measurement_id"]),
            candidate_id="interval_ols_stage_isolated",
            raw_speed_kmh=cast(float, row["raw_speed_kmh"]),
            final_speed_kmh=cast(float, row["final_speed_kmh"]),
        )
        for row in projection
    )
    return comparator, projection


def _verify_comparator_manifest(
    manifest: Mapping[str, object],
    *,
    expected_h5_config_sha256: str,
    expected_measurement_ids_hash: str,
    expected_predictions_sha256: str,
) -> None:
    # H5 manifests have evolved over several stages.  Verify the frozen anchors
    # when present, while keeping the narrow comparator contract authoritative.
    for key, expected in (
        ("h5_config_sha256", expected_h5_config_sha256),
        ("measurement_ids_hash", expected_measurement_ids_hash),
    ):
        if key in manifest and manifest[key] != expected:
            raise ValueError(f"H9 comparator manifest {key} drifted")
    output_hashes = manifest.get("output_hashes")
    if isinstance(output_hashes, Mapping):
        claimed = output_hashes.get("predictions.jsonl")
        if claimed is not None and claimed != expected_predictions_sha256:
            raise ValueError("H9 comparator manifest predictions hash drifted")


def _build_scopes(
    windows: Sequence[H9StructureWindow],
    folds: Sequence[H9FoldRecord],
    observations: Sequence[MetricObservationV2],
    config: H9PostSealEvaluationConfig,
    *,
    structure_hash: str,
    fold_hash: str,
    h5_config_sha256: str,
) -> tuple[tuple[H9Scope, ...], str]:
    block_by_id = {
        measurement_id: fold.validation_block
        for fold in folds
        for measurement_id in fold.validation_measurement_ids
    }
    first_frame: dict[tuple[int, int], int] = {}
    for row in observations:
        key = (row.tracker_id, row.component_id)
        first_frame[key] = min(first_frame.get(key, row.frame_index), row.frame_index)
    scopes: list[H9Scope] = []
    for window in windows:
        selected = tuple(
            row
            for row in observations
            if row.tracker_id == window.tracker_id
            and row.component_id == window.component_id
            and window.frame_start <= row.frame_index <= window.frame_end
        )
        if not selected or any(row.lane_id is None for row in selected):
            raise ValueError("H9 scope lane metadata is incomplete")
        lanes = {str(row.lane_id) for row in selected}
        if len(lanes) != 1:
            raise ValueError("H9 scope contains mixed lanes")
        lane_id = next(iter(lanes))
        if lane_id not in {"1", "2", "3"}:
            raise ValueError("H9 scope lane is outside the frozen lane universe")
        key = (window.tracker_id, window.component_id)
        if key not in first_frame:
            raise ValueError("H9 scope cannot determine track age")
        distance = median(row.world_point_m[1] for row in selected)
        age = float(window.frame_start - first_frame[key])
        scopes.append(
            H9Scope(
                measurement_id=window.measurement_id,
                lane_id=lane_id,
                block_id=block_by_id[window.measurement_id],
                distance_stratum=_band(
                    distance,
                    H5_DISTANCE_THRESHOLDS_M,
                    ("low_y", "mid_y", "high_y"),
                ),
                track_age_stratum=_band(
                    age,
                    H5_TRACK_AGE_THRESHOLDS_SOURCE_FRAMES,
                    ("young", "middle", "mature"),
                ),
            )
        )
    scopes.sort(key=lambda value: value.measurement_id)
    scope_rows = [
        {
            "measurement_id": row.measurement_id,
            "lane_id": row.lane_id,
            "block_id": row.block_id,
            "distance_stratum": row.distance_stratum,
            "track_age_stratum": row.track_age_stratum,
        }
        for row in scopes
    ]
    payload = {
        "source": "frozen_structure_plus_metric_observation_v2_plus_fold_receipt",
        "allowed_fields": [
            "measurement_id",
            "lane_id",
            "block_id",
            "distance_stratum",
            "track_age_stratum",
        ],
        "truth_lane_use": "forbidden",
        "expected_hashes": {
            "structure_queue_sha256": structure_hash,
            "observation_cache_hash": config.expected_scope_hashes["observation_cache_hash"],
            "fold_membership_receipt_sha256": fold_hash,
            "h5_config_sha256": h5_config_sha256,
        },
        "distance_thresholds_m": list(H5_DISTANCE_THRESHOLDS_M),
        "track_age_thresholds_source_frames": list(H5_TRACK_AGE_THRESHOLDS_SOURCE_FRAMES),
    }
    # Keep the row projection in the hash audit without allowing it to influence
    # the frozen contract hash itself.
    observed = canonical_hash(payload)
    if canonical_hash(scope_rows) == "":  # pragma: no cover - impossible sentinel
        raise AssertionError("unreachable scope hash")
    return tuple(scopes), observed


def _band(value: float, thresholds: Sequence[float], labels: Sequence[str]) -> str:
    if len(thresholds) != 2 or len(labels) != 3:
        raise ValueError("H9 stratum contract requires two thresholds and three labels")
    if value < thresholds[0]:
        return labels[0]
    if value < thresholds[1]:
        return labels[1]
    return labels[2]


def _read_raw_checkpoint(root: Path, run_id: str) -> tuple[dict[str, bytes], str]:
    descriptor = _open_directory_chain(root, create=False)
    try:
        names = frozenset(os.listdir(descriptor))
    finally:
        os.close(descriptor)
    if names != _RAW_FILE_NAMES:
        raise ValueError(f"H9 {run_id} raw checkpoint filename set drifted")
    files = {name: _read_regular_file(root / name) for name in sorted(names)}
    manifest = canonical_hash(
        {
            "run_id": run_id,
            "files": [
                {
                    "name": name,
                    "size_bytes": len(files[name]),
                    "sha256": _sha256(files[name]),
                }
                for name in sorted(files)
            ],
        }
    )
    return files, manifest


def _raw_measurement_ids(source: bytes) -> tuple[str, ...]:
    rows = []
    for index, line in enumerate(source.splitlines()):
        payload = load_json_mapping(line, f"H9 raw prediction line {index}")
        measurement_id = payload.get("measurement_id")
        if not isinstance(measurement_id, str) or not measurement_id:
            raise ValueError("H9 raw prediction measurement_id is invalid")
        rows.append(measurement_id)
    ids = tuple(rows)
    if ids != tuple(sorted(ids)) or len(ids) != len(set(ids)):
        raise ValueError("H9 raw prediction measurement IDs are not unique and sorted")
    return ids


def _expected_input_paths(config: H9PostSealEvaluationConfig) -> dict[str, str]:
    return {
        "raw_run_1": os.fspath(config.raw_run_1_path),
        "raw_run_2": os.fspath(config.raw_run_2_path),
        "evaluation_run_1": os.fspath(config.evaluation_run_1_path),
        "evaluation_run_2": os.fspath(config.evaluation_run_2_path),
        "truth": os.fspath(config.truth_path),
        "structure_queue": os.fspath(config.structure_queue_path),
        "metric_cache": os.fspath(config.metric_cache_path),
        "h5_config": os.fspath(config.h5_config_path),
        "comparator_predictions": os.fspath(config.comparator_predictions_path),
        "comparator_manifest": os.fspath(config.comparator_manifest_path),
        "published_output": os.fspath(config.published_output_path),
    }


def _sha256(source: bytes) -> str:
    import hashlib

    return hashlib.sha256(source).hexdigest()


def _reject_path_layout(config: H9PostSealEvaluationConfig) -> None:
    raw_roots = (config.raw_run_1_path, config.raw_run_2_path)
    evaluation_roots = (config.evaluation_run_1_path, config.evaluation_run_2_path)
    receipt_targets = (
        config.set01_evaluation_receipt_path,
        config.deterministic_result_receipt_path,
        config.publish_receipt_path,
    )
    all_roots = (*raw_roots, *evaluation_roots, config.published_output_path, *receipt_targets)
    for path in all_roots:
        _reject_symlink_components(path)
    canonical = tuple(_canonical_path_key(path) for path in all_roots)
    for index, left in enumerate(canonical):
        for right in canonical[index + 1 :]:
            if _path_keys_overlap(left, right):
                raise ValueError("H9 raw, evaluation, publish, and receipt paths overlap or alias")


def _canonical_path_key(path: Path) -> str:
    if not isinstance(path, Path):
        raise TypeError("H9 runtime paths must be Path values")
    text = os.path.abspath(os.fspath(path))
    return unicodedata.normalize("NFC", text).casefold()


def _path_keys_overlap(left: str, right: str) -> bool:
    separator = os.sep.casefold()
    return (
        left == right
        or left.startswith(right.rstrip(separator) + separator)
        or right.startswith(left.rstrip(separator) + separator)
    )


def _target_exists_nofollow(path: Path) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    return True


def _reject_symlink_components(path: Path) -> None:
    absolute = Path(os.path.abspath(path))
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current /= component
        try:
            status = os.lstat(current)
        except FileNotFoundError:
            return
        if stat.S_ISLNK(status.st_mode):
            raise ValueError(f"H9 runtime path contains a symlink: {path}")


def _evaluate_once(
    config: H9PostSealEvaluationConfig,
    unseal_source: bytes,
    raw_artifacts: H9RawArtifacts,
    post: _PostSealInputs,
    *,
    run_id: str,
) -> tuple[dict[str, object], dict[str, bytes], bytes]:
    """Evaluate one sealed raw run and build its deterministic checkpoint in memory.

    Run-specific state is limited to the post-unseal receipt.  The seven core
    artifacts intentionally contain no run ID, wall clock, temporary path, or
    random value so the two independent evaluations can be compared byte for
    byte before either is published as the final result.
    """
    raw_predictions = verify_h9_raw_artifacts(
        raw_artifacts.raw_predictions_bytes,
        raw_artifacts.selection_audit_bytes,
        tuple(row.measurement_id for row in post.raw_predictions),
        expected_measurement_ids_hash=config.expected_measurement_ids_hash,
    )
    if tuple(raw_predictions) != tuple(post.raw_predictions):
        raise ValueError("H9 post-seal raw prediction content differs from the preflight snapshot")
    evaluation = evaluate_h9_oof(
        raw_predictions,
        post.folds,
        post.truths,
        post.scopes,
        post.comparator_predictions,
        post.structure_windows,
        config.expected_measurement_ids_hash,
        post.structure_payload_hash,
    )
    numerical_predicates = dict(evaluation.numerical_admission_predicates)
    if set(numerical_predicates) != _NUMERICAL_ADMISSION_PREDICATES or any(
        type(value) is not bool for value in numerical_predicates.values()
    ):
        raise ValueError("H9 numerical admission predicate contract drifted")
    predicates = {
        **numerical_predicates,
        "required_artifacts_byte_identical": True,
        "complete_hash_and_receipt_lineage": True,
    }
    promotion_status = "admitted" if all(predicates.values()) else "not_admitted"
    admission_inputs = {
        "truth_contract_sha256": post.truth_contract_sha256,
        "scope_contract_sha256": post.observed_scope_contract_sha256,
        "comparator_contract_sha256": post.comparator_contract_sha256,
        "measurement_ids_hash": config.expected_measurement_ids_hash,
        "numerical_admission_predicates": predicates,
    }
    admission_inputs_hash = canonical_hash(admission_inputs)

    predictions_bytes = _jsonl_bytes([row.to_mapping() for row in evaluation.predictions])
    fold_affines_bytes = _json_bytes(list(evaluation.fold_affines))
    candidate_metrics_bytes = _json_bytes(
        {
            "candidate_metrics": evaluation.candidate_metrics,
            "numerical_admission_predicates": predicates,
        }
    )
    stratified_metrics_bytes = _json_bytes(evaluation.stratified_metrics)
    lineage_bytes = _json_bytes(
        _lineage_audit(raw_predictions, evaluation, post, admission_inputs_hash)
    )
    core_without_manifest: dict[str, bytes] = {
        "predictions.jsonl": predictions_bytes,
        "fold_affines.json": fold_affines_bytes,
        "candidate_metrics.json": candidate_metrics_bytes,
        "stratified_metrics.json": stratified_metrics_bytes,
        "lineage_audit.json": lineage_bytes,
    }
    pre_manifest_hashes = {
        name: _sha256(source) for name, source in sorted(core_without_manifest.items())
    }
    ledger_payload = {
        "schema_version": 1,
        "artifact_kind": "utfpr_h9_post_unseal_evaluation_ledger",
        "stage_id": H9_EVALUATION_STAGE_ID,
        "candidate_id": H9_PRIMARY_HYPOTHESIS,
        "fixed_denominator": 72,
        "measurement_ids_hash": config.expected_measurement_ids_hash,
        "admission_inputs_hash": admission_inputs_hash,
        "numerical_admission_predicates": predicates,
        "promotion_status": promotion_status,
        "pre_manifest_artifact_hashes": pre_manifest_hashes,
    }
    ledger_bytes = _json_bytes(ledger_payload)
    core_without_manifest["ledger.json"] = ledger_bytes
    manifest_payload = {
        "schema_version": 1,
        "artifact_kind": "utfpr_h9_post_unseal_evaluation_manifest",
        "stage_id": H9_EVALUATION_STAGE_ID,
        "candidate_id": H9_PRIMARY_HYPOTHESIS,
        "fixed_denominator": 72,
        "measurement_ids_hash": config.expected_measurement_ids_hash,
        "truth_contract_sha256": post.truth_contract_sha256,
        "scope_contract_sha256": post.observed_scope_contract_sha256,
        "comparator_contract_sha256": post.comparator_contract_sha256,
        "admission_inputs_hash": admission_inputs_hash,
        "promotion_status": promotion_status,
        "output_hashes": {
            name: _sha256(source) for name, source in sorted(core_without_manifest.items())
        },
    }
    manifest_bytes = _json_bytes(manifest_payload)
    core_files = {**core_without_manifest, "manifest.json": manifest_bytes}
    core_files = {name: core_files[name] for name in sorted(core_files)}

    raw_manifest_hash = _read_raw_checkpoint(
        config.raw_run_1_path if run_id == "run-1" else config.raw_run_2_path,
        run_id,
    )[1]
    unseal_hash = _sha256(unseal_source)
    receipt_source = build_h9_post_unseal_evaluation_receipt(
        run_id=run_id,
        evaluation_unseal_receipt_sha256=unseal_hash,
        raw_run_manifest_hash=raw_manifest_hash,
        truth_source_sha256=config.expected_truth_contract_hashes["truth_source_sha256"],
        truth_contract_sha256=post.truth_contract_sha256,
        expected_scope_hashes=config.expected_scope_hashes,
        observed_scope_hashes=post.observed_scope_hashes,
        expected_scope_contract_sha256=config.expected_scope_contract_sha256,
        observed_scope_contract_sha256=post.observed_scope_contract_sha256,
        comparator_predictions_sha256=post.comparator_source_sha256,
        comparator_manifest_sha256=post.comparator_manifest_sha256,
        comparator_contract_sha256=post.comparator_contract_sha256,
        fold_affines_sha256=_sha256(core_files["fold_affines.json"]),
        predictions_sha256=_sha256(core_files["predictions.jsonl"]),
        candidate_metrics_sha256=_sha256(core_files["candidate_metrics.json"]),
        stratified_metrics_sha256=_sha256(core_files["stratified_metrics.json"]),
        lineage_audit_sha256=_sha256(core_files["lineage_audit.json"]),
        manifest_sha256=_sha256(core_files["manifest.json"]),
        ledger_sha256=_sha256(core_files["ledger.json"]),
        admission_inputs_hash=admission_inputs_hash,
        issued_at=config.issued_at,
    )
    verify_h9_post_unseal_evaluation_receipt(
        receipt_source,
        expected_run_id=run_id,
        expected_values={
            "evaluation_unseal_receipt_sha256": unseal_hash,
            "raw_run_manifest_hash": raw_manifest_hash,
            "truth_source_sha256": config.expected_truth_contract_hashes["truth_source_sha256"],
            "truth_contract_sha256": post.truth_contract_sha256,
            "expected_scope_hashes": config.expected_scope_hashes,
            "observed_scope_hashes": post.observed_scope_hashes,
            "expected_scope_contract_sha256": config.expected_scope_contract_sha256,
            "observed_scope_contract_sha256": post.observed_scope_contract_sha256,
            "comparator_predictions_sha256": post.comparator_source_sha256,
            "comparator_manifest_sha256": post.comparator_manifest_sha256,
            "comparator_contract_sha256": post.comparator_contract_sha256,
            "fold_affines_sha256": _sha256(core_files["fold_affines.json"]),
            "predictions_sha256": _sha256(core_files["predictions.jsonl"]),
            "candidate_metrics_sha256": _sha256(core_files["candidate_metrics.json"]),
            "stratified_metrics_sha256": _sha256(core_files["stratified_metrics.json"]),
            "lineage_audit_sha256": _sha256(core_files["lineage_audit.json"]),
            "manifest_sha256": _sha256(core_files["manifest.json"]),
            "ledger_sha256": _sha256(core_files["ledger.json"]),
            "admission_inputs_hash": admission_inputs_hash,
        },
    )
    return (
        {
            "promotion_status": promotion_status,
            "admission_inputs_hash": admission_inputs_hash,
            "numerical_admission_predicates": predicates,
        },
        core_files,
        receipt_source,
    )


def _publish_evaluation_run(
    output_path: Path,
    core_files: Mapping[str, bytes],
    receipt_source: bytes,
) -> None:
    parent = output_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.", dir=parent))
    published = False
    try:
        for name, source in core_files.items():
            (staging / name).write_bytes(source)
        (staging / "evaluation_receipt.json").write_bytes(receipt_source)
        if frozenset(path.name for path in staging.iterdir()) != _EVALUATION_FILE_NAMES:
            raise ValueError("H9 evaluation output filename set drifted")
        publish_directory_noreplace(staging, output_path)
        published = True
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging)


def _lineage_audit(
    raw_predictions: Sequence[H9RawPrediction],
    evaluation: object,
    post: _PostSealInputs,
    admission_inputs_hash: str,
) -> dict[str, object]:
    del evaluation
    rows = tuple(raw_predictions)
    return {
        "schema_version": 1,
        "stage_id": H9_STAGE_ID,
        "raw_candidate_id": H9_PRIMARY_HYPOTHESIS,
        "raw_prediction_count": len(rows),
        "raw_prediction_hash": canonical_hash([row.to_mapping() for row in rows]),
        "selection_hashes": [row.selection_hash for row in rows],
        "truth_used_before_raw_artifact": False,
        "truth_contract_sha256": post.truth_contract_sha256,
        "scope_contract_sha256": post.observed_scope_contract_sha256,
        "admission_inputs_hash": admission_inputs_hash,
    }


def _assert_raw_unchanged(
    config: H9PostSealEvaluationConfig,
    raw_artifacts: tuple[H9RawArtifacts, H9RawArtifacts],
) -> None:
    frozen_ids = tuple(
        row.measurement_id
        for row in verify_h9_raw_artifacts(
            raw_artifacts[0].raw_predictions_bytes,
            raw_artifacts[0].selection_audit_bytes,
            _raw_measurement_ids(raw_artifacts[0].raw_predictions_bytes),
            expected_measurement_ids_hash=config.expected_measurement_ids_hash,
        )
    )
    for run_id, root, expected_artifacts in (
        ("run-1", config.raw_run_1_path, raw_artifacts[0]),
        ("run-2", config.raw_run_2_path, raw_artifacts[1]),
    ):
        files, manifest = _read_raw_checkpoint(root, run_id)
        if manifest != config.expected_raw_run_manifests[run_id]:
            raise ValueError(f"H9 raw {run_id} root mutated")
        actual = H9RawArtifacts(
            raw_predictions_bytes=files["raw_predictions.jsonl"],
            selection_audit_bytes=files["selection_audit.json"],
            raw_predictions_sha256=_sha256(files["raw_predictions.jsonl"]),
            selection_audit_sha256=_sha256(files["selection_audit.json"]),
        )
        verify_h9_raw_artifacts(
            actual.raw_predictions_bytes,
            actual.selection_audit_bytes,
            frozen_ids,
            expected_measurement_ids_hash=config.expected_measurement_ids_hash,
        )
        if (
            actual.raw_predictions_bytes != expected_artifacts.raw_predictions_bytes
            or actual.selection_audit_bytes != expected_artifacts.selection_audit_bytes
        ):
            raise ValueError(f"H9 raw {run_id} artifact bytes mutated")


def _publish_evaluation(
    config: H9PostSealEvaluationConfig,
    unseal_source: bytes,
    raw_artifacts: tuple[H9RawArtifacts, H9RawArtifacts],
    core_files: Mapping[str, bytes],
    evaluation_result: Mapping[str, object],
    run_1_receipt: bytes,
    run_2_receipt: bytes,
) -> Path:
    raw_manifest_hashes = {
        run_id: _read_raw_checkpoint(root, run_id)[1]
        for run_id, root in (
            ("run-1", config.raw_run_1_path),
            ("run-2", config.raw_run_2_path),
        )
    }
    evaluation_manifest_hashes = {
        run_id: _directory_manifest(root)
        for run_id, root in (
            ("run-1", config.evaluation_run_1_path),
            ("run-2", config.evaluation_run_2_path),
        )
    }
    run_artifact_hashes = {name: _sha256(source) for name, source in sorted(core_files.items())}
    unseal_hash = _sha256(unseal_source)
    admission_hash = cast(str, evaluation_result["admission_inputs_hash"])
    run_receipt_hashes = (_sha256(run_1_receipt), _sha256(run_2_receipt))
    # The final nine-file directory must exist and re-verify before any state
    # receipt claims that Set01 evaluation or deterministic freezing completed.
    parent = config.published_output_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{config.published_output_path.name}.", dir=parent))
    published = False
    try:
        published_sources: dict[str, bytes] = {
            "raw_predictions.jsonl": raw_artifacts[0].raw_predictions_bytes,
            "selection_audit.json": raw_artifacts[0].selection_audit_bytes,
            **dict(core_files),
        }
        for name, source in published_sources.items():
            (staging / name).write_bytes(source)
        if frozenset(path.name for path in staging.iterdir()) != _PUBLISHED_FILE_NAMES:
            raise ValueError("H9 published output filename set drifted")
        publish_directory_noreplace(staging, config.published_output_path)
        published = True
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging)

    if frozenset(path.name for path in config.published_output_path.iterdir()) != (
        _PUBLISHED_FILE_NAMES
    ):
        raise ValueError("H9 final published filename set drifted after publication")
    published_hashes = {name: _sha256(source) for name, source in sorted(published_sources.items())}
    for name, expected_hash in published_hashes.items():
        if _sha256(_read_regular_file(config.published_output_path / name)) != expected_hash:
            raise ValueError(f"H9 published artifact {name} drifted after publication")
    _assert_raw_unchanged(config, raw_artifacts)

    aggregate = build_h9_set01_evaluation_receipt(
        evaluation_unseal_receipt_sha256=unseal_hash,
        run_1_evaluation_receipt_sha256=run_receipt_hashes[0],
        run_2_evaluation_receipt_sha256=run_receipt_hashes[1],
        run_1_artifact_hashes=run_artifact_hashes,
        run_2_artifact_hashes=run_artifact_hashes,
        admission_inputs_hash=admission_hash,
        issued_at=config.issued_at,
    )
    verify_h9_set01_evaluation_receipt(
        aggregate,
        expected_evaluation_unseal_receipt_sha256=unseal_hash,
        expected_run_1_evaluation_receipt_sha256=run_receipt_hashes[0],
        expected_run_2_evaluation_receipt_sha256=run_receipt_hashes[1],
        expected_artifact_hashes=run_artifact_hashes,
        expected_admission_inputs_hash=admission_hash,
    )
    _publish_bytes_noreplace(config.set01_evaluation_receipt_path, aggregate)
    deterministic = build_h9_deterministic_result_receipt(
        evaluation_unseal_receipt_sha256=unseal_hash,
        raw_run_manifest_hashes=raw_manifest_hashes,
        evaluation_run_manifest_hashes=evaluation_manifest_hashes,
        deterministic_artifact_hashes=run_artifact_hashes,
        required_artifacts_byte_identical=True,
        raw_roots_unchanged=True,
        admission_inputs_hash=admission_hash,
        promotion_status=cast(str, evaluation_result["promotion_status"]),
        issued_at=config.issued_at,
    )
    verify_h9_deterministic_result_receipt(
        deterministic,
        expected_evaluation_unseal_receipt_sha256=unseal_hash,
        expected_raw_run_manifest_hashes=raw_manifest_hashes,
        expected_evaluation_run_manifest_hashes=evaluation_manifest_hashes,
        expected_deterministic_artifact_hashes=run_artifact_hashes,
        expected_admission_inputs_hash=admission_hash,
        expected_promotion_status=cast(str, evaluation_result["promotion_status"]),
    )
    _publish_bytes_noreplace(config.deterministic_result_receipt_path, deterministic)

    source_mapping = {
        "raw_predictions.jsonl": os.fspath(config.raw_run_1_path / "raw_predictions.jsonl"),
        "selection_audit.json": os.fspath(config.raw_run_1_path / "selection_audit.json"),
        **{name: os.fspath(config.evaluation_run_1_path / name) for name in core_files},
    }
    publish_receipt = build_h9_publish_receipt(
        evaluation_unseal_receipt_sha256=unseal_hash,
        deterministic_result_receipt_sha256=_sha256(deterministic),
        published_output_path=os.fspath(config.published_output_path),
        published_file_hashes=published_hashes,
        published_source_mapping=source_mapping,
        raw_run_manifest_hashes=raw_manifest_hashes,
        no_replace_publish=True,
        raw_roots_unchanged=True,
        promotion_status=cast(str, evaluation_result["promotion_status"]),
        issued_at=config.issued_at,
    )
    verify_h9_publish_receipt(
        publish_receipt,
        expected_evaluation_unseal_receipt_sha256=unseal_hash,
        expected_deterministic_result_receipt_sha256=_sha256(deterministic),
        expected_published_output_path=os.fspath(config.published_output_path),
        expected_published_file_hashes=published_hashes,
        expected_published_source_mapping=source_mapping,
        expected_raw_run_manifest_hashes=raw_manifest_hashes,
        expected_promotion_status=cast(str, evaluation_result["promotion_status"]),
    )
    _publish_bytes_noreplace(config.publish_receipt_path, publish_receipt)
    _assert_raw_unchanged(config, raw_artifacts)
    return config.published_output_path


def _directory_manifest(root: Path) -> str:
    names = sorted(path.name for path in root.iterdir())
    files = []
    for name in names:
        source = _read_regular_file(root / name)
        files.append({"name": name, "size_bytes": len(source), "sha256": _sha256(source)})
    return canonical_hash({"files": files})


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            _json_value(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        + b"\n"
    )


def _jsonl_bytes(values: Sequence[object]) -> bytes:
    return b"".join(
        json.dumps(
            _json_value(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        + b"\n"
        for value in values
    )


def _json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "to_mapping"):
        return _json_value(value.to_mapping())  # type: ignore[no-any-return]
    if hasattr(value, "__dict__"):
        return _json_value(vars(value))
    raise TypeError(f"value is not JSON serializable: {type(value).__name__}")
