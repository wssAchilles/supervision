from __future__ import annotations

import hashlib
import json
import string
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, cast

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h9_planar_vector_ols.folds import (
    H9_BLOCK_CONTRACT_HASH,
    H9_COMMON_COHORT_COUNT,
    H9_PURGE_CONTRACT_HASH,
    H9FoldContractError,
    H9FoldRecord,
    H9StructureWindow,
    verify_h9_fold_records,
)
from ops.evidence.utfpr.tuning import UTFPR_FPS
from ops.evidence.utfpr.tuning_run.artifact_io import load_json_mapping

if TYPE_CHECKING:
    from ops.evidence.utfpr.h9_planar_vector_ols.raw_artifacts import H9RawArtifacts

H9_STAGE_ID = "utfpr_h9_planar_vector_interval_ols_v1"
H9_CANDIDATE_NAMESPACE = H9_STAGE_ID
H9_PRIMARY_HYPOTHESIS = "h9_planar_vector_interval_ols_oof_affine_v1"

H9_RESEARCH_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "from_state",
        "to_state",
        "candidate_namespace",
        "primary_hypothesis",
        "source_commit",
        "literature_review_sha256",
        "idea_to_code_matrix_sha256",
        "preregistration_sha256",
        "strict_config_sha256",
        "review_ids",
        "review_outcomes",
        "implementation_and_synthetic_tests_allowed",
        "issued_at",
        "receipt_sha256",
    }
)
H9_IMPLEMENTATION_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "from_state",
        "to_state",
        "research_gate_receipt_sha256",
        "code_commit",
        "red_test_ids",
        "green_test_ids",
        "relevant_regression_ids",
        "review_ids",
        "review_outcomes",
        "artifact_hashes",
        "set01_gt_blind_execution_allowed",
        "issued_at",
        "receipt_sha256",
    }
)
H9_RESEARCH_ARTIFACT_HASH_FIELDS = frozenset(
    {
        "literature_review_sha256",
        "idea_to_code_matrix_sha256",
        "preregistration_sha256",
        "strict_config_sha256",
    }
)
H9_IMPLEMENTATION_TEST_ID_FIELDS = frozenset(
    {"red_test_ids", "green_test_ids", "relevant_regression_ids"}
)
H9_FOLD_MEMBERSHIP_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "from_state",
        "to_state",
        "implementation_receipt_sha256",
        "structure_queue_sha256",
        "fps",
        "block_contract_hash",
        "purge_contract_hash",
        "folds",
        "all_validation_ids_hash",
        "created_at",
        "receipt_sha256",
    }
)
H9_FOLD_RECEIPT_FIELDS = frozenset(
    {
        "validation_block",
        "training_measurement_ids",
        "training_measurement_ids_hash",
        "validation_measurement_ids",
        "validation_measurement_ids_hash",
        "purged_measurement_ids",
        "purged_measurement_ids_hash",
        "train_validation_intersection_count",
        "train_purged_intersection_count",
    }
)
H9_RAW_RUN_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "run_id",
        "code_commit",
        "config_sha256",
        "research_gate_receipt_sha256",
        "implementation_receipt_sha256",
        "structure_queue_sha256",
        "observation_cache_hash",
        "fold_membership_receipt_sha256",
        "raw_predictions_sha256",
        "selection_audit_sha256",
        "row_count",
        "measurement_ids_hash",
        "created_at",
        "receipt_sha256",
    }
)
H9_RAW_SEAL_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "from_state",
        "to_state",
        "implementation_receipt_sha256",
        "fold_membership_receipt_sha256",
        "run_1_receipt_sha256",
        "run_2_receipt_sha256",
        "run_1_raw_predictions_sha256",
        "run_2_raw_predictions_sha256",
        "run_1_selection_audit_sha256",
        "run_2_selection_audit_sha256",
        "raw_predictions_byte_identical",
        "selection_audit_byte_identical",
        "row_count",
        "measurement_ids_hash",
        "created_at",
        "receipt_sha256",
    }
)
H9_EVALUATION_STAGE_ID = f"{H9_STAGE_ID}_eval_layout_amendment_v1"
H9_EVAL_LAYOUT_RESEARCH_GATE_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "base_stage_id",
        "from_state",
        "to_state",
        "candidate_namespace",
        "primary_hypothesis",
        "source_commit",
        "literature_review_sha256",
        "idea_to_code_matrix_sha256",
        "preregistration_sha256",
        "strict_config_sha256",
        "base_research_gate_receipt_sha256",
        "review_ids",
        "review_outcomes",
        "implementation_and_synthetic_tests_allowed",
        "post_seal_inputs_authorized",
        "issued_at",
        "receipt_sha256",
    }
)
H9_EVALUATION_UNSEAL_RECEIPT_V2_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "base_stage_id",
        "from_state",
        "to_state",
        "base_preregistration_sha256",
        "base_strict_config_sha256",
        "protocol_amendment_sha256",
        "amendment_strict_config_sha256",
        "amendment_research_gate_receipt_sha256",
        "evaluation_layout_sha256",
        "raw_seal_receipt_sha256",
        "fold_membership_receipt_sha256",
        "raw_run_manifests",
        "evaluation_code_commit",
        "evaluation_artifact_hashes",
        "red_test_ids",
        "green_test_ids",
        "relevant_regression_ids",
        "review_ids",
        "review_outcomes",
        "input_paths",
        "allowed_truth_fields",
        "allowed_scope_fields",
        "allowed_comparator_fields",
        "expected_truth_contract_hashes",
        "expected_truth_contract_sha256",
        "expected_scope_hashes",
        "expected_scope_contract_sha256",
        "post_unseal_observed_scope_hashes_required",
        "expected_comparator_hashes",
        "expected_comparator_contract_sha256",
        "measurement_ids_hash",
        "verification_outcomes",
        "issued_at",
        "receipt_sha256",
    }
)
H9_POST_UNSEAL_EVALUATION_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "base_stage_id",
        "run_id",
        "evaluation_unseal_receipt_sha256",
        "raw_run_manifest_hash",
        "truth_source_sha256",
        "truth_contract_sha256",
        "expected_scope_hashes",
        "observed_scope_hashes",
        "expected_scope_contract_sha256",
        "observed_scope_contract_sha256",
        "comparator_predictions_sha256",
        "comparator_manifest_sha256",
        "comparator_contract_sha256",
        "fold_affines_sha256",
        "predictions_sha256",
        "candidate_metrics_sha256",
        "stratified_metrics_sha256",
        "lineage_audit_sha256",
        "manifest_sha256",
        "ledger_sha256",
        "admission_inputs_hash",
        "issued_at",
        "receipt_sha256",
    }
)
H9_SET01_EVALUATION_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "from_state",
        "to_state",
        "evaluation_unseal_receipt_sha256",
        "run_1_evaluation_receipt_sha256",
        "run_2_evaluation_receipt_sha256",
        "run_1_artifact_hashes",
        "run_2_artifact_hashes",
        "admission_inputs_hash",
        "issued_at",
        "receipt_sha256",
    }
)
H9_DETERMINISTIC_RESULT_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "base_stage_id",
        "evaluation_unseal_receipt_sha256",
        "raw_run_manifest_hashes",
        "evaluation_run_manifest_hashes",
        "deterministic_artifact_hashes",
        "required_artifacts_byte_identical",
        "raw_roots_unchanged",
        "admission_inputs_hash",
        "promotion_status",
        "issued_at",
        "receipt_sha256",
    }
)
H9_PUBLISH_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "receipt_kind",
        "stage_id",
        "base_stage_id",
        "evaluation_unseal_receipt_sha256",
        "deterministic_result_receipt_sha256",
        "published_output_path",
        "published_file_hashes",
        "published_source_mapping",
        "raw_run_manifest_hashes",
        "no_replace_publish",
        "raw_roots_unchanged",
        "promotion_status",
        "issued_at",
        "receipt_sha256",
    }
)
H9_ALLOWED_TRUTH_FIELDS = ("measurement_id", "gt_speed_kmh")
H9_ALLOWED_SCOPE_FIELDS = (
    "measurement_id",
    "lane_id",
    "block_id",
    "distance_stratum",
    "track_age_stratum",
)
H9_ALLOWED_COMPARATOR_FIELDS = (
    "measurement_id",
    "candidate_id",
    "raw_speed_kmh",
    "final_speed_kmh",
)
H9_RAW_RUN_MANIFEST_FIELDS = frozenset({"run-1", "run-2"})
H9_DETERMINISTIC_ARTIFACT_FIELDS = frozenset(
    {
        "predictions.jsonl",
        "fold_affines.json",
        "candidate_metrics.json",
        "stratified_metrics.json",
        "lineage_audit.json",
        "manifest.json",
        "ledger.json",
    }
)
H9_PUBLISHED_ARTIFACT_FIELDS = frozenset(
    {
        "raw_predictions.jsonl",
        "selection_audit.json",
        *H9_DETERMINISTIC_ARTIFACT_FIELDS,
    }
)
H9_EVALUATION_ARTIFACT_HASH_FIELDS = frozenset(
    {"receipts.py", "evaluation_runtime.py", "__init__.py"}
)
H9_EVALUATION_INPUT_PATH_FIELDS = frozenset(
    {
        "raw_run_1",
        "raw_run_2",
        "evaluation_run_1",
        "evaluation_run_2",
        "truth",
        "structure_queue",
        "metric_cache",
        "h5_config",
        "comparator_predictions",
        "comparator_manifest",
        "published_output",
    }
)
H9_EXPECTED_TRUTH_CONTRACT_HASH_FIELDS = frozenset({"truth_source_sha256", "measurement_ids_hash"})
H9_EXPECTED_SCOPE_HASH_FIELDS = frozenset(
    {
        "structure_queue_sha256",
        "observation_cache_hash",
        "fold_membership_receipt_sha256",
        "h5_config_sha256",
    }
)
H9_EXPECTED_COMPARATOR_HASH_FIELDS = frozenset(
    {
        "predictions_sha256",
        "manifest_sha256",
        "h5_config_sha256",
        "measurement_ids_hash",
    }
)
H9_EVALUATION_UNSEAL_OUTCOME_FIELDS = frozenset(
    {
        "base_gate_chain_verified",
        "amendment_gate_verified",
        "evaluation_code_verified",
        "raw_seal_verified",
        "fold_membership_verified",
        "raw_run_manifests_verified",
        "canonical_paths_verified",
        "evaluation_roots_absent",
        "expected_input_contracts_frozen",
        "post_seal_inputs_unopened",
        "forbidden_dataset_access_absent",
    }
)
H9_RAW_RUN_IDS = ("run-1", "run-2")

_REVIEW_OUTCOME_FIELDS = frozenset({"review_id", "scope", "outcome"})
_ACCEPTED_REVIEW_OUTCOMES = frozenset(
    {
        "passed_zero_critical_zero_important",
        "resolved_zero_remaining_critical_or_important",
    }
)
_LOWER_HEX = frozenset(string.hexdigits.lower())


class H9ReceiptError(ValueError):
    """A synthetic or externally supplied H9 receipt fails closed."""


def verify_research_gate_receipt(
    source: bytes,
    expected_artifact_hashes: Mapping[str, str],
) -> dict[str, object]:
    expected_hashes = _expected_hash_mapping(
        expected_artifact_hashes,
        H9_RESEARCH_ARTIFACT_HASH_FIELDS,
        "expected_artifact_hashes",
    )
    receipt = _load_receipt(source, "H9 research gate receipt")
    _require_exact_keys(receipt, H9_RESEARCH_RECEIPT_FIELDS, "research receipt")
    _require_literal(receipt, "schema_version", 1)
    _require_literal(
        receipt,
        "receipt_kind",
        "utfpr_h9_research_gate_receipt_v1",
    )
    _require_literal(receipt, "stage_id", H9_STAGE_ID)
    _require_literal(receipt, "from_state", "research_draft")
    _require_literal(receipt, "to_state", "preregistration_frozen")
    _require_literal(receipt, "candidate_namespace", H9_CANDIDATE_NAMESPACE)
    _require_literal(receipt, "primary_hypothesis", H9_PRIMARY_HYPOTHESIS)
    _require_commit(receipt["source_commit"], "source_commit")
    for field, expected_hash in expected_hashes.items():
        actual_hash = _require_sha256(receipt[field], field)
        if actual_hash != expected_hash:
            raise H9ReceiptError(f"{field} does not match the expected research artifact")
    _validate_reviews(receipt["review_ids"], receipt["review_outcomes"])
    _require_true(
        receipt["implementation_and_synthetic_tests_allowed"],
        "implementation_and_synthetic_tests_allowed",
    )
    _require_issued_at(receipt["issued_at"])
    _verify_self_hash(receipt)
    return dict(receipt)


def verify_implementation_receipt(
    source: bytes,
    research_receipt_sha256: str,
    required_code_commit: str,
    required_artifact_hashes: Mapping[str, str],
    required_test_ids: Mapping[str, Sequence[str]],
    required_review_ids: Sequence[str],
) -> dict[str, object]:
    expected_research_hash = _require_sha256(
        research_receipt_sha256,
        "research_receipt_sha256",
    )
    expected_code_commit = _require_commit(
        required_code_commit,
        "required_code_commit",
    )
    expected_artifact_hashes_raw = _mapping(
        required_artifact_hashes,
        "required_artifact_hashes",
    )
    if not expected_artifact_hashes_raw or any(not path for path in expected_artifact_hashes_raw):
        raise H9ReceiptError("required_artifact_hashes must contain nonempty artifact paths")
    expected_artifact_hashes = {
        path: _require_sha256(value, f"required_artifact_hashes[{path!r}]")
        for path, value in expected_artifact_hashes_raw.items()
    }
    _require_exact_keys(
        required_test_ids,
        H9_IMPLEMENTATION_TEST_ID_FIELDS,
        "required_test_ids",
    )
    expected_test_ids = {
        field: _expected_string_sequence(required_test_ids[field], field)
        for field in H9_IMPLEMENTATION_TEST_ID_FIELDS
    }
    expected_review_ids = _expected_string_sequence(
        required_review_ids,
        "required_review_ids",
    )

    receipt = _load_receipt(source, "H9 implementation receipt")
    _require_exact_keys(
        receipt,
        H9_IMPLEMENTATION_RECEIPT_FIELDS,
        "implementation receipt",
    )
    _require_literal(receipt, "schema_version", 1)
    _require_literal(
        receipt,
        "receipt_kind",
        "utfpr_h9_implementation_receipt_v1",
    )
    _require_literal(receipt, "stage_id", H9_STAGE_ID)
    _require_literal(receipt, "from_state", "preregistration_frozen")
    _require_literal(receipt, "to_state", "implementation_verified")
    if (
        _require_sha256(
            receipt["research_gate_receipt_sha256"],
            "research_gate_receipt_sha256",
        )
        != expected_research_hash
    ):
        raise H9ReceiptError("implementation receipt research chain drifted")
    if _require_commit(receipt["code_commit"], "code_commit") != expected_code_commit:
        raise H9ReceiptError("implementation receipt code commit drifted")

    artifact_hashes = _mapping(receipt["artifact_hashes"], "artifact_hashes")
    if set(artifact_hashes) != set(expected_artifact_hashes):
        raise H9ReceiptError("artifact_hashes path set does not match the required allowlist")
    for path, expected_hash in expected_artifact_hashes.items():
        actual_hash = _require_sha256(
            artifact_hashes[path],
            f"artifact_hashes[{path!r}]",
        )
        if actual_hash != expected_hash:
            raise H9ReceiptError(f"artifact_hashes[{path!r}] drifted")

    for field, expected_ids in expected_test_ids.items():
        actual_ids = _string_list(receipt[field], field)
        if actual_ids != expected_ids:
            raise H9ReceiptError(f"{field} does not match the required test ID sequence")

    actual_review_ids = _validate_reviews(
        receipt["review_ids"],
        receipt["review_outcomes"],
    )
    if actual_review_ids != expected_review_ids:
        raise H9ReceiptError("review_ids does not match the required review sequence")
    _require_true(
        receipt["set01_gt_blind_execution_allowed"],
        "set01_gt_blind_execution_allowed",
    )
    _require_issued_at(receipt["issued_at"])
    _verify_self_hash(receipt)
    return dict(receipt)


def build_h9_fold_membership_receipt(
    *,
    implementation_receipt_sha256: str,
    structure_queue_sha256: str,
    windows: Sequence[H9StructureWindow],
    folds: Sequence[H9FoldRecord],
    expected_measurement_ids_hash: str,
    expected_structure_payload_hash: str,
    created_at: str,
) -> bytes:
    implementation_hash = _require_sha256(
        implementation_receipt_sha256,
        "implementation_receipt_sha256",
    )
    queue_hash = _require_sha256(structure_queue_sha256, "structure_queue_sha256")
    ids_hash = _require_sha256(
        expected_measurement_ids_hash,
        "expected_measurement_ids_hash",
    )
    _require_sha256(
        expected_structure_payload_hash,
        "expected_structure_payload_hash",
    )
    _require_timestamp(created_at, "created_at")
    try:
        verify_h9_fold_records(
            windows,
            folds,
            expected_measurement_ids_hash=ids_hash,
            expected_structure_payload_hash=expected_structure_payload_hash,
        )
    except H9FoldContractError as exc:
        raise H9ReceiptError(str(exc)) from exc
    payload: dict[str, object] = {
        "schema_version": 1,
        "receipt_kind": "utfpr_h9_fold_membership_receipt_v1",
        "stage_id": H9_STAGE_ID,
        "from_state": "implementation_verified",
        "to_state": "fold_membership_frozen",
        "implementation_receipt_sha256": implementation_hash,
        "structure_queue_sha256": queue_hash,
        "fps": UTFPR_FPS,
        "block_contract_hash": H9_BLOCK_CONTRACT_HASH,
        "purge_contract_hash": H9_PURGE_CONTRACT_HASH,
        "folds": [fold.to_mapping() for fold in folds],
        "all_validation_ids_hash": ids_hash,
        "created_at": created_at,
    }
    return _seal_receipt(payload)


def verify_h9_fold_membership_receipt(
    source: bytes,
    *,
    expected_implementation_receipt_sha256: str,
    expected_structure_queue_sha256: str,
    windows: Sequence[H9StructureWindow],
    expected_measurement_ids_hash: str,
    expected_structure_payload_hash: str,
) -> tuple[dict[str, object], tuple[H9FoldRecord, ...]]:
    implementation_hash = _require_sha256(
        expected_implementation_receipt_sha256,
        "expected_implementation_receipt_sha256",
    )
    queue_hash = _require_sha256(
        expected_structure_queue_sha256,
        "expected_structure_queue_sha256",
    )
    ids_hash = _require_sha256(
        expected_measurement_ids_hash,
        "expected_measurement_ids_hash",
    )
    receipt = _load_receipt(source, "H9 fold membership receipt")
    _require_exact_keys(
        receipt,
        H9_FOLD_MEMBERSHIP_RECEIPT_FIELDS,
        "fold membership receipt",
    )
    _require_literal(receipt, "schema_version", 1)
    _require_literal(receipt, "receipt_kind", "utfpr_h9_fold_membership_receipt_v1")
    _require_literal(receipt, "stage_id", H9_STAGE_ID)
    _require_literal(receipt, "from_state", "implementation_verified")
    _require_literal(receipt, "to_state", "fold_membership_frozen")
    if (
        _require_sha256(
            receipt["implementation_receipt_sha256"],
            "implementation_receipt_sha256",
        )
        != implementation_hash
    ):
        raise H9ReceiptError("fold receipt implementation chain drifted")
    if _require_sha256(receipt["structure_queue_sha256"], "structure_queue_sha256") != queue_hash:
        raise H9ReceiptError("fold receipt structure queue drifted")
    _require_literal(receipt, "fps", UTFPR_FPS)
    _require_literal(receipt, "block_contract_hash", H9_BLOCK_CONTRACT_HASH)
    _require_literal(receipt, "purge_contract_hash", H9_PURGE_CONTRACT_HASH)
    if _require_sha256(receipt["all_validation_ids_hash"], "all_validation_ids_hash") != ids_hash:
        raise H9ReceiptError("fold receipt validation ID hash drifted")
    folds = _fold_records(receipt["folds"])
    try:
        verify_h9_fold_records(
            windows,
            folds,
            expected_measurement_ids_hash=ids_hash,
            expected_structure_payload_hash=expected_structure_payload_hash,
        )
    except H9FoldContractError as exc:
        raise H9ReceiptError(str(exc)) from exc
    _require_timestamp(receipt["created_at"], "created_at")
    _verify_self_hash(receipt)
    return dict(receipt), folds


def build_h9_raw_run_receipt(
    *,
    run_id: str,
    code_commit: str,
    config_sha256: str,
    research_gate_receipt_sha256: str,
    implementation_receipt_sha256: str,
    structure_queue_sha256: str,
    observation_cache_hash: str,
    fold_membership_receipt_sha256: str,
    raw_artifacts: H9RawArtifacts,
    frozen_measurement_ids: Sequence[str],
    expected_measurement_ids_hash: str,
    created_at: str,
) -> bytes:
    run = _require_run_id(run_id)
    ids_hash = _require_sha256(
        expected_measurement_ids_hash,
        "expected_measurement_ids_hash",
    )
    raw_hash, audit_hash = _verify_raw_artifacts(
        raw_artifacts,
        frozen_measurement_ids,
        ids_hash,
    )
    _require_timestamp(created_at, "created_at")
    payload: dict[str, object] = {
        "schema_version": 1,
        "receipt_kind": "utfpr_h9_raw_run_receipt_v1",
        "stage_id": H9_STAGE_ID,
        "run_id": run,
        "code_commit": _require_commit(code_commit, "code_commit"),
        "config_sha256": _require_sha256(config_sha256, "config_sha256"),
        "research_gate_receipt_sha256": _require_sha256(
            research_gate_receipt_sha256,
            "research_gate_receipt_sha256",
        ),
        "implementation_receipt_sha256": _require_sha256(
            implementation_receipt_sha256,
            "implementation_receipt_sha256",
        ),
        "structure_queue_sha256": _require_sha256(
            structure_queue_sha256,
            "structure_queue_sha256",
        ),
        "observation_cache_hash": _require_sha256(
            observation_cache_hash,
            "observation_cache_hash",
        ),
        "fold_membership_receipt_sha256": _require_sha256(
            fold_membership_receipt_sha256,
            "fold_membership_receipt_sha256",
        ),
        "raw_predictions_sha256": raw_hash,
        "selection_audit_sha256": audit_hash,
        "row_count": H9_COMMON_COHORT_COUNT,
        "measurement_ids_hash": ids_hash,
        "created_at": created_at,
    }
    return _seal_receipt(payload)


def verify_h9_raw_run_receipt(
    source: bytes,
    *,
    expected_run_id: str,
    expected_code_commit: str,
    expected_config_sha256: str,
    expected_research_gate_receipt_sha256: str,
    expected_implementation_receipt_sha256: str,
    expected_structure_queue_sha256: str,
    expected_observation_cache_hash: str,
    expected_fold_membership_receipt_sha256: str,
    raw_artifacts: H9RawArtifacts,
    frozen_measurement_ids: Sequence[str],
    expected_measurement_ids_hash: str,
) -> dict[str, object]:
    receipt = _parse_raw_run_receipt(
        source,
        raw_artifacts,
        frozen_measurement_ids,
        expected_measurement_ids_hash,
    )
    expected: dict[str, str] = {
        "run_id": _require_run_id(expected_run_id),
        "code_commit": _require_commit(expected_code_commit, "expected_code_commit"),
        "config_sha256": _require_sha256(
            expected_config_sha256,
            "expected_config_sha256",
        ),
        "research_gate_receipt_sha256": _require_sha256(
            expected_research_gate_receipt_sha256,
            "expected_research_gate_receipt_sha256",
        ),
        "implementation_receipt_sha256": _require_sha256(
            expected_implementation_receipt_sha256,
            "expected_implementation_receipt_sha256",
        ),
        "structure_queue_sha256": _require_sha256(
            expected_structure_queue_sha256,
            "expected_structure_queue_sha256",
        ),
        "observation_cache_hash": _require_sha256(
            expected_observation_cache_hash,
            "expected_observation_cache_hash",
        ),
        "fold_membership_receipt_sha256": _require_sha256(
            expected_fold_membership_receipt_sha256,
            "expected_fold_membership_receipt_sha256",
        ),
    }
    for field, expected_value in expected.items():
        if receipt[field] != expected_value:
            raise H9ReceiptError(f"raw run receipt {field} drifted")
    return receipt


def build_h9_raw_seal_receipt(
    *,
    expected_code_commit: str,
    expected_config_sha256: str,
    expected_research_gate_receipt_sha256: str,
    implementation_receipt_sha256: str,
    expected_structure_queue_sha256: str,
    expected_observation_cache_hash: str,
    fold_membership_receipt_sha256: str,
    run_1_receipt_source: bytes,
    run_2_receipt_source: bytes,
    run_1_raw_artifacts: H9RawArtifacts,
    run_2_raw_artifacts: H9RawArtifacts,
    frozen_measurement_ids: Sequence[str],
    expected_measurement_ids_hash: str,
    created_at: str,
) -> bytes:
    implementation_hash = _require_sha256(
        implementation_receipt_sha256,
        "implementation_receipt_sha256",
    )
    fold_hash = _require_sha256(
        fold_membership_receipt_sha256,
        "fold_membership_receipt_sha256",
    )
    ids_hash = _require_sha256(
        expected_measurement_ids_hash,
        "expected_measurement_ids_hash",
    )
    run_1, run_2 = _validated_raw_run_pair(
        run_1_receipt_source,
        run_2_receipt_source,
        run_1_raw_artifacts,
        run_2_raw_artifacts,
        frozen_measurement_ids,
        ids_hash,
        expected_code_commit,
        expected_config_sha256,
        expected_research_gate_receipt_sha256,
        implementation_hash,
        expected_structure_queue_sha256,
        expected_observation_cache_hash,
        fold_hash,
    )
    if (
        run_1_raw_artifacts.raw_predictions_bytes != run_2_raw_artifacts.raw_predictions_bytes
        or run_1_raw_artifacts.selection_audit_bytes != run_2_raw_artifacts.selection_audit_bytes
    ):
        raise H9ReceiptError("raw run artifacts must be byte-identical before sealing")
    _require_timestamp(created_at, "created_at")
    payload: dict[str, object] = {
        "schema_version": 1,
        "receipt_kind": "utfpr_h9_raw_seal_receipt_v1",
        "stage_id": H9_STAGE_ID,
        "from_state": "fold_membership_frozen",
        "to_state": "set01_gt_blind_sealed",
        "implementation_receipt_sha256": implementation_hash,
        "fold_membership_receipt_sha256": fold_hash,
        "run_1_receipt_sha256": run_1["receipt_sha256"],
        "run_2_receipt_sha256": run_2["receipt_sha256"],
        "run_1_raw_predictions_sha256": run_1["raw_predictions_sha256"],
        "run_2_raw_predictions_sha256": run_2["raw_predictions_sha256"],
        "run_1_selection_audit_sha256": run_1["selection_audit_sha256"],
        "run_2_selection_audit_sha256": run_2["selection_audit_sha256"],
        "raw_predictions_byte_identical": True,
        "selection_audit_byte_identical": True,
        "row_count": H9_COMMON_COHORT_COUNT,
        "measurement_ids_hash": ids_hash,
        "created_at": created_at,
    }
    return _seal_receipt(payload)


def verify_h9_raw_seal_receipt(
    source: bytes,
    *,
    expected_code_commit: str,
    expected_config_sha256: str,
    expected_research_gate_receipt_sha256: str,
    expected_implementation_receipt_sha256: str,
    expected_structure_queue_sha256: str,
    expected_observation_cache_hash: str,
    expected_fold_membership_receipt_sha256: str,
    run_1_receipt_source: bytes,
    run_2_receipt_source: bytes,
    run_1_raw_artifacts: H9RawArtifacts,
    run_2_raw_artifacts: H9RawArtifacts,
    frozen_measurement_ids: Sequence[str],
    expected_measurement_ids_hash: str,
) -> dict[str, object]:
    implementation_hash = _require_sha256(
        expected_implementation_receipt_sha256,
        "expected_implementation_receipt_sha256",
    )
    fold_hash = _require_sha256(
        expected_fold_membership_receipt_sha256,
        "expected_fold_membership_receipt_sha256",
    )
    ids_hash = _require_sha256(
        expected_measurement_ids_hash,
        "expected_measurement_ids_hash",
    )
    run_1, run_2 = _validated_raw_run_pair(
        run_1_receipt_source,
        run_2_receipt_source,
        run_1_raw_artifacts,
        run_2_raw_artifacts,
        frozen_measurement_ids,
        ids_hash,
        expected_code_commit,
        expected_config_sha256,
        expected_research_gate_receipt_sha256,
        implementation_hash,
        expected_structure_queue_sha256,
        expected_observation_cache_hash,
        fold_hash,
    )
    receipt = _load_receipt(source, "H9 raw seal receipt")
    _require_exact_keys(receipt, H9_RAW_SEAL_RECEIPT_FIELDS, "raw seal receipt")
    _require_literal(receipt, "schema_version", 1)
    _require_literal(receipt, "receipt_kind", "utfpr_h9_raw_seal_receipt_v1")
    _require_literal(receipt, "stage_id", H9_STAGE_ID)
    _require_literal(receipt, "from_state", "fold_membership_frozen")
    _require_literal(receipt, "to_state", "set01_gt_blind_sealed")
    expected_hashes = {
        "implementation_receipt_sha256": implementation_hash,
        "fold_membership_receipt_sha256": fold_hash,
        "run_1_receipt_sha256": run_1["receipt_sha256"],
        "run_2_receipt_sha256": run_2["receipt_sha256"],
        "run_1_raw_predictions_sha256": run_1["raw_predictions_sha256"],
        "run_2_raw_predictions_sha256": run_2["raw_predictions_sha256"],
        "run_1_selection_audit_sha256": run_1["selection_audit_sha256"],
        "run_2_selection_audit_sha256": run_2["selection_audit_sha256"],
        "measurement_ids_hash": ids_hash,
    }
    for field, expected_value in expected_hashes.items():
        if _require_sha256(receipt[field], field) != expected_value:
            raise H9ReceiptError(f"raw seal receipt {field} drifted")
    _require_literal(receipt, "raw_predictions_byte_identical", True)
    _require_literal(receipt, "selection_audit_byte_identical", True)
    _require_literal(receipt, "row_count", H9_COMMON_COHORT_COUNT)
    if (
        run_1_raw_artifacts.raw_predictions_bytes != run_2_raw_artifacts.raw_predictions_bytes
        or run_1_raw_artifacts.selection_audit_bytes != run_2_raw_artifacts.selection_audit_bytes
    ):
        raise H9ReceiptError("raw seal inputs are not byte-identical")
    _require_timestamp(receipt["created_at"], "created_at")
    _verify_self_hash(receipt)
    return dict(receipt)


def verify_h9_evaluation_unseal_receipt_v2(
    source: bytes,
    *,
    base_preregistration_source: bytes,
    base_strict_config_source: bytes,
    amendment_literature_review_source: bytes,
    amendment_idea_to_code_matrix_source: bytes,
    protocol_amendment_source: bytes,
    amendment_strict_config_source: bytes,
    base_research_gate_receipt_source: bytes,
    amendment_research_gate_receipt_source: bytes,
    raw_seal_receipt_source: bytes,
    fold_membership_receipt_source: bytes,
    expected_evaluation_layout_sha256: str,
    expected_raw_run_manifests: Mapping[str, str],
    required_evaluation_code_commit: str,
    required_evaluation_artifact_hashes: Mapping[str, str],
    required_test_ids: Mapping[str, Sequence[str]],
    required_review_ids: Sequence[str],
    expected_input_paths: Mapping[str, str],
    expected_truth_contract_hashes: Mapping[str, str],
    expected_truth_contract_sha256: str,
    expected_scope_hashes: Mapping[str, str],
    expected_scope_contract_sha256: str,
    expected_comparator_hashes: Mapping[str, str],
    expected_comparator_contract_sha256: str,
    expected_measurement_ids_hash: str,
) -> dict[str, object]:
    """Verify the v2 schema and predecessor byte bindings only.

    This verifier is not an authorization boundary.  The public evaluation
    runner first verifies the base gate, implementation, raw-seal, and fold
    chain independently; direct callers must do the same before opening any
    post-seal input.
    """

    predecessor_sources = {
        "base_preregistration_sha256": _exact_bytes(
            base_preregistration_source, "base_preregistration_source"
        ),
        "base_strict_config_sha256": _exact_bytes(
            base_strict_config_source, "base_strict_config_source"
        ),
        "protocol_amendment_sha256": _exact_bytes(
            protocol_amendment_source, "protocol_amendment_source"
        ),
        "amendment_strict_config_sha256": _exact_bytes(
            amendment_strict_config_source, "amendment_strict_config_source"
        ),
        "amendment_research_gate_receipt_sha256": _exact_bytes(
            amendment_research_gate_receipt_source,
            "amendment_research_gate_receipt_source",
        ),
        "raw_seal_receipt_sha256": _exact_bytes(raw_seal_receipt_source, "raw_seal_receipt_source"),
        "fold_membership_receipt_sha256": _exact_bytes(
            fold_membership_receipt_source,
            "fold_membership_receipt_source",
        ),
    }
    _verify_h9_eval_layout_research_gate_receipt(
        amendment_research_gate_receipt_source,
        literature_review_source=amendment_literature_review_source,
        idea_to_code_matrix_source=amendment_idea_to_code_matrix_source,
        protocol_amendment_source=protocol_amendment_source,
        strict_config_source=amendment_strict_config_source,
        base_research_gate_receipt_source=base_research_gate_receipt_source,
    )
    expected_layout_hash = _require_sha256(
        expected_evaluation_layout_sha256,
        "expected_evaluation_layout_sha256",
    )
    expected_manifests = _expected_hash_mapping(
        expected_raw_run_manifests,
        H9_RAW_RUN_MANIFEST_FIELDS,
        "expected_raw_run_manifests",
    )
    expected_code_commit = _require_commit(
        required_evaluation_code_commit,
        "required_evaluation_code_commit",
    )
    expected_artifact_hashes = _expected_hash_mapping(
        required_evaluation_artifact_hashes,
        H9_EVALUATION_ARTIFACT_HASH_FIELDS,
        "required_evaluation_artifact_hashes",
    )
    _require_exact_keys(
        required_test_ids,
        H9_IMPLEMENTATION_TEST_ID_FIELDS,
        "required_test_ids",
    )
    expected_test_ids = {
        field: _expected_string_sequence(required_test_ids[field], field)
        for field in H9_IMPLEMENTATION_TEST_ID_FIELDS
    }
    expected_review_ids = _expected_string_sequence(
        required_review_ids,
        "required_review_ids",
    )
    expected_paths = _expected_text_mapping(
        expected_input_paths,
        H9_EVALUATION_INPUT_PATH_FIELDS,
        "expected_input_paths",
    )
    expected_truth_hashes = _expected_hash_mapping(
        expected_truth_contract_hashes,
        H9_EXPECTED_TRUTH_CONTRACT_HASH_FIELDS,
        "expected_truth_contract_hashes",
    )
    expected_scope_source_hashes = _expected_hash_mapping(
        expected_scope_hashes,
        H9_EXPECTED_SCOPE_HASH_FIELDS,
        "expected_scope_hashes",
    )
    expected_comparator_source_hashes = _expected_hash_mapping(
        expected_comparator_hashes,
        H9_EXPECTED_COMPARATOR_HASH_FIELDS,
        "expected_comparator_hashes",
    )
    expected_truth_contract_hash = _require_sha256(
        expected_truth_contract_sha256,
        "expected_truth_contract_sha256",
    )
    expected_scope_contract_hash = _require_sha256(
        expected_scope_contract_sha256,
        "expected_scope_contract_sha256",
    )
    expected_comparator_contract_hash = _require_sha256(
        expected_comparator_contract_sha256,
        "expected_comparator_contract_sha256",
    )
    expected_ids_hash = _require_sha256(
        expected_measurement_ids_hash,
        "expected_measurement_ids_hash",
    )
    if expected_truth_hashes["measurement_ids_hash"] != expected_ids_hash:
        raise H9ReceiptError("truth contract measurement ID hash drifted")
    if expected_comparator_source_hashes["measurement_ids_hash"] != expected_ids_hash:
        raise H9ReceiptError("comparator contract measurement ID hash drifted")
    if expected_scope_source_hashes["fold_membership_receipt_sha256"] != _sha256(
        predecessor_sources["fold_membership_receipt_sha256"]
    ):
        raise H9ReceiptError("scope contract fold receipt actual-byte hash drifted")

    receipt = _load_receipt(source, "H9 evaluation-unseal v2 receipt")
    _require_exact_keys(
        receipt,
        H9_EVALUATION_UNSEAL_RECEIPT_V2_FIELDS,
        "evaluation-unseal v2 receipt",
    )
    _require_literal(receipt, "schema_version", 2)
    _require_literal(receipt, "receipt_kind", "utfpr_h9_evaluation_unseal_receipt_v2")
    _require_literal(receipt, "stage_id", H9_EVALUATION_STAGE_ID)
    _require_literal(receipt, "base_stage_id", H9_STAGE_ID)
    _require_literal(receipt, "from_state", "set01_gt_blind_sealed")
    _require_literal(receipt, "to_state", "evaluation_unsealed")
    for field, predecessor_source in predecessor_sources.items():
        if _require_sha256(receipt[field], field) != _sha256(predecessor_source):
            raise H9ReceiptError(f"{field} does not bind the actual predecessor bytes")
    if _require_sha256(receipt["evaluation_layout_sha256"], "evaluation_layout_sha256") != (
        expected_layout_hash
    ):
        raise H9ReceiptError("evaluation layout hash drifted")
    _require_hash_mapping_matches(
        receipt["raw_run_manifests"],
        expected_manifests,
        H9_RAW_RUN_MANIFEST_FIELDS,
        "raw_run_manifests",
    )
    if _require_commit(receipt["evaluation_code_commit"], "evaluation_code_commit") != (
        expected_code_commit
    ):
        raise H9ReceiptError("evaluation code commit drifted")
    _require_hash_mapping_matches(
        receipt["evaluation_artifact_hashes"],
        expected_artifact_hashes,
        H9_EVALUATION_ARTIFACT_HASH_FIELDS,
        "evaluation_artifact_hashes",
    )
    for field, expected_ids in expected_test_ids.items():
        if _string_list(receipt[field], field) != expected_ids:
            raise H9ReceiptError(f"{field} does not match the required test ID sequence")
    actual_review_ids = _validate_reviews(receipt["review_ids"], receipt["review_outcomes"])
    if actual_review_ids != expected_review_ids:
        raise H9ReceiptError("review_ids does not match the required review sequence")
    _require_text_mapping_matches(
        receipt["input_paths"],
        expected_paths,
        H9_EVALUATION_INPUT_PATH_FIELDS,
        "input_paths",
    )
    if _string_list(receipt["allowed_truth_fields"], "allowed_truth_fields") != (
        H9_ALLOWED_TRUTH_FIELDS
    ):
        raise H9ReceiptError("allowed_truth_fields drifted")
    if _string_list(receipt["allowed_scope_fields"], "allowed_scope_fields") != (
        H9_ALLOWED_SCOPE_FIELDS
    ):
        raise H9ReceiptError("allowed_scope_fields drifted")
    if _string_list(receipt["allowed_comparator_fields"], "allowed_comparator_fields") != (
        H9_ALLOWED_COMPARATOR_FIELDS
    ):
        raise H9ReceiptError("allowed_comparator_fields drifted")
    _require_hash_mapping_matches(
        receipt["expected_truth_contract_hashes"],
        expected_truth_hashes,
        H9_EXPECTED_TRUTH_CONTRACT_HASH_FIELDS,
        "expected_truth_contract_hashes",
    )
    _require_hash_mapping_matches(
        receipt["expected_scope_hashes"],
        expected_scope_source_hashes,
        H9_EXPECTED_SCOPE_HASH_FIELDS,
        "expected_scope_hashes",
    )
    _require_hash_mapping_matches(
        receipt["expected_comparator_hashes"],
        expected_comparator_source_hashes,
        H9_EXPECTED_COMPARATOR_HASH_FIELDS,
        "expected_comparator_hashes",
    )
    for field, expected_hash in (
        ("expected_truth_contract_sha256", expected_truth_contract_hash),
        ("expected_scope_contract_sha256", expected_scope_contract_hash),
        ("expected_comparator_contract_sha256", expected_comparator_contract_hash),
        ("measurement_ids_hash", expected_ids_hash),
    ):
        if _require_sha256(receipt[field], field) != expected_hash:
            raise H9ReceiptError(f"{field} drifted")
    _require_true(
        receipt["post_unseal_observed_scope_hashes_required"],
        "post_unseal_observed_scope_hashes_required",
    )
    outcomes = _mapping(receipt["verification_outcomes"], "verification_outcomes")
    _require_exact_keys(
        outcomes,
        H9_EVALUATION_UNSEAL_OUTCOME_FIELDS,
        "verification_outcomes",
    )
    for field in H9_EVALUATION_UNSEAL_OUTCOME_FIELDS:
        _require_true(outcomes[field], f"verification_outcomes.{field}")
    _require_issued_at(receipt["issued_at"])
    _verify_self_hash(receipt)
    return dict(receipt)


def _verify_h9_eval_layout_research_gate_receipt(
    source: bytes,
    *,
    literature_review_source: bytes,
    idea_to_code_matrix_source: bytes,
    protocol_amendment_source: bytes,
    strict_config_source: bytes,
    base_research_gate_receipt_source: bytes,
) -> None:
    actual_sources = {
        "literature_review_sha256": _exact_bytes(
            literature_review_source, "literature_review_source"
        ),
        "idea_to_code_matrix_sha256": _exact_bytes(
            idea_to_code_matrix_source, "idea_to_code_matrix_source"
        ),
        "preregistration_sha256": _exact_bytes(
            protocol_amendment_source, "protocol_amendment_source"
        ),
        "strict_config_sha256": _exact_bytes(strict_config_source, "strict_config_source"),
        "base_research_gate_receipt_sha256": _exact_bytes(
            base_research_gate_receipt_source,
            "base_research_gate_receipt_source",
        ),
    }
    receipt = _load_receipt(source, "H9 evaluation-layout research gate receipt")
    _require_exact_keys(
        receipt,
        H9_EVAL_LAYOUT_RESEARCH_GATE_RECEIPT_FIELDS,
        "evaluation-layout research gate receipt",
    )
    _require_literal(receipt, "schema_version", 1)
    _require_literal(
        receipt,
        "receipt_kind",
        "utfpr_h9_eval_layout_research_gate_receipt_v1",
    )
    _require_literal(receipt, "stage_id", H9_EVALUATION_STAGE_ID)
    _require_literal(receipt, "base_stage_id", H9_STAGE_ID)
    _require_literal(receipt, "from_state", "research_draft")
    _require_literal(receipt, "to_state", "amendment_preregistered")
    _require_literal(receipt, "candidate_namespace", H9_CANDIDATE_NAMESPACE)
    _require_literal(receipt, "primary_hypothesis", H9_PRIMARY_HYPOTHESIS)
    _require_commit(receipt["source_commit"], "source_commit")
    for field, actual_source in actual_sources.items():
        if _require_sha256(receipt[field], field) != _sha256(actual_source):
            raise H9ReceiptError(f"evaluation-layout gate {field} actual-byte hash drifted")
    gate_review_ids = (
        "h9_eval_layout_gate_spec_review",
        "h9_eval_layout_gate_state_machine_contract_check",
    )
    if _validate_reviews(receipt["review_ids"], receipt["review_outcomes"]) != (gate_review_ids):
        raise H9ReceiptError("evaluation-layout gate review IDs drifted")
    outcomes = cast(list[object], receipt["review_outcomes"])
    expected_outcomes = (
        (
            gate_review_ids[0],
            "full_gate_and_data_boundary",
            "resolved_zero_remaining_critical_or_important",
        ),
        (
            gate_review_ids[1],
            "final_state_transition_and_canonical_hash_reproduction",
            "passed_zero_critical_zero_important",
        ),
    )
    for index, expected in enumerate(expected_outcomes):
        outcome = _mapping(outcomes[index], f"review_outcomes[{index}]")
        _require_exact_keys(outcome, _REVIEW_OUTCOME_FIELDS, f"review_outcomes[{index}]")
        if (
            outcome["review_id"],
            outcome["scope"],
            outcome["outcome"],
        ) != expected:
            raise H9ReceiptError("evaluation-layout gate review outcome drifted")
    _require_true(
        receipt["implementation_and_synthetic_tests_allowed"],
        "implementation_and_synthetic_tests_allowed",
    )
    _require_literal(receipt, "post_seal_inputs_authorized", False)
    _require_issued_at(receipt["issued_at"])
    _verify_self_hash(receipt)


def build_h9_post_unseal_evaluation_receipt(
    *,
    run_id: str,
    evaluation_unseal_receipt_sha256: str,
    raw_run_manifest_hash: str,
    truth_source_sha256: str,
    truth_contract_sha256: str,
    expected_scope_hashes: Mapping[str, str],
    observed_scope_hashes: Mapping[str, str],
    expected_scope_contract_sha256: str,
    observed_scope_contract_sha256: str,
    comparator_predictions_sha256: str,
    comparator_manifest_sha256: str,
    comparator_contract_sha256: str,
    fold_affines_sha256: str,
    predictions_sha256: str,
    candidate_metrics_sha256: str,
    stratified_metrics_sha256: str,
    lineage_audit_sha256: str,
    manifest_sha256: str,
    ledger_sha256: str,
    admission_inputs_hash: str,
    issued_at: str,
) -> bytes:
    _require_run_id(run_id)
    hashes = {
        "evaluation_unseal_receipt_sha256": evaluation_unseal_receipt_sha256,
        "raw_run_manifest_hash": raw_run_manifest_hash,
        "truth_source_sha256": truth_source_sha256,
        "truth_contract_sha256": truth_contract_sha256,
        "expected_scope_contract_sha256": expected_scope_contract_sha256,
        "observed_scope_contract_sha256": observed_scope_contract_sha256,
        "comparator_predictions_sha256": comparator_predictions_sha256,
        "comparator_manifest_sha256": comparator_manifest_sha256,
        "comparator_contract_sha256": comparator_contract_sha256,
        "fold_affines_sha256": fold_affines_sha256,
        "predictions_sha256": predictions_sha256,
        "candidate_metrics_sha256": candidate_metrics_sha256,
        "stratified_metrics_sha256": stratified_metrics_sha256,
        "lineage_audit_sha256": lineage_audit_sha256,
        "manifest_sha256": manifest_sha256,
        "ledger_sha256": ledger_sha256,
        "admission_inputs_hash": admission_inputs_hash,
    }
    for field, value in hashes.items():
        _require_sha256(value, field)
    expected_scope = _expected_hash_mapping(
        expected_scope_hashes,
        H9_EXPECTED_SCOPE_HASH_FIELDS,
        "expected_scope_hashes",
    )
    observed_scope = _expected_hash_mapping(
        observed_scope_hashes,
        H9_EXPECTED_SCOPE_HASH_FIELDS,
        "observed_scope_hashes",
    )
    _require_timestamp(issued_at, "issued_at")
    return _seal_receipt(
        {
            "schema_version": 1,
            "receipt_kind": "utfpr_h9_post_unseal_evaluation_receipt_v1",
            "stage_id": H9_EVALUATION_STAGE_ID,
            "base_stage_id": H9_STAGE_ID,
            "run_id": run_id,
            "evaluation_unseal_receipt_sha256": hashes["evaluation_unseal_receipt_sha256"],
            "raw_run_manifest_hash": hashes["raw_run_manifest_hash"],
            "truth_source_sha256": hashes["truth_source_sha256"],
            "truth_contract_sha256": hashes["truth_contract_sha256"],
            "expected_scope_hashes": expected_scope,
            "observed_scope_hashes": observed_scope,
            "expected_scope_contract_sha256": hashes["expected_scope_contract_sha256"],
            "observed_scope_contract_sha256": hashes["observed_scope_contract_sha256"],
            "comparator_predictions_sha256": hashes["comparator_predictions_sha256"],
            "comparator_manifest_sha256": hashes["comparator_manifest_sha256"],
            "comparator_contract_sha256": hashes["comparator_contract_sha256"],
            "fold_affines_sha256": hashes["fold_affines_sha256"],
            "predictions_sha256": hashes["predictions_sha256"],
            "candidate_metrics_sha256": hashes["candidate_metrics_sha256"],
            "stratified_metrics_sha256": hashes["stratified_metrics_sha256"],
            "lineage_audit_sha256": hashes["lineage_audit_sha256"],
            "manifest_sha256": hashes["manifest_sha256"],
            "ledger_sha256": hashes["ledger_sha256"],
            "admission_inputs_hash": hashes["admission_inputs_hash"],
            "issued_at": issued_at,
        }
    )


def verify_h9_post_unseal_evaluation_receipt(
    source: bytes,
    *,
    expected_run_id: str,
    expected_values: Mapping[str, object],
) -> dict[str, object]:
    receipt = _load_receipt(source, "H9 post-unseal evaluation receipt")
    _require_exact_keys(
        receipt,
        H9_POST_UNSEAL_EVALUATION_RECEIPT_FIELDS,
        "H9 post-unseal evaluation receipt",
    )
    _require_literal(receipt, "schema_version", 1)
    _require_literal(
        receipt,
        "receipt_kind",
        "utfpr_h9_post_unseal_evaluation_receipt_v1",
    )
    _require_literal(receipt, "stage_id", H9_EVALUATION_STAGE_ID)
    _require_literal(receipt, "base_stage_id", H9_STAGE_ID)
    if _require_run_id(receipt["run_id"]) != _require_run_id(expected_run_id):
        raise H9ReceiptError("post-unseal evaluation run_id drifted")
    hash_fields = {
        field
        for field in H9_POST_UNSEAL_EVALUATION_RECEIPT_FIELDS
        if field.endswith("_sha256") or field.endswith("_hash")
    }
    hash_fields.discard("receipt_sha256")
    for field in sorted(hash_fields):
        _require_sha256(receipt[field], field)
    expected_scope = _mapping(receipt["expected_scope_hashes"], "expected_scope_hashes")
    observed_scope = _mapping(receipt["observed_scope_hashes"], "observed_scope_hashes")
    _require_exact_keys(expected_scope, H9_EXPECTED_SCOPE_HASH_FIELDS, "expected_scope_hashes")
    _require_exact_keys(observed_scope, H9_EXPECTED_SCOPE_HASH_FIELDS, "observed_scope_hashes")
    for mapping, label in (
        (expected_scope, "expected_scope_hashes"),
        (observed_scope, "observed_scope_hashes"),
    ):
        for field in H9_EXPECTED_SCOPE_HASH_FIELDS:
            _require_sha256(mapping[field], f"{label}.{field}")
    for field, expected in expected_values.items():
        if field in {"expected_scope_hashes", "observed_scope_hashes"}:
            actual = _mapping(receipt[field], field)
            expected_map = _mapping(expected, field)
            _require_exact_keys(actual, frozenset(expected_map), field)
            for key, value in expected_map.items():
                if actual[key] != value:
                    raise H9ReceiptError(f"{field}.{key} drifted")
        elif receipt.get(field) != expected:
            raise H9ReceiptError(f"{field} drifted")
    _require_timestamp(receipt["issued_at"], "issued_at")
    _verify_self_hash(receipt)
    return dict(receipt)


def build_h9_set01_evaluation_receipt(
    *,
    evaluation_unseal_receipt_sha256: str,
    run_1_evaluation_receipt_sha256: str,
    run_2_evaluation_receipt_sha256: str,
    run_1_artifact_hashes: Mapping[str, str],
    run_2_artifact_hashes: Mapping[str, str],
    admission_inputs_hash: str,
    issued_at: str,
) -> bytes:
    hashes = (
        evaluation_unseal_receipt_sha256,
        run_1_evaluation_receipt_sha256,
        run_2_evaluation_receipt_sha256,
        admission_inputs_hash,
    )
    for index, value in enumerate(hashes):
        _require_sha256(
            value,
            (
                "evaluation_unseal_receipt_sha256",
                "run_1_evaluation_receipt_sha256",
                "run_2_evaluation_receipt_sha256",
                "admission_inputs_hash",
            )[index],
        )
    run_1 = _expected_hash_mapping(
        run_1_artifact_hashes,
        H9_DETERMINISTIC_ARTIFACT_FIELDS,
        "run_1_artifact_hashes",
    )
    run_2 = _expected_hash_mapping(
        run_2_artifact_hashes,
        H9_DETERMINISTIC_ARTIFACT_FIELDS,
        "run_2_artifact_hashes",
    )
    _require_timestamp(issued_at, "issued_at")
    return _seal_receipt(
        {
            "schema_version": 1,
            "receipt_kind": "utfpr_h9_set01_evaluation_receipt_v1",
            "stage_id": H9_STAGE_ID,
            "from_state": "evaluation_unsealed",
            "to_state": "set01_evaluated",
            "evaluation_unseal_receipt_sha256": evaluation_unseal_receipt_sha256,
            "run_1_evaluation_receipt_sha256": run_1_evaluation_receipt_sha256,
            "run_2_evaluation_receipt_sha256": run_2_evaluation_receipt_sha256,
            "run_1_artifact_hashes": run_1,
            "run_2_artifact_hashes": run_2,
            "admission_inputs_hash": admission_inputs_hash,
            "issued_at": issued_at,
        }
    )


def build_h9_deterministic_result_receipt(
    *,
    evaluation_unseal_receipt_sha256: str,
    raw_run_manifest_hashes: Mapping[str, str],
    evaluation_run_manifest_hashes: Mapping[str, str],
    deterministic_artifact_hashes: Mapping[str, str],
    required_artifacts_byte_identical: bool,
    raw_roots_unchanged: bool,
    admission_inputs_hash: str,
    promotion_status: str,
    issued_at: str,
) -> bytes:
    for field, value in (
        ("evaluation_unseal_receipt_sha256", evaluation_unseal_receipt_sha256),
        ("admission_inputs_hash", admission_inputs_hash),
    ):
        _require_sha256(value, field)
    raw_hashes = _expected_hash_mapping(
        raw_run_manifest_hashes,
        H9_RAW_RUN_MANIFEST_FIELDS,
        "raw_run_manifest_hashes",
    )
    evaluation_hashes = _expected_hash_mapping(
        evaluation_run_manifest_hashes,
        H9_RAW_RUN_MANIFEST_FIELDS,
        "evaluation_run_manifest_hashes",
    )
    artifacts = _expected_hash_mapping(
        deterministic_artifact_hashes,
        H9_DETERMINISTIC_ARTIFACT_FIELDS,
        "deterministic_artifact_hashes",
    )
    if type(required_artifacts_byte_identical) is not bool or type(raw_roots_unchanged) is not bool:
        raise H9ReceiptError("deterministic receipt boolean fields must be exact booleans")
    _require_promotion_status(promotion_status)
    _require_timestamp(issued_at, "issued_at")
    return _seal_receipt(
        {
            "schema_version": 1,
            "receipt_kind": "utfpr_h9_deterministic_result_receipt_v1",
            "stage_id": H9_EVALUATION_STAGE_ID,
            "base_stage_id": H9_STAGE_ID,
            "evaluation_unseal_receipt_sha256": evaluation_unseal_receipt_sha256,
            "raw_run_manifest_hashes": raw_hashes,
            "evaluation_run_manifest_hashes": evaluation_hashes,
            "deterministic_artifact_hashes": artifacts,
            "required_artifacts_byte_identical": required_artifacts_byte_identical,
            "raw_roots_unchanged": raw_roots_unchanged,
            "admission_inputs_hash": admission_inputs_hash,
            "promotion_status": promotion_status,
            "issued_at": issued_at,
        }
    )


def build_h9_publish_receipt(
    *,
    evaluation_unseal_receipt_sha256: str,
    deterministic_result_receipt_sha256: str,
    published_output_path: str,
    published_file_hashes: Mapping[str, str],
    published_source_mapping: Mapping[str, str],
    raw_run_manifest_hashes: Mapping[str, str],
    no_replace_publish: bool,
    raw_roots_unchanged: bool,
    promotion_status: str,
    issued_at: str,
) -> bytes:
    for field, value in (
        ("evaluation_unseal_receipt_sha256", evaluation_unseal_receipt_sha256),
        ("deterministic_result_receipt_sha256", deterministic_result_receipt_sha256),
    ):
        _require_sha256(value, field)
    files = _expected_hash_mapping(
        published_file_hashes,
        H9_PUBLISHED_ARTIFACT_FIELDS,
        "published_file_hashes",
    )
    mapping = _expected_text_mapping(
        published_source_mapping,
        H9_PUBLISHED_ARTIFACT_FIELDS,
        "published_source_mapping",
    )
    raw_hashes = _expected_hash_mapping(
        raw_run_manifest_hashes,
        H9_RAW_RUN_MANIFEST_FIELDS,
        "raw_run_manifest_hashes",
    )
    if type(no_replace_publish) is not bool or type(raw_roots_unchanged) is not bool:
        raise H9ReceiptError("publish receipt boolean fields must be exact booleans")
    _text(published_output_path, "published_output_path")
    _require_promotion_status(promotion_status)
    _require_literal({"value": no_replace_publish}, "value", True)
    _require_literal({"value": raw_roots_unchanged}, "value", True)
    _require_timestamp(issued_at, "issued_at")
    return _seal_receipt(
        {
            "schema_version": 1,
            "receipt_kind": "utfpr_h9_publish_receipt_v1",
            "stage_id": H9_EVALUATION_STAGE_ID,
            "base_stage_id": H9_STAGE_ID,
            "evaluation_unseal_receipt_sha256": evaluation_unseal_receipt_sha256,
            "deterministic_result_receipt_sha256": deterministic_result_receipt_sha256,
            "published_output_path": published_output_path,
            "published_file_hashes": files,
            "published_source_mapping": mapping,
            "raw_run_manifest_hashes": raw_hashes,
            "no_replace_publish": no_replace_publish,
            "raw_roots_unchanged": raw_roots_unchanged,
            "promotion_status": promotion_status,
            "issued_at": issued_at,
        }
    )


def verify_h9_set01_evaluation_receipt(
    source: bytes,
    *,
    expected_evaluation_unseal_receipt_sha256: str,
    expected_run_1_evaluation_receipt_sha256: str,
    expected_run_2_evaluation_receipt_sha256: str,
    expected_artifact_hashes: Mapping[str, str],
    expected_admission_inputs_hash: str,
) -> dict[str, object]:
    receipt = _load_receipt(source, "H9 Set01 evaluation receipt")
    _require_exact_keys(receipt, H9_SET01_EVALUATION_RECEIPT_FIELDS, "H9 Set01 evaluation receipt")
    _require_literal(receipt, "schema_version", 1)
    _require_literal(receipt, "receipt_kind", "utfpr_h9_set01_evaluation_receipt_v1")
    _require_literal(receipt, "stage_id", H9_STAGE_ID)
    _require_literal(receipt, "from_state", "evaluation_unsealed")
    _require_literal(receipt, "to_state", "set01_evaluated")
    expected_values = {
        "evaluation_unseal_receipt_sha256": expected_evaluation_unseal_receipt_sha256,
        "run_1_evaluation_receipt_sha256": expected_run_1_evaluation_receipt_sha256,
        "run_2_evaluation_receipt_sha256": expected_run_2_evaluation_receipt_sha256,
        "admission_inputs_hash": expected_admission_inputs_hash,
    }
    for field, expected in expected_values.items():
        if _require_sha256(receipt[field], field) != _require_sha256(expected, field):
            raise H9ReceiptError(f"Set01 evaluation receipt {field} drifted")
    expected_artifacts = _expected_hash_mapping(
        expected_artifact_hashes,
        H9_DETERMINISTIC_ARTIFACT_FIELDS,
        "expected_artifact_hashes",
    )
    for label in ("run_1_artifact_hashes", "run_2_artifact_hashes"):
        _require_hash_mapping_matches(
            receipt[label], expected_artifacts, H9_DETERMINISTIC_ARTIFACT_FIELDS, label
        )
    _require_timestamp(receipt["issued_at"], "issued_at")
    _verify_self_hash(receipt)
    return dict(receipt)


def verify_h9_deterministic_result_receipt(
    source: bytes,
    *,
    expected_evaluation_unseal_receipt_sha256: str,
    expected_raw_run_manifest_hashes: Mapping[str, str],
    expected_evaluation_run_manifest_hashes: Mapping[str, str],
    expected_deterministic_artifact_hashes: Mapping[str, str],
    expected_admission_inputs_hash: str,
    expected_promotion_status: str,
) -> dict[str, object]:
    receipt = _load_receipt(source, "H9 deterministic result receipt")
    _require_exact_keys(
        receipt, H9_DETERMINISTIC_RESULT_RECEIPT_FIELDS, "H9 deterministic result receipt"
    )
    _require_literal(receipt, "schema_version", 1)
    _require_literal(receipt, "receipt_kind", "utfpr_h9_deterministic_result_receipt_v1")
    _require_literal(receipt, "stage_id", H9_EVALUATION_STAGE_ID)
    _require_literal(receipt, "base_stage_id", H9_STAGE_ID)
    for field, expected in (
        ("evaluation_unseal_receipt_sha256", expected_evaluation_unseal_receipt_sha256),
        ("admission_inputs_hash", expected_admission_inputs_hash),
    ):
        if _require_sha256(receipt[field], field) != _require_sha256(expected, field):
            raise H9ReceiptError(f"deterministic receipt {field} drifted")
    _require_hash_mapping_matches(
        receipt["raw_run_manifest_hashes"],
        _expected_hash_mapping(
            expected_raw_run_manifest_hashes,
            H9_RAW_RUN_MANIFEST_FIELDS,
            "expected_raw_run_manifest_hashes",
        ),
        H9_RAW_RUN_MANIFEST_FIELDS,
        "raw_run_manifest_hashes",
    )
    _require_hash_mapping_matches(
        receipt["evaluation_run_manifest_hashes"],
        _expected_hash_mapping(
            expected_evaluation_run_manifest_hashes,
            H9_RAW_RUN_MANIFEST_FIELDS,
            "expected_evaluation_run_manifest_hashes",
        ),
        H9_RAW_RUN_MANIFEST_FIELDS,
        "evaluation_run_manifest_hashes",
    )
    _require_hash_mapping_matches(
        receipt["deterministic_artifact_hashes"],
        _expected_hash_mapping(
            expected_deterministic_artifact_hashes,
            H9_DETERMINISTIC_ARTIFACT_FIELDS,
            "expected_deterministic_artifact_hashes",
        ),
        H9_DETERMINISTIC_ARTIFACT_FIELDS,
        "deterministic_artifact_hashes",
    )
    _require_literal(receipt, "required_artifacts_byte_identical", True)
    _require_literal(receipt, "raw_roots_unchanged", True)
    _require_literal(
        receipt, "promotion_status", _require_promotion_status(expected_promotion_status)
    )
    _require_timestamp(receipt["issued_at"], "issued_at")
    _verify_self_hash(receipt)
    return dict(receipt)


def verify_h9_publish_receipt(
    source: bytes,
    *,
    expected_evaluation_unseal_receipt_sha256: str,
    expected_deterministic_result_receipt_sha256: str,
    expected_published_output_path: str,
    expected_published_file_hashes: Mapping[str, str],
    expected_published_source_mapping: Mapping[str, str],
    expected_raw_run_manifest_hashes: Mapping[str, str],
    expected_promotion_status: str,
) -> dict[str, object]:
    receipt = _load_receipt(source, "H9 publish receipt")
    _require_exact_keys(receipt, H9_PUBLISH_RECEIPT_FIELDS, "H9 publish receipt")
    _require_literal(receipt, "schema_version", 1)
    _require_literal(receipt, "receipt_kind", "utfpr_h9_publish_receipt_v1")
    _require_literal(receipt, "stage_id", H9_EVALUATION_STAGE_ID)
    _require_literal(receipt, "base_stage_id", H9_STAGE_ID)
    for field, expected in (
        ("evaluation_unseal_receipt_sha256", expected_evaluation_unseal_receipt_sha256),
        ("deterministic_result_receipt_sha256", expected_deterministic_result_receipt_sha256),
    ):
        if _require_sha256(receipt[field], field) != _require_sha256(expected, field):
            raise H9ReceiptError(f"publish receipt {field} drifted")
    if _text(receipt["published_output_path"], "published_output_path") != _text(
        expected_published_output_path, "expected_published_output_path"
    ):
        raise H9ReceiptError("publish receipt published_output_path drifted")
    _require_hash_mapping_matches(
        receipt["published_file_hashes"],
        _expected_hash_mapping(
            expected_published_file_hashes,
            H9_PUBLISHED_ARTIFACT_FIELDS,
            "expected_published_file_hashes",
        ),
        H9_PUBLISHED_ARTIFACT_FIELDS,
        "published_file_hashes",
    )
    _require_text_mapping_matches(
        receipt["published_source_mapping"],
        _expected_text_mapping(
            expected_published_source_mapping,
            H9_PUBLISHED_ARTIFACT_FIELDS,
            "expected_published_source_mapping",
        ),
        H9_PUBLISHED_ARTIFACT_FIELDS,
        "published_source_mapping",
    )
    _require_hash_mapping_matches(
        receipt["raw_run_manifest_hashes"],
        _expected_hash_mapping(
            expected_raw_run_manifest_hashes,
            H9_RAW_RUN_MANIFEST_FIELDS,
            "expected_raw_run_manifest_hashes",
        ),
        H9_RAW_RUN_MANIFEST_FIELDS,
        "raw_run_manifest_hashes",
    )
    _require_literal(receipt, "no_replace_publish", True)
    _require_literal(receipt, "raw_roots_unchanged", True)
    _require_literal(
        receipt, "promotion_status", _require_promotion_status(expected_promotion_status)
    )
    _require_timestamp(receipt["issued_at"], "issued_at")
    _verify_self_hash(receipt)
    return dict(receipt)


def _load_receipt(source: bytes, label: str) -> dict[str, object]:
    if type(source) is not bytes:
        raise H9ReceiptError(f"{label} source must be exact bytes")
    try:
        return load_json_mapping(source, label)
    except ValueError as exc:
        raise H9ReceiptError(str(exc)) from exc


def _fold_records(value: object) -> tuple[H9FoldRecord, ...]:
    if type(value) is not list:
        raise H9ReceiptError("folds must be an exact list")
    records: list[H9FoldRecord] = []
    for index, item in enumerate(value):
        record = _mapping(item, f"folds[{index}]")
        _require_exact_keys(record, H9_FOLD_RECEIPT_FIELDS, f"folds[{index}]")
        try:
            records.append(
                H9FoldRecord(
                    validation_block=_text(
                        record["validation_block"],
                        f"folds[{index}].validation_block",
                    ),
                    training_measurement_ids=_measurement_id_list(
                        record["training_measurement_ids"],
                        f"folds[{index}].training_measurement_ids",
                    ),
                    training_measurement_ids_hash=_require_sha256(
                        record["training_measurement_ids_hash"],
                        f"folds[{index}].training_measurement_ids_hash",
                    ),
                    validation_measurement_ids=_measurement_id_list(
                        record["validation_measurement_ids"],
                        f"folds[{index}].validation_measurement_ids",
                    ),
                    validation_measurement_ids_hash=_require_sha256(
                        record["validation_measurement_ids_hash"],
                        f"folds[{index}].validation_measurement_ids_hash",
                    ),
                    purged_measurement_ids=_measurement_id_list(
                        record["purged_measurement_ids"],
                        f"folds[{index}].purged_measurement_ids",
                        allow_empty=True,
                    ),
                    purged_measurement_ids_hash=_require_sha256(
                        record["purged_measurement_ids_hash"],
                        f"folds[{index}].purged_measurement_ids_hash",
                    ),
                    train_validation_intersection_count=_nonnegative_integer(
                        record["train_validation_intersection_count"],
                        f"folds[{index}].train_validation_intersection_count",
                    ),
                    train_purged_intersection_count=_nonnegative_integer(
                        record["train_purged_intersection_count"],
                        f"folds[{index}].train_purged_intersection_count",
                    ),
                )
            )
        except H9FoldContractError as exc:
            raise H9ReceiptError(str(exc)) from exc
    return tuple(records)


def _parse_raw_run_receipt(
    source: bytes,
    raw_artifacts: H9RawArtifacts,
    frozen_measurement_ids: Sequence[str],
    expected_measurement_ids_hash: str,
) -> dict[str, object]:
    ids_hash = _require_sha256(
        expected_measurement_ids_hash,
        "expected_measurement_ids_hash",
    )
    raw_hash, audit_hash = _verify_raw_artifacts(
        raw_artifacts,
        frozen_measurement_ids,
        ids_hash,
    )
    receipt = _load_receipt(source, "H9 raw run receipt")
    _require_exact_keys(receipt, H9_RAW_RUN_RECEIPT_FIELDS, "raw run receipt")
    _require_literal(receipt, "schema_version", 1)
    _require_literal(receipt, "receipt_kind", "utfpr_h9_raw_run_receipt_v1")
    _require_literal(receipt, "stage_id", H9_STAGE_ID)
    _require_run_id(receipt["run_id"])
    _require_commit(receipt["code_commit"], "code_commit")
    for field in (
        "config_sha256",
        "research_gate_receipt_sha256",
        "implementation_receipt_sha256",
        "structure_queue_sha256",
        "observation_cache_hash",
        "fold_membership_receipt_sha256",
    ):
        _require_sha256(receipt[field], field)
    if _require_sha256(receipt["raw_predictions_sha256"], "raw_predictions_sha256") != raw_hash:
        raise H9ReceiptError("raw run receipt raw prediction SHA256 drifted")
    if _require_sha256(receipt["selection_audit_sha256"], "selection_audit_sha256") != audit_hash:
        raise H9ReceiptError("raw run receipt selection audit SHA256 drifted")
    _require_literal(receipt, "row_count", H9_COMMON_COHORT_COUNT)
    if _require_sha256(receipt["measurement_ids_hash"], "measurement_ids_hash") != ids_hash:
        raise H9ReceiptError("raw run receipt measurement ID hash drifted")
    _require_timestamp(receipt["created_at"], "created_at")
    _verify_self_hash(receipt)
    return dict(receipt)


def _validated_raw_run_pair(
    run_1_source: bytes,
    run_2_source: bytes,
    run_1_artifacts: H9RawArtifacts,
    run_2_artifacts: H9RawArtifacts,
    frozen_measurement_ids: Sequence[str],
    ids_hash: str,
    code_commit: str,
    config_sha256: str,
    research_gate_receipt_sha256: str,
    implementation_hash: str,
    structure_queue_sha256: str,
    observation_cache_hash: str,
    fold_hash: str,
) -> tuple[dict[str, object], dict[str, object]]:
    run_1 = verify_h9_raw_run_receipt(
        run_1_source,
        expected_run_id="run-1",
        expected_code_commit=code_commit,
        expected_config_sha256=config_sha256,
        expected_research_gate_receipt_sha256=research_gate_receipt_sha256,
        expected_implementation_receipt_sha256=implementation_hash,
        expected_structure_queue_sha256=structure_queue_sha256,
        expected_observation_cache_hash=observation_cache_hash,
        expected_fold_membership_receipt_sha256=fold_hash,
        raw_artifacts=run_1_artifacts,
        frozen_measurement_ids=frozen_measurement_ids,
        expected_measurement_ids_hash=ids_hash,
    )
    run_2 = verify_h9_raw_run_receipt(
        run_2_source,
        expected_run_id="run-2",
        expected_code_commit=code_commit,
        expected_config_sha256=config_sha256,
        expected_research_gate_receipt_sha256=research_gate_receipt_sha256,
        expected_implementation_receipt_sha256=implementation_hash,
        expected_structure_queue_sha256=structure_queue_sha256,
        expected_observation_cache_hash=observation_cache_hash,
        expected_fold_membership_receipt_sha256=fold_hash,
        raw_artifacts=run_2_artifacts,
        frozen_measurement_ids=frozen_measurement_ids,
        expected_measurement_ids_hash=ids_hash,
    )
    return run_1, run_2


def _verify_raw_artifacts(
    artifacts: H9RawArtifacts,
    frozen_measurement_ids: Sequence[str],
    ids_hash: str,
) -> tuple[str, str]:
    from ops.evidence.utfpr.h9_planar_vector_ols.raw_artifacts import (
        H9RawArtifactError,
        H9RawArtifacts,
        verify_h9_raw_artifacts,
    )

    if type(artifacts) is not H9RawArtifacts:
        raise H9ReceiptError("raw_artifacts must be an exact H9RawArtifacts value")
    raw_hash = hashlib.sha256(artifacts.raw_predictions_bytes).hexdigest()
    audit_hash = hashlib.sha256(artifacts.selection_audit_bytes).hexdigest()
    if artifacts.raw_predictions_sha256 != raw_hash:
        raise H9ReceiptError("raw_predictions_sha256 does not match artifact bytes")
    if artifacts.selection_audit_sha256 != audit_hash:
        raise H9ReceiptError("selection_audit_sha256 does not match artifact bytes")
    try:
        verify_h9_raw_artifacts(
            artifacts.raw_predictions_bytes,
            artifacts.selection_audit_bytes,
            frozen_measurement_ids,
            expected_measurement_ids_hash=ids_hash,
        )
    except H9RawArtifactError as exc:
        raise H9ReceiptError(str(exc)) from exc
    return raw_hash, audit_hash


def _validate_reviews(review_ids_value: object, outcomes_value: object) -> tuple[str, ...]:
    review_ids = _string_list(review_ids_value, "review_ids")
    if type(outcomes_value) is not list or not outcomes_value:
        raise H9ReceiptError("review_outcomes must be a nonempty list")
    outcome_ids: list[str] = []
    for index, value in enumerate(outcomes_value):
        outcome = _mapping(value, f"review_outcomes[{index}]")
        _require_exact_keys(
            outcome,
            _REVIEW_OUTCOME_FIELDS,
            f"review_outcomes[{index}]",
        )
        review_id = _text(outcome["review_id"], f"review_outcomes[{index}].review_id")
        _text(outcome["scope"], f"review_outcomes[{index}].scope")
        status = _text(outcome["outcome"], f"review_outcomes[{index}].outcome")
        if status not in _ACCEPTED_REVIEW_OUTCOMES:
            raise H9ReceiptError(
                f"review_outcomes[{index}] has unresolved Critical/Important findings"
            )
        outcome_ids.append(review_id)
    if len(outcome_ids) != len(set(outcome_ids)):
        raise H9ReceiptError("review_outcomes review IDs must be unique")
    if tuple(outcome_ids) != review_ids:
        raise H9ReceiptError("review_outcomes must exactly align with review_ids")
    return review_ids


def _expected_hash_mapping(
    value: Mapping[str, str],
    expected_fields: frozenset[str],
    label: str,
) -> dict[str, str]:
    _require_exact_keys(value, expected_fields, label)
    return {field: _require_sha256(value[field], f"{label}[{field!r}]") for field in value}


def _expected_text_mapping(
    value: Mapping[str, str],
    expected_fields: frozenset[str],
    label: str,
) -> dict[str, str]:
    _require_exact_keys(value, expected_fields, label)
    return {field: _text(value[field], f"{label}[{field!r}]") for field in value}


def _require_hash_mapping_matches(
    value: object,
    expected: Mapping[str, str],
    expected_fields: frozenset[str],
    label: str,
) -> None:
    actual = _mapping(value, label)
    _require_exact_keys(actual, expected_fields, label)
    for field, expected_hash in expected.items():
        if _require_sha256(actual[field], f"{label}.{field}") != expected_hash:
            raise H9ReceiptError(f"{label}.{field} drifted")


def _require_text_mapping_matches(
    value: object,
    expected: Mapping[str, str],
    expected_fields: frozenset[str],
    label: str,
) -> None:
    actual = _mapping(value, label)
    _require_exact_keys(actual, expected_fields, label)
    for field, expected_text in expected.items():
        if _text(actual[field], f"{label}.{field}") != expected_text:
            raise H9ReceiptError(f"{label}.{field} drifted")


def _expected_string_sequence(value: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise H9ReceiptError(f"{label} must be a nonempty sequence")
    values = tuple(value)
    return _validate_unique_strings(values, label)


def _string_list(value: object, label: str) -> tuple[str, ...]:
    if type(value) is not list:
        raise H9ReceiptError(f"{label} must be a nonempty list")
    return _validate_unique_strings(tuple(value), label)


def _measurement_id_list(
    value: object,
    label: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if type(value) is not list:
        raise H9ReceiptError(f"{label} must be an exact list")
    values = tuple(value)
    if not values and allow_empty:
        return ()
    return _validate_unique_strings(values, label)


def _validate_unique_strings(values: tuple[object, ...], label: str) -> tuple[str, ...]:
    if not values or any(type(value) is not str or not value for value in values):
        raise H9ReceiptError(f"{label} must contain nonempty exact strings")
    strings = cast(tuple[str, ...], values)
    if len(strings) != len(set(strings)):
        raise H9ReceiptError(f"{label} must contain unique strings")
    return strings


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise H9ReceiptError(f"{label} must be a string-keyed mapping")
    return cast(Mapping[str, object], value)


def _require_exact_keys(
    mapping: Mapping[str, object],
    expected: frozenset[str],
    label: str,
) -> None:
    if any(type(key) is not str for key in mapping):
        raise H9ReceiptError(f"{label} keys must be strings")
    if set(mapping) != expected:
        raise H9ReceiptError(f"{label} has missing or extra fields")


def _require_literal(mapping: Mapping[str, object], field: str, expected: object) -> None:
    actual = mapping[field]
    if type(actual) is not type(expected) or actual != expected:
        raise H9ReceiptError(f"{field} does not match the frozen value")


def _require_true(value: object, label: str) -> None:
    if type(value) is not bool or value is not True:
        raise H9ReceiptError(f"{label} must be true")


def _text(value: object, label: str) -> str:
    if type(value) is not str or not value:
        raise H9ReceiptError(f"{label} must be nonempty exact text")
    return cast(str, value)


def _require_promotion_status(value: object) -> str:
    text = _text(value, "promotion_status")
    if text not in {"admitted", "not_admitted"}:
        raise H9ReceiptError("promotion_status is outside the frozen state values")
    return text


def _require_sha256(value: object, label: str) -> str:
    text = _text(value, label)
    if len(text) != 64 or any(character not in _LOWER_HEX for character in text):
        raise H9ReceiptError(f"{label} must be a lowercase SHA256")
    return text


def _require_commit(value: object, label: str) -> str:
    text = _text(value, label)
    if len(text) != 40 or any(character not in _LOWER_HEX for character in text):
        raise H9ReceiptError(f"{label} must be a 40-character lowercase Git commit")
    return text


def _require_issued_at(value: object) -> str:
    return _require_timestamp(value, "issued_at")


def _require_timestamp(value: object, label: str) -> str:
    text = _text(value, label)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise H9ReceiptError(f"{label} must be valid ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise H9ReceiptError(f"{label} must include a timezone")
    return text


def _verify_self_hash(receipt: Mapping[str, object]) -> None:
    claimed = _require_sha256(receipt["receipt_sha256"], "receipt_sha256")
    unsigned = dict(receipt)
    unsigned.pop("receipt_sha256")
    if canonical_hash(unsigned) != claimed:
        raise H9ReceiptError("receipt self hash drifted")


def _exact_bytes(value: object, label: str) -> bytes:
    if type(value) is not bytes:
        raise H9ReceiptError(f"{label} must be exact bytes")
    return cast(bytes, value)


def _sha256(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def _seal_receipt(payload: Mapping[str, object]) -> bytes:
    unsigned = dict(payload)
    sealed = {**unsigned, "receipt_sha256": canonical_hash(unsigned)}
    return json.dumps(
        sealed,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _nonnegative_integer(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise H9ReceiptError(f"{label} must be a nonnegative exact integer")
    return cast(int, value)


def _require_run_id(value: object) -> str:
    run_id = _text(value, "run_id")
    if run_id not in H9_RAW_RUN_IDS:
        raise H9ReceiptError("run_id must be run-1 or run-2")
    return run_id
