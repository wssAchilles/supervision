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
