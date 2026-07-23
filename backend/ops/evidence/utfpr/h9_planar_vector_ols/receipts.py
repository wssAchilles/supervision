from __future__ import annotations

import string
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import cast

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.tuning_run.artifact_io import load_json_mapping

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


def _load_receipt(source: bytes, label: str) -> dict[str, object]:
    if type(source) is not bytes:
        raise H9ReceiptError(f"{label} source must be exact bytes")
    try:
        return load_json_mapping(source, label)
    except ValueError as exc:
        raise H9ReceiptError(str(exc)) from exc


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
    text = _text(value, "issued_at")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise H9ReceiptError("issued_at must be valid ISO-8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise H9ReceiptError("issued_at must include a timezone")
    return text


def _verify_self_hash(receipt: Mapping[str, object]) -> None:
    claimed = _require_sha256(receipt["receipt_sha256"], "receipt_sha256")
    unsigned = dict(receipt)
    unsigned.pop("receipt_sha256")
    if canonical_hash(unsigned) != claimed:
        raise H9ReceiptError("receipt self hash drifted")
