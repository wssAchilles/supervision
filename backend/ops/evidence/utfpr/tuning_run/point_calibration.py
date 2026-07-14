from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path

from ops.evidence.core import _read_regular_file_bytes, canonical_hash
from ops.evidence.utfpr.trial_core import UTFPRTrialSourceHashes
from ops.evidence.utfpr.tuning_run.contracts import Set01TuningRunConfig
from ops.evidence.utfpr.tuning_run.evaluation import (
    selected_calibration_id,
    selected_structure_id,
)

POINT_CALIBRATION_PATH = "point_calibration.json"

_AFFINE_MODE = "per_lane_affine"
_AFFINE_FALLBACK_REASONS = frozenset({"fewer_than_two_samples", "constant_prediction"})
_POINT_CALIBRATION_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_kind",
        "dataset_id",
        "fit_source",
        "selection",
        "fit",
        "application",
        "artifact_hash",
    }
)
_FIT_SOURCE_FIELDS = frozenset(
    {
        "set_id",
        "split",
        "ledger_sha256",
        "ledger_hash",
        "run_config_sha256",
        "tuning_protocol_sha256",
        "tuning_protocol_hash",
        "observation_cache_hash",
        "lanes_sha256",
        "matrix_sha256",
    }
)
_SELECTION_FIELDS = frozenset(
    {
        "structure",
        "calibration",
        "training_measurement_count",
        "training_measurement_ids_hash",
    }
)
_STRUCTURE_FIELDS = frozenset(
    {
        "candidate_id",
        "config",
        "config_hash",
        "effective_config",
        "effective_configuration_hash",
    }
)
_CALIBRATION_FIELDS = frozenset({"candidate_id", "config", "config_hash"})
_APPLICATION_FIELDS = frozenset({"stage", "scope", "apply_once", "contact_point_mode", "transform"})
_AFFINE_FIT_FIELDS = frozenset(
    {
        "mode",
        "global_scale",
        "lane_scales",
        "lane_sample_counts",
        "sample_count",
        "shrinkage_strength",
        "lane_affines",
        "lane_affine_fallbacks",
    }
)


def build_point_calibration_artifact(
    ledger: Mapping[str, object],
    run_config: Set01TuningRunConfig,
    source_hashes: UTFPRTrialSourceHashes,
    *,
    ledger_sha256: str,
    ledger_hash: str,
) -> dict[str, object]:
    for field_name, expected in (
        ("dataset_id", "utfpr"),
        ("set_id", "Set01"),
        ("split", "dev"),
    ):
        if ledger.get(field_name) != expected:
            raise ValueError(f"Set01 tuning ledger {field_name} differs from contract")
    if source_hashes != run_config.expected_source_hashes:
        raise ValueError("point calibration source hashes differ from run config")
    if ledger.get("source_hashes") != source_hashes.to_mapping():
        raise ValueError("point calibration source hashes differ from ledger")
    _require_sha256(ledger_sha256, "ledger_sha256")
    _require_sha256(ledger_hash, "ledger_hash")

    structure_id = selected_structure_id(ledger)
    calibration_id = selected_calibration_id(ledger)
    structure = _selected_space_row(ledger, "candidate_space", structure_id)
    calibration = _selected_space_row(ledger, "calibration_space", calibration_id)
    final_calibration = _mapping_field(ledger, "final_calibration", "Set01 tuning ledger")
    fit = _plain_mapping(final_calibration.get("fit"), "final calibration fit")
    training_count = final_calibration.get("training_measurement_count")
    if (
        isinstance(training_count, bool)
        or not isinstance(training_count, int)
        or training_count <= 0
    ):
        raise ValueError("final calibration training measurement count is invalid")
    training_ids_hash = final_calibration.get("training_measurement_ids_hash")
    _require_sha256(training_ids_hash, "training_measurement_ids_hash")
    assert isinstance(training_ids_hash, str)

    structure_config = _plain_mapping(structure.get("scalar_config"), "structure config")
    effective_config = _plain_mapping(
        structure.get("effective_config"),
        "structure effective config",
    )
    contact_point_mode = effective_config.get("contact_point_mode")
    if not isinstance(contact_point_mode, str) or not contact_point_mode:
        raise ValueError("structure contact point mode is invalid")
    structure_config_hash = structure.get("config_hash")
    effective_configuration_hash = structure.get("effective_configuration_hash")
    calibration_config_hash = calibration.get("config_hash")
    _require_sha256(structure_config_hash, "structure config hash")
    _require_sha256(
        effective_configuration_hash,
        "structure effective configuration hash",
    )
    _require_sha256(calibration_config_hash, "calibration config hash")
    assert isinstance(structure_config_hash, str)
    assert isinstance(effective_configuration_hash, str)
    assert isinstance(calibration_config_hash, str)

    payload: dict[str, object] = {
        "schema_version": 1,
        "artifact_kind": "utfpr_point_calibration",
        "dataset_id": "utfpr",
        "fit_source": {
            "set_id": "Set01",
            "split": "dev",
            "ledger_sha256": ledger_sha256,
            "ledger_hash": ledger_hash,
            "run_config_sha256": run_config.config_sha256,
            "tuning_protocol_sha256": run_config.protocol_sha256,
            "tuning_protocol_hash": _sha256_field(
                ledger,
                "tuning_protocol_hash",
                "Set01 tuning ledger",
            ),
            "observation_cache_hash": source_hashes.observation_cache_hash,
            "lanes_sha256": source_hashes.lanes_sha256,
            "matrix_sha256": source_hashes.matrix_sha256,
        },
        "selection": {
            "structure": {
                "candidate_id": structure_id,
                "config": structure_config,
                "config_hash": structure_config_hash,
                "effective_config": effective_config,
                "effective_configuration_hash": effective_configuration_hash,
            },
            "calibration": {
                "candidate_id": calibration_id,
                "config": _plain_mapping(
                    calibration.get("scalar_config"),
                    "calibration config",
                ),
                "config_hash": calibration_config_hash,
            },
            "training_measurement_count": training_count,
            "training_measurement_ids_hash": training_ids_hash,
        },
        "fit": fit,
        "application": {
            "stage": "post_profile_speed_estimation_pre_metrics_and_interval_calibration",
            "scope": "all_speed_experiment_profiles",
            "apply_once": True,
            "contact_point_mode": contact_point_mode,
            "transform": "per_lane_speed_affine",
        },
    }
    artifact = {**payload, "artifact_hash": canonical_hash(payload)}
    _validate_point_calibration_payload(artifact)
    return artifact


def load_point_calibration_artifact(
    path: Path,
    *,
    expected_sha256: str,
    expected_artifact_hash: str,
) -> dict[str, object]:
    _require_sha256(expected_sha256, "expected point calibration SHA256")
    _require_sha256(expected_artifact_hash, "expected point calibration artifact hash")
    source = _read_regular_file_bytes(path, "point calibration artifact")
    if hashlib.sha256(source).hexdigest() != expected_sha256:
        raise ValueError("point calibration SHA256 differs from manifest")
    artifact = _load_json_mapping(source, "point calibration artifact")
    _validate_point_calibration_payload(artifact)
    if artifact["artifact_hash"] != expected_artifact_hash:
        raise ValueError("point calibration artifact hash differs from manifest")
    return artifact


def _validate_point_calibration_payload(artifact: Mapping[str, object]) -> None:
    if set(artifact) != _POINT_CALIBRATION_FIELDS:
        raise ValueError("point calibration fields differ from schema version 1")
    if artifact.get("schema_version") != 1 or isinstance(artifact.get("schema_version"), bool):
        raise ValueError("unsupported point calibration schema_version")
    if artifact.get("artifact_kind") != "utfpr_point_calibration":
        raise ValueError("point calibration artifact_kind differs from contract")
    if artifact.get("dataset_id") != "utfpr":
        raise ValueError("point calibration dataset_id differs from contract")

    fit_source = _mapping_field(artifact, "fit_source", "point calibration")
    _require_fields(fit_source, _FIT_SOURCE_FIELDS, "point calibration fit_source")
    if fit_source.get("set_id") != "Set01" or fit_source.get("split") != "dev":
        raise ValueError("point calibration fit_source differs from Set01 dev")
    for field_name in _FIT_SOURCE_FIELDS - {"set_id", "split"}:
        _sha256_field(fit_source, field_name, "point calibration fit_source")

    selection = _mapping_field(artifact, "selection", "point calibration")
    _require_fields(selection, _SELECTION_FIELDS, "point calibration selection")
    structure = _mapping_field(selection, "structure", "point calibration selection")
    calibration = _mapping_field(
        selection,
        "calibration",
        "point calibration selection",
    )
    _require_fields(structure, _STRUCTURE_FIELDS, "point calibration structure")
    _require_fields(calibration, _CALIBRATION_FIELDS, "point calibration calibration")
    for row, label in ((structure, "structure"), (calibration, "calibration")):
        candidate_id = row.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError(f"point calibration {label} candidate ID is invalid")
        _plain_mapping(row.get("config"), f"point calibration {label} config")
        _sha256_field(row, "config_hash", f"point calibration {label}")
    if calibration.get("candidate_id") != _AFFINE_MODE:
        raise ValueError("point calibration candidate_id must be per_lane_affine")
    calibration_config = _plain_mapping(
        calibration.get("config"),
        "point calibration calibration config",
    )
    _require_fields(
        calibration_config,
        frozenset({"mode", "shrinkage_strength"}),
        "point calibration calibration config",
    )
    if calibration_config.get("mode") != _AFFINE_MODE:
        raise ValueError("point calibration config mode must be per_lane_affine")
    if (
        _finite_number(
            calibration_config.get("shrinkage_strength"),
            "point calibration config shrinkage_strength",
        )
        != 0.0
    ):
        raise ValueError("per_lane_affine config shrinkage_strength must be zero")
    _plain_mapping(
        structure.get("effective_config"),
        "point calibration structure effective config",
    )
    _sha256_field(
        structure,
        "effective_configuration_hash",
        "point calibration structure",
    )
    training_count = selection.get("training_measurement_count")
    if (
        isinstance(training_count, bool)
        or not isinstance(training_count, int)
        or training_count <= 0
    ):
        raise ValueError("point calibration training measurement count is invalid")
    _sha256_field(
        selection,
        "training_measurement_ids_hash",
        "point calibration selection",
    )

    fit = _mapping_field(artifact, "fit", "point calibration")
    _validate_affine_fit(fit, training_count=training_count)

    application = _mapping_field(artifact, "application", "point calibration")
    _require_fields(application, _APPLICATION_FIELDS, "point calibration application")
    if (
        application.get("stage")
        != "post_profile_speed_estimation_pre_metrics_and_interval_calibration"
    ):
        raise ValueError("point calibration application stage differs from contract")
    if application.get("scope") != "all_speed_experiment_profiles":
        raise ValueError("point calibration application scope differs from contract")
    if application.get("apply_once") is not True:
        raise ValueError("point calibration must be applied exactly once")
    if application.get("transform") != "per_lane_speed_affine":
        raise ValueError("point calibration application transform differs from contract")
    contact_point_mode = application.get("contact_point_mode")
    if not isinstance(contact_point_mode, str) or not contact_point_mode:
        raise ValueError("point calibration application contact point mode is invalid")

    artifact_hash = _sha256_field(artifact, "artifact_hash", "point calibration")
    without_hash = dict(artifact)
    without_hash.pop("artifact_hash")
    if canonical_hash(without_hash) != artifact_hash:
        raise ValueError("point calibration artifact hash drift")


def _validate_affine_fit(
    fit: Mapping[str, object],
    *,
    training_count: int,
) -> None:
    _require_fields(fit, _AFFINE_FIT_FIELDS, "point calibration fit")
    if fit.get("mode") != _AFFINE_MODE:
        raise ValueError("point calibration fit mode must be per_lane_affine")
    global_scale = _positive_finite_number(
        fit.get("global_scale"),
        "point calibration global_scale",
    )
    if (
        _finite_number(
            fit.get("shrinkage_strength"),
            "point calibration shrinkage_strength",
        )
        != 0.0
    ):
        raise ValueError("per_lane_affine fit shrinkage_strength must be zero")

    sample_count = _non_negative_integer(
        fit.get("sample_count"),
        "point calibration sample_count",
    )
    if sample_count == 0:
        raise ValueError("point calibration fit requires training samples")
    if sample_count != training_count:
        raise ValueError("point calibration training count differs from fit sample_count")

    raw_counts = _mapping_field(fit, "lane_sample_counts", "point calibration fit")
    if not raw_counts:
        raise ValueError("point calibration lane_sample_counts must not be empty")
    counts: dict[str, int] = {}
    for lane_id, value in raw_counts.items():
        if not lane_id:
            raise ValueError("point calibration lane IDs must not be empty")
        counts[lane_id] = _non_negative_integer(
            value,
            f"point calibration lane {lane_id} sample count",
        )
    if sum(counts.values()) != sample_count:
        raise ValueError("point calibration lane sample counts differ from sample_count")

    lane_scales = _mapping_field(fit, "lane_scales", "point calibration fit")
    if lane_scales:
        raise ValueError("per_lane_affine fit lane_scales must be empty")

    raw_affines = _mapping_field(fit, "lane_affines", "point calibration fit")
    if not raw_affines:
        raise ValueError("point calibration lane_affines must not be empty")
    if set(raw_affines) != set(counts):
        raise ValueError("point calibration lane_affines differ from expected lane set")
    affines: dict[str, tuple[float, float]] = {}
    for lane_id, value in raw_affines.items():
        affine = _mapping_field(
            {"affine": value},
            "affine",
            f"point calibration lane {lane_id}",
        )
        _require_fields(
            affine,
            frozenset({"slope", "offset"}),
            f"point calibration lane {lane_id} affine",
        )
        affines[lane_id] = (
            _positive_finite_number(
                affine.get("slope"),
                f"point calibration lane {lane_id} slope",
            ),
            _finite_number(
                affine.get("offset"),
                f"point calibration lane {lane_id} offset",
            ),
        )

    fallbacks = _mapping_field(fit, "lane_affine_fallbacks", "point calibration fit")
    if not set(fallbacks).issubset(counts):
        raise ValueError("point calibration fallback lane differs from expected lane set")
    for lane_id, reason in fallbacks.items():
        if not isinstance(reason, str) or reason not in _AFFINE_FALLBACK_REASONS:
            raise ValueError("point calibration fallback reason is invalid")
        if reason == "fewer_than_two_samples" and counts[lane_id] >= 2:
            raise ValueError("fewer_than_two_samples fallback count is invalid")
        if reason == "constant_prediction" and counts[lane_id] < 2:
            raise ValueError("constant_prediction fallback count is invalid")
        if affines[lane_id] != (global_scale, 0.0):
            raise ValueError("point calibration fallback affine differs from fit semantics")
    for lane_id, count in counts.items():
        if count < 2 and fallbacks.get(lane_id) != "fewer_than_two_samples":
            raise ValueError("sparse point calibration lane requires explicit fallback")


def _selected_space_row(
    ledger: Mapping[str, object],
    field_name: str,
    candidate_id: str,
) -> Mapping[str, object]:
    rows = ledger.get(field_name)
    if not isinstance(rows, list):
        raise ValueError(f"Set01 tuning ledger {field_name} is invalid")
    matches = [
        row for row in rows if isinstance(row, Mapping) and row.get("candidate_id") == candidate_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Set01 tuning ledger selected {field_name} row is invalid")
    return matches[0]


def _plain_mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping")
    try:
        plain = json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain plain JSON values") from exc
    assert isinstance(plain, dict)
    return plain


def _mapping_field(
    payload: Mapping[str, object],
    field_name: str,
    label: str,
) -> Mapping[str, object]:
    value = payload.get(field_name)
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} {field_name} must be a mapping")
    return value


def _require_fields(
    payload: Mapping[str, object],
    fields: frozenset[str],
    label: str,
) -> None:
    if set(payload) != fields:
        raise ValueError(f"{label} fields differ from schema version 1")


def _finite_number(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _positive_finite_number(value: object, label: str) -> float:
    result = _finite_number(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be positive")
    return result


def _non_negative_integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _sha256_field(
    payload: Mapping[str, object],
    field_name: str,
    label: str,
) -> str:
    value = payload.get(field_name)
    _require_sha256(value, f"{label} {field_name}")
    assert isinstance(value, str)
    return value


def _require_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256 digest")


def _load_json_mapping(source: bytes, label: str) -> dict[str, object]:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        payload: dict[str, object] = {}
        for key, value in pairs:
            if key in payload:
                raise ValueError(f"duplicate {label} key: {key}")
            payload[key] = value
        return payload

    def reject_constant(value: str) -> object:
        raise ValueError(f"invalid {label} numeric constant: {value}")

    try:
        payload = json.loads(
            source.decode("utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=reject_constant,
        )
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"invalid {label} JSON") from exc
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError(f"{label} must be a JSON object")
    return payload
