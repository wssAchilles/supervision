from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ops.evidence.core import _read_regular_file_bytes, canonical_hash
from ops.evidence.utfpr.trial_core import UTFPRTrialSourceHashes
from ops.evidence.utfpr.tuning_run.artifact_io import (
    load_json_mapping,
    require_sha256,
    sha256_field,
)
from ops.evidence.utfpr.tuning_run.contracts import Set01TuningRunConfig
from ops.evidence.utfpr.tuning_run.evaluation import (
    selected_calibration_id,
    selected_structure_id,
)
from ops.evidence.utfpr.tuning_run.point_calibration import POINT_CALIBRATION_PATH

_SCHEMA_VERSION = 1
_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "set_id",
        "split",
        "run_kind",
        "run_config_sha256",
        "tuning_protocol_file_sha256",
        "source_hashes",
        "candidate_space_hash",
        "calibration_space_hash",
        "tuning_protocol_hash",
        "candidate_artifact_hashes",
        "ledger_sha256",
        "ledger_hash",
        "selected_candidate_id",
        "selected_calibration_id",
        "point_calibration_path",
        "point_calibration_sha256",
        "point_calibration_hash",
        "provenance",
        "artifact_hash",
    }
)


def build_tuning_manifest(
    *,
    run_config: Set01TuningRunConfig,
    source_hashes: UTFPRTrialSourceHashes,
    ledger: Mapping[str, object],
    ledger_sha256: str,
    ledger_hash: str,
    point_calibration_sha256: str,
    point_calibration_hash: str,
    provenance: Mapping[str, object],
) -> dict[str, object]:
    for value, label in (
        (ledger_sha256, "ledger_sha256"),
        (ledger_hash, "ledger_hash"),
        (point_calibration_sha256, "point_calibration_sha256"),
        (point_calibration_hash, "point_calibration_hash"),
    ):
        require_sha256(value, label)
    manifest_without_hash: dict[str, object] = {
        "schema_version": _SCHEMA_VERSION,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "run_kind": "set01_nested_tuning",
        "run_config_sha256": run_config.config_sha256,
        "tuning_protocol_file_sha256": run_config.protocol_sha256,
        "source_hashes": source_hashes.to_mapping(),
        "candidate_space_hash": ledger["candidate_space_hash"],
        "calibration_space_hash": ledger["calibration_space_hash"],
        "tuning_protocol_hash": ledger["tuning_protocol_hash"],
        "candidate_artifact_hashes": tuning_candidate_artifact_hashes(ledger),
        "ledger_sha256": ledger_sha256,
        "ledger_hash": ledger_hash,
        "selected_candidate_id": selected_structure_id(ledger),
        "selected_calibration_id": selected_calibration_id(ledger),
        "point_calibration_path": POINT_CALIBRATION_PATH,
        "point_calibration_sha256": point_calibration_sha256,
        "point_calibration_hash": point_calibration_hash,
        "provenance": dict(provenance),
    }
    return {
        **manifest_without_hash,
        "artifact_hash": canonical_hash(manifest_without_hash),
    }


def load_tuning_manifest(path: Path) -> dict[str, object]:
    source = _read_regular_file_bytes(path, "Set01 tuning manifest")
    manifest = load_json_mapping(source, "Set01 tuning manifest")
    if set(manifest) != _MANIFEST_FIELDS:
        raise ValueError("Set01 tuning manifest fields differ from schema version 1")
    artifact_hash = sha256_field(manifest, "artifact_hash", "Set01 tuning manifest")
    without_hash = dict(manifest)
    without_hash.pop("artifact_hash")
    if canonical_hash(without_hash) != artifact_hash:
        raise ValueError("Set01 tuning manifest artifact hash drift")
    if manifest.get("point_calibration_path") != POINT_CALIBRATION_PATH:
        raise ValueError("Set01 tuning manifest point calibration path drift")
    return manifest


def tuning_candidate_artifact_hashes(payload: Mapping[str, object]) -> dict[str, str]:
    raw = payload.get("candidate_artifact_hashes")
    if not isinstance(raw, Mapping):
        raise ValueError("ledger candidate artifact hashes are invalid")
    result: dict[str, str] = {}
    for candidate_id, artifact_hash in raw.items():
        if not isinstance(candidate_id, str) or not isinstance(artifact_hash, str):
            raise ValueError("ledger candidate artifact hashes are invalid")
        result[candidate_id] = artifact_hash
    return dict(sorted(result.items()))
