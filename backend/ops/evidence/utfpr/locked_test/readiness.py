from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from ops.evidence.core import canonical_hash
from ops.evidence.fetch_drive_asset import DriveAsset, verify_drive_asset_metadata
from ops.evidence.frozen_run_index import _read_regular_file_without_symlinks
from ops.evidence.utfpr.locked_test.contracts import (
    LockedTestReadinessProtocol,
    LockedTestReadinessReceipt,
)

_INTERVAL_RESULT_FILES = frozenset(
    {
        "block_metrics.json",
        "comparison.json",
        "interval_calibration.json",
        "match_results.jsonl",
        "metrics.json",
        "predictions.jsonl",
        "stratified_metrics.json",
        "structure_queue.json",
    }
)
_PARSED_INTERVAL_RESULT_FILES = frozenset(
    {"comparison.json", "interval_calibration.json", "structure_queue.json"}
)
_GEOMETRY_PARTITIONS = {
    "Set02": ("Set02a", "Set02b"),
    "Set04": ("Set04",),
    "Set05": ("Set05",),
}


def verify_locked_geometry_metadata(
    manifest_path: Path,
    *,
    metadata_verifier: Callable[..., DriveAsset] = verify_drive_asset_metadata,
) -> dict[str, dict[str, str]]:
    bindings: dict[str, dict[str, str]] = {}
    for set_id, partitions in _GEOMETRY_PARTITIONS.items():
        bindings[set_id] = {}
        for partition in partitions:
            dataset_id = f"utfpr_official_{partition.lower()}_geometry"
            assets: dict[str, object] = {}
            for suffix, role in (
                ("lanes.xml", "official_lane_geometry"),
                ("matrix.txt", "official_ipm_matrix"),
            ):
                asset_id = f"{partition}_{suffix}"
                asset = metadata_verifier(
                    config_path=manifest_path,
                    dataset_id=dataset_id,
                    asset_id=asset_id,
                )
                if asset.asset_id != asset_id:
                    raise ValueError(f"{asset_id} metadata verifier returned a different asset")
                if asset.role != role or asset.split != "geometry_audit":
                    raise ValueError(f"{asset_id} is not an official geometry audit asset")
                if asset.local_path != f"utfpr/{partition}/{suffix}":
                    raise ValueError(f"{asset_id} geometry path differs from canonical mapping")
                if asset.sha256 is None:
                    raise ValueError(f"{asset_id} requires a frozen SHA256")
                assets[asset_id] = {
                    "file_id": asset.file_id,
                    "remote_name": asset.remote_name,
                    "local_path": asset.local_path,
                    "size_bytes": asset.size_bytes,
                    "drive_md5": asset.drive_md5,
                    "sha256": asset.sha256,
                    "role": asset.role,
                    "split": asset.split,
                }
            bindings[set_id][partition] = canonical_hash(
                {"dataset_id": dataset_id, "assets": assets}
            )
    return bindings


@dataclass(frozen=True)
class VerifiedIntervalValidationEvidence:
    manifest_sha256: str
    result_contract_hash: str
    interval_calibration_sha256: str
    interval_calibration_input_hash: str
    sample_count: int


def evaluate_locked_test_readiness(
    *,
    protocol_path: Path,
    protocol_source_hash: str,
    receipt_path: Path,
    receipt_source_hash: str,
    candidate_config_path: Path,
    result_dir: Path,
    marker_path: Path,
    association_rules_path: Path,
    statistical_protocol_path: Path,
    geometry_manifest_path: Path,
    repository_state: Mapping[str, object],
    metadata_verifier: Callable[..., DriveAsset] = verify_drive_asset_metadata,
) -> dict[str, object]:
    protocol = LockedTestReadinessProtocol.from_yaml(
        protocol_path,
        expected_source_hash=protocol_source_hash,
    )
    receipt = LockedTestReadinessReceipt.from_yaml(
        receipt_path,
        expected_source_hash=receipt_source_hash,
    )
    candidate_hash = _file_sha256(
        _regular_file(candidate_config_path, "locked interval candidate config")
    )
    if candidate_hash != protocol.evaluation["candidate_config_sha256"]:
        raise ValueError("locked interval candidate config hash mismatch")
    association_rules_hash = _file_sha256(
        _regular_file(association_rules_path, "locked association rules")
    )
    if association_rules_hash != protocol.association_rules_sha256:
        raise ValueError("locked association rules hash mismatch")
    statistical_protocol_hash = _file_sha256(
        _regular_file(statistical_protocol_path, "locked statistical protocol")
    )
    if statistical_protocol_hash != protocol.statistical_protocol_sha256:
        raise ValueError("locked statistical protocol hash mismatch")
    geometry_manifest = _regular_file(
        geometry_manifest_path,
        "locked geometry manifest",
    )
    geometry_manifest_hash = _file_sha256(geometry_manifest)
    if geometry_manifest_hash != protocol.geometry_manifest_sha256:
        raise ValueError("locked geometry manifest hash mismatch")
    evidence = verify_interval_validation_evidence(protocol, result_dir, marker_path)
    geometry_bindings = verify_locked_geometry_metadata(
        geometry_manifest,
        metadata_verifier=metadata_verifier,
    )
    expected_bindings = {
        set_id: dict(partitions) for set_id, partitions in protocol.geometry_bindings.items()
    }
    if geometry_bindings != expected_bindings:
        raise ValueError("remote geometry metadata differs from locked bindings")
    geometry_hash = canonical_hash(geometry_bindings)
    state = {
        **dict(repository_state),
        "test_data_accessed": False,
        "remote_geometry_verified": True,
        "geometry_hash": geometry_hash,
    }
    errors = validate_locked_test_readiness(protocol, receipt, state)
    if errors:
        raise ValueError("\n".join(errors))
    if _file_sha256(candidate_config_path) != candidate_hash:
        raise ValueError("locked interval candidate config changed during readiness")
    if _file_sha256(association_rules_path) != association_rules_hash:
        raise ValueError("locked association rules changed during readiness")
    if _file_sha256(statistical_protocol_path) != statistical_protocol_hash:
        raise ValueError("locked statistical protocol changed during readiness")
    if _file_sha256(geometry_manifest) != geometry_manifest_hash:
        raise ValueError("locked geometry manifest changed during readiness")
    terminal_evidence = verify_interval_validation_evidence(
        protocol,
        result_dir,
        marker_path,
    )
    if terminal_evidence != evidence:
        raise ValueError("interval validation evidence changed during readiness")
    try:
        LockedTestReadinessProtocol.from_yaml(
            protocol.source_path,
            expected_source_hash=protocol.source_hash,
        )
    except ValueError as exc:
        raise ValueError("protocol source changed during readiness") from exc
    try:
        LockedTestReadinessReceipt.from_yaml(
            receipt.source_path,
            expected_source_hash=receipt.source_hash,
        )
    except ValueError as exc:
        raise ValueError("receipt source changed during readiness") from exc
    return {
        "ready_for_first_access": True,
        "test_data_accessed": False,
        "protocol_id": protocol.protocol_id,
        "protocol_contract_sha256": protocol.contract_sha256,
        "protocol_source_hash": protocol.source_hash,
        "receipt_source_hash": receipt.source_hash,
        "pre_access_freeze_sha256": receipt.pre_access_freeze_sha256,
        "primary_method": protocol.primary_method,
        "comparators": list(protocol.comparators),
        "geometry_hash": geometry_hash,
        "geometry_manifest_sha256": geometry_manifest_hash,
        "set03_validation_manifest_sha256": evidence.manifest_sha256,
        "set03_result_contract_hash": evidence.result_contract_hash,
        "interval_calibration_sha256": evidence.interval_calibration_sha256,
        "interval_calibration_input_hash": evidence.interval_calibration_input_hash,
    }


def verify_interval_validation_evidence(
    protocol: LockedTestReadinessProtocol,
    result_dir: Path,
    marker_path: Path,
) -> VerifiedIntervalValidationEvidence:
    if not isinstance(protocol, LockedTestReadinessProtocol):
        raise TypeError("protocol must be LockedTestReadinessProtocol")
    result = _regular_directory(result_dir, "interval validation result")
    marker_file = _regular_file(marker_path, "interval validation attempt marker")
    _, _, manifest_sha256, manifest = _read_evidence_file(
        result / "manifest.json",
        "interval validation manifest",
        parse_json=True,
    )
    assert manifest is not None
    expected_manifest_hash = _sha256(
        protocol.evaluation["set03_validation_manifest_sha256"],
        "set03_validation_manifest_sha256",
    )
    if manifest_sha256 != expected_manifest_hash:
        raise ValueError("interval validation manifest differs from the frozen evaluation plan")
    _, _, _, marker = _read_evidence_file(
        marker_file,
        "interval validation attempt marker",
        parse_json=True,
    )
    assert marker is not None
    if marker.get("status") != "completed":
        raise ValueError("interval validation attempt marker is not completed")
    if marker.get("manifest_sha256") != manifest_sha256:
        raise ValueError("interval validation attempt marker manifest hash mismatch")
    if marker.get("run_id") != manifest.get("run_id"):
        raise ValueError("interval validation attempt marker run_id mismatch")
    expected_candidate_hash = _sha256(
        protocol.evaluation["candidate_config_sha256"],
        "candidate_config_sha256",
    )
    if (
        manifest.get("candidate_config_sha256") != expected_candidate_hash
        or marker.get("candidate_config_hash") != expected_candidate_hash
    ):
        raise ValueError("interval validation candidate config hash mismatch")
    output_hashes = _sha256_mapping(
        manifest.get("output_file_hashes"),
        "interval validation output_file_hashes",
    )
    if frozenset(output_hashes) != _INTERVAL_RESULT_FILES:
        raise ValueError("interval validation output file set mismatch")
    output_snapshots: dict[
        str,
        tuple[bytes, str, Mapping[str, object] | None],
    ] = {}
    for name, expected_hash in output_hashes.items():
        _, source, actual_hash, mapping = _read_evidence_file(
            result / name,
            f"interval validation {name}",
            parse_json=name in _PARSED_INTERVAL_RESULT_FILES,
        )
        if actual_hash != expected_hash:
            raise ValueError(f"interval validation output hash mismatch: {name}")
        output_snapshots[name] = (source, actual_hash, mapping)
    structure_queue = output_snapshots["structure_queue.json"][2]
    assert structure_queue is not None
    structure_queue_hash = canonical_hash(structure_queue)
    if manifest.get("structure_queue_hash") != structure_queue_hash:
        raise ValueError("interval validation structure queue hash mismatch")
    result_contract_hash = canonical_hash(
        {
            "run_id": manifest.get("run_id"),
            "candidate_config_sha256": manifest.get("candidate_config_sha256"),
            "measurement_ids_hash": structure_queue.get("measurement_ids_hash"),
            "structure_queue_hash": structure_queue_hash,
            "output_file_hashes": output_hashes,
        }
    )
    expected_result_contract = _sha256(
        protocol.evaluation["set03_result_contract_hash"],
        "set03_result_contract_hash",
    )
    if (
        manifest.get("result_contract_hash") != result_contract_hash
        or result_contract_hash != expected_result_contract
    ):
        raise ValueError("interval validation result contract hash mismatch")
    _, calibration_sha256, calibration = output_snapshots["interval_calibration.json"]
    assert calibration is not None
    expected_calibration_hash = _sha256(
        protocol.evaluation["interval_calibration_sha256"],
        "interval_calibration_sha256",
    )
    if calibration_sha256 != expected_calibration_hash:
        raise ValueError("interval calibration artifact hash mismatch")
    calibration_input_hash = _sha256(
        calibration.get("calibration_input_hash"),
        "calibration_input_hash",
    )
    if calibration_input_hash != protocol.evaluation["interval_calibration_input_hash"]:
        raise ValueError("interval calibration input hash mismatch")
    sample_count = calibration.get("sample_count")
    if type(sample_count) is not int or sample_count <= 0:
        raise ValueError("interval calibration sample_count must be a positive integer")
    if sample_count != protocol.evaluation["interval_calibration_sample_count"]:
        raise ValueError("interval calibration sample_count mismatch")
    if (
        calibration.get("profile") != "interval_ols"
        or calibration.get("same_split_calibration") is not True
        or calibration.get("diagnostic_only") is not True
        or calibration.get("for_locked_test_application") is not True
    ):
        raise ValueError("interval calibration disclosure mismatch")
    comparison = output_snapshots["comparison.json"][2]
    assert comparison is not None
    if comparison.get("advanced") is not True:
        raise ValueError("interval candidate was not advanced")
    return VerifiedIntervalValidationEvidence(
        manifest_sha256=manifest_sha256,
        result_contract_hash=result_contract_hash,
        interval_calibration_sha256=calibration_sha256,
        interval_calibration_input_hash=calibration_input_hash,
        sample_count=sample_count,
    )


def validate_locked_test_readiness(
    protocol: LockedTestReadinessProtocol,
    receipt: LockedTestReadinessReceipt,
    state: Mapping[str, object],
) -> list[str]:
    if not isinstance(protocol, LockedTestReadinessProtocol):
        raise TypeError("protocol must be LockedTestReadinessProtocol")
    if not isinstance(receipt, LockedTestReadinessReceipt):
        raise TypeError("receipt must be LockedTestReadinessReceipt")
    if not isinstance(state, Mapping):
        raise TypeError("state must be a mapping")
    errors: list[str] = []
    try:
        LockedTestReadinessProtocol.from_yaml(
            protocol.source_path,
            expected_source_hash=protocol.source_hash,
        )
    except ValueError:
        errors.append("locked-test readiness protocol source changed after loading")
    try:
        LockedTestReadinessReceipt.from_yaml(
            receipt.source_path,
            expected_source_hash=receipt.source_hash,
        )
    except ValueError:
        errors.append("locked-test readiness receipt source changed after loading")
    freeze = receipt.pre_access_freeze
    expected_geometry_hash = canonical_hash(
        {set_id: dict(partitions) for set_id, partitions in protocol.geometry_bindings.items()}
    )
    for label, expected, actual in (
        (
            "protocol contract hash",
            protocol.contract_sha256,
            freeze.protocol_contract_sha256,
        ),
        (
            "evaluation plan hash",
            protocol.evaluation_plan_hash,
            freeze.evaluation_plan_hash,
        ),
        (
            "association rules hash",
            protocol.association_rules_sha256,
            freeze.association_rules_sha256,
        ),
        (
            "statistical protocol hash",
            protocol.statistical_protocol_sha256,
            freeze.statistical_protocol_sha256,
        ),
        ("geometry hash", expected_geometry_hash, freeze.geometry_hash),
    ):
        if actual != expected:
            errors.append(f"locked-test readiness {label} mismatch")
    if state.get("git_dirty") is not False:
        errors.append("locked-test readiness requires git_dirty=false")
    if state.get("test_data_accessed") is not False:
        errors.append("locked-test readiness requires test_data_accessed=false")
    if state.get("remote_geometry_verified") is not True:
        errors.append("locked-test readiness requires verified remote geometry metadata")
    for field_name in (
        "git_commit",
        "dependency_lock_hash",
        "model_weights_hash",
        "geometry_hash",
    ):
        if state.get(field_name) != getattr(freeze, field_name):
            errors.append(f"locked-test readiness {field_name} mismatch")
    return errors


def _regular_directory(path: Path, label: str) -> Path:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_dir():
        raise ValueError(f"{label} must be a regular directory")
    return candidate.resolve()


def _regular_file(path: Path, label: str) -> Path:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"{label} must be a regular file")
    return candidate


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_evidence_file(
    path: Path,
    label: str,
    *,
    parse_json: bool = False,
) -> tuple[Path, bytes, str, Mapping[str, object] | None]:
    source_path, source = _read_regular_file_without_symlinks(path)
    mapping = _json_mapping(source, label) if parse_json else None
    return source_path, source, hashlib.sha256(source).hexdigest(), mapping


def _json_mapping(source: bytes, label: str) -> Mapping[str, object]:
    try:
        value = json.loads(source)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"{label} must contain valid JSON") from exc
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must contain a JSON object with string keys")
    return value


def _sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256 digest")
    return value


def _sha256_mapping(value: object, label: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with string keys")
    return {key: _sha256(digest, f"{label}.{key}") for key, digest in value.items()}
