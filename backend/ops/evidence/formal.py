from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ops.evidence.core import (
    EvidenceAcceptancePolicy,
    canonical_hash,
    sha256_file,
)

_ALLOWED_SPLITS = {"dev", "validation", "test", "external_test"}
_FORMAL_CALIBRATION_MODES = frozenset({"metric_homography"})
_FORMAL_CALIBRATION_SOURCES = frozenset({"video_manual_preset"})
_ADMITTED_CALIBRATION_SOURCE = "utfpr_official_ipm_60px_per_m_lane_speed_admitted_v1"
_SCHEMA_VERSIONS = frozenset({1, 2})


@dataclass(frozen=True)
class FormalRunProtocol:
    schema_version: int
    protocol_id: str
    dataset_split: str
    configuration_hash: str
    association_hash: str | None
    statistical_protocol_hash: str | None
    parameters_frozen: bool
    test_access_authorized: bool
    acceptance_policy: EvidenceAcceptancePolicy
    metric_admission_contract_hash: str | None = None
    source_hash: str | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version not in _SCHEMA_VERSIONS:
            raise ValueError(f"unsupported formal protocol schema_version: {self.schema_version}")
        object.__setattr__(self, "protocol_id", _nonempty(self.protocol_id, "protocol_id"))
        split = _nonempty(self.dataset_split, "dataset_split")
        if split not in _ALLOWED_SPLITS:
            raise ValueError(f"unsupported dataset_split: {split}")
        object.__setattr__(self, "dataset_split", split)
        _require_sha256(self.configuration_hash, "configuration_hash")
        if self.association_hash is not None:
            _require_sha256(self.association_hash, "association_hash")
        if self.statistical_protocol_hash is not None:
            _require_sha256(
                self.statistical_protocol_hash,
                "statistical_protocol_hash",
            )
        if not isinstance(self.parameters_frozen, bool):
            raise ValueError("parameters_frozen must be a boolean")
        if not isinstance(self.test_access_authorized, bool):
            raise ValueError("test_access_authorized must be a boolean")
        if self.schema_version == 1:
            if self.metric_admission_contract_hash is not None:
                raise ValueError(
                    "formal protocol schema_version 1 must not set "
                    "metric_admission_contract_hash"
                )
        elif self.metric_admission_contract_hash is None:
            raise ValueError(
                "formal protocol schema_version 2 requires "
                "metric_admission_contract_hash"
            )
        else:
            _require_sha256(
                self.metric_admission_contract_hash,
                "metric_admission_contract_hash",
            )
        if self.source_hash is not None:
            _require_sha256(self.source_hash, "source_hash")

    @classmethod
    def from_yaml(cls, path: Path) -> FormalRunProtocol:
        try:
            source = path.read_bytes()
            payload = yaml.safe_load(source.decode("utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"invalid formal protocol YAML: {path}") from exc
        if not isinstance(payload, dict):
            raise ValueError("formal protocol must be a YAML object")
        schema_version = payload.get("schema_version")
        if type(schema_version) is not int or schema_version not in _SCHEMA_VERSIONS:
            raise ValueError(f"unsupported formal protocol schema_version: {schema_version}")
        required = {
            "schema_version",
            "protocol_id",
            "dataset_split",
            "configuration_hash",
            "association_hash",
            "statistical_protocol_hash",
            "parameters_frozen",
            "test_access_authorized",
            "acceptance_policy",
        }
        if schema_version == 2:
            required.add("metric_admission_contract_hash")
        missing = sorted(required - payload.keys())
        unexpected = sorted(payload.keys() - required)
        if missing:
            raise ValueError("formal protocol is missing: " + ", ".join(missing))
        if unexpected:
            raise ValueError("formal protocol has unexpected fields: " + ", ".join(unexpected))
        return cls(
            schema_version=payload["schema_version"],
            protocol_id=payload["protocol_id"],
            dataset_split=payload["dataset_split"],
            configuration_hash=payload["configuration_hash"],
            association_hash=_optional_text(payload["association_hash"]),
            statistical_protocol_hash=_optional_text(payload["statistical_protocol_hash"]),
            parameters_frozen=payload["parameters_frozen"],
            test_access_authorized=payload["test_access_authorized"],
            acceptance_policy=EvidenceAcceptancePolicy.from_manifest(payload["acceptance_policy"]),
            metric_admission_contract_hash=_optional_text(
                payload.get("metric_admission_contract_hash")
            ),
            source_hash=hashlib.sha256(source).hexdigest(),
        )

    def provenance_fields(self, path: Path) -> dict[str, Any]:
        policy_payload = self.acceptance_policy.to_manifest()
        protocol_hash = sha256_file(path)
        if self.source_hash is not None and protocol_hash != self.source_hash:
            raise ValueError("formal protocol file changed after loading")
        return {
            "formal": True,
            "formal_protocol_id": self.protocol_id,
            "formal_protocol_hash": protocol_hash,
            "dataset_split": self.dataset_split,
            "association_hash": self.association_hash,
            "statistical_protocol_hash": self.statistical_protocol_hash,
            "parameters_frozen": self.parameters_frozen,
            "test_access_authorized": self.test_access_authorized,
            "acceptance_policy_hash": canonical_hash(policy_payload),
            "metric_admission_contract_hash": self.metric_admission_contract_hash,
        }


def validate_formal_provenance(
    provenance: Mapping[str, object],
    protocol: FormalRunProtocol,
) -> list[str]:
    errors: list[str] = []
    if provenance.get("formal") is not True:
        errors.append("formal run requires formal=true")
    if provenance.get("git_dirty") is not False:
        errors.append("formal run requires git_dirty=false")
    for field_name in (
        "git_commit",
        "dependency_lock_hash",
        "model_name",
        "model_weights_hash",
        "configuration_hash",
        "observation_cache_hash",
        "command",
        "formal_protocol_hash",
    ):
        if not _has_value(provenance.get(field_name)):
            errors.append(f"formal run requires {field_name}")
    for field_name in (
        "dependency_lock_hash",
        "model_weights_hash",
        "configuration_hash",
        "observation_cache_hash",
        "formal_protocol_hash",
    ):
        value = provenance.get(field_name)
        if _has_value(value) and not _is_sha256(value):
            errors.append(f"formal run requires SHA256 {field_name}")

    dataset_hashes = provenance.get("dataset_file_hashes")
    if not isinstance(dataset_hashes, Mapping) or not dataset_hashes:
        errors.append("formal run requires non-empty dataset_file_hashes")
    elif any(not _is_sha256(value) for value in dataset_hashes.values()):
        errors.append("formal run requires SHA256 dataset_file_hashes")

    if provenance.get("dataset_split") != protocol.dataset_split:
        errors.append("formal dataset_split differs from frozen protocol")
    if provenance.get("formal_protocol_id") != protocol.protocol_id:
        errors.append("formal protocol_id differs from frozen protocol")
    if (
        protocol.source_hash is not None
        and provenance.get("formal_protocol_hash") != protocol.source_hash
    ):
        errors.append("formal protocol_hash differs from frozen protocol")
    if provenance.get("configuration_hash") != protocol.configuration_hash:
        errors.append("formal configuration_hash differs from frozen protocol")
    if provenance.get("association_hash") != protocol.association_hash:
        errors.append("formal association_hash differs from frozen protocol")
    if provenance.get("statistical_protocol_hash") != protocol.statistical_protocol_hash:
        errors.append("formal statistical_protocol_hash differs from frozen protocol")
    if (
        provenance.get("metric_admission_contract_hash")
        != protocol.metric_admission_contract_hash
    ):
        errors.append("formal metric admission contract differs from frozen protocol")
    if provenance.get("parameters_frozen") is not True or not protocol.parameters_frozen:
        errors.append("formal run requires frozen parameters")
    if provenance.get("acceptance_policy_hash") != canonical_hash(
        protocol.acceptance_policy.to_manifest()
    ):
        errors.append("formal acceptance policy differs from frozen protocol")
    if protocol.dataset_split == "test" and (
        provenance.get("test_access_authorized") is not True or not protocol.test_access_authorized
    ):
        errors.append("formal test split is not authorized")
    if protocol.dataset_split == "test" and protocol.association_hash is None:
        errors.append("formal test split requires association_hash")
    if protocol.dataset_split == "test" and protocol.statistical_protocol_hash is None:
        errors.append("formal test split requires statistical_protocol_hash")
    return errors


def validate_formal_preflight(
    repository_state: Mapping[str, object],
    protocol: FormalRunProtocol,
    *,
    configuration_hash: str,
) -> list[str]:
    errors: list[str] = []
    if repository_state.get("git_dirty") is not False:
        errors.append("formal run requires git_dirty=false")
    if not protocol.parameters_frozen:
        errors.append("formal run requires frozen parameters")
    if protocol.dataset_split == "test" and not protocol.test_access_authorized:
        errors.append("formal test split is not authorized")
    if protocol.dataset_split == "test" and protocol.association_hash is None:
        errors.append("formal test split requires association_hash")
    if protocol.dataset_split == "test" and protocol.statistical_protocol_hash is None:
        errors.append("formal test split requires statistical_protocol_hash")
    if configuration_hash != protocol.configuration_hash:
        errors.append("formal configuration_hash differs from frozen protocol")
    return errors


def validate_formal_observation_cache_manifest(
    manifest: Mapping[str, object],
    *,
    expected_metric_admission_contract_hash: str | None = None,
) -> list[str]:
    errors: list[str] = []
    if manifest.get("pilot_only") is not False:
        errors.append("formal observation cache requires pilot_only=false")
    for field_name in ("metric_speed_admitted", "calibration_trusted"):
        if manifest.get(field_name) is not True:
            errors.append(f"formal observation cache requires {field_name}=true")
    calibration_mode = manifest.get("calibration_mode")
    if not isinstance(calibration_mode, str) or not calibration_mode.strip():
        errors.append("formal observation cache requires non-empty calibration_mode")
    elif calibration_mode.strip().casefold() not in _FORMAL_CALIBRATION_MODES:
        errors.append("formal observation cache rejects untrusted calibration_mode")
    calibration_source = manifest.get("calibration_source")
    if not isinstance(calibration_source, str) or not calibration_source.strip():
        errors.append("formal observation cache requires non-empty calibration_source")
    else:
        normalized_source = calibration_source.strip().casefold()
        if normalized_source == _ADMITTED_CALIBRATION_SOURCE:
            actual_hash = manifest.get("metric_admission_contract_hash")
            if expected_metric_admission_contract_hash is None:
                errors.append("formal observation cache requires metric admission contract")
            elif actual_hash != expected_metric_admission_contract_hash:
                errors.append("formal observation cache metric admission contract mismatch")
        elif normalized_source not in _FORMAL_CALIBRATION_SOURCES:
            errors.append("formal observation cache rejects untrusted calibration_source")
        elif expected_metric_admission_contract_hash is not None:
            errors.append("formal observation cache requires admitted calibration source")
    return errors


def validate_formal_observation_cache_model_binding(
    manifest: Mapping[str, object],
    *,
    model_name: object,
    model_weights_hash: object,
) -> list[str]:
    errors: list[str] = []
    if manifest.get("model_hash") != model_weights_hash:
        errors.append("formal observation cache model_hash differs from run model_weights_hash")
    detector_config = manifest.get("detector_config")
    if not isinstance(detector_config, Mapping):
        errors.append("formal observation cache requires detector_config mapping")
    elif detector_config.get("model_name") != model_name:
        errors.append("formal observation cache detector model_name differs from run model_name")
    return errors


def requires_final_acceptance(protocol: FormalRunProtocol) -> bool:
    return protocol.dataset_split in {"test", "external_test"}


def finalize_evidence_run(
    run_dir: Path,
    *,
    verification_errors: Sequence[str] = (),
) -> dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    temporary = run_dir / ".manifest.json.part"
    if run_dir.is_symlink():
        raise ValueError("formal run directory must not be a symlink")
    if manifest_path.is_symlink():
        raise ValueError("manifest.json must not be a symlink")
    if temporary.is_symlink() or temporary.exists():
        raise ValueError(f"temporary manifest already exists: {temporary}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeError) as exc:
        raise ValueError("cannot finalize invalid manifest.json") from exc
    if not isinstance(manifest, dict):
        raise ValueError("cannot finalize non-object manifest.json")
    if manifest.get("formal") is not True:
        raise ValueError("cannot finalize a non-formal evidence run")

    output_hashes: dict[str, str] = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"formal run output must not be a symlink: {path}")
        if path == manifest_path:
            continue
        if not path.is_file():
            continue
        output_hashes[path.relative_to(run_dir).as_posix()] = sha256_file(path)
    manifest["output_file_hashes"] = output_hashes
    manifest["formal_finalized"] = True
    manifest["formal_status"] = "invalid" if verification_errors else "verified"
    manifest["formal_verification_errors"] = list(verification_errors)
    manifest["finalized_at"] = datetime.now(UTC).isoformat()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(temporary, flags, 0o600)
    except FileExistsError as exc:
        raise ValueError(f"temporary manifest already exists: {temporary}") from exc
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        os.replace(temporary, manifest_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return manifest


def _nonempty(value: object, field_name: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must not be empty")
    return text


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    return _nonempty(value, "formal protocol hash")


def _has_value(value: object) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdef" for character in value.lower())


def _require_sha256(value: object, field_name: str) -> None:
    if not _is_sha256(value):
        raise ValueError(f"{field_name} must be a SHA256 hex digest")
