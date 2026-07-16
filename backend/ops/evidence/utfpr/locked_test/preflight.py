from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ops.evidence.core import repository_provenance
from ops.evidence.utfpr.interval_validation.preflight import (
    load_interval_validation_config,
)
from ops.evidence.utfpr.locked_test.execution_contract import (
    LockedIntervalExecutionContract,
)
from ops.evidence.utfpr.locked_test.inputs import (
    LockedAlgorithmInputs,
    load_locked_algorithm_inputs,
)
from ops.evidence.utfpr.locked_test.readiness import (
    evaluate_locked_test_readiness,
)

_READINESS_PROTOCOL = Path("data/tests/utfpr_locked_interval_readiness_v2.yaml")
_ASSOCIATION_RULES = Path("data/tests/utfpr_locked_interval_association_v1.yaml")
_STATISTICAL_PROTOCOL = Path("data/tests/utfpr_locked_interval_statistics_v1.yaml")
_GEOMETRY_MANIFEST = Path("data/tests/utfpr_public_assets.yaml")


@dataclass(frozen=True)
class LockedPreflight:
    contract: LockedIntervalExecutionContract
    inputs: LockedAlgorithmInputs
    provenance: Mapping[str, object]
    readiness: Mapping[str, object]
    output_path: Path
    marker_path: Path
    staging_path: Path


def strict_preflight(
    contract_path: Path,
    *,
    expected_source_hash: str,
    repo_root: Path,
    model_path: Path,
    provenance_loader: Callable[..., Mapping[str, object]] = repository_provenance,
    candidate_loader: Callable[..., object] = load_interval_validation_config,
    readiness_evaluator: Callable[..., Mapping[str, object]] = evaluate_locked_test_readiness,
    input_loader: Callable[..., LockedAlgorithmInputs] = load_locked_algorithm_inputs,
) -> LockedPreflight:
    root = Path(repo_root).resolve()
    contract = LockedIntervalExecutionContract.from_yaml(
        Path(contract_path),
        expected_source_hash=expected_source_hash,
    )
    output_path = _resolve(root, contract.output_path)
    marker_path = output_path.with_name(output_path.name + ".attempt.json")
    staging_path = output_path.with_name(output_path.name + ".staging")
    _reject_existing(output_path, "formal output")
    _reject_existing(marker_path, "formal attempt marker")
    _reject_existing(staging_path, "formal staging directory")

    provenance = dict(
        provenance_loader(
            root,
            config={},
            model_path=Path(model_path),
        )
    )
    _validate_provenance(contract, provenance)

    candidate_path = _resolve(root, contract.candidate_config_path)
    candidate = candidate_loader(candidate_path, root)
    candidate_hash = getattr(candidate, "config_sha256", None)
    if candidate_hash != contract.candidate_config_sha256:
        raise ValueError("locked candidate config hash differs from execution contract")
    candidate_result_dir = _resolve(root, _path_attr(candidate, "output_path"))
    candidate_marker = _resolve(root, _path_attr(candidate, "attempt_marker_path"))

    receipt_path = _resolve(root, contract.pre_access_receipt_path)
    readiness = dict(
        readiness_evaluator(
            protocol_path=root / _READINESS_PROTOCOL,
            protocol_source_hash=contract.readiness_protocol_source_sha256,
            receipt_path=receipt_path,
            receipt_source_hash=_sha256_file(receipt_path),
            candidate_config_path=candidate_path,
            result_dir=candidate_result_dir,
            marker_path=candidate_marker,
            association_rules_path=root / _ASSOCIATION_RULES,
            statistical_protocol_path=root / _STATISTICAL_PROTOCOL,
            geometry_manifest_path=root / _GEOMETRY_MANIFEST,
            repository_state=provenance,
        )
    )
    _validate_readiness(readiness)
    _compare_readiness_report(
        _resolve(root, contract.pre_access_readiness_report_path),
        readiness,
    )

    inputs = input_loader(contract, repo_root=root)
    _validate_input_hashes(contract, inputs, readiness)

    terminal_contract = LockedIntervalExecutionContract.from_yaml(
        Path(contract_path),
        expected_source_hash=expected_source_hash,
    )
    _same_contract_snapshot(contract, terminal_contract)
    terminal_provenance = dict(
        provenance_loader(
            root,
            config={},
            model_path=Path(model_path),
        )
    )
    _same_provenance_snapshot(provenance, terminal_provenance)
    terminal_inputs = input_loader(terminal_contract, repo_root=root)
    _same_input_snapshot(inputs, terminal_inputs)

    return LockedPreflight(
        contract=contract,
        inputs=inputs,
        provenance=_deep_frozen_mapping(provenance),
        readiness=_deep_frozen_mapping(readiness),
        output_path=output_path,
        marker_path=marker_path,
        staging_path=staging_path,
    )


def _resolve(root: Path, path: Path) -> Path:
    value = Path(path)
    if value.is_absolute():
        return value
    return root / value


def _reject_existing(path: Path, label: str) -> None:
    if path.exists() or path.is_symlink():
        raise ValueError(f"{label} already exists: {path}")


def _path_attr(value: object, name: str) -> Path:
    path = getattr(value, name, None)
    if not isinstance(path, Path):
        raise ValueError(f"candidate config has no valid {name}")
    return path


def _validate_provenance(
    contract: LockedIntervalExecutionContract,
    provenance: Mapping[str, object],
) -> None:
    if provenance.get("git_dirty") is not False:
        raise ValueError("formal preflight requires git_dirty=false")
    if provenance.get("model_name") != contract.model_name:
        raise ValueError("formal preflight model name differs from execution contract")
    if provenance.get("model_weights_hash") != contract.model_sha256:
        raise ValueError("formal preflight model hash differs from execution contract")
    lock_hash = provenance.get("dependency_lock_hash")
    if not isinstance(lock_hash, str) or len(lock_hash) != 64:
        raise ValueError("formal preflight requires a dependency lock hash")


def _validate_readiness(readiness: Mapping[str, object]) -> None:
    if readiness.get("ready_for_first_access") is not True:
        raise ValueError("formal preflight readiness is not ready_for_first_access")
    if readiness.get("test_data_accessed") is not False:
        raise ValueError("formal preflight requires test_data_accessed=false")


def _compare_readiness_report(path: Path, readiness: Mapping[str, object]) -> None:
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid pre-access readiness report") from exc
    if stored != dict(readiness):
        raise ValueError("pre-access readiness report differs from recomputed readiness")


def _validate_input_hashes(
    contract: LockedIntervalExecutionContract,
    inputs: LockedAlgorithmInputs,
    readiness: Mapping[str, object],
) -> None:
    if inputs.candidate_config_sha256 != contract.candidate_config_sha256:
        raise ValueError("algorithm input candidate config hash mismatch")
    if inputs.candidate_metrics_sha256 != contract.set01_candidate_metrics_sha256:
        raise ValueError("algorithm input candidate metrics hash mismatch")
    if inputs.interval_calibration_sha256 != contract.set03_interval_calibration_sha256:
        raise ValueError("algorithm input interval calibration hash mismatch")
    readiness_calibration_hash = readiness.get("interval_calibration_sha256")
    if (
        readiness_calibration_hash != contract.set03_interval_calibration_sha256
        or readiness_calibration_hash != inputs.interval_calibration_sha256
    ):
        raise ValueError("readiness interval calibration hash mismatch")
    expected_input_hash = readiness.get("interval_calibration_input_hash")
    if inputs.interval_calibration_input_hash != expected_input_hash:
        raise ValueError("algorithm input interval calibration provenance mismatch")


def _same_contract_snapshot(
    first: LockedIntervalExecutionContract,
    second: LockedIntervalExecutionContract,
) -> None:
    if first != second or first.contract_sha256 != second.contract_sha256:
        raise ValueError("locked execution contract changed during preflight")
    if first.source_hash != second.source_hash or first.source_path != second.source_path:
        raise ValueError("locked execution contract source changed during preflight")


def _same_provenance_snapshot(
    first: Mapping[str, object],
    second: Mapping[str, object],
) -> None:
    fields = ("git_commit", "git_dirty", "dependency_lock_hash", "model_weights_hash")
    if any(first.get(field) != second.get(field) for field in fields):
        raise ValueError("repository provenance changed during preflight")


def _same_input_snapshot(first: LockedAlgorithmInputs, second: LockedAlgorithmInputs) -> None:
    fields = (
        "candidate_config_sha256",
        "candidate_metrics_sha256",
        "interval_calibration_sha256",
        "interval_calibration_input_hash",
    )
    if any(getattr(first, field) != getattr(second, field) for field in fields):
        raise ValueError("locked algorithm inputs changed during preflight")


def _sha256_file(path: Path) -> str:
    try:
        source = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read pre-access receipt: {path}") from exc
    return hashlib.sha256(source).hexdigest()


def _deep_freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _deep_freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_deep_freeze(item) for item in value)
    return value


def _deep_frozen_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    frozen = _deep_freeze(value)
    if not isinstance(frozen, Mapping):  # pragma: no cover - construction invariant
        raise TypeError("deep-frozen value is not a mapping")
    return frozen
