from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType

import yaml

from ops.evidence.core import canonical_hash
from ops.evidence.frozen_run_index import _read_regular_file_without_symlinks
from ops.evidence.locked_test_protocol import _UniqueKeyLoader

_TOP_LEVEL_FIELDS = frozenset({"locked_test_readiness", "contract_sha256"})
_RECEIPT_FIELDS = frozenset({"schema_version", "pre_access_freeze", "pre_access_freeze_sha256"})
_FREEZE_FIELDS = frozenset(
    {
        "protocol_contract_sha256",
        "evaluation_plan_hash",
        "association_rules_sha256",
        "statistical_protocol_sha256",
        "git_commit",
        "dependency_lock_hash",
        "model_weights_hash",
        "geometry_hash",
    }
)
_CONTRACT_FIELDS = frozenset(
    {
        "schema_version",
        "protocol_id",
        "dataset_id",
        "access_state",
        "evaluation",
        "association_rules_sha256",
        "statistical_protocol_sha256",
        "geometry",
        "acceptance",
    }
)
_EVALUATION_FIELDS = frozenset(
    {
        "primary_method",
        "comparators",
        "selection",
        "candidate_config_sha256",
        "set01_calibration_artifact_hash",
        "set03_validation_manifest_sha256",
        "set03_result_contract_hash",
        "interval_calibration_sha256",
        "interval_calibration_input_hash",
        "interval_calibration_sample_count",
        "interval_calibration_disclosure",
        "historical_baseline_manifest_sha256",
    }
)
_SELECTION_FIELDS = frozenset(
    {"classification", "nomination_split", "promotion_split", "validation_claim"}
)
_GEOMETRY_FIELDS = frozenset({"manifest_sha256", "bindings"})
_ACCEPTANCE_FIELDS = frozenset({"minimum_matched_per_set", "minimum_total_matched"})
_PARTITIONS = {
    "Set02": ("Set02a", "Set02b"),
    "Set04": ("Set04",),
    "Set05": ("Set05",),
}
_SELECTION = {
    "classification": "post_hoc",
    "nomination_split": "Set01",
    "promotion_split": "Set03",
    "validation_claim": "controlled_validation_not_independent",
}


@dataclass(frozen=True)
class PreAccessAlgorithmFreeze:
    protocol_contract_sha256: str
    evaluation_plan_hash: str
    association_rules_sha256: str
    statistical_protocol_sha256: str
    git_commit: str
    dependency_lock_hash: str
    model_weights_hash: str
    geometry_hash: str

    def __post_init__(self) -> None:
        for field_name in _FREEZE_FIELDS - {"git_commit"}:
            _sha256(getattr(self, field_name), field_name)
        _git_commit(self.git_commit)


@dataclass(frozen=True)
class LockedTestReadinessReceipt:
    schema_version: int
    pre_access_freeze: PreAccessAlgorithmFreeze
    pre_access_freeze_sha256: str
    source_path: Path = field(compare=False, repr=False)
    source_hash: str = field(compare=False, repr=False)

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        *,
        expected_source_hash: str | None = None,
    ) -> LockedTestReadinessReceipt:
        if expected_source_hash is not None:
            _sha256(expected_source_hash, "expected_source_hash")
        try:
            source_path, source = _read_regular_file_without_symlinks(path)
        except OSError as exc:
            raise ValueError(f"invalid pre-access freeze receipt YAML: {path}") from exc
        source_hash = hashlib.sha256(source).hexdigest()
        if expected_source_hash is not None and source_hash != expected_source_hash:
            raise ValueError("pre-access freeze receipt source hash mismatch")
        try:
            payload = _mapping(
                yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
                "pre-access freeze receipt",
            )
        except (UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"invalid pre-access freeze receipt YAML: {path}") from exc
        _exact_fields(payload, _RECEIPT_FIELDS, "pre-access freeze receipt")
        schema_version = _positive_integer(payload["schema_version"], "schema_version")
        if schema_version != 2:
            raise ValueError("pre-access freeze receipt schema_version must be 2")
        freeze_payload = _mapping(payload["pre_access_freeze"], "pre_access_freeze")
        _exact_fields(freeze_payload, _FREEZE_FIELDS, "pre_access_freeze")
        freeze = PreAccessAlgorithmFreeze(
            protocol_contract_sha256=_sha256(
                freeze_payload["protocol_contract_sha256"],
                "protocol_contract_sha256",
            ),
            evaluation_plan_hash=_sha256(
                freeze_payload["evaluation_plan_hash"],
                "evaluation_plan_hash",
            ),
            association_rules_sha256=_sha256(
                freeze_payload["association_rules_sha256"],
                "association_rules_sha256",
            ),
            statistical_protocol_sha256=_sha256(
                freeze_payload["statistical_protocol_sha256"],
                "statistical_protocol_sha256",
            ),
            git_commit=_git_commit(freeze_payload["git_commit"]),
            dependency_lock_hash=_sha256(
                freeze_payload["dependency_lock_hash"],
                "dependency_lock_hash",
            ),
            model_weights_hash=_sha256(
                freeze_payload["model_weights_hash"],
                "model_weights_hash",
            ),
            geometry_hash=_sha256(freeze_payload["geometry_hash"], "geometry_hash"),
        )
        freeze_hash = _sha256(
            payload["pre_access_freeze_sha256"],
            "pre_access_freeze_sha256",
        )
        if freeze_hash != canonical_hash(asdict(freeze)):
            raise ValueError("pre_access_freeze_sha256 mismatch")
        return cls(
            schema_version=schema_version,
            pre_access_freeze=freeze,
            pre_access_freeze_sha256=freeze_hash,
            source_path=source_path,
            source_hash=source_hash,
        )


@dataclass(frozen=True)
class LockedTestReadinessProtocol:
    schema_version: int
    protocol_id: str
    dataset_id: str
    access_state: str
    evaluation: Mapping[str, object]
    evaluation_plan_hash: str
    primary_method: str
    comparators: tuple[str, ...]
    association_rules_sha256: str
    statistical_protocol_sha256: str
    geometry_manifest_sha256: str
    geometry_bindings: Mapping[str, Mapping[str, str]]
    minimum_matched_per_set: int
    minimum_total_matched: int
    contract_sha256: str
    source_path: Path = field(compare=False, repr=False)
    source_hash: str = field(compare=False, repr=False)

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        *,
        expected_source_hash: str | None = None,
    ) -> LockedTestReadinessProtocol:
        if expected_source_hash is not None:
            _sha256(expected_source_hash, "expected_source_hash")
        try:
            source_path, source = _read_regular_file_without_symlinks(path)
        except OSError as exc:
            raise ValueError(f"invalid locked-test readiness YAML: {path}") from exc
        source_hash = hashlib.sha256(source).hexdigest()
        if expected_source_hash is not None and source_hash != expected_source_hash:
            raise ValueError("locked-test readiness source hash mismatch")
        try:
            payload = _mapping(
                yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
                "locked-test readiness",
            )
        except (UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"invalid locked-test readiness YAML: {path}") from exc
        _exact_fields(payload, _TOP_LEVEL_FIELDS, "locked-test readiness")
        contract = _mapping(payload["locked_test_readiness"], "readiness contract")
        _exact_fields(contract, _CONTRACT_FIELDS, "readiness contract")
        evaluation = _mapping(contract["evaluation"], "evaluation plan")
        _exact_fields(evaluation, _EVALUATION_FIELDS, "evaluation plan")
        selection = _mapping(evaluation["selection"], "selection disclosure")
        _exact_fields(selection, _SELECTION_FIELDS, "selection disclosure")
        if dict(selection) != _SELECTION:
            raise ValueError("selection disclosure differs from the frozen protocol")
        primary = _text(evaluation["primary_method"], "primary_method")
        comparators = _string_tuple(evaluation["comparators"], "comparators")
        if primary != "interval_ols" or comparators != ("baseline_regression",):
            raise ValueError("evaluation must use interval_ols with baseline_regression comparator")
        for field_name in _EVALUATION_FIELDS - {
            "primary_method",
            "comparators",
            "selection",
            "interval_calibration_sample_count",
            "interval_calibration_disclosure",
        }:
            _sha256(evaluation[field_name], field_name)
        _positive_integer(
            evaluation["interval_calibration_sample_count"],
            "interval_calibration_sample_count",
        )
        disclosure = _text(
            evaluation["interval_calibration_disclosure"],
            "interval_calibration_disclosure",
        )
        if disclosure != "same_split_diagnostic_for_locked_test_application":
            raise ValueError("interval calibration disclosure differs from the frozen protocol")
        geometry = _mapping(contract["geometry"], "geometry")
        _exact_fields(geometry, _GEOMETRY_FIELDS, "geometry")
        bindings = _geometry_bindings(geometry["bindings"])
        acceptance = _mapping(contract["acceptance"], "acceptance")
        _exact_fields(acceptance, _ACCEPTANCE_FIELDS, "acceptance")
        minimum_per_set = _positive_integer(
            acceptance["minimum_matched_per_set"],
            "minimum_matched_per_set",
        )
        minimum_total = _positive_integer(
            acceptance["minimum_total_matched"],
            "minimum_total_matched",
        )
        if minimum_per_set != 50 or minimum_total != 300:
            raise ValueError("locked-test acceptance must require 50 per set and 300 total")
        contract_hash = _sha256(payload["contract_sha256"], "contract_sha256")
        if contract_hash != canonical_hash(contract):
            raise ValueError("contract_sha256 mismatch")
        schema_version = _positive_integer(contract["schema_version"], "schema_version")
        if schema_version != 2:
            raise ValueError("schema_version must be integer 2")
        protocol_id = _text(contract["protocol_id"], "protocol_id")
        if protocol_id != "utfpr_locked_interval_v2":
            raise ValueError("protocol_id must be utfpr_locked_interval_v2")
        dataset_id = _text(contract["dataset_id"], "dataset_id")
        if dataset_id != "utfpr":
            raise ValueError("dataset_id must be utfpr")
        access_state = _text(contract["access_state"], "access_state")
        if access_state != "pre_access_ready":
            raise ValueError("access_state must be pre_access_ready")
        frozen_evaluation = _freeze_mapping(evaluation)
        return cls(
            schema_version=schema_version,
            protocol_id=protocol_id,
            dataset_id=dataset_id,
            access_state=access_state,
            evaluation=frozen_evaluation,
            evaluation_plan_hash=canonical_hash(evaluation),
            primary_method=primary,
            comparators=comparators,
            association_rules_sha256=_sha256(
                contract["association_rules_sha256"],
                "association_rules_sha256",
            ),
            statistical_protocol_sha256=_sha256(
                contract["statistical_protocol_sha256"],
                "statistical_protocol_sha256",
            ),
            geometry_manifest_sha256=_sha256(
                geometry["manifest_sha256"],
                "geometry manifest_sha256",
            ),
            geometry_bindings=bindings,
            minimum_matched_per_set=minimum_per_set,
            minimum_total_matched=minimum_total,
            contract_sha256=contract_hash,
            source_path=source_path,
            source_hash=source_hash,
        )


def write_locked_test_readiness_receipt(
    protocol: LockedTestReadinessProtocol,
    *,
    repository_state: Mapping[str, object],
    geometry_bindings: Mapping[str, Mapping[str, str]],
    output_path: Path,
) -> LockedTestReadinessReceipt:
    if not isinstance(protocol, LockedTestReadinessProtocol):
        raise TypeError("protocol must be LockedTestReadinessProtocol")
    if not isinstance(repository_state, Mapping):
        raise TypeError("repository_state must be a mapping")
    try:
        LockedTestReadinessProtocol.from_yaml(
            protocol.source_path,
            expected_source_hash=protocol.source_hash,
        )
    except ValueError as exc:
        raise ValueError("readiness protocol source changed after loading") from exc
    if repository_state.get("git_dirty") is not False:
        raise ValueError("pre-access freeze requires git_dirty=false")
    normalized_geometry = {
        set_id: dict(partitions) for set_id, partitions in geometry_bindings.items()
    }
    expected_geometry = {
        set_id: dict(partitions) for set_id, partitions in protocol.geometry_bindings.items()
    }
    if normalized_geometry != expected_geometry:
        raise ValueError("pre-access freeze geometry differs from readiness protocol")
    freeze = PreAccessAlgorithmFreeze(
        protocol_contract_sha256=protocol.contract_sha256,
        evaluation_plan_hash=protocol.evaluation_plan_hash,
        association_rules_sha256=protocol.association_rules_sha256,
        statistical_protocol_sha256=protocol.statistical_protocol_sha256,
        git_commit=_git_commit(repository_state.get("git_commit")),
        dependency_lock_hash=_sha256(
            repository_state.get("dependency_lock_hash"),
            "dependency_lock_hash",
        ),
        model_weights_hash=_sha256(
            repository_state.get("model_weights_hash"),
            "model_weights_hash",
        ),
        geometry_hash=canonical_hash(normalized_geometry),
    )
    freeze_payload = asdict(freeze)
    payload = {
        "schema_version": 2,
        "pre_access_freeze": freeze_payload,
        "pre_access_freeze_sha256": canonical_hash(freeze_payload),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    content = yaml.safe_dump(payload, sort_keys=False).encode("utf-8")
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(content)
        destination.flush()
        os.fsync(destination.fileno())
    return LockedTestReadinessReceipt.from_yaml(output)


def _geometry_bindings(value: object) -> Mapping[str, Mapping[str, str]]:
    sets = _mapping(value, "geometry bindings")
    _exact_fields(sets, frozenset(_PARTITIONS), "geometry bindings")
    result: dict[str, Mapping[str, str]] = {}
    for set_id, partitions in _PARTITIONS.items():
        rows = _mapping(sets[set_id], f"{set_id} geometry bindings")
        _exact_fields(rows, frozenset(partitions), f"{set_id} geometry bindings")
        result[set_id] = MappingProxyType(
            {
                partition: _sha256(
                    rows[partition],
                    f"{partition} geometry binding",
                )
                for partition in partitions
            }
        )
    return MappingProxyType(result)


def _freeze_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    frozen: dict[str, object] = {}
    for key, item in value.items():
        if isinstance(item, Mapping):
            frozen[key] = _freeze_mapping(item)
        elif isinstance(item, list):
            frozen[key] = tuple(item)
        else:
            frozen[key] = item
    return MappingProxyType(frozen)


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with string keys")
    return value


def _exact_fields(value: Mapping[str, object], expected: frozenset[str], label: str) -> None:
    actual = frozenset(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(f"{label} fields mismatch: missing={missing}, unexpected={unexpected}")


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _sha256(value: object, label: str) -> str:
    text = _text(value, label)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA256 digest")
    return text


def _git_commit(value: object) -> str:
    text = _text(value, "git_commit")
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", text) is None:
        raise ValueError("git_commit must be a 40- or 64-character hex digest")
    return text


def _positive_integer(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _string_tuple(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{label} must be a list of non-empty strings")
    return tuple(value)
