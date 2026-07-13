from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from ops.evidence.core import canonical_hash
from ops.evidence.frozen_run_index import _read_regular_file_without_symlinks

_PROFILE_NAMES = (
    "baseline_regression",
    "kalman",
    "adaptive_fusion",
    "full",
)
_TEST_SETS = ("Set02", "Set04", "Set05")
_TOP_LEVEL_FIELDS = frozenset({"locked_test_contract", "contract_sha256"})
_CONTRACT_FIELDS = frozenset(
    {
        "schema_version",
        "protocol_id",
        "dataset_id",
        "profiles",
        "test_sets",
        "metric_admission_contract_hash",
        "test_access_policy",
        "acceptance",
        "preflight_gates",
    }
)
_LEGACY_SET_FIELDS = frozenset({"split", "eligible_cohort", "bindings"})
_SET_FIELDS = _LEGACY_SET_FIELDS | {"geometry_bindings"}
_COHORT_FIELDS = frozenset({"truth_count", "sha256"})
_BINDING_FIELDS = frozenset(
    {
        "formal_protocol_hash",
        "statistical_protocol_hash",
        "association_hash",
        "configuration_hash",
    }
)
_ACCEPTANCE_FIELDS = frozenset({"minimum_matched_per_set", "minimum_total_matched"})
_GATE_FIELDS = frozenset(
    {
        "require_clean_repository",
        "require_hash_match",
        "require_parameters_frozen",
        "require_eligible_cohort_frozen",
        "require_test_access_authorized",
    }
)
_MINIMUM_MATCHED_PER_SET = 50
_MINIMUM_TOTAL_MATCHED = 300
_ALGORITHM_FREEZE_FIELDS = frozenset(
    {
        "point_estimator_hash",
        "interval_calibration_hash",
        "association_hash",
        "statistical_protocol_hash",
        "git_commit",
        "dependency_lock_hash",
        "model_weights_hash",
        "geometry_hash",
        "observation_cache_hash",
    }
)
_ALGORITHM_FREEZE_RECEIPT_FIELDS = frozenset(
    {"schema_version", "algorithm_freeze", "algorithm_freeze_sha256"}
)
_GEOMETRY_PARTITIONS = {
    "Set02": frozenset({"Set02a", "Set02b"}),
    "Set04": frozenset({"Set04"}),
    "Set05": frozenset({"Set05"}),
}
_TEST_ACCESS_POLICY_FIELDS = frozenset(
    {
        "state",
        "algorithm_freeze",
        "historical_frozen_run_index",
        "set03_access_ledger",
    }
)
_HISTORICAL_INDEX_FIELDS = frozenset({"path", "status", "superseded_by"})
_ACCESS_LEDGER_FIELDS = frozenset(
    {
        "historical_full_dataset_access",
        "exploratory_run_classification",
        "exploratory_run_ids",
        "g1",
        "g2",
        "c1",
        "metric_read_rule",
    }
)
_FROZEN_RUN_INDEX_PATH = "data/tests/frozen_run_index.yaml"
_EXPLORATORY_RUN_CLASSIFICATION = "exploratory_pre_registration"
_METRIC_READ_RULE = "each_read_consumes_one"


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise ValueError("YAML mapping keys must be hashable") from exc
        if duplicate:
            raise ValueError(f"duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class AlgorithmFreezeContract:
    point_estimator_hash: str
    interval_calibration_hash: str
    association_hash: str
    statistical_protocol_hash: str
    git_commit: str
    dependency_lock_hash: str
    model_weights_hash: str
    geometry_hash: str
    observation_cache_hash: str

    def __post_init__(self) -> None:
        for field_name in _ALGORITHM_FREEZE_FIELDS - {"git_commit"}:
            _require_sha256(getattr(self, field_name), field_name)
        if (
            not isinstance(self.git_commit, str)
            or re.fullmatch(
                r"(?:[0-9a-f]{40}|[0-9a-f]{64})",
                self.git_commit,
            )
            is None
        ):
            raise ValueError("git_commit must be a 40- or 64-character hex digest")


@dataclass(frozen=True)
class AlgorithmFreezeReceipt:
    schema_version: int
    algorithm_freeze: AlgorithmFreezeContract
    algorithm_freeze_sha256: str
    source_path: Path = field(compare=False, repr=False)
    source_hash: str = field(compare=False, repr=False)

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        *,
        expected_source_hash: str | None = None,
    ) -> AlgorithmFreezeReceipt:
        if expected_source_hash is not None:
            _require_sha256(expected_source_hash, "expected_source_hash")
        try:
            source_path, source = _read_regular_file_without_symlinks(path)
        except OSError as exc:
            raise ValueError(f"invalid algorithm freeze receipt YAML: {path}") from exc
        source_hash = hashlib.sha256(source).hexdigest()
        if expected_source_hash is not None and source_hash != expected_source_hash:
            raise ValueError("algorithm freeze receipt source hash mismatch")
        try:
            payload = _mapping(
                yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
                "algorithm freeze receipt",
            )
        except (UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"invalid algorithm freeze receipt YAML: {path}") from exc
        _require_exact_fields(
            payload,
            _ALGORITHM_FREEZE_RECEIPT_FIELDS,
            "algorithm freeze receipt",
        )
        schema_version = _integer(payload["schema_version"], "schema_version")
        if schema_version != 1:
            raise ValueError("algorithm freeze receipt schema_version must be 1")
        algorithm_freeze = _parse_algorithm_freeze_contract(payload["algorithm_freeze"])
        freeze_hash = _sha256_text(
            payload["algorithm_freeze_sha256"],
            "algorithm_freeze_sha256",
        )
        if freeze_hash != canonical_hash(asdict(algorithm_freeze)):
            raise ValueError("algorithm_freeze_sha256 mismatch")
        return cls(
            schema_version=schema_version,
            algorithm_freeze=algorithm_freeze,
            algorithm_freeze_sha256=freeze_hash,
            source_path=source_path,
            source_hash=source_hash,
        )


@dataclass(frozen=True)
class TestAccessPolicy:
    state: str = "blocked"
    algorithm_freeze: AlgorithmFreezeContract | None = None
    historical_frozen_run_index_path: str = _FROZEN_RUN_INDEX_PATH
    historical_frozen_run_index_status: str = "historical"
    historical_frozen_run_index_superseded_by: str = "utfpr_locked_test_v1"
    historical_full_dataset_access: bool = True
    exploratory_run_classification: str = _EXPLORATORY_RUN_CLASSIFICATION
    exploratory_run_ids: tuple[str, ...] = ()
    g1: int = 0
    g2: int = 0
    c1: int = 0
    metric_read_rule: str = _METRIC_READ_RULE

    def __post_init__(self) -> None:
        if self.state not in {"blocked", "released"}:
            raise ValueError("test access policy state must be blocked or released")
        if self.algorithm_freeze is not None and not isinstance(
            self.algorithm_freeze,
            AlgorithmFreezeContract,
        ):
            raise ValueError("algorithm_freeze must be AlgorithmFreezeContract")
        if self.state == "released" and self.algorithm_freeze is None:
            raise ValueError("released test access policy requires algorithm_freeze")
        if self.historical_frozen_run_index_path != _FROZEN_RUN_INDEX_PATH:
            raise ValueError("historical frozen run index path mismatch")
        if self.historical_frozen_run_index_status != "historical":
            raise ValueError("frozen run index status must be historical")
        if (
            not isinstance(self.historical_frozen_run_index_superseded_by, str)
            or not self.historical_frozen_run_index_superseded_by
        ):
            raise ValueError("historical frozen run index requires superseded_by")
        if self.historical_full_dataset_access is not True:
            raise ValueError("Set03 historical full dataset access must be recorded")
        if self.exploratory_run_classification != _EXPLORATORY_RUN_CLASSIFICATION:
            raise ValueError(
                f"exploratory_run_classification must be {_EXPLORATORY_RUN_CLASSIFICATION}"
            )
        if (
            not isinstance(self.exploratory_run_ids, tuple)
            or any(not isinstance(run_id, str) or not run_id for run_id in self.exploratory_run_ids)
            or len(set(self.exploratory_run_ids)) != len(self.exploratory_run_ids)
        ):
            raise ValueError("exploratory_run_ids must contain unique non-empty strings")
        for field_name in ("g1", "g2", "c1"):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")
        if self.metric_read_rule != _METRIC_READ_RULE:
            raise ValueError(f"metric_read_rule must be {_METRIC_READ_RULE}")


def validate_test_access(
    policy: TestAccessPolicy | None,
    observed: AlgorithmFreezeContract | None,
) -> bool:
    return (
        type(policy) is TestAccessPolicy
        and policy.state == "released"
        and type(observed) is AlgorithmFreezeContract
        and observed == policy.algorithm_freeze
    )


@dataclass(frozen=True)
class LockedSetContract:
    split: str
    geometry_bindings: Mapping[str, str] | None
    eligible_truth_count: int | None
    eligible_cohort_sha256: str | None
    formal_protocol_hash: str | None
    statistical_protocol_hash: str | None
    association_hash: str | None
    configuration_hash: str | None

    def __post_init__(self) -> None:
        if self.split != "test":
            raise ValueError("locked test set split must be test")
        _require_optional_positive_integer(
            self.eligible_truth_count,
            "eligible cohort truth_count",
        )
        for field_name in (
            "eligible_cohort_sha256",
            "formal_protocol_hash",
            "statistical_protocol_hash",
            "association_hash",
            "configuration_hash",
        ):
            _require_optional_sha256(getattr(self, field_name), field_name)
        if self.geometry_bindings is not None:
            if not isinstance(self.geometry_bindings, Mapping) or not all(
                isinstance(key, str) for key in self.geometry_bindings
            ):
                raise ValueError("geometry_bindings must be null or a mapping")
            for partition, digest in self.geometry_bindings.items():
                _require_sha256(digest, f"{partition} geometry binding")
            object.__setattr__(
                self,
                "geometry_bindings",
                MappingProxyType(dict(self.geometry_bindings)),
            )


@dataclass(frozen=True)
class LockedTestProtocol:
    schema_version: int
    protocol_id: str
    dataset_id: str
    profiles: tuple[str, ...]
    test_sets: Mapping[str, LockedSetContract]
    metric_admission_contract_hash: str
    test_access_policy: TestAccessPolicy
    minimum_matched_per_set: int
    minimum_total_matched: int
    require_clean_repository: bool
    require_hash_match: bool
    require_parameters_frozen: bool
    require_eligible_cohort_frozen: bool
    require_test_access_authorized: bool
    contract_sha256: str
    source_path: Path = field(compare=False, repr=False)
    source_hash: str = field(compare=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("schema_version must be integer 1")
        if self.protocol_id != "utfpr_locked_test_v1":
            raise ValueError("protocol_id must be utfpr_locked_test_v1")
        if self.dataset_id != "utfpr":
            raise ValueError("dataset_id must be utfpr")
        if self.profiles != _PROFILE_NAMES:
            raise ValueError("profiles must contain the four fixed profiles in order")
        if tuple(self.test_sets) != _TEST_SETS:
            raise ValueError("locked test sets must be Set02, Set04, Set05 in order")
        if any(
            not isinstance(set_contract, LockedSetContract)
            for set_contract in self.test_sets.values()
        ):
            raise ValueError("test_sets must contain LockedSetContract values")
        if not isinstance(self.test_access_policy, TestAccessPolicy):
            raise ValueError("test_access_policy must be TestAccessPolicy")
        for set_id, set_contract in self.test_sets.items():
            expected = _GEOMETRY_PARTITIONS[set_id]
            actual = (
                frozenset(set_contract.geometry_bindings)
                if set_contract.geometry_bindings is not None
                else frozenset()
            )
            if actual != expected and (
                set_contract.geometry_bindings is not None
                or self.test_access_policy.state == "released"
            ):
                expected_names = " and ".join(sorted(expected))
                raise ValueError(
                    f"{set_id} geometry bindings must declare {expected_names}"
                )
        _require_sha256(
            self.metric_admission_contract_hash,
            "metric_admission_contract_hash",
        )
        if self.test_access_policy.historical_frozen_run_index_superseded_by != self.protocol_id:
            raise ValueError("historical frozen run index superseded_by must match protocol_id")
        if self.minimum_matched_per_set != _MINIMUM_MATCHED_PER_SET:
            raise ValueError("minimum_matched_per_set must be integer 50")
        if self.minimum_total_matched != _MINIMUM_TOTAL_MATCHED:
            raise ValueError("minimum_total_matched must be integer 300")
        for field_name in (
            "require_clean_repository",
            "require_hash_match",
            "require_parameters_frozen",
            "require_eligible_cohort_frozen",
            "require_test_access_authorized",
        ):
            if getattr(self, field_name) is not True:
                raise ValueError(f"{field_name} must be true")
        _require_sha256(self.contract_sha256, "contract_sha256")
        _require_sha256(self.source_hash, "source_hash")
        if not isinstance(self.source_path, Path) or not self.source_path.is_absolute():
            raise ValueError("source_path must be an absolute Path")
        object.__setattr__(self, "test_sets", MappingProxyType(dict(self.test_sets)))

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        *,
        expected_source_hash: str | None = None,
    ) -> LockedTestProtocol:
        if expected_source_hash is not None:
            _require_sha256(expected_source_hash, "expected_source_hash")
        try:
            source_path, source = _read_regular_file_without_symlinks(path)
        except OSError as exc:
            raise ValueError(f"invalid locked test protocol YAML: {path}") from exc
        source_hash = hashlib.sha256(source).hexdigest()
        if expected_source_hash is not None and source_hash != expected_source_hash:
            raise ValueError("locked test protocol source hash mismatch")
        try:
            payload = _mapping(
                yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
                "locked test protocol",
            )
        except (UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"invalid locked test protocol YAML: {path}") from exc
        _require_exact_fields(payload, _TOP_LEVEL_FIELDS, "locked test protocol")
        contract = _mapping(payload["locked_test_contract"], "locked test contract")
        _require_exact_fields(contract, _CONTRACT_FIELDS, "locked test contract")
        contract_sha256 = _sha256_text(payload["contract_sha256"], "contract_sha256")
        test_sets = _mapping(contract["test_sets"], "locked test sets")
        _require_exact_fields(test_sets, frozenset(_TEST_SETS), "locked test sets")
        set_contracts: dict[str, LockedSetContract] = {}
        for set_id in _TEST_SETS:
            set_payload = _mapping(test_sets[set_id], f"locked test set {set_id}")
            _require_locked_set_fields(set_payload, f"locked test set {set_id}")
            cohort = _mapping(
                set_payload["eligible_cohort"],
                f"locked test set {set_id} eligible cohort",
            )
            _require_exact_fields(
                cohort,
                _COHORT_FIELDS,
                f"locked test set {set_id} eligible cohort",
            )
            bindings = _mapping(
                set_payload["bindings"],
                f"locked test set {set_id} bindings",
            )
            _require_exact_fields(
                bindings,
                _BINDING_FIELDS,
                f"locked test set {set_id} bindings",
            )
            set_contracts[set_id] = LockedSetContract(
                split=_text(set_payload["split"], f"{set_id} split"),
                geometry_bindings=_optional_geometry_bindings(
                    set_payload.get("geometry_bindings"),
                    set_id,
                ),
                eligible_truth_count=_optional_positive_integer(
                    cohort["truth_count"],
                    f"{set_id} eligible cohort truth_count",
                ),
                eligible_cohort_sha256=_optional_sha256_text(
                    cohort["sha256"],
                    f"{set_id} eligible cohort sha256",
                ),
                formal_protocol_hash=_optional_sha256_text(
                    bindings["formal_protocol_hash"],
                    f"{set_id} formal_protocol_hash",
                ),
                statistical_protocol_hash=_optional_sha256_text(
                    bindings["statistical_protocol_hash"],
                    f"{set_id} statistical_protocol_hash",
                ),
                association_hash=_optional_sha256_text(
                    bindings["association_hash"],
                    f"{set_id} association_hash",
                ),
                configuration_hash=_optional_sha256_text(
                    bindings["configuration_hash"],
                    f"{set_id} configuration_hash",
                ),
            )
        acceptance = _mapping(contract["acceptance"], "locked test acceptance")
        _require_exact_fields(acceptance, _ACCEPTANCE_FIELDS, "locked test acceptance")
        gates = _mapping(contract["preflight_gates"], "locked test preflight gates")
        _require_exact_fields(gates, _GATE_FIELDS, "locked test preflight gates")
        protocol = cls(
            schema_version=_integer(contract["schema_version"], "schema_version"),
            protocol_id=_text(contract["protocol_id"], "protocol_id"),
            dataset_id=_text(contract["dataset_id"], "dataset_id"),
            profiles=_string_list(contract["profiles"], "profiles"),
            test_sets=MappingProxyType(set_contracts),
            metric_admission_contract_hash=_sha256_text(
                contract["metric_admission_contract_hash"],
                "metric_admission_contract_hash",
            ),
            test_access_policy=_parse_test_access_policy(contract["test_access_policy"]),
            minimum_matched_per_set=_integer(
                acceptance["minimum_matched_per_set"],
                "minimum_matched_per_set",
            ),
            minimum_total_matched=_integer(
                acceptance["minimum_total_matched"],
                "minimum_total_matched",
            ),
            require_clean_repository=_boolean(
                gates["require_clean_repository"],
                "require_clean_repository",
            ),
            require_hash_match=_boolean(
                gates["require_hash_match"],
                "require_hash_match",
            ),
            require_parameters_frozen=_boolean(
                gates["require_parameters_frozen"],
                "require_parameters_frozen",
            ),
            require_eligible_cohort_frozen=_boolean(
                gates["require_eligible_cohort_frozen"],
                "require_eligible_cohort_frozen",
            ),
            require_test_access_authorized=_boolean(
                gates["require_test_access_authorized"],
                "require_test_access_authorized",
            ),
            contract_sha256=contract_sha256,
            source_path=source_path,
            source_hash=source_hash,
        )
        try:
            actual_contract_sha256 = canonical_hash(contract)
        except (TypeError, ValueError) as exc:
            raise ValueError("locked test contract must contain canonical JSON values") from exc
        if protocol.contract_sha256 != actual_contract_sha256:
            raise ValueError("contract_sha256 mismatch")
        return protocol


def _parse_test_access_policy(value: object) -> TestAccessPolicy:
    payload = _mapping(value, "test access policy")
    _require_exact_fields(payload, _TEST_ACCESS_POLICY_FIELDS, "test access policy")
    freeze_payload = payload["algorithm_freeze"]
    algorithm_freeze: AlgorithmFreezeContract | None = None
    if freeze_payload is not None:
        algorithm_freeze = _parse_algorithm_freeze_contract(freeze_payload)
    historical = _mapping(
        payload["historical_frozen_run_index"],
        "historical frozen run index",
    )
    _require_exact_fields(
        historical,
        _HISTORICAL_INDEX_FIELDS,
        "historical frozen run index",
    )
    ledger = _mapping(payload["set03_access_ledger"], "Set03 access ledger")
    _require_exact_fields(ledger, _ACCESS_LEDGER_FIELDS, "Set03 access ledger")
    return TestAccessPolicy(
        state=_text(payload["state"], "test access policy state"),
        algorithm_freeze=algorithm_freeze,
        historical_frozen_run_index_path=_text(
            historical["path"],
            "historical frozen run index path",
        ),
        historical_frozen_run_index_status=_text(
            historical["status"],
            "historical frozen run index status",
        ),
        historical_frozen_run_index_superseded_by=_text(
            historical["superseded_by"],
            "historical frozen run index superseded_by",
        ),
        historical_full_dataset_access=_boolean(
            ledger["historical_full_dataset_access"],
            "historical_full_dataset_access",
        ),
        exploratory_run_classification=_text(
            ledger["exploratory_run_classification"],
            "exploratory_run_classification",
        ),
        exploratory_run_ids=_string_list(
            ledger["exploratory_run_ids"],
            "exploratory_run_ids",
        ),
        g1=_integer(ledger["g1"], "g1"),
        g2=_integer(ledger["g2"], "g2"),
        c1=_integer(ledger["c1"], "c1"),
        metric_read_rule=_text(ledger["metric_read_rule"], "metric_read_rule"),
    )


def validate_locked_test_preflight(
    protocol: LockedTestProtocol,
    state: Mapping[str, object],
) -> list[str]:
    errors: list[str] = []
    if state.get("git_dirty") is not False:
        errors.append("locked test preflight requires git_dirty=false")
    if state.get("parameters_frozen") is not True:
        errors.append("locked test preflight requires frozen parameters")
    observed_freeze = state.get("algorithm_freeze")
    if not isinstance(observed_freeze, AlgorithmFreezeContract) or not validate_test_access(
        protocol.test_access_policy,
        observed_freeze,
    ):
        errors.append("locked test preflight requires released matching test access policy")
    if state.get("contract_sha256") != protocol.contract_sha256:
        errors.append("locked test protocol contract hash mismatch")
    if state.get("source_hash") != protocol.source_hash:
        errors.append("locked test protocol source hash mismatch")
    profiles = state.get("profiles")
    if not isinstance(profiles, list) or tuple(profiles) != protocol.profiles:
        errors.append("locked test preflight requires the four fixed profiles in order")

    state_sets = state.get("sets")
    if not isinstance(state_sets, Mapping):
        errors.append("locked test preflight requires set records")
        return errors
    missing_sets = [set_id for set_id in _TEST_SETS if set_id not in state_sets]
    unexpected_sets = sorted(set_id for set_id in state_sets if set_id not in protocol.test_sets)
    if missing_sets:
        errors.append("locked test preflight is missing sets: " + ", ".join(missing_sets))
    if unexpected_sets:
        errors.append("locked test preflight has unexpected sets: " + ", ".join(unexpected_sets))

    total_matches = 0
    matched_counts_valid = True
    for set_id in _TEST_SETS:
        set_state = state_sets.get(set_id)
        if not isinstance(set_state, Mapping):
            if set_id in state_sets:
                errors.append(f"locked test preflight {set_id} record must be a mapping")
            matched_counts_valid = False
            continue
        set_contract = protocol.test_sets[set_id]
        if set_state.get("split") != set_contract.split:
            errors.append(f"locked test preflight {set_id} split mismatch")
        if set_state.get("eligible_cohort_frozen") is not True:
            errors.append(f"locked test preflight {set_id} eligible cohort is not frozen")
        _validate_optional_binding(
            errors,
            set_id,
            label="eligible truth count",
            expected=set_contract.eligible_truth_count,
            actual=set_state.get("eligible_truth_count"),
        )
        _validate_optional_binding(
            errors,
            set_id,
            label="eligible cohort hash",
            expected=set_contract.eligible_cohort_sha256,
            actual=set_state.get("eligible_cohort_sha256"),
        )
        _validate_binding(
            errors,
            set_id,
            label="metric admission contract hash",
            expected=protocol.metric_admission_contract_hash,
            actual=set_state.get("metric_admission_contract_hash"),
        )
        _validate_optional_binding(
            errors,
            set_id,
            label="geometry bindings",
            expected=(
                dict(set_contract.geometry_bindings)
                if set_contract.geometry_bindings is not None
                else None
            ),
            actual=set_state.get("geometry_bindings"),
        )
        for label, field_name in (
            ("formal protocol hash", "formal_protocol_hash"),
            ("statistical protocol hash", "statistical_protocol_hash"),
            ("association hash", "association_hash"),
            ("configuration hash", "configuration_hash"),
        ):
            _validate_optional_binding(
                errors,
                set_id,
                label=label,
                expected=getattr(set_contract, field_name),
                actual=set_state.get(field_name),
            )

        matched_count = set_state.get("matched_truth_count")
        if type(matched_count) is not int or matched_count < 0:
            errors.append(
                f"locked test preflight {set_id} matched truth count must be a non-negative integer"
            )
            matched_counts_valid = False
        else:
            total_matches += matched_count
            if (
                set_contract.eligible_truth_count is not None
                and matched_count > set_contract.eligible_truth_count
            ):
                errors.append(
                    f"locked test preflight {set_id} matched truth count exceeds "
                    "eligible truth count"
                )
            if matched_count < protocol.minimum_matched_per_set:
                errors.append(
                    f"locked test preflight {set_id} matched truth count must be at least "
                    f"{protocol.minimum_matched_per_set}"
                )
    if matched_counts_valid and total_matches < protocol.minimum_total_matched:
        errors.append(
            f"locked test requires at least {protocol.minimum_total_matched} total matched truths"
        )
    return errors


def _validate_optional_binding(
    errors: list[str],
    set_id: str,
    *,
    label: str,
    expected: object | None,
    actual: object,
) -> None:
    if expected is None:
        errors.append(f"locked test protocol is missing {set_id} {label}")
    else:
        _validate_binding(
            errors,
            set_id,
            label=label,
            expected=expected,
            actual=actual,
        )


def _validate_binding(
    errors: list[str],
    set_id: str,
    *,
    label: str,
    expected: object,
    actual: object,
) -> None:
    if actual != expected:
        errors.append(f"locked test preflight {set_id} {label} mismatch")


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a YAML object with string keys")
    return value


def _parse_algorithm_freeze_contract(value: object) -> AlgorithmFreezeContract:
    freeze = _mapping(value, "algorithm freeze contract")
    _require_exact_fields(freeze, _ALGORITHM_FREEZE_FIELDS, "algorithm freeze contract")
    return AlgorithmFreezeContract(
        point_estimator_hash=_sha256_text(
            freeze["point_estimator_hash"],
            "point_estimator_hash",
        ),
        interval_calibration_hash=_sha256_text(
            freeze["interval_calibration_hash"],
            "interval_calibration_hash",
        ),
        association_hash=_sha256_text(freeze["association_hash"], "association_hash"),
        statistical_protocol_hash=_sha256_text(
            freeze["statistical_protocol_hash"],
            "statistical_protocol_hash",
        ),
        git_commit=_text(freeze["git_commit"], "git_commit"),
        dependency_lock_hash=_sha256_text(
            freeze["dependency_lock_hash"],
            "dependency_lock_hash",
        ),
        model_weights_hash=_sha256_text(
            freeze["model_weights_hash"],
            "model_weights_hash",
        ),
        geometry_hash=_sha256_text(freeze["geometry_hash"], "geometry_hash"),
        observation_cache_hash=_sha256_text(
            freeze["observation_cache_hash"],
            "observation_cache_hash",
        ),
    )


def _optional_geometry_bindings(
    value: object,
    set_id: str,
) -> Mapping[str, str] | None:
    if value is None:
        return None
    bindings = _mapping(value, f"{set_id} geometry bindings")
    for partition, digest in bindings.items():
        _require_sha256(digest, f"{partition} geometry binding")
    return MappingProxyType(dict(bindings))


def _require_exact_fields(
    payload: Mapping[str, object],
    expected: frozenset[str],
    label: str,
) -> None:
    missing = sorted(expected - payload.keys())
    unexpected = sorted(payload.keys() - expected)
    if missing:
        raise ValueError(f"{label} has missing fields: {', '.join(missing)}")
    if unexpected:
        raise ValueError(f"{label} has unexpected fields: {', '.join(unexpected)}")


def _require_locked_set_fields(payload: Mapping[str, object], label: str) -> None:
    fields = frozenset(payload)
    if fields not in {_LEGACY_SET_FIELDS, _SET_FIELDS}:
        _require_exact_fields(payload, _SET_FIELDS, label)


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _integer(value: object, field_name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{field_name} must be an integer")
    return value


def _boolean(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean")
    return value


def _string_list(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field_name} must be a YAML list of strings")
    return tuple(value)


def _sha256_text(value: object, field_name: str) -> str:
    _require_sha256(value, field_name)
    assert isinstance(value, str)
    return value


def _optional_sha256_text(value: object, field_name: str) -> str | None:
    _require_optional_sha256(value, field_name)
    return value if isinstance(value, str) else None


def _optional_positive_integer(value: object, field_name: str) -> int | None:
    _require_optional_positive_integer(value, field_name)
    return value if type(value) is int else None


def _require_optional_positive_integer(value: object, field_name: str) -> None:
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError(f"{field_name} must be null or a positive integer")


def _require_optional_sha256(value: object, field_name: str) -> None:
    if value is not None:
        _require_sha256(value, field_name)


def _require_sha256(value: object, field_name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field_name} must be a lowercase SHA256 digest")
