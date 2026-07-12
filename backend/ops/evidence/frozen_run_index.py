from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml
from domain.speed.interval_calibration import IntervalCalibration

from ops.evidence.core import canonical_hash

_PROFILE_NAMES = (
    "baseline_regression",
    "kalman",
    "adaptive_fusion",
    "full",
)
_AUTHORIZED_TEST_SETS = ("Set02", "Set04", "Set05")
_BOOTSTRAP_ITERATIONS = 10_000
_BOOTSTRAP_SEED = 0
_TOP_LEVEL_FIELDS = frozenset({"frozen_contract", "contract_sha256"})
_CONTRACT_FIELDS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "validation_set",
        "validation_block_seconds",
        "authorized_test_sets",
        "profiles",
    }
)
_PROFILE_FIELDS = frozenset(
    {
        "calibration",
        "validation_block_ids",
        "input_sha256",
        "sample_count",
        "cluster_bootstrap",
    }
)
_CALIBRATION_FIELDS = frozenset({"p50_radius", "p90_radius"})
_BOOTSTRAP_FIELDS = frozenset({"iterations", "seed"})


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
class FrozenProfileCalibration:
    calibration: IntervalCalibration
    validation_block_ids: tuple[str, ...]
    input_sha256: str
    sample_count: int
    cluster_bootstrap_iterations: int
    cluster_bootstrap_seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.calibration, IntervalCalibration):
            raise ValueError("calibration must be IntervalCalibration")
        object.__setattr__(
            self,
            "validation_block_ids",
            _validated_block_ids(self.validation_block_ids),
        )
        _require_sha256(self.input_sha256, "input_sha256")
        if type(self.sample_count) is not int or self.sample_count <= 0:
            raise ValueError("sample_count must be a positive integer")
        if (
            type(self.cluster_bootstrap_iterations) is not int
            or self.cluster_bootstrap_iterations != _BOOTSTRAP_ITERATIONS
        ):
            raise ValueError("cluster bootstrap iterations must be 10000")
        if (
            type(self.cluster_bootstrap_seed) is not int
            or self.cluster_bootstrap_seed != _BOOTSTRAP_SEED
        ):
            raise ValueError("cluster bootstrap seed must be 0")


@dataclass(frozen=True)
class FrozenRunIndex:
    schema_version: int
    dataset_id: str
    validation_set: str
    validation_block_seconds: int
    authorized_test_sets: tuple[str, ...]
    profiles: Mapping[str, FrozenProfileCalibration]
    contract_sha256: str
    source_path: Path = field(compare=False, repr=False)
    source_hash: str = field(compare=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("schema_version must be integer 1")
        if self.dataset_id != "utfpr":
            raise ValueError("dataset_id must be utfpr")
        if self.validation_set != "Set03":
            raise ValueError("validation_set must be Set03")
        if (
            type(self.validation_block_seconds) is not int
            or self.validation_block_seconds != 60
        ):
            raise ValueError("validation_block_seconds must be integer 60")
        if self.authorized_test_sets != _AUTHORIZED_TEST_SETS:
            raise ValueError("authorized_test_sets must be Set02, Set04, Set05 in order")
        if tuple(self.profiles) != _PROFILE_NAMES:
            raise ValueError("profiles must contain the four fixed profiles in order")
        if any(
            not isinstance(profile, FrozenProfileCalibration)
            for profile in self.profiles.values()
        ):
            raise ValueError("profiles must contain FrozenProfileCalibration values")
        _require_sha256(self.contract_sha256, "contract_sha256")
        _require_sha256(self.source_hash, "source_hash")
        if not isinstance(self.source_path, Path) or not self.source_path.is_absolute():
            raise ValueError("source_path must be an absolute Path")
        block_cohorts = {
            profile.validation_block_ids for profile in self.profiles.values()
        }
        if len(block_cohorts) != 1:
            raise ValueError("all profiles must use the same validation_block_ids")
        object.__setattr__(self, "profiles", MappingProxyType(dict(self.profiles)))

    @classmethod
    def from_yaml(cls, path: Path) -> FrozenRunIndex:
        try:
            source_path = path.resolve(strict=True)
            source = source_path.read_bytes()
            payload = _mapping(
                yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
                "frozen run index",
            )
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"invalid frozen run index YAML: {path}") from exc
        _require_exact_fields(payload, _TOP_LEVEL_FIELDS, "frozen run index")
        contract = _mapping(payload["frozen_contract"], "frozen contract")
        _require_exact_fields(contract, _CONTRACT_FIELDS, "frozen contract")
        contract_sha256 = payload["contract_sha256"]
        _require_sha256(contract_sha256, "contract_sha256")
        profiles = _mapping(contract["profiles"], "frozen profiles")
        _require_exact_fields(profiles, frozenset(_PROFILE_NAMES), "frozen profiles")
        profile_records: dict[str, FrozenProfileCalibration] = {}
        for profile_name in _PROFILE_NAMES:
            record = _mapping(profiles[profile_name], f"profile {profile_name}")
            _require_exact_fields(record, _PROFILE_FIELDS, f"profile {profile_name}")
            calibration = _mapping(
                record["calibration"],
                f"profile {profile_name} calibration",
            )
            _require_exact_fields(
                calibration,
                _CALIBRATION_FIELDS,
                f"profile {profile_name} calibration",
            )
            bootstrap = _mapping(
                record["cluster_bootstrap"],
                f"profile {profile_name} cluster_bootstrap",
            )
            _require_exact_fields(
                bootstrap,
                _BOOTSTRAP_FIELDS,
                f"profile {profile_name} cluster_bootstrap",
            )
            profile_records[profile_name] = FrozenProfileCalibration(
                calibration=IntervalCalibration(
                    p50_radius=calibration["p50_radius"],
                    p90_radius=calibration["p90_radius"],
                ),
                validation_block_ids=_string_list(
                    record["validation_block_ids"],
                    "validation_block_ids",
                ),
                input_sha256=record["input_sha256"],
                sample_count=record["sample_count"],
                cluster_bootstrap_iterations=bootstrap["iterations"],
                cluster_bootstrap_seed=bootstrap["seed"],
            )
        index = cls(
            schema_version=contract["schema_version"],
            dataset_id=contract["dataset_id"],
            validation_set=contract["validation_set"],
            validation_block_seconds=contract["validation_block_seconds"],
            authorized_test_sets=_string_list(
                contract["authorized_test_sets"],
                "authorized_test_sets",
            ),
            profiles=MappingProxyType(profile_records),
            contract_sha256=contract_sha256,
            source_path=source_path,
            source_hash=hashlib.sha256(source).hexdigest(),
        )
        try:
            actual_contract_sha256 = canonical_hash(contract)
        except (TypeError, ValueError) as exc:
            raise ValueError("frozen contract must contain canonical JSON values") from exc
        if contract_sha256 != actual_contract_sha256:
            raise ValueError("contract_sha256 mismatch")
        return index


def authorize_frozen_test_set(
    path: Path,
    set_id: str,
    *,
    expected_contract_sha256: str,
    expected_source_hash: str,
) -> FrozenRunIndex:
    _require_sha256(expected_contract_sha256, "expected_contract_sha256")
    _require_sha256(expected_source_hash, "expected_source_hash")
    index = FrozenRunIndex.from_yaml(path)
    if index.source_hash != expected_source_hash:
        raise ValueError("frozen run index changed after loading")
    if index.contract_sha256 != expected_contract_sha256:
        raise ValueError("frozen run index differs from external contract anchor")
    if set_id not in index.authorized_test_sets:
        raise ValueError(f"test set is not authorized: {set_id}")
    return index


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a YAML object with string keys")
    return value


def _string_list(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be a YAML list of strings")
    return tuple(value)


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


def _require_sha256(value: object, field_name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field_name} must be a lowercase SHA256 digest")


def _validated_block_ids(value: object) -> tuple[str, ...]:
    if not isinstance(value, tuple) or not value:
        raise ValueError("validation_block_ids must be a non-empty tuple")
    if not all(isinstance(block_id, str) for block_id in value):
        raise ValueError("validation_block_ids must contain strings")
    if len(set(value)) != len(value) or tuple(sorted(value)) != value:
        raise ValueError("validation_block_ids must be unique and sorted")
    for block_id in value:
        match = re.fullmatch(r"Set03:([0-9]{6})-([0-9]{6})", block_id)
        if match is None:
            raise ValueError(
                "validation_block_ids must use Set03:start-end with ASCII digits"
            )
        start, end = (int(number) for number in match.groups())
        if start % 60 != 0 or end - start != 60:
            raise ValueError("validation_block_ids must use aligned 60 second blocks")
    return value
