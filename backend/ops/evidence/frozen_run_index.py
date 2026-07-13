from __future__ import annotations

import hashlib
import os
import re
import stat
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
_CONTRACT_FIELDS_V1 = frozenset(
    {
        "schema_version",
        "dataset_id",
        "validation_set",
        "validation_block_seconds",
        "authorized_test_sets",
        "profiles",
    }
)
_CONTRACT_FIELDS_V2 = _CONTRACT_FIELDS_V1 | {"lifecycle_status", "superseded_by"}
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
    lifecycle_status: str | None
    superseded_by: str | None
    contract_sha256: str
    source_path: Path = field(compare=False, repr=False)
    source_hash: str = field(compare=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version not in {1, 2}:
            raise ValueError("schema_version must be integer 1 or 2")
        if self.schema_version == 1:
            if self.lifecycle_status is not None or self.superseded_by is not None:
                raise ValueError("schema_version 1 must not define lifecycle metadata")
        elif (
            self.lifecycle_status != "historical"
            or not isinstance(self.superseded_by, str)
            or not self.superseded_by
        ):
            raise ValueError("schema_version 2 must be historical and superseded")
        if self.dataset_id != "utfpr":
            raise ValueError("dataset_id must be utfpr")
        if self.validation_set != "Set03":
            raise ValueError("validation_set must be Set03")
        if type(self.validation_block_seconds) is not int or self.validation_block_seconds != 60:
            raise ValueError("validation_block_seconds must be integer 60")
        if self.authorized_test_sets != _AUTHORIZED_TEST_SETS:
            raise ValueError("authorized_test_sets must be Set02, Set04, Set05 in order")
        if tuple(self.profiles) != _PROFILE_NAMES:
            raise ValueError("profiles must contain the four fixed profiles in order")
        if any(
            not isinstance(profile, FrozenProfileCalibration) for profile in self.profiles.values()
        ):
            raise ValueError("profiles must contain FrozenProfileCalibration values")
        _require_sha256(self.contract_sha256, "contract_sha256")
        _require_sha256(self.source_hash, "source_hash")
        if not isinstance(self.source_path, Path) or not self.source_path.is_absolute():
            raise ValueError("source_path must be an absolute Path")
        block_cohorts = {profile.validation_block_ids for profile in self.profiles.values()}
        if len(block_cohorts) != 1:
            raise ValueError("all profiles must use the same validation_block_ids")
        object.__setattr__(self, "profiles", MappingProxyType(dict(self.profiles)))

    @classmethod
    def from_yaml(cls, path: Path) -> FrozenRunIndex:
        try:
            source_path, source = _read_regular_file_without_symlinks(path)
            payload = _mapping(
                yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
                "frozen run index",
            )
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"invalid frozen run index YAML: {path}") from exc
        _require_exact_fields(payload, _TOP_LEVEL_FIELDS, "frozen run index")
        contract = _mapping(payload["frozen_contract"], "frozen contract")
        schema_version = contract.get("schema_version")
        if type(schema_version) is not int or schema_version not in {1, 2}:
            raise ValueError("schema_version must be integer 1 or 2")
        expected_fields = _CONTRACT_FIELDS_V1 if schema_version == 1 else _CONTRACT_FIELDS_V2
        _require_exact_fields(contract, expected_fields, "frozen contract")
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
            lifecycle_status=contract.get("lifecycle_status"),
            superseded_by=contract.get("superseded_by"),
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
    expected_superseded_by: str | None = None,
) -> FrozenRunIndex:
    _require_sha256(expected_contract_sha256, "expected_contract_sha256")
    _require_sha256(expected_source_hash, "expected_source_hash")
    if expected_superseded_by is not None and (
        not isinstance(expected_superseded_by, str) or not expected_superseded_by
    ):
        raise ValueError("expected_superseded_by must be a non-empty string")
    index = FrozenRunIndex.from_yaml(path)
    if index.source_hash != expected_source_hash:
        raise ValueError("frozen run index changed after loading")
    if index.contract_sha256 != expected_contract_sha256:
        raise ValueError("frozen run index differs from external contract anchor")
    if expected_superseded_by is not None:
        if (
            index.lifecycle_status != "historical"
            or index.superseded_by != expected_superseded_by
        ):
            raise ValueError(
                "historical/superseded frozen run index requires its superseding protocol"
            )
    elif index.lifecycle_status == "historical" or index.superseded_by is not None:
        raise ValueError("historical/superseded frozen run index cannot authorize test access")
    if set_id not in index.authorized_test_sets:
        raise ValueError(f"test set is not authorized: {set_id}")
    return index


def _read_regular_file_without_symlinks(path: Path) -> tuple[Path, bytes]:
    source_path = Path(os.path.abspath(path))
    if len(source_path.parts) < 2:
        raise ValueError("frozen run index must be a regular file")
    directory_fd = os.open(source_path.anchor, _directory_open_flags())
    try:
        for component in source_path.parts[1:-1]:
            next_fd = _open_verified_component(directory_fd, component, directory=True)
            os.close(directory_fd)
            directory_fd = next_fd
        file_fd = _open_verified_component(directory_fd, source_path.name, directory=False)
        try:
            handle = os.fdopen(file_fd, "rb")
        except BaseException:
            os.close(file_fd)
            raise
        with handle:
            before = os.fstat(handle.fileno())
            source = handle.read()
            after = os.fstat(handle.fileno())
    finally:
        os.close(directory_fd)
    if _stat_snapshot(before) != _stat_snapshot(after):
        raise ValueError("frozen run index changed while reading")
    return source_path, source


def _open_verified_component(parent_fd: int, name: str, *, directory: bool) -> int:
    before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if stat.S_ISLNK(before.st_mode):
        raise ValueError("frozen run index path must not contain a symbolic link")
    expected_type = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected_type(before.st_mode):
        if directory:
            raise ValueError("frozen run index parent directory is invalid")
        raise ValueError("frozen run index must be a regular file")
    flags = _directory_open_flags() if directory else os.O_RDONLY
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(name, flags, dir_fd=parent_fd)
    try:
        opened = os.fstat(descriptor)
        if not expected_type(opened.st_mode) or _file_identity(before) != _file_identity(opened):
            raise ValueError("frozen run index path changed while opening")
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _directory_open_flags() -> int:
    for name in ("O_PATH", "O_SEARCH", "O_EXEC"):
        flag = getattr(os, name, None)
        if isinstance(flag, int):
            return flag | getattr(os, "O_DIRECTORY", 0)
    return os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)


def _file_identity(path_stat: os.stat_result) -> tuple[int, int, int]:
    return (path_stat.st_dev, path_stat.st_ino, stat.S_IFMT(path_stat.st_mode))


def _stat_snapshot(path_stat: os.stat_result) -> tuple[int, ...]:
    return (
        path_stat.st_dev,
        path_stat.st_ino,
        path_stat.st_mode,
        path_stat.st_size,
        path_stat.st_mtime_ns,
        path_stat.st_ctime_ns,
    )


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
    if not isinstance(value, tuple) or len(value) < 2:
        raise ValueError("validation_block_ids must contain at least two blocks")
    if not all(isinstance(block_id, str) for block_id in value):
        raise ValueError("validation_block_ids must contain strings")
    if len(set(value)) != len(value) or tuple(sorted(value)) != value:
        raise ValueError("validation_block_ids must be unique and sorted")
    for block_id in value:
        match = re.fullmatch(r"Set03:([0-9]{6})-([0-9]{6})", block_id)
        if match is None:
            raise ValueError("validation_block_ids must use Set03:start-end with ASCII digits")
        start, end = (int(number) for number in match.groups())
        if start % 60 != 0 or end - start != 60:
            raise ValueError("validation_block_ids must use aligned 60 second blocks")
    return value
