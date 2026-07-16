from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import yaml

from ops.evidence.core import canonical_hash
from ops.evidence.frozen_run_index import _read_regular_file_without_symlinks
from ops.evidence.locked_test_protocol import _UniqueKeyLoader
from ops.evidence.utfpr.locked_test.contracts import (
    _exact_fields,
    _freeze_mapping,
    _mapping,
    _positive_integer,
    _sha256,
    _text,
)

_TOP_LEVEL_FIELDS = frozenset({"locked_interval_execution", "contract_sha256"})
_CONTRACT_FIELDS = frozenset(
    {
        "schema_version",
        "protocol_id",
        "dataset_id",
        "run_id",
        "output_path",
        "output_policy",
        "readiness",
        "pre_access_receipt",
        "pre_access_readiness_report",
        "candidate",
        "config_hashes",
        "metric_projection",
        "model",
        "test_sets",
        "geometry",
        "evaluation",
        "acceptance",
        "structure",
        "statistics",
    }
)
_ARTIFACT_FIELDS = frozenset({"path", "policy"})
_METRIC_PROJECTION_FIELDS = frozenset({"source_path", "source_raw_sha256", "parameters"})
_GEOMETRY_FIELDS = frozenset(
    {"verified_partitions", "projection_partition", "selection_rule", "partitions"}
)
_GEOMETRY_HASH_FIELDS = frozenset({"lanes_sha256", "matrix_sha256"})
_TEST_SETS = ("Set02", "Set04", "Set05")
_ASSET_ROLES = ("video", "xml")
_ASSET_FIELDS = frozenset({"asset_id", "file_id", "size_bytes", "drive_md5"})
_OUTPUT_PATH = "data/outputs/evidence/utfpr/locked_interval_test_v1"
_OUTPUT_POLICY = "atomic_no_replace"
_READINESS = {
    "protocol_contract_sha256": (
        "9ca743002eb1de3ecbd3ca6a2ef99c2616b201ce55bdef22f628c6b48461129c"
    ),
    "protocol_source_sha256": ("36e0fa12bb323b90e82cac6441879dc6b03b43e84caef962e41f918741cc81a5"),
}
_CANDIDATE = {
    "set03_config_path": "data/tests/utfpr_set03_interval_ols_candidate_v1.yaml",
    "set03_config_sha256": ("ca7ed584468299cec45bab451119a3fa5a04ac5f2395168d3e25fd63f8769256"),
    "set01_candidate_metrics_sha256": (
        "fcb83f5262ab621a73c127b08ecb845f60eb9a0f25674269ab8472820cb83c40"
    ),
    "set03_interval_calibration_sha256": (
        "5486c9cdeede0c6cc4a53cadbcbf6725d0233c1d44f37f8f8b1caeba6b06417a"
    ),
}
_CONFIG_HASHES = {
    "thesis_datasets_sha256": ("beb22b31d0bd8f25382edb98b3fbc7b112c3a011fe416726b26d769723e26031"),
    "utfpr_evidence_sha256": ("bce7e28d097fe282bc4831e3b0e2a7c3615ff2a9b152492a39f2132095364bf2"),
    "public_geometry_sha256": ("1b37a62eccc3694c9ecb5450969dfc523c3a55a9676bbf0197473eb24a1059f3"),
    "metric_projection_sha256": (
        "3317901c87239b5bdced2516dd749b39c1cf05d42daf7269ab3f675585e84cbc"
    ),
}
_MODEL = {
    "name": "yolo11n.pt",
    "sha256": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
}
_FROZEN_TEST_ASSETS = {
    "Set02": {
        "video": (
            "Set02_video01.h264",
            "1VLA-zGKn7RNltJlBCtCMUBJkq5Hy6iaW",
            953_948_160,
            "d9f1351a5de33b9ed864aa30f8632f67",
        ),
        "xml": (
            "Set02_video01.xml",
            "19h9-A2VXJ0umjpvUoflsR_ilo_shIRoy",
            46_648,
            "054caa13af8aa92f9eb07341f1c15306",
        ),
    },
    "Set04": {
        "video": (
            "Set04_video01.h264",
            "1_uMleL5CzJjSi8AxfUNit5XaYZQMGB6G",
            1_563_146_240,
            "651b4de6807c5dee042abaae1142a926",
        ),
        "xml": (
            "Set04_video01.xml",
            "1BoBrY1YqzPxjU_GDia5VjiRAvoJu8xDh",
            73_890,
            "eaaf79f0e49f3c5e8830a5ff7852b41e",
        ),
    },
    "Set05": {
        "video": (
            "Set05_video01.h264",
            "1A7tl4BpDA35dXPYamEX-wxXCYDpCAE3-",
            2_568_030_827,
            "dc68f2cd1905ef1ea4ea49a55d001344",
        ),
        "xml": (
            "Set05_video01.xml",
            "1t8fiEiwA0pLayGSYrmjwCoo7SSsjHaAc",
            184_566,
            "76ca3c429f0a1f06c13d0bddac048969",
        ),
    },
}
_PRE_ACCESS_POLICY = "recompute_and_verify_on_current_clean_commit_before_first_access"
_PRE_ACCESS_RECEIPT = {
    "path": "data/outputs/evidence/utfpr/locked_test/pre_access_freeze_v2.yaml",
    "policy": _PRE_ACCESS_POLICY,
}
_PRE_ACCESS_READINESS_REPORT = {
    "path": "data/outputs/evidence/utfpr/locked_test/pre_access_readiness_v2.json",
    "policy": _PRE_ACCESS_POLICY,
}
_METRIC_PROJECTION_SOURCE = {
    "source_path": "data/tests/utfpr_metric_observation_cache_v1.yaml",
    "source_raw_sha256": "3317901c87239b5bdced2516dd749b39c1cf05d42daf7269ab3f675585e84cbc",
}
_METRIC_PROJECTION = {
    "contact_point_mode": "bbox_inset",
    "vertical_inset_ratio": 0.0,
    "base_sigma_ratio": 0.025,
    "minimum_sigma_px": 1.0,
    "projection_contract_hash": (
        "2d16860a2ccb7ad50a092f5d00dd0d3c3fd01e0b387eb298f5338eaddf5d32bc"
    ),
    "metric_observation_projection_hashes": {
        "Set02": "9991e02822b14f5e3bea0b69242c3d548f0ea2c69695cbfae1bbb53e5f3139ac",
        "Set04": "e85b0f547745f73bd78d6a45678bcf022fc1095048f3f9937fe0eef9852abf7b",
        "Set05": "202766503b9f9e00ba73ec11464e6d65c603ddda976425361ac0512ba2b8a280",
    },
}
_GEOMETRY_PARTITIONS = {
    "Set02": ("Set02a", "Set02b"),
    "Set04": ("Set04",),
    "Set05": ("Set05",),
}
_GEOMETRY_SELECTION = {
    "Set02": ("Set02a", "byte_identical_assets_lexicographic_first"),
    "Set04": ("Set04", "single_verified_partition"),
    "Set05": ("Set05", "single_verified_partition"),
}
_LANES_SHA256 = "e7e6703458a154ce4f0d6aa89f9ea981e64ee881432aa71b5a5bdf3048046e0b"
_MATRIX_SHA256 = "ed184dc3c3cf13586e1f8bd17cdc2ee7b427f2e466c5d2c69e0f334127728986"
_EVALUATION = {
    "primary_method": "interval_ols",
    "comparator": "baseline_regression",
}
_ACCEPTANCE = {
    "minimum_matched_per_set": 50,
    "minimum_total_matched": 300,
    "primary_must_not_reduce_fixed_denominator_coverage": True,
    "test_result_selection_or_retuning": "forbidden",
    "voided_attempts_are_retained": True,
}
_STRUCTURE = {
    "lane_source": "unique_non_null_v2_observation_lane",
    "min_samples": 8,
    "min_span_s": 0.4,
    "min_frame_coverage": 0.5,
    "max_source_frame_gap": 20,
    "fixed_denominator": "all_structure_eligible_events",
    "missing_prediction_policy": "rejection_or_failure_not_denominator_removal",
}
_STATISTICS = {
    "point_metrics": [
        "mae_kmh",
        "rmse_kmh",
        "median_absolute_error_kmh",
        "p95_absolute_error_kmh",
        "signed_bias_kmh",
        "within_3_kmh",
        "within_5_kmh",
        "within_10_kmh",
        "fixed_denominator_coverage",
    ],
    "interval_metrics": [
        "p50_coverage",
        "p90_coverage",
        "mean_interval_width_kmh",
        "uncertainty_to_rmse_ratio",
    ],
    "uncertainty_levels": [0.5, 0.9],
    "calibration_split": "Set03",
    "calibration_disclosure": "same_split_diagnostic_for_locked_test_application",
    "block_seconds": 60,
    "block_summary": "macro_average",
    "stratification_dimensions": ["test_set", "lane_id", "distance", "track_age"],
    "cluster_bootstrap_iterations": 10_000,
    "cluster_bootstrap_seed": 0,
    "report_sample_count_for_every_metric": True,
}


@dataclass(frozen=True)
class LockedAssetBinding:
    asset_id: str
    file_id: str
    size_bytes: int
    drive_md5: str


@dataclass(frozen=True)
class LockedGeometryBinding:
    verified_partitions: tuple[str, ...]
    projection_partition: str
    selection_rule: str
    partitions: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class LockedIntervalExecutionContract:
    schema_version: int
    protocol_id: str
    dataset_id: str
    run_id: str
    output_path: Path
    output_policy: str
    readiness_protocol_contract_sha256: str
    readiness_protocol_source_sha256: str
    pre_access_receipt_path: Path
    pre_access_readiness_report_path: Path
    pre_access_policy: str
    candidate_config_path: Path
    candidate_config_sha256: str
    set01_candidate_metrics_sha256: str
    set03_interval_calibration_sha256: str
    config_hashes: Mapping[str, str]
    metric_projection_source_path: Path
    metric_projection_source_raw_sha256: str
    metric_projection: Mapping[str, object]
    model_name: str
    model_sha256: str
    test_sets: Mapping[str, Mapping[str, LockedAssetBinding]]
    geometry: Mapping[str, LockedGeometryBinding]
    primary_method: str
    comparator: str
    acceptance: Mapping[str, object]
    structure: Mapping[str, object]
    statistics: Mapping[str, object]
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
    ) -> LockedIntervalExecutionContract:
        if expected_source_hash is not None:
            _sha256(expected_source_hash, "expected_source_hash")
        try:
            source_path, source = _read_regular_file_without_symlinks(path)
        except OSError as exc:
            raise ValueError(f"invalid locked interval execution YAML: {path}") from exc
        source_hash = hashlib.sha256(source).hexdigest()
        if expected_source_hash is not None and source_hash != expected_source_hash:
            raise ValueError("locked interval execution source hash mismatch")
        try:
            payload = _mapping(
                yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
                "locked interval execution",
            )
        except (UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"invalid locked interval execution YAML: {path}") from exc
        _exact_fields(payload, _TOP_LEVEL_FIELDS, "locked interval execution")
        contract = _mapping(payload["locked_interval_execution"], "execution contract")
        _exact_fields(contract, _CONTRACT_FIELDS, "execution contract")
        contract_hash = _sha256(payload["contract_sha256"], "contract_sha256")
        if contract_hash != canonical_hash(contract):
            raise ValueError("contract_sha256 mismatch")

        schema_version = _positive_integer(contract["schema_version"], "schema_version")
        if schema_version != 1:
            raise ValueError("schema_version must be integer 1")
        protocol_id = _text(contract["protocol_id"], "protocol_id")
        if protocol_id != "utfpr_locked_interval_execution_v1":
            raise ValueError("protocol_id must be utfpr_locked_interval_execution_v1")
        dataset_id = _text(contract["dataset_id"], "dataset_id")
        if dataset_id != "utfpr":
            raise ValueError("dataset_id must be utfpr")
        run_id = _text(contract["run_id"], "run_id")
        if run_id != "utfpr-locked-interval-test-v1":
            raise ValueError("run_id must be utfpr-locked-interval-test-v1")

        output_path = _text(contract["output_path"], "output_path")
        if output_path != _OUTPUT_PATH:
            raise ValueError(f"output_path must be {_OUTPUT_PATH}")
        output_policy = _text(contract["output_policy"], "output_policy")
        if output_policy != _OUTPUT_POLICY:
            raise ValueError(f"output_policy must be {_OUTPUT_POLICY}")

        readiness = _frozen_section(contract["readiness"], _READINESS, "readiness")
        pre_access_receipt = _frozen_artifact(
            contract["pre_access_receipt"],
            _PRE_ACCESS_RECEIPT,
            "pre_access_receipt",
        )
        pre_access_report = _frozen_artifact(
            contract["pre_access_readiness_report"],
            _PRE_ACCESS_READINESS_REPORT,
            "pre_access_readiness_report",
        )
        candidate = _frozen_section(contract["candidate"], _CANDIDATE, "candidate")
        config_hashes = _hash_mapping(
            contract["config_hashes"],
            _CONFIG_HASHES,
            "config hashes",
        )
        metric_projection = _mapping(contract["metric_projection"], "metric projection")
        _exact_fields(
            metric_projection,
            _METRIC_PROJECTION_FIELDS,
            "metric projection",
        )
        projection_source = {key: metric_projection[key] for key in _METRIC_PROJECTION_SOURCE}
        if canonical_hash(projection_source) != canonical_hash(_METRIC_PROJECTION_SOURCE):
            raise ValueError("metric projection source differs from frozen contract")
        if projection_source["source_raw_sha256"] != config_hashes["metric_projection_sha256"]:
            raise ValueError("metric projection source hash differs from config_hashes")
        projection_parameters = _frozen_section(
            metric_projection["parameters"],
            _METRIC_PROJECTION,
            "metric projection parameters",
        )
        model = _frozen_section(contract["model"], _MODEL, "model")
        model_name = _text(model["name"], "model name")

        evaluation = _frozen_section(contract["evaluation"], _EVALUATION, "evaluation")
        acceptance = _frozen_section(contract["acceptance"], _ACCEPTANCE, "acceptance")
        structure = _frozen_section(contract["structure"], _STRUCTURE, "structure")
        statistics = _frozen_section(contract["statistics"], _STATISTICS, "statistics")
        minimum_per_set = _positive_integer(
            acceptance["minimum_matched_per_set"],
            "minimum_matched_per_set",
        )
        minimum_total = _positive_integer(
            acceptance["minimum_total_matched"],
            "minimum_total_matched",
        )

        return cls(
            schema_version=schema_version,
            protocol_id=protocol_id,
            dataset_id=dataset_id,
            run_id=run_id,
            output_path=Path(output_path),
            output_policy=output_policy,
            readiness_protocol_contract_sha256=_sha256(
                readiness["protocol_contract_sha256"],
                "readiness protocol contract_sha256",
            ),
            readiness_protocol_source_sha256=_sha256(
                readiness["protocol_source_sha256"],
                "readiness protocol source_sha256",
            ),
            pre_access_receipt_path=Path(str(pre_access_receipt["path"])),
            pre_access_readiness_report_path=Path(str(pre_access_report["path"])),
            pre_access_policy=str(pre_access_receipt["policy"]),
            candidate_config_path=Path(
                _text(candidate["set03_config_path"], "Set03 candidate config path")
            ),
            candidate_config_sha256=_sha256(
                candidate["set03_config_sha256"],
                "Set03 candidate config_sha256",
            ),
            set01_candidate_metrics_sha256=_sha256(
                candidate["set01_candidate_metrics_sha256"],
                "Set01 candidate metrics_sha256",
            ),
            set03_interval_calibration_sha256=_sha256(
                candidate["set03_interval_calibration_sha256"],
                "Set03 interval calibration_sha256",
            ),
            config_hashes=config_hashes,
            metric_projection_source_path=Path(str(projection_source["source_path"])),
            metric_projection_source_raw_sha256=_sha256(
                projection_source["source_raw_sha256"],
                "metric projection source_raw_sha256",
            ),
            metric_projection=projection_parameters,
            model_name=model_name,
            model_sha256=_sha256(model["sha256"], "model sha256"),
            test_sets=_test_set_bindings(contract["test_sets"]),
            geometry=_geometry(contract["geometry"]),
            primary_method=str(evaluation["primary_method"]),
            comparator=str(evaluation["comparator"]),
            acceptance=acceptance,
            structure=structure,
            statistics=statistics,
            minimum_matched_per_set=minimum_per_set,
            minimum_total_matched=minimum_total,
            contract_sha256=contract_hash,
            source_path=source_path,
            source_hash=source_hash,
        )


def validate_locked_execution_contract(
    contract: LockedIntervalExecutionContract,
) -> LockedIntervalExecutionContract:
    """Re-read and bind a contract to its canonical, hashed YAML source."""
    if not isinstance(contract, LockedIntervalExecutionContract):
        raise TypeError("contract must be a LockedIntervalExecutionContract")
    try:
        canonical = LockedIntervalExecutionContract.from_yaml(
            contract.source_path,
            expected_source_hash=contract.source_hash,
        )
    except (OSError, ValueError) as exc:
        raise ValueError("locked execution contract provenance validation failed") from exc
    if (
        canonical != contract
        or canonical.source_path != Path(os.path.abspath(contract.source_path))
        or canonical.source_hash != contract.source_hash
    ):
        raise ValueError("locked execution contract provenance does not match canonical YAML")
    return canonical


def _hash_mapping(
    value: object,
    expected: Mapping[str, object],
    label: str,
) -> Mapping[str, str]:
    mapping = _frozen_section(value, expected, label)
    return MappingProxyType(
        {field_name: _sha256(mapping[field_name], field_name) for field_name in expected}
    )


def _frozen_artifact(
    value: object,
    expected: Mapping[str, object],
    label: str,
) -> Mapping[str, object]:
    artifact = _frozen_section(value, expected, label)
    _text(artifact["path"], f"{label} path")
    _text(artifact["policy"], f"{label} policy")
    return artifact


def _test_set_bindings(
    value: object,
) -> Mapping[str, Mapping[str, LockedAssetBinding]]:
    sets = _mapping(value, "test_sets")
    _exact_fields(sets, frozenset(_TEST_SETS), "test_sets")
    result: dict[str, Mapping[str, LockedAssetBinding]] = {}
    for set_id in _TEST_SETS:
        assets = _mapping(sets[set_id], f"{set_id} assets")
        _exact_fields(assets, frozenset(_ASSET_ROLES), f"{set_id} assets")
        bindings: dict[str, LockedAssetBinding] = {}
        for role in _ASSET_ROLES:
            binding = _mapping(assets[role], f"{set_id} {role}")
            _exact_fields(binding, _ASSET_FIELDS, f"{set_id} {role}")
            suffix = "h264" if role == "video" else "xml"
            asset_id = _text(binding["asset_id"], f"{set_id} {role} asset_id")
            file_id = _text(binding["file_id"], f"{set_id} {role} file_id")
            if asset_id != f"{set_id}_video01.{suffix}":
                raise ValueError(f"{set_id} {role} asset_id differs from frozen asset")
            bindings[role] = LockedAssetBinding(
                asset_id=asset_id,
                file_id=file_id,
                size_bytes=_positive_integer(
                    binding["size_bytes"],
                    f"{set_id} {role} size_bytes",
                ),
                drive_md5=_drive_md5(binding["drive_md5"], f"{set_id} {role} drive_md5"),
            )
            expected = _FROZEN_TEST_ASSETS[set_id][role]
            actual = (
                bindings[role].asset_id,
                bindings[role].file_id,
                bindings[role].size_bytes,
                bindings[role].drive_md5,
            )
            if actual != expected:
                raise ValueError(f"{set_id} {role} differs from frozen asset metadata")
        result[set_id] = MappingProxyType(bindings)
    return MappingProxyType(result)


def _drive_md5(value: object, label: str) -> str:
    digest = _text(value, label)
    if len(digest) != 32 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{label} must be a lowercase Drive MD5 digest")
    return digest


def _geometry(value: object) -> Mapping[str, LockedGeometryBinding]:
    sets = _mapping(value, "geometry")
    _exact_fields(sets, frozenset(_GEOMETRY_PARTITIONS), "geometry")
    result: dict[str, LockedGeometryBinding] = {}
    for set_id, expected_partitions in _GEOMETRY_PARTITIONS.items():
        geometry = _mapping(sets[set_id], f"{set_id} geometry")
        _exact_fields(geometry, _GEOMETRY_FIELDS, f"{set_id} geometry")
        verified = geometry["verified_partitions"]
        if not isinstance(verified, list) or tuple(verified) != expected_partitions:
            raise ValueError(f"{set_id} verified_partitions differ from frozen contract")
        projection_partition, selection_rule = _GEOMETRY_SELECTION[set_id]
        if geometry["projection_partition"] != projection_partition:
            raise ValueError(f"{set_id} projection_partition differs from frozen contract")
        if geometry["selection_rule"] != selection_rule:
            raise ValueError(f"{set_id} selection_rule differs from frozen contract")
        partitions = _mapping(geometry["partitions"], f"{set_id} geometry partitions")
        _exact_fields(
            partitions,
            frozenset(expected_partitions),
            f"{set_id} geometry partitions",
        )
        frozen_partitions: dict[str, Mapping[str, str]] = {}
        for partition in expected_partitions:
            hashes = _mapping(partitions[partition], f"{partition} geometry hashes")
            _exact_fields(hashes, _GEOMETRY_HASH_FIELDS, f"{partition} geometry hashes")
            frozen_partitions[partition] = MappingProxyType(
                {
                    "lanes_sha256": _sha256(
                        hashes["lanes_sha256"],
                        f"{partition} lanes_sha256",
                    ),
                    "matrix_sha256": _sha256(
                        hashes["matrix_sha256"],
                        f"{partition} matrix_sha256",
                    ),
                }
            )
        if set_id == "Set02" and (
            dict(frozen_partitions["Set02a"]) != dict(frozen_partitions["Set02b"])
        ):
            raise ValueError("Set02 geometry partitions must be byte-identical")
        for partition, hashes in frozen_partitions.items():
            if hashes["lanes_sha256"] != _LANES_SHA256 or hashes["matrix_sha256"] != _MATRIX_SHA256:
                raise ValueError(f"{partition} differs from frozen public geometry assets")
        result[set_id] = LockedGeometryBinding(
            verified_partitions=expected_partitions,
            projection_partition=projection_partition,
            selection_rule=selection_rule,
            partitions=MappingProxyType(frozen_partitions),
        )
    return MappingProxyType(result)


def _frozen_section(
    value: object,
    expected: Mapping[str, object],
    label: str,
) -> Mapping[str, object]:
    mapping = _mapping(value, label)
    _exact_fields(mapping, frozenset(expected), label)
    if canonical_hash(mapping) != canonical_hash(expected):
        raise ValueError(f"{label} differs from frozen contract")
    return _freeze_mapping(mapping)
