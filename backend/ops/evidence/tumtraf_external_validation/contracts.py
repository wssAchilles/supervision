from __future__ import annotations

import hashlib
import json
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

_SOURCE_COMMIT = "b3177e0c02b75a87ebd80bc4bc501c1035c42b1c"
_CANDIDATE_NAMESPACE = "utfpr_h5_interval_regression_v1"
_CANDIDATE_GRID_HASH = "d99af01740d9cd127a2175689c9d59b8a4ba33febc06152acbe0614d697b07bf"
_RETAINED_WINNER = "interval_ols_stage_isolated"
_RETAINED_CONTRACT_HASH = "6fac6d9cf7d076dbc974c458c553693a15d1dc2c0b9f8a1d979b98cab2a83710"
_OUTPUT_PATH = "data/outputs/evidence/tumtraf/r2_s1_retained_ols_external_validation_v1"
_HANDOFF_PATHS = {
    "manifest_path": "data/outputs/evidence/utfpr/set01_h5_interval_regression_v1/manifest.json",
    "ledger_path": "data/outputs/evidence/utfpr/set01_h5_interval_regression_v1/ledger.json",
    "drive_receipt_path": "data/tests/utfpr_h5_set01_drive_archive_receipt_v1.json",
}
_TOP_LEVEL_FIELDS = frozenset(
    {
        "schema_version",
        "config_kind",
        "dataset_id",
        "subset",
        "split",
        "source_artifact_contract",
        "h5_handoff",
        "method_contract",
        "upstream_runtime",
        "geometry_freeze_protocol",
        "camera_execution_protocol",
        "reference_protocol",
        "prediction_reference_separation",
        "evaluation_protocol",
        "access_policy",
        "drive_policy",
        "stop_protocol",
        "output_path",
    }
)
_EXPECTED_SOURCE_ARTIFACT = {
    "source_subset": "R2_S1",
    "pilot_config": {
        "path": "data/tests/tumtraf_r2_s1_pilot.yaml",
        "sha256": "c66239e28d70ff18fed7e4c1707baf322907151b8d1041e486256612a2d04838",
    },
    "asset_manifest": {
        "path": "data/tests/thesis_datasets.yaml",
        "sha256": "beb22b31d0bd8f25382edb98b3fbc7b112c3a011fe416726b26d769723e26031",
    },
    "asset": {
        "id": "a9_dataset_r02_s01.zip",
        "name": "a9_dataset_r02_s01.zip",
        "drive_file_id": "1mFAoJ9aSba3c9Q2w_WhGwhB5qPb3YP8Y",
        "size_bytes": 841710200,
        "drive_md5": "ecf5821be5baf8845223c128803ceb0e",
        "sha256": "38ec70cb5efd12a948179dd7fb1595bf3328072666e0e671f90702bd5500eda5",
        "role": "lidar_annotation_derived_reference",
        "split": "external_validation",
    },
    "expected_extraction_root_relpath": "tumtraf/R2/R2_S1/a9_dataset_r02_s01",
    "historical_reference_inventory": {
        "manifest_path": (
            "data/outputs/evidence/tumtraf/r2_s1_reference_inventory_v3/manifest.json"
        ),
        "manifest_sha256": ("9b31820ed68878c796e59bccc3fd3e86a54cb9fc7b0f23b8f387fc6caf6d7ec2"),
        "inventory_hash": ("954cf6236cc6991a3812ab5c58cd08291b0b7b8ef78fa3100b26db8b2cd9cf4f"),
    },
    "camera_linkage_audit": {
        "path": "data/outputs/evidence/tumtraf/r2_s1_camera_linkage_audit_v4.json",
        "sha256": "bbcacb53c615dbb4d64986a2c673173f6ef41518d9c10989efb850ebeac69072",
    },
}
_EXPECTED_HANDOFF = {
    **_HANDOFF_PATHS,
    "source_commit": _SOURCE_COMMIT,
    "candidate_namespace": _CANDIDATE_NAMESPACE,
    "candidate_grid_hash": _CANDIDATE_GRID_HASH,
    "promotion_status": "not_admitted",
    "retained_winner_candidate_id": _RETAINED_WINNER,
    "retained_winner_contract_hash": _RETAINED_CONTRACT_HASH,
    "may_trigger_set03": False,
}
_HANDOFF_HASH_FIELDS = frozenset({"manifest_sha256", "ledger_sha256", "drive_receipt_sha256"})
_EXPECTED_METHOD = {
    "external_method_name": "retained_method_core_identity_external_transform",
    "retained_core_method": _RETAINED_WINNER,
    "interval_method": "ols",
    "raw_estimator": "interval_longitudinal_regression",
    "structural_conditions": {
        "min_samples": 8,
        "min_span_s": 0.4,
        "min_frame_coverage": 0.5,
        "max_source_frame_gap": 20,
    },
    "timestamp_policy": "actual_camera_timestamp",
    "affine_policy": "identity_no_reference_fit",
    "affine_slope": 1.0,
    "affine_offset_kmh": 0.0,
    "truth_refit_permitted": False,
    "parameter_tuning_permitted": False,
    "h5_readmission_permitted": False,
    "may_update_utfpr_parameters": False,
    "set03_trigger_permitted": False,
    "interval_claim": "unavailable_no_external_recalibration",
}
_EXPECTED_UPSTREAM_RUNTIME = {
    "model_path": "yolo11n.pt",
    "model_sha256": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "device": "mps",
    "detector_confidence": 0.25,
    "detector_iou": 0.45,
    "allowed_class_ids": [2, 3, 5, 7],
    "tracker": "ByteTrack",
    "tracker_parameter_policy": "supervision_bytetrack_defaults",
    "tracker_parameter_overrides": {},
    "timestamp_policy": "actual_camera_timestamp",
    "fps_override_permitted": False,
}
_EXPECTED_GEOMETRY_FREEZE = {
    "receipt_path": "data/tests/tumtraf_r2_s1_official_static_geometry_freeze_receipt_v1.json",
    "receipt_required_before_phase_a": True,
    "receipt_verification_stage": "external_prediction_preflight",
    "geometry_source": "official_static_geometry",
    "road_plane_bound_by_receipt": True,
    "longitudinal_axis_bound_by_receipt": True,
    "road_plane_value_in_this_contract": None,
    "longitudinal_axis_value_in_this_contract": None,
    "reference_trajectory_may_define_geometry": False,
}
_EXPECTED_CAMERA_EXECUTION = {
    "camera_streams": [
        "s110_camera_basler_south1_8mm",
        "s110_camera_basler_south2_8mm",
    ],
    "execution_policy": "independent_per_camera_stream",
    "timestamp_policy": "actual_camera_timestamp_per_stream",
    "cross_camera_track_fusion_permitted": False,
    "lidar_time_offset_allowed_for_prediction": False,
    "lidar_offset_allowed_for_prediction_filtering": False,
    "reference_alignment_stage": "after_camera_prediction_seal",
}
_EXPECTED_REFERENCE = {
    "role": "lidar_annotation_trajectory_derived_reference",
    "direct_ground_truth": False,
    "reference_wording_en": (
        "reference speed derived from TUMTraf R2 LiDAR-annotated 3D trajectories"
    ),
    "reference_wording_zh": "由 TUMTraf R2 LiDAR 三维标注轨迹导出的参考速度",
    "within_track_sigma_role": "descriptive_dispersion_not_truth_uncertainty",
    "min_reference_count": 30,
}
_EXPECTED_SEPARATION = {
    "prediction_source": "camera_detector_bytetrack_official_static_geometry",
    "camera_only_prediction_seal_required": True,
    "seal_before_reference_access": True,
    "reference_values_allowed_during_prediction": False,
    "reference_speed_allowed_for_association": False,
    "reference_speed_allowed_for_eligibility": False,
    "official_static_geometry_only": True,
}
_EXPECTED_EVALUATION = {
    "fixed_reference_denominator": True,
    "min_point_success": 30,
    "point_metrics": [
        "mae_kmh",
        "rmse_kmh",
        "median_ae_kmh",
        "p95_ae_kmh",
        "signed_bias_kmh",
    ],
    "interval_metrics_permitted": False,
    "bootstrap_cluster": "sixty_second_time_block",
    "bootstrap_iterations": 10000,
    "bootstrap_seed": 0,
    "minimum_nonempty_blocks_for_ci": 4,
    "duration_strata_s": [1.0, 2.0],
    "association_audit_count_per_subset": 10,
    "external_results_may_select_parameters": False,
    "cross_dataset_mae_pooling_permitted": False,
}
_EXPECTED_ACCESS = {
    "allowed_tumtraf_subset": "R2_S1",
    "set03_access_permitted": False,
    "set02_set04_set05_access_permitted": False,
    "locked_test_access_permitted": False,
    "r0_r1_speed_validation_permitted": False,
}
_EXPECTED_DRIVE = {
    "raw_asset_kinds": ["zip", "camera_images", "openlabel_json"],
    "raw_asset_protection_scope": "local_and_drive",
    "raw_assets_read_only": True,
    "raw_asset_overwrite_permitted": False,
    "raw_asset_move_permitted": False,
    "raw_asset_delete_permitted": False,
    "derived_archive_create_permitted": True,
    "derived_archive_upload_permitted": True,
    "derived_archive_download_permitted": True,
    "derived_archive_overwrite_permitted": True,
}
_EXPECTED_STOP = {
    "insufficient_reference_or_match_status": "insufficient_external_cohort",
    "association_audit_failure_status": "void_association_failure",
    "numerical_failure_status": "external_negative_result",
    "external_failure_may_change_retained_winner": False,
    "external_result_may_re_admit_h5": False,
    "output_publish_policy": "no_replace",
}


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> object:
    result: dict[str, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ValueError("TUMTraf external config keys must be strings")
        if key in result:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class TumtrafExternalValidationConfig:
    config_path: Path
    config_sha256: str
    repo_root: Path
    schema_version: int
    config_kind: str
    dataset_id: str
    subset: str
    split: str
    source_artifact_contract: Mapping[str, object]
    h5_handoff: Mapping[str, object]
    method_contract: Mapping[str, object]
    upstream_runtime: Mapping[str, object]
    geometry_freeze_protocol: Mapping[str, object]
    camera_execution_protocol: Mapping[str, object]
    reference_protocol: Mapping[str, object]
    prediction_reference_separation: Mapping[str, object]
    evaluation_protocol: Mapping[str, object]
    access_policy: Mapping[str, object]
    drive_policy: Mapping[str, object]
    stop_protocol: Mapping[str, object]
    output_path: Path


@dataclass(frozen=True)
class VerifiedH5Handoff:
    manifest_sha256: str
    ledger_sha256: str
    drive_receipt_sha256: str
    source_commit: str
    candidate_namespace: str
    candidate_grid_hash: str
    retained_winner_candidate_id: str
    retained_winner_contract_hash: str


def load_tumtraf_external_validation_config(
    config_path: Path,
    repo_root: Path,
) -> TumtrafExternalValidationConfig:
    _reject_symbolic_link_components(config_path)
    source = config_path.read_bytes()
    try:
        payload = _mapping(
            yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
            "TUMTraf external validation config",
        )
    except yaml.YAMLError as exc:
        raise ValueError("invalid TUMTraf external validation YAML") from exc
    if set(payload) != _TOP_LEVEL_FIELDS:
        raise ValueError("TUMTraf external config fields differ from schema version 1")
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 1
        or payload.get("config_kind") != "tumtraf_r2_s1_retained_ols_external_validation"
        or payload.get("dataset_id") != "tumtraf"
        or payload.get("subset") != "R2_S1"
        or payload.get("split") != "external_validation"
    ):
        raise ValueError("TUMTraf external config accepts only schema 1 R2_S1 external validation")

    source_artifact = _validated_section(
        payload,
        "source_artifact_contract",
        _EXPECTED_SOURCE_ARTIFACT,
    )
    handoff = _section(payload, "h5_handoff", {*_EXPECTED_HANDOFF, *_HANDOFF_HASH_FIELDS})
    for field_name, expected in _EXPECTED_HANDOFF.items():
        if not _exact_equal(handoff.get(field_name), expected):
            raise ValueError(f"H5 handoff {field_name} differs from the frozen contract")
    for field_name in _HANDOFF_HASH_FIELDS:
        _require_sha256(handoff.get(field_name), field_name)
    method = _validated_section(payload, "method_contract", _EXPECTED_METHOD)
    upstream = _validated_section(payload, "upstream_runtime", _EXPECTED_UPSTREAM_RUNTIME)
    geometry = _validated_section(
        payload,
        "geometry_freeze_protocol",
        _EXPECTED_GEOMETRY_FREEZE,
    )
    camera = _validated_section(
        payload,
        "camera_execution_protocol",
        _EXPECTED_CAMERA_EXECUTION,
    )
    reference = _validated_section(payload, "reference_protocol", _EXPECTED_REFERENCE)
    separation = _validated_section(
        payload,
        "prediction_reference_separation",
        _EXPECTED_SEPARATION,
    )
    evaluation = _validated_section(payload, "evaluation_protocol", _EXPECTED_EVALUATION)
    access = _validated_section(payload, "access_policy", _EXPECTED_ACCESS)
    drive = _validated_section(payload, "drive_policy", _EXPECTED_DRIVE)
    stop = _validated_section(payload, "stop_protocol", _EXPECTED_STOP)
    if payload.get("output_path") != _OUTPUT_PATH:
        raise ValueError("TUMTraf external output path differs from the frozen contract")

    return TumtrafExternalValidationConfig(
        config_path=config_path,
        config_sha256=hashlib.sha256(source).hexdigest(),
        repo_root=repo_root,
        schema_version=1,
        config_kind="tumtraf_r2_s1_retained_ols_external_validation",
        dataset_id="tumtraf",
        subset="R2_S1",
        split="external_validation",
        source_artifact_contract=_freeze_mapping(source_artifact),
        h5_handoff=_freeze_mapping(handoff),
        method_contract=_freeze_mapping(method),
        upstream_runtime=_freeze_mapping(upstream),
        geometry_freeze_protocol=_freeze_mapping(geometry),
        camera_execution_protocol=_freeze_mapping(camera),
        reference_protocol=_freeze_mapping(reference),
        prediction_reference_separation=_freeze_mapping(separation),
        evaluation_protocol=_freeze_mapping(evaluation),
        access_policy=_freeze_mapping(access),
        drive_policy=_freeze_mapping(drive),
        stop_protocol=_freeze_mapping(stop),
        output_path=repo_root / _OUTPUT_PATH,
    )


def verify_h5_retained_winner_handoff(
    config: TumtrafExternalValidationConfig,
) -> VerifiedH5Handoff:
    if not isinstance(config, TumtrafExternalValidationConfig):
        raise TypeError("config must be TumtrafExternalValidationConfig")
    handoff = config.h5_handoff
    artifacts: dict[str, Mapping[str, object]] = {}
    for name in ("manifest", "ledger", "drive_receipt"):
        path = _verified_h5_path(config.repo_root, _text(handoff, f"{name}_path"))
        source = path.read_bytes()
        actual_sha256 = hashlib.sha256(source).hexdigest()
        if actual_sha256 != _text(handoff, f"{name}_sha256"):
            raise ValueError(f"H5 {name} SHA256 mismatch")
        artifacts[name] = _json_mapping(source, f"H5 {name}")

    manifest = artifacts["manifest"]
    ledger = artifacts["ledger"]
    receipt = artifacts["drive_receipt"]
    _require_subset(
        manifest,
        {
            "schema_version": 1,
            "artifact_kind": "utfpr_set01_h5_interval_regression",
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "split": "dev",
            "candidate_namespace": _CANDIDATE_NAMESPACE,
            "candidate_grid_hash": _CANDIDATE_GRID_HASH,
            "promotion_status": "not_admitted",
            "retained_winner_candidate_id": _RETAINED_WINNER,
            "retained_winner_contract_hash": _RETAINED_CONTRACT_HASH,
            "set03_accessed": False,
            "set02_set04_set05_accessed": False,
        },
        "H5 manifest semantics",
    )
    provenance = _mapping(manifest.get("repository_provenance"), "H5 repository provenance")
    _require_subset(
        provenance,
        {"git_commit": _SOURCE_COMMIT, "git_dirty": False},
        "H5 repository provenance",
    )
    _require_subset(
        ledger,
        {
            "schema_version": 1,
            "artifact_kind": "utfpr_set01_h5_interval_regression_ledger",
            "candidate_grid_hash": _CANDIDATE_GRID_HASH,
            "promotion_status": "not_admitted",
            "retained_winner_candidate_id": _RETAINED_WINNER,
            "retained_winner_contract_hash": _RETAINED_CONTRACT_HASH,
            "may_trigger_set03": False,
        },
        "H5 ledger semantics",
    )
    output_hashes = _mapping(manifest.get("output_hashes"), "H5 manifest output hashes")
    if output_hashes.get("ledger.json") != _text(handoff, "ledger_sha256"):
        raise ValueError("H5 manifest does not bind the configured ledger SHA256")
    _require_subset(
        receipt,
        {
            "schema_version": 1,
            "artifact_kind": "utfpr_h5_set01_drive_archive_receipt",
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "source_commit": _SOURCE_COMMIT,
            "promotion_status": "not_admitted",
            "retained_winner_candidate_id": _RETAINED_WINNER,
            "may_trigger_set03": False,
            "remote_verification_status": "passed",
            "download_verification": "size_drive_md5_and_sha256_passed",
            "original_video_or_xml_touched": False,
            "set02_set03_set04_set05_touched": False,
        },
        "H5 Drive receipt semantics",
    )
    return VerifiedH5Handoff(
        manifest_sha256=_text(handoff, "manifest_sha256"),
        ledger_sha256=_text(handoff, "ledger_sha256"),
        drive_receipt_sha256=_text(handoff, "drive_receipt_sha256"),
        source_commit=_SOURCE_COMMIT,
        candidate_namespace=_CANDIDATE_NAMESPACE,
        candidate_grid_hash=_CANDIDATE_GRID_HASH,
        retained_winner_candidate_id=_RETAINED_WINNER,
        retained_winner_contract_hash=_RETAINED_CONTRACT_HASH,
    )


def _section(
    payload: Mapping[str, object],
    name: str,
    expected_fields: set[str] | frozenset[str],
) -> dict[str, object]:
    section = dict(_mapping(payload.get(name), name))
    if set(section) != set(expected_fields):
        raise ValueError(f"{name} fields differ from the frozen contract")
    return section


def _validated_section(
    payload: Mapping[str, object],
    name: str,
    expected: Mapping[str, object],
) -> dict[str, object]:
    section = _section(payload, name, set(expected))
    if not _exact_equal(section, dict(expected)):
        raise ValueError(f"{name} differs from the frozen contract")
    return section


def _require_subset(
    actual: Mapping[str, object],
    expected: Mapping[str, object],
    label: str,
) -> None:
    if any(
        key not in actual or not _exact_equal(actual[key], value) for key, value in expected.items()
    ):
        raise ValueError(f"{label} differ from the frozen handoff")


def _verified_h5_path(repo_root: Path, raw: str) -> Path:
    if raw not in _HANDOFF_PATHS.values():
        raise ValueError("H5 handoff path differs from the frozen contract")
    relative = Path(raw)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("H5 handoff path must be relative and traversal-free")
    current = repo_root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("H5 handoff path must not contain symbolic links")
    if not current.is_file() or stat.S_ISLNK(current.stat().st_mode):
        raise ValueError("H5 handoff artifact must be a regular file")
    return current


def _json_mapping(source: bytes, label: str) -> Mapping[str, object]:
    try:
        return _mapping(
            json.loads(source.decode("utf-8"), object_pairs_hook=_reject_duplicate_json_keys),
            label,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is invalid JSON") from exc


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must be strings")
    return value


def _text(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be non-empty text")
    return value


def _require_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256")


def _exact_equal(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        return set(actual) == set(expected) and all(
            _exact_equal(actual[key], expected[key]) for key in expected
        )
    if isinstance(expected, list):
        assert isinstance(actual, list)
        return len(actual) == len(expected) and all(
            _exact_equal(actual_item, expected_item)
            for actual_item, expected_item in zip(actual, expected, strict=True)
        )
    return actual == expected


def _reject_symbolic_link_components(path: Path) -> None:
    if ".." in path.parts:
        raise ValueError("config_path must not contain parent traversal")
    absolute_path = path if path.is_absolute() else Path.cwd() / path
    for component in (*reversed(absolute_path.parents), absolute_path):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode):
            raise ValueError("config_path must not contain a symbolic link")


def _freeze_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value
