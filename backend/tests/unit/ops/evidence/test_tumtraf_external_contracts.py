from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
import yaml
from ops.evidence.tumtraf_external_validation.contracts import (
    TumtrafExternalValidationConfig,
    load_tumtraf_external_validation_config,
    verify_h5_retained_winner_handoff,
)

_SOURCE_COMMIT = "b3177e0c02b75a87ebd80bc4bc501c1035c42b1c"
_RETAINED_CONTRACT_HASH = "6fac6d9cf7d076dbc974c458c553693a15d1dc2c0b9f8a1d979b98cab2a83710"
_GRID_HASH = "d99af01740d9cd127a2175689c9d59b8a4ba33febc06152acbe0614d697b07bf"
_REPO_ROOT = Path(__file__).resolve().parents[5]


def _payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "config_kind": "tumtraf_r2_s1_retained_ols_external_validation",
        "dataset_id": "tumtraf",
        "subset": "R2_S1",
        "split": "external_validation",
        "source_artifact_contract": {
            "source_subset": "R2_S1",
            "pilot_config": {
                "path": "data/tests/tumtraf_r2_s1_pilot.yaml",
                "sha256": ("c66239e28d70ff18fed7e4c1707baf322907151b8d1041e486256612a2d04838"),
            },
            "asset_manifest": {
                "path": "data/tests/thesis_datasets.yaml",
                "sha256": ("beb22b31d0bd8f25382edb98b3fbc7b112c3a011fe416726b26d769723e26031"),
            },
            "asset": {
                "id": "a9_dataset_r02_s01.zip",
                "name": "a9_dataset_r02_s01.zip",
                "drive_file_id": "1mFAoJ9aSba3c9Q2w_WhGwhB5qPb3YP8Y",
                "size_bytes": 841710200,
                "drive_md5": "ecf5821be5baf8845223c128803ceb0e",
                "sha256": ("38ec70cb5efd12a948179dd7fb1595bf3328072666e0e671f90702bd5500eda5"),
                "role": "lidar_annotation_derived_reference",
                "split": "external_validation",
            },
            "expected_extraction_root_relpath": "tumtraf/R2/R2_S1/a9_dataset_r02_s01",
            "historical_reference_inventory": {
                "manifest_path": (
                    "data/outputs/evidence/tumtraf/r2_s1_reference_inventory_v3/manifest.json"
                ),
                "manifest_sha256": (
                    "9b31820ed68878c796e59bccc3fd3e86a54cb9fc7b0f23b8f387fc6caf6d7ec2"
                ),
                "inventory_hash": (
                    "954cf6236cc6991a3812ab5c58cd08291b0b7b8ef78fa3100b26db8b2cd9cf4f"
                ),
            },
            "camera_linkage_audit": {
                "path": ("data/outputs/evidence/tumtraf/r2_s1_camera_linkage_audit_v4.json"),
                "sha256": ("bbcacb53c615dbb4d64986a2c673173f6ef41518d9c10989efb850ebeac69072"),
            },
        },
        "h5_handoff": {
            "manifest_path": (
                "data/outputs/evidence/utfpr/set01_h5_interval_regression_v1/manifest.json"
            ),
            "manifest_sha256": "a" * 64,
            "ledger_path": (
                "data/outputs/evidence/utfpr/set01_h5_interval_regression_v1/ledger.json"
            ),
            "ledger_sha256": "b" * 64,
            "drive_receipt_path": "data/tests/utfpr_h5_set01_drive_archive_receipt_v1.json",
            "drive_receipt_sha256": "c" * 64,
            "source_commit": _SOURCE_COMMIT,
            "candidate_namespace": "utfpr_h5_interval_regression_v1",
            "candidate_grid_hash": _GRID_HASH,
            "promotion_status": "not_admitted",
            "retained_winner_candidate_id": "interval_ols_stage_isolated",
            "retained_winner_contract_hash": _RETAINED_CONTRACT_HASH,
            "may_trigger_set03": False,
        },
        "method_contract": {
            "external_method_name": "retained_method_core_identity_external_transform",
            "retained_core_method": "interval_ols_stage_isolated",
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
        },
        "upstream_runtime": {
            "model_path": "yolo11n.pt",
            "model_sha256": ("0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
            "device": "mps",
            "detector_confidence": 0.25,
            "detector_iou": 0.45,
            "allowed_class_ids": [2, 3, 5, 7],
            "tracker": "ByteTrack",
            "tracker_parameter_policy": "supervision_bytetrack_defaults",
            "tracker_parameter_overrides": {},
            "timestamp_policy": "actual_camera_timestamp",
            "fps_override_permitted": False,
        },
        "geometry_freeze_protocol": {
            "receipt_path": (
                "data/tests/tumtraf_r2_s1_official_static_geometry_freeze_receipt_v1.json"
            ),
            "receipt_required_before_phase_a": True,
            "receipt_verification_stage": "external_prediction_preflight",
            "geometry_source": "official_static_geometry",
            "road_plane_bound_by_receipt": True,
            "longitudinal_axis_bound_by_receipt": True,
            "road_plane_value_in_this_contract": None,
            "longitudinal_axis_value_in_this_contract": None,
            "reference_trajectory_may_define_geometry": False,
        },
        "camera_execution_protocol": {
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
        },
        "reference_protocol": {
            "role": "lidar_annotation_trajectory_derived_reference",
            "direct_ground_truth": False,
            "reference_wording_en": (
                "reference speed derived from TUMTraf R2 LiDAR-annotated 3D trajectories"
            ),
            "reference_wording_zh": "由 TUMTraf R2 LiDAR 三维标注轨迹导出的参考速度",
            "within_track_sigma_role": "descriptive_dispersion_not_truth_uncertainty",
            "min_reference_count": 30,
        },
        "prediction_reference_separation": {
            "prediction_source": "camera_detector_bytetrack_official_static_geometry",
            "camera_only_prediction_seal_required": True,
            "seal_before_reference_access": True,
            "reference_values_allowed_during_prediction": False,
            "reference_speed_allowed_for_association": False,
            "reference_speed_allowed_for_eligibility": False,
            "official_static_geometry_only": True,
        },
        "evaluation_protocol": {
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
        },
        "access_policy": {
            "allowed_tumtraf_subset": "R2_S1",
            "set03_access_permitted": False,
            "set02_set04_set05_access_permitted": False,
            "locked_test_access_permitted": False,
            "r0_r1_speed_validation_permitted": False,
        },
        "drive_policy": {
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
        },
        "stop_protocol": {
            "insufficient_reference_or_match_status": "insufficient_external_cohort",
            "association_audit_failure_status": "void_association_failure",
            "numerical_failure_status": "external_negative_result",
            "external_failure_may_change_retained_winner": False,
            "external_result_may_re_admit_h5": False,
            "output_publish_policy": "no_replace",
        },
        "output_path": ("data/outputs/evidence/tumtraf/r2_s1_retained_ols_external_validation_v1"),
    }


def _write_config(tmp_path: Path, payload: dict[str, Any] | None = None) -> Path:
    path = tmp_path / "tumtraf_r2_s1_external_validation_v1.yaml"
    path.write_text(yaml.safe_dump(payload or _payload(), sort_keys=False), encoding="utf-8")
    return path


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _handoff_artifacts(tmp_path: Path, payload: dict[str, Any]) -> None:
    handoff = payload["h5_handoff"]
    ledger_path = tmp_path / handoff["ledger_path"]
    ledger = {
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_h5_interval_regression_ledger",
        "candidate_grid_hash": _GRID_HASH,
        "promotion_status": "not_admitted",
        "retained_winner_candidate_id": "interval_ols_stage_isolated",
        "retained_winner_contract_hash": _RETAINED_CONTRACT_HASH,
        "may_trigger_set03": False,
    }
    handoff["ledger_sha256"] = _write_json(ledger_path, ledger)
    manifest_path = tmp_path / handoff["manifest_path"]
    manifest = {
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_h5_interval_regression",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "candidate_namespace": "utfpr_h5_interval_regression_v1",
        "candidate_grid_hash": _GRID_HASH,
        "promotion_status": "not_admitted",
        "retained_winner_candidate_id": "interval_ols_stage_isolated",
        "retained_winner_contract_hash": _RETAINED_CONTRACT_HASH,
        "set03_accessed": False,
        "set02_set04_set05_accessed": False,
        "repository_provenance": {"git_commit": _SOURCE_COMMIT, "git_dirty": False},
        "output_hashes": {"ledger.json": handoff["ledger_sha256"]},
    }
    handoff["manifest_sha256"] = _write_json(manifest_path, manifest)
    receipt_path = tmp_path / handoff["drive_receipt_path"]
    receipt = {
        "schema_version": 1,
        "artifact_kind": "utfpr_h5_set01_drive_archive_receipt",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "source_commit": _SOURCE_COMMIT,
        "promotion_status": "not_admitted",
        "retained_winner_candidate_id": "interval_ols_stage_isolated",
        "may_trigger_set03": False,
        "remote_verification_status": "passed",
        "download_verification": "size_drive_md5_and_sha256_passed",
        "original_video_or_xml_touched": False,
        "set02_set03_set04_set05_touched": False,
    }
    handoff["drive_receipt_sha256"] = _write_json(receipt_path, receipt)


def test_versioned_config_binds_actual_readable_source_text_sha256() -> None:
    config = load_tumtraf_external_validation_config(
        _REPO_ROOT / "data/tests/tumtraf_r2_s1_external_validation_v1.yaml",
        _REPO_ROOT,
    )
    source: Any = config.source_artifact_contract

    for anchor in (source["pilot_config"], source["asset_manifest"]):
        content = (_REPO_ROOT / anchor["path"]).read_bytes()
        content.decode("utf-8")
        assert hashlib.sha256(content).hexdigest() == anchor["sha256"]


def test_loader_is_strict_immutable_and_does_not_touch_external_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_config(tmp_path)
    source = _payload()["source_artifact_contract"]
    forbidden_paths = {
        tmp_path / source["pilot_config"]["path"],
        tmp_path / source["asset_manifest"]["path"],
        tmp_path / source["expected_extraction_root_relpath"],
        tmp_path / "tumtraf/R2/R2_S1/a9_dataset_r02_s01.zip",
        tmp_path / source["historical_reference_inventory"]["manifest_path"],
        tmp_path / source["camera_linkage_audit"]["path"],
    }
    touched: list[tuple[str, Path]] = []
    original_open = Path.open
    original_stat = Path.stat
    original_lstat = Path.lstat

    def track(operation: str, path: Path) -> None:
        touched.append((operation, path))
        if path in forbidden_paths:
            raise AssertionError(f"loader {operation} touched source artifact: {path}")

    def tracked_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        track("open", path)
        if path != config_path:
            raise AssertionError(f"loader opened a non-config path: {path}")
        return original_open(path, *args, **kwargs)

    def tracked_stat(path: Path, *args: Any, **kwargs: Any) -> Any:
        track("stat", path)
        return original_stat(path, *args, **kwargs)

    def tracked_lstat(path: Path, *args: Any, **kwargs: Any) -> Any:
        track("lstat", path)
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)
    monkeypatch.setattr(Path, "stat", tracked_stat)
    monkeypatch.setattr(Path, "lstat", tracked_lstat)
    config = load_tumtraf_external_validation_config(config_path, tmp_path)

    assert isinstance(config, TumtrafExternalValidationConfig)
    assert config.source_artifact_contract["source_subset"] == "R2_S1"
    assert config.method_contract["external_method_name"] == (
        "retained_method_core_identity_external_transform"
    )
    assert config.output_path == tmp_path / _payload()["output_path"]
    assert [(operation, path) for operation, path in touched if operation == "open"] == [
        ("open", config_path)
    ]
    assert forbidden_paths.isdisjoint(path for _, path in touched)
    with pytest.raises(TypeError):
        config.drive_policy["raw_assets_read_only"] = False  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        config.subset = "R2_S2"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("section", "field", "value"),
    (
        ("method_contract", "external_method_name", "h5_covariance_wls_floor0.01"),
        ("method_contract", "timestamp_policy", "fps_30_15"),
        ("method_contract", "affine_policy", "fit_on_r2_truth"),
        ("method_contract", "truth_refit_permitted", True),
        ("method_contract", "h5_readmission_permitted", True),
        ("method_contract", "set03_trigger_permitted", True),
        ("upstream_runtime", "model_path", "other.pt"),
        ("upstream_runtime", "device", "cpu"),
        ("upstream_runtime", "detector_confidence", 0.3),
        ("upstream_runtime", "tracker_parameter_overrides", {"lost_track_buffer": 60}),
        ("upstream_runtime", "fps_override_permitted", True),
        ("geometry_freeze_protocol", "road_plane_bound_by_receipt", False),
        ("geometry_freeze_protocol", "road_plane_value_in_this_contract", [0, 0, 1, 0]),
        ("geometry_freeze_protocol", "reference_trajectory_may_define_geometry", True),
        ("camera_execution_protocol", "execution_policy", "fused_stereo"),
        ("camera_execution_protocol", "lidar_time_offset_allowed_for_prediction", True),
        ("prediction_reference_separation", "seal_before_reference_access", False),
        ("prediction_reference_separation", "reference_values_allowed_during_prediction", True),
        ("access_policy", "set03_access_permitted", True),
        ("access_policy", "locked_test_access_permitted", True),
        ("drive_policy", "raw_asset_protection_scope", "drive_only"),
        ("drive_policy", "raw_asset_overwrite_permitted", True),
        ("drive_policy", "raw_asset_move_permitted", True),
        ("drive_policy", "raw_asset_delete_permitted", True),
        ("drive_policy", "derived_archive_overwrite_permitted", False),
        ("stop_protocol", "external_result_may_re_admit_h5", True),
    ),
)
def test_loader_rejects_scientific_or_drive_policy_drift(
    tmp_path: Path,
    section: str,
    field: str,
    value: object,
) -> None:
    payload = _payload()
    payload[section][field] = value

    with pytest.raises(ValueError):
        load_tumtraf_external_validation_config(_write_config(tmp_path, payload), tmp_path)


@pytest.mark.parametrize(
    ("field_path", "value"),
    (
        (("source_subset",), "R2_S2"),
        (("pilot_config", "path"), "data/tests/other.yaml"),
        (("pilot_config", "sha256"), "0" * 64),
        (("asset_manifest", "path"), "data/tests/other.yaml"),
        (("asset_manifest", "sha256"), "0" * 64),
        (("asset", "id"), "a9_dataset_r02_s02.zip"),
        (("asset", "name"), "a9_dataset_r02_s02.zip"),
        (("asset", "drive_file_id"), "other"),
        (("asset", "size_bytes"), 841710201),
        (("asset", "drive_md5"), "0" * 32),
        (("asset", "sha256"), "0" * 64),
        (("asset", "role"), "descriptive_audit"),
        (("asset", "split"), "audit"),
        (("expected_extraction_root_relpath",), "tumtraf/R2/R2_S2/source"),
        (("historical_reference_inventory", "manifest_path"), "other.json"),
        (("historical_reference_inventory", "manifest_sha256"), "0" * 64),
        (("historical_reference_inventory", "inventory_hash"), "0" * 64),
        (("camera_linkage_audit", "path"), "other.json"),
        (("camera_linkage_audit", "sha256"), "0" * 64),
    ),
)
def test_loader_rejects_source_artifact_tampering(
    tmp_path: Path,
    field_path: tuple[str, ...],
    value: object,
) -> None:
    payload = _payload()
    target: dict[str, Any] = payload["source_artifact_contract"]
    for field in field_path[:-1]:
        target = target[field]
    target[field_path[-1]] = value

    with pytest.raises(ValueError, match="source_artifact_contract differs"):
        load_tumtraf_external_validation_config(_write_config(tmp_path, payload), tmp_path)


@pytest.mark.parametrize(
    "nested_section",
    (
        "pilot_config",
        "asset_manifest",
        "asset",
        "historical_reference_inventory",
        "camera_linkage_audit",
    ),
)
@pytest.mark.parametrize("unknown", (False, True))
def test_loader_rejects_nested_source_artifact_schema_drift(
    tmp_path: Path,
    nested_section: str,
    unknown: bool,
) -> None:
    payload = _payload()
    target: dict[str, Any] = payload["source_artifact_contract"][nested_section]
    if unknown:
        target["unexpected"] = "closed"
    else:
        target.pop(next(iter(target)))

    with pytest.raises(ValueError, match="source_artifact_contract differs"):
        load_tumtraf_external_validation_config(_write_config(tmp_path, payload), tmp_path)


@pytest.mark.parametrize("section", (None, *tuple(_payload().keys())[5:-1]))
def test_loader_rejects_missing_or_unknown_fields(tmp_path: Path, section: str | None) -> None:
    for unknown in (False, True):
        payload = _payload()
        target = payload if section is None else payload[section]
        if unknown:
            target["unexpected"] = "closed"
        else:
            target.pop(next(iter(target)))
        with pytest.raises(ValueError, match="fields differ"):
            load_tumtraf_external_validation_config(_write_config(tmp_path, payload), tmp_path)


def test_loader_rejects_duplicate_yaml_key(tmp_path: Path) -> None:
    path = _write_config(tmp_path)
    source = path.read_text(encoding="utf-8").replace(
        "  truth_refit_permitted: false\n",
        "  truth_refit_permitted: false\n  truth_refit_permitted: false\n",
    )
    path.write_text(source, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate YAML key: truth_refit_permitted"):
        load_tumtraf_external_validation_config(path, tmp_path)


def test_handoff_verifier_binds_clean_h5_winner_and_reads_only_h5_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload()
    _handoff_artifacts(tmp_path, payload)
    config = load_tumtraf_external_validation_config(_write_config(tmp_path, payload), tmp_path)
    opened: list[Path] = []
    original_open = Path.open

    def tracked_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        opened.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)
    verified = verify_h5_retained_winner_handoff(config)

    assert verified.retained_winner_candidate_id == "interval_ols_stage_isolated"
    assert verified.source_commit == _SOURCE_COMMIT
    assert set(opened) == {
        tmp_path / payload["h5_handoff"]["manifest_path"],
        tmp_path / payload["h5_handoff"]["ledger_path"],
        tmp_path / payload["h5_handoff"]["drive_receipt_path"],
    }


def test_handoff_verifier_rejects_hash_or_semantic_drift(tmp_path: Path) -> None:
    payload = _payload()
    _handoff_artifacts(tmp_path, payload)
    config = load_tumtraf_external_validation_config(_write_config(tmp_path, payload), tmp_path)
    ledger = tmp_path / payload["h5_handoff"]["ledger_path"]
    ledger.write_bytes(ledger.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA256"):
        verify_h5_retained_winner_handoff(config)

    payload = _payload()
    _handoff_artifacts(tmp_path, payload)
    manifest_path = tmp_path / payload["h5_handoff"]["manifest_path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["promotion_status"] = "admitted"
    payload["h5_handoff"]["manifest_sha256"] = _write_json(manifest_path, manifest)
    config = load_tumtraf_external_validation_config(_write_config(tmp_path, payload), tmp_path)
    with pytest.raises(ValueError, match="manifest semantics"):
        verify_h5_retained_winner_handoff(config)
