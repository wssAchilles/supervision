from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from ops.evidence import prepare_utfpr

_CONFIG_PATH = Path("data/tests/utfpr_evidence.yaml")
_MANIFEST_PATH = Path("data/tests/thesis_datasets.yaml")


def test_load_utfpr_dataset_sets_returns_frozen_five_set_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_read_bytes = Path.read_bytes
    allowed_paths = {_CONFIG_PATH.resolve(), _MANIFEST_PATH.resolve()}

    def guarded_read_bytes(path: Path) -> bytes:
        assert path.resolve() in allowed_paths
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)

    configs = prepare_utfpr.load_utfpr_dataset_sets(_CONFIG_PATH)

    assert {config.truth_asset.role for config in configs} == {
        "official_loop_annotation"
    }

    assert [
        (
            config.set_id,
            config.split,
            config.video_asset.asset_id,
            config.truth_asset.asset_id,
            config.camera_id,
        )
        for config in configs
    ] == [
        ("Set01", "dev", "Set01_video01.h264", "Set01_video01.xml", "utfpr_set01"),
        ("Set02", "test", "Set02_video01.h264", "Set02_video01.xml", "utfpr_set02"),
        (
            "Set03",
            "validation",
            "Set03_video01.h264",
            "Set03_video01.xml",
            "utfpr_set03",
        ),
        ("Set04", "test", "Set04_video01.h264", "Set04_video01.xml", "utfpr_set04"),
        ("Set05", "test", "Set05_video01.h264", "Set05_video01.xml", "utfpr_set05"),
    ]


def test_validation_loader_uses_only_public_requested_split_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _copy_versioned_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for set_id in ("Set02", "Set04", "Set05"):
        payload["sets"][set_id] = "LOCKED_TEST_RECORD"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    requested_assets: list[str] = []

    class PublicManifest:
        def asset(self, dataset_id: str, asset_id: str) -> SimpleNamespace:
            assert dataset_id == "utfpr"
            requested_assets.append(asset_id)
            role = (
                "official_loop_annotation" if asset_id.endswith(".xml") else "main_benchmark_video"
            )
            return SimpleNamespace(
                asset_id=asset_id,
                split="validation",
                role=role,
                local_path=f"utfpr/Set03/{asset_id}",
            )

    def load_public_manifest(path: Path) -> PublicManifest:
        assert path.name == "utfpr_public_assets.yaml"
        return PublicManifest()

    monkeypatch.setattr(prepare_utfpr, "load_manifest", load_public_manifest)

    configs = prepare_utfpr.load_utfpr_dataset_sets(config_path, split="validation")

    assert [config.set_id for config in configs] == ["Set03"]
    assert requested_assets == ["Set03_video01.h264", "Set03_video01.xml"]


def test_public_manifest_contains_only_development_assets_and_geometry_metadata() -> None:
    manifest = prepare_utfpr.load_manifest(Path("data/tests/utfpr_public_assets.yaml"))

    assert set(manifest.datasets["utfpr"].assets) == {
        "Set01_video01.h264",
        "Set01_video01.xml",
        "Set03_video01.h264",
        "Set03_video01.xml",
    }
    geometry_ids = {
        "utfpr_official_set03_geometry",
        "utfpr_official_set02a_geometry",
        "utfpr_official_set02b_geometry",
        "utfpr_official_set04_geometry",
        "utfpr_official_set05_geometry",
    }
    assert set(manifest.datasets) == {"utfpr", *geometry_ids}
    for dataset_id in geometry_ids - {"utfpr_official_set03_geometry"}:
        assert {asset.split for asset in manifest.datasets[dataset_id].assets.values()} == {
            "geometry_audit"
        }


def test_utfpr_protocol_freezes_loop_truth_and_local_annotation_window() -> None:
    payload = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))

    assert payload["protocol"] == {
        "protocol_version": 3,
        "fps_override": 30.15,
        "iframe_role": "association_anchor_only",
        "truth_speed_definition": "inductive_loop_scalar",
        "annotation_window_role": "association_and_local_prediction_aggregation",
        "annotation_window_endpoint_policy": "local_inclusive",
        "eligible_cohort": {
            "plate": True,
            "radar": True,
            "sema": False,
            "loop_speed": {
                "source_schema": "legacy_xml_radar_element_speed_attribute",
                "physical_meaning": "inductive_loop_scalar_speed",
                "validity": "present_numeric_finite_non_negative",
            },
        },
    }


def test_utfpr_manifest_freezes_loop_role_and_private_mirror_license() -> None:
    manifest = yaml.safe_load(_MANIFEST_PATH.read_text(encoding="utf-8"))
    dataset = manifest["datasets"]["utfpr"]

    assert dataset["license_status"] == (
        "research_use_only_private_mirror_permission_unverified"
    )
    assert {
        asset["role"]
        for asset_id, asset in dataset["assets"].items()
        if asset_id.endswith(".xml")
    } == {"official_loop_annotation"}


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("truth", "protocol semantics"),
        ("window", "protocol semantics"),
        ("endpoint", "protocol semantics"),
        ("iframe", "protocol semantics"),
        ("version", "protocol semantics"),
        ("version_type", "protocol semantics"),
        ("cohort", "protocol semantics"),
        ("cohort_types", "protocol semantics"),
        ("loop_speed", "protocol semantics"),
        ("fps", "fps_override must be 30.15"),
        ("extra", "protocol semantics"),
        ("missing", "protocol semantics"),
    ],
)
def test_load_utfpr_dataset_sets_rejects_protocol_drift(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    config_path = _copy_versioned_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    protocol = payload["protocol"]
    if mutation == "truth":
        protocol["truth_speed_definition"] = "radar_frame_window_average"
    elif mutation == "window":
        protocol["annotation_window_role"] = "sensor_measurement_window"
    elif mutation == "endpoint":
        protocol["annotation_window_endpoint_policy"] = "exclusive"
    elif mutation == "iframe":
        protocol["iframe_role"] = "truth_speed_anchor"
    elif mutation == "version":
        protocol["protocol_version"] = 2
    elif mutation == "version_type":
        protocol["protocol_version"] = 3.0
    elif mutation == "cohort":
        protocol["eligible_cohort"]["sema"] = True
    elif mutation == "cohort_types":
        protocol["eligible_cohort"].update({"plate": 1, "radar": 1, "sema": 0})
    elif mutation == "loop_speed":
        protocol["eligible_cohort"]["loop_speed"]["physical_meaning"] = (
            "radar_sensor_speed"
        )
    elif mutation == "fps":
        protocol["fps_override"] = 25.0
    elif mutation == "extra":
        protocol["measurement_geometry"] = "radar_frame_window_no_line"
    else:
        protocol.pop("annotation_window_role")
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        prepare_utfpr.load_utfpr_dataset_sets(config_path)


def test_load_utfpr_dataset_sets_rejects_v2_shape_labeled_v3(tmp_path: Path) -> None:
    config_path = _copy_versioned_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload["protocol"].pop("eligible_cohort", None)
    payload["protocol"]["protocol_version"] = 3
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="protocol semantics"):
        prepare_utfpr.load_utfpr_dataset_sets(config_path)


@pytest.mark.parametrize(
    "fps_override",
    [
        "30.15",
        True,
        [30.15],
        {"value": 30.15},
        None,
        10**1000,
        float("nan"),
        float("inf"),
    ],
    ids=["string", "bool", "list", "mapping", "null", "huge_int", "nan", "inf"],
)
def test_load_utfpr_dataset_sets_rejects_non_numeric_or_non_finite_fps(
    tmp_path: Path,
    fps_override: object,
) -> None:
    config_path = _copy_versioned_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload["protocol"]["fps_override"] = fps_override
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="fps_override must be 30.15"):
        prepare_utfpr.load_utfpr_dataset_sets(config_path)


@pytest.mark.parametrize("schema_version", [True, 1.0])
def test_load_utfpr_dataset_sets_requires_integer_schema_version(
    tmp_path: Path,
    schema_version: object,
) -> None:
    config_path = _copy_versioned_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload["schema_version"] = schema_version
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version 1"):
        prepare_utfpr.load_utfpr_dataset_sets(config_path)


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_load_utfpr_dataset_sets_requires_exact_set_ids(
    tmp_path: Path,
    mutation: str,
) -> None:
    config_path = _copy_versioned_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if mutation == "missing":
        payload["sets"].pop("Set05")
    else:
        payload["sets"]["Set06"] = dict(payload["sets"]["Set05"])
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="exactly Set01 through Set05"):
        prepare_utfpr.load_utfpr_dataset_sets(config_path)


@pytest.mark.parametrize("asset_id", ["Set04_video01.h264", "Set04_video01.xml"])
def test_load_utfpr_dataset_sets_rejects_asset_split_leakage(
    tmp_path: Path,
    asset_id: str,
) -> None:
    config_path = _copy_versioned_config(tmp_path)
    manifest_path = tmp_path / _MANIFEST_PATH.name
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    payload["datasets"]["utfpr"]["assets"][asset_id]["split"] = "validation"
    manifest_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="asset split differs from config for Set04"):
        prepare_utfpr.load_utfpr_dataset_sets(config_path)


def test_load_utfpr_dataset_sets_rejects_legacy_radar_truth_role(
    tmp_path: Path,
) -> None:
    config_path = _copy_versioned_config(tmp_path)
    manifest_path = tmp_path / _MANIFEST_PATH.name
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    payload["datasets"]["utfpr"]["assets"]["Set01_video01.xml"]["role"] = (
        "official_radar_annotation"
    )
    manifest_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="official_loop_annotation"):
        prepare_utfpr.load_utfpr_dataset_sets(config_path)


def _copy_versioned_config(tmp_path: Path) -> Path:
    config_path = tmp_path / _CONFIG_PATH.name
    payload = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    payload["sets"] = {
        set_id: {
            "split": split,
            "video_asset": f"{set_id}_video01.h264",
            "truth_asset": f"{set_id}_video01.xml",
            "camera_id": f"utfpr_{set_id.lower()}",
        }
        for set_id, split in (
            ("Set01", "dev"),
            ("Set02", "test"),
            ("Set03", "validation"),
            ("Set04", "test"),
            ("Set05", "test"),
        )
    }
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    (tmp_path / _MANIFEST_PATH.name).write_bytes(_MANIFEST_PATH.read_bytes())
    return config_path
