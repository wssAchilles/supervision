from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from ops.evidence import audit_tumtraf_camera

_STREAMS = (
    "s110_camera_basler_south1_8mm",
    "s110_camera_basler_south2_8mm",
)


def test_audit_writes_canonical_metadata_only_result(tmp_path: Path) -> None:
    source_root, config_path, inventory_path = _fixture_inputs(tmp_path)
    output = tmp_path / "audit.json"

    result = audit_tumtraf_camera.audit_camera_linkage(
        source_root=source_root,
        config_path=config_path,
        inventory_path=inventory_path,
        output_path=output,
    )

    assert result["subset"] == "R2_S1"
    assert result["pixel_data_read"] is False
    assert result["metadata_complete"] is True
    assert result["image_files_complete"] is True
    assert result["reference_count_gate_from_inventory"] == {
        "reference_count": 35,
        "min_reference_count": 30,
        "passed": True,
    }
    assert result["image_reference_counts"] == {stream: 2 for stream in _STREAMS}
    assert result["timestamp_offsets_ms"]["s110_camera_basler_south1_8mm"] == {
        "count": 2,
        "min": -10.0,
        "median": 0.0,
        "max": 10.0,
        "mean": 0.0,
        "p95": 9.0,
    }
    assert result["timestamp_offsets_ms"]["s110_camera_basler_south2_8mm"]["count"] == 2
    assert result["absolute_timestamp_offsets_ms"]["s110_camera_basler_south1_8mm"] == {
        "count": 2,
        "min": 10.0,
        "median": 10.0,
        "max": 10.0,
        "mean": 10.0,
        "p95": 10.0,
    }
    assert output.read_bytes().endswith(b"\n")
    assert output.with_suffix(".sha256").read_text(encoding="utf-8") == (
        hashlib.sha256(output.read_bytes()).hexdigest() + "\n"
    )
    assert json.loads(output.read_text(encoding="utf-8")) == result


def test_audit_does_not_read_image_bytes_and_reports_missing_files(tmp_path: Path) -> None:
    source_root, config_path, inventory_path = _fixture_inputs(tmp_path)
    missing = next((source_root / "a9_dataset_r02_s01" / "images" / _STREAMS[0]).glob("*.jpg"))
    missing.unlink()
    output = tmp_path / "audit.json"

    result = audit_tumtraf_camera.audit_camera_linkage(
        source_root=source_root,
        config_path=config_path,
        inventory_path=inventory_path,
        output_path=output,
    )

    assert result["pixel_data_read"] is False
    assert result["image_files_complete"] is False
    assert result["image_file_counts"][_STREAMS[0]] == 1
    assert result["image_file_counts"][_STREAMS[1]] == 2


def test_audit_rejects_inventory_role_or_subset_mismatch(tmp_path: Path) -> None:
    source_root, config_path, inventory_path = _fixture_inputs(tmp_path)
    payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    payload["subset"] = "R2_S2"
    inventory_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="R2_S1|subset"):
        audit_tumtraf_camera.audit_camera_linkage(
            source_root=source_root,
            config_path=config_path,
            inventory_path=inventory_path,
            output_path=tmp_path / "audit.json",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("artifact_kind", "wrong_inventory"),
        ("split", "dev"),
        ("source", "direct_lidar_truth"),
        ("may_update_utfpr_parameters", True),
    ],
)
def test_audit_rejects_rehashed_inventory_semantic_mismatch(
    tmp_path: Path, field: str, value: object
) -> None:
    source_root, config_path, inventory_path = _fixture_inputs(tmp_path)
    payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    payload[field] = value
    _write_inventory(inventory_path, payload)

    with pytest.raises(ValueError, match="semantics"):
        audit_tumtraf_camera.audit_camera_linkage(
            source_root=source_root,
            config_path=config_path,
            inventory_path=inventory_path,
            output_path=tmp_path / "audit.json",
        )


def test_audit_rejects_inconsistent_reference_gate(tmp_path: Path) -> None:
    source_root, config_path, inventory_path = _fixture_inputs(tmp_path)
    payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    payload["external_validation_gate"] = {
        "reference_count": 0,
        "min_reference_count": 30,
        "passed": True,
        "stop_reason": "",
    }
    _write_inventory(inventory_path, payload)

    with pytest.raises(ValueError, match="reference-count gate"):
        audit_tumtraf_camera.audit_camera_linkage(
            source_root=source_root,
            config_path=config_path,
            inventory_path=inventory_path,
            output_path=tmp_path / "audit.json",
        )


def test_audit_rejects_config_not_bound_to_inventory(tmp_path: Path) -> None:
    source_root, config_path, inventory_path = _fixture_inputs(tmp_path)
    config_path.write_text(config_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="config hash"):
        audit_tumtraf_camera.audit_camera_linkage(
            source_root=source_root,
            config_path=config_path,
            inventory_path=inventory_path,
            output_path=tmp_path / "audit.json",
        )


def test_audit_rejects_nonfrozen_config_reference_minimum(tmp_path: Path) -> None:
    source_root, config_path, inventory_path = _fixture_inputs(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["min_reference_count"] = 20
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    inventory["inputs"]["config"]["sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    _write_inventory(inventory_path, inventory)

    with pytest.raises(ValueError, match="min_reference_count"):
        audit_tumtraf_camera.audit_camera_linkage(
            source_root=source_root,
            config_path=config_path,
            inventory_path=inventory_path,
            output_path=tmp_path / "audit.json",
        )


def test_audit_marks_disconnected_camera_chain_incomplete(tmp_path: Path) -> None:
    source_root, config_path, inventory_path = _fixture_inputs(tmp_path)
    label_path = sorted(source_root.rglob("*.json"))[0]
    payload = json.loads(label_path.read_text(encoding="utf-8"))
    payload["openlabel"]["coordinate_systems"][_STREAMS[0]]["parent"] = "s110_base"
    label_path.write_text(json.dumps(payload), encoding="utf-8")
    _refresh_inventory_sources(source_root, inventory_path)

    result = audit_tumtraf_camera.audit_camera_linkage(
        source_root=source_root,
        config_path=config_path,
        inventory_path=inventory_path,
        output_path=tmp_path / "audit.json",
    )

    assert result["metadata_complete"] is False
    assert "does not reach" in result["metadata_errors"][0]["reason"]


def test_audit_marks_lidar_substituted_for_camera_coordinate_incomplete(tmp_path: Path) -> None:
    source_root, config_path, inventory_path = _fixture_inputs(tmp_path)
    label_path = sorted(source_root.rglob("*.json"))[0]
    payload = json.loads(label_path.read_text(encoding="utf-8"))
    payload["openlabel"]["streams"][_STREAMS[0]]["coordinate_system"] = "s110_lidar_ouster_south"
    label_path.write_text(json.dumps(payload), encoding="utf-8")
    _refresh_inventory_sources(source_root, inventory_path)

    result = audit_tumtraf_camera.audit_camera_linkage(
        source_root=source_root,
        config_path=config_path,
        inventory_path=inventory_path,
        output_path=tmp_path / "audit.json",
    )

    assert result["metadata_complete"] is False
    assert "matching camera coordinate" in result["metadata_errors"][0]["reason"]


def test_audit_marks_parent_chain_drift_incomplete(tmp_path: Path) -> None:
    source_root, config_path, inventory_path = _fixture_inputs(tmp_path)
    label_path = sorted(source_root.rglob("*.json"))[1]
    payload = json.loads(label_path.read_text(encoding="utf-8"))
    coordinates = payload["openlabel"]["coordinate_systems"]
    coordinates["south_camera_mount"] = {
        "parent": "s110_lidar_ouster_south",
        "pose_wrt_parent": coordinates[_STREAMS[0]]["pose_wrt_parent"],
    }
    coordinates[_STREAMS[0]]["parent"] = "south_camera_mount"
    label_path.write_text(json.dumps(payload), encoding="utf-8")
    _refresh_inventory_sources(source_root, inventory_path)

    result = audit_tumtraf_camera.audit_camera_linkage(
        source_root=source_root,
        config_path=config_path,
        inventory_path=inventory_path,
        output_path=tmp_path / "audit.json",
    )

    assert result["metadata_complete"] is False
    assert result["stream_metadata"][_STREAMS[0]]["consistent"] is False


def _fixture_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    source_root = tmp_path / "extracted" / "tumtraf" / "R2" / "R2_S1" / "a9_dataset_r02_s01"
    dataset_root = source_root / "a9_dataset_r02_s01"
    label_dir = dataset_root / "labels_point_clouds" / "s110_lidar_ouster_south"
    label_dir.mkdir(parents=True)
    for stream in _STREAMS:
        (dataset_root / "images" / stream).mkdir(parents=True)

    for index, timestamp in enumerate((1_700_000_000_100_000_000, 1_700_000_001_100_000_000)):
        seconds, nanos = divmod(timestamp, 1_000_000_000)
        label_name = f"{seconds}_{nanos:09d}_s110_lidar_ouster_south.json"
        signed_offset = -10_000_000 if index == 0 else 10_000_000
        image_names = [
            f"{seconds}_{(nanos + signed_offset):09d}_s110_camera_basler_south1_8mm.jpg",
            f"{seconds}_{(nanos - signed_offset):09d}_s110_camera_basler_south2_8mm.jpg",
        ]
        payload = _label_payload(image_names)
        (label_dir / label_name).write_text(json.dumps(payload), encoding="utf-8")
        for stream, image_name in zip(_STREAMS, image_names, strict=True):
            (dataset_root / "images" / stream / image_name).write_bytes(b"not decoded")

    config_path = tmp_path / "pilot.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "dataset_id": "tumtraf",
                "subset": "R2_S1",
                "split": "external_validation",
                "role": "lidar_annotation_trajectory_derived_reference",
                "direct_ground_truth": False,
                "parameter_tuning_permitted": False,
                "may_update_utfpr_parameters": False,
                "source": "tumtraf_lidar_annotation_track",
                "asset_name": "a9_dataset_r02_s01.zip",
                "expected_source_root_relpath": "tumtraf/R2/R2_S1/a9_dataset_r02_s01",
                "openlabel_glob": (
                    "a9_dataset_r02_s01/labels_point_clouds/s110_lidar_ouster_south/*.json"
                ),
                "camera_streams": list(_STREAMS),
                "min_reference_count": 30,
            }
        ),
        encoding="utf-8",
    )
    source_entries = []
    for path in sorted(label_dir.glob("*.json")):
        source_entries.append(
            {
                "path": path.relative_to(source_root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    inventory_payload = {
        "schema_version": 1,
        "artifact_kind": "tumtraf_r2_reference_inventory",
        "dataset_id": "tumtraf",
        "subset": "R2_S1",
        "split": "external_validation",
        "role": "lidar_annotation_trajectory_derived_reference",
        "direct_ground_truth": False,
        "parameter_tuning_permitted": False,
        "may_update_utfpr_parameters": False,
        "source": "tumtraf_lidar_annotation_track",
        "inputs": {
            "config": {"sha256": config_sha256},
            "source_files": source_entries,
            "source_tree_hash": audit_tumtraf_camera.canonical_hash({"files": source_entries}),
        },
        "external_validation_gate": {
            "reference_count": 35,
            "min_reference_count": 30,
            "passed": True,
            "stop_reason": "",
        },
    }
    inventory_payload["inventory_hash"] = audit_tumtraf_camera.canonical_hash(inventory_payload)
    inventory_path = tmp_path / "inventory.json"
    inventory_path.write_text(
        json.dumps(inventory_payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return source_root, config_path, inventory_path


def _refresh_inventory_sources(source_root: Path, inventory_path: Path) -> None:
    payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    entries = []
    for path in sorted(source_root.rglob("*.json")):
        entries.append(
            {
                "path": path.relative_to(source_root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    payload["inputs"]["source_files"] = entries
    payload["inputs"]["source_tree_hash"] = audit_tumtraf_camera.canonical_hash({"files": entries})
    _write_inventory(inventory_path, payload)


def _write_inventory(path: Path, payload: dict[str, object]) -> None:
    without_hash = {key: value for key, value in payload.items() if key != "inventory_hash"}
    payload["inventory_hash"] = audit_tumtraf_camera.canonical_hash(without_hash)
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")


def _label_payload(image_file_names: list[str]) -> dict[str, object]:
    identity = [
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    streams = {
        stream: {
            "stream_properties": {
                "intrinsics_pinhole": {
                    "camera_matrix_3x4": [
                        100.0,
                        0.0,
                        50.0,
                        0.0,
                        0.0,
                        100.0,
                        50.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                    ],
                    "width_px": 100,
                    "height_px": 100,
                }
            }
        }
        for stream in _STREAMS
    }
    coordinates = {
        stream: {
            "parent": "s110_lidar_ouster_south",
            "pose_wrt_parent": {"matrix4x4": identity},
        }
        for stream in _STREAMS
    }
    coordinates["s110_lidar_ouster_south"] = {
        "parent": "s110_base",
        "pose_wrt_parent": {"matrix4x4": identity},
    }
    coordinates["s110_base"] = {"parent": ""}
    return {
        "openlabel": {
            "coordinate_systems": coordinates,
            "streams": streams,
            "frames": {
                "0": {
                    "objects": {},
                    "frame_properties": {"image_file_names": image_file_names},
                }
            },
        }
    }
