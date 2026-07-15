from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from infrastructure.benchmarks.tumtraf import R2ObjectSample
from ops.evidence import prepare_tumtraf


def test_config_rejects_any_subset_except_frozen_r2_s1(tmp_path: Path) -> None:
    paths = _inputs(tmp_path, subset="R2_S2")

    with pytest.raises(ValueError, match="R2_S1"):
        prepare_tumtraf.prepare_inventory(**paths)

    assert not paths["output_dir"].exists()


def test_config_rejects_r2_s2_source_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _inputs(tmp_path, source_subset="R2_S2")
    _freeze_extraction_root(monkeypatch, paths)

    with pytest.raises(ValueError, match="source root|R2_S1"):
        prepare_tumtraf.prepare_inventory(**paths)

    assert not paths["output_dir"].exists()


@pytest.mark.parametrize("unsafe_root", ["/tmp/R2_S1", "../R2_S1"])
def test_config_rejects_unsafe_source_root_relpath(tmp_path: Path, unsafe_root: str) -> None:
    paths = _inputs(tmp_path)
    payload = yaml.safe_load(paths["config_path"].read_text(encoding="utf-8"))
    payload["expected_source_root_relpath"] = unsafe_root
    paths["config_path"].write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="relative and safe"):
        prepare_tumtraf.prepare_inventory(**paths)


def test_config_rejects_nonfrozen_reference_minimum(tmp_path: Path) -> None:
    paths = _inputs(tmp_path)
    payload = yaml.safe_load(paths["config_path"].read_text(encoding="utf-8"))
    payload["min_reference_count"] = 1
    paths["config_path"].write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="min_reference_count.*30"):
        prepare_tumtraf.prepare_inventory(**paths)


def test_source_root_cannot_spoof_frozen_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _inputs(tmp_path / "untrusted")
    monkeypatch.setattr(
        prepare_tumtraf,
        "_EXTRACTION_ROOT",
        (tmp_path / "trusted").resolve(),
        raising=False,
    )

    with pytest.raises(ValueError, match="deterministic extracted"):
        prepare_tumtraf.prepare_inventory(**paths)


def test_inventory_is_deterministic_for_unordered_source_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_frame_loader(monkeypatch)
    first = _inputs(tmp_path / "first", reverse=True)
    second = _inputs(tmp_path / "second", reverse=False)

    _freeze_extraction_root(monkeypatch, first)
    first_manifest = prepare_tumtraf.prepare_inventory(**first)
    _freeze_extraction_root(monkeypatch, second)
    second_manifest = prepare_tumtraf.prepare_inventory(**second)

    assert first_manifest == second_manifest
    for name in ("references.csv", "exclusions.csv", "manifest.json"):
        assert (first["output_dir"] / name).read_bytes() == (
            second["output_dir"] / name
        ).read_bytes()


def test_inventory_labels_derived_reference_and_conserves_tracks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_frame_loader(monkeypatch)
    paths = _inputs(tmp_path)
    _freeze_extraction_root(monkeypatch, paths)

    manifest = prepare_tumtraf.prepare_inventory(**paths)

    assert manifest["role"] == "lidar_annotation_trajectory_derived_reference"
    assert manifest["direct_ground_truth"] is False
    assert manifest["parameter_tuning_permitted"] is False
    assert manifest["may_update_utfpr_parameters"] is False
    assert manifest["source"] == "tumtraf_lidar_annotation_track"
    assert manifest["asset"]["asset_id"] == "a9_dataset_r02_s01.zip"
    assert manifest["asset"]["remote_name"] == "a9_dataset_r02_s01.zip"
    assert manifest["asset"]["role"] == "lidar_annotation_derived_reference"
    assert manifest["asset"]["split"] == "external_validation"
    assert manifest["external_validation_gate"] == {
        "reference_count": 1,
        "min_reference_count": 30,
        "passed": False,
        "stop_reason": "reference_count_below_minimum",
    }
    assert manifest["conservation"] == {
        **manifest["conservation"],
        "source_file_count": 11,
        "input_sample_count": 22,
        "input_track_count": 2,
        "reference_count": 1,
        "excluded_segment_count": 0,
        "excluded_track_count": 1,
        "evaluated_segment_count": 1,
        "accounted_track_count": 2,
        "unaccounted_track_count": 0,
        "passed": True,
    }
    with (paths["output_dir"] / "references.csv").open(encoding="utf-8", newline="") as handle:
        references = list(csv.DictReader(handle))
    with (paths["output_dir"] / "exclusions.csv").open(encoding="utf-8", newline="") as handle:
        exclusions = list(csv.DictReader(handle))
    assert references[0]["source"] == "tumtraf_lidar_annotation_track"
    assert "reference_speed_kmh" in references[0]
    assert all("gt_speed" not in field for field in references[0])
    assert exclusions[0]["reason"] == "class_not_allowed:PEDESTRIAN"
    assert sorted(path.name for path in paths["output_dir"].iterdir()) == [
        "exclusions.csv",
        "manifest.json",
        "references.csv",
    ]


def test_corrupt_source_fails_without_publishing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _inputs(tmp_path, count=1)
    _freeze_extraction_root(monkeypatch, paths)
    source = next(paths["source_root"].glob("*.json"))
    source.write_text("{not-json", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid OpenLABEL JSON"):
        prepare_tumtraf.prepare_inventory(**paths)

    assert not paths["output_dir"].exists()


def test_verify_inventory_rejects_tampered_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_frame_loader(monkeypatch)
    paths = _inputs(tmp_path)
    _freeze_extraction_root(monkeypatch, paths)
    prepare_tumtraf.prepare_inventory(**paths)
    reference_path = paths["output_dir"] / "references.csv"
    reference_path.write_text(
        reference_path.read_text(encoding="utf-8") + "tampered\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="references.csv SHA256"):
        prepare_tumtraf.verify_inventory(paths["output_dir"])


def test_asset_manifest_replacement_aborts_before_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _inputs(tmp_path)
    _freeze_extraction_root(monkeypatch, paths)
    _patch_frame_loader(monkeypatch)
    original = prepare_tumtraf.fetch_drive_asset.load_manifest

    def replace_after_parse(path: Path) -> object:
        parsed = original(path)
        path.write_bytes(path.read_bytes() + b"\n")
        return parsed

    monkeypatch.setattr(prepare_tumtraf.fetch_drive_asset, "load_manifest", replace_after_parse)

    with pytest.raises(ValueError, match="asset manifest.*changed"):
        prepare_tumtraf.prepare_inventory(**paths)
    assert not paths["output_dir"].exists()


def test_archive_digest_replacement_aborts_without_mixed_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _inputs(tmp_path)
    _freeze_extraction_root(monkeypatch, paths)
    _patch_frame_loader(monkeypatch)
    original = getattr(prepare_tumtraf, "_archive_digests", None)
    calls = 0

    def replace_after_digest(path: Path) -> tuple[int, str, str]:
        nonlocal calls
        assert original is not None
        digest = original(path)
        if calls == 0:
            path.write_bytes(path.read_bytes() + b"race")
        calls += 1
        return digest

    monkeypatch.setattr(prepare_tumtraf, "_archive_digests", replace_after_digest, raising=False)

    with pytest.raises(ValueError, match="input changed"):
        prepare_tumtraf.prepare_inventory(**paths)
    assert not paths["output_dir"].exists()


def _inputs(
    root: Path,
    *,
    subset: str = "R2_S1",
    source_subset: str = "R2_S1",
    reverse: bool = False,
    count: int = 11,
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "tumtraf_r2_s1.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "dataset_id": "tumtraf",
                "subset": subset,
                "split": "external_validation",
                "role": "lidar_annotation_trajectory_derived_reference",
                "direct_ground_truth": False,
                "parameter_tuning_permitted": False,
                "may_update_utfpr_parameters": False,
                "source": "tumtraf_lidar_annotation_track",
                "openlabel_glob": "*.json",
                "camera_streams": [
                    "s110_camera_basler_south1_8mm",
                    "s110_camera_basler_south2_8mm",
                ],
                "asset_name": "a9_dataset_r02_s01.zip",
                "expected_source_root_relpath": ("tumtraf/R2/R2_S1/a9_dataset_r02_s01"),
                "min_reference_count": 30,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    source_root = root / "tumtraf" / "R2" / source_subset / "a9_dataset_r02_s01"
    source_root.mkdir(parents=True)
    names = [f"{index + 1:010d}_000000000_sensor.json" for index in range(count)]
    for name in reversed(names) if reverse else names:
        (source_root / name).write_text("{}\n", encoding="utf-8")
    asset_manifest_path = root / "thesis_datasets.yaml"
    asset_manifest_path.write_text("datasets: {}\n", encoding="utf-8")
    archive_path = root / "a9_dataset_r02_s01.zip"
    archive_path.write_bytes(b"frozen archive fixture\n")
    archive_md5 = hashlib.md5(archive_path.read_bytes(), usedforsecurity=False).hexdigest()
    asset_manifest_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "datasets": {
                    "tumtraf": {
                        "root_folder_id": "1tUGV7SerUYJ-KKW5r0InVOC7vMNfGh-P",
                        "source_url": "https://example.invalid/tumtraf",
                        "license_status": "upstream_terms_unverified",
                        "assets": {
                            "a9_dataset_r02_s01.zip": {
                                "file_id": "1mFAoJ9aSba3c9Q2w_WhGwhB5qPb3YP8Y",
                                "remote_name": "a9_dataset_r02_s01.zip",
                                "local_path": ("tumtraf/R2/R2_S1/a9_dataset_r02_s01.zip"),
                                "size_bytes": archive_path.stat().st_size,
                                "drive_md5": archive_md5,
                                "role": "lidar_annotation_derived_reference",
                                "split": "external_validation",
                                "max_uncompressed_bytes": 100000,
                            }
                        },
                    }
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return {
        "config_path": config_path,
        "source_root": source_root,
        "asset_manifest_path": asset_manifest_path,
        "archive_path": archive_path,
        "output_dir": root / "inventory",
    }


_ROLE = "lidar_annotation_trajectory_derived_reference"


def _freeze_extraction_root(monkeypatch: pytest.MonkeyPatch, paths: dict[str, Path]) -> None:
    monkeypatch.setattr(
        prepare_tumtraf,
        "_EXTRACTION_ROOT",
        paths["source_root"].parents[3].resolve(),
        raising=False,
    )


def _patch_frame_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    def load(path: Path, *, subset: str) -> SimpleNamespace:
        index = int(path.name.split("_", maxsplit=1)[0]) - 1
        timestamp_ns = index * 100_000_000
        return SimpleNamespace(
            samples=(
                _sample(subset, "vehicle", "CAR", timestamp_ns, index * 0.4),
                _sample(subset, "person", "PEDESTRIAN", timestamp_ns, index * 0.1),
            )
        )

    monkeypatch.setattr(prepare_tumtraf, "load_r2_frame", load)


def _sample(subset: str, uuid: str, class_name: str, timestamp_ns: int, x: float) -> R2ObjectSample:
    return R2ObjectSample(
        subset=subset,
        sensor_id="s110_lidar_ouster_south",
        uuid=uuid,
        frame_id=str(timestamp_ns),
        timestamp_ns=timestamp_ns,
        class_name=class_name,
        center_m=(x, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        size_lwh_m=(4.0, 2.0, 1.5),
        coordinate_system="s110_base",
        body_color=None,
        occlusion_level=None,
        num_points=10,
        track_history_m=(),
        bboxes_cxcywh=(),
    )
