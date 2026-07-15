from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from ops.evidence import fetch_drive_asset


@pytest.fixture(autouse=True)
def _use_temporary_data_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fetch_drive_asset, "_DATA_ROOT", tmp_path.resolve(), raising=False)


def _zip_bytes(*members: tuple[str, bytes]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, content in members:
            archive.writestr(name, content)
    return output.getvalue()


def _write_manifest(
    path: Path,
    *,
    local_path: str = "utfpr/Set01/Set01_video01.h264",
    extra_asset: dict[str, object] | None = None,
) -> Path:
    payload: dict[str, object] = {
        "schema_version": 1,
        "datasets": {
            "utfpr": {
                "root_folder_id": "root-folder-id",
                "source_url": "https://example.test/utfpr",
                "license_status": "upstream_terms_unverified",
                "assets": {
                    "Set01_video01.h264": {
                        "file_id": "drive-file-id",
                        "remote_name": "Set01_video01.h264（副本）",
                        "local_path": local_path,
                        "size_bytes": 7,
                        "drive_md5": hashlib.md5(b"dataset", usedforsecurity=False).hexdigest(),
                        "sha256": hashlib.sha256(b"dataset").hexdigest(),
                        "role": "main_benchmark",
                        "split": "dev",
                        **(extra_asset or {}),
                    }
                },
            }
        },
    }
    path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")
    return path


def test_load_manifest_rejects_unknown_schema_version(tmp_path: Path) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    payload["schema_version"] = 2
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version"):
        fetch_drive_asset.load_manifest(config)


@pytest.mark.parametrize("schema_version", [True, 1.0])
def test_load_manifest_requires_integer_schema_version(
    tmp_path: Path,
    schema_version: object,
) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    payload["schema_version"] = schema_version
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version"):
        fetch_drive_asset.load_manifest(config)


def test_versioned_manifest_declares_every_archived_dataset_asset() -> None:
    manifest = fetch_drive_asset.load_manifest(Path("data/tests/thesis_datasets.yaml"))

    assert {
        dataset_id: len(dataset.assets) for dataset_id, dataset in manifest.datasets.items()
    } == {
        "utfpr": 10,
        "utfpr_official_set03_geometry": 2,
        "utfpr_official_set02a_geometry": 2,
        "utfpr_official_set02b_geometry": 2,
        "utfpr_official_set04_geometry": 2,
        "utfpr_official_set05_geometry": 2,
        "tumtraf": 11,
        "infra_3drc": 2,
    }
    assert manifest.asset("utfpr", "Set01_video01.h264").split == "dev"
    assert manifest.asset("utfpr", "Set03_video01.h264").split == "validation"
    assert manifest.asset("utfpr", "Set05_video01.h264").split == "test"
    assert (
        manifest.asset("tumtraf", "a9_dataset_r02_s04.zip").role
        == "lidar_annotation_derived_reference"
    )
    assert (
        manifest.asset("infra_3drc", "INFRA-3DRC-Dataset.zip").role
        == "projection_transform_sanity_audit"
    )


def test_versioned_manifest_keeps_official_set03_geometry_separate() -> None:
    manifest = fetch_drive_asset.load_manifest(Path("data/tests/thesis_datasets.yaml"))
    dataset_id = "utfpr_official_set03_geometry"
    dataset = manifest.datasets[dataset_id]

    assert dataset.root_folder_id == "1yD27izsgi6QVZqewc87r-bJYyYU8NXFD"
    assert dataset.source_url == (
        "https://drive.google.com/drive/folders/1yD27izsgi6QVZqewc87r-bJYyYU8NXFD"
    )
    assert dataset.license_status == "research_use_only_redistribution_unconfirmed"
    assert dataset.assets == {
        "Set03_lanes.xml": fetch_drive_asset.DriveAsset(
            asset_id="Set03_lanes.xml",
            file_id="1aIl-f5YBM2Oi_hZYhbyDzO4L2U4kO7g-",
            remote_name="lanes.xml",
            local_path="utfpr/Set03/lanes.xml",
            size_bytes=1128,
            drive_md5="248c988ef4e6e9f0d594b0c8979c3b69",
            sha256="e7e6703458a154ce4f0d6aa89f9ea981e64ee881432aa71b5a5bdf3048046e0b",
            role="official_lane_geometry",
            split="validation",
            max_uncompressed_bytes=None,
        ),
        "Set03_matrix.txt": fetch_drive_asset.DriveAsset(
            asset_id="Set03_matrix.txt",
            file_id="1cxLefI6XgzDxEP3vYy7dq4OBPsNSRJ22",
            remote_name="matrix.txt",
            local_path="utfpr/Set03/matrix.txt",
            size_bytes=312,
            drive_md5="0fcc7d4d4dbda02a17d4aedbe0c8e410",
            sha256="ed184dc3c3cf13586e1f8bd17cdc2ee7b427f2e466c5d2c69e0f334127728986",
            role="official_ipm_matrix",
            split="validation",
            max_uncompressed_bytes=None,
        ),
    }
    assert dataset.assets.keys().isdisjoint(manifest.datasets["utfpr"].assets)


def test_versioned_manifest_binds_test_set_geometry_to_shared_official_bytes() -> None:
    manifest = fetch_drive_asset.load_manifest(Path("data/tests/thesis_datasets.yaml"))
    expected = {
        "utfpr_official_set02a_geometry": (
            "1rTwiAhgfm27g8eOqU6XiCkL-2tdE1YIA",
            "Set02a",
            "1GW9thaIH9eiqjw_9F52kflNxtpSgpmMf",
            "1dL9aC3QoeByd-I5UadINhZRJeFifOeOZ",
        ),
        "utfpr_official_set02b_geometry": (
            "1GoU0EPvKLmw9ZF0pq2kd8VJFH6Vf2_yt",
            "Set02b",
            "17KMbaDXTkSWQvLPmuJM270KoXEjppVw0",
            "10hBCs8RSWiJKqzjfqCSnoQPRVirMQA5m",
        ),
        "utfpr_official_set04_geometry": (
            "1usfZI1Qy33jQ52ubHYlUp9nCosd9rfe8",
            "Set04",
            "1S8JtjhkVgoUCuejzizzfMxFJGQX9Yx5B",
            "1rpirRrzbK16d-zAlLnFFlTfmIc3ohdZW",
        ),
        "utfpr_official_set05_geometry": (
            "1x1uywz1B-iqydLgt0Yj8aFHRTYQ7eWvr",
            "Set05",
            "1cBLR3vTg_Cxpw3a7QeRrqOYjiIMJhPcV",
            "1y_wYhQLVLkLobHg21DiDIzMmFrPiHUZ5",
        ),
    }
    canonical_lanes = manifest.asset(
        "utfpr_official_set03_geometry", "Set03_lanes.xml"
    )
    canonical_matrix = manifest.asset(
        "utfpr_official_set03_geometry", "Set03_matrix.txt"
    )

    for dataset_id, (folder_id, set_id, lanes_id, matrix_id) in expected.items():
        dataset = manifest.datasets[dataset_id]
        lanes = manifest.asset(dataset_id, f"{set_id}_lanes.xml")
        matrix = manifest.asset(dataset_id, f"{set_id}_matrix.txt")

        assert dataset.root_folder_id == folder_id
        assert dataset.source_url == f"https://drive.google.com/drive/folders/{folder_id}"
        assert lanes.file_id == lanes_id
        assert matrix.file_id == matrix_id
        assert lanes.split == matrix.split == "geometry_audit"
        assert (lanes.size_bytes, lanes.drive_md5, lanes.sha256, lanes.role) == (
            canonical_lanes.size_bytes,
            canonical_lanes.drive_md5,
            canonical_lanes.sha256,
            canonical_lanes.role,
        )
        assert (matrix.size_bytes, matrix.drive_md5, matrix.sha256, matrix.role) == (
            canonical_matrix.size_bytes,
            canonical_matrix.drive_md5,
            canonical_matrix.sha256,
            canonical_matrix.role,
        )


def test_load_manifest_rejects_output_path_escape(tmp_path: Path) -> None:
    config = _write_manifest(tmp_path / "assets.yaml", local_path="../escape.bin")

    with pytest.raises(ValueError, match="local_path"):
        fetch_drive_asset.load_manifest(config)


def test_load_manifest_rejects_unsafe_drive_file_id(tmp_path: Path) -> None:
    config = _write_manifest(
        tmp_path / "assets.yaml",
        extra_asset={"file_id": "../not-a-drive-id"},
    )

    with pytest.raises(ValueError, match="file_id"):
        fetch_drive_asset.load_manifest(config)


def test_fetch_verifies_remote_metadata_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    expected_drive_md5 = hashlib.md5(b"dataset", usedforsecurity=False).hexdigest()
    calls: list[tuple[str, Path, int, str | None, str | None]] = []
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": "7",
            "md5Checksum": expected_drive_md5,
            "mimeType": "video/H264",
            "trashed": False,
        },
    )

    def fake_download(
        file_id: str,
        destination: Path,
        *,
        expected_size: int,
        expected_sha256: str | None,
        expected_md5: str | None,
    ) -> Path:
        calls.append(
            (
                file_id,
                destination,
                expected_size,
                expected_sha256,
                expected_md5,
            )
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"dataset")
        return destination

    monkeypatch.setattr(fetch_drive_asset, "download", fake_download)

    result = fetch_drive_asset.fetch_asset(
        config_path=config,
        dataset_id="utfpr",
        asset_id="Set01_video01.h264",
        output_root=tmp_path / "raw",
    )

    assert calls == [
        (
            "drive-file-id",
            (tmp_path / "raw/utfpr/Set01/Set01_video01.h264").resolve(),
            7,
            hashlib.sha256(b"dataset").hexdigest(),
            expected_drive_md5,
        )
    ]
    assert result.sha256 == hashlib.sha256(b"dataset").hexdigest()
    assert result.config_sha256 == hashlib.sha256(config.read_bytes()).hexdigest()


def test_verify_drive_asset_metadata_returns_manifest_asset_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    expected = fetch_drive_asset.load_manifest(config).asset("utfpr", "Set01_video01.h264")
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": expected.remote_name,
            "size": str(expected.size_bytes),
            "md5Checksum": expected.drive_md5,
            "mimeType": "video/H264",
            "trashed": False,
        },
    )
    monkeypatch.setattr(
        fetch_drive_asset,
        "download",
        lambda *_args, **_kwargs: pytest.fail("metadata verification must not download"),
    )

    result = fetch_drive_asset.verify_drive_asset_metadata(
        config_path=config,
        dataset_id="utfpr",
        asset_id="Set01_video01.h264",
    )

    assert result == expected
    assert not (tmp_path / "raw").exists()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("id", "unexpected-file-id", "file ID"),
        ("name", "unexpected.h264", "name"),
        ("size", "8", "size"),
        ("md5Checksum", "0" * 32, "MD5"),
        ("trashed", True, "trashed"),
        ("mimeType", "application/vnd.google-apps.document", "Workspace"),
    ],
)
def test_verify_drive_asset_metadata_rejects_remote_mismatch_without_downloading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
    message: str,
) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    asset = fetch_drive_asset.load_manifest(config).asset("utfpr", "Set01_video01.h264")
    metadata: dict[str, object] = {
        "id": asset.file_id,
        "name": asset.remote_name,
        "size": str(asset.size_bytes),
        "md5Checksum": asset.drive_md5,
        "mimeType": "video/H264",
        "trashed": False,
    }
    metadata[field] = value
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda _file_id: metadata,
    )
    monkeypatch.setattr(
        fetch_drive_asset,
        "download",
        lambda *_args, **_kwargs: pytest.fail("metadata verification must not download"),
    )

    with pytest.raises(RuntimeError, match=message):
        fetch_drive_asset.verify_drive_asset_metadata(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
        )


def test_fetch_rejects_remote_metadata_mismatch_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda _file_id: {
            "id": "drive-file-id",
            "name": "Set01_video01.h264（副本）",
            "size": "7",
            "md5Checksum": "0" * 32,
            "mimeType": "video/H264",
            "trashed": False,
        },
    )
    monkeypatch.setattr(
        fetch_drive_asset,
        "download",
        lambda *_args, **_kwargs: pytest.fail("mismatched metadata must not download"),
    )

    with pytest.raises(RuntimeError, match="MD5"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=tmp_path / "raw",
        )


def test_fetch_rejects_unknown_sha256_before_drive_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_manifest(
        tmp_path / "assets.yaml",
        extra_asset={"sha256": None},
    )
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda _file_id: pytest.fail("unknown SHA256 must fail before Drive metadata"),
    )

    with pytest.raises(ValueError, match="sha256"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=tmp_path / "raw",
        )


def test_fetch_bootstraps_missing_sha256_without_rewriting_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_manifest(
        tmp_path / "assets.yaml",
        extra_asset={"sha256": None},
    )
    original_manifest = config.read_bytes()
    expected_drive_md5 = hashlib.md5(b"dataset", usedforsecurity=False).hexdigest()
    events: list[str] = []

    def metadata(file_id: str) -> dict[str, object]:
        events.append("metadata")
        return {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": "7",
            "md5Checksum": expected_drive_md5,
            "mimeType": "video/H264",
            "trashed": False,
        }

    def download(
        _file_id: str,
        destination: Path,
        *,
        expected_size: int,
        expected_sha256: str | None,
        expected_md5: str | None,
    ) -> Path:
        events.append("download")
        assert expected_size == 7
        assert expected_sha256 is None
        assert expected_md5 == expected_drive_md5
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"dataset")
        return destination

    monkeypatch.setattr(fetch_drive_asset, "_drive_file_metadata", metadata)
    monkeypatch.setattr(fetch_drive_asset, "download", download)

    result = fetch_drive_asset.fetch_asset(
        config_path=config,
        dataset_id="utfpr",
        asset_id="Set01_video01.h264",
        output_root=tmp_path / "raw",
        bootstrap_sha256=True,
    )

    assert events == ["metadata", "download"]
    assert result.sha256 == hashlib.sha256(b"dataset").hexdigest()
    assert config.read_bytes() == original_manifest


def test_fetch_rejects_unknown_extraction_size_before_drive_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda _file_id: pytest.fail("unknown extraction size must fail before Drive metadata"),
    )

    with pytest.raises(ValueError, match="max_uncompressed_bytes"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=tmp_path / "raw",
            extract=True,
        )


def test_fetch_rejects_restore_reaching_50_gb_before_drive_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_manifest(
        tmp_path / "assets.yaml",
        extra_asset={"max_uncompressed_bytes": 10},
    )
    measured_roots: list[Path] = []

    def directory_size(root: Path) -> int:
        measured_roots.append(root)
        return 50_000_000_000 - 17

    monkeypatch.setattr(
        fetch_drive_asset,
        "_directory_size_bytes",
        directory_size,
        raising=False,
    )
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda _file_id: pytest.fail("over-budget restore must fail before Drive metadata"),
    )

    with pytest.raises(ValueError, match="50 GB"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=tmp_path / "raw",
            extract=True,
        )

    assert measured_roots == [tmp_path.resolve()]


def test_fetch_measures_the_entire_workspace_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = (tmp_path / "data").resolve()
    data_root.mkdir()
    config = _write_manifest(tmp_path / "assets.yaml")
    measured_roots: list[Path] = []

    def directory_size(root: Path) -> int:
        measured_roots.append(root)
        return fetch_drive_asset._MAX_WORKING_BYTES if root == data_root else 0

    monkeypatch.setattr(fetch_drive_asset, "_DATA_ROOT", data_root, raising=False)
    monkeypatch.setattr(fetch_drive_asset, "_directory_size_bytes", directory_size)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda _file_id: pytest.fail("the whole data root must be checked first"),
    )

    with pytest.raises(ValueError, match="50 GB"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=data_root / "cache/evidence/raw",
        )

    assert measured_roots == [data_root]


def test_fetch_rejects_output_outside_workspace_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = (tmp_path / "data").resolve()
    data_root.mkdir()
    config = _write_manifest(tmp_path / "assets.yaml")
    monkeypatch.setattr(fetch_drive_asset, "_DATA_ROOT", data_root, raising=False)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda _file_id: pytest.fail("an out-of-root output must fail before Drive access"),
    )

    with pytest.raises(ValueError, match="data root"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=tmp_path / "outside",
        )


def test_download_reservation_is_zero_for_verified_destination(tmp_path: Path) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    asset = fetch_drive_asset.load_manifest(config).asset("utfpr", "Set01_video01.h264")
    destination = tmp_path / "raw/utfpr/Set01/Set01_video01.h264"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"dataset")

    assert (
        fetch_drive_asset._download_reservation_bytes(
            destination,
            asset,
            allocation_unit=os.statvfs(tmp_path).f_frsize,
        )
        == 0
    )


def test_download_reservation_does_not_double_count_existing_destination(
    tmp_path: Path,
) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    asset = fetch_drive_asset.load_manifest(config).asset("utfpr", "Set01_video01.h264")
    destination = tmp_path / "raw/utfpr/Set01/Set01_video01.h264"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"corrupt")
    allocation_unit = os.statvfs(tmp_path).f_frsize
    expected_allocation = (
        (asset.size_bytes + allocation_unit - 1) // allocation_unit * allocation_unit
    )

    assert fetch_drive_asset._download_reservation_bytes(
        destination,
        asset,
        allocation_unit=allocation_unit,
    ) == max(expected_allocation - destination.lstat().st_blocks * 512, 0)


def test_download_reservation_credits_valid_partial_bytes(tmp_path: Path) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    asset = fetch_drive_asset.load_manifest(config).asset("utfpr", "Set01_video01.h264")
    destination = tmp_path / "raw/utfpr/Set01/Set01_video01.h264"
    destination.parent.mkdir(parents=True)
    part = destination.with_name(f"{destination.name}.part")
    part.write_bytes(b"data")
    allocation_unit = os.statvfs(tmp_path).f_frsize
    expected_allocation = (
        (asset.size_bytes + allocation_unit - 1) // allocation_unit * allocation_unit
    )

    assert fetch_drive_asset._download_reservation_bytes(
        destination,
        asset,
        allocation_unit=allocation_unit,
    ) == max(expected_allocation - part.lstat().st_blocks * 512, 0)

    part.write_bytes(b"dataset")
    assert (
        fetch_drive_asset._download_reservation_bytes(
            destination,
            asset,
            allocation_unit=allocation_unit,
        )
        == 0
    )


def test_download_reservation_only_reserves_unallocated_part_blocks(tmp_path: Path) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    asset = fetch_drive_asset.load_manifest(config).asset("utfpr", "Set01_video01.h264")
    destination = tmp_path / "raw/utfpr/Set01/Set01_video01.h264"
    destination.parent.mkdir(parents=True)
    part = destination.with_name(f"{destination.name}.part")
    allocation_unit = os.statvfs(tmp_path).f_frsize
    expected_allocation = (
        (asset.size_bytes + allocation_unit - 1) // allocation_unit * allocation_unit
    )

    part.write_bytes(b"oversized")
    assert fetch_drive_asset._download_reservation_bytes(
        destination,
        asset,
        allocation_unit=allocation_unit,
    ) == max(expected_allocation - part.lstat().st_blocks * 512, 0)

    part.write_bytes(b"corrupt")
    assert fetch_drive_asset._download_reservation_bytes(
        destination,
        asset,
        allocation_unit=allocation_unit,
    ) == max(expected_allocation - part.lstat().st_blocks * 512, 0)


def test_download_reservation_does_not_credit_unsafe_part(tmp_path: Path) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    asset = fetch_drive_asset.load_manifest(config).asset("utfpr", "Set01_video01.h264")
    destination = tmp_path / "raw/utfpr/Set01/Set01_video01.h264"
    destination.parent.mkdir(parents=True)
    part = destination.with_name(f"{destination.name}.part")
    external = tmp_path / "external.bin"
    external.write_bytes(b"dataset")
    part.symlink_to(external)
    allocation_unit = os.statvfs(tmp_path).f_frsize

    assert (
        fetch_drive_asset._download_reservation_bytes(
            destination,
            asset,
            allocation_unit=allocation_unit,
        )
        == (asset.size_bytes + allocation_unit - 1) // allocation_unit * allocation_unit
    )


def test_directory_size_uses_allocated_blocks_and_deduplicates_hardlinks(
    tmp_path: Path,
) -> None:
    original = tmp_path / "original.bin"
    duplicate = tmp_path / "duplicate.bin"
    original.write_bytes(b"x")
    os.link(original, duplicate)

    expected_blocks = tmp_path.lstat().st_blocks + original.lstat().st_blocks
    assert fetch_drive_asset._directory_size_bytes(tmp_path) == expected_blocks * 512


def test_zip_reservation_rounds_files_and_includes_directory_overhead() -> None:
    archive_bytes = _zip_bytes(
        ("dataset/nested/file.bin", b"x"),
        ("empty/", b""),
    )

    assert fetch_drive_asset._zip_reservation_bytes(
        io.BytesIO(archive_bytes),
        allocation_unit=4096,
    ) == 5 * 4096
    assert fetch_drive_asset._zip_reservation_bytes(
        io.BytesIO(_zip_bytes()),
        allocation_unit=4096,
    ) == 4096


def test_fetch_uses_one_descriptor_and_actual_zip_block_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_bytes = _zip_bytes(("dataset/file.txt", b"evidence"))
    data_root = (tmp_path / "data").resolve()
    output_root = data_root / "raw"
    config = _write_manifest(
        tmp_path / "assets.yaml",
        extra_asset={
            "size_bytes": len(archive_bytes),
            "drive_md5": hashlib.md5(archive_bytes, usedforsecurity=False).hexdigest(),
            "sha256": hashlib.sha256(archive_bytes).hexdigest(),
            "max_uncompressed_bytes": 100,
        },
    )
    additions: list[int] = []
    monkeypatch.setattr(fetch_drive_asset, "_DATA_ROOT", data_root, raising=False)

    def verify_budget(root: Path, *, additional_bytes: int) -> int:
        assert root == data_root
        additions.append(additional_bytes)
        return 0

    monkeypatch.setattr(fetch_drive_asset, "_verify_working_budget", verify_budget)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": str(len(archive_bytes)),
            "md5Checksum": hashlib.md5(
                archive_bytes, usedforsecurity=False
            ).hexdigest(),
            "mimeType": "application/zip",
            "trashed": False,
        },
    )

    def download(_file_id: str, destination: Path, **_kwargs: object) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive_bytes)
        return destination

    def extract(source: object, _destination: Path, **_kwargs: object) -> Path:
        assert not isinstance(source, Path)
        descriptor = source.fileno()  # type: ignore[attr-defined]
        downloaded = output_root / "utfpr/Set01/Set01_video01.h264"
        assert os.fstat(descriptor).st_ino == downloaded.stat().st_ino
        return _destination

    monkeypatch.setattr(fetch_drive_asset, "download", download)
    monkeypatch.setattr(fetch_drive_asset, "safe_extract_zip", extract)

    fetch_drive_asset.fetch_asset(
        config_path=config,
        dataset_id="utfpr",
        asset_id="Set01_video01.h264",
        output_root=output_root,
        extract=True,
    )

    allocation_unit = max(os.statvfs(data_root).f_frsize, 512)
    download_blocks = (
        (len(archive_bytes) + allocation_unit - 1) // allocation_unit * allocation_unit
    )
    assert additions == [download_blocks, 6 * allocation_unit]


def test_fetch_cleans_staging_when_actual_blocks_cross_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_bytes = _zip_bytes(("dataset/file.txt", b"evidence"))
    data_root = (tmp_path / "data").resolve()
    output_root = data_root / "raw"
    config = _write_manifest(
        tmp_path / "assets.yaml",
        extra_asset={
            "size_bytes": len(archive_bytes),
            "drive_md5": hashlib.md5(archive_bytes, usedforsecurity=False).hexdigest(),
            "sha256": hashlib.sha256(archive_bytes).hexdigest(),
            "max_uncompressed_bytes": 100,
        },
    )
    measured_sizes = iter([0, fetch_drive_asset._MAX_WORKING_BYTES - 1])
    monkeypatch.setattr(fetch_drive_asset, "_DATA_ROOT", data_root, raising=False)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_directory_size_bytes",
        lambda _root: next(measured_sizes),
    )
    monkeypatch.setattr(fetch_drive_asset, "_zip_reservation_bytes", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_directory_reservation_bytes",
        lambda *_args, **_kwargs: 0,
    )
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": str(len(archive_bytes)),
            "md5Checksum": hashlib.md5(
                archive_bytes, usedforsecurity=False
            ).hexdigest(),
            "mimeType": "application/zip",
            "trashed": False,
        },
    )

    def download(_file_id: str, destination: Path, **_kwargs: object) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive_bytes)
        return destination

    monkeypatch.setattr(fetch_drive_asset, "download", download)

    with pytest.raises(ValueError, match="50 GB"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=output_root,
            extract=True,
        )

    extracted_root = data_root / "extracted"
    assert not extracted_root.exists()


def test_fetch_rejects_download_symlink_before_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = (tmp_path / "data").resolve()
    config = _write_manifest(tmp_path / "assets.yaml")
    external = data_root / "external.bin"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"dataset")
    expected_md5 = hashlib.md5(b"dataset", usedforsecurity=False).hexdigest()
    monkeypatch.setattr(fetch_drive_asset, "_DATA_ROOT", data_root, raising=False)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": "7",
            "md5Checksum": expected_md5,
            "mimeType": "video/H264",
            "trashed": False,
        },
    )

    def download(_file_id: str, destination: Path, **_kwargs: object) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(external)
        return destination

    monkeypatch.setattr(fetch_drive_asset, "download", download)

    with pytest.raises(RuntimeError, match="safely open"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=data_root / "raw",
        )


def test_fetch_rejects_download_path_swapped_while_descriptor_is_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_bytes = _zip_bytes(("dataset/file.txt", b"evidence"))
    data_root = (tmp_path / "data").resolve()
    output_root = data_root / "raw"
    fetched = output_root / "utfpr/Set01/Set01_video01.h264"
    external = data_root / "external.zip"
    external.parent.mkdir(parents=True)
    external.write_bytes(archive_bytes)
    config = _write_manifest(
        tmp_path / "assets.yaml",
        extra_asset={
            "size_bytes": len(archive_bytes),
            "drive_md5": hashlib.md5(archive_bytes, usedforsecurity=False).hexdigest(),
            "sha256": hashlib.sha256(archive_bytes).hexdigest(),
            "max_uncompressed_bytes": 100,
        },
    )
    monkeypatch.setattr(fetch_drive_asset, "_DATA_ROOT", data_root, raising=False)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": str(len(archive_bytes)),
            "md5Checksum": hashlib.md5(
                archive_bytes, usedforsecurity=False
            ).hexdigest(),
            "mimeType": "application/zip",
            "trashed": False,
        },
    )

    def download(_file_id: str, destination: Path, **_kwargs: object) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive_bytes)
        return destination

    def swap_path(_source: object, destination: Path, **_kwargs: object) -> Path:
        fetched.unlink()
        fetched.symlink_to(external)
        return destination

    monkeypatch.setattr(fetch_drive_asset, "download", download)
    monkeypatch.setattr(fetch_drive_asset, "safe_extract_zip", swap_path)

    with pytest.raises(RuntimeError, match="changed while open"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=output_root,
            extract=True,
        )


def test_fetch_removes_extracted_output_when_source_final_check_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_bytes = _zip_bytes(("dataset/file.txt", b"evidence"))
    data_root = (tmp_path / "data").resolve()
    output_root = data_root / "raw"
    fetched = output_root / "utfpr/Set01/Set01_video01.h264"
    extracted = data_root / "extracted/utfpr/Set01/Set01_video01"
    config = _write_manifest(
        tmp_path / "assets.yaml",
        extra_asset={
            "size_bytes": len(archive_bytes),
            "drive_md5": hashlib.md5(
                archive_bytes, usedforsecurity=False
            ).hexdigest(),
            "sha256": hashlib.sha256(archive_bytes).hexdigest(),
            "max_uncompressed_bytes": 100,
        },
    )
    monkeypatch.setattr(fetch_drive_asset, "_DATA_ROOT", data_root, raising=False)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": str(len(archive_bytes)),
            "md5Checksum": hashlib.md5(
                archive_bytes, usedforsecurity=False
            ).hexdigest(),
            "mimeType": "application/zip",
            "trashed": False,
        },
    )

    def download(_file_id: str, destination: Path, **_kwargs: object) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive_bytes)
        return destination

    real_hash = fetch_drive_asset._hash_asset

    def hash_then_touch(source: Any) -> tuple[str, str]:
        digests = real_hash(source)
        source_stat = fetched.stat()
        os.utime(
            fetched,
            ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns + 1_000_000_000),
        )
        return digests

    monkeypatch.setattr(fetch_drive_asset, "download", download)
    monkeypatch.setattr(fetch_drive_asset, "_hash_asset", hash_then_touch)

    with pytest.raises(RuntimeError, match="changed while open"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=output_root,
            extract=True,
        )

    assert not extracted.exists()
    assert list(extracted.parent.glob(".*.extracting.*")) == []


def test_fetch_rejects_download_returned_outside_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = (tmp_path / "data").resolve()
    config = _write_manifest(tmp_path / "assets.yaml")
    external = tmp_path / "outside.bin"
    external.write_bytes(b"dataset")
    expected_md5 = hashlib.md5(b"dataset", usedforsecurity=False).hexdigest()
    monkeypatch.setattr(fetch_drive_asset, "_DATA_ROOT", data_root, raising=False)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": "7",
            "md5Checksum": expected_md5,
            "mimeType": "video/H264",
            "trashed": False,
        },
    )
    monkeypatch.setattr(
        fetch_drive_asset,
        "download",
        lambda *_args, **_kwargs: external,
    )

    with pytest.raises(RuntimeError, match="unexpected path"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=data_root / "raw",
        )


def test_fetch_locks_restore_and_resolves_output_root_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    output_root = tmp_path / "raw"
    expected_md5 = hashlib.md5(b"dataset", usedforsecurity=False).hexdigest()
    events: list[object] = []
    resolve_count = 0
    real_resolve = Path.resolve

    class FakeFcntl:
        LOCK_EX = fcntl.LOCK_EX
        LOCK_UN = fcntl.LOCK_UN

        @staticmethod
        def flock(_descriptor: int, operation: int) -> None:
            events.append(("flock", operation))

    def resolve(path: Path, *args: Any, **kwargs: Any) -> Path:
        nonlocal resolve_count
        if path == output_root:
            resolve_count += 1
        return real_resolve(path, *args, **kwargs)

    def metadata(file_id: str) -> dict[str, object]:
        events.append("metadata")
        return {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": "7",
            "md5Checksum": expected_md5,
            "mimeType": "video/H264",
            "trashed": False,
        }

    def download(_file_id: str, destination: Path, **_kwargs: object) -> Path:
        events.append("download")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"dataset")
        return destination

    monkeypatch.setattr(fetch_drive_asset, "fcntl", FakeFcntl, raising=False)
    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(fetch_drive_asset, "_drive_file_metadata", metadata)
    monkeypatch.setattr(fetch_drive_asset, "download", download)

    fetch_drive_asset.fetch_asset(
        config_path=config,
        dataset_id="utfpr",
        asset_id="Set01_video01.h264",
        output_root=output_root,
    )

    assert resolve_count == 1
    assert events == [
        ("flock", fcntl.LOCK_EX),
        "metadata",
        "download",
        ("flock", fcntl.LOCK_UN),
    ]


def test_restore_lock_rejects_symlink_without_creating_target(tmp_path: Path) -> None:
    working_root = tmp_path / "data"
    working_root.mkdir()
    external = tmp_path / "outside.lock"
    lock_path = working_root / fetch_drive_asset._RESTORE_LOCK_NAME
    lock_path.symlink_to(external)

    with pytest.raises(RuntimeError, match="restore lock"):
        with fetch_drive_asset._restore_lock(working_root):
            pytest.fail("unsafe restore lock must not be acquired")

    assert lock_path.is_symlink()
    assert not external.exists()


def test_fetch_rechecks_budget_after_download_before_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_bytes = _zip_bytes(("dataset/file.txt", b"evidence"))
    config = _write_manifest(
        tmp_path / "assets.yaml",
        extra_asset={
            "size_bytes": len(archive_bytes),
            "drive_md5": hashlib.md5(archive_bytes, usedforsecurity=False).hexdigest(),
            "sha256": hashlib.sha256(archive_bytes).hexdigest(),
            "max_uncompressed_bytes": 10,
        },
    )
    expected_md5 = hashlib.md5(archive_bytes, usedforsecurity=False).hexdigest()
    measured_sizes = iter([0, 50_000_000_000 - 10])
    calls = 0

    def directory_size(_root: Path) -> int:
        nonlocal calls
        calls += 1
        return next(measured_sizes)

    monkeypatch.setattr(fetch_drive_asset, "_directory_size_bytes", directory_size)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": str(len(archive_bytes)),
            "md5Checksum": expected_md5,
            "mimeType": "application/zip",
            "trashed": False,
        },
    )

    def download(_file_id: str, destination: Path, **_kwargs: object) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive_bytes)
        return destination

    monkeypatch.setattr(fetch_drive_asset, "download", download)
    monkeypatch.setattr(
        fetch_drive_asset,
        "safe_extract_zip",
        lambda *_args, **_kwargs: pytest.fail("budget must be rechecked before extraction"),
    )

    with pytest.raises(ValueError, match="50 GB"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=tmp_path / "raw",
            extract=True,
        )

    assert calls == 2


def test_fetch_rechecks_budget_after_download_without_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    expected_md5 = hashlib.md5(b"dataset", usedforsecurity=False).hexdigest()
    measured_sizes = iter([0, 50_000_000_000])
    calls = 0

    def directory_size(_root: Path) -> int:
        nonlocal calls
        calls += 1
        return next(measured_sizes)

    monkeypatch.setattr(fetch_drive_asset, "_directory_size_bytes", directory_size)
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": "7",
            "md5Checksum": expected_md5,
            "mimeType": "video/H264",
            "trashed": False,
        },
    )

    def download(_file_id: str, destination: Path, **_kwargs: object) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"dataset")
        return destination

    monkeypatch.setattr(fetch_drive_asset, "download", download)

    with pytest.raises(ValueError, match="50 GB"):
        fetch_drive_asset.fetch_asset(
            config_path=config,
            dataset_id="utfpr",
            asset_id="Set01_video01.h264",
            output_root=tmp_path / "raw",
        )

    assert calls == 2


def test_fetch_hashes_the_same_config_bytes_it_parsed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _write_manifest(tmp_path / "assets.yaml")
    original_config = config.read_bytes()
    expected_md5 = hashlib.md5(b"dataset", usedforsecurity=False).hexdigest()
    monkeypatch.setattr(
        fetch_drive_asset,
        "_drive_file_metadata",
        lambda file_id: {
            "id": file_id,
            "name": "Set01_video01.h264（副本）",
            "size": "7",
            "md5Checksum": expected_md5,
            "mimeType": "video/H264",
            "trashed": False,
        },
    )

    def fake_download(
        _file_id: str,
        destination: Path,
        **_kwargs: object,
    ) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"dataset")
        config.write_bytes(original_config + b"\n# changed during download\n")
        return destination

    monkeypatch.setattr(fetch_drive_asset, "download", fake_download)

    result = fetch_drive_asset.fetch_asset(
        config_path=config,
        dataset_id="utfpr",
        asset_id="Set01_video01.h264",
        output_root=tmp_path / "raw",
    )

    assert result.config_sha256 == hashlib.sha256(original_config).hexdigest()


def test_main_prints_computed_local_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = fetch_drive_asset.FetchedAsset(
        dataset_id="utfpr",
        asset_id="Set01_video01.h264",
        file_id="drive-file-id",
        local_path=tmp_path / "asset.h264",
        size_bytes=7,
        drive_md5="a" * 32,
        sha256="b" * 64,
        config_sha256="c" * 64,
        extracted_path=None,
    )
    calls: list[dict[str, object]] = []

    def fetch_asset(**kwargs: object) -> fetch_drive_asset.FetchedAsset:
        calls.append(kwargs)
        return result

    monkeypatch.setattr(fetch_drive_asset, "fetch_asset", fetch_asset)
    monkeypatch.setattr(
        "sys.argv",
        [
            "fetch_drive_asset",
            "--config",
            str(tmp_path / "assets.yaml"),
            "--dataset",
            "utfpr",
            "--asset",
            "Set01_video01.h264",
            "--output-root",
            str(tmp_path / "raw"),
            "--bootstrap-sha256",
        ],
    )

    fetch_drive_asset.main()

    assert json.loads(capsys.readouterr().out) == result.to_dict()
    assert calls == [
        {
            "config_path": tmp_path / "assets.yaml",
            "dataset_id": "utfpr",
            "asset_id": "Set01_video01.h264",
            "output_root": tmp_path / "raw",
            "extract": False,
            "bootstrap_sha256": True,
        }
    ]
