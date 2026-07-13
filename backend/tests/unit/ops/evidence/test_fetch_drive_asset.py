from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from ops.evidence import fetch_drive_asset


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
    expected_md5 = hashlib.md5(b"dataset", usedforsecurity=False).hexdigest()
    calls: list[tuple[str, Path, int, str | None, str | None]] = []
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
            expected_md5,
        )
    ]
    assert result.sha256 == hashlib.sha256(b"dataset").hexdigest()
    assert result.config_sha256 == hashlib.sha256(config.read_bytes()).hexdigest()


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
        return 50 * 1024**3 - 17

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
    monkeypatch.setattr(fetch_drive_asset, "fetch_asset", lambda **_kwargs: result)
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
        ],
    )

    fetch_drive_asset.main()

    assert json.loads(capsys.readouterr().out) == result.to_dict()
