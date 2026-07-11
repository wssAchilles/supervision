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
