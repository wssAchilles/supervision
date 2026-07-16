from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, BinaryIO

import yaml

from ops.evidence.upload_to_drive import (
    DRIVE_API,
    _close_directory_fds,
    _download_part_stat,
    _open_destination_parent,
    _path_matches_stat,
    _request,
    _token,
    _verification_snapshot,
    _verify_download,
    download,
)
from ops.evidence.upload_tumtraf import safe_extract_zip

_SCHEMA_VERSION = 1
_MAX_WORKING_BYTES = 50_000_000_000
_RESTORE_LOCK_NAME = ".fetch_drive_asset.lock"
_DATA_ROOT = Path(__file__).resolve().parents[3] / "data"
_DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{10,}")
_MD5 = re.compile(r"[0-9a-f]{32}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TOP_LEVEL_FIELDS = frozenset({"schema_version", "datasets"})
_DATASET_FIELDS = frozenset({"root_folder_id", "source_url", "license_status", "assets"})
_ASSET_FIELDS = frozenset(
    {
        "file_id",
        "remote_name",
        "local_path",
        "size_bytes",
        "drive_md5",
        "sha256",
        "role",
        "split",
        "max_uncompressed_bytes",
    }
)


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[object, object]:
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class DriveAsset:
    asset_id: str
    file_id: str
    remote_name: str
    local_path: str
    size_bytes: int
    drive_md5: str
    sha256: str | None
    role: str
    split: str
    max_uncompressed_bytes: int | None


@dataclass(frozen=True)
class DriveDataset:
    dataset_id: str
    root_folder_id: str
    source_url: str
    license_status: str
    assets: dict[str, DriveAsset]


@dataclass(frozen=True)
class ThesisDatasetManifest:
    schema_version: int
    datasets: dict[str, DriveDataset]

    def asset(self, dataset_id: str, asset_id: str) -> DriveAsset:
        try:
            dataset = self.datasets[dataset_id]
        except KeyError as exc:
            raise ValueError(f"unknown dataset: {dataset_id}") from exc
        try:
            return dataset.assets[asset_id]
        except KeyError as exc:
            raise ValueError(f"unknown asset for {dataset_id}: {asset_id}") from exc


@dataclass(frozen=True)
class FetchedAsset:
    dataset_id: str
    asset_id: str
    file_id: str
    local_path: Path
    size_bytes: int
    drive_md5: str
    sha256: str
    config_sha256: str
    extracted_path: Path | None

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["local_path"] = str(self.local_path)
        payload["extracted_path"] = (
            str(self.extracted_path) if self.extracted_path is not None else None
        )
        return payload


def load_manifest(path: Path) -> ThesisDatasetManifest:
    return _parse_manifest(path.read_bytes())


def verify_drive_asset_metadata(
    *,
    config_path: Path,
    dataset_id: str,
    asset_id: str,
) -> DriveAsset:
    asset = load_manifest(config_path).asset(dataset_id, asset_id)
    _verify_remote_metadata(asset, _drive_file_metadata(asset.file_id))
    return asset


def _parse_manifest(config_bytes: bytes) -> ThesisDatasetManifest:
    try:
        config_text = config_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("manifest must be UTF-8") from exc
    payload = yaml.load(config_text, Loader=_UniqueKeyLoader)
    root = _mapping(payload, "manifest")
    _require_exact_fields(root, _TOP_LEVEL_FIELDS, "manifest")
    schema_version = root["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != _SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported schema_version: {schema_version}")

    raw_datasets = _mapping(root["datasets"], "datasets")
    if not raw_datasets:
        raise ValueError("datasets must not be empty")
    datasets: dict[str, DriveDataset] = {}
    local_paths: set[str] = set()
    file_ids: set[str] = set()
    for raw_dataset_id, raw_dataset in raw_datasets.items():
        dataset_id = _nonempty_string(raw_dataset_id, "dataset_id")
        dataset_payload = _mapping(raw_dataset, f"dataset {dataset_id}")
        _require_exact_fields(dataset_payload, _DATASET_FIELDS, f"dataset {dataset_id}")
        assets_payload = _mapping(
            dataset_payload["assets"],
            f"dataset {dataset_id} assets",
        )
        if not assets_payload:
            raise ValueError(f"dataset {dataset_id} assets must not be empty")
        assets: dict[str, DriveAsset] = {}
        for raw_asset_id, raw_asset in assets_payload.items():
            asset_id = _nonempty_string(raw_asset_id, "asset_id")
            asset_payload = _mapping(raw_asset, f"asset {dataset_id}/{asset_id}")
            _require_allowed_fields(
                asset_payload,
                _ASSET_FIELDS,
                f"asset {dataset_id}/{asset_id}",
            )
            required = _ASSET_FIELDS - {"sha256", "max_uncompressed_bytes"}
            missing = required - asset_payload.keys()
            if missing:
                raise ValueError(f"asset {dataset_id}/{asset_id} missing fields: {sorted(missing)}")
            asset = _load_asset(asset_id, asset_payload)
            if asset.file_id in file_ids:
                raise ValueError(f"duplicate Drive file_id: {asset.file_id}")
            if asset.local_path in local_paths:
                raise ValueError(f"duplicate local_path: {asset.local_path}")
            file_ids.add(asset.file_id)
            local_paths.add(asset.local_path)
            assets[asset_id] = asset
        datasets[dataset_id] = DriveDataset(
            dataset_id=dataset_id,
            root_folder_id=_drive_id(
                dataset_payload["root_folder_id"],
                "root_folder_id",
            ),
            source_url=_nonempty_string(dataset_payload["source_url"], "source_url"),
            license_status=_nonempty_string(
                dataset_payload["license_status"],
                "license_status",
            ),
            assets=assets,
        )
    return ThesisDatasetManifest(schema_version=_SCHEMA_VERSION, datasets=datasets)


def fetch_asset(
    *,
    config_path: Path,
    dataset_id: str,
    asset_id: str,
    output_root: Path,
    extract: bool = False,
    bootstrap_sha256: bool = False,
) -> FetchedAsset:
    config_bytes = config_path.read_bytes()
    manifest = _parse_manifest(config_bytes)
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    asset = manifest.asset(dataset_id, asset_id)
    if asset.sha256 is None and not bootstrap_sha256:
        raise ValueError("asset does not declare sha256")
    extraction_budget = 0
    if extract:
        if asset.max_uncompressed_bytes is None:
            raise ValueError("asset does not declare max_uncompressed_bytes")
        extraction_budget = asset.max_uncompressed_bytes
    data_root = _DATA_ROOT.resolve()
    output_root = output_root.resolve()
    if not output_root.is_relative_to(data_root):
        raise ValueError("output_root must stay inside the workspace data root")
    data_root.mkdir(parents=True, exist_ok=True)

    with _restore_lock(data_root):
        destination = _destination(output_root, asset.local_path)
        download_reservation = _download_reservation_bytes(
            destination,
            asset,
            allocation_unit=max(os.statvfs(data_root).f_frsize, 512),
        )
        _verify_working_budget(
            data_root,
            additional_bytes=download_reservation,
        )

        metadata = _drive_file_metadata(asset.file_id)
        _verify_remote_metadata(asset, metadata)

        fetched = download(
            asset.file_id,
            destination,
            expected_size=asset.size_bytes,
            expected_sha256=asset.sha256,
            expected_md5=asset.drive_md5,
        )
        if fetched != destination or not fetched.parent.resolve().is_relative_to(data_root):
            raise RuntimeError("Drive download returned an unexpected path")
        extracted_path: Path | None = None
        published_extracted_path: Path | None = None
        try:
            with _open_verified_asset(fetched, expected_size=asset.size_bytes) as source:
                local_sha256, local_md5 = _hash_asset(source)
                if local_md5 != asset.drive_md5:
                    raise RuntimeError("downloaded asset MD5 does not match the manifest")
                if asset.sha256 is not None and local_sha256 != asset.sha256:
                    raise RuntimeError("downloaded asset SHA256 does not match the manifest")

                if extract:
                    allocation_unit = max(os.statvfs(data_root).f_frsize, 512)
                    extracted_path = _destination(
                        data_root / "extracted",
                        str(PurePosixPath(asset.local_path).with_suffix("")),
                    )
                    extraction_reservation = _zip_reservation_bytes(
                        source,
                        allocation_unit=allocation_unit,
                    ) + _directory_reservation_bytes(
                        data_root,
                        extracted_path.parent,
                        allocation_unit=allocation_unit,
                    )
                    current_bytes = _verify_working_budget(
                        data_root,
                        additional_bytes=extraction_reservation,
                    )
                    source.seek(0)
                    safe_extract_zip(
                        source,
                        extracted_path,
                        max_uncompressed_bytes=extraction_budget,
                        after_member=lambda allocated_bytes: _verify_total_budget(
                            current_bytes,
                            allocated_bytes,
                        ),
                    )
                    if extracted_path.exists():
                        published_extracted_path = extracted_path
                else:
                    _verify_working_budget(data_root, additional_bytes=0)
        except BaseException:
            if published_extracted_path is not None:
                shutil.rmtree(published_extracted_path)
            raise

        return FetchedAsset(
            dataset_id=dataset_id,
            asset_id=asset_id,
            file_id=asset.file_id,
            local_path=fetched,
            size_bytes=asset.size_bytes,
            drive_md5=asset.drive_md5,
            sha256=local_sha256,
            config_sha256=config_sha256,
            extracted_path=extracted_path,
        )


def _load_asset(asset_id: str, payload: dict[str, object]) -> DriveAsset:
    local_path = _safe_relative_path(_nonempty_string(payload["local_path"], "local_path"))
    size_bytes = _positive_int(payload["size_bytes"], "size_bytes")
    drive_md5 = _checksum(payload["drive_md5"], _MD5, "drive_md5")
    raw_sha256 = payload.get("sha256")
    sha256 = None if raw_sha256 is None else _checksum(raw_sha256, _SHA256, "sha256")
    raw_budget = payload.get("max_uncompressed_bytes")
    budget = None if raw_budget is None else _positive_int(raw_budget, "max_uncompressed_bytes")
    return DriveAsset(
        asset_id=asset_id,
        file_id=_drive_id(payload["file_id"], "file_id"),
        remote_name=_nonempty_string(payload["remote_name"], "remote_name"),
        local_path=local_path,
        size_bytes=size_bytes,
        drive_md5=drive_md5,
        sha256=sha256,
        role=_nonempty_string(payload["role"], "role"),
        split=_nonempty_string(payload["split"], "split"),
        max_uncompressed_bytes=budget,
    )


def _drive_file_metadata(file_id: str) -> dict[str, object]:
    fields = "id,name,size,md5Checksum,mimeType,trashed"
    url = f"{DRIVE_API}/{file_id}?fields={fields}"
    status, _, body = _request(url, _token())
    if status != 200:
        raise RuntimeError(f"Drive metadata failed with HTTP {status}")
    payload = json.loads(body)
    return _mapping(payload, "Drive metadata")


def _verify_remote_metadata(asset: DriveAsset, metadata: dict[str, object]) -> None:
    if metadata.get("id") != asset.file_id:
        raise RuntimeError("Drive file ID does not match the manifest")
    if metadata.get("name") != asset.remote_name:
        raise RuntimeError("Drive file name does not match the manifest")
    if metadata.get("trashed") is not False:
        raise RuntimeError("Drive asset is trashed or has unknown trash state")
    mime_type = _nonempty_string(metadata.get("mimeType"), "Drive mimeType")
    if mime_type.startswith("application/vnd.google-apps."):
        raise RuntimeError("Google Workspace documents are not evidence assets")
    raw_size = metadata.get("size")
    if isinstance(raw_size, bool) or not isinstance(raw_size, (str, int)):
        raise RuntimeError("Drive size is invalid")
    try:
        remote_size = int(raw_size)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Drive size is invalid") from exc
    if remote_size != asset.size_bytes:
        raise RuntimeError("Drive size does not match the manifest")
    remote_md5 = str(metadata.get("md5Checksum", "")).lower()
    if remote_md5 != asset.drive_md5:
        raise RuntimeError("Drive MD5 does not match the manifest")


def _destination(output_root: Path, local_path: str) -> Path:
    destination = output_root.joinpath(*PurePosixPath(local_path).parts).resolve()
    if not destination.is_relative_to(output_root):
        raise ValueError("local_path escapes output root")
    return destination


@contextmanager
def _restore_lock(working_root: Path) -> Iterator[None]:
    lock_path, directory_fds, _, _ = _open_destination_parent(
        working_root / _RESTORE_LOCK_NAME
    )
    parent_descriptor = directory_fds[-1]
    lock_descriptor = -1
    try:
        try:
            lock_descriptor = os.open(
                lock_path.name,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=parent_descriptor,
            )
        except OSError as exc:
            raise RuntimeError("could not safely open restore lock") from exc
        parent_stat = os.fstat(parent_descriptor)
        lock_stat = os.fstat(lock_descriptor)
        if not stat.S_ISREG(lock_stat.st_mode) or lock_stat.st_nlink != 1:
            raise RuntimeError("restore lock is not a stable regular file")
        fcntl.flock(lock_descriptor, fcntl.LOCK_EX)
        try:
            if (
                not _path_matches_stat(working_root, parent_stat)
                or not _path_matches_stat(
                    lock_path,
                    lock_stat,
                    directory_fd=parent_descriptor,
                )
            ):
                raise RuntimeError("restore lock changed while acquiring it")
            yield
        finally:
            fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
    finally:
        if lock_descriptor >= 0:
            os.close(lock_descriptor)
        _close_directory_fds(directory_fds)


@contextmanager
def _open_verified_asset(path: Path, *, expected_size: int) -> Iterator[BinaryIO]:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise RuntimeError("could not safely open downloaded asset") from exc
    with os.fdopen(descriptor, "rb") as source:
        before = os.fstat(source.fileno())
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size != expected_size
            or not _path_matches_stat(path, before)
        ):
            raise RuntimeError("downloaded asset is not a stable regular file")
        try:
            yield source
        finally:
            after = os.fstat(source.fileno())
            if (
                _verification_snapshot(before) != _verification_snapshot(after)
                or not _path_matches_stat(path, after)
            ):
                raise RuntimeError("downloaded asset path changed while open")


def _hash_asset(source: BinaryIO) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    source.seek(0)
    while chunk := source.read(1024 * 1024):
        sha256.update(chunk)
        md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def _zip_reservation_bytes(source: BinaryIO, *, allocation_unit: int) -> int:
    source.seek(0)
    directories: set[tuple[str, ...]] = {()}
    file_blocks = 0
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename.replace("\\", "/")).parts
            directory_depth = len(parts) if member.is_dir() else max(len(parts) - 1, 0)
            directories.update(parts[:depth] for depth in range(directory_depth + 1))
            if not member.is_dir():
                file_blocks += (
                    (member.file_size + allocation_unit - 1)
                    // allocation_unit
                    * allocation_unit
                )
    source.seek(0)
    return file_blocks + len(directories) * allocation_unit


def _directory_reservation_bytes(
    root: Path,
    directory: Path,
    *,
    allocation_unit: int,
) -> int:
    if not directory.is_relative_to(root):
        raise ValueError("extraction staging must stay inside the workspace data root")
    missing = 0
    while directory != root:
        if not directory.exists():
            missing += 1
        directory = directory.parent
    return missing * allocation_unit


def _download_reservation_bytes(
    destination: Path,
    asset: DriveAsset,
    *,
    allocation_unit: int,
) -> int:
    if _verify_download(
        destination,
        expected_size=asset.size_bytes,
        expected_sha256=asset.sha256,
        expected_md5=asset.drive_md5,
    ):
        return 0

    expected_allocation = (
        (asset.size_bytes + allocation_unit - 1) // allocation_unit * allocation_unit
    )
    try:
        destination_stat = _download_part_stat(destination)
    except RuntimeError:
        destination_stat = None
    if (
        destination_stat is not None
        and destination_stat.st_blocks * 512 >= destination_stat.st_size
    ):
        return max(expected_allocation - destination_stat.st_blocks * 512, 0)

    part = destination.with_name(f"{destination.name}.part")
    try:
        part_stat = _download_part_stat(part)
    except RuntimeError:
        return expected_allocation
    if part_stat is None or part_stat.st_blocks * 512 < part_stat.st_size:
        return expected_allocation
    return max(expected_allocation - part_stat.st_blocks * 512, 0)


def _verify_working_budget(working_root: Path, *, additional_bytes: int) -> int:
    current_bytes = _directory_size_bytes(working_root)
    _verify_total_budget(current_bytes, additional_bytes)
    return current_bytes


def _verify_total_budget(current_bytes: int, additional_bytes: int) -> None:
    if current_bytes + additional_bytes >= _MAX_WORKING_BYTES:
        raise ValueError("restore would reach or exceed the 50 GB working-directory budget")


def _directory_size_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    seen: set[tuple[int, int]] = set()
    total = 0
    for path in chain((root,), root.rglob("*")):
        path_stat = path.lstat()
        inode = (path_stat.st_dev, path_stat.st_ino)
        if inode not in seen:
            seen.add(inode)
            total += path_stat.st_blocks * 512
    return total


def _safe_relative_path(value: str) -> str:
    if "\\" in value:
        raise ValueError("local_path must use POSIX separators")
    path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise ValueError("local_path must be relative")
    if not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("local_path contains unsafe components")
    return path.as_posix()


def _mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be a string-keyed mapping")
    return value


def _require_exact_fields(
    payload: dict[str, object],
    expected: frozenset[str],
    field: str,
) -> None:
    actual = set(payload)
    if actual != expected:
        raise ValueError(f"{field} fields must equal {sorted(expected)}; got {sorted(actual)}")


def _require_allowed_fields(
    payload: dict[str, object],
    allowed: frozenset[str],
    field: str,
) -> None:
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"{field} has unknown fields: {sorted(unknown)}")


def _nonempty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _positive_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _checksum(value: object, pattern: re.Pattern[str], field: str) -> str:
    checksum = _nonempty_string(value, field).lower()
    if pattern.fullmatch(checksum) is None:
        raise ValueError(f"{field} has an invalid checksum")
    return checksum


def _drive_id(value: object, field: str) -> str:
    drive_id = _nonempty_string(value, field)
    if _DRIVE_ID.fullmatch(drive_id) is None:
        raise ValueError(f"{field} is not a valid Drive ID")
    return drive_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch one verified thesis data asset")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--asset", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--bootstrap-sha256", action="store_true")
    args = parser.parse_args()
    result = fetch_asset(
        config_path=args.config,
        dataset_id=args.dataset,
        asset_id=args.asset,
        output_root=args.output_root,
        extract=args.extract,
        bootstrap_sha256=args.bootstrap_sha256,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
