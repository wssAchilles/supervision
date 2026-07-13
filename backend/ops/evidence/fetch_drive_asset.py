from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import yaml

from ops.evidence.core import sha256_file
from ops.evidence.upload_to_drive import DRIVE_API, _request, _token, download
from ops.evidence.upload_tumtraf import safe_extract_zip

_SCHEMA_VERSION = 1
_MAX_WORKING_BYTES = 50 * 1024**3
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
) -> FetchedAsset:
    config_bytes = config_path.read_bytes()
    manifest = _parse_manifest(config_bytes)
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    asset = manifest.asset(dataset_id, asset_id)
    if asset.sha256 is None:
        raise ValueError("asset does not declare sha256")
    extraction_budget = 0
    if extract:
        if asset.max_uncompressed_bytes is None:
            raise ValueError("asset does not declare max_uncompressed_bytes")
        extraction_budget = asset.max_uncompressed_bytes
    working_root = output_root.resolve().parent
    expected_working_bytes = (
        _directory_size_bytes(working_root) + asset.size_bytes + extraction_budget
    )
    if expected_working_bytes >= _MAX_WORKING_BYTES:
        raise ValueError("restore would reach or exceed the 50 GB working-directory budget")

    metadata = _drive_file_metadata(asset.file_id)
    _verify_remote_metadata(asset, metadata)

    destination = _destination(output_root, asset.local_path)
    fetched = download(
        asset.file_id,
        destination,
        expected_size=asset.size_bytes,
        expected_sha256=asset.sha256,
        expected_md5=asset.drive_md5,
    )
    local_sha256 = sha256_file(fetched)
    if local_sha256.lower() != asset.sha256:
        raise RuntimeError("downloaded asset SHA256 does not match the manifest")

    extracted_path: Path | None = None
    if extract:
        extracted_root = output_root.resolve().parent / "extracted"
        extracted_path = _destination(
            extracted_root,
            str(PurePosixPath(asset.local_path).with_suffix("")),
        )
        safe_extract_zip(
            fetched,
            extracted_path,
            max_uncompressed_bytes=extraction_budget,
        )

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
    root = output_root.resolve()
    destination = root.joinpath(*PurePosixPath(local_path).parts).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("local_path escapes output root")
    return destination


def _directory_size_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(
        path.stat().st_size
        for path in root.rglob("*")
        if not path.is_symlink() and path.is_file()
    )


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
    args = parser.parse_args()
    result = fetch_asset(
        config_path=args.config,
        dataset_id=args.dataset,
        asset_id=args.asset,
        output_root=args.output_root,
        extract=args.extract,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
