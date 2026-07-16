from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from infrastructure.benchmarks.tumtraf import (
    LidarAnnotationSpeed,
    R2ObjectSample,
    TrackExclusion,
    derive_lidar_annotation_speeds,
    load_r2_frame,
)

from ops.evidence import fetch_drive_asset
from ops.evidence.core import canonical_hash, sha256_file

_SUBSET = "R2_S1"
_ROLE = "lidar_annotation_trajectory_derived_reference"
_ASSET_ROLE = "lidar_annotation_derived_reference"
_SOURCE = "tumtraf_lidar_annotation_track"
_CAMERA_STREAMS = (
    "s110_camera_basler_south1_8mm",
    "s110_camera_basler_south2_8mm",
)
_EXTRACTION_ROOT = (fetch_drive_asset._DATA_ROOT / "extracted").resolve()
_CONFIG_FIELDS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "subset",
        "split",
        "role",
        "direct_ground_truth",
        "parameter_tuning_permitted",
        "may_update_utfpr_parameters",
        "source",
        "openlabel_glob",
        "camera_streams",
        "asset_name",
        "expected_source_root_relpath",
        "min_reference_count",
    }
)
_REFERENCE_FIELDS = (
    "subset",
    "sensor_id",
    "uuid",
    "segment_index",
    "class_name",
    "start_timestamp_ns",
    "end_timestamp_ns",
    "reference_timestamp_ns",
    "point_count",
    "duration_s",
    "path_length_m",
    "reference_speed_mps",
    "reference_speed_kmh",
    "within_track_speed_sigma_mps",
    "method",
    "source",
)
_EXCLUSION_FIELDS = ("subset", "sensor_id", "uuid", "segment_index", "reason")
_OUTPUT_FILES = frozenset({"references.csv", "exclusions.csv", "manifest.json"})


def prepare_inventory(
    config_path: Path,
    *,
    source_root: Path,
    asset_manifest_path: Path,
    archive_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build the frozen R2_S1 trajectory-derived reference inventory."""
    config, config_sha256 = _load_config(config_path)
    _require_regular_file(asset_manifest_path, "asset manifest")
    _require_regular_file(archive_path, "archive")
    if not source_root.is_dir():
        raise ValueError(f"source root is not a directory: {source_root}")
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"output path already exists: {output_dir}")

    asset_manifest_bytes = asset_manifest_path.read_bytes()
    asset_manifest_sha256 = hashlib.sha256(asset_manifest_bytes).hexdigest()
    asset = fetch_drive_asset.load_manifest(asset_manifest_path).asset(
        "tumtraf", str(config["asset_name"])
    )
    snapshot_asset = fetch_drive_asset._parse_manifest(asset_manifest_bytes).asset(
        "tumtraf", str(config["asset_name"])
    )
    if asset != snapshot_asset or sha256_file(asset_manifest_path) != asset_manifest_sha256:
        raise ValueError("TUMTraf asset manifest changed during parsing")
    asset = snapshot_asset
    if asset.remote_name != archive_path.name:
        raise ValueError("TUMTraf archive basename does not match Drive manifest")
    archive_size, archive_md5, archive_sha256 = _archive_digests(archive_path)
    if asset.size_bytes != archive_size:
        raise ValueError("TUMTraf archive size does not match Drive manifest")
    if archive_md5 != asset.drive_md5:
        raise ValueError("TUMTraf archive MD5 does not match Drive manifest")
    expected_root = PurePosixPath(asset.local_path).with_suffix("").as_posix()
    if config["expected_source_root_relpath"] != expected_root:
        raise ValueError("TUMTraf expected source root is not the frozen asset extraction root")
    if asset.role != _ASSET_ROLE or asset.split != "external_validation":
        raise ValueError("TUMTraf Drive asset role/split is not the frozen external reference")
    expected_source_root = (_EXTRACTION_ROOT / PurePosixPath(expected_root)).resolve()
    if source_root.resolve() != expected_source_root:
        raise ValueError("TUMTraf source root is not the deterministic extracted R2_S1 root")

    input_hashes = {
        "config_sha256": config_sha256,
        "asset_manifest_sha256": asset_manifest_sha256,
        "archive_sha256": archive_sha256,
        "archive_md5": archive_md5,
    }
    source_files = _source_entries(source_root, str(config["openlabel_glob"]))
    samples: list[R2ObjectSample] = []
    for entry in source_files:
        frame = load_r2_frame(source_root / str(entry["path"]), subset=_SUBSET)
        samples.extend(frame.samples)

    references, exclusions = derive_lidar_annotation_speeds(samples)
    references.sort(key=lambda item: (*item.identity, item.segment_index))
    exclusions.sort(
        key=lambda item: (
            *item.identity,
            -1 if item.segment_index is None else item.segment_index,
            item.reason,
        )
    )
    conservation = _validate_conservation(samples, references, exclusions)
    conservation["source_file_count"] = len(source_files)
    _verify_inputs_unchanged(
        config_path=config_path,
        asset_manifest_path=asset_manifest_path,
        archive_path=archive_path,
        source_root=source_root,
        openlabel_glob=str(config["openlabel_glob"]),
        expected_hashes=input_hashes,
        expected_source_files=source_files,
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", suffix=".part", dir=output_dir.parent)
    )
    published = False
    try:
        _write_references(staging / "references.csv", references)
        _write_exclusions(staging / "exclusions.csv", exclusions)
        output_hashes = {
            name: sha256_file(staging / name) for name in ("references.csv", "exclusions.csv")
        }
        manifest_without_hash: dict[str, Any] = {
            "schema_version": 1,
            "artifact_kind": "tumtraf_r2_reference_inventory",
            "dataset_id": "tumtraf",
            "subset": _SUBSET,
            "split": "external_validation",
            "role": _ROLE,
            "direct_ground_truth": False,
            "parameter_tuning_permitted": False,
            "may_update_utfpr_parameters": False,
            "source": _SOURCE,
            "openlabel_glob": config["openlabel_glob"],
            "camera_streams": list(_CAMERA_STREAMS),
            "expected_source_root_relpath": config["expected_source_root_relpath"],
            "asset": {
                "asset_id": asset.asset_id,
                "file_id": asset.file_id,
                "remote_name": asset.remote_name,
                "local_path": asset.local_path,
                "size_bytes": asset.size_bytes,
                "drive_md5": asset.drive_md5,
                "role": asset.role,
                "split": asset.split,
            },
            "inputs": {
                "config": {
                    "name": config_path.name,
                    "sha256": input_hashes["config_sha256"],
                },
                "asset_manifest": {
                    "name": asset_manifest_path.name,
                    "sha256": input_hashes["asset_manifest_sha256"],
                },
                "archive": {
                    "name": archive_path.name,
                    "size_bytes": archive_size,
                    "md5": archive_md5,
                    "sha256": input_hashes["archive_sha256"],
                },
                "source_tree_hash": canonical_hash({"files": source_files}),
                "source_files": source_files,
            },
            "conservation": conservation,
            "external_validation_gate": {
                "reference_count": len(references),
                "min_reference_count": int(config["min_reference_count"]),
                "passed": len(references) >= int(config["min_reference_count"]),
                "stop_reason": (
                    ""
                    if len(references) >= int(config["min_reference_count"])
                    else "reference_count_below_minimum"
                ),
            },
            "output_hashes": output_hashes,
        }
        manifest = {
            **manifest_without_hash,
            "inventory_hash": canonical_hash(manifest_without_hash),
        }
        _write_json(staging / "manifest.json", manifest)
        verify_inventory(staging)
        _verify_inputs_unchanged(
            config_path=config_path,
            asset_manifest_path=asset_manifest_path,
            archive_path=archive_path,
            source_root=source_root,
            openlabel_glob=str(config["openlabel_glob"]),
            expected_hashes=input_hashes,
            expected_source_files=source_files,
        )
        if output_dir.exists() or output_dir.is_symlink():
            raise ValueError(f"output path already exists: {output_dir}")
        os.replace(staging, output_dir)
        published = True
        return manifest
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def verify_inventory(output_dir: Path) -> dict[str, Any]:
    """Verify the immutable inventory contents and its conservation ledger."""
    if not output_dir.is_dir() or output_dir.is_symlink():
        raise ValueError(f"inventory is not a regular directory: {output_dir}")
    if {path.name for path in output_dir.iterdir()} != _OUTPUT_FILES:
        raise ValueError("inventory files differ from schema version 1")
    manifest = _json_mapping(output_dir / "manifest.json")
    inventory_hash = manifest.pop("inventory_hash", None)
    if inventory_hash != canonical_hash(manifest):
        raise ValueError("inventory hash mismatch")
    _validate_manifest_semantics(manifest)
    output_hashes = _mapping(manifest.get("output_hashes"), "output_hashes")
    if set(output_hashes) != {"references.csv", "exclusions.csv"}:
        raise ValueError("inventory output hashes differ from schema version 1")
    for name in ("references.csv", "exclusions.csv"):
        if sha256_file(output_dir / name) != output_hashes.get(name):
            raise ValueError(f"{name} SHA256 mismatch")

    references = _read_csv(output_dir / "references.csv", _REFERENCE_FIELDS)
    exclusions = _read_csv(output_dir / "exclusions.csv", _EXCLUSION_FIELDS)
    _verify_output_ledger(references, exclusions, manifest["conservation"])
    return {**manifest, "inventory_hash": inventory_hash}


def _load_config(path: Path) -> tuple[dict[str, Any], str]:
    _require_regular_file(path, "config")
    try:
        source = path.read_bytes()
        payload = yaml.safe_load(source)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid TUMTraf inventory config: {path}") from exc
    config = _mapping(payload, "TUMTraf inventory config")
    if set(config) != _CONFIG_FIELDS:
        raise ValueError("TUMTraf inventory config fields differ from schema version 1")
    expected = {
        "schema_version": 1,
        "dataset_id": "tumtraf",
        "subset": _SUBSET,
        "split": "external_validation",
        "role": _ROLE,
        "direct_ground_truth": False,
        "parameter_tuning_permitted": False,
        "may_update_utfpr_parameters": False,
        "source": _SOURCE,
    }
    if type(config.get("schema_version")) is not int:
        raise ValueError("TUMTraf inventory schema_version must be integer 1")
    for field in (
        "direct_ground_truth",
        "parameter_tuning_permitted",
        "may_update_utfpr_parameters",
    ):
        if type(config.get(field)) is not bool:
            raise ValueError(f"TUMTraf inventory {field} must be boolean")
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"TUMTraf inventory {field} must be {value!r}; only R2_S1 is frozen")
    if not isinstance(config.get("openlabel_glob"), str) or not config["openlabel_glob"].strip():
        raise ValueError("TUMTraf inventory requires an explicit openlabel_glob")
    if tuple(config.get("camera_streams", ())) != _CAMERA_STREAMS:
        raise ValueError("TUMTraf inventory camera_streams are frozen to the two south cameras")
    if not isinstance(config.get("asset_name"), str) or not config["asset_name"].strip():
        raise ValueError("TUMTraf inventory requires the frozen R2_S1 asset_name")
    if config["asset_name"] != "a9_dataset_r02_s01.zip":
        raise ValueError("TUMTraf inventory asset_name is frozen to R2_S1")
    if (
        not isinstance(config.get("expected_source_root_relpath"), str)
        or not config["expected_source_root_relpath"].strip()
    ):
        raise ValueError("TUMTraf inventory requires expected_source_root_relpath")
    expected_root = PurePosixPath(str(config["expected_source_root_relpath"]))
    if expected_root.is_absolute() or ".." in expected_root.parts:
        raise ValueError("TUMTraf expected_source_root_relpath must be relative and safe")
    minimum = config.get("min_reference_count")
    if minimum != 30 or type(minimum) is not int:
        raise ValueError("TUMTraf inventory min_reference_count is frozen to 30")
    return config, hashlib.sha256(source).hexdigest()


def _source_entries(source_root: Path, pattern: str) -> list[dict[str, Any]]:
    paths = sorted(
        (path for path in source_root.glob(pattern) if path.is_file()),
        key=lambda path: path.relative_to(source_root).as_posix(),
    )
    if not paths:
        raise ValueError(f"openlabel_glob matched no files: {pattern}")
    return [
        {
            "path": path.relative_to(source_root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in paths
    ]


def _validate_conservation(
    samples: Sequence[R2ObjectSample],
    references: Sequence[LidarAnnotationSpeed],
    exclusions: Sequence[TrackExclusion],
) -> dict[str, Any]:
    if any(sample.subset != _SUBSET for sample in samples):
        raise ValueError("TUMTraf source samples are not bound to R2_S1")
    input_identities = {sample.identity for sample in samples}
    accepted_keys = {(item.identity, item.segment_index) for item in references}
    segment_excluded_keys = {
        (item.identity, item.segment_index) for item in exclusions if item.segment_index is not None
    }
    whole_excluded = [item for item in exclusions if item.segment_index is None]
    whole_excluded_identities = {item.identity for item in whole_excluded}
    if len(accepted_keys) != len(references):
        raise ValueError("duplicate accepted TUMTraf trajectory segment")
    if len(segment_excluded_keys) != sum(item.segment_index is not None for item in exclusions):
        raise ValueError("duplicate excluded TUMTraf trajectory segment")
    if len(whole_excluded_identities) != len(whole_excluded):
        raise ValueError("duplicate whole-track TUMTraf exclusion")
    if accepted_keys & segment_excluded_keys:
        raise ValueError("accepted and excluded TUMTraf segment keys overlap")
    segmented_identities = {identity for identity, _ in accepted_keys | segment_excluded_keys}
    if segmented_identities & whole_excluded_identities:
        raise ValueError("whole-track exclusion overlaps evaluated TUMTraf segment")
    accounted_identities = segmented_identities | whole_excluded_identities
    if input_identities != accounted_identities:
        raise ValueError("TUMTraf input track identities are not fully accounted")
    identity_payload = {"identities": [list(identity) for identity in sorted(input_identities)]}
    identity_hash = canonical_hash(identity_payload)
    excluded_segment_count = len(segment_excluded_keys)
    return {
        "source_file_count": None,
        "input_sample_count": len(samples),
        "input_track_count": len(input_identities),
        "reference_count": len(references),
        "excluded_segment_count": excluded_segment_count,
        "excluded_track_count": len(whole_excluded),
        "evaluated_segment_count": len(references) + excluded_segment_count,
        "accounted_track_count": len(accounted_identities),
        "unaccounted_track_count": 0,
        "input_track_identities_hash": identity_hash,
        "accounted_track_identities_hash": identity_hash,
        "passed": True,
    }


def _verify_output_ledger(
    references: Sequence[dict[str, str]],
    exclusions: Sequence[dict[str, str]],
    raw_conservation: Any,
) -> None:
    conservation = _mapping(raw_conservation, "conservation")
    accepted_keys = {(_row_identity(row), _segment_index(row, required=True)) for row in references}
    if len(accepted_keys) != len(references):
        raise ValueError("duplicate accepted segment in references.csv")
    if any(row.get("source") != _SOURCE for row in references):
        raise ValueError("references.csv source is not trajectory-derived")
    segment_excluded_keys = {
        (_row_identity(row), _segment_index(row, required=True))
        for row in exclusions
        if row.get("segment_index") != ""
    }
    whole_excluded = [row for row in exclusions if row.get("segment_index") == ""]
    whole_identities = {_row_identity(row) for row in whole_excluded}
    if len(segment_excluded_keys) != len(exclusions) - len(whole_excluded):
        raise ValueError("duplicate excluded segment in exclusions.csv")
    if len(whole_identities) != len(whole_excluded):
        raise ValueError("duplicate whole-track exclusion in exclusions.csv")
    if accepted_keys & segment_excluded_keys:
        raise ValueError("accepted and excluded CSV segment keys overlap")
    segmented_identities = {identity for identity, _ in accepted_keys | segment_excluded_keys}
    if segmented_identities & whole_identities:
        raise ValueError("whole-track exclusion overlaps CSV segment")
    accounted = segmented_identities | whole_identities
    accounted_hash = canonical_hash(
        {"identities": [list(identity) for identity in sorted(accounted)]}
    )
    checks = {
        "reference_count": len(references),
        "excluded_segment_count": len(segment_excluded_keys),
        "excluded_track_count": len(whole_excluded),
        "evaluated_segment_count": len(references) + len(segment_excluded_keys),
        "accounted_track_count": len(accounted),
        "accounted_track_identities_hash": accounted_hash,
    }
    for field, actual in checks.items():
        if conservation.get(field) != actual:
            raise ValueError(f"inventory conservation {field} mismatch")
    if (
        conservation.get("passed") is not True
        or conservation.get("unaccounted_track_count") != 0
        or conservation.get("input_track_count") != len(accounted)
        or conservation.get("input_track_identities_hash") != accounted_hash
    ):
        raise ValueError("inventory track conservation mismatch")


def _write_references(path: Path, references: Sequence[LidarAnnotationSpeed]) -> None:
    rows = []
    for item in references:
        subset, sensor_id, uuid = item.identity
        rows.append(
            {
                "subset": subset,
                "sensor_id": sensor_id,
                "uuid": uuid,
                "segment_index": item.segment_index,
                "class_name": item.class_name,
                "start_timestamp_ns": item.start_timestamp_ns,
                "end_timestamp_ns": item.end_timestamp_ns,
                "reference_timestamp_ns": item.reference_timestamp_ns,
                "point_count": item.point_count,
                "duration_s": item.duration_s,
                "path_length_m": item.path_length_m,
                "reference_speed_mps": item.speed_mps,
                "reference_speed_kmh": item.speed_kmh,
                "within_track_speed_sigma_mps": item.within_track_speed_sigma_mps,
                "method": item.method,
                "source": item.source,
            }
        )
    _write_csv(path, _REFERENCE_FIELDS, rows)


def _write_exclusions(path: Path, exclusions: Sequence[TrackExclusion]) -> None:
    rows = []
    for item in exclusions:
        subset, sensor_id, uuid = item.identity
        rows.append(
            {
                "subset": subset,
                "sensor_id": sensor_id,
                "uuid": uuid,
                "segment_index": "" if item.segment_index is None else item.segment_index,
                "reason": item.reason,
            }
        )
    _write_csv(path, _EXCLUSION_FIELDS, rows)


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path, fields: Sequence[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != tuple(fields):
            raise ValueError(f"{path.name} fields differ from schema version 1")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"malformed row in {path.name}")
    return rows


def _validate_manifest_semantics(manifest: Mapping[str, Any]) -> None:
    expected = {
        "schema_version": 1,
        "artifact_kind": "tumtraf_r2_reference_inventory",
        "dataset_id": "tumtraf",
        "subset": _SUBSET,
        "split": "external_validation",
        "role": _ROLE,
        "direct_ground_truth": False,
        "parameter_tuning_permitted": False,
        "may_update_utfpr_parameters": False,
        "source": _SOURCE,
    }
    if any(manifest.get(field) != value for field, value in expected.items()):
        raise ValueError("inventory semantic labels differ from frozen R2_S1 protocol")
    root = manifest.get("expected_source_root_relpath")
    if not isinstance(root, str) or not root.endswith("R2_S1/a9_dataset_r02_s01"):
        raise ValueError("inventory source root is not frozen to R2_S1")
    if tuple(manifest.get("camera_streams", ())) != _CAMERA_STREAMS:
        raise ValueError("inventory camera_streams are not frozen to the two south cameras")
    asset = _mapping(manifest.get("asset"), "asset")
    required_asset_fields = {
        "asset_id",
        "file_id",
        "remote_name",
        "local_path",
        "size_bytes",
        "drive_md5",
        "role",
        "split",
    }
    if set(asset) != required_asset_fields:
        raise ValueError("inventory asset fields differ from schema version 1")
    if (
        asset["asset_id"] != "a9_dataset_r02_s01.zip"
        or asset["remote_name"] != "a9_dataset_r02_s01.zip"
        or asset["role"] != _ASSET_ROLE
        or asset["split"] != "external_validation"
    ):
        raise ValueError("inventory Drive asset labels differ from frozen R2_S1 protocol")
    conservation = _mapping(manifest.get("conservation"), "conservation")
    gate = _mapping(manifest.get("external_validation_gate"), "external_validation_gate")
    count = gate.get("reference_count")
    minimum = gate.get("min_reference_count")
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or isinstance(minimum, bool)
        or not isinstance(minimum, int)
        or minimum != 30
        or count != conservation.get("reference_count")
        or gate.get("passed") is not (count >= minimum)
        or gate.get("stop_reason") != ("" if count >= minimum else "reference_count_below_minimum")
    ):
        raise ValueError("inventory external validation gate is invalid")
    inputs = _mapping(manifest.get("inputs"), "inputs")
    archive_input = _mapping(inputs.get("archive"), "inputs.archive")
    if (
        archive_input.get("name") != asset["remote_name"]
        or archive_input.get("size_bytes") != asset["size_bytes"]
        or archive_input.get("md5") != asset["drive_md5"]
    ):
        raise ValueError("inventory archive provenance does not match Drive asset")
    files = inputs.get("source_files")
    if not isinstance(files, list) or inputs.get("source_tree_hash") != canonical_hash(
        {"files": files}
    ):
        raise ValueError("inventory source tree hash mismatch")
    if conservation.get("source_file_count") != len(files):
        raise ValueError("inventory source file count mismatch")


def _verify_inputs_unchanged(
    *,
    config_path: Path,
    asset_manifest_path: Path,
    archive_path: Path,
    source_root: Path,
    openlabel_glob: str,
    expected_hashes: Mapping[str, str],
    expected_source_files: Sequence[Mapping[str, Any]],
) -> None:
    archive_size, archive_md5, archive_sha256 = _archive_digests(archive_path)
    actual = {
        "config_sha256": sha256_file(config_path),
        "asset_manifest_sha256": sha256_file(asset_manifest_path),
        "archive_sha256": archive_sha256,
        "archive_md5": archive_md5,
    }
    if actual != dict(expected_hashes):
        raise ValueError("TUMTraf inventory input changed during preparation")
    if _source_entries(source_root, openlabel_glob) != list(expected_source_files):
        raise ValueError("TUMTraf OpenLABEL source tree changed during preparation")


def _row_identity(row: Mapping[str, str]) -> tuple[str, str, str]:
    identity = (row.get("subset", ""), row.get("sensor_id", ""), row.get("uuid", ""))
    if identity[0] != _SUBSET or any(not value for value in identity):
        raise ValueError("invalid TUMTraf identity in inventory CSV")
    return identity


def _segment_index(row: Mapping[str, str], *, required: bool) -> int | None:
    raw = row.get("segment_index", "")
    if raw == "" and not required:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("invalid TUMTraf segment_index in inventory CSV") from exc
    if value < 0:
        raise ValueError("TUMTraf segment_index must be non-negative")
    return value


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with string keys")
    return dict(value)


def _json_mapping(path: Path) -> dict[str, Any]:
    try:
        return _mapping(json.loads(path.read_text(encoding="utf-8")), path.name)
    except (json.JSONDecodeError, OSError, UnicodeError) as exc:
        raise ValueError(f"invalid {path.name}") from exc


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _require_regular_file(path: Path, label: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{label} is not a regular file: {path}")


def _archive_digests(path: Path) -> tuple[int, str, str]:
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            md5.update(chunk)
            sha256.update(chunk)
    return size, md5.hexdigest(), sha256.hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the frozen TUMTraf R2_S1 inventory")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--asset-manifest", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    prepare_inventory(
        args.config,
        source_root=args.source_root,
        asset_manifest_path=args.asset_manifest,
        archive_path=args.archive,
        output_dir=args.output_dir,
    )
    print(f"prepared: {args.output_dir}")


if __name__ == "__main__":
    main()
