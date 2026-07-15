"""Metadata-only camera linkage audit for the frozen TUMTraf R2_S1 asset."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from ops.evidence.core import canonical_hash, sha256_file

_SUBSET = "R2_S1"
_DATASET_ID = "tumtraf"
_ROLE = "lidar_annotation_trajectory_derived_reference"
_SOURCE = "tumtraf_lidar_annotation_track"
_LIDAR_COORDINATE_SYSTEM = "s110_lidar_ouster_south"
_STREAMS = (
    "s110_camera_basler_south1_8mm",
    "s110_camera_basler_south2_8mm",
)
_CONFIG_STREAMS_FIELD = "camera_streams"


def audit_camera_linkage(
    *,
    source_root: Path,
    config_path: Path,
    inventory_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Audit R2_S1 image references and calibration metadata without decoding images."""
    source_root = _regular_directory(source_root, "source root")
    config_bytes, config = _load_config(config_path)
    inventory_bytes, inventory = _load_inventory(inventory_path)
    _validate_config(config)
    _validate_inventory(inventory)
    inventory_config = _mapping(inventory["inputs"].get("config"), "inventory inputs.config")
    if inventory_config.get("sha256") != hashlib.sha256(config_bytes).hexdigest():
        raise ValueError("camera audit config hash differs from the frozen inventory")
    expected_source_root = _expected_dataset_root(source_root, str(config["openlabel_glob"]))
    source_entries = _validate_source_entries(source_root, config, inventory)

    stream_metadata: dict[str, dict[str, Any]] = {}
    metadata_errors: list[dict[str, str]] = []
    image_reference_counts = {stream: 0 for stream in _STREAMS}
    image_paths: dict[str, set[Path]] = {stream: set() for stream in _STREAMS}
    image_file_counts = {stream: 0 for stream in _STREAMS}
    offsets: dict[str, list[float]] = {stream: [] for stream in _STREAMS}
    labels_with_two_refs = 0
    label_paths = [source_root / str(entry["path"]) for entry in source_entries]

    for label_path in label_paths:
        relative = label_path.relative_to(source_root).as_posix()
        try:
            payload = _load_json(label_path)
            label_metadata = _inspect_label(
                payload,
                label_path=label_path,
                dataset_root=expected_source_root,
                streams=_STREAMS,
            )
        except ValueError as exc:
            metadata_errors.append({"file": relative, "reason": str(exc)})
            continue

        if label_metadata["has_two_references"]:
            labels_with_two_refs += 1
        for stream in _STREAMS:
            stream_metadata[stream] = _merge_stream_metadata(
                stream_metadata.get(stream), label_metadata["stream_metadata"][stream]
            )
            image_reference_counts[stream] += 1 if stream in label_metadata["images"] else 0
            image_info = label_metadata["images"].get(stream)
            if image_info is None:
                continue
            image_path = image_info["path"]
            image_paths[stream].add(image_path)
            if image_info["exists"]:
                image_file_counts[stream] += 1
            offsets[stream].append(image_info["offset_ms"])

    # A duplicate reference is a metadata problem even if the same file exists.
    image_file_counts = {
        stream: len(paths & _existing_regular_files(paths)) for stream, paths in image_paths.items()
    }
    label_count = len(label_paths)
    image_files_complete = all(
        image_reference_counts[stream] == label_count and image_file_counts[stream] == label_count
        for stream in _STREAMS
    )
    metadata_complete = (
        not metadata_errors
        and labels_with_two_refs == label_count
        and all(
            metadata.get("valid", False) and metadata.get("consistent", False)
            for metadata in stream_metadata.values()
        )
    )
    reference_gate = _reference_gate(inventory)
    result: dict[str, Any] = {
        "schema_version": 2,
        "artifact_kind": "tumtraf_r2_camera_linkage_audit",
        "dataset_id": _DATASET_ID,
        "subset": _SUBSET,
        "role": _ROLE,
        "source": _SOURCE,
        "pixel_data_read": False,
        "metadata_complete": metadata_complete,
        "image_files_complete": image_files_complete,
        "reference_count_gate_from_inventory": reference_gate,
        "feasibility_gate": {
            "metadata_complete": metadata_complete,
            "image_files_complete": image_files_complete,
            "reference_count_gate_from_inventory": reference_gate,
        },
        "camera_streams": list(_STREAMS),
        "label_count": label_count,
        "labels_with_two_image_references": labels_with_two_refs,
        "image_reference_counts": image_reference_counts,
        "image_file_counts": image_file_counts,
        "stream_metadata": stream_metadata,
        "metadata_errors": metadata_errors,
        "timestamp_offsets_ms": {stream: _summary(values) for stream, values in offsets.items()},
        "absolute_timestamp_offsets_ms": {
            stream: _summary([abs(value) for value in values]) for stream, values in offsets.items()
        },
        "inputs": {
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "inventory_manifest_sha256": hashlib.sha256(inventory_bytes).hexdigest(),
            "inventory_hash": inventory["inventory_hash"],
            "source_tree_hash": inventory["inputs"]["source_tree_hash"],
            "source_file_count": len(source_entries),
            "source_files": source_entries,
        },
        "provenance": _provenance(output_path),
    }
    _write_canonical(output_path, result)
    return result


def _load_config(path: Path) -> tuple[bytes, dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"config is not a regular file: {path}")
    raw = path.read_bytes()
    try:
        payload = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ValueError("invalid TUMTraf camera audit config") from exc
    if not isinstance(payload, dict):
        raise ValueError("camera audit config must be an object")
    return raw, payload


def _load_inventory(path: Path) -> tuple[bytes, dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"inventory is not a regular file: {path}")
    raw = path.read_bytes()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid TUMTraf inventory JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("TUMTraf inventory must be an object")
    return raw, payload


def _validate_config(config: Mapping[str, Any]) -> None:
    expected = {
        "schema_version": 1,
        "dataset_id": _DATASET_ID,
        "subset": _SUBSET,
        "split": "external_validation",
        "role": _ROLE,
        "direct_ground_truth": False,
        "parameter_tuning_permitted": False,
        "may_update_utfpr_parameters": False,
        "source": _SOURCE,
        "min_reference_count": 30,
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"camera audit config {field} must be {value!r}")
    streams = config.get(_CONFIG_STREAMS_FIELD)
    if streams != list(_STREAMS) and streams != tuple(_STREAMS):
        raise ValueError("camera audit config camera_streams must declare the frozen south streams")
    pattern = config.get("openlabel_glob")
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("camera audit config requires openlabel_glob")
    relative = PurePosixPath(pattern)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("camera audit openlabel_glob must be relative and safe")


def _validate_inventory(inventory: Mapping[str, Any]) -> None:
    expected = {
        "schema_version": 1,
        "artifact_kind": "tumtraf_r2_reference_inventory",
        "dataset_id": _DATASET_ID,
        "subset": _SUBSET,
        "split": "external_validation",
        "role": _ROLE,
        "direct_ground_truth": False,
        "parameter_tuning_permitted": False,
        "may_update_utfpr_parameters": False,
        "source": _SOURCE,
    }
    if any(inventory.get(field) != value for field, value in expected.items()):
        raise ValueError("TUMTraf inventory semantics differ from the frozen R2_S1 protocol")
    expected_hash = inventory.get("inventory_hash")
    if not isinstance(expected_hash, str):
        raise ValueError("TUMTraf inventory inventory_hash is missing")
    without_hash = {key: value for key, value in inventory.items() if key != "inventory_hash"}
    if canonical_hash(without_hash) != expected_hash:
        raise ValueError("TUMTraf inventory_hash does not match manifest contents")
    inputs = inventory.get("inputs")
    if not isinstance(inputs, Mapping):
        raise ValueError("TUMTraf inventory inputs are missing")
    source_files = inputs.get("source_files")
    if not isinstance(source_files, list) or not source_files:
        raise ValueError("TUMTraf inventory source_files are missing")
    gate = inventory.get("external_validation_gate")
    if not isinstance(gate, Mapping):
        raise ValueError("TUMTraf inventory external validation gate is missing")


def _expected_dataset_root(source_root: Path, pattern: str) -> Path:
    first = PurePosixPath(pattern).parts[0]
    dataset_root = (source_root / first).resolve()
    if not dataset_root.is_dir() or not dataset_root.is_relative_to(source_root):
        raise ValueError("TUMTraf source root does not contain the frozen dataset root")
    return dataset_root


def _validate_source_entries(
    source_root: Path,
    config: Mapping[str, Any],
    inventory: Mapping[str, Any],
) -> list[dict[str, Any]]:
    inputs = inventory["inputs"]
    raw_entries = inputs["source_files"]
    entries: list[dict[str, Any]] = []
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, Mapping):
            raise ValueError("TUMTraf inventory source entry must be an object")
        relative = raw_entry.get("path")
        if not isinstance(relative, str):
            raise ValueError("TUMTraf inventory source entry path is missing")
        safe = PurePosixPath(relative)
        if safe.is_absolute() or ".." in safe.parts or not relative.endswith(".json"):
            raise ValueError("TUMTraf inventory source entry path is unsafe")
        path = source_root / safe
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(source_root)
        ):
            raise ValueError(f"TUMTraf source entry is not a regular in-root file: {relative}")
        expected_size = raw_entry.get("size_bytes")
        expected_sha = raw_entry.get("sha256")
        if path.stat().st_size != expected_size or sha256_file(path) != expected_sha:
            raise ValueError(f"TUMTraf source entry hash mismatch: {relative}")
        entries.append({"path": relative, "size_bytes": expected_size, "sha256": expected_sha})
    entries.sort(key=lambda entry: str(entry["path"]))
    pattern = str(config["openlabel_glob"])
    discovered = sorted(
        path.relative_to(source_root).as_posix()
        for path in source_root.glob(pattern)
        if path.is_file() and not path.is_symlink()
    )
    if discovered != [str(entry["path"]) for entry in entries]:
        raise ValueError("TUMTraf source files differ from the frozen inventory")
    source_tree_hash = inputs.get("source_tree_hash")
    if source_tree_hash != canonical_hash({"files": entries}):
        raise ValueError("TUMTraf source_tree_hash does not match source files")
    return entries


def _inspect_label(
    payload: Mapping[str, Any],
    *,
    label_path: Path,
    dataset_root: Path,
    streams: Sequence[str],
) -> dict[str, Any]:
    openlabel = _mapping(payload.get("openlabel"), "openlabel")
    raw_streams = _mapping(openlabel.get("streams"), "openlabel.streams")
    coordinates = _mapping(openlabel.get("coordinate_systems"), "openlabel.coordinate_systems")
    stream_metadata: dict[str, dict[str, Any]] = {}
    for stream in streams:
        raw_stream = _mapping(raw_streams.get(stream), f"stream {stream}")
        coordinate_name = raw_stream.get("coordinate_system", stream)
        if not isinstance(coordinate_name, str) or not coordinate_name.strip():
            raise ValueError(f"stream {stream} coordinate system is missing")
        if coordinate_name != stream:
            raise ValueError(f"stream {stream} must use its matching camera coordinate system")
        coordinate_chain = _coordinate_chain(coordinates, coordinate_name)
        pose_values = tuple(coordinate_chain[0]["matrix4x4"])
        properties = _mapping(raw_stream.get("stream_properties"), f"stream {stream} properties")
        intrinsics = _mapping(
            properties.get("intrinsics_pinhole"), f"stream {stream} intrinsics_pinhole"
        )
        intrinsic_values = _finite_matrix(
            intrinsics.get("camera_matrix_3x4"), 12, f"{stream}.camera_matrix_3x4"
        )
        width = _positive_int(intrinsics.get("width_px"), f"{stream}.width_px")
        height = _positive_int(intrinsics.get("height_px"), f"{stream}.height_px")
        stream_metadata[stream] = {
            "valid": True,
            "consistent": True,
            "coordinate_system": coordinate_name,
            "parent_chain": [entry["name"] for entry in coordinate_chain],
            "coordinate_chain": list(coordinate_chain),
            "intrinsics_shape": [3, 4],
            "intrinsics_finite": all(math.isfinite(value) for value in intrinsic_values),
            "pose_shape": [4, 4],
            "pose_finite": all(math.isfinite(value) for value in pose_values),
            "width_px": width,
            "height_px": height,
            "signature": canonical_hash(
                {
                    "coordinate_system": coordinate_name,
                    "coordinate_chain": coordinate_chain,
                    "intrinsics": intrinsic_values,
                    "width_px": width,
                    "height_px": height,
                }
            ),
        }

    frames = _mapping(openlabel.get("frames"), "openlabel.frames")
    if len(frames) != 1:
        raise ValueError("TUMTraf camera audit requires exactly one frame per label")
    frame = _mapping(next(iter(frames.values())), "frame")
    properties = _mapping(frame.get("frame_properties"), "frame_properties")
    raw_names = properties.get("image_file_names")
    if not isinstance(raw_names, Sequence) or isinstance(raw_names, (str, bytes)):
        raise ValueError("frame_properties.image_file_names must be an array")
    names = [name for name in raw_names if isinstance(name, str) and name.strip()]
    if len(names) != len(streams) or len(set(names)) != len(names):
        raise ValueError("each TUMTraf label must reference two distinct camera images")
    lidar_timestamp_ns = _timestamp_ns(label_path.name, ".json")
    images: dict[str, dict[str, Any]] = {}
    for stream in streams:
        matching = [name for name in names if name.endswith(f"_{stream}.jpg")]
        if len(matching) != 1:
            raise ValueError(f"label does not contain one image reference for {stream}")
        image_name = matching[0]
        image_path = (dataset_root / "images" / stream / image_name).resolve()
        if not image_path.is_relative_to(dataset_root):
            raise ValueError(f"image reference escapes TUMTraf dataset root: {image_name}")
        exists = image_path.is_file() and not image_path.is_symlink()
        image_timestamp_ns = _timestamp_ns(image_name, ".jpg")
        images[stream] = {
            "path": image_path,
            "exists": exists,
            "offset_ms": (image_timestamp_ns - lidar_timestamp_ns) / 1_000_000.0,
        }
    return {
        "has_two_references": True,
        "stream_metadata": stream_metadata,
        "images": images,
    }


def _coordinate_chain(coordinates: Mapping[str, Any], start: str) -> tuple[dict[str, Any], ...]:
    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    current = start
    while True:
        if current in seen:
            raise ValueError(f"coordinate system cycle at {current}")
        seen.add(current)
        coordinate = _mapping(coordinates.get(current), f"coordinate system {current}")
        if "parent" not in coordinate or not isinstance(coordinate["parent"], str):
            raise ValueError(f"coordinate system {current} parent is missing")
        parent = coordinate["parent"].strip()
        matrix: tuple[float, ...] | None = None
        if parent:
            pose = _mapping(coordinate.get("pose_wrt_parent"), f"coordinate system {current} pose")
            matrix = _finite_matrix(pose.get("matrix4x4"), 16, f"{current}.matrix4x4")
            if parent not in coordinates:
                raise ValueError(f"coordinate system {current} parent is undeclared: {parent}")
        chain.append(
            {
                "name": current,
                "parent": parent or None,
                "matrix4x4": list(matrix) if matrix is not None else None,
            }
        )
        if not parent:
            break
        current = parent
    if _LIDAR_COORDINATE_SYSTEM not in {entry["name"] for entry in chain}:
        raise ValueError(f"camera coordinate chain does not reach {_LIDAR_COORDINATE_SYSTEM}")
    return tuple(chain)


def _merge_stream_metadata(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
) -> dict[str, Any]:
    if previous is None:
        return dict(current)
    merged = dict(previous)
    merged["consistent"] = bool(previous.get("consistent")) and (
        previous.get("signature") == current.get("signature")
    )
    return merged


def _reference_gate(inventory: Mapping[str, Any]) -> dict[str, Any]:
    gate = inventory["external_validation_gate"]
    count = gate.get("reference_count")
    minimum = gate.get("min_reference_count")
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or minimum != 30
        or gate.get("passed") is not (count >= minimum)
    ):
        raise ValueError("TUMTraf inventory reference-count gate is invalid")
    return {
        "reference_count": count,
        "min_reference_count": minimum,
        "passed": gate.get("passed"),
    }


def _summary(values: Sequence[float]) -> dict[str, Any] | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": _percentile(ordered, 0.5),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
        "p95": _percentile(ordered, 0.95),
    }


def _percentile(values: Sequence[float], quantile: float) -> float:
    position = (len(values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(values[lower])
    weight = position - lower
    return float(values[lower] + weight * (values[upper] - values[lower]))


def _write_canonical(path: Path, result: Mapping[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise ValueError(f"audit output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    path.write_text(payload, encoding="utf-8", newline="")
    path.with_suffix(".sha256").write_text(
        hashlib.sha256(payload.encode("utf-8")).hexdigest() + "\n",
        encoding="utf-8",
        newline="",
    )


def _provenance(output_path: Path) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "command": shlex.join([sys.executable, *sys.argv]),
        "output_path": str(output_path),
    }


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid TUMTraf OpenLABEL JSON: {path.name}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"TUMTraf OpenLABEL root must be an object: {path.name}")
    return payload


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _finite_matrix(value: Any, expected: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be a finite matrix")
    flattened: list[Any] = []
    for item in value:
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            flattened.extend(item)
        else:
            flattened.append(item)
    if len(flattened) != expected:
        raise ValueError(f"{field} must contain {expected} values")
    try:
        numbers = tuple(float(item) for item in flattened)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must contain numeric values") from exc
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError(f"{field} must contain finite values")
    return numbers


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _timestamp_ns(name: str, suffix: str) -> int:
    path = Path(name)
    if path.suffix.lower() != suffix or len(path.stem.split("_", 2)) != 3:
        raise ValueError(f"invalid TUMTraf timestamp filename: {name}")
    seconds_text, nanos_text, sensor = path.stem.split("_", 2)
    if not sensor:
        raise ValueError(f"invalid TUMTraf timestamp filename: {name}")
    try:
        seconds = int(seconds_text)
        nanos = int(nanos_text)
    except ValueError as exc:
        raise ValueError(f"invalid TUMTraf timestamp filename: {name}") from exc
    if seconds < 0 or nanos < 0 or nanos >= 1_000_000_000:
        raise ValueError(f"invalid TUMTraf timestamp filename: {name}")
    return seconds * 1_000_000_000 + nanos


def _regular_directory(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_dir() or path.is_symlink():
        raise ValueError(f"{label} is not a regular directory: {path}")
    return resolved


def _existing_regular_files(paths: set[Path]) -> set[Path]:
    return {path for path in paths if path.is_file() and not path.is_symlink()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = audit_camera_linkage(
        source_root=args.source_root,
        config_path=args.config,
        inventory_path=args.inventory,
        output_path=args.output,
    )
    print(
        f"audited: {args.output} "
        f"metadata_complete={result['metadata_complete']} "
        f"image_files_complete={result['image_files_complete']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
