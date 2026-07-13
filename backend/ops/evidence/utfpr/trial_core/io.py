from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path

from infrastructure.benchmarks.utfpr_geometry import load_utfpr_geometry

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    ground_truth_association_completion_path,
    ground_truth_association_manifest_path,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_observation_cache,
    load_observation_cache_manifest,
    load_truth_events_csv,
)
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.replay import validate_interval_association_coverage

from .contracts import (
    _ARTIFACT_SCHEMA_VERSION,
    _MANIFEST_FIELDS,
    UTFPRBaseTrialArtifact,
    UTFPRBaseTrialBuild,
    UTFPRBaseTrialRecord,
    UTFPRSet01TrialInputs,
    UTFPRSet01TrialSourceSpec,
    UTFPRTrialSourceHashes,
    _config_from_scalar_mapping,
    _create_loaded_inputs,
    _require_manifest_hash,
    _require_sha256,
    _required_non_negative_int,
    _required_string,
    _validate_set01_truths,
    _validate_trial_records,
)

_READ_ONLY = os.O_RDONLY
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0)


def load_set01_trial_inputs(spec: UTFPRSet01TrialSourceSpec) -> UTFPRSet01TrialInputs:
    if not isinstance(spec, UTFPRSet01TrialSourceSpec):
        raise TypeError("spec must be UTFPRSet01TrialSourceSpec")
    bundle_files, cache_files = _read_bundle_files(spec.bundle_dir)
    manifest_bytes = bundle_files["bundle_manifest.json"]
    if _sha256_bytes(manifest_bytes) != spec.bundle_manifest_sha256:
        raise ValueError("bundle manifest SHA256 differs from source specification")
    manifest = _json_object_bytes(manifest_bytes, "bundle_manifest.json")
    _validate_bundle_manifest(manifest)

    truth_bytes = bundle_files["truth_events.csv"]
    truth_hash = _sha256_bytes(truth_bytes)
    if truth_hash != _require_manifest_hash(manifest, "truth_events_sha256"):
        raise ValueError("truth events SHA256 differs from bundle manifest")

    lanes_bytes = _read_regular_file(spec.lanes_path, "UTFPR lanes geometry")
    matrix_bytes = _read_regular_file(spec.matrix_path, "UTFPR matrix geometry")
    if _sha256_bytes(lanes_bytes) != spec.lanes_sha256:
        raise ValueError("lanes SHA256 differs from source specification")
    if _sha256_bytes(matrix_bytes) != spec.matrix_sha256:
        raise ValueError("matrix SHA256 differs from source specification")

    with tempfile.TemporaryDirectory(prefix="utfpr-set01-trial-") as temporary:
        root = Path(temporary)
        bundle_dir = root / "bundle"
        cache_dir = bundle_dir / "observation_cache"
        cache_dir.mkdir(parents=True)
        for name, content in bundle_files.items():
            (bundle_dir / name).write_bytes(content)
        for name, content in cache_files.items():
            (cache_dir / name).write_bytes(content)
        lanes_path = root / "lanes.xml"
        matrix_path = root / "matrix.txt"
        lanes_path.write_bytes(lanes_bytes)
        matrix_path.write_bytes(matrix_bytes)

        truth_path = bundle_dir / "truth_events.csv"
        association_path = bundle_dir / "associations.csv"
        actual_association_hash = association_artifact_hash(association_path)
        if actual_association_hash != _require_manifest_hash(
            manifest,
            "association_artifact_hash",
        ):
            raise ValueError("association artifact hash differs from bundle manifest")

        cache_manifest = load_observation_cache_manifest(cache_dir)
        cache_count = _required_non_negative_int(cache_manifest, "count")
        observation_rows, observation_hash = load_observation_cache(cache_dir)
        if len(observation_rows) != cache_count:
            raise ValueError("observation cache count mismatch")
        if observation_hash != _require_manifest_hash(manifest, "observation_cache_hash"):
            raise ValueError("observation cache hash differs from bundle manifest")

        truths = tuple(load_truth_events_csv(truth_path))
        associations = tuple(load_ground_truth_associations_csv(association_path))
        _validate_set01_truths(truths)
        expected_truth_count = _required_non_negative_int(manifest, "eligible_truth_count")
        if len(truths) != expected_truth_count:
            raise ValueError("eligible_truth_count differs from bundle manifest")
        validate_interval_association_coverage(truths, associations)

        association_manifest = load_ground_truth_association_manifest(association_path)
        identity = {
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "split": "dev",
            "camera_id": _required_string(manifest, "camera_id"),
            "clip": _required_string(manifest, "clip"),
        }
        for field_name, identity_value in identity.items():
            if cache_manifest.get(field_name) != identity_value:
                raise ValueError(f"observation cache {field_name} differs from bundle")
        for field_name in ("dataset_id", "camera_id", "clip"):
            if association_manifest.get(field_name) != identity[field_name]:
                raise ValueError(f"association manifest {field_name} differs from bundle")
        if association_manifest.get("observation_cache_hash") != observation_hash:
            raise ValueError("association manifest is not bound to observation cache")

        lanes = load_utfpr_geometry(lanes_path, matrix_path)

    source_hashes = UTFPRTrialSourceHashes(
        bundle_manifest_sha256=spec.bundle_manifest_sha256,
        truth_events_sha256=truth_hash,
        association_artifact_hash=actual_association_hash,
        observation_cache_hash=observation_hash,
        lanes_sha256=spec.lanes_sha256,
        matrix_sha256=spec.matrix_sha256,
    )
    return _create_loaded_inputs(
        truths=truths,
        associations=associations,
        observation_rows=tuple(observation_rows),
        lanes=lanes,
        source_hashes=source_hashes,
    )


def write_base_trial_artifact(output_dir: Path, build: UTFPRBaseTrialBuild) -> str:
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a Path")
    if not isinstance(build, UTFPRBaseTrialBuild):
        raise TypeError("build must be UTFPRBaseTrialBuild")
    parent_descriptor = _open_directory(
        output_dir.parent, "base trial artifact parent", create=True
    )
    try:
        try:
            os.stat(output_dir.name, dir_fd=parent_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(output_dir)
    finally:
        os.close(parent_descriptor)

    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.",
            dir=output_dir.parent,
        )
    )
    try:
        record_mappings = [record.to_mapping() for record in build.records]
        record_bytes = b"".join(
            (
                json.dumps(
                    row,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                )
                + "\n"
            ).encode("utf-8")
            for row in record_mappings
        )
        records_sha256 = _sha256_bytes(record_bytes)
        (temporary / "records.jsonl").write_bytes(record_bytes)
        manifest_without_hash = _manifest_without_artifact_hash(
            build,
            records_sha256=records_sha256,
        )
        artifact_hash = canonical_hash(manifest_without_hash)
        _write_json(
            temporary / "manifest.json",
            {**manifest_without_hash, "artifact_hash": artifact_hash},
        )
        rename_directory_noreplace(temporary, output_dir)
        return artifact_hash
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def load_base_trial_artifact(
    output_dir: Path,
    expected_artifact_hash: str,
) -> UTFPRBaseTrialArtifact:
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a Path")
    _require_sha256(expected_artifact_hash, "expected_artifact_hash")
    descriptor = _open_directory(output_dir, "base trial artifact")
    try:
        manifest_bytes = _read_regular_file_at(
            descriptor,
            "manifest.json",
            "base trial manifest",
        )
        records_bytes = _read_regular_file_at(
            descriptor,
            "records.jsonl",
            "base trial records",
        )
    finally:
        os.close(descriptor)

    manifest = _json_object_bytes(manifest_bytes, "manifest.json")
    if set(manifest) != _MANIFEST_FIELDS:
        raise ValueError("base trial manifest fields differ from schema version 1")
    schema_version = manifest.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != _ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported base trial artifact schema_version")
    artifact_hash = _require_manifest_hash(manifest, "artifact_hash")
    if artifact_hash != expected_artifact_hash:
        raise ValueError("base trial expected artifact hash mismatch")
    without_hash = dict(manifest)
    without_hash.pop("artifact_hash")
    if canonical_hash(without_hash) != artifact_hash:
        raise ValueError("base trial artifact hash mismatch")
    for field_name, expected in (
        ("dataset_id", "utfpr"),
        ("set_id", "Set01"),
        ("split", "dev"),
    ):
        if manifest.get(field_name) != expected:
            raise ValueError(f"base trial manifest {field_name} differs from trial contract")

    eligible_truth_count = _required_non_negative_int(manifest, "eligible_truth_count")
    record_count = _required_non_negative_int(manifest, "record_count")
    for field_name in (
        "projected_observation_count",
        "outside_lane_observation_count",
        "ambiguous_lane_observation_count",
    ):
        _required_non_negative_int(manifest, field_name)

    if _sha256_bytes(records_bytes) != _require_manifest_hash(manifest, "records_sha256"):
        raise ValueError("base trial records SHA256 mismatch")
    records = _parse_records(records_bytes)
    if len(records) != record_count:
        raise ValueError("base trial record_count mismatch")
    if len(records) != eligible_truth_count:
        raise ValueError("base trial eligible_truth_count mismatch")
    _validate_trial_records(records)
    records_hash = canonical_hash([record.to_mapping() for record in records])
    if records_hash != _require_manifest_hash(manifest, "records_hash"):
        raise ValueError("base trial records hash mismatch")

    source_payload = manifest.get("source_hashes")
    scalar_payload = manifest.get("scalar_config")
    if not isinstance(source_payload, Mapping) or not isinstance(scalar_payload, Mapping):
        raise ValueError("base trial manifest mappings are invalid")
    UTFPRTrialSourceHashes.from_mapping(source_payload)
    config = _config_from_scalar_mapping(scalar_payload)
    if config.configuration_hash != _require_manifest_hash(manifest, "configuration_hash"):
        raise ValueError("base trial configuration hash mismatch")
    return UTFPRBaseTrialArtifact(records=records, manifest=manifest)


def _read_bundle_files(
    bundle_dir: Path,
) -> tuple[dict[str, bytes], dict[str, bytes]]:
    descriptor = _open_directory(bundle_dir, "Set01 trial bundle")
    try:
        association_path = Path("associations.csv")
        bundle_files = {
            "associations.csv": _read_regular_file_at(
                descriptor,
                "associations.csv",
                "ground truth associations",
            ),
            ground_truth_association_manifest_path(association_path).name: (
                _read_regular_file_at(
                    descriptor,
                    ground_truth_association_manifest_path(association_path).name,
                    "association manifest",
                )
            ),
            ground_truth_association_completion_path(association_path).name: (
                _read_regular_file_at(
                    descriptor,
                    ground_truth_association_completion_path(association_path).name,
                    "association completion",
                )
            ),
            "bundle_manifest.json": _read_regular_file_at(
                descriptor,
                "bundle_manifest.json",
                "bundle manifest",
            ),
            "truth_events.csv": _read_regular_file_at(
                descriptor,
                "truth_events.csv",
                "truth events",
            ),
        }
        cache_descriptor = _open_child_directory(
            descriptor,
            "observation_cache",
            "observation cache",
        )
        try:
            cache_files = {
                "cache_manifest.json": _read_regular_file_at(
                    cache_descriptor,
                    "cache_manifest.json",
                    "observation cache manifest",
                ),
                "observations.jsonl": _read_regular_file_at(
                    cache_descriptor,
                    "observations.jsonl",
                    "observation cache rows",
                ),
            }
        finally:
            os.close(cache_descriptor)
        return bundle_files, cache_files
    finally:
        os.close(descriptor)


def _validate_bundle_manifest(manifest: Mapping[str, object]) -> None:
    schema_version = manifest.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != 1:
        raise ValueError("Set01 bundle schema_version differs from trial contract")
    for field_name, expected in (
        ("dataset_id", "utfpr"),
        ("set_id", "Set01"),
        ("split", "dev"),
        ("metric_speed_admitted", False),
        ("pilot_only", True),
    ):
        if manifest.get(field_name) != expected:
            raise ValueError(f"Set01 bundle {field_name} differs from trial contract")
    for field_name, expected in (
        ("truth_events_path", "truth_events.csv"),
        ("association_path", "associations.csv"),
        ("observation_cache_path", "observation_cache"),
    ):
        if manifest.get(field_name) != expected:
            raise ValueError(f"Set01 bundle {field_name} differs from canonical path")
    _required_non_negative_int(manifest, "eligible_truth_count")


def _manifest_without_artifact_hash(
    build: UTFPRBaseTrialBuild,
    *,
    records_sha256: str,
) -> dict[str, object]:
    return {
        "schema_version": _ARTIFACT_SCHEMA_VERSION,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "configuration_hash": build.config.configuration_hash,
        "scalar_config": build.config.scalar_config,
        "source_hashes": build.source_hashes.to_mapping(),
        "eligible_truth_count": len(build.records),
        "record_count": len(build.records),
        "projected_observation_count": build.projected_observation_count,
        "outside_lane_observation_count": build.outside_lane_observation_count,
        "ambiguous_lane_observation_count": build.ambiguous_lane_observation_count,
        "records_sha256": records_sha256,
        "records_hash": build.records_hash,
    }


def _parse_records(source: bytes) -> tuple[UTFPRBaseTrialRecord, ...]:
    try:
        lines = source.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("base trial records must be UTF-8") from exc
    return tuple(
        UTFPRBaseTrialRecord.from_mapping(_json_object(line, f"base trial record {index}"))
        for index, line in enumerate(lines)
        if line.strip()
    )


def _json_object_bytes(source: bytes, label: str) -> dict[str, object]:
    try:
        text = source.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} must be UTF-8") from exc
    return _json_object(text, label)


def _json_object(source: str, label: str) -> dict[str, object]:
    try:
        payload = json.loads(source)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _read_regular_file(path: Path, label: str) -> bytes:
    descriptor = _open_directory(path.parent, label)
    try:
        return _read_regular_file_at(descriptor, path.name, label)
    finally:
        os.close(descriptor)


def _read_regular_file_at(descriptor: int, name: str, label: str) -> bytes:
    try:
        file_status = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        if stat.S_ISLNK(file_status.st_mode):
            raise ValueError(f"{label} must not be a symlink")
        file_descriptor = os.open(
            name,
            _READ_ONLY | _NO_FOLLOW,
            dir_fd=descriptor,
        )
        with os.fdopen(file_descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError(f"{label} must be a regular file")
            return handle.read()
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(f"{label} must be a regular file") from exc


def _open_directory(path: Path, label: str, *, create: bool = False) -> int:
    absolute = Path(os.path.abspath(path))
    descriptor = os.open(absolute.anchor, _READ_ONLY | _DIRECTORY)
    try:
        for component in absolute.parts[1:]:
            try:
                component_status = os.stat(
                    component,
                    dir_fd=descriptor,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                if not create:
                    raise ValueError(f"{label} must be a regular directory") from None
                os.mkdir(component, dir_fd=descriptor)
                component_status = os.stat(
                    component,
                    dir_fd=descriptor,
                    follow_symlinks=False,
                )
            if stat.S_ISLNK(component_status.st_mode):
                raise ValueError(f"{label} path contains a symlink")
            if not stat.S_ISDIR(component_status.st_mode):
                raise ValueError(f"{label} must be a regular directory")
            next_descriptor = os.open(
                component,
                _READ_ONLY | _DIRECTORY | _NO_FOLLOW,
                dir_fd=descriptor,
            )
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _open_child_directory(descriptor: int, name: str, label: str) -> int:
    try:
        child_status = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        if stat.S_ISLNK(child_status.st_mode):
            raise ValueError(f"{label} must not be a symlink")
        if not stat.S_ISDIR(child_status.st_mode):
            raise ValueError(f"{label} must be a regular directory")
        return os.open(
            name,
            _READ_ONLY | _DIRECTORY | _NO_FOLLOW,
            dir_fd=descriptor,
        )
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(f"{label} must be a regular directory") from exc


def _sha256_bytes(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()
