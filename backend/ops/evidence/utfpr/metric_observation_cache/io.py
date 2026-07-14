from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import secrets
import shutil
import stat
import sys
from collections.abc import Mapping
from pathlib import Path

from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.metric_observation_cache.contracts import (
    PROJECTION_FIELDS,
    MetricObservationCacheArtifact,
    MetricObservationCacheBuild,
    non_negative_integer,
    observation_identity,
    projection_config,
    projection_contract,
    reject_auxiliary_velocity,
    reject_duplicate_identities,
    require_canonical_order,
    require_sha256,
    require_text,
    sha256_field,
)
from ops.evidence.utfpr.trial_core.io import (
    _open_directory,
    _read_regular_file_at,
)

_SCHEMA_VERSION = 1
_OBSERVATION_SCHEMA_VERSION = 2
_ARTIFACT_KIND = "utfpr_metric_observation_cache"
_ROWS_PATH = "metric_observations.jsonl"
_MANIFEST_PATH = "metric_cache_manifest.json"
_CACHE_FILES = frozenset({_ROWS_PATH, _MANIFEST_PATH})
_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "observation_schema_version",
        "artifact_kind",
        "dataset_id",
        "set_id",
        "split",
        "source_observation_cache_hash",
        "source_observation_manifest_sha256",
        "projection_contract",
        "projection_contract_hash",
        "metric_observation_projection_hash",
        "speed_calibration_applied",
        "geometry_asset_group",
        "lanes_sha256",
        "matrix_sha256",
        "total_observation_count",
        "projected_observation_count",
        "outside_lane_observation_count",
        "ambiguous_lane_observation_count",
        "row_count",
        "rows_sha256",
        "rows_hash",
        "metric_cache_hash",
    }
)


def write_metric_observation_cache(
    output_dir: Path,
    build: MetricObservationCacheBuild,
) -> str:
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a Path")
    if not isinstance(build, MetricObservationCacheBuild):
        raise TypeError("build must be MetricObservationCacheBuild")

    observations = tuple(sorted(build.observations, key=observation_identity))
    reject_duplicate_identities(observations)
    rows = [observation.to_mapping() for observation in observations]
    rows_bytes = _rows_bytes(rows)
    projection = projection_contract(build.projection_config)
    metric_observation_projection_hash = _metric_observation_projection_hash(
        projection=projection,
        geometry_asset_group=build.geometry_asset_group,
        lanes_sha256=build.lanes_sha256,
        matrix_sha256=build.matrix_sha256,
    )
    manifest_without_hash: dict[str, object] = {
        "schema_version": _SCHEMA_VERSION,
        "observation_schema_version": _OBSERVATION_SCHEMA_VERSION,
        "artifact_kind": _ARTIFACT_KIND,
        "dataset_id": build.dataset_id,
        "set_id": build.set_id,
        "split": build.split,
        "source_observation_cache_hash": build.source_observation_cache_hash,
        "source_observation_manifest_sha256": build.source_observation_manifest_sha256,
        "projection_contract": projection,
        "projection_contract_hash": canonical_hash(projection),
        "metric_observation_projection_hash": metric_observation_projection_hash,
        "speed_calibration_applied": False,
        "geometry_asset_group": build.geometry_asset_group,
        "lanes_sha256": build.lanes_sha256,
        "matrix_sha256": build.matrix_sha256,
        "total_observation_count": build.total_observation_count,
        "projected_observation_count": len(observations),
        "outside_lane_observation_count": build.outside_lane_observation_count,
        "ambiguous_lane_observation_count": build.ambiguous_lane_observation_count,
        "row_count": len(observations),
        "rows_sha256": hashlib.sha256(rows_bytes).hexdigest(),
        "rows_hash": canonical_hash(rows),
    }
    metric_cache_hash = canonical_hash(manifest_without_hash)
    manifest = {**manifest_without_hash, "metric_cache_hash": metric_cache_hash}

    parent_descriptor = _open_directory(
        output_dir.parent,
        "metric observation cache parent",
        create=True,
    )
    parent_stat = os.fstat(parent_descriptor)
    temporary_name: str | None = None
    temporary_descriptor: int | None = None
    temporary_stat: os.stat_result | None = None
    published = False
    try:
        try:
            os.stat(
                output_dir.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError(output_dir)
        temporary_name = _create_temporary_directory(
            parent_descriptor,
            prefix=f".{output_dir.name}.",
        )
        temporary_descriptor = os.open(
            temporary_name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            dir_fd=parent_descriptor,
        )
        temporary_stat = os.fstat(temporary_descriptor)
        _write_regular_file_at(temporary_descriptor, _ROWS_PATH, rows_bytes)
        _write_regular_file_at(
            temporary_descriptor,
            _MANIFEST_PATH,
            _manifest_bytes(manifest),
        )
        if not _directory_path_matches(output_dir.parent, parent_stat):
            raise RuntimeError("metric observation cache parent changed before publish")
        _rename_directory_noreplace_at(
            parent_descriptor,
            temporary_name,
            output_dir.name,
        )
        published = True
        if not _path_matches_inode(
            parent_descriptor,
            output_dir.name,
            temporary_stat,
        ):
            raise RuntimeError("published metric observation cache differs from staging")
        if not _directory_path_matches(output_dir.parent, parent_stat):
            raise RuntimeError("metric observation cache parent changed after publish")
        return metric_cache_hash
    except BaseException:
        cleanup_name = output_dir.name if published else temporary_name
        if (
            cleanup_name is not None
            and temporary_stat is not None
            and _path_matches_inode(
                parent_descriptor,
                cleanup_name,
                temporary_stat,
            )
        ):
            shutil.rmtree(
                cleanup_name,
                ignore_errors=True,
                dir_fd=parent_descriptor,
            )
        raise
    finally:
        if temporary_descriptor is not None:
            os.close(temporary_descriptor)
        os.close(parent_descriptor)


def load_metric_observation_cache(
    output_dir: Path,
    *,
    expected_metric_cache_hash: str,
) -> MetricObservationCacheArtifact:
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a Path")
    require_sha256(expected_metric_cache_hash, "expected_metric_cache_hash")
    descriptor = _open_directory(output_dir, "metric observation cache")
    try:
        if set(os.listdir(descriptor)) != _CACHE_FILES:
            raise ValueError("metric observation cache files differ from contract")
        rows_bytes = _read_regular_file_at(
            descriptor,
            _ROWS_PATH,
            "metric observation cache rows",
        )
        manifest_bytes = _read_regular_file_at(
            descriptor,
            _MANIFEST_PATH,
            "metric observation cache manifest",
        )
    finally:
        os.close(descriptor)

    manifest = _load_json_mapping(manifest_bytes, "metric observation cache manifest")
    _validate_manifest(manifest, expected_metric_cache_hash=expected_metric_cache_hash)
    if hashlib.sha256(rows_bytes).hexdigest() != sha256_field(
        manifest,
        "rows_sha256",
        "metric observation cache manifest",
    ):
        raise ValueError("metric observation cache rows SHA256 mismatch")
    observations = _parse_rows(rows_bytes)
    reject_auxiliary_velocity(observations)
    require_canonical_order(observations)
    row_count = non_negative_integer(manifest.get("row_count"), "row_count")
    projected_count = non_negative_integer(
        manifest.get("projected_observation_count"),
        "projected_observation_count",
    )
    if len(observations) != row_count or row_count != projected_count:
        raise ValueError("metric observation cache row count mismatch")
    rows = [observation.to_mapping() for observation in observations]
    if canonical_hash(rows) != sha256_field(
        manifest,
        "rows_hash",
        "metric observation cache manifest",
    ):
        raise ValueError("metric observation cache rows hash mismatch")
    return MetricObservationCacheArtifact(
        observations=observations,
        manifest=manifest,
    )


def _create_temporary_directory(parent_descriptor: int, prefix: str) -> str:
    for _ in range(100):
        name = f"{prefix}{secrets.token_hex(8)}"
        try:
            os.mkdir(name, 0o700, dir_fd=parent_descriptor)
        except FileExistsError:
            continue
        return name
    raise RuntimeError("could not allocate a metric observation cache staging directory")


def _write_regular_file_at(directory_descriptor: int, name: str, payload: bytes) -> None:
    descriptor = os.open(
        name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
        dir_fd=directory_descriptor,
    )
    with os.fdopen(descriptor, "wb") as output:
        output.write(payload)


def _rename_directory_noreplace_at(
    parent_descriptor: int,
    source_name: str,
    destination_name: str,
) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        try:
            rename = libc.renameatx_np
        except AttributeError as exc:
            raise OSError(errno.ENOTSUP, "renameatx_np is unavailable") from exc
        flag = 0x00000004
    elif sys.platform.startswith("linux"):
        try:
            rename = libc.renameat2
        except AttributeError as exc:
            raise OSError(errno.ENOTSUP, "renameat2 is unavailable") from exc
        flag = 0x00000001
    else:
        raise OSError(
            errno.ENOTSUP,
            f"atomic no-replace rename is unavailable on {sys.platform}",
        )
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    result = rename(
        parent_descriptor,
        os.fsencode(source_name),
        parent_descriptor,
        os.fsencode(destination_name),
        flag,
    )
    if result == 0:
        return
    error = ctypes.get_errno()
    if error == errno.EEXIST:
        raise FileExistsError(error, os.strerror(error), destination_name)
    raise OSError(error, os.strerror(error), destination_name)


def _directory_path_matches(path: Path, expected: os.stat_result) -> bool:
    try:
        actual = os.stat(path, follow_symlinks=False)
    except OSError:
        return False
    return (
        stat.S_ISDIR(actual.st_mode)
        and actual.st_dev == expected.st_dev
        and actual.st_ino == expected.st_ino
    )


def _path_matches_inode(
    directory_descriptor: int,
    name: str,
    expected: os.stat_result,
) -> bool:
    try:
        actual = os.stat(
            name,
            dir_fd=directory_descriptor,
            follow_symlinks=False,
        )
    except OSError:
        return False
    return actual.st_dev == expected.st_dev and actual.st_ino == expected.st_ino


def _metric_observation_projection_hash(
    *,
    projection: Mapping[str, object],
    geometry_asset_group: str,
    lanes_sha256: str,
    matrix_sha256: str,
) -> str:
    return canonical_hash(
        {
            "projection_contract": dict(projection),
            "geometry_asset_group": geometry_asset_group,
            "lanes_sha256": lanes_sha256,
            "matrix_sha256": matrix_sha256,
        }
    )


def _validate_manifest(
    manifest: Mapping[str, object],
    *,
    expected_metric_cache_hash: str,
) -> None:
    if set(manifest) != _MANIFEST_FIELDS:
        raise ValueError("metric observation cache manifest fields differ from schema version 1")
    schema_version = manifest.get("schema_version")
    if type(schema_version) is not int or schema_version != _SCHEMA_VERSION:
        raise ValueError("unsupported metric observation cache schema_version")
    observation_schema_version = manifest.get("observation_schema_version")
    if (
        type(observation_schema_version) is not int
        or observation_schema_version != _OBSERVATION_SCHEMA_VERSION
    ):
        raise ValueError("unsupported metric observation cache observation_schema_version")
    if manifest.get("speed_calibration_applied") is not False:
        raise ValueError("metric observation cache speed_calibration_applied must be false")
    if manifest.get("artifact_kind") != _ARTIFACT_KIND:
        raise ValueError("metric observation cache artifact_kind differs from contract")
    if manifest.get("dataset_id") != "utfpr":
        raise ValueError("metric observation cache dataset_id differs from contract")
    require_text(manifest.get("set_id"), "set_id")
    require_text(manifest.get("split"), "split")
    raw_geometry_asset_group = manifest.get("geometry_asset_group")
    geometry_asset_group = require_text(
        raw_geometry_asset_group,
        "geometry_asset_group",
    )
    if raw_geometry_asset_group != geometry_asset_group:
        raise ValueError(
            "metric observation cache geometry_asset_group differs from normalized value"
        )
    for field_name in (
        "source_observation_cache_hash",
        "source_observation_manifest_sha256",
        "projection_contract_hash",
        "metric_observation_projection_hash",
        "lanes_sha256",
        "matrix_sha256",
        "rows_sha256",
        "rows_hash",
        "metric_cache_hash",
    ):
        sha256_field(manifest, field_name, "metric observation cache manifest")
    cache_hash = sha256_field(
        manifest,
        "metric_cache_hash",
        "metric observation cache manifest",
    )
    if cache_hash != expected_metric_cache_hash:
        raise ValueError("metric observation cache expected hash mismatch")
    without_hash = dict(manifest)
    without_hash.pop("metric_cache_hash")
    if canonical_hash(without_hash) != cache_hash:
        raise ValueError("metric observation cache hash mismatch")

    projection = manifest.get("projection_contract")
    if not isinstance(projection, Mapping) or set(projection) != PROJECTION_FIELDS:
        raise ValueError(
            "metric observation projection contract fields differ from schema version 1"
        )
    normalized_projection = projection_contract(projection_config(projection))
    if any(
        type(projection[field_name]) is not type(normalized_projection[field_name])
        or projection[field_name] != normalized_projection[field_name]
        for field_name in PROJECTION_FIELDS
    ):
        raise ValueError("metric observation projection contract differs from normalized values")
    if canonical_hash(normalized_projection) != sha256_field(
        manifest,
        "projection_contract_hash",
        "metric observation cache manifest",
    ):
        raise ValueError("metric observation projection contract hash mismatch")
    if _metric_observation_projection_hash(
        projection=normalized_projection,
        geometry_asset_group=geometry_asset_group,
        lanes_sha256=sha256_field(
            manifest,
            "lanes_sha256",
            "metric observation cache manifest",
        ),
        matrix_sha256=sha256_field(
            manifest,
            "matrix_sha256",
            "metric observation cache manifest",
        ),
    ) != sha256_field(
        manifest,
        "metric_observation_projection_hash",
        "metric observation cache manifest",
    ):
        raise ValueError("metric observation projection hash mismatch")

    total = non_negative_integer(
        manifest.get("total_observation_count"),
        "total_observation_count",
    )
    projected = non_negative_integer(
        manifest.get("projected_observation_count"),
        "projected_observation_count",
    )
    outside = non_negative_integer(
        manifest.get("outside_lane_observation_count"),
        "outside_lane_observation_count",
    )
    ambiguous = non_negative_integer(
        manifest.get("ambiguous_lane_observation_count"),
        "ambiguous_lane_observation_count",
    )
    non_negative_integer(manifest.get("row_count"), "row_count")
    if total != projected + outside + ambiguous:
        raise ValueError("metric observation cache counts do not sum to total")


def _rows_bytes(rows: list[dict[str, object]]) -> bytes:
    return b"".join(
        (
            json.dumps(
                row,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        for row in rows
    )


def _manifest_bytes(manifest: Mapping[str, object]) -> bytes:
    return (
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _parse_rows(source: bytes) -> tuple[MetricObservationV2, ...]:
    try:
        lines = source.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("metric observation cache rows must be UTF-8") from exc
    return tuple(
        MetricObservationV2.from_mapping(
            _load_json_mapping(line.encode("utf-8"), f"metric observation row {index}")
        )
        for index, line in enumerate(lines)
        if line.strip()
    )


def _load_json_mapping(source: bytes, label: str) -> dict[str, object]:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        payload: dict[str, object] = {}
        for key, value in pairs:
            if key in payload:
                raise ValueError(f"duplicate {label} key: {key}")
            payload[key] = value
        return payload

    def reject_constant(value: str) -> object:
        raise ValueError(f"invalid {label} numeric constant: {value}")

    try:
        payload = json.loads(
            source.decode("utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=reject_constant,
        )
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"invalid {label} JSON") from exc
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError(f"{label} must be a JSON object")
    return payload
