from __future__ import annotations

import argparse
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from infrastructure.benchmarks.utfpr_geometry import load_utfpr_geometry
from infrastructure.benchmarks.utfpr_metric_observations import (
    ContactPointMode,
    MetricObservationProjectionConfig,
    project_utfpr_metric_observations_v2,
)

from ops.evidence.core import canonical_hash, load_observation_cache, sha256_file
from ops.evidence.utfpr.metric_observation_cache.contracts import (
    MetricObservationCacheBuild,
    non_negative_integer,
    projection_contract,
    require_sha256,
    require_text,
)
from ops.evidence.utfpr.metric_observation_cache.io import (
    load_metric_observation_cache,
    write_metric_observation_cache,
)

_REPO_ROOT = Path(__file__).resolve().parents[5]
_TOP_LEVEL_FIELDS = frozenset({"schema_version", "dataset_id", "projection", "geometry", "sets"})
_PROJECTION_FIELDS = frozenset(
    {
        "contact_point_mode",
        "vertical_inset_ratio",
        "base_sigma_ratio",
        "minimum_sigma_px",
        "projection_contract_hash",
        "metric_observation_projection_hash",
    }
)
_GEOMETRY_FIELDS = frozenset(
    {"asset_group", "lanes_path", "lanes_sha256", "matrix_path", "matrix_sha256"}
)
_SET_FIELDS = frozenset(
    {
        "split",
        "source_observation_cache_path",
        "source_observation_cache_hash",
        "source_observation_manifest_sha256",
        "output_path",
        "expected",
    }
)
_EXPECTED_FIELDS = frozenset(
    {
        "total_observation_count",
        "projected_observation_count",
        "outside_lane_observation_count",
        "ambiguous_lane_observation_count",
        "rows_hash",
        "rows_sha256",
        "metric_cache_hash",
    }
)
_SET_SPLITS = {"Set01": "dev", "Set03": "validation"}
_SET_SOURCE_PATHS = {
    "Set01": ("data/cache/evidence/utfpr/Set01/pilot_bundle_protocol_v3_dev_v1/observation_cache"),
    "Set03": "data/cache/evidence/utfpr/formal_validation_v2/Set03/observation_cache",
}
_PROJECTION_CONFIG = MetricObservationProjectionConfig(
    contact_point_mode=ContactPointMode.BBOX_INSET,
    vertical_inset_ratio=0.0,
    base_sigma_ratio=0.025,
    minimum_sigma_px=1.0,
)


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> object:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise ValueError("YAML mapping keys must be hashable") from exc
        if duplicate:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class ExpectedMetricObservationCache:
    total_observation_count: int
    projected_observation_count: int
    outside_lane_observation_count: int
    ambiguous_lane_observation_count: int
    rows_hash: str
    rows_sha256: str
    metric_cache_hash: str


@dataclass(frozen=True)
class MetricObservationCacheSetConfig:
    set_id: str
    split: str
    source_observation_cache_path: Path
    source_observation_cache_hash: str
    source_observation_manifest_sha256: str
    output_path: Path
    expected: ExpectedMetricObservationCache


@dataclass(frozen=True)
class MetricObservationCachePrepareConfig:
    projection_config: MetricObservationProjectionConfig
    projection_contract_hash: str
    metric_observation_projection_hash: str
    geometry_asset_group: str
    lanes_path: Path
    lanes_sha256: str
    matrix_path: Path
    matrix_sha256: str
    sets: Mapping[str, MetricObservationCacheSetConfig]


def load_prepare_config(
    config_path: Path,
    *,
    repo_root: Path,
) -> MetricObservationCachePrepareConfig:
    root = _repository_root(repo_root)
    source_path = _config_path(root, config_path)
    try:
        payload = _mapping(
            yaml.load(source_path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader),
            "metric observation cache prepare config",
        )
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid metric observation cache prepare YAML: {config_path}") from exc
    _exact_fields(payload, _TOP_LEVEL_FIELDS, "metric observation cache prepare config")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise ValueError("unsupported metric observation cache prepare schema_version")
    if payload.get("dataset_id") != "utfpr":
        raise ValueError("metric observation cache prepare dataset_id must be utfpr")

    projection = _mapping(payload.get("projection"), "projection")
    _exact_fields(projection, _PROJECTION_FIELDS, "projection")
    projection_config = MetricObservationProjectionConfig(
        contact_point_mode=_contact_point_mode(projection.get("contact_point_mode")),
        vertical_inset_ratio=_number(
            projection.get("vertical_inset_ratio"), "vertical_inset_ratio"
        ),
        base_sigma_ratio=_number(projection.get("base_sigma_ratio"), "base_sigma_ratio"),
        minimum_sigma_px=_number(projection.get("minimum_sigma_px"), "minimum_sigma_px"),
    )
    if projection_config != _PROJECTION_CONFIG:
        raise ValueError("metric observation projection parameters differ from frozen contract")
    projection_hash = _sha256(
        projection.get("projection_contract_hash"), "projection_contract_hash"
    )
    if projection_hash != canonical_hash(projection_contract(projection_config)):
        raise ValueError("projection_contract_hash differs from frozen projection contract")

    geometry = _mapping(payload.get("geometry"), "geometry")
    _exact_fields(geometry, _GEOMETRY_FIELDS, "geometry")
    geometry_asset_group = require_text(geometry.get("asset_group"), "geometry asset_group")
    if geometry_asset_group != "utfpr_official_set03_geometry":
        raise ValueError("geometry asset_group differs from frozen contract")
    lanes_path = _repo_path(root, geometry.get("lanes_path"), "geometry lanes_path", exists=True)
    matrix_path = _repo_path(root, geometry.get("matrix_path"), "geometry matrix_path", exists=True)
    lanes_sha256 = _sha256(geometry.get("lanes_sha256"), "geometry lanes_sha256")
    matrix_sha256 = _sha256(geometry.get("matrix_sha256"), "geometry matrix_sha256")
    metric_projection_hash = _sha256(
        projection.get("metric_observation_projection_hash"),
        "metric_observation_projection_hash",
    )
    if metric_projection_hash != canonical_hash(
        {
            "projection_contract": projection_contract(projection_config),
            "geometry_asset_group": geometry_asset_group,
            "lanes_sha256": lanes_sha256,
            "matrix_sha256": matrix_sha256,
        }
    ):
        raise ValueError(
            "metric_observation_projection_hash differs from frozen projection and geometry"
        )

    raw_sets = _mapping(payload.get("sets"), "sets")
    if set(raw_sets) != set(_SET_SPLITS):
        raise ValueError("metric observation cache config must declare only Set01 and Set03")
    sets = {
        set_id: _set_config(root, set_id, _mapping(raw_sets[set_id], set_id))
        for set_id in _SET_SPLITS
    }
    return MetricObservationCachePrepareConfig(
        projection_config=projection_config,
        projection_contract_hash=projection_hash,
        metric_observation_projection_hash=metric_projection_hash,
        geometry_asset_group=geometry_asset_group,
        lanes_path=lanes_path,
        lanes_sha256=lanes_sha256,
        matrix_path=matrix_path,
        matrix_sha256=matrix_sha256,
        sets=sets,
    )


def prepare_metric_observation_cache(
    config_path: Path,
    *,
    set_id: str,
    repo_root: Path,
) -> str:
    config = load_prepare_config(config_path, repo_root=repo_root)
    if set_id not in _SET_SPLITS:
        raise ValueError("set_id must be Set01 or Set03")
    selected = config.sets[set_id]
    observations, source_hash = load_observation_cache(selected.source_observation_cache_path)
    if source_hash != selected.source_observation_cache_hash:
        raise ValueError("source_observation_cache_hash differs from frozen source")
    if (
        sha256_file(selected.source_observation_cache_path / "cache_manifest.json")
        != selected.source_observation_manifest_sha256
    ):
        raise ValueError("source_observation_manifest_sha256 differs from frozen source")
    if sha256_file(config.lanes_path) != config.lanes_sha256:
        raise ValueError("lanes_sha256 differs from frozen geometry")
    if sha256_file(config.matrix_path) != config.matrix_sha256:
        raise ValueError("matrix_sha256 differs from frozen geometry")

    if selected.output_path.exists() or selected.output_path.is_symlink():
        return _validate_output(selected.output_path, config, selected)

    lanes = load_utfpr_geometry(config.lanes_path, config.matrix_path)
    result = project_utfpr_metric_observations_v2(
        observations,
        lanes,
        config.projection_config,
    )
    expected = selected.expected
    for label, actual, frozen in (
        ("total_observation_count", result.total_count, expected.total_observation_count),
        (
            "projected_observation_count",
            result.projected_count,
            expected.projected_observation_count,
        ),
        (
            "outside_lane_observation_count",
            result.outside_lane_count,
            expected.outside_lane_observation_count,
        ),
        (
            "ambiguous_lane_observation_count",
            result.ambiguous_lane_count,
            expected.ambiguous_lane_observation_count,
        ),
    ):
        if actual != frozen:
            raise ValueError(f"{label} differs from frozen expected count")
    build = MetricObservationCacheBuild(
        dataset_id="utfpr",
        set_id=set_id,
        split=selected.split,
        source_observation_cache_hash=source_hash,
        source_observation_manifest_sha256=selected.source_observation_manifest_sha256,
        projection_config=config.projection_config,
        geometry_asset_group=config.geometry_asset_group,
        lanes_sha256=config.lanes_sha256,
        matrix_sha256=config.matrix_sha256,
        total_observation_count=result.total_count,
        outside_lane_observation_count=result.outside_lane_count,
        ambiguous_lane_observation_count=result.ambiguous_lane_count,
        observations=result.observations,
    )
    with tempfile.TemporaryDirectory(
        prefix=f"utfpr_{set_id.lower()}_metric_cache_",
        dir=Path(tempfile.gettempdir()).resolve(),
    ) as staging:
        staging_path = Path(staging) / "cache"
        write_metric_observation_cache(staging_path, build)
        _validate_output(staging_path, config, selected)

    write_metric_observation_cache(selected.output_path, build)
    return _validate_output(selected.output_path, config, selected)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a frozen UTFPR metric observation cache")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set-id", choices=tuple(_SET_SPLITS), required=True)
    args = parser.parse_args(argv)
    cache_hash = prepare_metric_observation_cache(
        args.config,
        set_id=args.set_id,
        repo_root=_REPO_ROOT,
    )
    print(cache_hash)
    return 0


def _validate_output(
    output_path: Path,
    config: MetricObservationCachePrepareConfig,
    selected: MetricObservationCacheSetConfig,
) -> str:
    expected = selected.expected
    artifact = load_metric_observation_cache(
        output_path,
        expected_metric_cache_hash=expected.metric_cache_hash,
    )
    manifest = artifact.manifest
    expected_fields: dict[str, object] = {
        "set_id": selected.set_id,
        "split": selected.split,
        "source_observation_cache_hash": selected.source_observation_cache_hash,
        "source_observation_manifest_sha256": selected.source_observation_manifest_sha256,
        "projection_contract": projection_contract(config.projection_config),
        "projection_contract_hash": config.projection_contract_hash,
        "metric_observation_projection_hash": config.metric_observation_projection_hash,
        "geometry_asset_group": config.geometry_asset_group,
        "lanes_sha256": config.lanes_sha256,
        "matrix_sha256": config.matrix_sha256,
        "total_observation_count": expected.total_observation_count,
        "projected_observation_count": expected.projected_observation_count,
        "outside_lane_observation_count": expected.outside_lane_observation_count,
        "ambiguous_lane_observation_count": expected.ambiguous_lane_observation_count,
        "rows_hash": expected.rows_hash,
        "rows_sha256": expected.rows_sha256,
        "metric_cache_hash": expected.metric_cache_hash,
    }
    for field_name, frozen in expected_fields.items():
        if manifest.get(field_name) != frozen:
            raise ValueError(f"metric observation cache {field_name} differs from frozen config")
    return expected.metric_cache_hash


def _set_config(
    root: Path, set_id: str, payload: dict[str, object]
) -> MetricObservationCacheSetConfig:
    _exact_fields(payload, _SET_FIELDS, set_id)
    split = payload.get("split")
    if split != _SET_SPLITS[set_id]:
        raise ValueError(f"{set_id} split differs from frozen contract")
    source_path = require_text(
        payload.get("source_observation_cache_path"),
        f"{set_id} source_observation_cache_path",
    )
    if source_path != _SET_SOURCE_PATHS[set_id]:
        raise ValueError(f"{set_id} source path differs from frozen contract")
    expected_payload = _mapping(payload.get("expected"), f"{set_id} expected")
    _exact_fields(expected_payload, _EXPECTED_FIELDS, f"{set_id} expected")
    expected = ExpectedMetricObservationCache(
        total_observation_count=non_negative_integer(
            expected_payload.get("total_observation_count"),
            f"{set_id} total_observation_count",
        ),
        projected_observation_count=non_negative_integer(
            expected_payload.get("projected_observation_count"),
            f"{set_id} projected_observation_count",
        ),
        outside_lane_observation_count=non_negative_integer(
            expected_payload.get("outside_lane_observation_count"),
            f"{set_id} outside_lane_observation_count",
        ),
        ambiguous_lane_observation_count=non_negative_integer(
            expected_payload.get("ambiguous_lane_observation_count"),
            f"{set_id} ambiguous_lane_observation_count",
        ),
        rows_hash=_sha256(expected_payload.get("rows_hash"), f"{set_id} rows_hash"),
        rows_sha256=_sha256(expected_payload.get("rows_sha256"), f"{set_id} rows_sha256"),
        metric_cache_hash=_sha256(
            expected_payload.get("metric_cache_hash"),
            f"{set_id} metric_cache_hash",
        ),
    )
    if expected.total_observation_count != (
        expected.projected_observation_count
        + expected.outside_lane_observation_count
        + expected.ambiguous_lane_observation_count
    ):
        raise ValueError(f"{set_id} expected counts do not sum to total")
    return MetricObservationCacheSetConfig(
        set_id=set_id,
        split=split,
        source_observation_cache_path=_repo_path(
            root,
            source_path,
            f"{set_id} source_observation_cache_path",
            exists=True,
        ),
        source_observation_cache_hash=_sha256(
            payload.get("source_observation_cache_hash"),
            f"{set_id} source_observation_cache_hash",
        ),
        source_observation_manifest_sha256=_sha256(
            payload.get("source_observation_manifest_sha256"),
            f"{set_id} source_observation_manifest_sha256",
        ),
        output_path=_repo_path(
            root,
            payload.get("output_path"),
            f"{set_id} output_path",
            exists=False,
        ),
        expected=expected,
    )


def _repository_root(path: Path) -> Path:
    if not isinstance(path, Path):
        raise TypeError("repo_root must be a Path")
    try:
        root = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError("repository root must exist") from exc
    if not root.is_dir():
        raise ValueError("repository root must be a directory")
    return root


def _config_path(root: Path, path: Path) -> Path:
    if not isinstance(path, Path):
        raise TypeError("config_path must be a Path")
    candidate = path if path.is_absolute() else root / path
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise ValueError("config path must stay inside repository") from exc
    if not resolved.is_file():
        raise ValueError("config path must be a regular file")
    return resolved


def _repo_path(
    root: Path,
    value: object,
    label: str,
    *,
    exists: bool,
) -> Path:
    raw = require_text(value, label)
    relative = PurePosixPath(raw)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"{label} must stay inside repository")
    relative_path = Path(*relative.parts)
    candidate = root / relative_path
    if exists:
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{label} must stay inside repository and exist") from exc
        return resolved
    return candidate


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with string keys")
    return value


def _exact_fields(payload: Mapping[str, object], expected: frozenset[str], label: str) -> None:
    if set(payload) != expected:
        raise ValueError(f"{label} fields differ from schema version 1")


def _sha256(value: object, label: str) -> str:
    require_sha256(value, label)
    assert isinstance(value, str)
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    return float(value)


def _contact_point_mode(value: object) -> ContactPointMode:
    if value != ContactPointMode.BBOX_INSET.value:
        raise ValueError("contact_point_mode must be bbox_inset")
    return ContactPointMode.BBOX_INSET


if __name__ == "__main__":
    raise SystemExit(main())
