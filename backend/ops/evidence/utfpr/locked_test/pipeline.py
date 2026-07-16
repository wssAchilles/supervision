from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from domain.speed.evidence import GroundTruthAssociation, SpeedGroundTruthEvent
from domain.speed.interval_estimation import MetricObservationV2
from infrastructure.benchmarks.utfpr import UTFPRSpeedAdapter, build_utfpr_associations
from infrastructure.benchmarks.utfpr_geometry import load_utfpr_geometry
from infrastructure.benchmarks.utfpr_metric_observations import (
    ContactPointMode,
    MetricObservationProjectionConfig,
    project_utfpr_metric_observations_v2,
)

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    ground_truth_association_completion_path,
    ground_truth_association_manifest_path,
    load_ground_truth_associations_csv,
    load_observation_cache,
    load_observation_cache_manifest,
    load_truth_events_csv,
    sha256_file,
    write_ground_truth_associations_csv,
    write_truth_events_csv,
)
from ops.evidence.fetch_drive_asset import FetchedAsset, fetch_asset
from ops.evidence.prepare_utfpr import prepare_observation_cache
from ops.evidence.utfpr.evaluation_queue import (
    StructureEvaluationQueue,
    build_structure_evaluation_queue,
    freeze_association_windows,
)
from ops.evidence.utfpr.locked_test.execution_contract import (
    LockedAssetBinding,
    LockedIntervalExecutionContract,
    validate_locked_execution_contract,
)
from ops.evidence.utfpr.metric_observation_cache.contracts import (
    MetricObservationCacheBuild,
)
from ops.evidence.utfpr.metric_observation_cache.io import (
    load_metric_observation_cache,
    write_metric_observation_cache,
)

_TEST_SETS = ("Set02", "Set04", "Set05")
_CACHE_ROOT = Path("data/cache/evidence/utfpr/locked_interval_test_v1")
_EVIDENCE_CONFIG = Path("data/tests/utfpr_evidence.yaml")
_THESIS_MANIFEST = Path("data/tests/thesis_datasets.yaml")
_GEOMETRY_MANIFEST = Path("data/tests/utfpr_public_assets.yaml")


@dataclass(frozen=True)
class LockedSetArtifacts:
    set_id: str
    clip: str
    camera_id: str
    contract_source_path: Path
    contract_source_raw_sha256: str
    contract_sha256: str
    config_source_paths: Mapping[str, Path]
    config_source_sha256: Mapping[str, str]
    metric_projection_source_path: Path
    metric_projection_source_raw_sha256: str
    root_path: Path
    video_path: Path
    xml_path: Path
    geometry_partition: str
    geometry_paths: Mapping[str, Path]
    verified_geometry_paths: Mapping[str, Mapping[str, Path]]
    verified_geometry_hashes: Mapping[str, Mapping[str, str]]
    v1_cache_path: Path
    v1_manifest_path: Path
    v1_rows_path: Path
    truth_events_path: Path
    association_path: Path
    association_manifest_path: Path
    association_completion_path: Path
    v2_cache_path: Path
    v2_manifest_path: Path
    v2_rows_path: Path
    truth_events: tuple[SpeedGroundTruthEvent, ...]
    associations: tuple[GroundTruthAssociation, ...]
    metric_observations: tuple[MetricObservationV2, ...]
    evaluation_queue: StructureEvaluationQueue
    asset_sha256: Mapping[str, str]
    geometry_hashes: Mapping[str, str]
    v1_cache_hash: str
    v1_manifest_sha256: str
    v1_rows_sha256: str
    v1_rows_hash: str
    source_observation_cache_hash: str
    source_observation_manifest_sha256: str
    truth_events_sha256: str
    association_csv_sha256: str
    association_manifest_sha256: str
    association_completion_sha256: str
    association_hash: str
    v2_cache_hash: str
    v2_manifest_sha256: str
    v2_rows_sha256: str
    v2_rows_hash: str
    projection_contract_hash: str
    metric_observation_projection_hash: str


def prepare_locked_set_artifacts(
    contract: LockedIntervalExecutionContract,
    set_id: str,
    *,
    repo_root: Path,
    model_path: Path,
    fetcher: Callable[..., FetchedAsset] = fetch_asset,
) -> LockedSetArtifacts:
    if not isinstance(contract, LockedIntervalExecutionContract):
        raise TypeError("contract must be a LockedIntervalExecutionContract")
    contract = validate_locked_execution_contract(contract)
    if set_id not in _TEST_SETS:
        raise ValueError("set_id must be Set02, Set04, or Set05")
    if set_id not in contract.test_sets or set_id not in contract.geometry:
        raise ValueError(f"{set_id} is not present in the locked execution contract")

    root_path = repo_root / _CACHE_ROOT / set_id
    if root_path.exists() or root_path.is_symlink():
        raise ValueError(f"output already exists: {root_path}")

    contract_source_path = (
        contract.source_path
        if contract.source_path.is_absolute()
        else repo_root / contract.source_path
    )
    if sha256_file(contract_source_path) != contract.source_hash:
        raise ValueError("contract source SHA256 differs from the loaded contract")
    metric_projection_source_path = (
        contract.metric_projection_source_path
        if contract.metric_projection_source_path.is_absolute()
        else repo_root / contract.metric_projection_source_path
    )
    metric_projection_source_raw_sha256 = sha256_file(metric_projection_source_path)
    if metric_projection_source_raw_sha256 != contract.metric_projection_source_raw_sha256:
        raise ValueError("metric_projection source SHA256 differs from the contract")

    evidence_config = repo_root / _EVIDENCE_CONFIG
    thesis_manifest = repo_root / _THESIS_MANIFEST
    geometry_manifest = repo_root / _GEOMETRY_MANIFEST
    source_paths = {
        "utfpr_evidence_sha256": evidence_config,
        "thesis_datasets_sha256": thesis_manifest,
        "public_geometry_sha256": geometry_manifest,
        "metric_projection_sha256": metric_projection_source_path,
    }
    source_hashes = {name: sha256_file(path) for name, path in source_paths.items()}
    for name, actual in source_hashes.items():
        if actual != contract.config_hashes[name]:
            raise ValueError(f"{name} differs from the locked execution contract")
    if model_path.name != contract.model_name:
        raise ValueError(f"model file name must be {contract.model_name}")
    if sha256_file(model_path) != contract.model_sha256:
        raise ValueError("model SHA256 differs from the locked execution contract")

    try:
        root_path.mkdir(parents=True)
    except FileExistsError as exc:
        raise ValueError(f"output already exists: {root_path}") from exc

    data_root = repo_root / "data"
    bindings = contract.test_sets[set_id]
    video, video_sha256 = _fetch_test_asset(
        fetcher,
        config_path=thesis_manifest,
        source_sha256=source_hashes["thesis_datasets_sha256"],
        binding=bindings["video"],
        data_root=data_root,
    )
    xml, xml_sha256 = _fetch_test_asset(
        fetcher,
        config_path=thesis_manifest,
        source_sha256=source_hashes["thesis_datasets_sha256"],
        binding=bindings["xml"],
        data_root=data_root,
    )

    geometry_binding = contract.geometry[set_id]
    restored_geometry: dict[str, dict[str, tuple[FetchedAsset, str]]] = {}
    asset_sha256 = {
        video.asset_id: video_sha256,
        xml.asset_id: xml_sha256,
    }
    for partition in geometry_binding.verified_partitions:
        dataset_id = f"utfpr_official_{partition.lower()}_geometry"
        restored_geometry[partition] = {}
        for role, suffix in (("lanes", "lanes.xml"), ("matrix", "matrix.txt")):
            asset_id = f"{partition}_{suffix}"
            fetched, actual_sha256 = _fetch_geometry_asset(
                fetcher,
                config_path=geometry_manifest,
                source_sha256=source_hashes["public_geometry_sha256"],
                dataset_id=dataset_id,
                asset_id=asset_id,
                expected_sha256=geometry_binding.partitions[partition][f"{role}_sha256"],
                data_root=data_root,
            )
            restored_geometry[partition][role] = (fetched, actual_sha256)
            asset_sha256[asset_id] = actual_sha256

    if set_id == "Set02":
        for role in ("lanes", "matrix"):
            if restored_geometry["Set02a"][role][1] != restored_geometry["Set02b"][role][1]:
                raise ValueError(
                    "Set02 geometry assets must be byte-identical across Set02a and Set02b"
                )
        if geometry_binding.projection_partition != "Set02a":
            raise ValueError("Set02 projection partition must remain frozen to Set02a")

    projection_partition = geometry_binding.projection_partition
    selected_geometry = restored_geometry[projection_partition]
    geometry_paths = {role: selected_geometry[role][0].local_path for role in ("lanes", "matrix")}
    geometry_hashes = {f"{role}_sha256": selected_geometry[role][1] for role in ("lanes", "matrix")}
    verified_geometry_paths = {
        partition: MappingProxyType(
            {role: restored_geometry[partition][role][0].local_path for role in ("lanes", "matrix")}
        )
        for partition in geometry_binding.verified_partitions
    }
    verified_geometry_hashes = {
        partition: MappingProxyType(
            {
                f"{role}_sha256": restored_geometry[partition][role][1]
                for role in ("lanes", "matrix")
            }
        )
        for partition in geometry_binding.verified_partitions
    }

    v1_cache_path = root_path / "observation_cache_v1"
    v1_cache_hash = prepare_observation_cache(
        evidence_config,
        data_root=data_root,
        model_path=model_path,
        output_dir=v1_cache_path,
        set_id=set_id,
        max_frames=None,
        pilot_only=False,
    )
    v1_observations, actual_v1_cache_hash = load_observation_cache(v1_cache_path)
    if actual_v1_cache_hash != v1_cache_hash:
        raise ValueError("V1 observation cache changed during locked set preparation")
    v1_manifest = load_observation_cache_manifest(v1_cache_path)
    _validate_v1_manifest(
        v1_manifest,
        set_id=set_id,
        contract=contract,
        video=video,
        video_sha256=video_sha256,
        xml_sha256=xml_sha256,
    )
    clip = str(v1_manifest["clip"])
    camera_id = str(v1_manifest["camera_id"])
    v1_manifest_path = v1_cache_path / "cache_manifest.json"
    v1_rows_path = v1_cache_path / "observations.jsonl"
    v1_manifest_sha256 = sha256_file(v1_manifest_path)

    truth_events = tuple(
        UTFPRSpeedAdapter().load_ground_truth(
            xml.local_path,
            set_id=set_id,
            clip=clip,
        )
    )
    associations = tuple(
        build_utfpr_associations(
            truth_events,
            v1_observations,
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        )
    )
    truth_events_path = root_path / "truth_events_v1.csv"
    association_path = root_path / "ground_truth_associations_v1.csv"
    write_truth_events_csv(truth_events_path, truth_events)
    write_ground_truth_associations_csv(
        association_path,
        associations,
        observation_cache_hash=v1_cache_hash,
    )
    association_manifest_path = ground_truth_association_manifest_path(association_path)
    association_completion_path = ground_truth_association_completion_path(association_path)
    association_hash = association_artifact_hash(association_path)
    stored_truth_events = tuple(load_truth_events_csv(truth_events_path))
    stored_associations = tuple(load_ground_truth_associations_csv(association_path))
    if stored_truth_events != truth_events or stored_associations != associations:
        raise ValueError("truth or association artifact changed during round-trip")

    projection_config = _projection_config(contract.metric_projection)
    lanes = load_utfpr_geometry(
        geometry_paths["lanes"],
        geometry_paths["matrix"],
    )
    projection = project_utfpr_metric_observations_v2(
        v1_observations,
        lanes,
        projection_config,
    )
    geometry_asset_group = f"utfpr_official_{projection_partition.lower()}_geometry"
    build = MetricObservationCacheBuild(
        dataset_id="utfpr",
        set_id=set_id,
        split="test",
        source_observation_cache_hash=v1_cache_hash,
        source_observation_manifest_sha256=v1_manifest_sha256,
        projection_config=projection_config,
        geometry_asset_group=geometry_asset_group,
        lanes_sha256=geometry_hashes["lanes_sha256"],
        matrix_sha256=geometry_hashes["matrix_sha256"],
        total_observation_count=projection.total_count,
        outside_lane_observation_count=projection.outside_lane_count,
        ambiguous_lane_observation_count=projection.ambiguous_lane_count,
        observations=projection.observations,
    )
    v2_cache_path = root_path / "metric_observation_cache_v2"
    v2_cache_hash = write_metric_observation_cache(v2_cache_path, build)
    v2_cache = load_metric_observation_cache(
        v2_cache_path,
        expected_metric_cache_hash=v2_cache_hash,
    )
    _validate_v2_manifest(
        v2_cache.manifest,
        v1_cache_hash=v1_cache_hash,
        v1_manifest_sha256=v1_manifest_sha256,
        geometry_asset_group=geometry_asset_group,
        geometry_hashes=geometry_hashes,
        contract=contract,
        set_id=set_id,
    )
    v2_manifest_path = v2_cache_path / "metric_cache_manifest.json"
    v2_rows_path = v2_cache_path / "metric_observations.jsonl"
    frozen = freeze_association_windows(stored_truth_events, stored_associations)
    evaluation_queue = build_structure_evaluation_queue(
        frozen,
        v2_cache.observations,
    )

    return LockedSetArtifacts(
        set_id=set_id,
        clip=clip,
        camera_id=camera_id,
        contract_source_path=contract_source_path,
        contract_source_raw_sha256=contract.source_hash,
        contract_sha256=contract.contract_sha256,
        config_source_paths=MappingProxyType(source_paths),
        config_source_sha256=MappingProxyType(source_hashes),
        metric_projection_source_path=metric_projection_source_path,
        metric_projection_source_raw_sha256=metric_projection_source_raw_sha256,
        root_path=root_path,
        video_path=video.local_path,
        xml_path=xml.local_path,
        geometry_partition=projection_partition,
        geometry_paths=MappingProxyType(geometry_paths),
        verified_geometry_paths=MappingProxyType(verified_geometry_paths),
        verified_geometry_hashes=MappingProxyType(verified_geometry_hashes),
        v1_cache_path=v1_cache_path,
        v1_manifest_path=v1_manifest_path,
        v1_rows_path=v1_rows_path,
        truth_events_path=truth_events_path,
        association_path=association_path,
        association_manifest_path=association_manifest_path,
        association_completion_path=association_completion_path,
        v2_cache_path=v2_cache_path,
        v2_manifest_path=v2_manifest_path,
        v2_rows_path=v2_rows_path,
        truth_events=stored_truth_events,
        associations=stored_associations,
        metric_observations=v2_cache.observations,
        evaluation_queue=evaluation_queue,
        asset_sha256=MappingProxyType(asset_sha256),
        geometry_hashes=MappingProxyType(geometry_hashes),
        v1_cache_hash=v1_cache_hash,
        v1_manifest_sha256=v1_manifest_sha256,
        v1_rows_sha256=sha256_file(v1_rows_path),
        v1_rows_hash=canonical_hash(v1_observations),
        source_observation_cache_hash=str(v2_cache.manifest["source_observation_cache_hash"]),
        source_observation_manifest_sha256=str(
            v2_cache.manifest["source_observation_manifest_sha256"]
        ),
        truth_events_sha256=sha256_file(truth_events_path),
        association_csv_sha256=sha256_file(association_path),
        association_manifest_sha256=sha256_file(association_manifest_path),
        association_completion_sha256=sha256_file(association_completion_path),
        association_hash=association_hash,
        v2_cache_hash=v2_cache_hash,
        v2_manifest_sha256=sha256_file(v2_manifest_path),
        v2_rows_sha256=str(v2_cache.manifest["rows_sha256"]),
        v2_rows_hash=str(v2_cache.manifest["rows_hash"]),
        projection_contract_hash=str(v2_cache.manifest["projection_contract_hash"]),
        metric_observation_projection_hash=str(
            v2_cache.manifest["metric_observation_projection_hash"]
        ),
    )


def _fetch_test_asset(
    fetcher: Callable[..., FetchedAsset],
    *,
    config_path: Path,
    source_sha256: str,
    binding: LockedAssetBinding,
    data_root: Path,
) -> tuple[FetchedAsset, str]:
    fetched = fetcher(
        config_path=config_path,
        dataset_id="utfpr",
        asset_id=binding.asset_id,
        output_root=data_root,
        extract=False,
        bootstrap_sha256=True,
    )
    actual_sha256 = _validate_fetched_asset(
        fetched,
        dataset_id="utfpr",
        asset_id=binding.asset_id,
        source_sha256=source_sha256,
    )
    if fetched.file_id != binding.file_id:
        raise ValueError(f"{binding.asset_id} Drive file ID differs from the locked contract")
    if fetched.size_bytes != binding.size_bytes:
        raise ValueError(f"{binding.asset_id} size differs from the locked contract")
    if fetched.drive_md5 != binding.drive_md5:
        raise ValueError(f"{binding.asset_id} Drive MD5 differs from the locked contract")
    return fetched, actual_sha256


def _fetch_geometry_asset(
    fetcher: Callable[..., FetchedAsset],
    *,
    config_path: Path,
    source_sha256: str,
    dataset_id: str,
    asset_id: str,
    expected_sha256: str,
    data_root: Path,
) -> tuple[FetchedAsset, str]:
    fetched = fetcher(
        config_path=config_path,
        dataset_id=dataset_id,
        asset_id=asset_id,
        output_root=data_root,
        extract=False,
        bootstrap_sha256=False,
    )
    actual_sha256 = _validate_fetched_asset(
        fetched,
        dataset_id=dataset_id,
        asset_id=asset_id,
        source_sha256=source_sha256,
    )
    if actual_sha256 != expected_sha256:
        raise ValueError(f"{asset_id} SHA256 differs from the locked geometry contract")
    return fetched, actual_sha256


def _validate_fetched_asset(
    fetched: FetchedAsset,
    *,
    dataset_id: str,
    asset_id: str,
    source_sha256: str,
) -> str:
    if fetched.dataset_id != dataset_id or fetched.asset_id != asset_id:
        raise ValueError(f"fetcher returned the wrong asset for {asset_id}")
    if fetched.config_sha256 != source_sha256:
        raise ValueError(f"fetcher used the wrong manifest for {asset_id}")
    if fetched.local_path.stat().st_size != fetched.size_bytes:
        raise ValueError(f"fetcher returned the wrong size for {asset_id}")
    actual_sha256 = sha256_file(fetched.local_path)
    if fetched.sha256 != actual_sha256:
        raise ValueError(f"fetcher returned the wrong SHA256 for {asset_id}")
    return actual_sha256


def _validate_v1_manifest(
    manifest: Mapping[str, object],
    *,
    set_id: str,
    contract: LockedIntervalExecutionContract,
    video: FetchedAsset,
    video_sha256: str,
    xml_sha256: str,
) -> None:
    expected = {
        "dataset_id": "utfpr",
        "set_id": set_id,
        "split": "test",
        "clip": video.asset_id,
        "camera_id": f"utfpr_{set_id.lower()}",
        "model_hash": contract.model_sha256,
        "video_hash": video_sha256,
        "truth_hash": xml_sha256,
        "calibration_config_hash": contract.config_hashes["utfpr_evidence_sha256"],
        "pilot_only": False,
        "calibration_source": "utfpr_pixel_proxy",
        "calibration_mode": "utfpr_pixel_proxy",
        "metric_speed_admitted": False,
        "metric_units": "pixel_proxy_not_meters",
    }
    for name, value in expected.items():
        actual = manifest.get(name)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"V1 observation cache {name} differs from locked inputs")


def _projection_config(parameters: Mapping[str, object]) -> MetricObservationProjectionConfig:
    if parameters.get("contact_point_mode") != ContactPointMode.BBOX_INSET.value:
        raise ValueError("locked metric projection must use bbox_inset")
    return MetricObservationProjectionConfig(
        contact_point_mode=ContactPointMode.BBOX_INSET,
        vertical_inset_ratio=_number(parameters["vertical_inset_ratio"]),
        base_sigma_ratio=_number(parameters["base_sigma_ratio"]),
        minimum_sigma_px=_number(parameters["minimum_sigma_px"]),
    )


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("locked metric projection parameters must be numeric")
    return float(value)


def _validate_v2_manifest(
    manifest: Mapping[str, object],
    *,
    v1_cache_hash: str,
    v1_manifest_sha256: str,
    geometry_asset_group: str,
    geometry_hashes: Mapping[str, str],
    contract: LockedIntervalExecutionContract,
    set_id: str,
) -> None:
    projection_hashes = contract.metric_projection["metric_observation_projection_hashes"]
    if not isinstance(projection_hashes, Mapping) or set_id not in projection_hashes:
        raise ValueError("V2 metric observation projection hash is absent from contract")
    expected = {
        "observation_schema_version": 2,
        "speed_calibration_applied": False,
        "source_observation_cache_hash": v1_cache_hash,
        "source_observation_manifest_sha256": v1_manifest_sha256,
        "geometry_asset_group": geometry_asset_group,
        "projection_contract_hash": contract.metric_projection["projection_contract_hash"],
        "metric_observation_projection_hash": projection_hashes[set_id],
        **geometry_hashes,
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            label = name.replace("_", " ")
            raise ValueError(f"V2 observation cache {label} differs from locked inputs")
