from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import stat
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import Any, Protocol

import yaml
from domain.calibration.models import CalibrationPoint, HomographyResult
from domain.calibration.service import CalibrationService
from domain.detection.service import DetectionService
from domain.speed.evidence import GroundTruthAssociation, SpeedGroundTruthEvent
from domain.zones.models import ZoneConfig
from infrastructure.benchmarks.utfpr import UTFPRSpeedAdapter, build_utfpr_associations
from infrastructure.cv.supervision_adapter import SupervisionRuntimeAdapter
from infrastructure.cv.video_processor import (
    OpenCVVideoFrameSource,
    SupervisionVideoProcessor,
    VideoFrame,
)

from ops.evidence.core import (
    _read_regular_file_snapshot,
    association_artifact_hash,
    load_observation_cache,
    load_observation_cache_manifest,
    sha256_file,
    write_ground_truth_associations_csv,
    write_observation_cache,
    write_truth_events_csv,
)
from ops.evidence.fetch_drive_asset import DriveAsset, load_manifest
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.replay import validate_interval_association_coverage

_UTFPR_VEHICLE_CLASS_IDS = {2, 3, 5, 7}
_UTFPR_FPS = 30.15
_UTFPR_DEVICE = "mps"
_UTFPR_ASSET_MANIFEST = "thesis_datasets.yaml"
_UTFPR_PUBLIC_ASSET_MANIFEST = "utfpr_public_assets.yaml"
_UTFPR_SET01_VIDEO_ASSET = "Set01_video01.h264"
_UTFPR_SET01_TRUTH_ASSET = "Set01_video01.xml"
_UTFPR_SET01_VIDEO_PATH = "utfpr/Set01/Set01_video01.h264"
_UTFPR_SET01_TRUTH_PATH = "utfpr/Set01/Set01_video01.xml"
_UTFPR_DATASET_SPLITS = {
    "Set01": "dev",
    "Set02": "test",
    "Set03": "validation",
    "Set04": "test",
    "Set05": "test",
}
_ASSOCIATION_AUDIT_FIELDS = (
    "audit_rank",
    "selection_hash",
    "dataset_id",
    "clip",
    "camera_id",
    "measurement_id",
    "frame_index",
    "frame_start",
    "frame_end",
    "class_name",
    "lane_id",
    "gt_speed_kmh",
    "anchor_bbox_xyxy",
    "association_status",
    "tracker_id",
    "spatial_compatible",
    "temporal_overlap_frames",
    "exclusion_reason",
)
_OBSERVATION_CACHE_FILES = ("cache_manifest.json", "observations.jsonl")


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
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
class UTFPRDatasetSetConfig:
    set_id: str
    split: str
    camera_id: str
    video_asset: DriveAsset
    truth_asset: DriveAsset


@dataclass(frozen=True)
class UTFPRPilotConfig:
    set_id: str
    split: str
    camera_id: str
    fps_override: float
    device: str
    chunk_size: int
    reusable_cache_config_sha256: str | None
    model_name: str
    confidence_threshold: float
    allowed_class_ids: tuple[int, ...]
    min_anchor_coverage: float
    ambiguity_coverage_margin: float
    pilot_only: bool
    source_hash: str
    asset_manifest_path: Path
    video_asset: DriveAsset
    truth_asset: DriveAsset


_FileStatSnapshot = tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class _ObservationCacheSnapshot:
    directory_identity: tuple[int, int]
    file_hashes: tuple[tuple[str, str], ...]
    file_stats: tuple[tuple[str, _FileStatSnapshot], ...]


class EvidenceObservationProcessor(Protocol):
    def process_frames(
        self,
        frames: Iterable[VideoFrame],
        *,
        reset_evidence_geometry_state: bool = True,
    ) -> object: ...

    def evidence_observations(self) -> list[dict[str, object]]: ...


def _validate_utfpr_config_schema(payload: Mapping[str, Any]) -> None:
    schema_version = payload.get("schema_version")
    if (
        type(schema_version) is not int
        or schema_version != 1
        or payload.get("dataset_id") != "utfpr"
    ):
        raise ValueError("UTFPR config requires schema_version 1 and dataset_id utfpr")


def _validate_utfpr_protocol(payload: Mapping[str, Any]) -> float:
    protocol = _mapping(payload.get("protocol"), "UTFPR protocol")
    eligible_cohort = protocol.get("eligible_cohort")
    loop_speed = eligible_cohort.get("loop_speed") if isinstance(eligible_cohort, Mapping) else None
    if (
        set(protocol)
        != {
            "protocol_version",
            "fps_override",
            "iframe_role",
            "truth_speed_definition",
            "annotation_window_role",
            "annotation_window_endpoint_policy",
            "eligible_cohort",
        }
        or type(protocol.get("protocol_version")) is not int
        or protocol.get("protocol_version") != 3
        or protocol.get("iframe_role") != "association_anchor_only"
        or protocol.get("truth_speed_definition") != "inductive_loop_scalar"
        or protocol.get("annotation_window_role") != "association_and_local_prediction_aggregation"
        or protocol.get("annotation_window_endpoint_policy") != "local_inclusive"
        or not isinstance(eligible_cohort, Mapping)
        or set(eligible_cohort) != {"plate", "radar", "sema", "loop_speed"}
        or eligible_cohort.get("plate") is not True
        or eligible_cohort.get("radar") is not True
        or eligible_cohort.get("sema") is not False
        or not isinstance(loop_speed, Mapping)
        or set(loop_speed) != {"source_schema", "physical_meaning", "validity"}
        or loop_speed.get("source_schema") != "legacy_xml_radar_element_speed_attribute"
        or loop_speed.get("physical_meaning") != "inductive_loop_scalar_speed"
        or loop_speed.get("validity") != "present_numeric_finite_non_negative"
    ):
        raise ValueError("UTFPR protocol semantics differ from the frozen contract")
    fps_override = protocol["fps_override"]
    if (
        isinstance(fps_override, bool)
        or not isinstance(fps_override, (int, float))
        or fps_override != _UTFPR_FPS
        or not math.isfinite(fps_override)
    ):
        raise ValueError("UTFPR fps_override must be 30.15")
    return _UTFPR_FPS


def load_utfpr_dataset_sets(
    config_path: Path,
    *,
    split: str | None = None,
) -> tuple[UTFPRDatasetSetConfig, ...]:
    payload = _mapping(
        yaml.load(config_path.read_bytes().decode("utf-8"), Loader=_UniqueKeyLoader),
        "UTFPR config",
    )
    _validate_utfpr_config_schema(payload)
    _validate_utfpr_protocol(payload)
    if payload.get("asset_manifest") != _UTFPR_ASSET_MANIFEST:
        raise ValueError("UTFPR config requires adjacent thesis_datasets.yaml")
    sets = _mapping(payload.get("sets"), "UTFPR sets config")
    if split is None and set(sets) != set(_UTFPR_DATASET_SPLITS):
        raise ValueError("UTFPR dataset sets must contain exactly Set01 through Set05")
    if split is not None and split not in set(_UTFPR_DATASET_SPLITS.values()):
        raise ValueError("UTFPR split must be dev, validation, or test")
    selected_set_ids = tuple(
        set_id
        for set_id, expected_split in _UTFPR_DATASET_SPLITS.items()
        if split is None or expected_split == split
    )
    missing = [set_id for set_id in selected_set_ids if set_id not in sets]
    if missing:
        raise ValueError(f"UTFPR config is missing requested sets: {', '.join(missing)}")

    manifest_name = (
        _UTFPR_PUBLIC_ASSET_MANIFEST if split in {"dev", "validation"} else _UTFPR_ASSET_MANIFEST
    )
    asset_manifest = load_manifest(config_path.parent / manifest_name)
    configs: list[UTFPRDatasetSetConfig] = []
    for set_id in selected_set_ids:
        expected_split = _UTFPR_DATASET_SPLITS[set_id]
        selected = _mapping(sets[set_id], f"UTFPR set {set_id}")
        video_asset_id = f"{set_id}_video01.h264"
        truth_asset_id = f"{set_id}_video01.xml"
        camera_id = f"utfpr_{set_id.lower()}"
        if selected.get("split") != expected_split:
            raise ValueError(f"UTFPR {set_id} split must be {expected_split}")
        if selected.get("video_asset") != video_asset_id:
            raise ValueError(f"UTFPR {set_id} video asset must be {video_asset_id}")
        if selected.get("truth_asset") != truth_asset_id:
            raise ValueError(f"UTFPR {set_id} truth asset must be {truth_asset_id}")
        if selected.get("camera_id") != camera_id:
            raise ValueError(f"UTFPR {set_id} camera ID must be {camera_id}")

        video_asset = asset_manifest.asset("utfpr", video_asset_id)
        truth_asset = asset_manifest.asset("utfpr", truth_asset_id)
        if video_asset.split != expected_split or truth_asset.split != expected_split:
            raise ValueError(f"UTFPR asset split differs from config for {set_id}")
        if video_asset.role != "main_benchmark_video":
            raise ValueError(f"UTFPR {set_id} video role must be main_benchmark_video")
        if truth_asset.role != "official_loop_annotation":
            raise ValueError(f"UTFPR {set_id} truth role must be official_loop_annotation")
        if video_asset.local_path != f"utfpr/{set_id}/{video_asset_id}":
            raise ValueError(f"UTFPR {set_id} video path differs from the canonical manifest")
        if truth_asset.local_path != f"utfpr/{set_id}/{truth_asset_id}":
            raise ValueError(f"UTFPR {set_id} truth path differs from the canonical manifest")
        configs.append(
            UTFPRDatasetSetConfig(
                set_id=set_id,
                split=expected_split,
                camera_id=camera_id,
                video_asset=video_asset,
                truth_asset=truth_asset,
            )
        )
    return tuple(configs)


def load_utfpr_pilot_config(config_path: Path, *, set_id: str) -> UTFPRPilotConfig:
    source = config_path.read_bytes()
    payload = _mapping(
        yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
        "UTFPR config",
    )
    _validate_utfpr_config_schema(payload)
    fps_override = _validate_utfpr_protocol(payload)

    observation = _mapping(payload.get("observation"), "UTFPR observation config")
    chunk_size = int(observation["chunk_size"])
    if chunk_size <= 0:
        raise ValueError("UTFPR observation chunk_size must be positive")
    reusable_cache_config_sha256 = observation.get("reusable_cache_config_sha256")
    if reusable_cache_config_sha256 is not None and (
        not isinstance(reusable_cache_config_sha256, str)
        or len(reusable_cache_config_sha256) != 64
        or any(character not in "0123456789abcdef" for character in reusable_cache_config_sha256)
    ):
        raise ValueError("UTFPR reusable cache config SHA256 must be lowercase hex")
    if observation.get("calibration_mode") != "utfpr_pixel_proxy":
        raise ValueError("UTFPR pilot requires utfpr_pixel_proxy calibration")
    if observation.get("pilot_only") is not True:
        raise ValueError("UTFPR pixel proxy must remain pilot_only")
    detector = _mapping(observation.get("detector"), "UTFPR detector config")
    tracker = _mapping(observation.get("tracker"), "UTFPR tracker config")
    device = str(detector.get("device", ""))
    if device != _UTFPR_DEVICE:
        raise ValueError("UTFPR detector device must be mps")
    allowed_class_ids = tuple(int(value) for value in detector["allowed_class_ids"])
    if allowed_class_ids != tuple(sorted(_UTFPR_VEHICLE_CLASS_IDS)):
        raise ValueError("UTFPR detector vehicle class IDs differ from runtime contract")
    if tracker.get("type") != "ByteTrack":
        raise ValueError("UTFPR tracker type must be ByteTrack")
    if float(tracker.get("frame_rate", 0.0)) != fps_override:
        raise ValueError("UTFPR tracker frame_rate must equal fps_override")

    association = _mapping(payload.get("association"), "UTFPR association config")
    min_anchor_coverage = float(association["min_anchor_coverage"])
    if min_anchor_coverage != 0.90:
        raise ValueError("UTFPR min_anchor_coverage must be 0.90")
    if payload.get("asset_manifest") != _UTFPR_ASSET_MANIFEST:
        raise ValueError("UTFPR config requires adjacent thesis_datasets.yaml")
    if set_id != "Set01":
        raise ValueError("UTFPR pilot preparation is restricted to Set01")
    sets = _mapping(payload.get("sets"), "UTFPR sets config")
    selected = _mapping(sets.get(set_id), f"UTFPR set {set_id}")
    split = str(selected["split"])
    if split != "dev":
        raise ValueError("UTFPR Set01 split must be dev")
    if selected.get("video_asset") != _UTFPR_SET01_VIDEO_ASSET:
        raise ValueError("UTFPR Set01 video asset must be Set01_video01.h264")
    if selected.get("truth_asset") != _UTFPR_SET01_TRUTH_ASSET:
        raise ValueError("UTFPR Set01 truth asset must be Set01_video01.xml")
    if selected.get("camera_id") != "utfpr_set01":
        raise ValueError("UTFPR Set01 camera ID must be utfpr_set01")
    asset_manifest_path = config_path.parent / _UTFPR_PUBLIC_ASSET_MANIFEST
    asset_manifest = load_manifest(asset_manifest_path)
    video_asset = asset_manifest.asset("utfpr", str(selected["video_asset"]))
    truth_asset = asset_manifest.asset("utfpr", str(selected["truth_asset"]))
    if video_asset.split != split or truth_asset.split != split:
        raise ValueError(f"UTFPR asset split differs from config for {set_id}")
    if video_asset.role != "main_benchmark_video":
        raise ValueError("UTFPR video asset role must be main_benchmark_video")
    if truth_asset.role != "official_loop_annotation":
        raise ValueError("UTFPR truth asset role must be official_loop_annotation")
    if video_asset.local_path != _UTFPR_SET01_VIDEO_PATH:
        raise ValueError("UTFPR Set01 video path differs from the canonical manifest")
    if truth_asset.local_path != _UTFPR_SET01_TRUTH_PATH:
        raise ValueError("UTFPR Set01 truth path differs from the canonical manifest")

    return UTFPRPilotConfig(
        set_id=set_id,
        split=split,
        camera_id=str(selected["camera_id"]),
        fps_override=fps_override,
        device=device,
        chunk_size=chunk_size,
        reusable_cache_config_sha256=reusable_cache_config_sha256,
        model_name=str(detector["model_name"]),
        confidence_threshold=float(detector["confidence_threshold"]),
        allowed_class_ids=allowed_class_ids,
        min_anchor_coverage=min_anchor_coverage,
        ambiguity_coverage_margin=float(association["ambiguity_coverage_margin"]),
        pilot_only=True,
        source_hash=hashlib.sha256(source).hexdigest(),
        asset_manifest_path=asset_manifest_path,
        video_asset=video_asset,
        truth_asset=truth_asset,
    )


def inspect_video_frame_dimensions(video_path: Path) -> tuple[int, int]:
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("opencv-python is required to inspect UTFPR videos") from exc

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"could not decode first video frame: {video_path}")
        height, width = frame.shape[:2]
        return int(width), int(height)
    finally:
        capture.release()


def _mps_is_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.backends.mps.is_available())


def build_utfpr_pixel_proxy(
    frame_width: int,
    frame_height: int,
) -> tuple[HomographyResult, dict[str, object]]:
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive")
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0.0, 0.0, 0.0, 0.0),
            CalibrationPoint(float(frame_width), 0.0, float(frame_width), 0.0),
            CalibrationPoint(
                float(frame_width),
                float(frame_height),
                float(frame_width),
                float(frame_height),
            ),
            CalibrationPoint(0.0, float(frame_height), 0.0, float(frame_height)),
        ]
    )
    return calibration, {
        "calibration_source": "utfpr_pixel_proxy",
        "calibration_trusted": False,
        "pilot_only": True,
        "metric_units": "pixel_proxy_not_meters",
    }


def build_utfpr_pilot_processor(
    video_path: Path,
    *,
    model_path: Path,
    device: str,
    fps_override: float,
    confidence_threshold: float,
) -> SupervisionVideoProcessor:
    if device != _UTFPR_DEVICE:
        raise ValueError("UTFPR detector device must be mps")
    if fps_override != _UTFPR_FPS:
        raise ValueError("UTFPR fps_override must be 30.15")
    if not _mps_is_available():
        raise RuntimeError("UTFPR detector requires available Apple MPS")
    frame_width, frame_height = inspect_video_frame_dimensions(video_path)
    calibration, calibration_context = build_utfpr_pixel_proxy(
        frame_width,
        frame_height,
    )
    return SupervisionVideoProcessor(
        detector=DetectionService(
            model_path=str(model_path),
            device=device,
            confidence_threshold=confidence_threshold,
            allowed_class_ids=_UTFPR_VEHICLE_CLASS_IDS,
        ),
        adapter=SupervisionRuntimeAdapter(frame_rate=fps_override),
        calibration=calibration,
        zone=ZoneConfig(
            name="tracking_only_boundary_not_measurement",
            line_start=[0.0, 0.0],
            line_end=[float(frame_width), 0.0],
        ),
        fps=fps_override,
        frame_width=frame_width,
        frame_height=frame_height,
        calibration_context=calibration_context,
        trajectory_reconstruction_enabled=False,
    )


def collect_evidence_observations(
    processor: EvidenceObservationProcessor,
    frames: Iterable[VideoFrame],
    *,
    chunk_size: int,
) -> list[dict[str, object]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    observations: list[dict[str, object]] = []
    iterator = iter(frames)
    reset_evidence_geometry_state = True
    while batch := list(islice(iterator, chunk_size)):
        processor.process_frames(
            batch,
            reset_evidence_geometry_state=reset_evidence_geometry_state,
        )
        observations.extend(processor.evidence_observations())
        reset_evidence_geometry_state = False
    return observations


def prepare_observation_cache(
    config_path: Path,
    *,
    data_root: Path,
    model_path: Path,
    output_dir: Path,
    set_id: str = "Set01",
    max_frames: int | None = None,
    pilot_only: bool = True,
) -> str:
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"output already exists: {output_dir}")
    if pilot_only:
        config = load_utfpr_pilot_config(config_path, set_id=set_id)
    else:
        if set_id not in {"Set02", "Set04", "Set05"}:
            raise ValueError("non-pilot preparation is restricted to locked test sets")
        runtime = load_utfpr_pilot_config(config_path, set_id="Set01")
        selected = next(
            item
            for item in load_utfpr_dataset_sets(config_path, split="test")
            if item.set_id == set_id
        )
        config = replace(
            runtime,
            set_id=selected.set_id,
            split=selected.split,
            camera_id=selected.camera_id,
            pilot_only=False,
            video_asset=selected.video_asset,
            truth_asset=selected.truth_asset,
        )
    if model_path.name != config.model_name:
        raise ValueError(f"model file name must be {config.model_name}")
    video_path = data_root / config.video_asset.local_path
    truth_path = data_root / config.truth_asset.local_path
    model_hash = sha256_file(model_path)
    video_hash = _verify_and_hash_local_asset(video_path, config.video_asset)
    truth_hash = _verify_and_hash_local_asset(truth_path, config.truth_asset)
    processor = build_utfpr_pilot_processor(
        video_path,
        model_path=model_path,
        device=config.device,
        fps_override=config.fps_override,
        confidence_threshold=config.confidence_threshold,
    )
    frame_source = OpenCVVideoFrameSource(
        str(video_path),
        max_frames=max_frames,
        fps_override=config.fps_override,
    )
    first_frame_index: int | None = None
    last_frame_index: int | None = None

    def frames_with_range() -> Iterable[VideoFrame]:
        nonlocal first_frame_index, last_frame_index
        for frame in frame_source.frames():
            if first_frame_index is None:
                first_frame_index = frame.frame_index
            last_frame_index = frame.frame_index
            yield frame

    observations = collect_evidence_observations(
        processor,
        frames_with_range(),
        chunk_size=config.chunk_size,
    )
    if first_frame_index is None or last_frame_index is None:
        raise ValueError(f"UTFPR video did not yield frames: {video_path}")
    if _verify_and_hash_local_asset(video_path, config.video_asset) != video_hash:
        raise ValueError("UTFPR video changed during preparation")
    if _verify_and_hash_local_asset(truth_path, config.truth_asset) != truth_hash:
        raise ValueError("UTFPR truth changed during preparation")
    if sha256_file(model_path) != model_hash:
        raise ValueError("UTFPR model changed during preparation")
    return _publish_observation_cache(
        output_dir,
        observations,
        {
            "dataset_id": "utfpr",
            "clip": video_path.name,
            "set_id": config.set_id,
            "split": config.split,
            "camera_id": config.camera_id,
            "model_hash": model_hash,
            "video_hash": video_hash,
            "truth_hash": truth_hash,
            "calibration_config_hash": config.source_hash,
            "detector_config": {
                "model_name": config.model_name,
                "device": config.device,
                "confidence_threshold": config.confidence_threshold,
                "allowed_class_ids": list(config.allowed_class_ids),
            },
            "tracker_config": {"type": "ByteTrack", "frame_rate": config.fps_override},
            "frame_range": [first_frame_index, last_frame_index],
            "command": "python -m ops.evidence.prepare_utfpr",
            "pilot_only": pilot_only,
            "calibration_source": "utfpr_pixel_proxy",
            "calibration_mode": "utfpr_pixel_proxy",
            "metric_speed_admitted": False,
            "metric_units": "pixel_proxy_not_meters",
        },
    )


def prepare_set01_evidence_bundle(
    config_path: Path,
    *,
    data_root: Path,
    model_path: Path,
    output_dir: Path,
    set_id: str = "Set01",
    max_frames: int | None = None,
    source_observation_cache: Path | None = None,
) -> str:
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if source_observation_cache is not None and max_frames is not None:
        raise ValueError("max_frames cannot be used with a frozen observation cache")
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"output already exists: {output_dir}")
    config = load_utfpr_pilot_config(config_path, set_id=set_id)
    truth_path = data_root / config.truth_asset.local_path
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.",
            suffix=".part",
            dir=output_dir.parent,
        )
    )
    try:
        cache_dir = temporary / "observation_cache"
        source_cache_snapshot: _ObservationCacheSnapshot | None = None
        source_cache_manifest_sha256: str | None = None
        if source_observation_cache is None:
            cache_hash = prepare_observation_cache(
                config_path,
                data_root=data_root,
                model_path=model_path,
                output_dir=cache_dir,
                set_id=set_id,
                max_frames=max_frames,
            )
        else:
            (
                cache_hash,
                source_cache_manifest_sha256,
                source_cache_snapshot,
            ) = _copy_observation_cache_snapshot(source_observation_cache, cache_dir)
        observations, actual_cache_hash = load_observation_cache(cache_dir)
        if actual_cache_hash != cache_hash:
            raise ValueError("UTFPR observation cache changed during bundle preparation")
        cache_manifest = load_observation_cache_manifest(cache_dir)
        _validate_set01_bundle_cache_manifest(
            cache_manifest,
            config=config,
            model_path=model_path,
            truth_path=truth_path,
        )
        truth_events = UTFPRSpeedAdapter().load_ground_truth(
            truth_path,
            set_id=config.set_id,
            clip=str(cache_manifest["clip"]),
        )
        if not truth_events:
            raise ValueError("UTFPR Set01 has no eligible inductive-loop truth events")
        associations = build_utfpr_associations(
            truth_events,
            observations,
            min_anchor_coverage=config.min_anchor_coverage,
            ambiguity_coverage_margin=config.ambiguity_coverage_margin,
        )
        validate_interval_association_coverage(truth_events, associations)

        truth_output = temporary / "truth_events.csv"
        association_output = temporary / "associations.csv"
        write_truth_events_csv(truth_output, truth_events)
        write_ground_truth_associations_csv(
            association_output,
            associations,
            observation_cache_hash=cache_hash,
        )
        audit_rows = build_association_audit_rows(truth_events, associations)
        audit_output = temporary / "audit" / "association_sample.csv"
        _write_association_audit_csv(audit_output, audit_rows)
        status_counts = Counter(item.status.value for item in associations)
        bundle_manifest = {
            "schema_version": 1,
            "dataset_id": "utfpr",
            "set_id": config.set_id,
            "split": config.split,
            "clip": cache_manifest["clip"],
            "camera_id": config.camera_id,
            "configuration_hash": config.source_hash,
            "model_hash": cache_manifest["model_hash"],
            "video_hash": cache_manifest["video_hash"],
            "truth_hash": cache_manifest["truth_hash"],
            "observation_cache_path": "observation_cache",
            "observation_cache_hash": cache_hash,
            "truth_events_path": truth_output.name,
            "truth_events_sha256": sha256_file(truth_output),
            "eligible_truth_count": len(truth_events),
            "association_path": association_output.name,
            "association_artifact_hash": association_artifact_hash(association_output),
            "association_status_counts": dict(sorted(status_counts.items())),
            "audit_sample_path": "audit/association_sample.csv",
            "audit_sample_sha256": sha256_file(audit_output),
            "audit_sample_count": len(audit_rows),
            "audit_sample_target": 30,
            "audit_sample_seed": 0,
            "pilot_only": True,
            "calibration_source": "utfpr_pixel_proxy",
            "calibration_mode": "utfpr_pixel_proxy",
            "metric_speed_admitted": False,
            "metric_units": "pixel_proxy_not_meters",
        }
        if source_cache_manifest_sha256 is not None:
            bundle_manifest["source_observation_cache_manifest_sha256"] = (
                source_cache_manifest_sha256
            )
        manifest_path = temporary / "bundle_manifest.json"
        manifest_path.write_text(
            json.dumps(bundle_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _validate_set01_bundle_cache_manifest(
            load_observation_cache_manifest(cache_dir),
            config=config,
            model_path=model_path,
            truth_path=truth_path,
        )
        if source_observation_cache is not None and source_cache_snapshot is not None:
            _recheck_observation_cache_snapshot(
                source_observation_cache,
                source_cache_snapshot,
            )
        bundle_hash = sha256_file(manifest_path)
        try:
            rename_directory_noreplace(temporary, output_dir)
        except FileExistsError as exc:
            raise ValueError(f"output already exists: {output_dir}") from exc
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return bundle_hash


def _copy_observation_cache_snapshot(
    source_dir: Path,
    output_dir: Path,
) -> tuple[str, str, _ObservationCacheSnapshot]:
    file_bytes, source_snapshot = _read_observation_cache_snapshot(source_dir)
    output_dir.mkdir()
    for name in _OBSERVATION_CACHE_FILES:
        (output_dir / name).write_bytes(file_bytes[name])
    _, cache_hash = load_observation_cache(output_dir)
    file_hashes = dict(source_snapshot.file_hashes)
    return cache_hash, file_hashes["cache_manifest.json"], source_snapshot


def _recheck_observation_cache_snapshot(
    source_dir: Path,
    expected_snapshot: _ObservationCacheSnapshot,
) -> None:
    _, actual_snapshot = _read_observation_cache_snapshot(source_dir)
    if actual_snapshot != expected_snapshot:
        raise ValueError("source observation cache changed during bundle rebuild")


def _read_observation_cache_snapshot(
    source_dir: Path,
) -> tuple[dict[str, bytes], _ObservationCacheSnapshot]:
    directory_fd = _open_directory_nofollow(source_dir)
    try:
        directory_stat = os.fstat(directory_fd)
        actual_names = set(os.listdir(directory_fd))
        if actual_names != set(_OBSERVATION_CACHE_FILES):
            raise ValueError("observation cache files differ from the frozen cache schema")
        file_bytes: dict[str, bytes] = {}
        file_stats: list[tuple[str, _FileStatSnapshot]] = []
        for name in _OBSERVATION_CACHE_FILES:
            payload, file_stat = _read_regular_file_snapshot(
                name,
                f"observation cache {name}",
                dir_fd=directory_fd,
            )
            file_bytes[name] = payload
            file_stats.append((name, file_stat))
        snapshot = _ObservationCacheSnapshot(
            directory_identity=(directory_stat.st_dev, directory_stat.st_ino),
            file_hashes=tuple(
                (name, hashlib.sha256(file_bytes[name]).hexdigest())
                for name in _OBSERVATION_CACHE_FILES
            ),
            file_stats=tuple(file_stats),
        )
        return file_bytes, snapshot
    finally:
        os.close(directory_fd)


def _open_directory_nofollow(path: Path) -> int:
    if ".." in path.parts:
        raise ValueError(f"observation cache must be a regular directory: {path}")
    absolute_path = Path(os.path.abspath(path))
    flags = (
        os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    )
    descriptor: int | None = None
    try:
        descriptor = os.open(absolute_path.anchor, flags)
        for component in absolute_path.parts[1:]:
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
        if descriptor is None or not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise ValueError(f"observation cache must be a regular directory: {path}")
        return descriptor
    except ValueError:
        if descriptor is not None:
            os.close(descriptor)
        raise
    except OSError as exc:
        if descriptor is not None:
            os.close(descriptor)
        raise ValueError(f"observation cache must be a regular directory: {path}") from exc


def build_association_audit_rows(
    truth_events: Iterable[SpeedGroundTruthEvent],
    associations: Iterable[GroundTruthAssociation],
    *,
    sample_size: int = 30,
    seed: int = 0,
) -> list[dict[str, object]]:
    if sample_size <= 0:
        raise ValueError("association audit sample_size must be positive")
    truths = list(truth_events)
    association_by_key = validate_interval_association_coverage(truths, associations)
    ranked = sorted(
        truths,
        key=lambda truth: _association_audit_selection_key(truth, seed=seed),
    )[:sample_size]
    rows: list[dict[str, object]] = []
    for audit_rank, truth in enumerate(ranked, start=1):
        selection_hash, _ = _association_audit_selection_key(truth, seed=seed)
        association = association_by_key[
            (truth.dataset_id, truth.clip, truth.camera_id, truth.measurement_id)
        ]
        rows.append(
            {
                "audit_rank": audit_rank,
                "selection_hash": selection_hash,
                "dataset_id": truth.dataset_id,
                "clip": truth.clip,
                "camera_id": truth.camera_id,
                "measurement_id": truth.measurement_id,
                "frame_index": truth.frame_index,
                "frame_start": truth.frame_start,
                "frame_end": truth.frame_end,
                "class_name": truth.class_name,
                "lane_id": truth.lane_id,
                "gt_speed_kmh": truth.gt_speed_kmh,
                "anchor_bbox_xyxy": json.dumps(
                    list(truth.anchor_bbox_xyxy or ()),
                    separators=(",", ":"),
                ),
                "association_status": association.status.value,
                "tracker_id": association.tracker_id,
                "spatial_compatible": association.spatial_compatible,
                "temporal_overlap_frames": association.temporal_overlap_frames,
                "exclusion_reason": association.exclusion_reason,
            }
        )
    return rows


def _association_audit_selection_key(
    truth: SpeedGroundTruthEvent,
    *,
    seed: int,
) -> tuple[str, str]:
    identity = "\x1f".join((truth.dataset_id, truth.clip, truth.camera_id, truth.measurement_id))
    digest = hashlib.sha256(f"{seed}\x1f{identity}".encode()).hexdigest()
    return digest, identity


def _write_association_audit_csv(
    path: Path,
    rows: Iterable[Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_ASSOCIATION_AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _validate_set01_bundle_cache_manifest(
    manifest: Mapping[str, object],
    *,
    config: UTFPRPilotConfig,
    model_path: Path,
    truth_path: Path,
) -> None:
    if model_path.name != config.model_name:
        raise ValueError("UTFPR bundle model file differs from frozen contract")
    expected_video_hash = config.video_asset.sha256
    if expected_video_hash is None:
        raise ValueError("UTFPR video asset requires a frozen SHA256")
    video_name = Path(config.video_asset.local_path).name
    expected_fields: dict[str, object] = {
        "dataset_id": "utfpr",
        "clip": video_name,
        "set_id": config.set_id,
        "split": config.split,
        "camera_id": config.camera_id,
        "model_hash": sha256_file(model_path),
        "video_hash": expected_video_hash,
        "truth_hash": sha256_file(truth_path),
        "pilot_only": True,
        "calibration_source": "utfpr_pixel_proxy",
        "calibration_mode": "utfpr_pixel_proxy",
        "metric_speed_admitted": False,
        "metric_units": "pixel_proxy_not_meters",
    }
    for field_name, expected in expected_fields.items():
        actual = manifest.get(field_name)
        if (type(expected) is bool and actual is not expected) or (
            type(expected) is not bool and actual != expected
        ):
            raise ValueError(f"UTFPR bundle cache {field_name} differs from frozen contract")
    source_config_hash = manifest.get("calibration_config_hash")
    allowed_source_config_hashes = {config.source_hash}
    if config.reusable_cache_config_sha256 is not None:
        allowed_source_config_hashes.add(config.reusable_cache_config_sha256)
    if (
        type(source_config_hash) is not str
        or source_config_hash not in allowed_source_config_hashes
    ):
        raise ValueError("UTFPR bundle cache calibration_config_hash differs from frozen contract")
    detector_config = manifest.get("detector_config")
    if not isinstance(detector_config, Mapping):
        raise ValueError("UTFPR bundle cache detector_config must be a mapping")
    expected_detector_config = {
        "model_name": config.model_name,
        "device": config.device,
        "confidence_threshold": config.confidence_threshold,
        "allowed_class_ids": list(config.allowed_class_ids),
    }
    allowed_class_ids = detector_config.get("allowed_class_ids")
    if (
        dict(detector_config) != expected_detector_config
        or not isinstance(allowed_class_ids, list)
        or any(type(value) is not int for value in allowed_class_ids)
    ):
        raise ValueError("UTFPR bundle cache detector_config differs from frozen contract")
    tracker_config = manifest.get("tracker_config")
    if not isinstance(tracker_config, Mapping):
        raise ValueError("UTFPR bundle cache tracker_config must be a mapping")
    expected_tracker_config = {"type": "ByteTrack", "frame_rate": config.fps_override}
    if dict(tracker_config) != expected_tracker_config:
        raise ValueError("UTFPR bundle cache tracker_config differs from frozen contract")


def _verify_and_hash_local_asset(path: Path, asset: DriveAsset) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"local asset is missing or unsafe: {path}")
    actual_size = path.stat().st_size
    if actual_size != asset.size_bytes:
        raise ValueError(
            f"local asset size differs for {asset.asset_id}: "
            f"expected {asset.size_bytes}, got {actual_size}"
        )
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    if md5.hexdigest() != asset.drive_md5:
        raise ValueError(f"local asset MD5 differs for {asset.asset_id}")
    return sha256.hexdigest()


def _publish_observation_cache(
    output_dir: Path,
    observations: Iterable[dict[str, object]],
    metadata: dict[str, object],
) -> str:
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.",
            suffix=".part",
            dir=output_dir.parent,
        )
    )
    try:
        cache_hash = write_observation_cache(temporary, observations, metadata)
        if output_dir.exists() or output_dir.is_symlink():
            raise ValueError(f"output already exists: {output_dir}")
        temporary.rename(output_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return cache_hash


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare UTFPR Set01 evidence artifacts")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output-dir", type=Path)
    output.add_argument("--bundle-output-dir", type=Path)
    parser.add_argument("--source-observation-cache", type=Path)
    parser.add_argument("--set-id", choices=("Set01",), default="Set01")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args(argv)
    if args.source_observation_cache is not None and args.bundle_output_dir is None:
        parser.error("--source-observation-cache requires --bundle-output-dir")
    if args.source_observation_cache is not None and args.max_frames is not None:
        parser.error("--max-frames cannot be used with --source-observation-cache")
    if args.bundle_output_dir is not None:
        artifact_hash = prepare_set01_evidence_bundle(
            args.config,
            data_root=args.data_root,
            model_path=args.model,
            output_dir=args.bundle_output_dir,
            set_id=args.set_id,
            max_frames=args.max_frames,
            source_observation_cache=args.source_observation_cache,
        )
    else:
        artifact_hash = prepare_observation_cache(
            args.config,
            data_root=args.data_root,
            model_path=args.model,
            output_dir=args.output_dir,
            set_id=args.set_id,
            max_frames=args.max_frames,
        )
    print(artifact_hash)
    return 0


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object with string keys")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
