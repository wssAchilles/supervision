from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Protocol

import yaml
from domain.calibration.models import CalibrationPoint, HomographyResult
from domain.calibration.service import CalibrationService
from domain.detection.service import DetectionService
from domain.zones.models import ZoneConfig
from infrastructure.cv.supervision_adapter import SupervisionRuntimeAdapter
from infrastructure.cv.video_processor import (
    OpenCVVideoFrameSource,
    SupervisionVideoProcessor,
    VideoFrame,
)

from ops.evidence.core import sha256_file, write_observation_cache
from ops.evidence.fetch_drive_asset import DriveAsset, load_manifest

_UTFPR_VEHICLE_CLASS_IDS = {2, 3, 5, 7}
_UTFPR_FPS = 30.15
_UTFPR_DEVICE = "mps"
_UTFPR_ASSET_MANIFEST = "thesis_datasets.yaml"
_UTFPR_SET01_VIDEO_ASSET = "Set01_video01.h264"
_UTFPR_SET01_TRUTH_ASSET = "Set01_video01.xml"
_UTFPR_SET01_VIDEO_PATH = "utfpr/Set01/Set01_video01.h264"
_UTFPR_SET01_TRUTH_PATH = "utfpr/Set01/Set01_video01.xml"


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
class UTFPRPilotConfig:
    set_id: str
    split: str
    camera_id: str
    fps_override: float
    device: str
    chunk_size: int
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


class EvidenceObservationProcessor(Protocol):
    def process_frames(
        self,
        frames: Iterable[VideoFrame],
        *,
        reset_evidence_geometry_state: bool = True,
    ) -> object:
        ...

    def evidence_observations(self) -> list[dict[str, object]]:
        ...


def load_utfpr_pilot_config(config_path: Path, *, set_id: str) -> UTFPRPilotConfig:
    source = config_path.read_bytes()
    payload = _mapping(
        yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
        "UTFPR config",
    )
    if payload.get("schema_version") != 1 or payload.get("dataset_id") != "utfpr":
        raise ValueError("UTFPR config requires schema_version 1 and dataset_id utfpr")
    protocol = _mapping(payload.get("protocol"), "UTFPR protocol")
    if (
        protocol.get("iframe_role") != "association_anchor_only"
        or protocol.get("truth_speed_definition") != "radar_frame_window_average"
        or protocol.get("measurement_geometry") != "radar_frame_window_no_line"
    ):
        raise ValueError("UTFPR protocol semantics differ from the frozen pilot contract")
    fps_override = float(protocol["fps_override"])
    if fps_override != _UTFPR_FPS:
        raise ValueError("UTFPR fps_override must be 30.15")

    observation = _mapping(payload.get("observation"), "UTFPR observation config")
    chunk_size = int(observation["chunk_size"])
    if chunk_size <= 0:
        raise ValueError("UTFPR observation chunk_size must be positive")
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
    asset_manifest_path = config_path.parent / _UTFPR_ASSET_MANIFEST
    asset_manifest = load_manifest(asset_manifest_path)
    video_asset = asset_manifest.asset("utfpr", str(selected["video_asset"]))
    truth_asset = asset_manifest.asset("utfpr", str(selected["truth_asset"]))
    if video_asset.split != split or truth_asset.split != split:
        raise ValueError(f"UTFPR asset split differs from config for {set_id}")
    if video_asset.role != "main_benchmark_video":
        raise ValueError("UTFPR video asset role must be main_benchmark_video")
    if truth_asset.role != "official_radar_annotation":
        raise ValueError("UTFPR truth asset role must be official_radar_annotation")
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
) -> str:
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"output already exists: {output_dir}")
    config = load_utfpr_pilot_config(config_path, set_id=set_id)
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
            "pilot_only": True,
            "calibration_source": "utfpr_pixel_proxy",
            "calibration_mode": "utfpr_pixel_proxy",
            "metric_speed_admitted": False,
            "metric_units": "pixel_proxy_not_meters",
        },
    )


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
    parser = argparse.ArgumentParser(description="Prepare the UTFPR Set01 pilot cache")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--set-id", choices=("Set01",), default="Set01")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args(argv)
    cache_hash = prepare_observation_cache(
        args.config,
        data_root=args.data_root,
        model_path=args.model,
        output_dir=args.output_dir,
        set_id=args.set_id,
        max_frames=args.max_frames,
    )
    print(cache_hash)
    return 0


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object with string keys")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
