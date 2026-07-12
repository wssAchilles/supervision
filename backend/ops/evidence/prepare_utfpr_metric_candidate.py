from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import cast

from domain.speed.evidence import SpeedGroundTruthEvent
from infrastructure.benchmarks.utfpr import UTFPRSpeedAdapter
from infrastructure.benchmarks.utfpr_geometry import load_utfpr_geometry
from infrastructure.benchmarks.utfpr_metric_candidate import (
    METRIC_CANDIDATE_OFFICIAL_SPEED_REFERENCE,
    METRIC_CANDIDATE_SCHEMA_VERSION,
    METRIC_CANDIDATE_SPEED_CORRECTION_APPLICATION,
    load_utfpr_metric_candidate_parameters,
    project_metric_candidate_observations,
)
from infrastructure.cv.video_processor import OpenCVVideoFrameSource, VideoFrame

from ops.evidence.core import canonical_hash, sha256_file, write_observation_cache
from ops.evidence.fetch_drive_asset import DriveAsset, load_manifest
from ops.evidence.prepare_utfpr import (
    UTFPRDatasetSetConfig,
    build_utfpr_pilot_processor,
    collect_evidence_observations,
    load_utfpr_dataset_sets,
    load_utfpr_pilot_config,
)
from ops.evidence.publish import rename_directory_noreplace

_GEOMETRY_DATASET_ID = "utfpr_official_set03_geometry"
_OFFICIAL_TAIL_MEASUREMENT_ID = "Set03:Set03_video01.h264:000460"
_ASSET_MANIFEST_NAME = "thesis_datasets.yaml"
_GEOMETRY_ASSETS = {
    "Set03_lanes.xml": (
        "utfpr/Set03/lanes.xml",
        "official_lane_geometry",
    ),
    "Set03_matrix.txt": (
        "utfpr/Set03/matrix.txt",
        "official_ipm_matrix",
    ),
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build UTFPR Set03 metric candidate cache")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lanes", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args(argv)
    cache_hash = prepare_set03_metric_candidate_cache(
        args.config,
        parameters_path=args.parameters,
        data_root=args.data_root,
        model_path=args.model,
        lanes_path=args.lanes,
        matrix_path=args.matrix,
        output_dir=args.output_dir,
        max_frames=args.max_frames,
    )
    print(cache_hash)
    return 0


def prepare_set03_metric_candidate_cache(
    config_path: Path,
    *,
    parameters_path: Path,
    data_root: Path,
    model_path: Path,
    lanes_path: Path,
    matrix_path: Path,
    output_dir: Path,
    max_frames: int | None = None,
) -> str:
    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"output already exists: {output_dir}")
    with tempfile.TemporaryDirectory(prefix="set03-metric-candidate-") as temporary:
        return _prepare_set03_metric_candidate_cache(
            config_path,
            parameters_path=parameters_path,
            data_root=data_root,
            model_path=model_path,
            lanes_path=lanes_path,
            matrix_path=matrix_path,
            output_dir=output_dir,
            snapshot_root=Path(temporary),
            max_frames=max_frames,
        )


def _prepare_set03_metric_candidate_cache(
    config_path: Path,
    *,
    parameters_path: Path,
    data_root: Path,
    model_path: Path,
    lanes_path: Path,
    matrix_path: Path,
    output_dir: Path,
    snapshot_root: Path,
    max_frames: int | None,
) -> str:
    manifest_path = config_path.parent / _ASSET_MANIFEST_NAME
    config_hash = _regular_file_hash(config_path, "UTFPR config")
    asset_manifest_hash = _regular_file_hash(manifest_path, "thesis dataset manifest")
    snapshot_config_dir = snapshot_root / "config"
    snapshot_config_path = _snapshot_file(
        config_path,
        snapshot_config_dir / config_path.name,
        config_hash,
        "UTFPR config",
    )
    snapshot_manifest_path = _snapshot_file(
        manifest_path,
        snapshot_config_dir / manifest_path.name,
        asset_manifest_hash,
        "thesis dataset manifest",
    )
    runtime = load_utfpr_pilot_config(snapshot_config_path, set_id="Set01")
    if runtime.source_hash != config_hash:
        raise ValueError("UTFPR config snapshot changed while loading")
    if runtime.asset_manifest_path != snapshot_manifest_path:
        raise ValueError("UTFPR config did not resolve the snapshotted thesis dataset manifest")
    set03 = _set03_config(load_utfpr_dataset_sets(snapshot_config_path))
    if model_path.name != runtime.model_name:
        raise ValueError(f"model file name must be {runtime.model_name}")
    video_path = data_root / set03.video_asset.local_path
    truth_path = data_root / set03.truth_asset.local_path
    video_hash = _verify_asset(video_path, set03.video_asset, "Set03 video")
    truth_hash = _verify_asset(truth_path, set03.truth_asset, "Set03 truth")
    model_hash = _regular_file_hash(model_path, "model")
    lanes_hash, matrix_hash = _load_set03_geometry_assets(
        snapshot_manifest_path,
        data_root=data_root,
        lanes_path=lanes_path,
        matrix_path=matrix_path,
    )
    parameters_hash = _regular_file_hash(parameters_path, "candidate parameters")
    snapshot_data_root = snapshot_root / "data"
    snapshot_video_path = _snapshot_file(
        video_path,
        snapshot_data_root / set03.video_asset.local_path,
        video_hash,
        "Set03 video",
    )
    snapshot_truth_path = _snapshot_file(
        truth_path,
        snapshot_data_root / set03.truth_asset.local_path,
        truth_hash,
        "Set03 truth",
    )
    snapshot_lanes_path = _snapshot_file(
        lanes_path,
        snapshot_data_root / _GEOMETRY_ASSETS["Set03_lanes.xml"][0],
        lanes_hash,
        "Set03_lanes.xml",
    )
    snapshot_matrix_path = _snapshot_file(
        matrix_path,
        snapshot_data_root / _GEOMETRY_ASSETS["Set03_matrix.txt"][0],
        matrix_hash,
        "Set03_matrix.txt",
    )
    snapshot_model_path = _snapshot_file(
        model_path,
        snapshot_root / "model" / model_path.name,
        model_hash,
        "model",
    )
    snapshot_parameters_path = _snapshot_file(
        parameters_path,
        snapshot_root / "parameters" / parameters_path.name,
        parameters_hash,
        "candidate parameters",
    )
    if _verify_asset(snapshot_video_path, set03.video_asset, "Set03 video snapshot") != video_hash:
        raise ValueError("Set03 video snapshot differs from the verified source")
    if _verify_asset(snapshot_truth_path, set03.truth_asset, "Set03 truth snapshot") != truth_hash:
        raise ValueError("Set03 truth snapshot differs from the verified source")
    if _load_set03_geometry_assets(
        snapshot_manifest_path,
        data_root=snapshot_data_root,
        lanes_path=snapshot_lanes_path,
        matrix_path=snapshot_matrix_path,
    ) != (lanes_hash, matrix_hash):
        raise ValueError("UTFPR Set03 geometry snapshot differs from the verified source")
    parameters = load_utfpr_metric_candidate_parameters(snapshot_parameters_path)
    if parameters.source_sha256 != parameters_hash:
        raise ValueError("candidate parameters snapshot changed while loading")
    geometry = load_utfpr_geometry(snapshot_lanes_path, snapshot_matrix_path)
    truth_events = UTFPRSpeedAdapter().load_ground_truth(
        snapshot_truth_path,
        set_id=set03.set_id,
        clip=snapshot_video_path.name,
    )
    if not truth_events:
        raise ValueError("UTFPR Set03 has no eligible truth windows")
    processor = build_utfpr_pilot_processor(
        snapshot_video_path,
        model_path=snapshot_model_path,
        device=runtime.device,
        fps_override=runtime.fps_override,
        confidence_threshold=runtime.confidence_threshold,
    )
    frame_source = OpenCVVideoFrameSource(
        str(snapshot_video_path),
        max_frames=max_frames,
        fps_override=runtime.fps_override,
    )
    first_frame_index: int | None = None
    last_frame_index: int | None = None
    decoded_frame_count = 0

    def frames_with_range() -> Iterable[VideoFrame]:
        nonlocal first_frame_index, last_frame_index, decoded_frame_count
        for frame in frame_source.frames():
            if first_frame_index is None:
                first_frame_index = frame.frame_index
            last_frame_index = frame.frame_index
            decoded_frame_count += 1
            yield frame

    source_observations = collect_evidence_observations(
        processor,
        frames_with_range(),
        chunk_size=runtime.chunk_size,
    )
    if first_frame_index is None or last_frame_index is None or decoded_frame_count == 0:
        raise ValueError("UTFPR Set03 video produced no decoded frames")
    if first_frame_index != 1:
        raise ValueError("UTFPR Set03 sequential decode must start at frame 1")
    coverage_metadata = _coverage_metadata(
        max_frames=max_frames,
        last_frame_index=last_frame_index,
        decoded_frame_count=decoded_frame_count,
        expected_decoded_frames=parameters.expected_decoded_frames,
        truth_events=truth_events,
    )
    if not source_observations:
        raise ValueError("UTFPR Set03 video produced no observations")
    projection = project_metric_candidate_observations(
        source_observations,
        geometry,
        parameters,
    )
    if not projection.observations:
        raise ValueError("UTFPR Set03 candidate projection produced no lane observations")
    if _verify_asset(video_path, set03.video_asset, "Set03 video") != video_hash:
        raise ValueError("UTFPR Set03 video changed during preparation")
    if _verify_asset(truth_path, set03.truth_asset, "Set03 truth") != truth_hash:
        raise ValueError("UTFPR Set03 truth changed during preparation")
    if _load_set03_geometry_assets(
        snapshot_manifest_path,
        data_root=data_root,
        lanes_path=lanes_path,
        matrix_path=matrix_path,
    ) != (lanes_hash, matrix_hash):
        raise ValueError("UTFPR Set03 geometry changed during preparation")
    for path, expected, label in (
        (model_path, model_hash, "model"),
        (config_path, config_hash, "UTFPR config"),
        (parameters_path, parameters_hash, "candidate parameters"),
        (manifest_path, asset_manifest_hash, "thesis dataset manifest"),
    ):
        if _regular_file_hash(path, label) != expected:
            raise ValueError(f"{label} changed during preparation")

    observation_frame_indices = [cast(int, row["frame_index"]) for row in source_observations]
    metadata = {
        "dataset_id": "utfpr",
        "clip": video_path.name,
        "set_id": set03.set_id,
        "split": set03.split,
        "camera_id": set03.camera_id,
        "model_hash": model_hash,
        "video_hash": video_hash,
        "truth_hash": truth_hash,
        "lanes_sha256": lanes_hash,
        "matrix_sha256": matrix_hash,
        "candidate_parameters_sha256": parameters_hash,
        "utfpr_config_sha256": config_hash,
        "asset_manifest_sha256": asset_manifest_hash,
        "calibration_config_hash": canonical_hash(
            {
                "utfpr_config_sha256": config_hash,
                "asset_manifest_sha256": asset_manifest_hash,
                "candidate_parameters_sha256": parameters_hash,
                "lanes_sha256": lanes_hash,
                "matrix_sha256": matrix_hash,
            }
        ),
        "detector_config": {
            "model_name": runtime.model_name,
            "device": runtime.device,
            "confidence_threshold": runtime.confidence_threshold,
            "allowed_class_ids": list(runtime.allowed_class_ids),
        },
        "tracker_config": {"type": "ByteTrack", "frame_rate": runtime.fps_override},
        "frame_range": [first_frame_index, last_frame_index],
        "decoded_frame_count": decoded_frame_count,
        "observation_frame_range": [
            min(observation_frame_indices),
            max(observation_frame_indices),
        ],
        **coverage_metadata,
        "command": "python -m ops.evidence.prepare_utfpr_metric_candidate",
        "calibration_source": parameters.calibration_source,
        "calibration_mode": parameters.calibration_source,
        "pilot_only": False,
        "calibration_trusted": parameters.calibration_trusted,
        "metric_speed_admitted": parameters.metric_speed_admitted,
        "metric_units": "meters_candidate_untrusted",
        "candidate_only": True,
        "candidate_schema_version": METRIC_CANDIDATE_SCHEMA_VERSION,
        "lane_speed_corrections": dict(parameters.lane_speed_corrections),
        "speed_correction_application": METRIC_CANDIDATE_SPEED_CORRECTION_APPLICATION,
        "official_speed_reference": dict(METRIC_CANDIDATE_OFFICIAL_SPEED_REFERENCE),
        "projection_counts": {
            "ambiguous_lane": projection.ambiguous_lane_count,
            "outside_lane": projection.outside_lane_count,
            "projected": projection.projected_count,
            "total": projection.total_count,
        },
    }
    return _publish_cache(output_dir, list(projection.observations), metadata)


def _set03_config(
    configs: Sequence[UTFPRDatasetSetConfig],
) -> UTFPRDatasetSetConfig:
    selected = [config for config in configs if config.set_id == "Set03"]
    if len(selected) != 1:
        raise ValueError("UTFPR config must contain exactly one Set03 entry")
    config = selected[0]
    if config.split != "validation" or config.camera_id != "utfpr_set03":
        raise ValueError("UTFPR Set03 must remain the utfpr_set03 validation camera")
    return config


def _load_set03_geometry_assets(
    manifest_path: Path,
    *,
    data_root: Path,
    lanes_path: Path,
    matrix_path: Path,
) -> tuple[str, str]:
    manifest = load_manifest(manifest_path)
    hashes: list[str] = []
    for asset_id, path in (
        ("Set03_lanes.xml", lanes_path),
        ("Set03_matrix.txt", matrix_path),
    ):
        asset = manifest.asset(_GEOMETRY_DATASET_ID, asset_id)
        expected_local_path, expected_role = _GEOMETRY_ASSETS[asset_id]
        if asset.local_path != expected_local_path:
            raise ValueError(f"{asset_id} local path must be {expected_local_path}")
        if asset.role != expected_role:
            raise ValueError(f"{asset_id} role must be {expected_role}")
        if asset.split != "validation":
            raise ValueError(f"{asset_id} split must be validation")
        if not isinstance(asset.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", asset.sha256) is None:
            raise ValueError(f"{asset_id} requires a lowercase 64-character SHA256")
        expected_path = data_root / expected_local_path
        if path.resolve(strict=False) != expected_path.resolve(strict=False):
            raise ValueError(f"{asset_id} path differs from the frozen manifest")
        hashes.append(_verify_asset(path, asset, asset_id))
    return hashes[0], hashes[1]


def _coverage_metadata(
    *,
    max_frames: int | None,
    last_frame_index: int,
    decoded_frame_count: int,
    expected_decoded_frames: int,
    truth_events: Sequence[SpeedGroundTruthEvent],
) -> dict[str, object]:
    anchors: list[int] = []
    frame_ends: list[int] = []
    uncovered_measurements: list[str] = []
    for event in truth_events:
        frame_index = event.frame_index
        frame_end = event.frame_end
        measurement_id = event.measurement_id
        if (
            isinstance(frame_index, bool)
            or not isinstance(frame_index, int)
            or isinstance(frame_end, bool)
            or not isinstance(frame_end, int)
            or not isinstance(measurement_id, str)
            or not measurement_id
        ):
            raise ValueError("UTFPR Set03 truth coverage fields are invalid")
        anchors.append(frame_index)
        frame_ends.append(frame_end)
        if frame_end > last_frame_index:
            uncovered_measurements.append(measurement_id)
    if not anchors:
        raise ValueError("UTFPR Set03 has no eligible truth windows")
    max_truth_anchor_frame = max(anchors)
    if max_frames is None and last_frame_index < max_truth_anchor_frame:
        raise ValueError("video ended before the final eligible truth anchor")
    if decoded_frame_count != last_frame_index:
        raise ValueError("decoded frame count must equal the final sequential frame index")
    if max_frames is None and (
        last_frame_index != expected_decoded_frames
        or decoded_frame_count != expected_decoded_frames
    ):
        raise ValueError(f"video did not reach expected EOF frame {expected_decoded_frames}")
    uncovered_measurements.sort()
    if max_frames is None and (
        max_truth_anchor_frame != 24294
        or max(frame_ends) != 24334
        or uncovered_measurements != [_OFFICIAL_TAIL_MEASUREMENT_ID]
    ):
        raise ValueError("UTFPR Set03 official tail semantics differ from the validation bundle")
    return {
        "full_video_coverage": max_frames is None,
        "expected_decoded_frame_count": expected_decoded_frames,
        "max_truth_anchor_frame": max_truth_anchor_frame,
        "max_truth_frame_end": max(frame_ends),
        "truth_window_coverage_complete": not uncovered_measurements,
        "uncovered_truth_window_count": len(uncovered_measurements),
        "uncovered_truth_window_ids_hash": canonical_hash(
            {"measurement_ids": uncovered_measurements}
        ),
    }


def _verify_asset(path: Path, asset: DriveAsset, label: str) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file: {path}")
    if path.stat().st_size != asset.size_bytes:
        raise ValueError(f"{label} size mismatch")
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            md5.update(chunk)
            sha256.update(chunk)
    if md5.hexdigest() != asset.drive_md5:
        raise ValueError(f"{label} Drive MD5 mismatch")
    digest = sha256.hexdigest()
    if asset.sha256 is not None and digest != asset.sha256:
        raise ValueError(f"{label} SHA256 mismatch")
    return digest


def _regular_file_hash(path: Path, label: str) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file: {path}")
    return sha256_file(path)


def _snapshot_file(source: Path, destination: Path, expected_hash: str, label: str) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if _regular_file_hash(destination, f"{label} snapshot") != expected_hash:
        raise ValueError(f"{label} changed while creating the verified snapshot")
    return destination


def _publish_cache(
    output_dir: Path,
    observations: list[dict[str, object]],
    metadata: dict[str, object],
) -> str:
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
        rename_directory_noreplace(temporary, output_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return cache_hash


if __name__ == "__main__":
    raise SystemExit(main())
