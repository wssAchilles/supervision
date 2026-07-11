from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml
from infrastructure.benchmarks.brnocompspeed import (
    BenchmarkCamera,
    BrnoCompSpeedAdapter,
    validate_location_splits,
)

from ops.evidence.core import sha256_file, write_truth_events_csv


def prepare_dataset(
    config_path: Path,
    *,
    dataset_root: Path,
    output_root: Path,
    split: str | None = None,
    extract_video: bool = True,
) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("cameras"), list):
        raise ValueError("benchmark config requires a cameras list")
    cameras = [_camera_from_config(item, dataset_root) for item in config["cameras"]]
    validate_location_splits(cameras)
    selected = [camera for camera in cameras if split is None or camera.split == split]
    if not selected:
        raise ValueError(f"no cameras selected for split: {split}")

    adapter = BrnoCompSpeedAdapter()
    events = []
    files: dict[str, dict[str, Any]] = {}
    prepared_size_bytes = 0
    storage_budget_gb = float(config.get("storage_budget_gb", 50.0))
    clips_dir = output_root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    by_key = {
        (str(item["location_id"]), str(item["camera_id"])): item for item in config["cameras"]
    }
    for camera in selected:
        raw = by_key[(camera.location_id, camera.camera_id)]
        _verify_sha1(camera.video_path, raw.get("video_sha1"))
        _verify_sha1(camera.ground_truth_path, raw.get("ground_truth_sha1"))
        clip_name = (
            f"{camera.location_id}_{camera.camera_id}_{int(camera.start_s)}_{int(camera.end_s)}.mp4"
        )
        clip_path = clips_dir / clip_name
        if extract_video:
            _extract_clip(camera.video_path, clip_path, camera.start_s, camera.end_s)
        else:
            clip_path = camera.video_path
        if extract_video:
            prepared_size_bytes += clip_path.stat().st_size
            if prepared_size_bytes > storage_budget_gb * 1024**3:
                raise ValueError(f"prepared clips exceed {storage_budget_gb:g} GB storage budget")
        events.extend(
            adapter.load_ground_truth(
                camera.ground_truth_path,
                session_id=camera.location_id,
                camera_id=camera.camera_id,
                clip=clip_name,
                start_s=camera.start_s,
                end_s=camera.end_s,
            )
        )
        files[f"{camera.location_id}_{camera.camera_id}"] = {
            "split": camera.split,
            "source_video": str(camera.video_path),
            "source_video_sha256": sha256_file(camera.video_path),
            "ground_truth": str(camera.ground_truth_path),
            "ground_truth_sha256": sha256_file(camera.ground_truth_path),
            "measurement_line_pixels": adapter.load_exit_measurement_line(camera.ground_truth_path),
            "prepared_clip": str(clip_path),
            "prepared_clip_sha256": sha256_file(clip_path),
        }
    output_root.mkdir(parents=True, exist_ok=True)
    write_truth_events_csv(output_root / "truth_events.csv", events)
    manifest = {
        "dataset_id": "brnocompspeed",
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "split": split or "all",
        "camera_count": len(selected),
        "truth_event_count": len(events),
        "prepared_size_bytes": prepared_size_bytes,
        "storage_budget_gb": storage_budget_gb,
        "files": files,
        "cameras": [asdict(camera) for camera in selected],
    }
    (output_root / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _camera_from_config(raw: dict[str, Any], dataset_root: Path) -> BenchmarkCamera:
    return BenchmarkCamera(
        location_id=str(raw["location_id"]),
        camera_id=str(raw["camera_id"]),
        split=str(raw["split"]),
        video_path=dataset_root / str(raw["video"]),
        ground_truth_path=dataset_root / str(raw["ground_truth"]),
        start_s=float(raw.get("start_s", 0.0)),
        end_s=float(raw.get("end_s", 360.0)),
    )


def _verify_sha1(path: Path, expected: Any) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if not expected:
        raise ValueError(f"missing official SHA1 for {path}")
    hasher = hashlib.sha1()  # noqa: S324 - official dataset publishes SHA1 values
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if digest != str(expected):
        raise ValueError(f"official SHA1 mismatch for {path}")


def _extract_clip(source: Path, target: Path, start_s: float, end_s: float) -> None:
    if target.exists():
        return
    if end_s <= start_s:
        raise ValueError("clip end_s must be greater than start_s")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            str(start_s),
            "-i",
            str(source),
            "-t",
            str(end_s - start_s),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            str(target),
        ],
        check=True,
    )


def cleanup_verified_sources(manifest_path: Path) -> list[Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("dataset manifest has no files")
    sources: list[Path] = []
    for item in files.values():
        if not isinstance(item, dict):
            raise ValueError("invalid dataset manifest file entry")
        source = Path(str(item["source_video"]))
        clip = Path(str(item["prepared_clip"]))
        if source.resolve() == clip.resolve():
            raise ValueError("cleanup requires a separately extracted clip")
        if not source.is_file() or sha256_file(source) != item.get("source_video_sha256"):
            raise ValueError(f"source verification failed: {source}")
        if not clip.is_file() or sha256_file(clip) != item.get("prepared_clip_sha256"):
            raise ValueError(f"prepared clip verification failed: {clip}")
        sources.append(source)
    for source in sources:
        source.unlink()
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a checked BrnoCompSpeed evidence subset")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--split", choices=("dev", "validation", "test"))
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="validate metadata without extracting",
    )
    parser.add_argument("--cleanup-manifest", type=Path)
    args = parser.parse_args()
    if args.cleanup_manifest is not None:
        for deleted in cleanup_verified_sources(args.cleanup_manifest):
            print(deleted)
        return
    if args.config is None or args.output_root is None:
        parser.error("preparation requires --config and --output-root")
    dataset_root = args.dataset_root or (
        Path(value) if (value := os.getenv("SUPERVISION_BENCHMARK_ROOT")) else None
    )
    if dataset_root is None:
        parser.error("set --dataset-root or SUPERVISION_BENCHMARK_ROOT")
    manifest = prepare_dataset(
        args.config,
        dataset_root=dataset_root,
        output_root=args.output_root,
        split=args.split,
        extract_video=not args.no_video,
    )
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
