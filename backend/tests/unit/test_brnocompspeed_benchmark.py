from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import pytest
import yaml
from infrastructure.benchmarks.brnocompspeed import (
    BenchmarkCamera,
    BrnoCompSpeedAdapter,
    validate_location_splits,
)
from ops.evidence.prepare_brno import cleanup_verified_sources, prepare_dataset


def test_adapter_reads_official_python2_ground_truth_shape(tmp_path: Path) -> None:
    gt_path = tmp_path / "gt_data.pkl"
    with gt_path.open("wb") as handle:
        pickle.dump(
            {
                "fps": 50.0,
                "measurementLines": [[1, 0, -10], [1, 0, -20]],
                "laneDivLines": [],
                "cars": [
                    {
                        "carId": 11,
                        "speed": 72.5,
                        "laneIndex": {2},
                        "valid": True,
                        "intersections": [
                            {"videoTime": 12.0},
                            {"videoTime": 12.5},
                        ],
                    },
                    {
                        "carId": 12,
                        "speed": 40.0,
                        "laneIndex": {1},
                        "valid": False,
                        "intersections": [{"videoTime": 13.0}],
                    },
                ],
            },
            handle,
        )

    adapter = BrnoCompSpeedAdapter()
    events = adapter.load_ground_truth(
        gt_path,
        session_id="session1",
        camera_id="left",
        clip="session1_left.mp4",
        start_s=10.0,
        end_s=16.0,
    )

    assert len(events) == 1
    assert events[0].measurement_id == "session1:left:11"
    assert events[0].timestamp_s == 12.5
    assert events[0].frame_index == 625
    assert events[0].lane_id == "2"
    assert events[0].gt_speed_kmh == 72.5
    assert adapter.load_exit_measurement_line(gt_path) == ((10.0, 0.0), (10.0, 1080.0))


def test_location_split_validation_rejects_leakage() -> None:
    cameras = [
        BenchmarkCamera("session1", "left", "dev", Path("a.mp4"), Path("a.pkl")),
        BenchmarkCamera("session1", "right", "test", Path("b.mp4"), Path("b.pkl")),
    ]

    with pytest.raises(ValueError, match="location leakage"):
        validate_location_splits(cameras)


def test_prepare_dataset_checks_files_and_writes_truth_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_root = tmp_path / "dataset"
    camera_root = dataset_root / "session1_left"
    camera_root.mkdir(parents=True)
    video = camera_root / "video.avi"
    video.write_bytes(b"fixture-video")
    ground_truth = camera_root / "gt_data.pkl"
    with ground_truth.open("wb") as handle:
        pickle.dump(
            {
                "fps": 50.0,
                "measurementLines": [[1, 0, -10]],
                "laneDivLines": [],
                "cars": [
                    {
                        "carId": 1,
                        "speed": 50.0,
                        "laneIndex": {1},
                        "valid": True,
                        "intersections": [{"videoTime": 1.0}],
                    }
                ],
            },
            handle,
        )
    config = {
        "cameras": [
            {
                "location_id": "session1",
                "camera_id": "left",
                "split": "dev",
                "video": "session1_left/video.avi",
                "ground_truth": "session1_left/gt_data.pkl",
                "video_sha1": hashlib.sha1(video.read_bytes()).hexdigest(),
                "ground_truth_sha1": hashlib.sha1(ground_truth.read_bytes()).hexdigest(),
                "start_s": 0,
                "end_s": 6,
            }
        ]
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: (_ for _ in ()).throw(AssertionError("checksum must stream")),
    )

    manifest = prepare_dataset(
        config_path,
        dataset_root=dataset_root,
        output_root=tmp_path / "prepared",
        extract_video=False,
    )

    assert manifest["camera_count"] == 1
    assert manifest["truth_event_count"] == 1
    assert manifest["files"]["session1_left"]["measurement_line_pixels"] == (
        (10.0, 0.0),
        (10.0, 1080.0),
    )
    assert (tmp_path / "prepared" / "truth_events.csv").exists()
    assert (tmp_path / "prepared" / "dataset_manifest.json").exists()


def test_cleanup_removes_only_sources_with_verified_prepared_clips(tmp_path: Path) -> None:
    source = tmp_path / "video.avi"
    clip = tmp_path / "clip.mp4"
    source.write_bytes(b"source")
    clip.write_bytes(b"prepared")
    manifest = {
        "files": {
            "camera": {
                "source_video": str(source),
                "source_video_sha256": hashlib.sha256(b"source").hexdigest(),
                "prepared_clip": str(clip),
                "prepared_clip_sha256": hashlib.sha256(b"prepared").hexdigest(),
            }
        }
    }
    manifest_path = tmp_path / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    deleted = cleanup_verified_sources(manifest_path)

    assert deleted == [source]
    assert not source.exists()
    assert clip.exists()
