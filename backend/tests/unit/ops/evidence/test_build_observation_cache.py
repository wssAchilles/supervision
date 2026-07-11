from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
from domain.speed.evidence import SpeedExperimentProfile
from ops.evidence.build_observation_cache import main
from ops.evidence.core import load_observation_cache, write_observation_cache
from ops.evidence.replay import replay_observations

METADATA: dict[str, object] = {
    "model_hash": "model-sha256",
    "video_hash": "video-sha256",
    "calibration_config_hash": "calibration-sha256",
    "detector_config": {"model": "yolo11n", "confidence": 0.25},
    "tracker_config": {"tracker": "bytetrack"},
    "frame_range": [0, 10],
    "command": "python -m ops.evidence.build_observation_cache",
}


def _observation(
    *,
    frame_index: int = 1,
    tracker_id: int = 3,
    world_x: float = 1.0,
) -> dict[str, object]:
    return {
        "frame_index": frame_index,
        "timestamp_s": frame_index / 10.0,
        "tracker_id": tracker_id,
        "class_id": 2,
        "class_name": "car",
        "bbox": [world_x, 10.0, world_x + 1.0, 20.0],
        "detection_confidence": 0.9,
        "ground_contact_point": [world_x + 0.5, 20.0],
        "world_point": [world_x, 0.0],
        "calibration_quality": 0.8,
    }


def _cli_args(tmp_path: Path, metadata: object) -> list[str]:
    observations_path = tmp_path / "observations.json"
    metadata_path = tmp_path / "metadata.json"
    observations_path.write_text(json.dumps([_observation()]), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return [
        "--observations",
        str(observations_path),
        "--metadata",
        str(metadata_path),
        "--output-dir",
        str(tmp_path / "cache"),
    ]


def test_cache_sorts_before_hashing_and_round_trips(tmp_path: Path) -> None:
    observations = [
        _observation(frame_index=2, tracker_id=9, world_x=2.0),
        _observation(frame_index=1, tracker_id=7, world_x=1.0),
        _observation(frame_index=1, tracker_id=3, world_x=1.5),
    ]

    first_hash = write_observation_cache(tmp_path / "first", observations, METADATA)
    second_hash = write_observation_cache(
        tmp_path / "second",
        list(reversed(observations)),
        METADATA,
    )
    loaded, loaded_hash = load_observation_cache(tmp_path / "first")

    assert first_hash == second_hash == loaded_hash
    assert [(row["frame_index"], row["tracker_id"]) for row in loaded] == [
        (1, 3),
        (1, 7),
        (2, 9),
    ]


def test_cache_rejects_duplicate_frame_tracker_key(tmp_path: Path) -> None:
    observations = [_observation(), _observation(world_x=2.0)]

    with pytest.raises(ValueError, match="duplicate observation key: frame_index=1, tracker_id=3"):
        write_observation_cache(tmp_path / "cache", observations, METADATA)


@pytest.mark.parametrize("field", ["count", "observation_cache_hash"])
def test_cache_rejects_reserved_metadata_fields(tmp_path: Path, field: str) -> None:
    metadata = {**METADATA, field: "caller-value"}

    with pytest.raises(ValueError, match=f"reserved observation cache metadata field: {field}"):
        write_observation_cache(tmp_path / "cache", [_observation()], metadata)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("frame_index", -1, "frame_index must be a non-negative integer"),
        ("timestamp_s", -0.1, "timestamp_s must be a finite non-negative number"),
        ("timestamp_s", math.nan, "timestamp_s must be a finite non-negative number"),
        ("tracker_id", True, "tracker_id must be a non-negative integer"),
        ("class_id", -1, "class_id must be a non-negative integer"),
        ("class_name", " ", "class_name must be a non-empty string"),
        ("bbox", [0.0, 0.0, 0.0, 1.0], "bbox must have positive area"),
        ("bbox", [0.0, 0.0, 1.0, math.inf], "bbox must contain 4 finite numbers"),
        (
            "detection_confidence",
            1.1,
            "detection_confidence must be within [0, 1]",
        ),
        (
            "calibration_quality",
            -0.1,
            "calibration_quality must be within [0, 1]",
        ),
        (
            "ground_contact_point",
            [1.0],
            "ground_contact_point must contain 2 finite numbers",
        ),
        ("world_point", [1.0, math.nan], "world_point must contain 2 finite numbers"),
    ],
)
def test_cache_rejects_invalid_observation_values(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    observation = _observation()
    observation[field] = value

    with pytest.raises(ValueError, match=re.escape(message)):
        write_observation_cache(tmp_path / "cache", [observation], METADATA)


def test_cache_load_rejects_invalid_observation_values(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    write_observation_cache(cache_dir, [_observation()], METADATA)
    row = json.loads((cache_dir / "observations.jsonl").read_text(encoding="utf-8"))
    row["class_id"] = -1
    (cache_dir / "observations.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="class_id must be a non-negative integer"):
        load_observation_cache(cache_dir)


def test_one_cache_hash_replays_all_profiles(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    observations = [
        _observation(frame_index=index, tracker_id=3, world_x=float(index)) for index in range(11)
    ]
    expected_hash = write_observation_cache(cache_dir, observations, METADATA)
    replay_hashes: set[str] = set()

    for profile_name in ("baseline_regression", "kalman", "adaptive_fusion", "full"):
        loaded, cache_hash = load_observation_cache(cache_dir)
        _, reports = replay_observations(
            loaded,
            profile=SpeedExperimentProfile.named(profile_name),
            clip="clip.mp4",
            camera_id="camera-a",
            measurement_line=("exit", (5.0, -2.0), (5.0, 2.0)),
        )
        replay_hashes.add(cache_hash)
        assert len(reports) == 11

    assert replay_hashes == {expected_hash}


def test_cli_writes_cache_from_pre_speed_observations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "cache"
    exit_code = main(_cli_args(tmp_path, METADATA))

    loaded, cache_hash = load_observation_cache(cache_dir)
    assert exit_code == 0
    assert loaded == [_observation()]
    assert capsys.readouterr().out.strip() == cache_hash


@pytest.mark.parametrize("missing_field", sorted(METADATA))
def test_cli_rejects_missing_required_metadata(tmp_path: Path, missing_field: str) -> None:
    metadata = dict(METADATA)
    metadata.pop(missing_field)

    with pytest.raises(
        ValueError,
        match=f"metadata missing required field: {missing_field}",
    ):
        main(_cli_args(tmp_path, metadata))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model_hash", "", "metadata model_hash must be a non-empty string"),
        ("video_hash", 7, "metadata video_hash must be a non-empty string"),
        (
            "calibration_config_hash",
            " ",
            "metadata calibration_config_hash must be a non-empty string",
        ),
        ("command", [], "metadata command must be a non-empty string"),
        (
            "detector_config",
            {},
            "metadata detector_config must be a non-empty object",
        ),
        (
            "tracker_config",
            "bytetrack",
            "metadata tracker_config must be a non-empty object",
        ),
        (
            "frame_range",
            [10, 1],
            "metadata frame_range must contain two non-negative integers in ascending order",
        ),
        (
            "frame_range",
            [False, 1],
            "metadata frame_range must contain two non-negative integers in ascending order",
        ),
    ],
)
def test_cli_rejects_empty_or_invalid_metadata(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    metadata = dict(METADATA)
    metadata[field] = value

    with pytest.raises(ValueError, match=message):
        main(_cli_args(tmp_path, metadata))
