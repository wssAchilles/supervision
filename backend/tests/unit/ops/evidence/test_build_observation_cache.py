from __future__ import annotations

import json
from pathlib import Path

import pytest
from domain.speed.evidence import SpeedExperimentProfile
from ops.evidence.build_observation_cache import main, observations_from_frame_reports
from ops.evidence.core import load_observation_cache, write_observation_cache
from ops.evidence.replay import replay_observations

OBSERVATION_FIELDS = {
    "frame_index",
    "timestamp_s",
    "tracker_id",
    "class_id",
    "class_name",
    "bbox",
    "detection_confidence",
    "ground_contact_point",
    "world_point",
    "calibration_quality",
}


def _track(tracker_id: int, world_x: float) -> dict[str, object]:
    return {
        "tracker_id": tracker_id,
        "class_id": 2,
        "class_name": "car",
        "xyxy": [world_x - 0.5, 10.0, world_x + 0.5, 20.0],
        "confidence": 0.9,
        "ground_x_m": world_x,
        "ground_y_m": 0.0,
        "speed_geometry_diagnostics": {"fused_foot": [world_x, 20.0]},
        "speed_kmh": 123.0,
        "speed_profile": "full",
    }


def _report(frame_index: int, *tracks: dict[str, object]) -> dict[str, object]:
    return {
        "frame_index": frame_index,
        "timestamp_sec": frame_index / 10.0,
        "calibration_quality": 0.8,
        "active_tracks": list(tracks),
        "experiment_profile": "full",
    }


def test_extracts_only_profile_independent_observations_in_stable_order() -> None:
    reports = [
        _report(2, _track(9, 2.0)),
        _report(1, _track(7, 1.0), _track(3, 1.5)),
    ]

    observations = observations_from_frame_reports(reports)

    assert [(row["frame_index"], row["tracker_id"]) for row in observations] == [
        (1, 3),
        (1, 7),
        (2, 9),
    ]
    assert all(set(row) == OBSERVATION_FIELDS for row in observations)
    assert observations[0] == {
        "frame_index": 1,
        "timestamp_s": 0.1,
        "tracker_id": 3,
        "class_id": 2,
        "class_name": "car",
        "bbox": [1.0, 10.0, 2.0, 20.0],
        "detection_confidence": 0.9,
        "ground_contact_point": [1.5, 20.0],
        "world_point": [1.5, 0.0],
        "calibration_quality": 0.8,
    }


def test_rejects_missing_report_field() -> None:
    report = _report(1, _track(3, 1.0))
    report.pop("timestamp_sec")

    with pytest.raises(ValueError, match="report 0 missing required field: timestamp_sec"):
        observations_from_frame_reports([report])


def test_rejects_missing_track_field() -> None:
    track = _track(3, 1.0)
    track.pop("class_id")

    with pytest.raises(ValueError, match="report 0 track 0 missing required field: class_id"):
        observations_from_frame_reports([_report(1, track)])


def test_rejects_invalid_track_field_type() -> None:
    track = _track(3, 1.0)
    track["tracker_id"] = True

    with pytest.raises(ValueError, match="report 0 track 0 tracker_id must be an integer"):
        observations_from_frame_reports([_report(1, track)])


def test_same_reports_write_same_cache_hash(tmp_path: Path) -> None:
    observations = observations_from_frame_reports([_report(1, _track(3, 1.0))])
    metadata = {"clip": "clip.mp4", "model_hash": "abc"}

    first = write_observation_cache(tmp_path / "first", observations, metadata)
    second = write_observation_cache(tmp_path / "second", observations, metadata)

    assert first == second


def test_cache_round_trip_replays_profile(tmp_path: Path) -> None:
    reports = [_report(index, _track(3, float(index))) for index in range(11)]
    observations = observations_from_frame_reports(reports)
    cache_dir = tmp_path / "cache"
    expected_hash = write_observation_cache(cache_dir, observations, {"clip": "clip.mp4"})

    loaded, loaded_hash = load_observation_cache(cache_dir)
    events, replayed_reports = replay_observations(
        loaded,
        profile=SpeedExperimentProfile.named("baseline_regression"),
        clip="clip.mp4",
        camera_id="camera-a",
        measurement_line=("exit", (5.0, -2.0), (5.0, 2.0)),
    )

    assert loaded == observations
    assert loaded_hash == expected_hash
    assert len(replayed_reports) == 11
    assert len(events) == 1
    assert events[0].predicted_speed_kmh == pytest.approx(36.0)


def test_cli_writes_cache_from_json_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports_path = tmp_path / "reports.json"
    metadata_path = tmp_path / "metadata.json"
    cache_dir = tmp_path / "cache"
    reports_path.write_text(json.dumps([_report(1, _track(3, 1.0))]), encoding="utf-8")
    metadata_path.write_text(json.dumps({"clip": "clip.mp4"}), encoding="utf-8")

    exit_code = main(
        [
            "--frame-reports",
            str(reports_path),
            "--metadata",
            str(metadata_path),
            "--output-dir",
            str(cache_dir),
        ]
    )

    loaded, cache_hash = load_observation_cache(cache_dir)
    assert exit_code == 0
    assert len(loaded) == 1
    assert capsys.readouterr().out.strip() == cache_hash
