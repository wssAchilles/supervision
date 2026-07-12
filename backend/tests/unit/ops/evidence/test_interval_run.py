from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from ops.evidence import run_speed_benchmark
from ops.evidence.core import (
    canonical_hash,
    sha256_file,
    verify_run,
    write_ground_truth_associations_csv,
    write_observation_cache,
    write_truth_events_csv,
)


def test_interval_runner_consumes_frozen_association_without_crossing_time(
    tmp_path: Path,
) -> None:
    truth_path, association_path, cache_dir = _interval_inputs(tmp_path)
    output_root = tmp_path / "outputs"

    run_dir = run_speed_benchmark._run(
        [
            "--truth-events",
            str(truth_path),
            "--observation-cache",
            str(cache_dir),
            "--association-file",
            str(association_path),
            "--profile",
            "baseline_regression",
            "--output-root",
            str(output_root),
        ]
    )

    with (run_dir / "match_results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["status"] == "matched"
    assert float(rows[0]["predicted_speed_kmh"]) == pytest.approx(36.0)
    assert rows[0]["truth_crossing_time_s"] == ""
    assert rows[0]["predicted_crossing_time_s"] == ""
    assert rows[0]["time_delta_s"] == ""
    assert not (run_dir / "matching_sensitivity.json").exists()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["association_hash"] == sha256_file(association_path)
    cache_manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    assert manifest["observation_cache_hash"] == cache_manifest["observation_cache_hash"]
    expected_configuration = {
        "profile": "baseline_regression",
        "max_time_diff_s": None,
        "ambiguity_margin_s": None,
        "input_mode": "interval_association",
        "clip": None,
        "camera_id": None,
        "line_id": None,
        "measurement_line": None,
        "random_seed": 0,
        "interval_aggregation": {
            "window": "inclusive_frame_start_frame_end",
            "validity": "physics_valid",
            "per_frame_statistic": "median_speed_kmh",
            "window_statistic": "median_of_frame_medians",
            "tracklet_scope": "tracklet_parent_connected_component",
        },
    }
    assert manifest["configuration"] == expected_configuration
    assert manifest["configuration_hash"] == canonical_hash(expected_configuration)
    assert verify_run(run_dir) == []


def test_interval_runner_rejects_wrong_association_coverage_before_output(
    tmp_path: Path,
) -> None:
    truth_path, association_path, cache_dir = _interval_inputs(
        tmp_path,
        association_measurement_id="extra-truth",
    )
    output_root = tmp_path / "outputs"

    with pytest.raises(ValueError, match="association coverage"):
        run_speed_benchmark._run(
            [
                "--truth-events",
                str(truth_path),
                "--observation-cache",
                str(cache_dir),
                "--association-file",
                str(association_path),
                "--profile",
                "baseline_regression",
                "--output-root",
                str(output_root),
            ]
        )

    assert not output_root.exists()


def _interval_inputs(
    tmp_path: Path,
    *,
    association_measurement_id: str = "truth-interval",
) -> tuple[Path, Path, Path]:
    truth = SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="set01.mp4",
        camera_id="utfpr_set01",
        measurement_id="truth-interval",
        measurement_line="radar_window",
        frame_index=5,
        frame_start=0,
        frame_end=10,
        anchor_bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        class_name="vehicle",
        lane_id="1",
        gt_speed_kmh=36.0,
        source="utfpr_official_radar",
        eligible_group="Set01",
    )
    truth_path = tmp_path / "truth.csv"
    write_truth_events_csv(truth_path, [truth])
    association_path = tmp_path / "associations.csv"
    write_ground_truth_associations_csv(
        association_path,
        [
            GroundTruthAssociation(
                dataset_id="utfpr",
                clip="set01.mp4",
                camera_id="utfpr_set01",
                measurement_id=association_measurement_id,
                status=AssociationStatus.ASSOCIATED,
                tracker_id=7,
                spatial_compatible=True,
                temporal_overlap_frames=11,
            )
        ],
    )
    cache_dir = tmp_path / "cache"
    observations = [
        {
            "frame_index": frame_index,
            "timestamp_s": frame_index / 10.0,
            "tracker_id": 7,
            "class_id": 2,
            "class_name": "car",
            "bbox": [frame_index - 0.5, -1.0, frame_index + 0.5, 0.0],
            "detection_confidence": 0.9,
            "ground_contact_point": [float(frame_index), 0.0],
            "world_point": [float(frame_index), 0.0],
            "calibration_quality": 0.9,
        }
        for frame_index in range(11)
    ]
    write_observation_cache(
        cache_dir,
        observations,
        {"dataset_id": "utfpr", "clip": "set01.mp4", "camera_id": "utfpr_set01"},
    )
    return truth_path, association_path, cache_dir
