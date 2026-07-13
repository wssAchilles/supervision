from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from domain.speed.interval_estimation import IntervalSpeedMethod
from infrastructure.benchmarks.utfpr_geometry import UTFPRLaneGeometry
from ops.evidence.core import (
    association_artifact_hash,
    sha256_file,
    write_ground_truth_associations_csv,
    write_observation_cache,
    write_truth_events_csv,
)
from ops.evidence.utfpr.trial_core import (
    UTFPRBaseTrialConfig,
    UTFPRGroundContactMode,
    UTFPRSet01TrialInputs,
    UTFPRSet01TrialSourceSpec,
    build_set01_base_trial,
    load_base_trial_artifact,
    load_set01_trial_inputs,
    write_base_trial_artifact,
)


def test_base_trial_is_truth_blind_and_preserves_all_eligible_measurements() -> None:
    inputs = _inputs()
    config = UTFPRBaseTrialConfig(
        contact_point_mode=UTFPRGroundContactMode.BBOX_BOTTOM,
        method=IntervalSpeedMethod.OLS,
        max_frame_gap=15,
    )

    original = build_set01_base_trial(inputs, config)
    changed_truth = tuple(
        replace(truth, gt_speed_kmh=truth.gt_speed_kmh + 100.0) for truth in inputs.truths
    )
    changed = build_set01_base_trial(replace(inputs, truths=changed_truth), config)

    assert original.records == changed.records
    assert original.records_hash == changed.records_hash
    assert [record.measurement_id for record in original.records] == [
        "Set01:clip:000001",
        "Set01:clip:000002",
    ]

    associated, unmatched = original.records
    assert associated.tracker_id == 7
    assert associated.observed_lane_id == "1"
    assert associated.predicted_speed_kmh == pytest.approx(3.6)
    assert associated.frame_coverage == 1.0
    assert associated.maximum_frame_gap == 0
    assert associated.estimation_exclusion_reason is None

    assert unmatched.association_status is AssociationStatus.UNMATCHED
    assert unmatched.tracker_id is None
    assert unmatched.predicted_speed_kmh is None
    assert unmatched.association_exclusion_reason == "no_spatial_match"


def test_base_trial_config_is_the_frozen_gt_blind_stage_one_search_space() -> None:
    config = UTFPRBaseTrialConfig(
        contact_point_mode=UTFPRGroundContactMode.CACHED,
        method=IntervalSpeedMethod.HUBER,
        max_frame_gap=20,
    )

    assert config.scalar_config == {
        "contact_point_mode": "cached",
        "max_frame_gap": 20,
        "method": "huber",
    }
    assert config.estimation_config().lane_speed_scales == ()

    with pytest.raises(ValueError, match="max_frame_gap"):
        UTFPRBaseTrialConfig(
            contact_point_mode=UTFPRGroundContactMode.CACHED,
            method=IntervalSpeedMethod.OLS,
            max_frame_gap=10,
        )


def test_base_trial_artifact_is_deterministic_verified_and_write_once(
    tmp_path: Path,
) -> None:
    build = build_set01_base_trial(
        _inputs(),
        UTFPRBaseTrialConfig(
            contact_point_mode=UTFPRGroundContactMode.BBOX_BOTTOM,
            method=IntervalSpeedMethod.OLS,
            max_frame_gap=15,
        ),
    )
    output_dir = tmp_path / "trial"

    artifact_hash = write_base_trial_artifact(output_dir, build)
    loaded = load_base_trial_artifact(output_dir)

    assert loaded.records == build.records
    assert loaded.manifest["artifact_hash"] == artifact_hash
    assert loaded.manifest["records_hash"] == build.records_hash
    assert loaded.manifest["source_hashes"] == build.source_hashes.to_mapping()

    with pytest.raises(FileExistsError):
        write_base_trial_artifact(output_dir, build)

    records_path = output_dir / "records.jsonl"
    records_path.write_text(records_path.read_text() + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="records SHA256"):
        load_base_trial_artifact(output_dir)


def test_set01_source_loader_binds_bundle_cache_association_and_geometry(
    tmp_path: Path,
) -> None:
    spec = _write_source_bundle(tmp_path)

    inputs = load_set01_trial_inputs(spec)

    assert len(inputs.truths) == 2
    assert len(inputs.associations) == 2
    assert len(inputs.observation_rows) == 10
    assert inputs.source_hashes.bundle_manifest_sha256 == spec.bundle_manifest_sha256
    assert inputs.source_hashes.lanes_sha256 == spec.lanes_sha256

    manifest_path = spec.bundle_dir / "bundle_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["eligible_truth_count"] = 3
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    drifted = replace(spec, bundle_manifest_sha256=sha256_file(manifest_path))
    with pytest.raises(ValueError, match="eligible truth count"):
        load_set01_trial_inputs(drifted)


def test_set01_source_loader_rejects_symlinked_geometry(tmp_path: Path) -> None:
    spec = _write_source_bundle(tmp_path)
    linked_lanes = tmp_path / "linked-lanes.xml"
    linked_lanes.symlink_to(spec.lanes_path)

    with pytest.raises(ValueError, match="regular file"):
        load_set01_trial_inputs(replace(spec, lanes_path=linked_lanes))


def _inputs() -> UTFPRSet01TrialInputs:
    truths = (
        _truth("Set01:clip:000001", frame_start=0, frame_end=9, speed=50.0),
        _truth("Set01:clip:000002", frame_start=20, frame_end=29, speed=40.0),
    )
    associations = (
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="clip",
            camera_id="utfpr_set01",
            measurement_id=truths[0].measurement_id,
            status=AssociationStatus.ASSOCIATED,
            tracker_id=7,
            spatial_compatible=True,
            temporal_overlap_frames=10,
        ),
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="clip",
            camera_id="utfpr_set01",
            measurement_id=truths[1].measurement_id,
            status=AssociationStatus.UNMATCHED,
            exclusion_reason="no_spatial_match",
        ),
    )
    return UTFPRSet01TrialInputs(
        truths=truths,
        associations=associations,
        observation_rows=tuple(_observations()),
        lanes=(_lane(),),
        source_hashes=_source_hashes(),
    )


def _truth(
    measurement_id: str,
    *,
    frame_start: int,
    frame_end: int,
    speed: float,
) -> SpeedGroundTruthEvent:
    return SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="clip",
        camera_id="utfpr_set01",
        measurement_id=measurement_id,
        measurement_line="utfpr_annotation_window",
        lane_id="1",
        frame_index=frame_start,
        frame_start=frame_start,
        frame_end=frame_end,
        class_name="vehicle",
        gt_speed_kmh=speed,
        source="utfpr_inductive_loop",
        confidence=1.0,
        eligible_group="Set01",
    )


def _observations() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for frame_index in range(10):
        bottom_y = 10.0 + frame_index
        rows.append(
            {
                "frame_index": frame_index,
                "timestamp_s": frame_index / 10.0,
                "tracker_id": 7,
                "class_id": 2,
                "class_name": "car",
                "bbox": [4.0, bottom_y - 4.0, 6.0, bottom_y],
                "detection_confidence": 0.9,
                "ground_contact_point": [5.0, 1000.0 - frame_index],
                "world_point": [0.0, 0.0],
                "calibration_quality": 0.0,
            }
        )
    return rows


def _lane() -> UTFPRLaneGeometry:
    matrix = np.asarray(
        [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return UTFPRLaneGeometry(
        lane_id=1,
        lane_polygon_px=((0.0, 0.0), (20.0, 0.0), (20.0, 30.0), (0.0, 30.0)),
        measure_polygon_px=((0.0, 0.0), (20.0, 0.0), (20.0, 30.0), (0.0, 30.0)),
        image_to_ipm_px=matrix.copy(),
        image_to_ipm_metric=matrix.copy(),
    )


def _source_hashes():
    from ops.evidence.utfpr.trial_core import UTFPRTrialSourceHashes

    return UTFPRTrialSourceHashes(
        bundle_manifest_sha256="1" * 64,
        truth_events_sha256="2" * 64,
        association_artifact_hash="3" * 64,
        observation_cache_hash="4" * 64,
        lanes_sha256="5" * 64,
        matrix_sha256="6" * 64,
    )


def _write_source_bundle(tmp_path: Path) -> UTFPRSet01TrialSourceSpec:
    bundle_dir = tmp_path / "bundle"
    cache_dir = bundle_dir / "observation_cache"
    bundle_dir.mkdir(parents=True)
    truths = _inputs().truths
    associations = _inputs().associations
    truth_path = bundle_dir / "truth_events.csv"
    association_path = bundle_dir / "associations.csv"
    write_truth_events_csv(truth_path, truths)
    cache_hash = write_observation_cache(
        cache_dir,
        _observations(),
        {
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "split": "dev",
            "camera_id": "utfpr_set01",
            "clip": "clip",
        },
    )
    write_ground_truth_associations_csv(
        association_path,
        associations,
        observation_cache_hash=cache_hash,
    )
    bundle_manifest = {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "camera_id": "utfpr_set01",
        "clip": "clip",
        "eligible_truth_count": len(truths),
        "truth_events_path": "truth_events.csv",
        "truth_events_sha256": sha256_file(truth_path),
        "association_path": "associations.csv",
        "association_artifact_hash": association_artifact_hash(association_path),
        "observation_cache_path": "observation_cache",
        "observation_cache_hash": cache_hash,
        "metric_speed_admitted": False,
        "pilot_only": True,
    }
    manifest_path = bundle_dir / "bundle_manifest.json"
    manifest_path.write_text(
        json.dumps(bundle_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lanes_path = tmp_path / "lanes.xml"
    matrix_path = tmp_path / "matrix.txt"
    lanes_path.write_text(_lanes_xml(), encoding="utf-8")
    matrix_path.write_text(_matrix_text(), encoding="utf-8")
    return UTFPRSet01TrialSourceSpec(
        bundle_dir=bundle_dir,
        lanes_path=lanes_path,
        matrix_path=matrix_path,
        bundle_manifest_sha256=sha256_file(manifest_path),
        lanes_sha256=sha256_file(lanes_path),
        matrix_sha256=sha256_file(matrix_path),
    )


def _lanes_xml() -> str:
    rows = ["<root><lanes>"]
    for lane_id, left in enumerate((0, 20, 40), start=1):
        right = left + 20
        points = (
            f'<pTopLeft x="{left}" y="0"/>',
            f'<pTopRight x="{right}" y="0"/>',
            f'<pBotRight x="{right}" y="30"/>',
            f'<pBotLeft x="{left}" y="30"/>',
        )
        rows.append(f'<lane id="{lane_id}">{"".join(points)}</lane>')
        rows.append(f'<measure id="{lane_id}">{"".join(points)}</measure>')
    rows.append("</lanes></root>")
    return "".join(rows)


def _matrix_text() -> str:
    block = "0.1 0 0\n0 0.1 0\n0 0 1"
    return f"{block}\n\n{block}\n\n{block}\n"
