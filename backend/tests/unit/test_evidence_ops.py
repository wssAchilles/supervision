from __future__ import annotations

import csv
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    MatchStatus,
    PredictedCrossingEvent,
    SpeedExperimentProfile,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
    SpeedGroundTruthMatcher,
    build_matching_sensitivity,
)
from domain.speed.interval_calibration import IntervalCalibration
from matplotlib.figure import Figure
from ops.evidence import core as evidence_core
from ops.evidence.core import (
    EvidenceAcceptancePolicy,
    ExpectedIntervalCalibration,
    aggregate_ablation_runs,
    association_artifact_hash,
    canonical_hash,
    export_thesis_results,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_observation_cache,
    load_truth_events_csv,
    sha256_file,
    verify_run,
    write_evidence_run,
    write_ground_truth_associations_csv,
    write_observation_cache,
    write_truth_events_csv,
)
from ops.evidence.frozen_run_index import FrozenProfileCalibration
from ops.evidence.replay import build_interval_matches, replay_observations


def _events() -> tuple[list[SpeedGroundTruthEvent], list[PredictedCrossingEvent]]:
    truths = [
        SpeedGroundTruthEvent(
            dataset_id="fixture",
            clip="clip.mp4",
            camera_id="camera-a",
            measurement_id="truth-1",
            measurement_line="exit",
            timestamp_s=1.0,
            frame_index=50,
            lane_id="1",
            class_name="car",
            gt_speed_kmh=50.0,
            source="optical_gate",
        )
    ]
    predictions = [
        PredictedCrossingEvent(
            clip="clip.mp4",
            camera_id="camera-a",
            measurement_line="exit",
            tracker_id=4,
            timestamp_s=1.1,
            frame_index=55,
            lane_id="1",
            class_name="car",
            predicted_speed_kmh=52.0,
            speed_uncertainty_kmh=2.0,
            distance_band="near",
            occlusion_band="clear",
        )
    ]
    return truths, predictions


def _policy_truth(
    group: str,
    index: int,
    *,
    source: str = "official_radar",
) -> SpeedGroundTruthEvent:
    return SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip=f"{group.lower()}.mp4",
        camera_id=f"utfpr_{group.lower()}",
        measurement_id=f"{group}:{index}",
        measurement_line="utfpr_annotation_window",
        timestamp_s=float(index),
        class_name="vehicle",
        gt_speed_kmh=50.0,
        source=source,
        eligible_group=group,
    )


def _policy_match(group: str, index: int) -> SpeedGroundTruthMatch:
    return SpeedGroundTruthMatch(
        run_id="fixture-run",
        status=MatchStatus.MATCHED,
        clip=f"{group.lower()}.mp4",
        camera_id=f"utfpr_{group.lower()}",
        measurement_line="utfpr_annotation_window",
        measurement_id=f"{group}:{index}",
        tracker_id=index + 1,
        truth_crossing_time_s=float(index),
        predicted_crossing_time_s=float(index),
        time_delta_s=0.0,
        gt_speed_kmh=50.0,
        predicted_speed_kmh=50.0,
        class_name="vehicle",
        eligible_group=group,
    )


def _interval_truth(measurement_id: str = "truth-interval") -> SpeedGroundTruthEvent:
    return SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="set01.mp4",
        camera_id="utfpr_set01",
        measurement_id=measurement_id,
        measurement_line="utfpr_annotation_window",
        frame_index=11,
        frame_start=10,
        frame_end=12,
        class_name="vehicle",
        lane_id="1",
        gt_speed_kmh=50.0,
        source="utfpr_inductive_loop",
        eligible_group="Set01",
    )


def _associated(measurement_id: str = "truth-interval") -> GroundTruthAssociation:
    return GroundTruthAssociation(
        dataset_id="utfpr",
        clip="set01.mp4",
        camera_id="utfpr_set01",
        measurement_id=measurement_id,
        status=AssociationStatus.ASSOCIATED,
        tracker_id=7,
        spatial_compatible=True,
        temporal_overlap_frames=3,
    )


def test_observation_cache_hash_is_canonical(tmp_path: Path) -> None:
    observations = [
        {
            "frame_index": 1,
            "timestamp_s": 0.02,
            "tracker_id": 3,
            "class_id": 2,
            "class_name": "car",
            "bbox": [1, 2, 3, 4],
            "detection_confidence": 0.9,
            "ground_contact_point": [2, 4],
            "world_point": [1.0, 2.0],
            "calibration_quality": 0.8,
        }
    ]

    first = write_observation_cache(tmp_path / "a", observations, {"clip": "clip.mp4"})
    second = write_observation_cache(tmp_path / "b", observations, {"clip": "clip.mp4"})

    assert first == second
    assert (tmp_path / "a" / "observations.jsonl").exists()
    loaded, loaded_hash = load_observation_cache(tmp_path / "a")
    assert loaded == observations
    assert loaded_hash == first


@pytest.mark.parametrize(
    ("field_update", "message"),
    [
        ({"class_id": None}, "missing: class_id"),
        ({"speed_kmh": 50.0}, "unexpected: speed_kmh"),
        ({"profile": "full"}, "unexpected: profile"),
    ],
)
def test_observation_cache_rejects_missing_or_derived_fields(
    tmp_path: Path,
    field_update: dict[str, object],
    message: str,
) -> None:
    observation = {
        "frame_index": 1,
        "timestamp_s": 0.02,
        "tracker_id": 3,
        "class_id": 2,
        "class_name": "car",
        "bbox": [1, 2, 3, 4],
        "detection_confidence": 0.9,
        "ground_contact_point": [2, 4],
        "world_point": [1.0, 2.0],
        "calibration_quality": 0.8,
    }
    if field_update == {"class_id": None}:
        observation.pop("class_id")
    else:
        observation.update(field_update)

    with pytest.raises(ValueError, match=message):
        write_observation_cache(tmp_path / "cache", [observation], {"clip": "clip.mp4"})


def test_observation_cache_load_rejects_schema_drift(tmp_path: Path) -> None:
    observations = [
        {
            "frame_index": 1,
            "timestamp_s": 0.02,
            "tracker_id": 3,
            "class_id": 2,
            "class_name": "car",
            "bbox": [1, 2, 3, 4],
            "detection_confidence": 0.9,
            "ground_contact_point": [2, 4],
            "world_point": [1.0, 2.0],
            "calibration_quality": 0.8,
        }
    ]
    cache_dir = tmp_path / "cache"
    write_observation_cache(cache_dir, observations, {"clip": "clip.mp4"})
    row = json.loads((cache_dir / "observations.jsonl").read_text())
    row["speed_kmh"] = 50.0
    (cache_dir / "observations.jsonl").write_text(json.dumps(row) + "\n")

    with pytest.raises(ValueError, match="unexpected: speed_kmh"):
        load_observation_cache(cache_dir)


def test_truth_csv_round_trip_preserves_interval_bbox_and_legacy_rows(tmp_path: Path) -> None:
    events = [
        SpeedGroundTruthEvent(
            dataset_id="utfpr",
            clip="set01_video01",
            camera_id="utfpr_set01",
            measurement_id="truth-1",
            measurement_line="speed_belt",
            gt_speed_kmh=56.65,
            source="utfpr_inductive_loop",
            frame_index=71,
            frame_start=71,
            frame_end=111,
            anchor_bbox_xyxy=(1632.0, 930.0, 1738.0, 965.0),
            eligible_group="utfpr_radar",
        ),
        _events()[0][0],
    ]
    path = tmp_path / "truth.csv"

    write_truth_events_csv(path, events)

    assert load_truth_events_csv(path) == events


def test_association_csv_is_sorted_and_rejects_duplicate_measurements(tmp_path: Path) -> None:
    associations = [
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="set01_video02",
            camera_id="utfpr_set01",
            measurement_id="truth-1",
            status=AssociationStatus.UNMATCHED,
            exclusion_reason="no_candidate",
        ),
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="set01_video01",
            camera_id="utfpr_set02",
            measurement_id="truth-1",
            status=AssociationStatus.UNMATCHED,
            exclusion_reason="no_candidate",
        ),
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="set01_video01",
            camera_id="utfpr_set01",
            measurement_id="truth-1",
            status=AssociationStatus.ASSOCIATED,
            tracker_id=7,
            spatial_compatible=True,
            temporal_overlap_frames=20,
        ),
    ]
    path = tmp_path / "associations.csv"

    write_ground_truth_associations_csv(path, associations)

    assert load_ground_truth_associations_csv(path) == list(reversed(associations))
    with pytest.raises(ValueError, match="duplicate association key"):
        write_ground_truth_associations_csv(path, [associations[2], associations[2]])


def test_association_manifest_binds_csv_to_observation_cache(tmp_path: Path) -> None:
    association = _associated()
    path = tmp_path / "associations.csv"
    completion_path = path.with_name(f"{path.name}.complete.json")

    write_ground_truth_associations_csv(
        path,
        [association],
        observation_cache_hash="a" * 64,
    )

    manifest = load_ground_truth_association_manifest(path)
    assert manifest == {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "clip": "set01.mp4",
        "camera_id": "utfpr_set01",
        "observation_cache_hash": "a" * 64,
        "association_csv_sha256": sha256_file(path),
    }
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    assert completion == {
        "schema_version": 1,
        "association_csv_sha256": sha256_file(path),
        "association_manifest_sha256": sha256_file(
            path.with_name(f"{path.name}.manifest.json")
        ),
    }
    assert association_artifact_hash(path) == canonical_hash(
        {
            "association_csv_sha256": completion["association_csv_sha256"],
            "association_manifest_sha256": completion["association_manifest_sha256"],
            "association_completion_sha256": sha256_file(completion_path),
        }
    )


def test_association_manifest_rejects_missing_completion_marker(tmp_path: Path) -> None:
    path = tmp_path / "associations.csv"
    write_ground_truth_associations_csv(
        path,
        [_associated()],
        observation_cache_hash="a" * 64,
    )
    path.with_name(f"{path.name}.complete.json").unlink(missing_ok=True)

    with pytest.raises(ValueError, match="association artifact is incomplete"):
        load_ground_truth_association_manifest(path)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"schema_version": 2}, "unsupported association completion schema_version"),
        ({"association_csv_sha256": "b" * 64}, "completion CSV hash mismatch"),
        (
            {"association_manifest_sha256": "b" * 64},
            "completion manifest hash mismatch",
        ),
    ],
)
def test_association_manifest_rejects_invalid_completion_marker(
    tmp_path: Path,
    mutation: dict[str, object],
    message: str,
) -> None:
    path = tmp_path / "associations.csv"
    completion_path = path.with_name(f"{path.name}.complete.json")
    write_ground_truth_associations_csv(
        path,
        [_associated()],
        observation_cache_hash="a" * 64,
    )
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion.update(mutation)
    completion_path.write_text(json.dumps(completion), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_ground_truth_association_manifest(path)


def test_association_manifest_rejects_completion_symlink(tmp_path: Path) -> None:
    path = tmp_path / "associations.csv"
    completion_path = path.with_name(f"{path.name}.complete.json")
    write_ground_truth_associations_csv(
        path,
        [_associated()],
        observation_cache_hash="a" * 64,
    )
    completion_bytes = completion_path.read_bytes()
    completion_path.unlink()
    target = tmp_path / "completion.target"
    target.write_bytes(completion_bytes)
    completion_path.symlink_to(target)

    with pytest.raises(ValueError, match="completion must be a regular file"):
        load_ground_truth_association_manifest(path)


def test_association_artifact_recovers_identical_incomplete_publication(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    partial = tmp_path / "partial.csv"
    associations = [_associated()]
    write_ground_truth_associations_csv(
        source,
        associations,
        observation_cache_hash="a" * 64,
    )
    partial.write_bytes(source.read_bytes())

    write_ground_truth_associations_csv(
        partial,
        associations,
        observation_cache_hash="a" * 64,
    )

    assert load_ground_truth_association_manifest(partial)["association_csv_sha256"] == sha256_file(
        partial
    )
    assert partial.with_name(f"{partial.name}.complete.json").is_file()


def test_association_artifact_recovers_identical_csv_and_manifest_residue(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.csv"
    partial = tmp_path / "partial.csv"
    associations = [_associated()]
    write_ground_truth_associations_csv(
        source,
        associations,
        observation_cache_hash="a" * 64,
    )
    partial.write_bytes(source.read_bytes())
    partial.with_name(f"{partial.name}.manifest.json").write_bytes(
        source.with_name(f"{source.name}.manifest.json").read_bytes()
    )

    write_ground_truth_associations_csv(
        partial,
        associations,
        observation_cache_hash="a" * 64,
    )

    assert partial.with_name(f"{partial.name}.complete.json").is_file()
    assert load_ground_truth_association_manifest(partial)["association_csv_sha256"] == sha256_file(
        partial
    )


def test_association_artifact_is_write_once(tmp_path: Path) -> None:
    path = tmp_path / "associations.csv"
    manifest_path = path.with_name(f"{path.name}.manifest.json")
    write_ground_truth_associations_csv(
        path,
        [_associated()],
        observation_cache_hash="a" * 64,
    )
    expected_csv = path.read_bytes()
    expected_manifest = manifest_path.read_bytes()

    with pytest.raises(ValueError, match="association artifact already exists"):
        write_ground_truth_associations_csv(
            path,
            [replace(_associated(), tracker_id=8)],
            observation_cache_hash="b" * 64,
        )

    assert path.read_bytes() == expected_csv
    assert manifest_path.read_bytes() == expected_manifest


@pytest.mark.parametrize(
    ("destination", "symlink"),
    [
        ("csv", False),
        ("csv", True),
        ("manifest", False),
        ("manifest", True),
        ("completion", False),
        ("completion", True),
    ],
)
def test_association_artifact_rejects_preexisting_destination(
    tmp_path: Path,
    destination: str,
    symlink: bool,
) -> None:
    path = tmp_path / "associations.csv"
    manifest_path = path.with_name(f"{path.name}.manifest.json")
    completion_path = path.with_name(f"{path.name}.complete.json")
    destinations = {
        "csv": path,
        "manifest": manifest_path,
        "completion": completion_path,
    }
    existing_path = destinations[destination]
    if symlink:
        target = tmp_path / f"{destination}.target"
        target.write_bytes(b"sentinel")
        existing_path.symlink_to(target)
    else:
        existing_path.write_bytes(b"sentinel")

    with pytest.raises(ValueError, match="association artifact already exists"):
        write_ground_truth_associations_csv(
            path,
            [_associated()],
            observation_cache_hash="a" * 64,
        )

    assert existing_path.read_bytes() == b"sentinel"
    for other_path in set(destinations.values()) - {existing_path}:
        assert not other_path.exists()
        assert not other_path.is_symlink()


@pytest.mark.parametrize("raced_destination", ["csv", "manifest", "completion"])
def test_association_artifact_publish_does_not_clobber_concurrent_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raced_destination: str,
) -> None:
    path = tmp_path / "associations.csv"
    manifest_path = path.with_name(f"{path.name}.manifest.json")
    completion_path = path.with_name(f"{path.name}.complete.json")
    destinations = {
        "csv": path,
        "manifest": manifest_path,
        "completion": completion_path,
    }
    raced_path = destinations[raced_destination]
    original_link = os.link
    injected = False

    def inject_destination(source: str | Path, destination: str | Path) -> None:
        nonlocal injected
        if Path(destination) == raced_path and not injected:
            injected = True
            if raced_destination == "completion":
                assert path.is_file()
                assert manifest_path.is_file()
            raced_path.write_bytes(b"concurrent")
        original_link(source, destination)

    monkeypatch.setattr(os, "link", inject_destination)

    with pytest.raises(ValueError, match="association artifact already exists"):
        write_ground_truth_associations_csv(
            path,
            [_associated()],
            observation_cache_hash="a" * 64,
        )

    assert raced_path.read_bytes() == b"concurrent"
    for other_path in set(destinations.values()) - {raced_path}:
        assert not other_path.exists()
        assert not other_path.is_symlink()
    assert {item.name for item in tmp_path.iterdir()} == {raced_path.name}


@pytest.mark.parametrize(
    ("invalid_input", "message"),
    [
        ("identity", "exactly one dataset, clip and camera"),
        ("cache_hash", "must be a SHA256 hex digest"),
    ],
)
def test_association_artifact_validation_preserves_existing_pair(
    tmp_path: Path,
    invalid_input: str,
    message: str,
) -> None:
    path = tmp_path / "associations.csv"
    manifest_path = path.with_name(f"{path.name}.manifest.json")
    write_ground_truth_associations_csv(
        path,
        [_associated()],
        observation_cache_hash="a" * 64,
    )
    expected_csv = path.read_bytes()
    expected_manifest = manifest_path.read_bytes()
    associations = [replace(_associated(), tracker_id=8)]
    cache_hash = "invalid"
    if invalid_input == "identity":
        associations = [
            _associated(),
            replace(_associated("truth-2"), clip="other.mp4"),
        ]
        cache_hash = "b" * 64

    with pytest.raises(ValueError, match=message):
        write_ground_truth_associations_csv(
            path,
            associations,
            observation_cache_hash=cache_hash,
        )

    assert path.read_bytes() == expected_csv
    assert manifest_path.read_bytes() == expected_manifest


def test_legacy_association_write_rejects_path_with_sidecar(tmp_path: Path) -> None:
    path = tmp_path / "associations.csv"
    manifest_path = path.with_name(f"{path.name}.manifest.json")
    write_ground_truth_associations_csv(
        path,
        [_associated()],
        observation_cache_hash="a" * 64,
    )
    expected_csv = path.read_bytes()
    expected_manifest = manifest_path.read_bytes()

    with pytest.raises(ValueError, match="legacy association CSV path already has a manifest"):
        write_ground_truth_associations_csv(
            path,
            [replace(_associated(), tracker_id=8)],
        )

    assert path.read_bytes() == expected_csv
    assert manifest_path.read_bytes() == expected_manifest


def test_legacy_association_hash_remains_available_for_nonformal_runs(tmp_path: Path) -> None:
    path = tmp_path / "associations.csv"
    write_ground_truth_associations_csv(path, [_associated()])

    assert association_artifact_hash(path) == sha256_file(path)


def test_association_artifact_publish_failure_leaves_no_partial_or_stale_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "associations.csv"
    manifest_path = path.with_name(f"{path.name}.manifest.json")
    original_link = os.link
    failed = False

    def fail_manifest_publish(source: str | Path, destination: str | Path) -> None:
        nonlocal failed
        if Path(destination) == manifest_path and not failed:
            failed = True
            raise OSError("manifest publish failed")
        original_link(source, destination)

    monkeypatch.setattr(os, "link", fail_manifest_publish)

    with pytest.raises(OSError, match="manifest publish failed"):
        write_ground_truth_associations_csv(
            path,
            [replace(_associated(), tracker_id=8)],
            observation_cache_hash="b" * 64,
        )

    assert list(tmp_path.iterdir()) == []


def test_association_artifact_rollback_preserves_replaced_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "associations.csv"
    manifest_path = path.with_name(f"{path.name}.manifest.json")
    original_link = os.link

    def replace_csv_then_fail(source: str | Path, destination: str | Path) -> None:
        if Path(destination) == manifest_path:
            path.unlink()
            path.write_bytes(b"concurrent replacement")
            raise OSError("manifest publish failed")
        original_link(source, destination)

    monkeypatch.setattr(os, "link", replace_csv_then_fail)

    with pytest.raises(OSError, match="manifest publish failed"):
        write_ground_truth_associations_csv(
            path,
            [_associated()],
            observation_cache_hash="a" * 64,
        )

    assert path.read_bytes() == b"concurrent replacement"
    assert not manifest_path.exists()


def test_association_csv_load_rejects_duplicate_associated_trackers(tmp_path: Path) -> None:
    path = tmp_path / "associations.csv"
    write_ground_truth_associations_csv(
        path,
        [_associated(), replace(_associated(), measurement_id="truth-2", tracker_id=8)],
    )
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[1]["tracker_id"] = rows[0]["tracker_id"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="duplicate associated tracker_id"):
        load_ground_truth_associations_csv(path)


def test_evidence_run_is_auditable_and_exports_latex(tmp_path: Path) -> None:
    truths, predictions = _events()
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="fixture-run")
    run_dir = tmp_path / "fixture-run"

    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={
            "run_id": "fixture-run",
            "git_commit": "abc123",
            "git_dirty": False,
            "dependency_lock_hash": "lock",
            "configuration_hash": "config",
            "dataset_file_hashes": {},
            "model_weights_hash": None,
            "observation_cache_hash": "observations",
            "command": "fixture",
            "random_seed": 0,
        },
        matching_sensitivity=build_matching_sensitivity(
            truths,
            predictions,
            run_id="fixture-run",
        ),
    )
    export_thesis_results(run_dir)

    assert verify_run(run_dir) == []
    metrics = json.loads((run_dir / "metrics.json").read_text())
    table = (run_dir / "tables" / "speed_results.tex").read_text()
    assert metrics["speed_mae_kmh"] == 2.0
    assert "2.000" in table
    assert (run_dir / "matching_sensitivity.json").exists()
    assert (run_dir / "figures" / "speed_error_summary.png").exists()
    stratified = (run_dir / "stratified_metrics.csv").read_text()
    assert "eligible_group" in stratified


def test_verify_run_checks_externally_anchored_provenance_fields(tmp_path: Path) -> None:
    truths, predictions = _events()
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="fixture-run")
    run_dir = tmp_path / "fixture-run"
    expected_provenance = {
        "locked_test_protocol": {
            "protocol_id": "utfpr_locked_test_v1",
            "contract_sha256": "a" * 64,
            "source_hash": "b" * 64,
        },
        "algorithm_freeze": {
            "sha256": "c" * 64,
            "receipt_schema_version": 1,
            "receipt_source_hash": "d" * 64,
            "actual_anchors": {"point_estimator_hash": "e" * 64},
        },
    }
    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "fixture-run", **expected_provenance},
    )

    assert verify_run(run_dir, expected_provenance=expected_provenance) == []

    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["algorithm_freeze"]["actual_anchors"]["point_estimator_hash"] = "f" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert "provenance field differs from external anchor: algorithm_freeze" in verify_run(
        run_dir,
        expected_provenance=expected_provenance,
    )


def test_evidence_run_persists_and_verifies_interval_calibration(tmp_path: Path) -> None:
    truths, predictions = _events()
    predictions = [replace(predictions[0], speed_uncertainty_kmh=1.0)]
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="fixture-run")
    calibration = IntervalCalibration(p50_radius=1.0, p90_radius=2.5)
    configuration = {"input_mode": "predictions", "dataset_split": "dev"}
    run_dir = tmp_path / "fixture-run"

    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={
            "run_id": "fixture-run",
            "configuration": configuration,
            "configuration_hash": canonical_hash(configuration),
        },
        interval_calibration=calibration,
    )

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    with (run_dir / "stratified_metrics.csv").open(newline="", encoding="utf-8") as handle:
        stratified = list(csv.DictReader(handle))
    calibration_payload = {"p50_radius": 1.0, "p90_radius": 2.5}
    assert manifest["interval_calibration"] == calibration_payload
    assert manifest["interval_calibration_hash"] == canonical_hash(calibration_payload)
    assert metrics["p90_interval_coverage"] == 1.0
    assert metrics["mean_interval_width_kmh"] == 5.0
    assert {row["p90_interval_coverage"] for row in stratified} == {"1.0"}
    assert {row["mean_interval_width_kmh"] for row in stratified} == {"5.0"}
    assert verify_run(run_dir) == []


def test_verify_run_rejects_tampered_interval_calibration(tmp_path: Path) -> None:
    truths, predictions = _events()
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="fixture-run")
    configuration = {"input_mode": "predictions", "dataset_split": "dev"}
    run_dir = tmp_path / "fixture-run"
    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={
            "run_id": "fixture-run",
            "configuration": configuration,
            "configuration_hash": canonical_hash(configuration),
        },
        interval_calibration=IntervalCalibration(1.0, 2.5),
    )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["interval_calibration"]["p90_radius"] = 3.0
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert any("interval_calibration_hash mismatch" in error for error in verify_run(run_dir))


def _expected_interval_calibration() -> ExpectedIntervalCalibration:
    return ExpectedIntervalCalibration(
        profile="full",
        frozen_contract_sha256="a" * 64,
        frozen_source_hash="b" * 64,
        frozen_profile=FrozenProfileCalibration(
            calibration=IntervalCalibration(1.0, 2.5),
            validation_block_ids=(
                "Set03:000000-000060",
                "Set03:000060-000120",
            ),
            input_sha256="c" * 64,
            sample_count=2,
            cluster_bootstrap_iterations=10_000,
            cluster_bootstrap_seed=0,
        ),
    )


def _locked_test_provenance() -> dict[str, object]:
    actual_anchors = {
        "git_commit": "1" * 40,
        "dependency_lock_hash": "2" * 64,
        "model_weights_hash": "3" * 64,
        "geometry_hash": "4" * 64,
        "point_estimator_hash": "5" * 64,
        "association_hash": "6" * 64,
        "observation_cache_hash": "7" * 64,
    }
    return {
        "git_commit": actual_anchors["git_commit"],
        "dependency_lock_hash": actual_anchors["dependency_lock_hash"],
        "model_weights_hash": actual_anchors["model_weights_hash"],
        "association_hash": actual_anchors["association_hash"],
        "observation_cache_hash": actual_anchors["observation_cache_hash"],
        "locked_test_protocol": {
            "protocol_id": "utfpr_locked_test_v1",
            "contract_sha256": "8" * 64,
            "source_hash": "9" * 64,
        },
        "algorithm_freeze": {
            "sha256": "a" * 64,
            "receipt_schema_version": 1,
            "receipt_source_hash": "b" * 64,
            "actual_anchors": actual_anchors,
        },
    }


def _write_formal_utfpr_interval_run(tmp_path: Path) -> Path:
    expected = _expected_interval_calibration()
    truth = replace(_interval_truth(), anchor_bbox_xyxy=(10.0, 20.0, 30.0, 40.0))
    match = SpeedGroundTruthMatch(
        run_id="fixture-run",
        status=MatchStatus.MATCHED,
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_line=truth.measurement_line,
        measurement_id=truth.measurement_id,
        tracker_id=7,
        gt_speed_kmh=truth.gt_speed_kmh,
        predicted_speed_kmh=truth.gt_speed_kmh,
        class_name=truth.class_name,
        lane_id=truth.lane_id,
        truth_frame_index=truth.frame_index,
        speed_uncertainty_kmh=1.0,
        eligible_group=truth.eligible_group,
    )
    configuration = {
        "dataset_id": "utfpr",
        "dataset_split": "test",
        "input_mode": "interval_association",
    }
    calibration_source = {
        "frozen_contract_sha256": expected.frozen_contract_sha256,
        "frozen_source_hash": expected.frozen_source_hash,
        "input_sha256": expected.frozen_profile.input_sha256,
        "validation_block_ids": list(expected.frozen_profile.validation_block_ids),
        "sample_count": expected.frozen_profile.sample_count,
        "cluster_bootstrap": {
            "iterations": expected.frozen_profile.cluster_bootstrap_iterations,
            "seed": expected.frozen_profile.cluster_bootstrap_seed,
        },
    }
    run_dir = tmp_path / "fixture-run"
    write_evidence_run(
        run_dir,
        truth_events=[truth],
        matches=[match],
        profile=SpeedExperimentProfile.default(),
        provenance={
            "run_id": "fixture-run",
            "formal": True,
            "dataset_split": "test",
            "statistical_protocol_hash": expected.frozen_contract_sha256,
            "configuration": configuration,
            "configuration_hash": canonical_hash(configuration),
            "interval_calibration_source": calibration_source,
            "interval_calibration_source_hash": canonical_hash(calibration_source),
            **_locked_test_provenance(),
        },
        interval_calibration=expected.frozen_profile.calibration,
    )
    return run_dir


def test_formal_utfpr_test_interval_run_accepts_locked_provenance(
    tmp_path: Path,
) -> None:
    run_dir = _write_formal_utfpr_interval_run(tmp_path)

    assert verify_run(
        run_dir,
        require_formal=True,
        expected_interval_calibration=_expected_interval_calibration(),
    ) == []


def test_formal_utfpr_test_interval_run_requires_external_calibration_context(
    tmp_path: Path,
) -> None:
    run_dir = _write_formal_utfpr_interval_run(tmp_path)

    assert (
        "formal UTFPR test interval run requires external calibration context"
        in verify_run(run_dir, require_formal=True)
    )


def test_formal_dev_point_run_does_not_require_interval_calibration_context(
    tmp_path: Path,
) -> None:
    truths, predictions = _events()
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="formal-dev")
    run_dir = tmp_path / "formal-dev"
    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "formal-dev", "formal": True, "dataset_split": "dev"},
    )

    assert verify_run(run_dir, require_formal=True) == []


@pytest.mark.parametrize(
    ("deleted_fields", "message"),
    [
        (
            ("configuration", "configuration_hash"),
            "formal run requires configuration mapping",
        ),
        (
            ("interval_calibration", "interval_calibration_hash"),
            "formal UTFPR test interval run requires interval_calibration",
        ),
        (
            ("interval_calibration_source", "interval_calibration_source_hash"),
            "formal UTFPR test interval run requires interval_calibration_source",
        ),
        (
            ("locked_test_protocol",),
            "formal UTFPR test interval run requires locked_test_protocol provenance",
        ),
        (
            ("algorithm_freeze",),
            "formal UTFPR test interval run requires algorithm_freeze provenance",
        ),
    ],
)
def test_formal_utfpr_test_interval_run_rejects_deleted_provenance(
    tmp_path: Path,
    deleted_fields: tuple[str, ...],
    message: str,
) -> None:
    run_dir = _write_formal_utfpr_interval_run(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for field_name in deleted_fields:
        manifest.pop(field_name)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert message in verify_run(
        run_dir,
        require_formal=True,
        expected_interval_calibration=_expected_interval_calibration(),
    )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("locked_fields", "locked_test_protocol fields differ from schema version 1"),
        ("freeze_fields", "algorithm_freeze fields differ from schema version 1"),
        ("anchor_fields", "algorithm_freeze actual_anchors fields differ from schema version 1"),
    ],
)
def test_formal_utfpr_test_interval_run_rejects_locked_provenance_schema_drift(
    tmp_path: Path,
    tamper: str,
    message: str,
) -> None:
    run_dir = _write_formal_utfpr_interval_run(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tamper == "locked_fields":
        manifest["locked_test_protocol"]["unexpected"] = True
    elif tamper == "freeze_fields":
        manifest["algorithm_freeze"].pop("receipt_source_hash")
    else:
        manifest["algorithm_freeze"]["actual_anchors"].pop("geometry_hash")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert message in verify_run(
        run_dir,
        require_formal=True,
        expected_interval_calibration=_expected_interval_calibration(),
    )


def test_formal_utfpr_test_interval_run_rejects_top_level_freeze_anchor_drift(
    tmp_path: Path,
) -> None:
    run_dir = _write_formal_utfpr_interval_run(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["association_hash"] = "f" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert "algorithm_freeze association_hash differs from manifest provenance" in verify_run(
        run_dir,
        require_formal=True,
        expected_interval_calibration=_expected_interval_calibration(),
    )


@pytest.mark.parametrize(
    "cluster_bootstrap",
    [
        {"iterations": 10_000.0, "seed": 0},
        {"iterations": 10_000, "seed": False},
        {"iterations": 10_000, "seed": 0.0},
    ],
)
def test_formal_utfpr_test_interval_run_rejects_non_integer_bootstrap_contract(
    tmp_path: Path,
    cluster_bootstrap: dict[str, object],
) -> None:
    run_dir = _write_formal_utfpr_interval_run(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest["interval_calibration_source"]
    source["cluster_bootstrap"] = cluster_bootstrap
    manifest["interval_calibration_source_hash"] = canonical_hash(source)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert any(
        "cluster_bootstrap must use 10000 iterations and seed 0" in error
        for error in verify_run(
            run_dir,
            require_formal=True,
            expected_interval_calibration=_expected_interval_calibration(),
        )
    )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("profile", "experiment_profile differs from expected frozen profile"),
        ("p50_radius", "interval_calibration differs from expected frozen profile"),
        ("p90_radius", "interval_calibration differs from expected frozen profile"),
        ("frozen_source_hash", "frozen_source_hash differs from expected frozen run index"),
        ("input_sha256", "input_sha256 differs from expected frozen profile"),
        ("validation_block_ids", "validation_block_ids differs from expected frozen profile"),
        ("sample_count", "sample_count differs from expected frozen profile"),
    ],
)
def test_formal_utfpr_test_interval_run_rejects_self_rehashed_frozen_drift(
    tmp_path: Path,
    tamper: str,
    message: str,
) -> None:
    run_dir = _write_formal_utfpr_interval_run(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tamper == "profile":
        manifest["experiment_profile"] = "kalman"
    elif tamper in {"p50_radius", "p90_radius"}:
        manifest["interval_calibration"][tamper] += 0.5
        manifest["interval_calibration_hash"] = canonical_hash(
            manifest["interval_calibration"]
        )
    else:
        source = manifest["interval_calibration_source"]
        if tamper in {"frozen_source_hash", "input_sha256"}:
            source[tamper] = "d" * 64
        elif tamper == "validation_block_ids":
            source[tamper] = ["Set03:000120-000180", "Set03:000180-000240"]
        else:
            source[tamper] += 1
        manifest["interval_calibration_source_hash"] = canonical_hash(source)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert any(
        message in error
        for error in verify_run(
            run_dir,
            require_formal=True,
            expected_interval_calibration=_expected_interval_calibration(),
        )
    )


@pytest.mark.parametrize(
    "validation_block_ids",
    [
        [" ", "Set03:000000-000060"],
        ["Set03:000000-000061", "Set03:000061-000121"],
        ["Set03:000000-000060"],
    ],
)
def test_formal_utfpr_test_interval_run_rejects_invalid_validation_blocks(
    tmp_path: Path,
    validation_block_ids: list[str],
) -> None:
    run_dir = _write_formal_utfpr_interval_run(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest["interval_calibration_source"]
    source["validation_block_ids"] = validation_block_ids
    manifest["interval_calibration_source_hash"] = canonical_hash(source)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert any(
        "validation_block_ids" in error
        for error in verify_run(
            run_dir,
            require_formal=True,
            expected_interval_calibration=_expected_interval_calibration(),
        )
    )


@pytest.mark.parametrize(
    "validation_block_ids",
    [
        [" ", "Set03:000000-000060"],
        ["Set03:000000-000061", "Set03:000061-000121"],
        ["Set03:000000-000060"],
    ],
)
def test_manifest_source_rejects_invalid_validation_blocks_without_external_context(
    tmp_path: Path,
    validation_block_ids: list[str],
) -> None:
    run_dir = _write_formal_utfpr_interval_run(tmp_path)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest["interval_calibration_source"]
    source["validation_block_ids"] = validation_block_ids
    manifest["interval_calibration_source_hash"] = canonical_hash(source)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert any("validation_block_ids" in error for error in verify_run(run_dir))


def test_verify_run_detects_modified_output(tmp_path: Path) -> None:
    truths, predictions = _events()
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="fixture-run")
    run_dir = tmp_path / "fixture-run"
    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "fixture-run"},
    )

    (run_dir / "metrics.json").write_text("{}")

    assert verify_run(run_dir) == ["hash mismatch: metrics.json"]


def test_verify_run_detects_tampered_configuration_body(tmp_path: Path) -> None:
    truths, predictions = _events()
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="fixture-run")
    configuration = {"input_mode": "interval_association", "window": "inclusive"}
    run_dir = tmp_path / "fixture-run"
    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={
            "run_id": "fixture-run",
            "configuration": configuration,
            "configuration_hash": canonical_hash(configuration),
        },
    )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["configuration"]["window"] = "tampered"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert "configuration hash mismatch" in verify_run(run_dir)


def test_verify_run_reports_invalid_manifest_json(tmp_path: Path) -> None:
    run_dir = tmp_path / "invalid-manifest"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text("{", encoding="utf-8")

    assert verify_run(run_dir) == ["invalid manifest.json: unreadable JSON"]


def test_final_run_policy_rejects_insufficient_camera_evidence(tmp_path: Path) -> None:
    truths, predictions = _events()
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="fixture-run")
    run_dir = tmp_path / "fixture-run"
    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "fixture-run", "git_dirty": False},
    )

    errors = verify_run(run_dir, require_final=True)

    assert "final run requires at least 300 matched events" in errors
    assert "final run requires at least 3 locations" in errors
    assert "final run requires at least 9 cameras" in errors


def test_utfpr_acceptance_policy_verifies_real_group_counts(tmp_path: Path) -> None:
    groups = ("Set02", "Set04", "Set05")
    truths = [_policy_truth(group, index) for index, group in enumerate(groups)]
    matches = [_policy_match(group, index) for index, group in enumerate(groups)]
    policy = EvidenceAcceptancePolicy(
        policy_id="utfpr_fixture_v1",
        minimum_matches=3,
        minimum_groups={"eligible_group": 3},
        minimum_matches_per_group={"eligible_group": 1},
        required_group_values={"eligible_group": groups},
        expected_eligible_truth_by_group={group: 1 for group in groups},
    )
    run_dir = tmp_path / "utfpr-final"

    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "utfpr-final", "git_dirty": False},
        acceptance_policy=policy,
    )

    assert verify_run(run_dir, require_final=True, expected_policy=policy) == []


def test_acceptance_policy_reports_missing_groups_and_frozen_denominator(
    tmp_path: Path,
) -> None:
    policy = EvidenceAcceptancePolicy(
        policy_id="utfpr_fixture_v1",
        minimum_matches=4,
        minimum_groups={"eligible_group": 3},
        minimum_matches_per_group={"eligible_group": 2},
        required_group_values={"eligible_group": ("Set02", "Set04", "Set05")},
        expected_eligible_truth_by_group={"Set02": 2, "Set04": 1, "Set05": 1},
    )
    truths = [_policy_truth("Set02", 0), _policy_truth("Set04", 1)]
    matches = [_policy_match("Set02", 0), _policy_match("Set04", 1)]
    run_dir = tmp_path / "utfpr-incomplete"
    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "utfpr-incomplete", "git_dirty": False},
        acceptance_policy=policy,
    )

    errors = verify_run(run_dir, require_final=True, expected_policy=policy)

    assert "final run requires at least 4 matched events" in errors
    assert "final run requires eligible_group groups: Set05" in errors
    assert "final run requires 2 matches per eligible_group: Set02, Set04, Set05" in errors
    assert "eligible truth denominator mismatch: Set02 expected 2, found 1" in errors
    assert "eligible truth denominator mismatch: Set05 expected 1, found 0" in errors


def test_acceptance_policy_tampering_is_detected(tmp_path: Path) -> None:
    policy = EvidenceAcceptancePolicy(policy_id="fixture_v1", minimum_matches=1)
    run_dir = tmp_path / "tampered-policy"
    write_evidence_run(
        run_dir,
        truth_events=[_policy_truth("Set02", 0)],
        matches=[_policy_match("Set02", 0)],
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "tampered-policy", "git_dirty": False},
        acceptance_policy=policy,
    )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["acceptance_policy"]["minimum_matches"] = 0
    manifest["acceptance_policy_hash"] = canonical_hash(manifest["acceptance_policy"])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert "acceptance policy differs from expected policy" in verify_run(
        run_dir,
        require_final=True,
        expected_policy=policy,
    )


def test_acceptance_policy_requires_an_external_anchor(tmp_path: Path) -> None:
    policy = EvidenceAcceptancePolicy(policy_id="fixture_v1", minimum_matches=1)
    run_dir = tmp_path / "unanchored-policy"
    write_evidence_run(
        run_dir,
        truth_events=[_policy_truth("Set02", 0)],
        matches=[_policy_match("Set02", 0)],
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "unanchored-policy", "git_dirty": False},
        acceptance_policy=policy,
    )

    assert "final run requires an externally anchored acceptance policy" in verify_run(
        run_dir,
        require_final=True,
    )


def test_acceptance_policy_rejects_proxy_source_from_truth_file(tmp_path: Path) -> None:
    policy = EvidenceAcceptancePolicy(policy_id="fixture_v1", minimum_matches=1)
    truth = _policy_truth("Set02", 0, source="visual_prior_proxy")
    run_dir = tmp_path / "proxy-truth"
    write_evidence_run(
        run_dir,
        truth_events=[truth],
        matches=[_policy_match("Set02", 0)],
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "proxy-truth", "git_dirty": False},
        acceptance_policy=policy,
    )

    assert "final run cannot use proxy ground truth" in verify_run(
        run_dir,
        require_final=True,
        expected_policy=policy,
    )


def test_acceptance_policy_does_not_reject_non_proxy_source_name(tmp_path: Path) -> None:
    policy = EvidenceAcceptancePolicy(policy_id="fixture_v1", minimum_matches=1)
    run_dir = tmp_path / "non-proxy-source"
    write_evidence_run(
        run_dir,
        truth_events=[_policy_truth("Set02", 0, source="non_proxy_reference")],
        matches=[_policy_match("Set02", 0)],
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "non-proxy-source", "git_dirty": False},
        acceptance_policy=policy,
    )

    assert verify_run(run_dir, require_final=True, expected_policy=policy) == []


def test_acceptance_policy_rejects_forged_or_duplicate_truth_references(
    tmp_path: Path,
) -> None:
    truth = _policy_truth("Set02", 0)
    valid_match = _policy_match("Set02", 0)
    forged_match = replace(valid_match, measurement_id="not-in-truth-file", tracker_id=2)
    run_dir = tmp_path / "forged-matches"
    policy = EvidenceAcceptancePolicy(
        policy_id="fixture_v1",
        minimum_matches=1,
        expected_eligible_truth_by_group={"Set02": 1},
    )
    write_evidence_run(
        run_dir,
        truth_events=[truth],
        matches=[valid_match, valid_match, forged_match],
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "forged-matches", "git_dirty": False},
        acceptance_policy=policy,
    )

    errors = verify_run(run_dir, require_final=True, expected_policy=policy)

    assert "duplicate truth reference in match_results.csv: set02.mp4/utfpr_set02/Set02:0" in errors
    assert (
        "match_results.csv references unknown truth: set02.mp4/utfpr_set02/not-in-truth-file"
    ) in errors


def test_acceptance_policy_rejects_match_group_that_differs_from_truth(
    tmp_path: Path,
) -> None:
    policy = EvidenceAcceptancePolicy(
        policy_id="fixture_v1",
        minimum_matches=1,
        expected_eligible_truth_by_group={"Set02": 1},
    )
    run_dir = tmp_path / "forged-group"
    write_evidence_run(
        run_dir,
        truth_events=[_policy_truth("Set02", 0)],
        matches=[replace(_policy_match("Set02", 0), eligible_group="Set05")],
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "forged-group", "git_dirty": False},
        acceptance_policy=policy,
    )

    assert "match eligible_group differs from truth: set02.mp4/utfpr_set02/Set02:0" in verify_run(
        run_dir,
        require_final=True,
        expected_policy=policy,
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"truth_crossing_time_s": 99.0}, "match truth_crossing_time_s differs from truth"),
        ({"truth_frame_index": 99}, "match truth_frame_index differs from truth"),
        ({"class_name": "truck"}, "match class_name differs from truth"),
        ({"lane_id": "9"}, "match lane_id differs from truth"),
    ],
)
def test_acceptance_policy_rejects_modified_truth_derived_fields(
    tmp_path: Path,
    change: dict[str, object],
    message: str,
) -> None:
    policy = EvidenceAcceptancePolicy(policy_id="fixture_v1", minimum_matches=1)
    run_dir = tmp_path / next(iter(change))
    write_evidence_run(
        run_dir,
        truth_events=[_policy_truth("Set02", 0)],
        matches=[replace(_policy_match("Set02", 0), **change)],
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": run_dir.name, "git_dirty": False},
        acceptance_policy=policy,
    )

    assert any(
        error.startswith(message)
        for error in verify_run(
            run_dir,
            require_final=True,
            expected_policy=policy,
        )
    )


def test_verify_run_reports_malformed_metrics_and_csv_values(tmp_path: Path) -> None:
    policy = EvidenceAcceptancePolicy(policy_id="fixture_v1", minimum_matches=1)
    run_dir = tmp_path / "malformed-run"
    write_evidence_run(
        run_dir,
        truth_events=[_policy_truth("Set02", 0)],
        matches=[_policy_match("Set02", 0)],
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "malformed-run", "git_dirty": False},
        acceptance_policy=policy,
    )
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text("{", encoding="utf-8")
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["output_file_hashes"]["metrics.json"] = sha256_file(metrics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    errors = verify_run(run_dir, require_final=True, expected_policy=policy)

    assert any(error.startswith("invalid metrics.json:") for error in errors)

    valid_metrics = {"matched_count": 1, "eligible_truth_count": 1}
    metrics_path.write_text(json.dumps(valid_metrics), encoding="utf-8")
    match_path = run_dir / "match_results.csv"
    with match_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["gt_speed_kmh"] = "not-a-number"
    with match_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest["output_file_hashes"]["metrics.json"] = sha256_file(metrics_path)
    manifest["output_file_hashes"]["match_results.csv"] = sha256_file(match_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    errors = verify_run(run_dir, require_final=True, expected_policy=policy)

    assert any(error.startswith("invalid match_results.csv:") for error in errors)


def test_observation_replay_produces_profile_speed_crossing() -> None:
    observations = [
        {
            "frame_index": index,
            "timestamp_s": index / 10.0,
            "tracker_id": 3,
            "class_id": 2,
            "class_name": "car",
            "bbox": [index - 0.5, -1.0, index + 0.5, 0.0],
            "detection_confidence": 0.9,
            "ground_contact_point": [float(index), 0.0],
            "world_point": [float(index), 0.0],
            "calibration_quality": 0.9,
        }
        for index in range(11)
    ]

    events, reports = replay_observations(
        observations,
        profile=SpeedExperimentProfile.named("baseline_regression"),
        clip="clip.mp4",
        camera_id="camera-a",
        measurement_line=("exit", (5.0, -2.0), (5.0, 2.0)),
    )

    assert len(reports) == 11
    assert len(events) == 1
    assert events[0].timestamp_s == 0.5
    assert events[0].predicted_speed_kmh == 36.0


def test_observation_replay_can_return_reports_without_crossing_geometry() -> None:
    observations = [
        {
            "frame_index": index,
            "timestamp_s": index / 10.0,
            "tracker_id": 3,
            "class_id": 2,
            "class_name": "car",
            "bbox": [index - 0.5, -1.0, index + 0.5, 0.0],
            "detection_confidence": 0.9,
            "ground_contact_point": [float(index), 0.0],
            "world_point": [float(index), 0.0],
            "calibration_quality": 0.9,
        }
        for index in range(11)
    ]

    events, reports = replay_observations(
        observations,
        profile=SpeedExperimentProfile.named("baseline_regression"),
        clip="clip.mp4",
        camera_id="camera-a",
        measurement_line=None,
    )

    assert events == []
    assert len(reports) == 11


def test_interval_matches_use_only_valid_speeds_inside_official_window() -> None:
    reports = [
        _frame_report(9, 7, 999.0),
        _frame_report(10, 7, 40.0, uncertainty=1.0, confidence=0.8),
        _frame_report(11, 7, 999.0, physics_valid=False),
        _frame_report(12, 7, 60.0, uncertainty=3.0, confidence=0.6),
        _frame_report(13, 7, 999.0),
    ]

    match = build_interval_matches(
        [_interval_truth()],
        [_associated()],
        reports,
        run_id="fixture-run",
    )[0]

    assert match.status is MatchStatus.MATCHED
    assert match.tracker_id == 7
    assert match.predicted_speed_kmh == 50.0
    assert match.speed_uncertainty_kmh == 2.0
    assert match.speed_confidence == pytest.approx(0.7)
    assert match.predicted_frame_index is None
    assert match.truth_crossing_time_s is None
    assert match.predicted_crossing_time_s is None
    assert match.time_delta_s is None


def test_interval_stratification_is_invariant_to_iframe_anchor() -> None:
    reports = [
        _frame_report(10, 7, 40.0, distance_band="near", occlusion_band="clear"),
        _frame_report(11, 7, 50.0, distance_band="near", occlusion_band="clear"),
        _frame_report(12, 7, 60.0, distance_band="far", occlusion_band="partial"),
    ]

    first = build_interval_matches(
        [replace(_interval_truth(), frame_index=10)],
        [_associated()],
        reports,
        run_id="fixture-run",
    )[0]
    second = build_interval_matches(
        [replace(_interval_truth(), frame_index=12)],
        [_associated()],
        reports,
        run_id="fixture-run",
    )[0]

    assert first.predicted_speed_kmh == second.predicted_speed_kmh == 50.0
    assert first.predicted_frame_index is second.predicted_frame_index is None
    assert first.distance_band == second.distance_band == "near"
    assert first.occlusion_band == second.occlusion_band == "clear"


def test_interval_matches_follow_full_profile_tracklet_parent_component() -> None:
    reports = [
        _frame_report(10, 7, 40.0),
        _frame_report(12, 19, 60.0, tracklet_parent_id=7),
    ]

    match = build_interval_matches(
        [_interval_truth()],
        [_associated()],
        reports,
        run_id="fixture-run",
    )[0]

    assert match.status is MatchStatus.MATCHED
    assert match.tracker_id == 7
    assert match.predicted_speed_kmh == 50.0


def test_interval_matches_take_median_per_frame_before_window_median() -> None:
    reports = [
        {
            "frame_index": 10,
            "active_tracks": [
                {"tracker_id": 7, "speed_kmh": 10.0, "physics_valid": True},
                {
                    "tracker_id": 19,
                    "tracklet_parent_id": 7,
                    "speed_kmh": 100.0,
                    "physics_valid": True,
                },
                {
                    "tracker_id": 20,
                    "tracklet_parent_id": 7,
                    "speed_kmh": float("inf"),
                    "physics_valid": True,
                },
            ],
        },
        _frame_report(11, 7, 30.0),
    ]

    match = build_interval_matches(
        [_interval_truth()],
        [_associated()],
        reports,
        run_id="fixture-run",
    )[0]

    assert match.predicted_speed_kmh == 42.5


def test_interval_matches_use_transitive_tracklets_and_ignore_extra_trackers() -> None:
    reports = [
        _frame_report(10, 7, 10.0),
        _frame_report(11, 19, 20.0, tracklet_parent_id=7),
        {
            "frame_index": 12,
            "active_tracks": [
                {
                    "tracker_id": 23,
                    "tracklet_parent_id": 19,
                    "speed_kmh": 30.0,
                    "physics_valid": True,
                },
                {"tracker_id": 99, "speed_kmh": 1000.0, "physics_valid": True},
            ],
        },
    ]

    matches = build_interval_matches(
        [_interval_truth()],
        [_associated()],
        reports,
        run_id="fixture-run",
    )

    assert len(matches) == 1
    assert matches[0].tracker_id == 7
    assert matches[0].predicted_speed_kmh == 20.0


def test_interval_matches_reject_associated_track_without_valid_window_speed() -> None:
    match = build_interval_matches(
        [_interval_truth()],
        [_associated()],
        [_frame_report(11, 7, 50.0, physics_valid=False)],
        run_id="fixture-run",
    )[0]

    assert match.status is MatchStatus.UNMATCHED_TRUTH
    assert match.tracker_id == 7
    assert match.exclusion_reason == "no_valid_speed_in_window"


@pytest.mark.parametrize("associations", [[], [_associated("extra-truth")]])
def test_interval_matches_require_exact_frozen_association_coverage(
    associations: list[GroundTruthAssociation],
) -> None:
    with pytest.raises(ValueError, match="association coverage"):
        build_interval_matches(
            [_interval_truth()],
            associations,
            [],
            run_id="fixture-run",
        )


def test_interval_matches_reject_duplicate_associated_tracker_ids() -> None:
    truths = [_interval_truth(), _interval_truth("second-truth")]
    associations = [_associated(), _associated("second-truth")]

    with pytest.raises(ValueError, match="associated tracker_id must be one-to-one"):
        build_interval_matches(
            truths,
            associations,
            [],
            run_id="fixture-run",
        )


_ABLATION_PROFILES = ("baseline_regression", "kalman", "adaptive_fusion", "full")
_ABLATION_CLIPS = ("clip-a.mp4", "clip-b.mp4")
_ABLATION_HASH_SCALARS = {
    "observation_cache_hashes": "observation_cache_hash",
    "association_hashes": "association_hash",
}


def _write_ablation_run_set(tmp_path: Path) -> list[Path]:
    truths, predictions = _events()
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="fixture")
    observation_cache_hashes = {
        clip: f"{index + 11:064x}" for index, clip in enumerate(_ABLATION_CLIPS)
    }
    association_hashes = {
        clip: f"{index + 21:064x}" for index, clip in enumerate(_ABLATION_CLIPS)
    }
    shared_provenance = {
        "observation_cache_hashes": observation_cache_hashes,
        "observation_cache_hash": canonical_hash(observation_cache_hashes),
        "association_hashes": association_hashes,
        "association_hash": canonical_hash(association_hashes),
        "dataset_file_hashes": {
            clip: f"{index + 1:064x}" for index, clip in enumerate(_ABLATION_CLIPS)
        },
        "model_weights_hash": "a" * 64,
        "configuration_hash": "b" * 64,
    }
    run_dirs: list[Path] = []
    for profile_name in _ABLATION_PROFILES:
        run_dir = tmp_path / profile_name
        write_evidence_run(
            run_dir,
            truth_events=truths,
            matches=matches,
            profile=SpeedExperimentProfile.named(profile_name),
            provenance={
                "run_id": profile_name,
                **shared_provenance,
            },
        )
        run_dirs.append(run_dir)
    return run_dirs


def _read_run_manifest(run_dir: Path) -> dict[str, object]:
    payload = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _write_run_manifest(run_dir: Path, manifest: dict[str, object]) -> None:
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_hashed_run_json(run_dir: Path, name: str, payload: dict[str, object]) -> None:
    path = run_dir / name
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = _read_run_manifest(run_dir)
    output_hashes = manifest["output_file_hashes"]
    assert isinstance(output_hashes, dict)
    output_hashes[name] = sha256_file(path)
    _write_run_manifest(run_dir, manifest)


def test_ablation_export_requires_shared_observation_cache(tmp_path: Path) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)

    aggregate_ablation_runs(run_dirs, tmp_path / "aggregate")

    payload = json.loads((tmp_path / "aggregate" / "ablation.json").read_text())
    assert [row["profile"] for row in payload["runs"]] == [
        "baseline_regression",
        "kalman",
        "adaptive_fusion",
        "full",
    ]
    assert (tmp_path / "aggregate" / "tables" / "ablation_results.tex").exists()


@pytest.mark.parametrize("case", ["missing", "duplicate"])
def test_ablation_export_requires_each_fixed_profile_exactly_once(
    tmp_path: Path,
    case: str,
) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    selected_runs = run_dirs[:-1] if case == "missing" else [*run_dirs, run_dirs[-1]]

    with pytest.raises(ValueError, match="four fixed profiles"):
        aggregate_ablation_runs(selected_runs, tmp_path / "aggregate")


def test_ablation_export_rejects_manifest_ablation_profile_drift(tmp_path: Path) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    run_dir = run_dirs[0]
    ablation_path = run_dir / "ablation.json"
    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
    ablation["profile"] = "full"
    _write_hashed_run_json(run_dir, "ablation.json", ablation)

    with pytest.raises(ValueError, match="ablation.json profile"):
        aggregate_ablation_runs(run_dirs, tmp_path / "aggregate")


def test_ablation_export_uses_manifest_profile_when_metrics_contains_profile(
    tmp_path: Path,
) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    metrics_path = run_dirs[0] / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["profile"] = "full"
    _write_hashed_run_json(run_dirs[0], "metrics.json", metrics)

    aggregate_ablation_runs(run_dirs, tmp_path / "aggregate")

    payload = json.loads((tmp_path / "aggregate" / "ablation.json").read_text())
    assert [row["profile"] for row in payload["runs"]] == list(_ABLATION_PROFILES)


@pytest.mark.parametrize(
    "formal_state",
    [
        {
            "formal": True,
            "formal_finalized": False,
            "formal_status": "verified",
            "formal_verification_errors": [],
        },
        {
            "formal": True,
            "formal_finalized": True,
            "formal_status": "invalid",
            "formal_verification_errors": [],
        },
        {
            "formal": True,
            "formal_finalized": True,
            "formal_status": "verified",
            "formal_verification_errors": ["verification failed"],
        },
    ],
)
def test_ablation_export_rejects_unfinalized_or_invalid_formal_run(
    tmp_path: Path,
    formal_state: dict[str, object],
) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    manifest = _read_run_manifest(run_dirs[-1])
    manifest.update(formal_state)
    _write_run_manifest(run_dirs[-1], manifest)

    with pytest.raises(ValueError):
        aggregate_ablation_runs(run_dirs, tmp_path / "aggregate")


@pytest.mark.parametrize(
    ("field_name", "mutation"),
    [
        ("observation_cache_hashes", "missing"),
        ("observation_cache_hash", "missing"),
        ("association_hashes", "missing"),
        ("association_hash", "missing"),
        ("dataset_file_hashes", "missing"),
        ("model_weights_hash", "missing"),
        ("configuration_hash", "missing"),
        ("observation_cache_hashes", "not_mapping"),
        ("association_hashes", "not_mapping"),
        ("observation_cache_hash", "forged"),
        ("association_hash", "forged"),
        ("observation_cache_hashes", "missing_clip"),
        ("observation_cache_hashes", "extra_clip"),
        ("association_hashes", "missing_clip"),
        ("association_hashes", "extra_clip"),
        ("observation_cache_hashes", "drift"),
        ("association_hashes", "drift"),
        ("dataset_file_hashes", "drift"),
        ("model_weights_hash", "drift"),
        ("configuration_hash", "drift"),
    ],
)
def test_ablation_export_rejects_invalid_dataset_inputs(
    tmp_path: Path,
    field_name: str,
    mutation: str,
) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    targets = run_dirs[-1:] if mutation == "drift" else run_dirs
    for run_dir in targets:
        manifest = _read_run_manifest(run_dir)
        if mutation == "missing":
            manifest.pop(field_name)
        elif mutation == "not_mapping":
            manifest[field_name] = []
            manifest[_ABLATION_HASH_SCALARS[field_name]] = canonical_hash([])
        elif mutation == "forged":
            manifest[field_name] = "forged"
        else:
            value = manifest[field_name]
            if isinstance(value, dict):
                if mutation == "missing_clip":
                    value.pop(_ABLATION_CLIPS[-1])
                elif mutation == "extra_clip":
                    value["extra.mp4"] = "e" * 64
                else:
                    value[_ABLATION_CLIPS[0]] = "f" * 64
                scalar_field = _ABLATION_HASH_SCALARS.get(field_name)
                if scalar_field is not None:
                    manifest[scalar_field] = canonical_hash(value)
            else:
                manifest[field_name] = "f" * 64
        _write_run_manifest(run_dir, manifest)

    with pytest.raises(ValueError):
        aggregate_ablation_runs(run_dirs, tmp_path / "aggregate")


@pytest.mark.parametrize(
    "field_name",
    [
        "dataset_file_hashes",
        "observation_cache_hashes",
        "association_hashes",
        "model_weights_hash",
        "configuration_hash",
    ],
)
@pytest.mark.parametrize(
    "invalid_digest",
    [1, True, 1.0, "arbitrary", "A" * 64, "a" * 63],
)
def test_ablation_export_rejects_invalid_input_hash(
    tmp_path: Path,
    field_name: str,
    invalid_digest: object,
) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    for run_dir in run_dirs:
        manifest = _read_run_manifest(run_dir)
        value = manifest[field_name]
        if isinstance(value, dict):
            value[_ABLATION_CLIPS[0]] = invalid_digest
            scalar_field = _ABLATION_HASH_SCALARS.get(field_name)
            if scalar_field is not None:
                manifest[scalar_field] = canonical_hash(value)
        else:
            manifest[field_name] = invalid_digest
        _write_run_manifest(run_dir, manifest)

    with pytest.raises(ValueError):
        aggregate_ablation_runs(run_dirs, tmp_path / "aggregate")


def test_ablation_export_reads_only_verified_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    source_metrics = run_dirs[0] / "metrics.json"
    original_verify_run = evidence_core.verify_run
    replaced = False

    def verify_then_replace_source(run_dir: Path, **kwargs: object) -> list[str]:
        nonlocal replaced
        errors = original_verify_run(run_dir, **kwargs)
        if not replaced:
            payload = json.loads(source_metrics.read_text(encoding="utf-8"))
            payload["matched_count"] = 999
            replacement = source_metrics.with_name(".metrics.json.replacement")
            replacement.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(replacement, source_metrics)
            replaced = True
        return errors

    monkeypatch.setattr(evidence_core, "verify_run", verify_then_replace_source)

    aggregate_ablation_runs(run_dirs, tmp_path / "aggregate")

    payload = json.loads((tmp_path / "aggregate" / "ablation.json").read_text())
    assert payload["runs"][0]["matched_count"] == 1


@pytest.mark.parametrize("file_name", ["metrics.json", "ablation.json"])
def test_ablation_export_rejects_nonformal_symlinked_input(
    tmp_path: Path,
    file_name: str,
) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    input_path = run_dirs[0] / file_name
    external_target = tmp_path / f"{file_name}.target"
    external_target.write_bytes(input_path.read_bytes())
    input_path.unlink()
    input_path.symlink_to(external_target)

    with pytest.raises(ValueError, match="symlink"):
        aggregate_ablation_runs(run_dirs, tmp_path / "aggregate")


def test_ablation_export_rejects_invalid_run(tmp_path: Path) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    (run_dirs[0] / "metrics.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid evidence run"):
        aggregate_ablation_runs(run_dirs, tmp_path / "aggregate")

    assert not (tmp_path / "aggregate").exists()


@pytest.mark.parametrize("failure_point", ["write", "render"])
def test_ablation_export_failure_leaves_no_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    output_dir = tmp_path / "aggregate"

    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(f"{failure_point} failed")

    target, attribute = (
        (evidence_core, "_write_json") if failure_point == "write" else (Figure, "savefig")
    )
    monkeypatch.setattr(target, attribute, fail)

    with pytest.raises(RuntimeError, match=f"{failure_point} failed"):
        aggregate_ablation_runs(run_dirs, output_dir)

    assert not output_dir.exists()
    assert not list(tmp_path.glob(".aggregate.*.part"))


def test_ablation_export_does_not_replace_concurrent_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dirs = _write_ablation_run_set(tmp_path)
    output_dir = tmp_path / "aggregate"
    original_savefig = Figure.savefig

    def save_then_create_output(self: Figure, *args: object, **kwargs: object) -> None:
        original_savefig(self, *args, **kwargs)
        output_dir.mkdir()

    monkeypatch.setattr(Figure, "savefig", save_then_create_output)

    with pytest.raises(ValueError, match="output already exists"):
        aggregate_ablation_runs(run_dirs, output_dir)

    assert output_dir.is_dir()
    assert not list(output_dir.iterdir())
    assert not list(tmp_path.glob(".aggregate.*.part"))


def _frame_report(
    frame_index: int,
    tracker_id: int,
    speed_kmh: float,
    *,
    physics_valid: bool = True,
    uncertainty: float | None = None,
    confidence: float | None = None,
    tracklet_parent_id: int | None = None,
    distance_band: str | None = None,
    occlusion_band: str | None = None,
) -> dict[str, object]:
    track: dict[str, object] = {
        "tracker_id": tracker_id,
        "speed_kmh": speed_kmh,
        "physics_valid": physics_valid,
    }
    if uncertainty is not None:
        track["speed_uncertainty_kmh"] = uncertainty
    if confidence is not None:
        track["speed_confidence"] = confidence
    if tracklet_parent_id is not None:
        track["tracklet_parent_id"] = tracklet_parent_id
    if distance_band is not None:
        track["distance_band"] = distance_band
    if occlusion_band is not None:
        track["occlusion_band"] = occlusion_band
    return {"frame_index": frame_index, "active_tracks": [track]}
