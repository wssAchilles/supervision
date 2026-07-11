from __future__ import annotations

import csv
import json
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
from ops.evidence.core import (
    EvidenceAcceptancePolicy,
    aggregate_ablation_runs,
    canonical_hash,
    export_thesis_results,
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
from ops.evidence.replay import replay_observations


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
        measurement_line="radar_window",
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
        measurement_line="radar_window",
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


def test_ablation_export_requires_shared_observation_cache(tmp_path: Path) -> None:
    truths, predictions = _events()
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="fixture")
    run_dirs = []
    for profile_name in ("baseline_regression", "kalman", "adaptive_fusion", "full"):
        run_dir = tmp_path / profile_name
        write_evidence_run(
            run_dir,
            truth_events=truths,
            matches=matches,
            profile=SpeedExperimentProfile.named(profile_name),
            provenance={
                "run_id": profile_name,
                "observation_cache_hash": "same-cache",
            },
        )
        run_dirs.append(run_dir)

    aggregate_ablation_runs(run_dirs, tmp_path / "aggregate")

    payload = json.loads((tmp_path / "aggregate" / "ablation.json").read_text())
    assert [row["profile"] for row in payload["runs"]] == [
        "baseline_regression",
        "kalman",
        "adaptive_fusion",
        "full",
    ]
    assert (tmp_path / "aggregate" / "tables" / "ablation_results.tex").exists()


def test_ablation_export_rejects_missing_profiles(tmp_path: Path) -> None:
    truths, predictions = _events()
    matches = SpeedGroundTruthMatcher().match(truths, predictions, run_id="fixture")
    run_dir = tmp_path / "full"
    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=SpeedExperimentProfile.default(),
        provenance={"run_id": "full", "observation_cache_hash": "same-cache"},
    )

    with pytest.raises(ValueError, match="four fixed profiles"):
        aggregate_ablation_runs([run_dir], tmp_path / "aggregate")
