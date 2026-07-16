from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    MatchStatus,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
)
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.utfpr.metric_observation_cache.contracts import (
    MetricObservationCacheArtifact,
)


def test_controlled_validation_preserves_denominator_and_v2_strata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.metric_validation import runner

    fixture = _fixture(tmp_path)
    _patch_inputs(monkeypatch, runner, fixture)

    output_path = runner.run_frozen_set03_validation(fixture.repo_root)

    metrics = _read_json(output_path / "metrics.json")
    structure = _read_json(output_path / "structure_queue.json")
    stratified = _read_json(output_path / "stratified_metrics.json")
    calibration = _read_json(output_path / "interval_calibration.json")
    manifest = _read_json(output_path / "manifest.json")

    assert structure["eligible_truth_count"] == 2
    assert structure["frozen_associated_count"] == 2
    assert structure["structure_eligible_count"] == 2
    assert metrics["truth_count"] == 2
    assert metrics["matched_count"] == 2
    assert metrics["eligible_truth_coverage"] == 1.0
    assert metrics["rejection_rate"] == 0.0
    assert set(stratified["lane_id"]) == {"1"}
    assert "secret" not in stratified["lane_id"]
    assert calibration["profile"] == "baseline_regression"
    assert calibration["sample_count"] == 2
    assert calibration["validation_block_ids"] == [
        "Set03:000000-000060",
        "Set03:000060-000120",
    ]
    assert manifest["experiment_profile"] == "baseline_regression"
    assert manifest["candidate_config_sha256"] == fixture.candidate_sha256
    assert manifest["metric_cache_hash"] == fixture.metric_cache_hash
    assert manifest["model_name"] == "yolo11n.pt"
    assert manifest["model_weights_hash"] == "6" * 64
    assert manifest["structure_queue_hash"]
    assert manifest["calibration_input_hash"]
    assert set(manifest["output_file_hashes"]) == {
        "block_metrics.json",
        "interval_calibration.json",
        "match_results.jsonl",
        "metrics.json",
        "stratified_metrics.json",
        "structure_queue.json",
    }


def test_controlled_validation_revalidation_records_explicit_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.metric_validation import runner

    fixture = _fixture(tmp_path)
    _patch_inputs(monkeypatch, runner, fixture)
    output_path = fixture.repo_root / "outputs/set03-revalidation-v2"
    run_id = "utfpr-set03-baseline-revalidation-v2"
    command = (
        "PYTHONPATH=backend uv run --locked python -m "
        "ops.evidence.utfpr.metric_validation --repo-root "
        f"{fixture.repo_root} --output-dir {output_path} --run-id {run_id} --revalidation"
    )

    result = runner.run_frozen_set03_validation(
        fixture.repo_root,
        output_dir=output_path,
        run_id=run_id,
        revalidation=True,
        command=command,
    )

    manifest = _read_json(result / "manifest.json")
    assert result == output_path.resolve()
    assert manifest["output_path"] == str(output_path.resolve())
    assert manifest["run_id"] == run_id
    assert manifest["command"] == command
    assert manifest["revalidation"] is True
    assert manifest["candidate_config_path"] == str(
        (fixture.repo_root / "data/tests/utfpr_metric_algorithm_candidate_v1.yaml").resolve()
    )
    assert manifest["candidate_config_sha256"] == fixture.candidate_sha256


def test_controlled_validation_revalidation_rejects_output_outside_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.metric_validation import runner

    fixture = _fixture(tmp_path)
    monkeypatch.setattr(runner, "_FROZEN_CANDIDATE_SHA256", fixture.candidate_sha256)

    with pytest.raises(ValueError, match="inside the repository"):
        runner.run_frozen_set03_validation(
            fixture.repo_root,
            output_dir=tmp_path / "outside",
            run_id="set03-revalidation",
            revalidation=True,
        )


def test_controlled_validation_refuses_second_execution_before_input_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.metric_validation import runner

    fixture = _fixture(tmp_path)
    fixture.output_path.mkdir(parents=True)
    monkeypatch.setattr(runner, "_FROZEN_CANDIDATE_SHA256", fixture.candidate_sha256)

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("validation inputs must not be loaded for a repeated run")

    monkeypatch.setattr(runner, "load_truth_events_csv", forbidden)
    monkeypatch.setattr(runner, "load_metric_observation_cache", forbidden)

    with pytest.raises(FileExistsError, match="already exists"):
        runner.run_frozen_set03_validation(fixture.repo_root)


def test_fixed_denominator_counts_rejected_prediction_without_shrinking() -> None:
    from ops.evidence.utfpr.metric_validation.runner import _fixed_denominator_metrics

    matches = [
        SpeedGroundTruthMatch(
            run_id="run",
            status=MatchStatus.MATCHED,
            clip="clip",
            camera_id="camera",
            measurement_line="window",
            measurement_id="m1",
            tracker_id=1,
            gt_speed_kmh=10.0,
            predicted_speed_kmh=11.0,
            eligible_group="Set03",
        ),
        SpeedGroundTruthMatch(
            run_id="run",
            status=MatchStatus.UNMATCHED_TRUTH,
            clip="clip",
            camera_id="camera",
            measurement_line="window",
            measurement_id="m2",
            tracker_id=2,
            gt_speed_kmh=20.0,
            exclusion_reason="no_valid_speed_in_window",
            eligible_group="Set03",
        ),
    ]

    metrics = _fixed_denominator_metrics(matches, 2, {2: "mixed_lane"})

    assert metrics["common_cohort_count"] == 2
    assert metrics["prediction_success_count"] == 1
    assert metrics["prediction_rejected_count"] == 1
    assert metrics["prediction_failed_count"] == 0
    assert metrics["fixed_denominator_coverage"] == 0.5
    assert metrics["prediction_rejection_reason_counts"] == {"mixed_lane": 1}


class _Fixture:
    def __init__(
        self,
        *,
        repo_root: Path,
        output_path: Path,
        candidate_sha256: str,
        truth_events: list[SpeedGroundTruthEvent],
        associations: list[GroundTruthAssociation],
        observations: tuple[MetricObservationV2, ...],
        metric_manifest: dict[str, object],
        point_calibration: dict[str, object],
        association_artifact_hash: str,
        metric_cache_hash: str,
    ) -> None:
        self.repo_root = repo_root
        self.output_path = output_path
        self.candidate_sha256 = candidate_sha256
        self.truth_events = truth_events
        self.associations = associations
        self.observations = observations
        self.metric_manifest = metric_manifest
        self.point_calibration = point_calibration
        self.association_artifact_hash = association_artifact_hash
        self.metric_cache_hash = metric_cache_hash


def _fixture(tmp_path: Path) -> _Fixture:
    repo_root = tmp_path / "repo"
    config_path = repo_root / "data/tests/utfpr_metric_algorithm_candidate_v1.yaml"
    truth_path = repo_root / "inputs/truth.csv"
    association_path = repo_root / "inputs/associations.csv"
    source_manifest_path = repo_root / "inputs/source_manifest.json"
    metric_cache_path = repo_root / "inputs/metric_cache"
    metric_manifest_path = metric_cache_path / "metric_cache_manifest.json"
    point_path = repo_root / "inputs/point_calibration.json"
    output_path = repo_root / "outputs/set03"
    for path, content in (
        (truth_path, b"truth fixture\n"),
        (association_path, b"association fixture\n"),
        (metric_manifest_path, b"{}\n"),
        (point_path, b"{}\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    metric_cache_hash = "3" * 64
    model_hash = "6" * 64
    source_manifest = {
        "observation_cache_hash": "8" * 64,
        "model_hash": model_hash,
        "detector_config": {
            "model_name": "yolo11n.pt",
            "confidence_threshold": 0.25,
            "allowed_class_ids": [2, 3, 5, 7],
        },
        "tracker_config": {"type": "ByteTrack", "frame_rate": 30.15},
    }
    source_manifest_path.write_text(
        json.dumps(source_manifest, sort_keys=True),
        encoding="utf-8",
    )
    source_manifest_sha256 = _sha256(source_manifest_path)
    metric_manifest_sha256 = _sha256(metric_manifest_path)
    point_sha256 = _sha256(point_path)
    association_artifact = "7" * 64

    config: dict[str, Any] = {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "selection_split": "Set01",
        "frozen_inputs": {
            "metric_observation_projection_hash": "2" * 64,
            "point_calibration_path": "inputs/point_calibration.json",
            "point_calibration_sha256": point_sha256,
            "point_calibration_hash": "1" * 64,
            "fps": 30.15,
        },
        "fixed_structure_conditions": {
            "min_samples": 8,
            "min_span_s": 0.4,
            "min_frame_coverage": 0.5,
            "max_source_frame_gap": 20,
        },
        "fixed_upstream_observations": {
            "detector_model": "yolo11n.pt",
            "detector_model_hash": model_hash,
            "detector_confidence_threshold": 0.25,
            "allowed_class_ids": [2, 3, 5, 7],
            "tracker": "ByteTrack",
            "fps": 30.15,
        },
        "selected_candidate": {
            "candidate_id": "baseline_regression",
            "profile": "baseline_regression",
            "q_low": 0.05,
            "velocity_initialization": "zero",
            "full_gap_fill_source_frames": 0,
            "nis_diagnostic_covariance_scale": 1.0,
        },
        "set03_validation": {
            "set_id": "Set03",
            "truth_events_path": "inputs/truth.csv",
            "truth_events_sha256": _sha256(truth_path),
            "associations_path": "inputs/associations.csv",
            "association_artifact_hash": association_artifact,
            "association_csv_sha256": _sha256(association_path),
            "source_observation_manifest_path": "inputs/source_manifest.json",
            "source_observation_manifest_sha256": source_manifest_sha256,
            "metric_cache_path": "inputs/metric_cache",
            "metric_cache_manifest_sha256": metric_manifest_sha256,
            "metric_cache_hash": metric_cache_hash,
            "eligible_truth_count": 2,
            "frozen_associated_count": 2,
            "execution_count": 1,
            "candidate_and_thresholds_must_remain_frozen": True,
            "output_path": "outputs/set03",
            "stratification": {
                "distance_thresholds_m": [8.424386653777736, 8.823666832684635],
                "track_age_thresholds_source_frames": [0.0, 4.0],
            },
            "interval_calibration": {
                "levels": [0.5, 0.9],
                "block_seconds": 60,
                "cluster_bootstrap_iterations": 10000,
                "cluster_bootstrap_seed": 0,
            },
        },
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    candidate_sha256 = _sha256(config_path)

    truth_events = [
        _truth("m1", tracker_id=1, frame_start=0, gt_speed_kmh=10.854),
        _truth("m2", tracker_id=2, frame_start=1810, gt_speed_kmh=21.708),
    ]
    associations = [
        _association("m1", 1),
        _association("m2", 2),
    ]
    observations = tuple(
        _observation(tracker_id=1, frame_index=frame, world_y=frame * 0.1) for frame in range(15)
    ) + tuple(
        _observation(
            tracker_id=2,
            frame_index=frame,
            world_y=(frame - 1810) * 0.2,
        )
        for frame in range(1810, 1825)
    )
    metric_manifest: dict[str, object] = {
        "metric_cache_hash": metric_cache_hash,
        "metric_observation_projection_hash": "2" * 64,
        "source_observation_cache_hash": source_manifest["observation_cache_hash"],
        "source_observation_manifest_sha256": source_manifest_sha256,
        "rows_hash": "4" * 64,
        "rows_sha256": "5" * 64,
        "observation_schema_version": 2,
        "speed_calibration_applied": False,
    }
    point_calibration: dict[str, object] = {
        "artifact_hash": "1" * 64,
        "fit": {
            "lane_affines": {"1": {"slope": 1.0, "offset": 0.0}},
        },
    }
    return _Fixture(
        repo_root=repo_root,
        output_path=output_path,
        candidate_sha256=candidate_sha256,
        truth_events=truth_events,
        associations=associations,
        observations=observations,
        metric_manifest=metric_manifest,
        point_calibration=point_calibration,
        association_artifact_hash=association_artifact,
        metric_cache_hash=metric_cache_hash,
    )


def _patch_inputs(monkeypatch: pytest.MonkeyPatch, runner: Any, fixture: _Fixture) -> None:
    monkeypatch.setattr(runner, "_FROZEN_CANDIDATE_SHA256", fixture.candidate_sha256)
    monkeypatch.setattr(runner, "load_truth_events_csv", lambda path: fixture.truth_events)
    monkeypatch.setattr(
        runner,
        "load_ground_truth_associations_csv",
        lambda path: fixture.associations,
    )
    monkeypatch.setattr(
        runner,
        "association_artifact_hash",
        lambda path: fixture.association_artifact_hash,
    )
    monkeypatch.setattr(
        runner,
        "load_ground_truth_association_manifest",
        lambda path: {
            "observation_cache_hash": fixture.metric_manifest["source_observation_cache_hash"]
        },
    )
    monkeypatch.setattr(
        runner,
        "load_metric_observation_cache",
        lambda path, expected_metric_cache_hash: MetricObservationCacheArtifact(
            observations=fixture.observations,
            manifest=fixture.metric_manifest,
        ),
    )
    monkeypatch.setattr(
        runner,
        "load_point_calibration_artifact",
        lambda path, expected_sha256, expected_artifact_hash: fixture.point_calibration,
    )
    monkeypatch.setattr(
        runner,
        "repository_provenance",
        lambda *args, **kwargs: {
            "git_commit": "9" * 40,
            "git_dirty": False,
            "dependency_lock_hash": "a" * 64,
            "configuration_hash": fixture.candidate_sha256,
            "dataset_file_hashes": {},
            "model_name": None,
            "model_weights_hash": None,
            "observation_cache_hash": fixture.metric_cache_hash,
            "command": "fixture",
            "random_seed": 0,
        },
    )


def _truth(
    measurement_id: str,
    *,
    tracker_id: int,
    frame_start: int,
    gt_speed_kmh: float,
) -> SpeedGroundTruthEvent:
    del tracker_id
    return SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="Set03_video01.h264",
        camera_id="utfpr_set03",
        measurement_id=measurement_id,
        measurement_line="radar_window",
        lane_id="secret",
        timestamp_s=None,
        frame_index=frame_start + 7,
        class_name="car",
        gt_speed_kmh=gt_speed_kmh,
        source="radar",
        confidence=1.0,
        frame_start=frame_start,
        frame_end=frame_start + 14,
        eligible_group="Set03",
    )


def _association(measurement_id: str, tracker_id: int) -> GroundTruthAssociation:
    return GroundTruthAssociation(
        dataset_id="utfpr",
        clip="Set03_video01.h264",
        camera_id="utfpr_set03",
        measurement_id=measurement_id,
        status=AssociationStatus.ASSOCIATED,
        tracker_id=tracker_id,
        spatial_compatible=True,
        temporal_overlap_frames=15,
    )


def _observation(*, tracker_id: int, frame_index: int, world_y: float) -> MetricObservationV2:
    return MetricObservationV2.from_mapping(
        {
            "schema_version": 2,
            "frame_index": frame_index,
            "timestamp_s": frame_index / 30.15,
            "tracker_id": tracker_id,
            "component_id": tracker_id,
            "class_id": 2,
            "bbox_xyxy": [100.0, 80.0, 140.0, 120.0],
            "detection_confidence": 0.8,
            "ground_contact_point_px": [120.0, 120.0],
            "ground_contact_source": "bbox_bottom",
            "ground_contact_sigma_px": [1.0, 1.0],
            "world_point_m": [3.0, world_y],
            "world_covariance_m2": [[0.04, 0.0], [0.0, 0.09]],
            "lane_id": "1",
            "auxiliary_velocity_mps": None,
            "auxiliary_velocity_covariance_m2ps2": None,
            "auxiliary_velocity_confidence": None,
        }
    )


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
