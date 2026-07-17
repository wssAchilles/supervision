from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from dataclasses import replace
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
from domain.speed.interval_calibration import IntervalCalibration
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.evaluation_queue import (
    build_structure_evaluation_queue,
    freeze_association_windows,
)
from ops.evidence.utfpr.metric_observation_cache.contracts import (
    MetricObservationCacheArtifact,
)


def test_stage_isolated_candidate_uses_new_frozen_output_contract() -> None:
    config_path = (
        Path(__file__).resolve().parents[6] / "data/tests/utfpr_stage_isolated_candidate_v1.yaml"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["schema_version"] == 2
    validation = config["set03_validation"]
    assert validation["output_path"] == (
        "data/outputs/evidence/utfpr/set03_stage_isolated_validation_v1"
    )
    assert validation["output_path"] not in {
        "data/outputs/evidence/utfpr/set03_metric_validation_v1",
        "data/outputs/evidence/utfpr/set03_metric_validation_v3",
    }
    assert (
        validation["eligible_truth_count"],
        validation["frozen_associated_count"],
        validation["structure_eligible_count"],
    ) == (409, 256, 239)
    assert validation["measurement_ids_hash"] == (
        "6d37078ff748a94de2b2482ade9e20f261a1012efd31b971b383962c865e4a17"
    )
    assert validation["structure_queue_hash"] == (
        "52f81f089038119176aba98edd585020135984a59bcab2d5ec8b4bec6395c458"
    )
    set01_freeze = config["set01_freeze"]
    assert set01_freeze["structure_measurement_ids_hash"] == (
        "fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214"
    )
    assert "structure_queue_hash" not in set01_freeze


def test_controlled_validation_preserves_denominator_and_v2_strata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.metric_validation import runner

    fixture = _fixture(tmp_path)
    _patch_inputs(monkeypatch, runner, fixture)
    replay = runner.replay_metric_observations_v2
    build_metrics = runner.build_match_metrics
    calibrations: list[IntervalCalibration] = []

    def replay_with_frozen_policy(*args: object, **kwargs: object) -> object:
        assert kwargs.get("speed_source_policy") == "raw_position"
        return replay(*args, **kwargs)

    def forbidden_set03_fit(*args: object, **kwargs: object) -> object:
        raise AssertionError("Set03 truth must not fit interval calibration")

    def build_metrics_with_frozen_calibration(
        matches: object,
        *,
        interval_calibration: IntervalCalibration,
    ) -> object:
        calibrations.append(interval_calibration)
        return build_metrics(matches, interval_calibration=interval_calibration)

    monkeypatch.setattr(runner, "replay_metric_observations_v2", replay_with_frozen_policy)
    monkeypatch.setattr(runner, "build_match_metrics", build_metrics_with_frozen_calibration)
    monkeypatch.setattr(
        runner,
        "build_set03_calibration_blocks",
        forbidden_set03_fit,
        raising=False,
    )
    monkeypatch.setattr(
        runner,
        "fit_interval_calibration_for_profile",
        forbidden_set03_fit,
        raising=False,
    )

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
    assert calibration["training_split"] == "Set01"
    assert calibration["application_split"] == "Set03"
    assert calibration["same_split_calibration"] is False
    assert calibration["calibration"] == {"p50_radius": 0.05, "p90_radius": 0.12}
    assert len(calibrations) >= 6
    assert all(value is calibrations[0] for value in calibrations)
    assert manifest["experiment_profile"] == "baseline_regression"
    assert manifest["controlled_revalidation"] is True
    assert manifest["candidate_config_sha256"] == fixture.candidate_sha256
    assert manifest["metric_cache_hash"] == fixture.metric_cache_hash
    assert manifest["model_name"] == "yolo11n.pt"
    assert manifest["model_weights_hash"] == "6" * 64
    assert manifest["structure_queue_hash"]
    assert manifest["calibration_input_hash"]
    config = yaml.safe_load(
        (fixture.repo_root / "data/tests/utfpr_stage_isolated_candidate_v1.yaml").read_text(
            encoding="utf-8"
        )
    )
    set01_freeze = config["set01_freeze"]
    speed_lineage = config["speed_lineage"]
    assert manifest["candidate_config_hash"] == canonical_hash(config)
    assert manifest["set01_manifest_sha256"] == set01_freeze["manifest_sha256"]
    assert manifest["set01_git_commit"] == set01_freeze["git_commit"]
    assert (
        manifest["uncertainty_calibration_sha256"],
        manifest["uncertainty_calibration_hash"],
    ) == (
        set01_freeze["uncertainty_calibration_sha256"],
        set01_freeze["uncertainty_calibration_hash"],
    )
    assert (
        manifest["baseline_calibration_hash"],
        manifest["baseline_calibration_input_hash"],
    ) == (
        set01_freeze["baseline_calibration_hash"],
        set01_freeze["baseline_calibration_input_hash"],
    )
    assert manifest["speed_lineage_schema_version"] == 1
    assert manifest["stage_boundary_contract_hash"] == speed_lineage["stage_boundary_contract_hash"]
    assert manifest["speed_source_policy"] == {"baseline_regression": "raw_position"}
    assert manifest["speed_source_policy_hash"] == speed_lineage["speed_source_policy_hash"]
    assert manifest["candidate_final_speed_source"] == "raw_position"
    assert manifest["uncertainty_model_id"] == speed_lineage["uncertainty_model_id"]
    assert manifest["uncertainty_formula_hash"] == speed_lineage["uncertainty_formula_hash"]
    assert (
        manifest["set01_association_artifact_hash"],
        manifest["set01_structure_measurement_ids_hash"],
        manifest["set01_metric_cache_hash"],
    ) == ("d" * 64, "a" * 64, "e" * 64)
    assert (
        manifest["set03_association_artifact_hash"],
        manifest["set03_structure_queue_hash"],
        manifest["set03_metric_cache_hash"],
    ) == (
        fixture.association_artifact_hash,
        structure["structure_queue_hash"],
        fixture.metric_cache_hash,
    )
    assert manifest["model_weights_hash"] == "6" * 64
    assert manifest["point_calibration_hash"] == "1" * 64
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
    output_path = fixture.output_path
    run_id = "utfpr-set03-baseline-revalidation-v2"
    assert (
        runner.main(
            [
                "--repo-root",
                str(fixture.repo_root),
                "--run-id",
                run_id,
            ]
        )
        == 0
    )
    result = output_path.resolve()

    manifest = _read_json(result / "manifest.json")
    assert result == output_path.resolve()
    assert manifest["output_path"] == str(output_path.resolve())
    assert manifest["run_id"] == run_id
    assert "--revalidation" not in manifest["command"]
    assert "revalidation" not in manifest
    assert manifest["controlled_revalidation"] is True
    assert manifest["candidate_config_path"] == str(
        (fixture.repo_root / "data/tests/utfpr_stage_isolated_candidate_v1.yaml").resolve()
    )
    assert manifest["candidate_config_sha256"] == fixture.candidate_sha256


def test_controlled_validation_cli_and_repository_scope_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.metric_validation import runner

    scoped_repository_state = runner._scoped_repository_state
    fixture = _fixture(tmp_path)
    _patch_inputs(monkeypatch, runner, fixture)

    assert "output_dir" not in inspect.signature(runner.run_frozen_set03_validation).parameters
    with pytest.raises(SystemExit):
        runner.main(
            [
                "--repo-root",
                str(fixture.repo_root),
                "--output-dir",
                str(tmp_path / "outside"),
            ]
        )

    commands: list[tuple[str, ...]] = []
    subprocess_kwargs: list[dict[str, object]] = []
    monkeypatch.setenv("GIT_DIR", "/hostile/git-dir")
    monkeypatch.setenv("GIT_WORK_TREE", "/hostile/work-tree")
    monkeypatch.setenv("GIT_INDEX_FILE", "/hostile/index")

    def clean_git(
        command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        commands.append(tuple(command))
        subprocess_kwargs.append(kwargs)
        stdout = "9" * 40 + "\n" if command[1:3] == ["rev-parse", "HEAD"] else ""
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(runner.subprocess, "run", clean_git)
    assert scoped_repository_state(fixture.repo_root) == {
        "git_commit": "9" * 40,
        "git_dirty": False,
    }
    assert not any("status" in command for command in commands)
    assert len(subprocess_kwargs) == 3
    for kwargs in subprocess_kwargs:
        assert kwargs["cwd"] == fixture.repo_root
        git_env = kwargs["env"]
        assert isinstance(git_env, dict)
        assert not any(key.startswith("GIT_") for key in git_env)
    diff_index = next(command for command in commands if "diff-index" in command)
    ls_files = next(command for command in commands if "ls-files" in command)
    for command in (diff_index, ls_files):
        pathspec = command[command.index("--") + 1 :]
        assert "." not in pathspec
        assert not any(
            forbidden in part
            for part in pathspec
            for forbidden in (
                "Set02",
                "Set04",
                "Set05",
                "data/cache",
                "data/outputs",
                "data/uploads",
            )
        )
        assert {"backend", "frontend", "docs", "prompt", "data/tests"}.issubset(pathspec)

    def dirty_git(
        command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        del kwargs
        stdout = "9" * 40 + "\n" if command[1:3] == ["rev-parse", "HEAD"] else ""
        return subprocess.CompletedProcess(
            command,
            1 if "diff-index" in command else 0,
            stdout=stdout,
            stderr="",
        )

    monkeypatch.setattr(runner.subprocess, "run", dirty_git)
    assert scoped_repository_state(fixture.repo_root)["git_dirty"] is True
    monkeypatch.setattr(
        runner,
        "_scoped_repository_state",
        lambda root: {"git_commit": "9" * 40, "git_dirty": True},
    )
    with pytest.raises(RuntimeError, match="clean Git worktree"):
        runner.run_frozen_set03_validation(fixture.repo_root)

    def failed_git(
        command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        del kwargs
        if command[1:3] == ["rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout="9" * 40 + "\n",
                stderr="",
            )
        return subprocess.CompletedProcess(command, 2, stdout="", stderr="failure")

    monkeypatch.setattr(runner.subprocess, "run", failed_git)
    with pytest.raises(RuntimeError, match="git diff-index"):
        scoped_repository_state(fixture.repo_root)


def test_controlled_validation_refuses_second_execution_before_input_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.metric_validation import runner

    fixture = _fixture(tmp_path)
    fixture.output_path.mkdir(parents=True)
    _patch_inputs(monkeypatch, runner, fixture)

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("validation inputs must not be loaded for a repeated run")

    monkeypatch.setattr(runner, "load_truth_events_csv", forbidden)
    monkeypatch.setattr(runner, "load_metric_observation_cache", forbidden)
    monkeypatch.setattr(runner, "_load_set01_freeze", forbidden, raising=False)

    with pytest.raises(FileExistsError, match="already exists"):
        runner.run_frozen_set03_validation(fixture.repo_root)


def test_tampered_set01_uncertainty_is_rejected_before_set03_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.metric_validation import runner

    fixture = _fixture(tmp_path)
    _patch_inputs(monkeypatch, runner, fixture)
    uncertainty_path = fixture.repo_root / "inputs/set01/uncertainty_calibration.json"
    uncertainty_path.write_text("{}\n", encoding="utf-8")

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("Set03 inputs must not load before Set01 freeze validation")

    monkeypatch.setattr(runner, "load_truth_events_csv", forbidden)
    monkeypatch.setattr(runner, "load_metric_observation_cache", forbidden)

    with pytest.raises(ValueError, match="Set01 uncertainty calibration SHA256"):
        runner.run_frozen_set03_validation(fixture.repo_root)


def test_policy_source_and_invalid_replay_lineage_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.metric_validation import runner

    fixture = _fixture(tmp_path)
    _patch_inputs(monkeypatch, runner, fixture)
    config_path = fixture.repo_root / "data/tests/utfpr_stage_isolated_candidate_v1.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    expected_formula_hash = config["speed_lineage"]["uncertainty_formula_hash"]
    config["speed_lineage"]["uncertainty_formula_hash"] = "0" * 64
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(runner, "_FROZEN_CANDIDATE_SHA256", _sha256(config_path))

    with pytest.raises(ValueError, match="runtime uncertainty contract"):
        runner.run_frozen_set03_validation(fixture.repo_root)

    config["speed_lineage"]["uncertainty_formula_hash"] = expected_formula_hash
    policy = {"baseline_regression": "filtered_velocity"}
    config["speed_lineage"]["speed_source_policy"] = policy
    config["speed_lineage"]["speed_source_policy_hash"] = canonical_hash(policy)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(runner, "_FROZEN_CANDIDATE_SHA256", _sha256(config_path))

    with pytest.raises(ValueError, match="speed source policy"):
        runner.run_frozen_set03_validation(fixture.repo_root)

    replay = runner.replay_metric_observations_v2
    captured_policy: list[str] = []

    def replay_with_invalid_lineage(*args: object, **kwargs: object) -> object:
        captured_policy.append(str(kwargs["speed_source_policy"]))
        kwargs["speed_source_policy"] = "raw_position"
        result = replay(*args, **kwargs)
        return replace(result, speed_lineage_schema_version=2)

    monkeypatch.setattr(runner, "_validate_protocol", lambda *args: None)
    monkeypatch.setattr(runner, "replay_metric_observations_v2", replay_with_invalid_lineage)

    with pytest.raises(ValueError, match="speed lineage schema"):
        runner.run_frozen_set03_validation(fixture.repo_root)
    assert captured_policy == ["filtered_velocity"]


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

    metrics = _fixed_denominator_metrics(
        matches,
        2,
        {2: "mixed_lane"},
        IntervalCalibration(p50_radius=0.05, p90_radius=0.12),
    )

    assert metrics["common_cohort_count"] == 2
    assert metrics["prediction_success_count"] == 1
    assert metrics["prediction_rejected_count"] == 1
    assert metrics["prediction_failed_count"] == 0
    assert metrics["fixed_denominator_coverage"] == 0.5
    assert metrics["prediction_rejection_reason_counts"] == {"mixed_lane": 1}


def test_block_and_stratified_metrics_preserve_rejected_prediction(
    tmp_path: Path,
) -> None:
    from ops.evidence.utfpr.metric_validation.runner import (
        _block_metrics,
        _stratified_metrics,
    )

    fixture = _fixture(tmp_path)
    queue = build_structure_evaluation_queue(
        freeze_association_windows(fixture.truth_events, fixture.associations),
        fixture.observations,
    )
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
    rejected_trackers = {2: "mixed_lane"}
    calibration = IntervalCalibration(p50_radius=0.05, p90_radius=0.12)

    block_payload = _block_metrics(
        matches,
        queue,
        30.15,
        rejected_trackers,
        calibration,
    )
    rejected_block = block_payload["blocks"]["Set03:000060-000120"]
    assert rejected_block["common_cohort_count"] == 1
    assert rejected_block["prediction_rejected_count"] == 1
    assert rejected_block["prediction_failed_count"] == 0
    assert rejected_block["prediction_rejection_reason_counts"] == {"mixed_lane": 1}
    matched_block = block_payload["blocks"]["Set03:000000-000060"]
    assert matched_block["prediction_rejected_count"] == 0
    assert matched_block["prediction_rejection_reason_counts"] == {}

    strata = {
        "m1": {"lane_id": "1", "distance": "low_y", "track_age": "new"},
        "m2": {"lane_id": "1", "distance": "high_y", "track_age": "mature"},
    }
    stratified_payload = _stratified_metrics(
        matches,
        strata,
        2,
        rejected_trackers,
        calibration,
    )
    rejected_stratum = stratified_payload["distance"]["high_y"]
    assert rejected_stratum["common_cohort_count"] == 1
    assert rejected_stratum["prediction_rejected_count"] == 1
    assert rejected_stratum["prediction_failed_count"] == 0
    assert rejected_stratum["prediction_rejection_reason_counts"] == {"mixed_lane": 1}
    assert stratified_payload["distance"]["low_y"]["prediction_rejection_reason_counts"] == {}
    assert sum(row["common_cohort_count"] for row in stratified_payload["distance"].values()) == 2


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
    config_path = repo_root / "data/tests/utfpr_stage_isolated_candidate_v1.yaml"
    truth_path = repo_root / "inputs/truth.csv"
    association_path = repo_root / "inputs/associations.csv"
    source_manifest_path = repo_root / "inputs/source_manifest.json"
    metric_cache_path = repo_root / "inputs/metric_cache"
    metric_manifest_path = metric_cache_path / "metric_cache_manifest.json"
    point_path = repo_root / "inputs/point_calibration.json"
    set01_manifest_path = repo_root / "inputs/set01/manifest.json"
    uncertainty_path = repo_root / "inputs/set01/uncertainty_calibration.json"
    ledger_path = repo_root / "inputs/set01/ledger.json"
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

    set01_measurement_ids_hash = "a" * 64
    baseline_calibration_input_hash = "b" * 64
    candidate_grid_hash = "c" * 64
    full_fit = {
        "application_split": "Set03",
        "calibration": {"p50_radius": 0.05, "p90_radius": 0.12},
        "profile": "baseline_regression",
        "same_split_application": "forbidden",
        "sample_count": 72,
        "training_split": "Set01",
    }
    baseline_calibration_hash = canonical_hash(
        {
            "candidate_id": "baseline_regression",
            "measurement_ids_hash": set01_measurement_ids_hash,
            "calibration_input_hash": baseline_calibration_input_hash,
            "full_fit": full_fit,
        }
    )
    uncertainty = {
        "candidates": {
            "baseline_regression": {
                "calibration_hash": baseline_calibration_hash,
                "calibration_input_hash": baseline_calibration_input_hash,
                "full_fit": full_fit,
                "measurement_ids_hash": set01_measurement_ids_hash,
                "profile": "baseline_regression",
            }
        }
    }
    uncertainty["artifact_hash"] = canonical_hash(uncertainty)
    _write_json(uncertainty_path, uncertainty)
    uncertainty_sha256 = _sha256(uncertainty_path)
    set01_git_commit = "9" * 40
    set01_manifest = {
        "schema_version": 2,
        "git_commit": set01_git_commit,
        "uncertainty_calibration_sha256": uncertainty_sha256,
        "uncertainty_calibration_hash": uncertainty["artifact_hash"],
        "speed_lineage_schema_version": 1,
        "stage_boundary_contract_hash": (
            "bd3255795e48487bc64bbeba23879789c94fff26a56f383afb15f192e1e96722"
        ),
        "uncertainty_model_id": "offline_covariance_delta_method_stage_support_v1",
        "uncertainty_formula_hash": (
            "483f1033c4aed6dd80c226035286c5b377e91e5f4064ef83a0b5ef5b93b58de3"
        ),
        "source_hashes": {
            "association_artifact_hash": "d" * 64,
            "metric_cache_hash": "e" * 64,
            "point_calibration_hash": "1" * 64,
        },
        "queue": {"measurement_ids_hash": set01_measurement_ids_hash},
        "model_weights_hash": model_hash,
        "point_calibration_hash": "1" * 64,
        "local_asset_receipt_sha256": "f" * 64,
    }
    _write_json(set01_manifest_path, set01_manifest)
    ledger = {
        "candidate_grid_hash": candidate_grid_hash,
        "development_recommendation": "baseline_regression",
        "existing_formal_selection": "baseline_regression",
        "queue_measurement_ids_hash": set01_measurement_ids_hash,
        "metric_cache_hash": "e" * 64,
        "point_calibration_hash": "1" * 64,
    }
    _write_json(ledger_path, ledger)

    config: dict[str, Any] = {
        "schema_version": 2,
        "dataset_id": "utfpr",
        "selection_split": "Set01",
        "set01_freeze": {
            "manifest_path": "inputs/set01/manifest.json",
            "manifest_sha256": _sha256(set01_manifest_path),
            "git_commit": set01_git_commit,
            "uncertainty_calibration_path": "inputs/set01/uncertainty_calibration.json",
            "uncertainty_calibration_sha256": uncertainty_sha256,
            "uncertainty_calibration_hash": uncertainty["artifact_hash"],
            "ledger_path": "inputs/set01/ledger.json",
            "ledger_sha256": _sha256(ledger_path),
            "candidate_grid_hash": candidate_grid_hash,
            "baseline_calibration_hash": baseline_calibration_hash,
            "baseline_calibration_input_hash": baseline_calibration_input_hash,
            "baseline_interval_calibration": full_fit["calibration"],
            "association_artifact_hash": "d" * 64,
            "structure_measurement_ids_hash": set01_measurement_ids_hash,
            "metric_cache_hash": "e" * 64,
            "point_calibration_hash": "1" * 64,
            "model_weights_hash": model_hash,
            "local_asset_receipt_sha256": "f" * 64,
        },
        "speed_lineage": {
            "speed_lineage_schema_version": 1,
            "stage_boundary_contract_hash": (
                "bd3255795e48487bc64bbeba23879789c94fff26a56f383afb15f192e1e96722"
            ),
            "speed_source_policy": {"baseline_regression": "raw_position"},
            "speed_source_policy_hash": canonical_hash({"baseline_regression": "raw_position"}),
            "candidate_final_speed_source": "raw_position",
            "uncertainty_model_id": "offline_covariance_delta_method_stage_support_v1",
            "uncertainty_formula_hash": (
                "483f1033c4aed6dd80c226035286c5b377e91e5f4064ef83a0b5ef5b93b58de3"
            ),
        },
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
            "structure_eligible_count": 2,
            "measurement_ids_hash": "pending",
            "structure_queue_hash": "pending",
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
    queue = build_structure_evaluation_queue(
        freeze_association_windows(truth_events, associations),
        observations,
    )
    queue_payload: dict[str, Any] = {
        "eligible_truth_count": queue.eligible_truth_count,
        "frozen_associated_count": queue.frozen_associated_count,
        "structure_eligible_count": queue.structure_eligible_count,
        "fixed_conditions": dict(queue.fixed_conditions),
        "measurement_ids": [window.measurement_id for window in queue.eligible_windows],
        "measurement_ids_hash": queue.measurement_ids_hash,
        "exclusion_counts": queue.exclusion_counts,
        "exclusions": [],
    }
    queue_payload["structure_queue_hash"] = canonical_hash(queue_payload)
    validation = config["set03_validation"]
    assert isinstance(validation, dict)
    validation["measurement_ids_hash"] = queue.measurement_ids_hash
    validation["structure_queue_hash"] = queue_payload["structure_queue_hash"]
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    candidate_sha256 = _sha256(config_path)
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
    monkeypatch.setattr(
        runner,
        "_CANDIDATE_PATH",
        Path("data/tests/utfpr_stage_isolated_candidate_v1.yaml"),
    )
    monkeypatch.setattr(runner, "_FROZEN_CANDIDATE_SHA256", fixture.candidate_sha256)
    monkeypatch.setattr(
        runner,
        "_scoped_repository_state",
        lambda root: {"git_commit": "9" * 40, "git_dirty": False},
        raising=False,
    )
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

    def provenance(*args: object, **kwargs: object) -> dict[str, object]:
        del args
        repository_state = kwargs.get("repository_state")
        state = repository_state if isinstance(repository_state, dict) else {}
        return {
            "git_commit": state.get("git_commit", "9" * 40),
            "git_dirty": state.get("git_dirty", False),
            "dependency_lock_hash": "a" * 64,
            "configuration_hash": fixture.candidate_sha256,
            "dataset_file_hashes": {},
            "model_name": None,
            "model_weights_hash": None,
            "observation_cache_hash": fixture.metric_cache_hash,
            "command": "fixture",
            "random_seed": 0,
        }

    monkeypatch.setattr(runner, "repository_provenance", provenance)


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


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
