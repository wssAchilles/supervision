from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shlex
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from domain.speed.evidence import (
    MatchStatus,
    SpeedExperimentProfile,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
    build_match_metrics,
)
from domain.speed.interval_calibration import (
    IntervalCalibration,
)
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.uncertainty_propagation import (
    UNCERTAINTY_FORMULA_HASH,
    UNCERTAINTY_MODEL_ID,
)

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_truth_events_csv,
    repository_provenance,
    sha256_file,
)
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.replay import build_interval_matches
from ops.evidence.utfpr.evaluation_queue import (
    StructureEvaluationQueue,
    build_structure_evaluation_queue,
    freeze_association_windows,
)
from ops.evidence.utfpr.metric_observation_cache import load_metric_observation_cache
from ops.evidence.utfpr.metric_replay import (
    MetricReplayTuning,
    replay_metric_observations_v2,
)
from ops.evidence.utfpr.tuning_run.point_calibration import (
    load_point_calibration_artifact,
)

_REPO_ROOT = Path(__file__).resolve().parents[5]
_CANDIDATE_PATH = Path("data/tests/utfpr_stage_isolated_candidate_v1.yaml")
_FROZEN_CANDIDATE_SHA256 = "54c89b1039667ea026f39261fa9fc03d34556be335f54d50dbe0180fbbe27041"
_RUN_ID = "utfpr-set03-stage-isolated-validation-v1"
_COMMAND = "python -m ops.evidence.utfpr.metric_validation"
_SCOPED_REPOSITORY_PATHS = (
    "backend",
    "frontend",
    "docs",
    "prompt",
    "data/tests",
    ".claude",
    ".codex",
    ".superpowers",
    "AGENTS.md",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "docker-compose.yml",
    "Dockerfile",
    ".gitignore",
    ".python-version",
)


def run_frozen_set03_validation(
    repo_root: Path,
    *,
    run_id: str | None = None,
    command: str | None = None,
) -> Path:
    root = repo_root.resolve()
    config_path = root / _CANDIDATE_PATH
    config = _load_frozen_candidate(config_path)
    set01_freeze = _mapping(config, "set01_freeze")
    speed_lineage = _mapping(config, "speed_lineage")
    frozen_inputs = _mapping(config, "frozen_inputs")
    selected = _mapping(config, "selected_candidate")
    validation = _mapping(config, "set03_validation")
    upstream = _mapping(config, "fixed_upstream_observations")
    _validate_protocol(config, selected, validation, upstream, speed_lineage)

    output_path = _repo_path(root, validation, "output_path")
    effective_run_id = _RUN_ID if run_id is None else _validate_run_id(run_id)
    effective_command = _COMMAND if command is None else _validate_command(command)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"controlled Set03 output already exists: {output_path}")

    initial_repository_state = _scoped_repository_state(root)
    initial_state = repository_provenance(
        root,
        config=config,
        include_asset_hashes=False,
        repository_state=initial_repository_state,
    )
    if initial_state.get("git_dirty") is not False:
        raise RuntimeError("controlled Set03 validation requires a clean Git worktree")

    frozen_set01 = _load_set01_freeze(root, set01_freeze, speed_lineage)
    interval_calibration = frozen_set01["interval_calibration"]
    if not isinstance(interval_calibration, IntervalCalibration):
        raise TypeError("Set01 freeze returned an invalid interval calibration")

    paths = _input_paths(root, frozen_inputs, validation)
    _verify_input_files(paths, frozen_inputs, validation)
    source_manifest = _json_mapping(paths["source_observation_manifest"])
    _validate_upstream_manifest(source_manifest, upstream)

    metric_cache_hash = _sha256_text(validation, "metric_cache_hash")
    metric_artifact = load_metric_observation_cache(
        paths["metric_cache"],
        expected_metric_cache_hash=metric_cache_hash,
    )
    metric_manifest = dict(metric_artifact.manifest)
    _validate_metric_manifest(metric_manifest, frozen_inputs, validation, source_manifest)

    association_hash = association_artifact_hash(paths["associations"])
    if association_hash != _sha256_text(validation, "association_artifact_hash"):
        raise ValueError("Set03 association artifact hash differs from frozen candidate")
    association_manifest = load_ground_truth_association_manifest(paths["associations"])
    if association_manifest.get("observation_cache_hash") != metric_manifest.get(
        "source_observation_cache_hash"
    ):
        raise ValueError("Set03 association and metric cache source hashes differ")

    point_calibration = load_point_calibration_artifact(
        paths["point_calibration"],
        expected_sha256=_sha256_text(frozen_inputs, "point_calibration_sha256"),
        expected_artifact_hash=_sha256_text(frozen_inputs, "point_calibration_hash"),
    )
    lane_affines = _lane_affines(point_calibration)

    truths = load_truth_events_csv(paths["truth_events"])
    associations = load_ground_truth_associations_csv(paths["associations"])
    frozen = freeze_association_windows(truths, associations)
    queue = build_structure_evaluation_queue(frozen, metric_artifact.observations)
    _validate_queue_counts(queue, validation)
    queue_payload = _structure_queue_payload(queue)
    if queue_payload["structure_queue_hash"] != _sha256_text(validation, "structure_queue_hash"):
        raise ValueError("Set03 structure queue hash differs from frozen candidate")

    queue_tracker_ids = frozenset(window.tracker_id for window in queue.eligible_windows)
    replay_observations = tuple(
        row for row in metric_artifact.observations if row.tracker_id in queue_tracker_ids
    )
    observation_selection_hash = canonical_hash([row.to_mapping() for row in replay_observations])
    profile = SpeedExperimentProfile.named(str(selected["profile"]))
    speed_source_policy = str(
        _mapping(speed_lineage, "speed_source_policy")[str(selected["candidate_id"])]
    )
    tuning = MetricReplayTuning(
        q_low=float(selected["q_low"]),
        velocity_initialization=str(selected["velocity_initialization"]),
        full_gap_fill_source_frames=int(selected["full_gap_fill_source_frames"]),
    )
    clip, camera_id = _single_capture_identity(truths)
    replay = replay_metric_observations_v2(
        replay_observations,
        profile=profile,
        lane_affines=lane_affines,
        point_calibration_hash=_sha256_text(frozen_inputs, "point_calibration_hash"),
        clip=clip,
        camera_id=camera_id,
        tuning=tuning,
        speed_source_policy=speed_source_policy,
    )
    if replay.speed_lineage_schema_version != int(speed_lineage["speed_lineage_schema_version"]):
        raise ValueError("Set03 replay speed lineage schema differs from frozen Set01")
    if replay.stage_boundary_contract_hash != _sha256_text(
        speed_lineage, "stage_boundary_contract_hash"
    ):
        raise ValueError("Set03 replay stage boundary differs from frozen Set01")

    queue_ids = tuple(window.measurement_id for window in queue.eligible_windows)
    queue_id_set = frozenset(queue_ids)
    eligible_truths = [truth for truth in truths if truth.measurement_id in queue_id_set]
    eligible_associations = [
        association for association in associations if association.measurement_id in queue_id_set
    ]
    matches = build_interval_matches(
        eligible_truths,
        eligible_associations,
        replay.reports,
        run_id=effective_run_id,
    )
    _validate_match_denominator(matches, queue_ids)

    strata = _measurement_strata(queue, metric_artifact.observations, validation)
    metrics = _fixed_denominator_metrics(
        matches,
        len(queue_ids),
        replay.rejected_trackers,
        interval_calibration,
    )
    block_payload = _block_metrics(
        matches,
        queue,
        float(frozen_inputs["fps"]),
        replay.rejected_trackers,
        interval_calibration,
    )
    stratified_payload = _stratified_metrics(
        matches,
        strata,
        len(queue_ids),
        replay.rejected_trackers,
        interval_calibration,
    )
    calibration_payload = _frozen_calibration_payload(
        frozen_set01,
        set01_freeze,
        profile.name,
    )
    metrics["set01_frozen_interval_coverage"] = {
        "p50": metrics.get("p50_interval_coverage"),
        "p90": metrics.get("p90_interval_coverage"),
        "mean_interval_width_kmh": metrics.get("mean_interval_width_kmh"),
    }

    final_repository_state = _scoped_repository_state(root)
    final_state = repository_provenance(
        root,
        config=config,
        dataset_paths=(
            config_path,
            *frozen_set01["paths"],
            paths["truth_events"],
            paths["associations"],
            paths["source_observation_manifest"],
            paths["metric_cache"] / "metric_cache_manifest.json",
            paths["point_calibration"],
        ),
        observation_cache_hash=metric_cache_hash,
        command=effective_command,
        random_seed=0,
        repository_state=final_repository_state,
    )
    if final_state.get("git_dirty") is not False:
        raise RuntimeError("Git worktree changed during controlled Set03 validation")
    if final_state.get("git_commit") != initial_state.get("git_commit"):
        raise RuntimeError("Git commit changed during controlled Set03 validation")
    _load_set01_freeze(root, set01_freeze, speed_lineage)
    _verify_input_files(paths, frozen_inputs, validation)
    if sha256_file(config_path) != _FROZEN_CANDIDATE_SHA256:
        raise RuntimeError("UTFPR metric candidate changed during Set03 validation")
    if association_artifact_hash(paths["associations"]) != association_hash:
        raise RuntimeError("Set03 association artifact changed during validation")
    reloaded_metric = load_metric_observation_cache(
        paths["metric_cache"],
        expected_metric_cache_hash=metric_cache_hash,
    )
    if dict(reloaded_metric.manifest) != metric_manifest:
        raise RuntimeError("Set03 metric cache changed during validation")

    manifest_base: dict[str, Any] = {
        **final_state,
        "run_id": effective_run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "dataset_id": "utfpr",
        "dataset_split": "Set03",
        "output_path": str(output_path),
        "command": effective_command,
        "controlled_revalidation": True,
        "candidate_config_path": str(config_path),
        "experiment_profile": profile.name,
        "candidate_config_sha256": _FROZEN_CANDIDATE_SHA256,
        "candidate_config_hash": canonical_hash(config),
        "set01_manifest_sha256": set01_freeze["manifest_sha256"],
        "set01_git_commit": set01_freeze["git_commit"],
        "uncertainty_calibration_sha256": set01_freeze["uncertainty_calibration_sha256"],
        "uncertainty_calibration_hash": set01_freeze["uncertainty_calibration_hash"],
        "baseline_calibration_hash": set01_freeze["baseline_calibration_hash"],
        "baseline_calibration_input_hash": set01_freeze["baseline_calibration_input_hash"],
        "speed_lineage_schema_version": speed_lineage["speed_lineage_schema_version"],
        "stage_boundary_contract_hash": speed_lineage["stage_boundary_contract_hash"],
        "speed_source_policy": speed_lineage["speed_source_policy"],
        "speed_source_policy_hash": speed_lineage["speed_source_policy_hash"],
        "candidate_final_speed_source": speed_lineage["candidate_final_speed_source"],
        "uncertainty_model_id": speed_lineage["uncertainty_model_id"],
        "uncertainty_formula_hash": speed_lineage["uncertainty_formula_hash"],
        "local_asset_receipt_sha256": set01_freeze["local_asset_receipt_sha256"],
        "metric_cache_hash": metric_cache_hash,
        "metric_observation_projection_hash": metric_manifest["metric_observation_projection_hash"],
        "source_observation_cache_hash": metric_manifest["source_observation_cache_hash"],
        "source_observation_manifest_sha256": metric_manifest["source_observation_manifest_sha256"],
        "metric_cache_manifest_sha256": validation["metric_cache_manifest_sha256"],
        "metric_rows_hash": metric_manifest["rows_hash"],
        "metric_rows_sha256": metric_manifest["rows_sha256"],
        "association_artifact_hash": association_hash,
        "set03_association_artifact_hash": association_hash,
        "set03_metric_cache_hash": metric_cache_hash,
        "association_csv_sha256": validation["association_csv_sha256"],
        "truth_events_sha256": _sha256_text(validation, "truth_events_sha256"),
        "point_calibration_hash": _sha256_text(frozen_inputs, "point_calibration_hash"),
        "point_calibration_sha256": frozen_inputs["point_calibration_sha256"],
        "model_name": upstream["detector_model"],
        "model_weights_hash": upstream["detector_model_hash"],
        "set01_association_artifact_hash": frozen_set01["set01_association_artifact_hash"],
        "set01_structure_measurement_ids_hash": frozen_set01[
            "set01_structure_measurement_ids_hash"
        ],
        "set01_metric_cache_hash": frozen_set01["set01_metric_cache_hash"],
        "structure_queue_hash": queue_payload["structure_queue_hash"],
        "set03_structure_queue_hash": queue_payload["structure_queue_hash"],
        "structure_measurement_ids_hash": queue.measurement_ids_hash,
        "observation_selection_hash": observation_selection_hash,
        "replay_configuration_hash": canonical_hash(
            {
                "profile": profile.name,
                "q_low": tuning.q_low,
                "velocity_initialization": tuning.velocity_initialization,
                "full_gap_fill_source_frames": tuning.full_gap_fill_source_frames,
            }
        ),
        "calibration_input_hash": set01_freeze["baseline_calibration_input_hash"],
    }
    return _publish_result(
        output_path,
        manifest_base=manifest_base,
        structure_queue=queue_payload,
        matches=matches,
        metrics=metrics,
        block_metrics=block_payload,
        stratified_metrics=stratified_payload,
        interval_calibration=calibration_payload,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the frozen UTFPR Set03 metric candidate once")
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    parser.add_argument("--run-id", help="stable identifier for this validation run")
    args = parser.parse_args(argv)
    raw_args = list(sys.argv[1:] if argv is None else argv)
    command = "PYTHONPATH=backend uv run --locked " + shlex.join(
        ["python", "-m", "ops.evidence.utfpr.metric_validation", *raw_args]
    )
    print(
        run_frozen_set03_validation(
            args.repo_root,
            run_id=args.run_id,
            command=command,
        )
    )
    return 0


def _validate_run_id(value: str) -> str:
    if not value or not value.strip() or any(char.isspace() for char in value):
        raise ValueError("run_id must be a non-empty, whitespace-free identifier")
    if "/" in value or "\\" in value or value in {".", ".."}:
        raise ValueError("run_id must not contain path separators")
    return value


def _validate_command(value: str) -> str:
    if not value or not value.strip():
        raise ValueError("command must be a non-empty string")
    return value


def _load_frozen_candidate(path: Path) -> dict[str, Any]:
    if sha256_file(path) != _FROZEN_CANDIDATE_SHA256:
        raise ValueError("UTFPR metric candidate YAML differs from frozen SHA256")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError("UTFPR metric candidate YAML must contain a mapping")
    return dict(payload)


def _scoped_repository_state(root: Path) -> dict[str, Any]:
    git_env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    commit_command = ["git", "rev-parse", "HEAD"]
    commit = subprocess.run(
        commit_command,
        cwd=root,
        env=git_env,
        check=False,
        capture_output=True,
        text=True,
    )
    if commit.returncode != 0:
        raise RuntimeError(f"git rev-parse failed: {commit.stderr.strip()}")
    commit_hash = commit.stdout.strip()
    if len(commit_hash) != 40 or any(char not in "0123456789abcdef" for char in commit_hash):
        raise RuntimeError("git rev-parse returned an invalid commit")

    diff_command = [
        "git",
        "diff-index",
        "--quiet",
        "HEAD",
        "--",
        *_SCOPED_REPOSITORY_PATHS,
    ]
    diff = subprocess.run(
        diff_command,
        cwd=root,
        env=git_env,
        check=False,
        capture_output=True,
        text=True,
    )
    if diff.returncode not in (0, 1):
        raise RuntimeError(f"git diff-index failed: {diff.stderr.strip()}")

    untracked_command = [
        "git",
        "ls-files",
        "--others",
        "--exclude-standard",
        "--",
        *_SCOPED_REPOSITORY_PATHS,
    ]
    untracked = subprocess.run(
        untracked_command,
        cwd=root,
        env=git_env,
        check=False,
        capture_output=True,
        text=True,
    )
    if untracked.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {untracked.stderr.strip()}")
    return {
        "git_commit": commit_hash,
        "git_dirty": diff.returncode == 1 or bool(untracked.stdout.strip()),
    }


def _load_set01_freeze(
    root: Path,
    freeze: Mapping[str, Any],
    speed_lineage: Mapping[str, Any],
) -> dict[str, Any]:
    paths = {
        "manifest": _repo_path(root, freeze, "manifest_path"),
        "uncertainty": _repo_path(root, freeze, "uncertainty_calibration_path"),
        "ledger": _repo_path(root, freeze, "ledger_path"),
    }
    expected_hashes = {
        "manifest": _sha256_text(freeze, "manifest_sha256"),
        "uncertainty": _sha256_text(freeze, "uncertainty_calibration_sha256"),
        "ledger": _sha256_text(freeze, "ledger_sha256"),
    }
    for name, path in paths.items():
        if sha256_file(path) != expected_hashes[name]:
            label = "uncertainty calibration" if name == "uncertainty" else name
            raise ValueError(f"Set01 {label} SHA256 differs from frozen candidate")

    manifest = _json_mapping(paths["manifest"])
    artifact = _json_mapping(paths["uncertainty"])
    ledger = _json_mapping(paths["ledger"])
    artifact_without_hash = dict(artifact)
    artifact_hash = artifact_without_hash.pop("artifact_hash", None)
    if artifact_hash != canonical_hash(artifact_without_hash):
        raise ValueError("Set01 uncertainty calibration artifact self-hash is invalid")
    if (
        artifact_hash != freeze.get("uncertainty_calibration_hash")
        or manifest.get("uncertainty_calibration_hash") != artifact_hash
        or manifest.get("uncertainty_calibration_sha256") != expected_hashes["uncertainty"]
    ):
        raise ValueError("Set01 uncertainty calibration provenance differs")
    if manifest.get("git_commit") != freeze.get("git_commit"):
        raise ValueError("Set01 manifest Git commit differs from frozen candidate")

    candidates = _mapping(artifact, "candidates")
    baseline = _mapping(candidates, "baseline_regression")
    full_fit = _mapping(baseline, "full_fit")
    calibration = _mapping(full_fit, "calibration")
    measurement_ids_hash = _sha256_text(baseline, "measurement_ids_hash")
    calibration_input_hash = _sha256_text(baseline, "calibration_input_hash")
    expected_calibration_hash = canonical_hash(
        {
            "candidate_id": "baseline_regression",
            "measurement_ids_hash": measurement_ids_hash,
            "calibration_input_hash": calibration_input_hash,
            "full_fit": full_fit,
        }
    )
    if (
        baseline.get("profile") != "baseline_regression"
        or baseline.get("calibration_hash") != expected_calibration_hash
        or expected_calibration_hash != freeze.get("baseline_calibration_hash")
        or calibration_input_hash != freeze.get("baseline_calibration_input_hash")
    ):
        raise ValueError("Set01 baseline calibration hash differs from generated contract")
    expected_full_fit = {
        "training_split": "Set01",
        "application_split": "Set03",
        "same_split_application": "forbidden",
        "profile": "baseline_regression",
        "sample_count": 72,
    }
    if any(full_fit.get(key) != value for key, value in expected_full_fit.items()):
        raise ValueError("Set01 baseline full-fit split contract differs")

    if (
        ledger.get("development_recommendation") != "baseline_regression"
        or ledger.get("existing_formal_selection") != "baseline_regression"
        or ledger.get("candidate_grid_hash") != freeze.get("candidate_grid_hash")
    ):
        raise ValueError("Set01 ledger selection differs from frozen baseline")
    manifest_queue = _mapping(manifest, "queue")
    manifest_sources = _mapping(manifest, "source_hashes")
    frozen_calibration = _mapping(freeze, "baseline_interval_calibration")
    if (
        manifest_queue.get("measurement_ids_hash") != measurement_ids_hash
        or ledger.get("queue_measurement_ids_hash") != measurement_ids_hash
        or ledger.get("metric_cache_hash") != manifest_sources.get("metric_cache_hash")
        or ledger.get("point_calibration_hash") != manifest_sources.get("point_calibration_hash")
        or calibration != frozen_calibration
        or manifest_sources.get("association_artifact_hash")
        != freeze.get("association_artifact_hash")
        or measurement_ids_hash != freeze.get("structure_measurement_ids_hash")
        or manifest_sources.get("metric_cache_hash") != freeze.get("metric_cache_hash")
        or manifest_sources.get("point_calibration_hash") != freeze.get("point_calibration_hash")
        or manifest.get("model_weights_hash") != freeze.get("model_weights_hash")
        or manifest.get("local_asset_receipt_sha256") != freeze.get("local_asset_receipt_sha256")
    ):
        raise ValueError("Set01 manifest, uncertainty artifact, and ledger differ")
    lineage_fields = (
        "speed_lineage_schema_version",
        "stage_boundary_contract_hash",
        "uncertainty_model_id",
        "uncertainty_formula_hash",
    )
    if any(manifest.get(key) != speed_lineage.get(key) for key in lineage_fields):
        raise ValueError("Set01 manifest speed lineage differs from frozen candidate")

    return {
        "manifest": manifest,
        "artifact": artifact,
        "ledger": ledger,
        "paths": tuple(paths.values()),
        "interval_calibration": IntervalCalibration(
            p50_radius=float(calibration["p50_radius"]),
            p90_radius=float(calibration["p90_radius"]),
        ),
        "set01_association_artifact_hash": _sha256_text(
            manifest_sources, "association_artifact_hash"
        ),
        "set01_structure_measurement_ids_hash": measurement_ids_hash,
        "set01_metric_cache_hash": _sha256_text(manifest_sources, "metric_cache_hash"),
    }


def _frozen_calibration_payload(
    frozen_set01: Mapping[str, Any],
    freeze: Mapping[str, Any],
    profile: str,
) -> dict[str, Any]:
    calibration = frozen_set01["interval_calibration"]
    if not isinstance(calibration, IntervalCalibration):
        raise TypeError("Set01 freeze returned an invalid interval calibration")
    return {
        "profile": profile,
        "training_split": "Set01",
        "application_split": "Set03",
        "same_split_calibration": False,
        "calibration": asdict(calibration),
        "calibration_hash": freeze["baseline_calibration_hash"],
        "calibration_input_hash": freeze["baseline_calibration_input_hash"],
        "source_artifact_sha256": freeze["uncertainty_calibration_sha256"],
        "source_artifact_hash": freeze["uncertainty_calibration_hash"],
        "source_manifest_sha256": freeze["manifest_sha256"],
    }


def _validate_protocol(
    config: Mapping[str, Any],
    selected: Mapping[str, Any],
    validation: Mapping[str, Any],
    upstream: Mapping[str, Any],
    speed_lineage: Mapping[str, Any],
) -> None:
    if config.get("schema_version") != 2 or config.get("dataset_id") != "utfpr":
        raise ValueError("unsupported UTFPR metric candidate contract")
    if config.get("selection_split") != "Set01":
        raise ValueError("metric candidate must be selected on Set01")
    expected_candidate = {
        "candidate_id": "baseline_regression",
        "profile": "baseline_regression",
        "q_low": 0.05,
        "velocity_initialization": "zero",
        "full_gap_fill_source_frames": 0,
        "nis_diagnostic_covariance_scale": 1.0,
    }
    if any(selected.get(key) != value for key, value in expected_candidate.items()):
        raise ValueError("Set03 candidate differs from frozen baseline")
    if validation.get("set_id") != "Set03" or validation.get("execution_count") != 1:
        raise ValueError("Set03 validation must declare exactly one execution")
    if validation.get("candidate_and_thresholds_must_remain_frozen") is not True:
        raise ValueError("Set03 candidate and thresholds must remain frozen")
    policy = _mapping(speed_lineage, "speed_source_policy")
    if policy != {"baseline_regression": "raw_position"}:
        raise ValueError("Set03 speed source policy differs from frozen baseline")
    if _sha256_text(speed_lineage, "speed_source_policy_hash") != canonical_hash(policy):
        raise ValueError("Set03 speed source policy hash differs from frozen policy")
    if (
        speed_lineage.get("speed_lineage_schema_version") != 1
        or speed_lineage.get("candidate_final_speed_source") != "raw_position"
    ):
        raise ValueError("Set03 speed lineage contract drift")
    if (
        speed_lineage.get("uncertainty_model_id") != UNCERTAINTY_MODEL_ID
        or speed_lineage.get("uncertainty_formula_hash") != UNCERTAINTY_FORMULA_HASH
    ):
        raise ValueError("Set03 runtime uncertainty contract drift")
    _sha256_text(speed_lineage, "stage_boundary_contract_hash")
    _sha256_text(speed_lineage, "uncertainty_formula_hash")
    expected_upstream = {
        "detector_model": "yolo11n.pt",
        "detector_confidence_threshold": 0.25,
        "allowed_class_ids": [2, 3, 5, 7],
        "tracker": "ByteTrack",
        "fps": 30.15,
    }
    if any(upstream.get(key) != value for key, value in expected_upstream.items()):
        raise ValueError("Set03 upstream detector/tracker contract drift")
    _sha256_text(upstream, "detector_model_hash")


def _input_paths(
    root: Path,
    frozen_inputs: Mapping[str, Any],
    validation: Mapping[str, Any],
) -> dict[str, Path]:
    return {
        "truth_events": _repo_path(root, validation, "truth_events_path"),
        "associations": _repo_path(root, validation, "associations_path"),
        "source_observation_manifest": _repo_path(
            root, validation, "source_observation_manifest_path"
        ),
        "metric_cache": _repo_path(root, validation, "metric_cache_path"),
        "point_calibration": _repo_path(root, frozen_inputs, "point_calibration_path"),
    }


def _verify_input_files(
    paths: Mapping[str, Path],
    frozen_inputs: Mapping[str, Any],
    validation: Mapping[str, Any],
) -> None:
    expected = {
        paths["truth_events"]: _sha256_text(validation, "truth_events_sha256"),
        paths["associations"]: _sha256_text(validation, "association_csv_sha256"),
        paths["source_observation_manifest"]: _sha256_text(
            validation, "source_observation_manifest_sha256"
        ),
        paths["metric_cache"] / "metric_cache_manifest.json": _sha256_text(
            validation, "metric_cache_manifest_sha256"
        ),
        paths["point_calibration"]: _sha256_text(frozen_inputs, "point_calibration_sha256"),
    }
    for path, expected_hash in expected.items():
        if sha256_file(path) != expected_hash:
            raise ValueError(f"frozen input SHA256 differs: {path}")


def _validate_upstream_manifest(
    manifest: Mapping[str, Any],
    upstream: Mapping[str, Any],
) -> None:
    detector = _mapping(manifest, "detector_config")
    tracker = _mapping(manifest, "tracker_config")
    if detector.get("model_name") != upstream.get("detector_model"):
        raise ValueError("Set03 detector model differs from frozen candidate")
    if detector.get("confidence_threshold") != upstream.get("detector_confidence_threshold"):
        raise ValueError("Set03 detector threshold differs from frozen candidate")
    if detector.get("allowed_class_ids") != upstream.get("allowed_class_ids"):
        raise ValueError("Set03 detector classes differ from frozen candidate")
    if manifest.get("model_hash") != upstream.get("detector_model_hash"):
        raise ValueError("Set03 model hash differs from frozen candidate")
    if tracker.get("type") != upstream.get("tracker") or tracker.get("frame_rate") != upstream.get(
        "fps"
    ):
        raise ValueError("Set03 tracker or FPS differs from frozen candidate")


def _validate_metric_manifest(
    manifest: Mapping[str, Any],
    frozen_inputs: Mapping[str, Any],
    validation: Mapping[str, Any],
    source_manifest: Mapping[str, Any],
) -> None:
    checks = {
        "metric_cache_hash": validation["metric_cache_hash"],
        "metric_observation_projection_hash": frozen_inputs["metric_observation_projection_hash"],
        "source_observation_manifest_sha256": validation["source_observation_manifest_sha256"],
        "source_observation_cache_hash": source_manifest["observation_cache_hash"],
        "observation_schema_version": 2,
        "speed_calibration_applied": False,
    }
    if any(manifest.get(key) != value for key, value in checks.items()):
        raise ValueError("Set03 metric cache manifest differs from frozen inputs")
    _sha256_text(manifest, "rows_hash")
    _sha256_text(manifest, "rows_sha256")


def _lane_affines(artifact: Mapping[str, object]) -> dict[str, tuple[float, float]]:
    fit = _mapping(artifact, "fit")
    raw_affines = _mapping(fit, "lane_affines")
    affines: dict[str, tuple[float, float]] = {}
    for lane_id, value in raw_affines.items():
        row = _as_mapping(value, f"lane affine {lane_id}")
        slope = _finite_number(row.get("slope"), f"lane affine {lane_id} slope")
        offset = _finite_number(row.get("offset"), f"lane affine {lane_id} offset")
        affines[str(lane_id)] = (slope, offset)
    if not affines:
        raise ValueError("point calibration must contain lane affines")
    return affines


def _validate_queue_counts(queue: StructureEvaluationQueue, validation: Mapping[str, Any]) -> None:
    if queue.eligible_truth_count != int(validation["eligible_truth_count"]):
        raise ValueError("Set03 eligible truth count differs from frozen candidate")
    if queue.frozen_associated_count != int(validation["frozen_associated_count"]):
        raise ValueError("Set03 associated count differs from frozen candidate")
    if queue.structure_eligible_count != int(validation["structure_eligible_count"]):
        raise ValueError("Set03 structure-eligible count differs from frozen candidate")
    if queue.measurement_ids_hash != _sha256_text(validation, "measurement_ids_hash"):
        raise ValueError("Set03 structure measurement IDs differ from frozen candidate")


def _structure_queue_payload(queue: StructureEvaluationQueue) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "eligible_truth_count": queue.eligible_truth_count,
        "frozen_associated_count": queue.frozen_associated_count,
        "structure_eligible_count": queue.structure_eligible_count,
        "fixed_conditions": dict(queue.fixed_conditions),
        "measurement_ids": [window.measurement_id for window in queue.eligible_windows],
        "measurement_ids_hash": queue.measurement_ids_hash,
        "exclusion_counts": queue.exclusion_counts,
        "exclusions": [asdict(item) for item in queue.exclusions],
    }
    payload["structure_queue_hash"] = canonical_hash(payload)
    return payload


def _validate_match_denominator(
    matches: Sequence[SpeedGroundTruthMatch],
    queue_ids: Sequence[str],
) -> None:
    result_ids = [match.measurement_id for match in matches]
    if any(measurement_id is None for measurement_id in result_ids):
        raise ValueError("fixed Set03 cohort produced a prediction-only match")
    if sorted(str(value) for value in result_ids) != sorted(queue_ids):
        raise ValueError("Set03 matches differ from the fixed structure cohort")
    if len(matches) != len(queue_ids):
        raise ValueError("Set03 fixed denominator changed during matching")


def _fixed_denominator_metrics(
    matches: Sequence[SpeedGroundTruthMatch],
    denominator: int,
    rejected_trackers: Mapping[int, str],
    interval_calibration: IntervalCalibration,
) -> dict[str, Any]:
    metrics = build_match_metrics(matches, interval_calibration=interval_calibration)
    matched_count = sum(match.status is MatchStatus.MATCHED for match in matches)
    rejected_reasons = [
        rejected_trackers[match.tracker_id]
        for match in matches
        if match.status is not MatchStatus.MATCHED
        and match.tracker_id is not None
        and match.tracker_id in rejected_trackers
    ]
    rejected_count = len(rejected_reasons)
    failed_count = denominator - matched_count - rejected_count
    metrics.update(
        {
            "common_cohort_count": denominator,
            "prediction_success_count": matched_count,
            "prediction_rejected_count": rejected_count,
            "prediction_failed_count": failed_count,
            "prediction_rejection_reason_counts": dict(sorted(Counter(rejected_reasons).items())),
            "fixed_denominator_coverage": matched_count / denominator if denominator else None,
            "fixed_denominator_rejection_rate": (
                (rejected_count + failed_count) / denominator if denominator else None
            ),
        }
    )
    return metrics


def _block_metrics(
    matches: Sequence[SpeedGroundTruthMatch],
    queue: StructureEvaluationQueue,
    fps: float,
    rejected_trackers: Mapping[int, str],
    interval_calibration: IntervalCalibration,
) -> dict[str, Any]:
    window_by_id = {window.measurement_id: window for window in queue.eligible_windows}
    grouped: dict[str, list[SpeedGroundTruthMatch]] = {}
    for match in matches:
        assert match.measurement_id is not None
        window = window_by_id[match.measurement_id]
        midpoint_s = (window.frame_start + window.frame_end) / (2.0 * fps)
        start_s = math.floor(midpoint_s / 60.0) * 60
        block_id = f"Set03:{start_s:06d}-{start_s + 60:06d}"
        grouped.setdefault(block_id, []).append(match)
    blocks = {
        block_id: _fixed_denominator_metrics(
            rows,
            len(rows),
            rejected_trackers,
            interval_calibration,
        )
        for block_id, rows in sorted(grouped.items())
    }
    macro_fields = (
        "speed_mae_kmh",
        "speed_rmse_kmh",
        "speed_median_ae_kmh",
        "speed_p95_ae_kmh",
        "signed_bias_kmh",
        "fixed_denominator_coverage",
        "fixed_denominator_rejection_rate",
    )
    macro = {
        field: statistics.mean(
            float(block[field]) for block in blocks.values() if block.get(field) is not None
        )
        for field in macro_fields
        if any(block.get(field) is not None for block in blocks.values())
    }
    return {"blocks": blocks, "block_macro": macro, "block_count": len(blocks)}


def _measurement_strata(
    queue: StructureEvaluationQueue,
    observations: Sequence[MetricObservationV2],
    validation: Mapping[str, Any],
) -> dict[str, dict[str, str]]:
    protocol = _mapping(validation, "stratification")
    distance_thresholds = _two_thresholds(protocol, "distance_thresholds_m")
    age_thresholds = _two_thresholds(protocol, "track_age_thresholds_source_frames")
    first_frame_by_tracker: dict[int, int] = {}
    for row in observations:
        first_frame_by_tracker[row.tracker_id] = min(
            row.frame_index,
            first_frame_by_tracker.get(row.tracker_id, row.frame_index),
        )
    result: dict[str, dict[str, str]] = {}
    for window in queue.eligible_windows:
        rows = [
            row
            for row in observations
            if row.component_id == window.component_id
            and row.tracker_id == window.tracker_id
            and window.frame_start <= row.frame_index <= window.frame_end
        ]
        lane_ids = {row.lane_id for row in rows}
        if len(lane_ids) != 1 or None in lane_ids:
            raise ValueError("structure-eligible Set03 window has no unique V2 lane")
        distance = statistics.median(row.world_point_m[1] for row in rows)
        track_age = window.frame_start - first_frame_by_tracker[window.tracker_id]
        result[window.measurement_id] = {
            "lane_id": str(next(iter(lane_ids))),
            "distance": _band(float(distance), distance_thresholds, ("low_y", "mid_y", "high_y")),
            "track_age": _band(
                float(track_age),
                age_thresholds,
                ("new", "established", "mature"),
            ),
        }
    return result


def _stratified_metrics(
    matches: Sequence[SpeedGroundTruthMatch],
    strata: Mapping[str, Mapping[str, str]],
    denominator: int,
    rejected_trackers: Mapping[int, str],
    interval_calibration: IntervalCalibration,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for dimension in ("lane_id", "distance", "track_age"):
        grouped: dict[str, list[SpeedGroundTruthMatch]] = {}
        for match in matches:
            assert match.measurement_id is not None
            group = strata[match.measurement_id][dimension]
            grouped.setdefault(group, []).append(match)
        rows = {
            group: _fixed_denominator_metrics(
                group_matches,
                len(group_matches),
                rejected_trackers,
                interval_calibration,
            )
            for group, group_matches in sorted(grouped.items())
        }
        if sum(int(row["common_cohort_count"]) for row in rows.values()) != denominator:
            raise ValueError(f"Set03 {dimension} strata changed the fixed denominator")
        result[dimension] = rows
    return result


def _publish_result(
    output_path: Path,
    *,
    manifest_base: Mapping[str, Any],
    structure_queue: Mapping[str, Any],
    matches: Sequence[SpeedGroundTruthMatch],
    metrics: Mapping[str, Any],
    block_metrics: Mapping[str, Any],
    stratified_metrics: Mapping[str, Any],
    interval_calibration: Mapping[str, Any],
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_path.name}.",
        dir=output_path.parent.resolve(),
    ) as temporary:
        staging = Path(temporary) / "run"
        staging.mkdir()
        payloads = {
            "structure_queue.json": structure_queue,
            "metrics.json": metrics,
            "block_metrics.json": block_metrics,
            "stratified_metrics.json": stratified_metrics,
            "interval_calibration.json": interval_calibration,
        }
        for name, payload in payloads.items():
            _write_json(staging / name, payload)
        _write_jsonl(staging / "match_results.jsonl", [asdict(match) for match in matches])
        output_names = sorted((*payloads, "match_results.jsonl"))
        output_hashes = {name: sha256_file(staging / name) for name in output_names}
        manifest = {
            **dict(manifest_base),
            "output_file_hashes": output_hashes,
            "result_contract_hash": canonical_hash(
                {
                    "run_id": manifest_base["run_id"],
                    "candidate_config_sha256": manifest_base["candidate_config_sha256"],
                    "structure_queue_hash": manifest_base["structure_queue_hash"],
                    "calibration_input_hash": manifest_base["calibration_input_hash"],
                    "output_file_hashes": output_hashes,
                }
            ),
        }
        _write_json(staging / "manifest.json", manifest)
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(f"controlled Set03 output already exists: {output_path}")
        rename_directory_noreplace(staging, output_path)
    return output_path


def _single_capture_identity(truths: Sequence[SpeedGroundTruthEvent]) -> tuple[str, str]:
    identities = {(truth.clip, truth.camera_id) for truth in truths}
    if len(identities) != 1:
        raise ValueError("Set03 validation requires exactly one clip and camera")
    return next(iter(identities))


def _repo_path(root: Path, payload: Mapping[str, Any], field: str) -> Path:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a repository-relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{field} must stay inside the repository")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{field} must stay inside the repository")
    return resolved


def _mapping(payload: Mapping[str, Any], field: str) -> dict[str, Any]:
    return _as_mapping(payload.get(field), field)


def _as_mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping")
    return dict(value)


def _json_mapping(path: Path) -> dict[str, Any]:
    return _as_mapping(json.loads(path.read_text(encoding="utf-8")), str(path))


def _sha256_text(payload: Mapping[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA256")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{field} must be a SHA256") from exc
    return value


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _two_thresholds(payload: Mapping[str, Any], field: str) -> tuple[float, float]:
    values = payload.get(field)
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{field} must contain two thresholds")
    thresholds = (
        _finite_number(values[0], f"{field}[0]"),
        _finite_number(values[1], f"{field}[1]"),
    )
    if thresholds[0] > thresholds[1]:
        raise ValueError(f"{field} must be ordered")
    return thresholds


def _band(
    value: float,
    thresholds: tuple[float, float],
    labels: tuple[str, str, str],
) -> str:
    if value <= thresholds[0]:
        return labels[0]
    if value <= thresholds[1]:
        return labels[1]
    return labels[2]


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
