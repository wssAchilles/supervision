from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from ops.evidence.core import canonical_hash, repository_provenance, sha256_file
from ops.evidence.utfpr.interval_validation.inputs import (
    HistoricalBaselineEvidence,
    Set03ValidationInputs,
    load_historical_baseline,
    load_set03_inputs,
)
from ops.evidence.utfpr.interval_validation.preflight import (
    IntervalValidationConfig,
    Set01CalibrationEvidence,
    Set01PreflightResult,
    load_interval_validation_config,
    nominate_set01_candidate,
    recompute_set01_calibration,
    run_set01_preflight,
)
from ops.evidence.utfpr.interval_validation.reporting import (
    IntervalPrediction,
    Set03PointEvaluation,
    compare_set03_point_metrics,
    evaluate_set03_inputs,
    fail_attempt_marker,
    fit_set03_interval_calibration,
    predict_interval_ols,
    publish_set03_result,
)
from ops.evidence.utfpr.tuning_run.artifact_io import json_bytes

__all__ = [
    "HistoricalBaselineEvidence",
    "IntervalPrediction",
    "IntervalValidationConfig",
    "Set01CalibrationEvidence",
    "Set01PreflightResult",
    "Set03PointEvaluation",
    "Set03ValidationInputs",
    "compare_set03_point_metrics",
    "create_attempt_marker",
    "evaluate_set03_inputs",
    "execute_controlled_attempt",
    "fit_set03_interval_calibration",
    "load_historical_baseline",
    "load_interval_validation_config",
    "load_set03_inputs",
    "nominate_set01_candidate",
    "predict_interval_ols",
    "publish_set03_result",
    "recompute_set01_calibration",
    "run_frozen_set03_interval_validation",
    "run_set01_preflight",
]

_T = TypeVar("_T")


def run_frozen_set03_interval_validation(
    config: IntervalValidationConfig,
    *,
    started_at: str,
) -> Path:
    preflight = run_set01_preflight(config)
    create_attempt_marker(
        config.attempt_marker_path,
        run_id=config.run_id,
        candidate_config_hash=config.config_sha256,
        git_commit=preflight.git_commit,
        dependency_lock_hash=_sha256(
            preflight.provenance.get("dependency_lock_hash"),
            "dependency_lock_hash",
        ),
        started_at=started_at,
    )
    try:
        return _run_started_set03_validation(config, preflight, started_at=started_at)
    except Exception as error:
        fail_attempt_marker(
            config.attempt_marker_path,
            error,
            phase="set03_validation",
        )
        raise


def _run_started_set03_validation(
    config: IntervalValidationConfig,
    preflight: Set01PreflightResult,
    *,
    started_at: str,
) -> Path:
    inputs = load_set03_inputs(config)
    set03 = config.set03
    stratification = config.stratification
    interval_calibration_config = config.interval_calibration
    evaluation = evaluate_set03_inputs(
        inputs.truth_events,
        inputs.associations,
        inputs.observations,
        lane_affines=preflight.lane_affines,
        run_id=config.run_id,
        expected_eligible_truth_count=_positive_integer(
            set03.get("eligible_truth_count"),
            "Set03 eligible_truth_count",
        ),
        expected_associated_count=_positive_integer(
            set03.get("frozen_associated_count"),
            "Set03 frozen_associated_count",
        ),
        expected_structure_count=_positive_integer(
            set03.get("structure_eligible_count"),
            "Set03 structure_eligible_count",
        ),
        expected_measurement_ids_hash=_sha256(
            set03.get("structure_measurement_ids_hash"),
            "Set03 structure_measurement_ids_hash",
        ),
        fps=_finite(config.estimator.get("fps"), "estimator fps"),
        distance_thresholds_m=_threshold_pair(
            stratification.get("distance_thresholds_m"),
            "distance thresholds",
        ),
        track_age_thresholds_source_frames=_threshold_pair(
            stratification.get("track_age_thresholds_source_frames"),
            "track age thresholds",
        ),
    )
    calibration = fit_set03_interval_calibration(
        evaluation,
        fps=_finite(config.estimator.get("fps"), "estimator fps"),
        cluster_bootstrap_iterations=_positive_integer(
            interval_calibration_config.get("cluster_bootstrap_iterations"),
            "cluster bootstrap iterations",
        ),
        cluster_bootstrap_seed=_non_negative_integer(
            interval_calibration_config.get("cluster_bootstrap_seed"),
            "cluster bootstrap seed",
        ),
    )
    baseline = load_historical_baseline(config)
    comparison = compare_set03_point_metrics(
        evaluation.metrics,
        baseline.metrics,
        candidate_measurement_ids_hash=evaluation.queue.measurement_ids_hash,
        baseline_measurement_ids_hash=baseline.measurement_ids_hash,
    )
    verify_repository_unchanged(config, preflight, inputs)
    selected_tracker_ids = {window.tracker_id for window in evaluation.queue.eligible_windows}
    observation_selection_hash = canonical_hash(
        [
            observation.to_mapping()
            for observation in inputs.observations
            if observation.tracker_id in selected_tracker_ids
        ]
    )
    calibration_evidence = preflight.calibration
    input_hashes = inputs.input_hashes
    return publish_set03_result(
        config.output_path,
        config.attempt_marker_path,
        manifest_base={
            **dict(preflight.provenance),
            "schema_version": 1,
            "artifact_kind": "utfpr_set03_interval_ols_prospective",
            "created_at": started_at,
            "dataset_id": "utfpr",
            "dataset_split": "Set03",
            "experiment_profile": config.candidate_id,
            "run_id": config.run_id,
            "candidate_id": config.candidate_id,
            "candidate_config_sha256": config.config_sha256,
            "git_commit": preflight.git_commit,
            "observation_cache_hash": _sha256(
                input_hashes.get("source_observation_cache_hash"),
                "source observation cache hash",
            ),
            "source_observation_cache_hash": _sha256(
                input_hashes.get("source_observation_cache_hash"),
                "source observation cache hash",
            ),
            "source_observation_manifest_sha256": _sha256(
                input_hashes.get("source_manifest"),
                "source observation manifest SHA256",
            ),
            "metric_cache_manifest_sha256": _sha256(
                input_hashes.get("metric_manifest"),
                "metric cache manifest SHA256",
            ),
            "metric_cache_hash": _sha256(
                input_hashes.get("metric_cache_hash"),
                "metric cache hash",
            ),
            "metric_observation_projection_hash": _sha256(
                input_hashes.get("metric_observation_projection_hash"),
                "metric observation projection hash",
            ),
            "association_csv_sha256": _sha256(
                input_hashes.get("associations"),
                "association CSV SHA256",
            ),
            "association_artifact_hash": _sha256(
                input_hashes.get("association_artifact_hash"),
                "association artifact hash",
            ),
            "truth_events_sha256": _sha256(
                input_hashes.get("truth"),
                "truth events SHA256",
            ),
            "structure_measurement_ids_hash": evaluation.queue.measurement_ids_hash,
            "observation_selection_hash": observation_selection_hash,
            "set01_nomination": preflight.nomination,
            "set01_asset_hashes": dict(preflight.set01_asset_hashes),
            "set01_development_manifest_sha256": preflight.set01_asset_hashes[
                "development_manifest_sha256"
            ],
            "set01_predictions_sha256": preflight.set01_asset_hashes["predictions_sha256"],
            "set01_candidate_metrics_sha256": preflight.set01_asset_hashes[
                "candidate_metrics_sha256"
            ],
            "set01_truth_events_sha256": preflight.set01_asset_hashes["truth_events_sha256"],
            "set01_measurement_ids_hash": calibration_evidence.measurement_ids_hash,
            "set01_raw_payload_hash": calibration_evidence.raw_payload_hash,
            "set01_calibration_input_hash": calibration_evidence.calibration_input_hash,
            "set01_calibration_artifact_hash": calibration_evidence.calibration_artifact_hash,
            "set01_calibration": {
                "measurement_ids_hash": calibration_evidence.measurement_ids_hash,
                "raw_payload_hash": calibration_evidence.raw_payload_hash,
                "calibration_input_hash": calibration_evidence.calibration_input_hash,
                "calibration_artifact_hash": calibration_evidence.calibration_artifact_hash,
                "lane_affines": dict(preflight.lane_affines),
            },
            "input_hashes": dict(inputs.input_hashes),
            "historical_baseline_hashes": dict(baseline.artifact_hashes),
        },
        evaluation=evaluation,
        interval_calibration=calibration,
        comparison=comparison,
    )


def execute_controlled_attempt(
    marker_path: Path,
    *,
    run_id: str,
    candidate_config_hash: str,
    git_commit: str,
    dependency_lock_hash: str,
    started_at: str,
    preflight: Callable[[], None],
    run_set03: Callable[[], _T],
) -> _T:
    preflight()
    create_attempt_marker(
        marker_path,
        run_id=run_id,
        candidate_config_hash=candidate_config_hash,
        git_commit=git_commit,
        dependency_lock_hash=dependency_lock_hash,
        started_at=started_at,
    )
    try:
        return run_set03()
    except Exception as error:
        fail_attempt_marker(marker_path, error, phase="set03_validation")
        raise


def create_attempt_marker(
    marker_path: Path,
    *,
    run_id: str,
    candidate_config_hash: str,
    git_commit: str,
    dependency_lock_hash: str,
    started_at: str,
) -> None:
    marker = Path(marker_path)
    run = _text(run_id, "run_id")
    config_hash = _sha256(candidate_config_hash, "candidate_config_hash")
    commit = _git_commit(git_commit)
    lock_hash = _sha256(dependency_lock_hash, "dependency_lock_hash")
    started = _text(started_at, "started_at")
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = json_bytes(
        {
            "run_id": run,
            "candidate_config_hash": config_hash,
            "git_commit": commit,
            "dependency_lock_hash": lock_hash,
            "started_at": started,
            "status": "started",
        }
    )
    descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(payload)
        destination.flush()
        os.fsync(destination.fileno())
    parent_descriptor = os.open(marker.parent, os.O_RDONLY)
    try:
        os.fsync(parent_descriptor)
    finally:
        os.close(parent_descriptor)


def verify_repository_unchanged(
    config: IntervalValidationConfig,
    preflight: Set01PreflightResult,
    inputs: Set03ValidationInputs,
) -> None:
    current = repository_provenance(
        config.repo_root,
        config={"candidate_config_sha256": config.config_sha256},
        include_asset_hashes=False,
    )
    if current.get("git_dirty") is not False:
        raise RuntimeError("Git worktree changed during controlled Set03 validation")
    if current.get("git_commit") != preflight.git_commit:
        raise RuntimeError("Git commit changed during controlled Set03 validation")
    expected_lock_hash = _sha256(
        preflight.provenance.get("dependency_lock_hash"),
        "dependency_lock_hash",
    )
    if sha256_file(config.repo_root / "uv.lock") != expected_lock_hash:
        raise RuntimeError("dependency lock changed during controlled Set03 validation")
    if sha256_file(config.config_path) != config.config_sha256:
        raise RuntimeError("candidate config changed during controlled Set03 validation")
    for name, path in preflight.set01_asset_paths.items():
        if sha256_file(path) != preflight.set01_asset_hashes[name]:
            raise RuntimeError(f"Set01 {name} changed during controlled Set03 validation")
    reloaded = load_set03_inputs(config)
    if reloaded.input_hashes != inputs.input_hashes:
        raise RuntimeError("Set03 input snapshot changed during controlled validation")


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value.strip()


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _positive_integer(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _non_negative_integer(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _threshold_pair(value: object, label: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} must contain exactly two values")
    return (_finite(value[0], label), _finite(value[1], label))


def _sha256(value: object, label: str) -> str:
    result = _text(value, label)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return result


def _git_commit(value: object) -> str:
    result = _text(value, "git_commit")
    if len(result) not in {40, 64} or any(
        character not in "0123456789abcdef" for character in result
    ):
        raise ValueError("git_commit must be a full hexadecimal object ID")
    return result
