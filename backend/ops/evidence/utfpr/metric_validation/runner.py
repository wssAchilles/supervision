from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shlex
import statistics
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
    IntervalCalibrationSample,
    build_set03_calibration_blocks,
    fit_interval_calibration_for_profile,
)
from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_truth_events_csv,
    repository_provenance,
    sha256_file,
)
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
_CANDIDATE_PATH = Path("data/tests/utfpr_metric_algorithm_candidate_v1.yaml")
_FROZEN_CANDIDATE_SHA256 = "b43b9a26f3240af344d9eb74de1d8f0b42f8822535b113883bdd3db8cb720444"
_RUN_ID = "utfpr-set03-baseline-candidate-v1"
_COMMAND = "python -m ops.evidence.utfpr.metric_validation"


def run_frozen_set03_validation(
    repo_root: Path,
    *,
    output_dir: Path | None = None,
    run_id: str | None = None,
    revalidation: bool = False,
    command: str | None = None,
) -> Path:
    root = repo_root.resolve()
    config_path = root / _CANDIDATE_PATH
    config = _load_frozen_candidate(config_path)
    frozen_inputs = _mapping(config, "frozen_inputs")
    selected = _mapping(config, "selected_candidate")
    validation = _mapping(config, "set03_validation")
    upstream = _mapping(config, "fixed_upstream_observations")
    _validate_protocol(config, selected, validation, upstream)

    output_path = (
        _repo_path(root, validation, "output_path")
        if output_dir is None
        else _resolve_output_dir(root, output_dir)
    )
    effective_run_id = _RUN_ID if run_id is None else _validate_run_id(run_id)
    effective_command = _COMMAND if command is None else _validate_command(command)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"controlled Set03 output already exists: {output_path}")

    initial_state = repository_provenance(
        root,
        config=config,
        include_asset_hashes=False,
    )
    if initial_state.get("git_dirty") is not False:
        raise RuntimeError("controlled Set03 validation requires a clean Git worktree")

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

    queue_tracker_ids = frozenset(window.tracker_id for window in queue.eligible_windows)
    replay_observations = tuple(
        row for row in metric_artifact.observations if row.tracker_id in queue_tracker_ids
    )
    observation_selection_hash = canonical_hash([row.to_mapping() for row in replay_observations])
    profile = SpeedExperimentProfile.named(str(selected["profile"]))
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
    )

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
    metrics = _fixed_denominator_metrics(matches, len(queue_ids), replay.rejected_trackers)
    block_payload = _block_metrics(matches, queue, float(frozen_inputs["fps"]))
    stratified_payload = _stratified_metrics(matches, strata, len(queue_ids))
    calibration_payload, calibration_input_hash, calibrated_metrics = _fit_calibration(
        matches,
        queue,
        profile.name,
        float(frozen_inputs["fps"]),
    )
    metrics["set03_same_split_interval_coverage"] = {
        "p50": calibrated_metrics.get("p50_interval_coverage"),
        "p90": calibrated_metrics.get("p90_interval_coverage"),
        "mean_interval_width_kmh": calibrated_metrics.get("mean_interval_width_kmh"),
    }

    final_state = repository_provenance(
        root,
        config=config,
        dataset_paths=(
            config_path,
            paths["truth_events"],
            paths["associations"],
            paths["source_observation_manifest"],
            paths["metric_cache"] / "metric_cache_manifest.json",
            paths["point_calibration"],
        ),
        observation_cache_hash=metric_cache_hash,
        command=effective_command,
        random_seed=0,
    )
    if final_state.get("git_dirty") is not False:
        raise RuntimeError("Git worktree changed during controlled Set03 validation")
    if final_state.get("git_commit") != initial_state.get("git_commit"):
        raise RuntimeError("Git commit changed during controlled Set03 validation")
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
        "revalidation": revalidation,
        "candidate_config_path": str(config_path),
        "experiment_profile": profile.name,
        "candidate_config_sha256": _FROZEN_CANDIDATE_SHA256,
        "metric_cache_hash": metric_cache_hash,
        "metric_observation_projection_hash": metric_manifest["metric_observation_projection_hash"],
        "source_observation_cache_hash": metric_manifest["source_observation_cache_hash"],
        "source_observation_manifest_sha256": metric_manifest["source_observation_manifest_sha256"],
        "metric_cache_manifest_sha256": validation["metric_cache_manifest_sha256"],
        "metric_rows_hash": metric_manifest["rows_hash"],
        "metric_rows_sha256": metric_manifest["rows_sha256"],
        "association_artifact_hash": association_hash,
        "association_csv_sha256": validation["association_csv_sha256"],
        "truth_events_sha256": _sha256_text(validation, "truth_events_sha256"),
        "point_calibration_hash": _sha256_text(frozen_inputs, "point_calibration_hash"),
        "point_calibration_sha256": frozen_inputs["point_calibration_sha256"],
        "model_name": upstream["detector_model"],
        "model_weights_hash": upstream["detector_model_hash"],
        "structure_queue_hash": queue_payload["structure_queue_hash"],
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
        "calibration_input_hash": calibration_input_hash,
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="write this revalidation to a new repository-local directory",
    )
    parser.add_argument("--run-id", help="stable identifier for this validation run")
    parser.add_argument(
        "--revalidation",
        action="store_true",
        help="mark the output as a controlled Set03 revalidation",
    )
    args = parser.parse_args(argv)
    raw_args = list(sys.argv[1:] if argv is None else argv)
    command = "PYTHONPATH=backend uv run --locked " + shlex.join(
        ["python", "-m", "ops.evidence.utfpr.metric_validation", *raw_args]
    )
    print(
        run_frozen_set03_validation(
            args.repo_root,
            output_dir=args.output_dir,
            run_id=args.run_id,
            revalidation=args.revalidation,
            command=command,
        )
    )
    return 0


def _resolve_output_dir(root: Path, output_dir: Path) -> Path:
    candidate = output_dir if output_dir.is_absolute() else root / output_dir
    resolved = candidate.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError("output_dir must stay inside the repository")
    return resolved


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


def _validate_protocol(
    config: Mapping[str, Any],
    selected: Mapping[str, Any],
    validation: Mapping[str, Any],
    upstream: Mapping[str, Any],
) -> None:
    if config.get("schema_version") != 1 or config.get("dataset_id") != "utfpr":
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
    calibration = _mapping(validation, "interval_calibration")
    expected_calibration = {
        "levels": [0.5, 0.9],
        "block_seconds": 60,
        "cluster_bootstrap_iterations": 10_000,
        "cluster_bootstrap_seed": 0,
    }
    if any(calibration.get(key) != value for key, value in expected_calibration.items()):
        raise ValueError("Set03 interval calibration contract drift")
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
) -> dict[str, Any]:
    metrics = build_match_metrics(matches)
    matched_count = sum(match.status is MatchStatus.MATCHED for match in matches)
    rejected_count = sum(
        match.status is not MatchStatus.MATCHED
        and match.tracker_id is not None
        and match.tracker_id in rejected_trackers
        for match in matches
    )
    failed_count = denominator - matched_count - rejected_count
    metrics.update(
        {
            "common_cohort_count": denominator,
            "prediction_success_count": matched_count,
            "prediction_rejected_count": rejected_count,
            "prediction_failed_count": failed_count,
            "prediction_rejection_reason_counts": dict(
                sorted(Counter(rejected_trackers.values()).items())
            ),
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
        block_id: _fixed_denominator_metrics(rows, len(rows), {})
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
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for dimension in ("lane_id", "distance", "track_age"):
        grouped: dict[str, list[SpeedGroundTruthMatch]] = {}
        for match in matches:
            assert match.measurement_id is not None
            group = strata[match.measurement_id][dimension]
            grouped.setdefault(group, []).append(match)
        rows = {
            group: _fixed_denominator_metrics(group_matches, len(group_matches), {})
            for group, group_matches in sorted(grouped.items())
        }
        if sum(int(row["common_cohort_count"]) for row in rows.values()) != denominator:
            raise ValueError(f"Set03 {dimension} strata changed the fixed denominator")
        result[dimension] = rows
    return result


def _fit_calibration(
    matches: Sequence[SpeedGroundTruthMatch],
    queue: StructureEvaluationQueue,
    profile: str,
    fps: float,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    window_by_id = {window.measurement_id: window for window in queue.eligible_windows}
    samples: list[IntervalCalibrationSample] = []
    input_rows: list[dict[str, Any]] = []
    for match in matches:
        if (
            match.status is not MatchStatus.MATCHED
            or match.measurement_id is None
            or match.gt_speed_kmh is None
            or match.predicted_speed_kmh is None
            or match.speed_uncertainty_kmh is None
            or match.speed_uncertainty_kmh <= 0.0
        ):
            continue
        window = window_by_id[match.measurement_id]
        midpoint_s = (window.frame_start + window.frame_end) / (2.0 * fps)
        sample = IntervalCalibrationSample(
            profile=profile,
            timestamp_s=midpoint_s,
            gt_speed_kmh=match.gt_speed_kmh,
            predicted_speed_kmh=match.predicted_speed_kmh,
            speed_uncertainty_kmh=match.speed_uncertainty_kmh,
        )
        samples.append(sample)
        input_rows.append(
            {
                "measurement_id": match.measurement_id,
                "frame_start": window.frame_start,
                "frame_end": window.frame_end,
                "timestamp_s": midpoint_s,
                "gt_speed_kmh": match.gt_speed_kmh,
                "predicted_speed_kmh": match.predicted_speed_kmh,
                "speed_uncertainty_kmh": match.speed_uncertainty_kmh,
            }
        )
    input_rows.sort(key=lambda row: str(row["measurement_id"]))
    calibration_input_hash = canonical_hash(input_rows)
    blocks = build_set03_calibration_blocks(samples)
    fit = fit_interval_calibration_for_profile(blocks, profile=profile)
    block_sample_counts = {
        block.block_id: len(block.normalized_absolute_residuals) for block in blocks
    }
    payload = {
        **asdict(fit),
        "calibration_input_hash": calibration_input_hash,
        "block_sample_counts": block_sample_counts,
        "same_split_calibration": True,
    }
    calibrated_metrics = build_match_metrics(matches, interval_calibration=fit.calibration)
    return payload, calibration_input_hash, calibrated_metrics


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
        os.rename(staging, output_path)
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
