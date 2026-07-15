from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import statistics
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from domain.speed.evidence import SpeedGroundTruthEvent

from ops.evidence.core import (
    canonical_hash,
    repository_provenance,
)
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.utfpr.geometry_interval import (
    GeometryIntervalEvent,
    assess_interval_acceptance,
    evaluate_geometry_intervals,
)
from ops.evidence.utfpr.metric_observation_cache import load_metric_observation_cache
from ops.evidence.utfpr.tuning import (
    assign_set01_block,
    build_nested_folds,
    is_training_event_for_fold,
    measurement_midpoint_s,
)

_SOURCE_FILES = {
    "development_manifest_sha256": "manifest.json",
    "structure_queue_sha256": "structure_queue.json",
    "predictions_sha256": "predictions.jsonl",
    "candidate_metrics_sha256": "candidate_metrics.json",
    "block_metrics_sha256": "block_metrics.json",
    "nis_diagnostics_sha256": "nis_diagnostics.json",
    "ledger_sha256": "ledger.json",
}
_OUTPUT_FILES = frozenset({"intervals.jsonl", "metrics.json", "folds.json", "ledger.json"})
_DENOMINATOR = 72
_MEASUREMENT_IDS_HASH = "fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214"
_FORBIDDEN_SET_MARKERS = frozenset({"set02", "set03", "set04", "set05"})
_BLOCKS = [
    {"id": "D0", "start_s": 0.0, "end_s": 60.0, "include_end": False},
    {"id": "D1", "start_s": 60.0, "end_s": 120.0, "include_end": False},
    {"id": "D2", "start_s": 120.0, "end_s": 180.0, "include_end": False},
    {"id": "D3", "start_s": 180.0, "end_s": 229.45, "include_end": True},
]


@dataclass(frozen=True)
class GeometryIntervalRunConfig:
    config_path: Path
    config_sha256: str
    repo_root: Path
    set_id: str
    claim_scope: str
    candidate_id: str
    expected_success_count: int
    expected_rejected_count: int
    expected_failed_count: int
    expected_mae_kmh: float
    expected_rmse_kmh: float
    expected_coverage: float
    development_dir: Path
    source_hashes: dict[str, str]
    truth_events_path: Path
    truth_events_sha256: str
    metric_cache_path: Path
    metric_cache_hash: str
    metric_observation_projection_hash: str
    denominator: int
    measurement_ids_hash: str
    distance_thresholds_m: tuple[float, float]
    minimum_calibration_samples_per_band: int
    maximum_overall_coverage_error: float
    p90_mean_width_global_ratio_max: float
    raw_nis_expected: tuple[float, float, float]
    output_path: Path
    may_trigger_set03: bool


def load_geometry_interval_run_config(
    config_path: Path,
    repo_root: Path,
) -> GeometryIntervalRunConfig:
    source = config_path.read_bytes()
    payload = _mapping(yaml.safe_load(source), "geometry interval config")
    expected_top_level = {
        "protocol_version",
        "dataset_id",
        "set_id",
        "split",
        "claim_scope",
        "dataset_access",
        "frozen_point_candidate",
        "inputs",
        "fixed_queue",
        "geometry_feature",
        "blocked_oof",
        "interval_calibration",
        "acceptance",
        "promotion",
        "output_path",
    }
    if set(payload) != expected_top_level or payload.get("protocol_version") != 1:
        raise ValueError("geometry interval config fields differ from protocol version 1")
    if (
        payload.get("dataset_id") != "utfpr"
        or payload.get("set_id") != "Set01"
        or payload.get("split") != "dev"
    ):
        raise ValueError("geometry interval config accepts only utfpr/Set01/dev")
    if payload.get("claim_scope") != "predictive_interval_only":
        raise ValueError("claim_scope must be predictive_interval_only")
    access = _mapping(payload.get("dataset_access"), "dataset access")
    if access != {
        "allowed": ["Set01"],
        "forbidden": ["Set02", "Set03", "Set04", "Set05"],
    }:
        raise ValueError("geometry interval protocol permits only Set01 access")

    point = _mapping(payload.get("frozen_point_candidate"), "frozen point candidate")
    if set(point) != {
        "candidate_id",
        "profile",
        "q_low",
        "velocity_initialization",
        "gap_fill_source_frames",
        "expected_success_count",
        "expected_rejected_count",
        "expected_failed_count",
        "expected_mae_kmh",
        "expected_rmse_kmh",
        "expected_coverage",
    }:
        raise ValueError("frozen point candidate fields differ from protocol")
    if (
        point.get("candidate_id") != "kalman_q0.20_zero"
        or point.get("profile") != "kalman"
        or _number(point.get("q_low"), "q_low") != 0.2
        or point.get("velocity_initialization") != "zero"
        or point.get("gap_fill_source_frames") != 0
    ):
        raise ValueError("frozen point candidate differs from kalman q0.20 zero")

    inputs = _mapping(payload.get("inputs"), "inputs")
    expected_input_fields = {
        "development_dir",
        "development_manifest_sha256",
        "structure_queue_sha256",
        "predictions_sha256",
        "candidate_metrics_sha256",
        "block_metrics_sha256",
        "nis_diagnostics_sha256",
        "ledger_sha256",
        "truth_events_path",
        "truth_events_sha256",
        "metric_cache_path",
        "metric_cache_hash",
        "metric_observation_projection_hash",
    }
    if set(inputs) != expected_input_fields:
        raise ValueError("geometry interval input fields differ from protocol")
    root = repo_root.resolve()
    development_dir = _repo_path(root, inputs["development_dir"], "development_dir")
    truth_path = _repo_path(root, inputs["truth_events_path"], "truth_events_path")
    cache_path = _repo_path(root, inputs["metric_cache_path"], "metric_cache_path")
    for path in (development_dir, truth_path, cache_path):
        components = tuple(part.casefold() for part in path.parts)
        if not any("set01" in part for part in components) or any(
            marker in part for marker in _FORBIDDEN_SET_MARKERS for part in components
        ):
            raise ValueError("geometry interval inputs must reference Set01 only")
    source_hashes = {
        field_name: _sha(inputs.get(field_name), field_name)
        for field_name in (
            "development_manifest_sha256",
            "structure_queue_sha256",
            "predictions_sha256",
            "candidate_metrics_sha256",
            "block_metrics_sha256",
            "nis_diagnostics_sha256",
            "ledger_sha256",
        )
    }

    fixed = _mapping(payload.get("fixed_queue"), "fixed queue")
    if set(fixed) != {"denominator", "measurement_ids_hash"}:
        raise ValueError("fixed queue fields differ from protocol")
    geometry = _mapping(payload.get("geometry_feature"), "geometry feature")
    if (
        geometry.get("name") != "median_world_y_m"
        or geometry.get("source") != "metric_observation_v2.world_point_m[1]"
        or geometry.get("frame_window") != "inclusive_frame_start_frame_end"
        or geometry.get("bands") != ["near", "middle", "far"]
    ):
        raise ValueError("geometry feature differs from the frozen protocol")
    thresholds = _two_floats(geometry.get("thresholds_m"), "distance thresholds")

    blocked = _mapping(payload.get("blocked_oof"), "blocked OOF")
    if (
        _number(blocked.get("purge_seconds"), "purge_seconds") != 5.0
        or blocked.get("point_prediction_crossfit") != "nested_outer_inner"
        or blocked.get("outer_validation_truth_excluded_from_all_inner_fits") is not True
        or blocked.get("inner_residual_pool") != "cross_fitted_within_outer_training_blocks"
        or blocked.get("blocks") != _BLOCKS
    ):
        raise ValueError("blocked OOF differs from the frozen protocol")

    calibration = _mapping(payload.get("interval_calibration"), "interval calibration")
    if (
        calibration.get("nonconformity") != "absolute_speed_error_kmh"
        or calibration.get("quantiles") != [0.5, 0.9]
        or calibration.get("order_statistic") != "min_n_ceil_n_plus_1_times_p"
        or calibration.get("interpolation") is not False
        or calibration.get("lower_speed_bound_kmh") != 0.0
        or calibration.get("global_comparator") != "same_fold_single_global_quantile"
        or calibration.get("fallback") != "forbidden"
    ):
        raise ValueError("interval calibration differs from the frozen protocol")
    minimum_samples = _positive_int(
        calibration.get("minimum_calibration_samples_per_band"),
        "minimum calibration samples",
    )

    acceptance = _mapping(payload.get("acceptance"), "acceptance")
    raw_nis = _mapping(acceptance.get("raw_nis"), "raw NIS acceptance")
    required_true = (
        "point_prediction_identity_required",
        "fixed_denominator_required",
        "interval_availability_equals_point_success_rate",
        "wilson_must_contain_nominal_by_block",
        "wilson_must_contain_nominal_by_band",
        "weighted_band_calibration_error_not_above_global",
    )
    if any(acceptance.get(field_name) is not True for field_name in required_true):
        raise ValueError("acceptance gates differ from the frozen protocol")
    if (
        _number(acceptance.get("maximum_overall_coverage_error"), "coverage error") != 0.05
        or _number(acceptance.get("wilson_confidence_level"), "Wilson confidence") != 0.95
        or _number(acceptance.get("p90_mean_width_global_ratio_max"), "P90 width ratio") != 1.05
        or raw_nis.get("status") != "failed"
        or raw_nis.get("mean_range") != [1.0, 3.0]
        or _number(raw_nis.get("p95_max"), "raw NIS P95 maximum") != 5.99
        or _number(raw_nis.get("above_9_21_ratio_max"), "raw NIS tail maximum") != 0.01
    ):
        raise ValueError("raw NIS failure must remain frozen")
    promotion = _mapping(payload.get("promotion"), "promotion")
    if promotion != {
        "selection_eligible_for_speed_algorithm": False,
        "may_trigger_set03": False,
        "reason": "raw_nis_gate_failed",
    }:
        raise ValueError("promotion must remain disabled after raw NIS failure")

    return GeometryIntervalRunConfig(
        config_path=config_path.resolve(),
        config_sha256=hashlib.sha256(source).hexdigest(),
        repo_root=root,
        set_id="Set01",
        claim_scope="predictive_interval_only",
        candidate_id="kalman_q0.20_zero",
        expected_success_count=_non_negative_int(
            point.get("expected_success_count"), "expected success count"
        ),
        expected_rejected_count=_non_negative_int(
            point.get("expected_rejected_count"), "expected rejected count"
        ),
        expected_failed_count=_non_negative_int(
            point.get("expected_failed_count"), "expected failed count"
        ),
        expected_mae_kmh=_number(point.get("expected_mae_kmh"), "expected MAE"),
        expected_rmse_kmh=_number(point.get("expected_rmse_kmh"), "expected RMSE"),
        expected_coverage=_number(point.get("expected_coverage"), "expected coverage"),
        development_dir=development_dir,
        source_hashes=source_hashes,
        truth_events_path=truth_path,
        truth_events_sha256=_sha(inputs.get("truth_events_sha256"), "truth_events_sha256"),
        metric_cache_path=cache_path,
        metric_cache_hash=_sha(inputs.get("metric_cache_hash"), "metric_cache_hash"),
        metric_observation_projection_hash=_sha(
            inputs.get("metric_observation_projection_hash"),
            "metric_observation_projection_hash",
        ),
        denominator=_frozen_denominator(fixed.get("denominator")),
        measurement_ids_hash=_frozen_measurement_ids_hash(fixed.get("measurement_ids_hash")),
        distance_thresholds_m=thresholds,
        minimum_calibration_samples_per_band=minimum_samples,
        maximum_overall_coverage_error=_number(
            acceptance.get("maximum_overall_coverage_error"),
            "maximum overall coverage error",
        ),
        p90_mean_width_global_ratio_max=_number(
            acceptance.get("p90_mean_width_global_ratio_max"),
            "P90 mean width ratio",
        ),
        raw_nis_expected=(
            _number(raw_nis.get("expected_mean"), "expected raw NIS mean"),
            _number(raw_nis.get("expected_p95"), "expected raw NIS P95"),
            _number(
                raw_nis.get("expected_above_9_21_ratio"),
                "expected raw NIS tail",
            ),
        ),
        output_path=_repo_path(root, payload.get("output_path"), "output_path"),
        may_trigger_set03=False,
    )


def run_set01_geometry_interval(config_path: Path, repo_root: Path) -> Path:
    config = load_geometry_interval_run_config(config_path, repo_root)
    if config.output_path.exists() or config.output_path.is_symlink():
        raise FileExistsError(config.output_path)
    source_paths, source_bytes, truth_bytes = _read_verified_sources(config)
    source_manifest = _load_json_bytes(
        source_bytes["development_manifest_sha256"],
        "manifest.json",
    )
    _verify_source_manifest(config, source_manifest)
    structure_queue = _load_json_bytes(
        source_bytes["structure_queue_sha256"],
        "structure_queue.json",
    )
    measurement_ids = _queue_measurement_ids(config, structure_queue)
    prediction_rows = _selected_predictions(
        source_bytes["predictions_sha256"],
        candidate_id=config.candidate_id,
        measurement_ids=measurement_ids,
    )
    truths = _truth_by_id(truth_bytes, measurement_ids)
    cache = load_metric_observation_cache(
        config.metric_cache_path,
        expected_metric_cache_hash=config.metric_cache_hash,
    )
    if (
        cache.manifest.get("set_id") != "Set01"
        or cache.manifest.get("split") != "dev"
        or cache.manifest.get("metric_observation_projection_hash")
        != config.metric_observation_projection_hash
    ):
        raise ValueError("metric cache differs from the frozen Set01 identity")
    events = _build_events(prediction_rows, truths, cache.observations)
    block_metrics = _load_json_bytes(source_bytes["block_metrics_sha256"], "block_metrics.json")
    outer_affines, training_ids_by_block = _outer_affines(
        block_metrics,
        config.candidate_id,
    )
    _verify_outer_training_ids(events, training_ids_by_block)
    expected_points = _frozen_point_predictions(events, outer_affines)
    evaluation = evaluate_geometry_intervals(
        events,
        outer_lane_affines=outer_affines,
        distance_thresholds_m=config.distance_thresholds_m,
        minimum_calibration_samples_per_band=config.minimum_calibration_samples_per_band,
    )
    records = _records(evaluation)
    actual_points = _point_prediction_projection(records)
    if actual_points != expected_points:
        raise ValueError("interval calibration changed frozen point predictions")
    point_prediction_hash = canonical_hash(actual_points)
    point_metrics = _mapping(evaluation.get("point_metrics"), "point metrics")
    candidate_metrics = _load_json_bytes(
        source_bytes["candidate_metrics_sha256"],
        "candidate_metrics.json",
    )
    _verify_point_metrics(config, point_metrics, candidate_metrics)
    raw_nis = _raw_nis(
        _load_json_bytes(source_bytes["nis_diagnostics_sha256"], "nis_diagnostics.json"),
        config,
    )
    raw_nis_passed = (
        1.0 <= raw_nis["mean"] <= 3.0
        and raw_nis["p95"] <= 5.99
        and raw_nis["above_9_21_ratio"] <= 0.01
    )
    if raw_nis_passed:
        raise ValueError("raw NIS unexpectedly differs from the frozen failed status")
    acceptance = assess_interval_acceptance(
        evaluation,
        maximum_overall_coverage_error=config.maximum_overall_coverage_error,
        p90_mean_width_global_ratio_max=config.p90_mean_width_global_ratio_max,
        raw_nis_passed=raw_nis_passed,
    )
    acceptance.update(
        {
            "point_prediction_identity": True,
            "point_prediction_hash": point_prediction_hash,
            "selection_eligible_for_speed_algorithm": False,
            "may_trigger_set03": False,
            "promotion_reason": "raw_nis_gate_failed",
        }
    )
    payloads = {
        "intervals.jsonl": b"".join(_json_bytes(row) for row in records),
        "metrics.json": _json_bytes(
            {
                "candidate_id": config.candidate_id,
                "claim_scope": config.claim_scope,
                "point_metrics": point_metrics,
                "interval_metrics": evaluation["interval_metrics"],
                "raw_nis": raw_nis,
            }
        ),
        "folds.json": _json_bytes(evaluation["folds"]),
        "ledger.json": _json_bytes(
            {
                **acceptance,
                "dataset_id": "utfpr",
                "set_id": "Set01",
                "fixed_denominator": config.denominator,
                "measurement_ids_hash": config.measurement_ids_hash,
                "source_development_manifest_sha256": config.source_hashes[
                    "development_manifest_sha256"
                ],
                "metric_cache_hash": config.metric_cache_hash,
            }
        ),
    }
    if set(payloads) != _OUTPUT_FILES:
        raise ValueError("geometry interval outputs differ from the frozen contract")
    output_hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in sorted(payloads.items())
    }
    provenance = repository_provenance(
        config.repo_root,
        config={"config_sha256": config.config_sha256},
        dataset_paths=(
            config.config_path,
            *source_paths.values(),
            config.truth_events_path,
            config.metric_cache_path / "metric_cache_manifest.json",
        ),
        observation_cache_hash=config.metric_cache_hash,
        command=_reproduction_command(config),
        random_seed=0,
    )
    _verify_source_snapshots_unchanged(config, source_paths, source_bytes, truth_bytes)
    manifest = {
        **provenance,
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_geometry_interval",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "claim_scope": config.claim_scope,
        "candidate_id": config.candidate_id,
        "config_path": str(config.config_path),
        "config_sha256": config.config_sha256,
        "source_hashes": {
            **config.source_hashes,
            "truth_events_sha256": config.truth_events_sha256,
            "metric_cache_hash": config.metric_cache_hash,
            "metric_observation_projection_hash": config.metric_observation_projection_hash,
            "point_prediction_hash": point_prediction_hash,
        },
        "fixed_denominator": config.denominator,
        "measurement_ids_hash": config.measurement_ids_hash,
        "raw_nis_status": "failed",
        "selection_eligible_for_speed_algorithm": False,
        "may_trigger_set03": False,
        "output_hashes": output_hashes,
    }
    _verify_source_snapshots_unchanged(config, source_paths, source_bytes, truth_bytes)
    _publish(config.output_path, {**payloads, "manifest.json": _json_bytes(manifest)})
    return config.output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run UTFPR Set01 geometry-stratified interval calibration"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[4],
    )
    args = parser.parse_args(argv)
    print(run_set01_geometry_interval(args.config, args.repo_root))
    return 0


def _reproduction_command(config: GeometryIntervalRunConfig) -> str:
    return (
        "PYTHONPATH=backend uv run --locked python -m "
        "ops.evidence.utfpr.geometry_interval_run "
        f"--config {config.config_path} --repo-root {config.repo_root}"
    )


def _read_verified_sources(
    config: GeometryIntervalRunConfig,
) -> tuple[dict[str, Path], dict[str, bytes], bytes]:
    paths = {
        hash_name: config.development_dir / file_name
        for hash_name, file_name in _SOURCE_FILES.items()
    }
    contents = {
        hash_name: _read_verified_bytes(path, config.source_hashes[hash_name])
        for hash_name, path in paths.items()
    }
    truth_bytes = _read_verified_bytes(config.truth_events_path, config.truth_events_sha256)
    return paths, contents, truth_bytes


def _read_verified_bytes(path: Path, expected_sha256: str) -> bytes:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"{path.name} SHA256 differs from the frozen protocol")
    return content


def _verify_source_snapshots_unchanged(
    config: GeometryIntervalRunConfig,
    paths: Mapping[str, Path],
    source_bytes: Mapping[str, bytes],
    truth_bytes: bytes,
) -> None:
    for hash_name, path in paths.items():
        if (
            hashlib.sha256(path.read_bytes()).digest()
            != hashlib.sha256(source_bytes[hash_name]).digest()
        ):
            raise ValueError(f"{path.name} changed during the run")
    if (
        hashlib.sha256(config.truth_events_path.read_bytes()).digest()
        != hashlib.sha256(truth_bytes).digest()
    ):
        raise ValueError("truth events changed during the run")


def _verify_source_manifest(
    config: GeometryIntervalRunConfig,
    manifest: Mapping[str, object],
) -> None:
    if (
        manifest.get("artifact_kind") != "utfpr_set01_metric_development"
        or manifest.get("dataset_id") != "utfpr"
        or manifest.get("set_id") != "Set01"
        or manifest.get("split") != "dev"
        or manifest.get("observation_cache_hash") != config.metric_cache_hash
    ):
        raise ValueError("source development manifest identity differs from protocol")
    output_hashes = _mapping(manifest.get("output_hashes"), "source output hashes")
    for hash_name, file_name in _SOURCE_FILES.items():
        if hash_name == "development_manifest_sha256":
            continue
        if output_hashes.get(file_name) != config.source_hashes[hash_name]:
            raise ValueError(f"source manifest does not bind {file_name}")


def _queue_measurement_ids(
    config: GeometryIntervalRunConfig,
    payload: Mapping[str, object],
) -> tuple[str, ...]:
    raw = payload.get("measurement_ids")
    if not isinstance(raw, list) or any(not isinstance(value, str) for value in raw):
        raise ValueError("structure queue measurement IDs are invalid")
    values = tuple(raw)
    if (
        len(values) != config.denominator
        or len(set(values)) != len(values)
        or canonical_hash(list(values)) != config.measurement_ids_hash
        or payload.get("structure_eligible_count") != config.denominator
    ):
        raise ValueError("structure queue differs from the frozen 72 events")
    return values


def _selected_predictions(
    content: bytes,
    *,
    candidate_id: str,
    measurement_ids: tuple[str, ...],
) -> tuple[dict[str, object], ...]:
    rows: list[dict[str, object]] = []
    for line in content.decode("utf-8").splitlines():
        value = _mapping(json.loads(line), "prediction row")
        if value.get("candidate_id") == candidate_id:
            rows.append(value)
    ordered = tuple(sorted(rows, key=lambda row: str(row.get("measurement_id"))))
    if tuple(str(row.get("measurement_id")) for row in ordered) != tuple(sorted(measurement_ids)):
        raise ValueError("candidate predictions differ from the fixed queue")
    return ordered


def _truth_by_id(
    content: bytes,
    measurement_ids: tuple[str, ...],
) -> dict[str, SpeedGroundTruthEvent]:
    truths = tuple(_truth_events_from_bytes(content))
    by_id = {truth.measurement_id: truth for truth in truths}
    if len(by_id) != len(truths) or set(measurement_ids) - set(by_id):
        raise ValueError("Set01 truth does not cover the fixed queue exactly once")
    if any(truth.dataset_id != "utfpr" or truth.eligible_group != "Set01" for truth in truths):
        raise ValueError("truth events must belong to the Set01 eligible cohort")
    return {measurement_id: by_id[measurement_id] for measurement_id in measurement_ids}


def _truth_events_from_bytes(content: bytes) -> list[SpeedGroundTruthEvent]:
    rows = csv.DictReader(io.StringIO(content.decode("utf-8"), newline=""))
    return [
        SpeedGroundTruthEvent(
            dataset_id=row["dataset_id"],
            clip=row["clip"],
            camera_id=row["camera_id"],
            measurement_id=row["measurement_id"],
            measurement_line=row["measurement_line"],
            lane_id=_optional_text(row.get("lane_id")),
            timestamp_s=_optional_float(row.get("timestamp_s")),
            frame_index=_optional_int(row.get("frame_index")),
            class_name=row.get("class_name") or "vehicle",
            gt_speed_kmh=float(row["gt_speed_kmh"]),
            source=row["source"],
            confidence=float(row.get("confidence") or 1.0),
            frame_start=_optional_int(row.get("frame_start")),
            frame_end=_optional_int(row.get("frame_end")),
            anchor_bbox_xyxy=_optional_bbox(row.get("anchor_bbox_xyxy")),
            eligible_group=_optional_text(row.get("eligible_group")),
        )
        for row in rows
    ]


def _build_events(
    predictions: tuple[dict[str, object], ...],
    truths: Mapping[str, SpeedGroundTruthEvent],
    observations: Sequence[object],
) -> tuple[GeometryIntervalEvent, ...]:
    by_tracker: dict[int, list[Any]] = defaultdict(list)
    for row in observations:
        tracker_id = getattr(row, "tracker_id", None)
        if isinstance(tracker_id, bool) or not isinstance(tracker_id, int):
            raise ValueError("metric observation tracker IDs must be integers")
        by_tracker[tracker_id].append(row)
    events: list[GeometryIntervalEvent] = []
    for prediction in predictions:
        measurement_id = _text(prediction.get("measurement_id"), "measurement_id")
        truth = truths[measurement_id]
        frame_start = _int(prediction.get("frame_start"), "frame_start")
        frame_end = _int(prediction.get("frame_end"), "frame_end")
        tracker_id = _int(prediction.get("tracker_id"), "tracker_id")
        if (
            truth.frame_start != frame_start
            or truth.frame_end != frame_end
            or truth.dataset_id != prediction.get("dataset_id")
            or truth.clip != prediction.get("clip")
            or truth.camera_id != prediction.get("camera_id")
        ):
            raise ValueError("prediction and truth physical-window identity differs")
        window_rows = tuple(
            row
            for row in by_tracker.get(tracker_id, ())
            if frame_start <= row.frame_index <= frame_end
        )
        if not window_rows:
            raise ValueError(f"{measurement_id} has no V2 observations in its physical window")
        lane_ids = {row.lane_id for row in window_rows}
        if len(lane_ids) != 1 or None in lane_ids:
            raise ValueError(f"{measurement_id} has no unique V2 lane")
        lane_id = str(next(iter(lane_ids)))
        if prediction.get("lane_id") != lane_id:
            raise ValueError("prediction lane differs from V2 geometry lane")
        timestamp = measurement_midpoint_s(frame_start, frame_end)
        status = _text(prediction.get("status"), "prediction status")
        raw_speed = prediction.get("raw_speed_kmh")
        events.append(
            GeometryIntervalEvent(
                measurement_id=measurement_id,
                timestamp_s=timestamp,
                block_id=assign_set01_block(timestamp),
                lane_id=lane_id,
                distance_m=statistics.median(row.world_point_m[1] for row in window_rows),
                status=status,
                reason=(
                    None
                    if prediction.get("reason") is None
                    else _text(prediction.get("reason"), "prediction reason")
                ),
                raw_speed_kmh=None if raw_speed is None else _number(raw_speed, "raw speed"),
                gt_speed_kmh=truth.gt_speed_kmh,
            )
        )
    return tuple(events)


def _outer_affines(
    payload: Mapping[str, object],
    candidate_id: str,
) -> tuple[dict[str, dict[str, tuple[float, float]]], dict[str, tuple[str, ...]]]:
    candidates = _mapping(payload.get("candidates"), "block candidates")
    candidate = _mapping(candidates.get(candidate_id), "candidate block metrics")
    folds = candidate.get("folds")
    if not isinstance(folds, list) or len(folds) != 4:
        raise ValueError("candidate requires four frozen outer folds")
    affines: dict[str, dict[str, tuple[float, float]]] = {}
    training_ids: dict[str, tuple[str, ...]] = {}
    for raw_fold in folds:
        fold = _mapping(raw_fold, "outer fold")
        block_id = _text(fold.get("validation_block"), "validation block")
        calibration = _mapping(fold.get("calibration"), "outer calibration")
        if (
            calibration.get("mode") != "per_lane_affine"
            or calibration.get("lane_affine_fallbacks") != {}
        ):
            raise ValueError("outer point calibration must be fallback-free per-lane affine")
        raw_affines = _mapping(calibration.get("lane_affines"), "outer lane affines")
        affines[block_id] = {
            str(lane_id): (
                _number(_mapping(value, "lane affine").get("slope"), "lane slope"),
                _number(_mapping(value, "lane affine").get("offset"), "lane offset"),
            )
            for lane_id, value in raw_affines.items()
        }
        raw_ids = fold.get("training_measurement_ids")
        if not isinstance(raw_ids, list) or any(not isinstance(value, str) for value in raw_ids):
            raise ValueError("outer fold training IDs are invalid")
        training_ids[block_id] = tuple(raw_ids)
    if set(affines) != {"D0", "D1", "D2", "D3"}:
        raise ValueError("outer point calibration must cover all Set01 blocks")
    return affines, training_ids


def _verify_outer_training_ids(
    events: tuple[GeometryIntervalEvent, ...],
    actual_by_block: Mapping[str, tuple[str, ...]],
) -> None:
    for fold in build_nested_folds():
        expected = tuple(
            row.measurement_id
            for row in events
            if row.status == "success" and is_training_event_for_fold(row.timestamp_s, fold)
        )
        if actual_by_block.get(fold.validation_block) != expected:
            raise ValueError("outer point calibration training IDs differ from frozen v3")


def _frozen_point_predictions(
    events: tuple[GeometryIntervalEvent, ...],
    outer_affines: Mapping[str, Mapping[str, tuple[float, float]]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for event in events:
        prediction: float | None = None
        if event.status == "success":
            assert event.lane_id is not None and event.raw_speed_kmh is not None
            slope, offset = outer_affines[event.block_id][event.lane_id]
            prediction = slope * event.raw_speed_kmh + offset
        rows.append(
            {
                "measurement_id": event.measurement_id,
                "status": event.status,
                "reason": event.reason,
                "point_prediction_kmh": prediction,
            }
        )
    return sorted(rows, key=lambda row: str(row["measurement_id"]))


def _point_prediction_projection(records: tuple[dict[str, object], ...]) -> list[dict[str, object]]:
    return [
        {
            "measurement_id": row["measurement_id"],
            "status": row["status"],
            "reason": row["reason"],
            "point_prediction_kmh": row["point_prediction_kmh"],
        }
        for row in records
    ]


def _verify_point_metrics(
    config: GeometryIntervalRunConfig,
    actual: Mapping[str, object],
    source: Mapping[str, object],
) -> None:
    candidates = _mapping(source.get("candidates"), "candidate metrics")
    candidate = _mapping(candidates.get(config.candidate_id), "frozen candidate metrics")
    expected = _mapping(candidate.get("pooled_oof"), "frozen pooled OOF metrics")
    checks = {
        "denominator": config.denominator,
        "success_count": config.expected_success_count,
        "rejected_count": config.expected_rejected_count,
        "failed_count": config.expected_failed_count,
    }
    if any(_int(actual.get(name), name) != value for name, value in checks.items()):
        raise ValueError("point prediction counts differ from the frozen candidate")
    float_checks = {
        "mae_kmh": config.expected_mae_kmh,
        "rmse_kmh": config.expected_rmse_kmh,
        "coverage": config.expected_coverage,
    }
    for name, value in float_checks.items():
        if not math.isclose(_number(actual.get(name), name), value, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"point {name} differs from the frozen config")
        if not math.isclose(_number(expected.get(name), name), value, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"source candidate {name} differs from the frozen config")


def _raw_nis(
    payload: Mapping[str, object],
    config: GeometryIntervalRunConfig,
) -> dict[str, float | int]:
    candidate = _mapping(payload.get(config.candidate_id), "candidate NIS")
    scales = _mapping(candidate.get("scales"), "candidate NIS scales")
    scale_one = _mapping(scales.get("1"), "candidate NIS scale 1")
    result: dict[str, float | int] = {
        "sample_count": _int(scale_one.get("sample_count"), "NIS sample count"),
        "mean": _number(scale_one.get("mean"), "NIS mean"),
        "p95": _number(scale_one.get("p95"), "NIS P95"),
        "above_9_21_ratio": _number(scale_one.get("above_9_21_ratio"), "NIS tail"),
    }
    for actual, expected in zip(
        (result["mean"], result["p95"], result["above_9_21_ratio"]),
        config.raw_nis_expected,
        strict=True,
    ):
        if not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("raw NIS differs from the frozen failed diagnostic")
    return result


def _records(evaluation: Mapping[str, object]) -> tuple[dict[str, object], ...]:
    value = evaluation.get("records")
    if not isinstance(value, tuple) or any(not isinstance(row, dict) for row in value):
        raise ValueError("geometry interval records are invalid")
    return value


def _publish(output_path: Path, payloads: Mapping[str, bytes]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.", dir=output_path.parent))
    try:
        for name, content in payloads.items():
            (temporary / name).write_bytes(content)
        rename_directory_noreplace(temporary, output_path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _load_json_bytes(content: bytes, label: str) -> dict[str, Any]:
    return _mapping(json.loads(content), label)


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _repo_path(root: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a repository-relative path")
    path = (root / value).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must stay within the repository") from exc
    return path


def _sha(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _positive_int(value: object, label: str) -> int:
    result = _non_negative_int(value, label)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def _non_negative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _two_floats(value: object, label: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} must contain two values")
    result = (_number(value[0], label), _number(value[1], label))
    if result[0] >= result[1]:
        raise ValueError(f"{label} must be strictly increasing")
    return result


def _frozen_denominator(value: object) -> int:
    denominator = _positive_int(value, "denominator")
    if denominator != _DENOMINATOR:
        raise ValueError("fixed queue denominator must remain 72")
    return denominator


def _frozen_measurement_ids_hash(value: object) -> str:
    result = _sha(value, "measurement_ids_hash")
    if result != _MEASUREMENT_IDS_HASH:
        raise ValueError("fixed queue measurement IDs hash differs from protocol")
    return result


def _optional_text(value: object) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    return str(value).strip()


def _optional_float(value: object) -> float | None:
    text = _optional_text(value)
    return None if text is None else float(text)


def _optional_int(value: object) -> int | None:
    text = _optional_text(value)
    return None if text is None else int(text)


def _optional_bbox(value: object) -> tuple[float, float, float, float] | None:
    text = _optional_text(value)
    if text is None:
        return None
    parsed = json.loads(text)
    if not isinstance(parsed, list) or len(parsed) != 4:
        raise ValueError("anchor_bbox_xyxy must contain four values")
    return tuple(float(item) for item in parsed)  # type: ignore[return-value]


if __name__ == "__main__":
    raise SystemExit(main())
