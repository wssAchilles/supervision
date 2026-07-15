from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from domain.speed.lane_scale_calibration import (
    LaneScaleCalibrationMode,
    LaneScaleCalibrationSample,
    LaneSpeedCalibration,
    fit_lane_speed_calibration,
)

from ops.evidence.core import canonical_hash, repository_provenance
from ops.evidence.utfpr.geometry_interval import GeometryIntervalEvent
from ops.evidence.utfpr.geometry_interval_run import (
    _build_events,
    _load_json_bytes,
    _outer_affines,
    _publish,
    _selected_predictions,
    _truth_by_id,
    _verify_outer_training_ids,
)
from ops.evidence.utfpr.metric_development.runner import _calibration_mapping
from ops.evidence.utfpr.metric_observation_cache import load_metric_observation_cache
from ops.evidence.utfpr.tuning import build_nested_folds, is_training_event_for_fold

_CANDIDATES = ("baseline", "treatment")
_SCENARIOS = (
    "raw_none",
    "candidate_own",
    "baseline_shared",
    "kalman_shared",
    "pooled_shared_equal_candidate_weight",
)
_SHARED_SCENARIOS = _SCENARIOS[2:]
_DENOMINATOR = 72
_TOLERANCE = 1.0e-12
_MEASUREMENT_IDS_HASH = "fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214"
_PROTOCOL_SHA256 = "df9d8e6e1ceb4b20c5586bc8ad9d384a2e71e252d2cb8e232404b5602bcd2cc3"
_SOURCE_FILES = {
    "development_manifest_sha256": "manifest.json",
    "structure_queue_sha256": "structure_queue.json",
    "predictions_sha256": "predictions.jsonl",
    "candidate_metrics_sha256": "candidate_metrics.json",
    "block_metrics_sha256": "block_metrics.json",
}


@dataclass(frozen=True)
class SharedCalibrationAuditConfig:
    config_path: Path
    config_sha256: str
    repo_root: Path
    claim_scope: str
    development_dir: Path
    source_hashes: dict[str, str]
    truth_events_path: Path
    truth_events_sha256: str
    metric_cache_path: Path
    metric_cache_hash: str
    denominator: int
    measurement_ids_hash: str
    baseline_candidate_id: str
    treatment_candidate_id: str
    output_path: Path


def load_shared_calibration_audit_config(
    config_path: Path,
    repo_root: Path,
) -> SharedCalibrationAuditConfig:
    content = config_path.read_bytes()
    payload = _dict(yaml.safe_load(content), "shared calibration config")
    if (
        payload.get("dataset_id") != "utfpr"
        or payload.get("set_id") != "Set01"
        or payload.get("split") != "dev"
    ):
        raise ValueError("shared calibration audit accepts only utfpr/Set01/dev")
    config_hash = hashlib.sha256(content).hexdigest()
    if config_hash != _PROTOCOL_SHA256:
        raise ValueError("shared calibration config differs from frozen protocol v1")

    root = repo_root.resolve()
    inputs = _dict(payload.get("inputs"), "inputs")
    fixed_queue = _dict(payload.get("fixed_queue"), "fixed_queue")
    candidates = _dict(payload.get("candidates"), "candidates")
    baseline = _dict(candidates.get("baseline"), "baseline candidate")
    treatment = _dict(candidates.get("treatment"), "treatment candidate")
    if fixed_queue != {
        "denominator": _DENOMINATOR,
        "measurement_ids_hash": _MEASUREMENT_IDS_HASH,
    }:
        raise ValueError("shared calibration audit requires the frozen 72-event queue")
    if (
        baseline.get("candidate_id") != "baseline_regression"
        or treatment.get("candidate_id") != "kalman_q0.20_zero"
    ):
        raise ValueError("shared calibration candidate pair differs from protocol")
    paths = {
        "development_dir": _repo_path(root, inputs.get("development_dir"), "development_dir"),
        "truth_events_path": _repo_path(root, inputs.get("truth_events_path"), "truth_events_path"),
        "metric_cache_path": _repo_path(root, inputs.get("metric_cache_path"), "metric_cache_path"),
        "output_path": _repo_path(root, payload.get("output_path"), "output_path"),
    }
    for label, path in paths.items():
        _require_set01_path(path, label)
    return SharedCalibrationAuditConfig(
        config_path=config_path.resolve(),
        config_sha256=config_hash,
        repo_root=root,
        claim_scope=_text(payload.get("claim_scope"), "claim_scope"),
        development_dir=paths["development_dir"],
        source_hashes={key: _sha256(inputs.get(key), key) for key in _SOURCE_FILES},
        truth_events_path=paths["truth_events_path"],
        truth_events_sha256=_sha256(inputs.get("truth_events_sha256"), "truth_events_sha256"),
        metric_cache_path=paths["metric_cache_path"],
        metric_cache_hash=_sha256(inputs.get("metric_cache_hash"), "metric_cache_hash"),
        denominator=_DENOMINATOR,
        measurement_ids_hash=_MEASUREMENT_IDS_HASH,
        baseline_candidate_id="baseline_regression",
        treatment_candidate_id="kalman_q0.20_zero",
        output_path=paths["output_path"],
    )


def run_set01_shared_calibration_audit(config_path: Path, repo_root: Path) -> Path:
    config = load_shared_calibration_audit_config(config_path, repo_root)
    if config.output_path.exists() or config.output_path.is_symlink():
        raise FileExistsError(config.output_path)
    source_paths = {
        key: config.development_dir / filename for key, filename in _SOURCE_FILES.items()
    }
    source_bytes = {
        key: _read_verified(path, config.source_hashes[key]) for key, path in source_paths.items()
    }
    truth_bytes = _read_verified(config.truth_events_path, config.truth_events_sha256)
    source_manifest = _load_json_bytes(source_bytes["development_manifest_sha256"], "manifest.json")
    _verify_source_manifest(config, source_manifest)
    queue = _load_json_bytes(source_bytes["structure_queue_sha256"], "structure_queue.json")
    measurement_ids = _queue_measurement_ids(config, queue)
    baseline_predictions = _selected_predictions(
        source_bytes["predictions_sha256"],
        candidate_id=config.baseline_candidate_id,
        measurement_ids=measurement_ids,
    )
    treatment_predictions = _selected_predictions(
        source_bytes["predictions_sha256"],
        candidate_id=config.treatment_candidate_id,
        measurement_ids=measurement_ids,
    )
    truths = _truth_by_id(truth_bytes, measurement_ids)
    cache = load_metric_observation_cache(
        config.metric_cache_path,
        expected_metric_cache_hash=config.metric_cache_hash,
    )
    source_projection_hash = _dict(
        source_manifest.get("source_hashes"), "source manifest hashes"
    ).get("metric_observation_projection_hash")
    if (
        cache.manifest.get("set_id") != "Set01"
        or cache.manifest.get("split") != "dev"
        or cache.manifest.get("metric_observation_projection_hash") != source_projection_hash
    ):
        raise ValueError("metric cache differs from frozen Set01 development source")
    baseline_events = _build_events(baseline_predictions, truths, cache.observations)
    treatment_events = _build_events(treatment_predictions, truths, cache.observations)
    block_metrics = _load_json_bytes(source_bytes["block_metrics_sha256"], "block_metrics.json")
    audit = evaluate_shared_calibration_attribution(baseline_events, treatment_events)
    _verify_frozen_folds(
        audit,
        block_metrics,
        config.baseline_candidate_id,
        config.treatment_candidate_id,
        baseline_events,
        treatment_events,
    )
    candidate_metrics = _load_json_bytes(
        source_bytes["candidate_metrics_sha256"], "candidate_metrics.json"
    )
    _verify_candidate_own_metrics(
        audit,
        candidate_metrics,
        block_metrics,
        config.baseline_candidate_id,
        config.treatment_candidate_id,
    )

    audit_bytes = _json_bytes(audit)
    output_hash = hashlib.sha256(audit_bytes).hexdigest()
    shared_gate_passed = _dict(audit.get("gate"), "audit gate").get("passed")
    if not isinstance(shared_gate_passed, bool):
        raise ValueError("audit gate result must be a boolean")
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
    _verify_sources_unchanged(config, source_paths, source_bytes, truth_bytes)
    manifest = {
        **provenance,
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_shared_calibration_audit",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "claim_scope": config.claim_scope,
        "config_path": str(config.config_path),
        "config_sha256": config.config_sha256,
        "source_hashes": {
            **config.source_hashes,
            "truth_events_sha256": config.truth_events_sha256,
            "metric_cache_hash": config.metric_cache_hash,
            "metric_observation_projection_hash": source_projection_hash,
        },
        "fixed_denominator": config.denominator,
        "measurement_ids_hash": config.measurement_ids_hash,
        "candidate_ids": [config.baseline_candidate_id, config.treatment_candidate_id],
        "shared_gate_passed": shared_gate_passed,
        "selection_eligible": False,
        "may_trigger_set03": False,
        "output_hashes": {"audit.json": output_hash},
    }
    _publish(
        config.output_path,
        {"audit.json": audit_bytes, "manifest.json": _json_bytes(manifest)},
    )
    return config.output_path


def evaluate_shared_calibration_attribution(
    baseline_events: Iterable[GeometryIntervalEvent],
    treatment_events: Iterable[GeometryIntervalEvent],
) -> dict[str, Any]:
    """Evaluate a fixed estimator pair under own and shared OOF lane affines."""
    baseline, treatment = _paired_events(baseline_events, treatment_events)
    required_lanes = tuple(
        sorted({str(row.lane_id) for row in baseline if row.status == "success"})
    )
    scenario_records: dict[str, dict[str, list[dict[str, object]]]] = {
        scenario: {candidate: [] for candidate in _CANDIDATES} for scenario in _SCENARIOS
    }
    folds: dict[str, object] = {}

    for fold in build_nested_folds():
        training_pairs = tuple(
            (left, right)
            for left, right in zip(baseline, treatment, strict=True)
            if left.status == right.status == "success"
            and is_training_event_for_fold(left.timestamp_s, fold)
        )
        validation_pairs = tuple(
            (left, right)
            for left, right in zip(baseline, treatment, strict=True)
            if left.block_id == fold.validation_block
        )
        baseline_fit = _fit_candidate(
            (left for left, _ in training_pairs),
            required_lanes=required_lanes,
            prefix="baseline",
        )
        treatment_fit = _fit_candidate(
            (right for _, right in training_pairs),
            required_lanes=required_lanes,
            prefix="treatment",
        )
        pooled_fit = _fit_pooled(training_pairs, required_lanes)
        calibrations = {
            "baseline": baseline_fit,
            "treatment": treatment_fit,
            "pooled_equal_candidate_weight": pooled_fit,
        }
        folds[fold.validation_block] = {
            "training_measurement_ids": [left.measurement_id for left, _ in training_pairs],
            "validation_measurement_ids": [left.measurement_id for left, _ in validation_pairs],
            "calibrations": {
                name: _calibration_mapping(calibration)
                for name, calibration in calibrations.items()
            },
        }
        scenario_calibrations: Mapping[
            str, tuple[LaneSpeedCalibration | None, LaneSpeedCalibration | None]
        ] = {
            "raw_none": (None, None),
            "candidate_own": (baseline_fit, treatment_fit),
            "baseline_shared": (baseline_fit, baseline_fit),
            "kalman_shared": (treatment_fit, treatment_fit),
            "pooled_shared_equal_candidate_weight": (pooled_fit, pooled_fit),
        }
        for scenario, (
            baseline_calibration,
            treatment_calibration,
        ) in scenario_calibrations.items():
            for left, right in validation_pairs:
                scenario_records[scenario]["baseline"].append(
                    _prediction_record(left, baseline_calibration)
                )
                scenario_records[scenario]["treatment"].append(
                    _prediction_record(right, treatment_calibration)
                )

    scenarios: dict[str, object] = {}
    for scenario in _SCENARIOS:
        candidates: dict[str, object] = {}
        for candidate in _CANDIDATES:
            records = tuple(
                sorted(
                    scenario_records[scenario][candidate],
                    key=lambda row: str(row["measurement_id"]),
                )
            )
            candidates[candidate] = {
                "metrics": _metrics(records),
                "by_block": {
                    block: _metrics(tuple(row for row in records if row["block_id"] == block))
                    for block in sorted(folds)
                },
                "records": records,
            }
        scenarios[scenario] = {
            "candidates": candidates,
            "paired": _paired_summary(candidates),
        }

    interaction = {
        "overall": _interaction(scenarios, block_id=None),
        "by_block": {block: _interaction(scenarios, block_id=block) for block in sorted(folds)},
    }
    gate = _shared_gate(scenarios)
    return {
        "fixed_denominator": _DENOMINATOR,
        "folds": folds,
        "scenarios": scenarios,
        "calibration_interaction": interaction,
        "gate": gate,
        "selection_eligible": False,
        "may_trigger_set03": False,
    }


def _paired_events(
    baseline_events: Iterable[GeometryIntervalEvent],
    treatment_events: Iterable[GeometryIntervalEvent],
) -> tuple[tuple[GeometryIntervalEvent, ...], tuple[GeometryIntervalEvent, ...]]:
    baseline = tuple(sorted(baseline_events, key=lambda row: row.measurement_id))
    treatment = tuple(sorted(treatment_events, key=lambda row: row.measurement_id))
    if len(baseline) != _DENOMINATOR or len(treatment) != _DENOMINATOR:
        raise ValueError("shared calibration audit requires the fixed 72-event denominator")
    if any(not isinstance(row, GeometryIntervalEvent) for row in (*baseline, *treatment)):
        raise TypeError("shared calibration events must be GeometryIntervalEvent values")
    if len({row.measurement_id for row in baseline}) != _DENOMINATOR:
        raise ValueError("baseline measurement IDs must be unique")
    for left, right in zip(baseline, treatment, strict=True):
        if (
            left.measurement_id,
            left.timestamp_s,
            left.block_id,
            left.lane_id,
            left.gt_speed_kmh,
        ) != (
            right.measurement_id,
            right.timestamp_s,
            right.block_id,
            right.lane_id,
            right.gt_speed_kmh,
        ):
            raise ValueError("candidate events differ outside raw estimator output")
        if (left.status == "success") != (right.status == "success"):
            raise ValueError("candidate success masks differ before calibration")
    return baseline, treatment


def _fit_candidate(
    events: Iterable[GeometryIntervalEvent],
    *,
    required_lanes: tuple[str, ...],
    prefix: str,
) -> LaneSpeedCalibration:
    rows = tuple(events)
    return _fit_samples(
        tuple(
            LaneScaleCalibrationSample(
                measurement_id=f"{prefix}:{row.measurement_id}",
                lane_id=str(row.lane_id),
                predicted_speed_kmh=_raw(row),
                gt_speed_kmh=row.gt_speed_kmh,
            )
            for row in rows
        ),
        required_lanes,
    )


def _fit_pooled(
    pairs: tuple[tuple[GeometryIntervalEvent, GeometryIntervalEvent], ...],
    required_lanes: tuple[str, ...],
) -> LaneSpeedCalibration:
    baseline_ids = tuple(left.measurement_id for left, _ in pairs)
    treatment_ids = tuple(right.measurement_id for _, right in pairs)
    if baseline_ids != treatment_ids:
        raise ValueError("pooled calibration requires paired candidate training events")
    return _fit_samples(
        tuple(
            LaneScaleCalibrationSample(
                measurement_id=f"{candidate}:{row.measurement_id}",
                lane_id=str(row.lane_id),
                predicted_speed_kmh=_raw(row),
                gt_speed_kmh=row.gt_speed_kmh,
            )
            for left, right in pairs
            for candidate, row in (("baseline", left), ("treatment", right))
        ),
        required_lanes,
    )


def _fit_samples(
    samples: tuple[LaneScaleCalibrationSample, ...],
    required_lanes: tuple[str, ...],
) -> LaneSpeedCalibration:
    fit = fit_lane_speed_calibration(
        samples,
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
        required_lane_ids=required_lanes,
    )
    if fit.lane_affine_fallbacks:
        raise ValueError("shared calibration audit forbids lane affine fallback")
    return fit


def _prediction_record(
    event: GeometryIntervalEvent,
    calibration: LaneSpeedCalibration | None,
) -> dict[str, object]:
    if event.status != "success":
        return {
            "measurement_id": event.measurement_id,
            "block_id": event.block_id,
            "status": event.status,
            "reason": event.reason,
            "predicted_speed_kmh": None,
            "gt_speed_kmh": event.gt_speed_kmh,
            "signed_error_kmh": None,
        }
    raw = _raw(event)
    try:
        prediction = raw if calibration is None else calibration.apply(raw, event.lane_id)
    except (OverflowError, ValueError):
        prediction = math.nan
    if not math.isfinite(prediction) or prediction < 0.0:
        return {
            "measurement_id": event.measurement_id,
            "block_id": event.block_id,
            "status": "failed",
            "reason": "nonfinite_or_negative_calibrated_speed",
            "predicted_speed_kmh": None,
            "gt_speed_kmh": event.gt_speed_kmh,
            "signed_error_kmh": None,
        }
    return {
        "measurement_id": event.measurement_id,
        "block_id": event.block_id,
        "status": "success",
        "reason": None,
        "predicted_speed_kmh": prediction,
        "gt_speed_kmh": event.gt_speed_kmh,
        "signed_error_kmh": prediction - event.gt_speed_kmh,
    }


def _metrics(records: tuple[dict[str, Any], ...]) -> dict[str, object]:
    errors = tuple(float(row["signed_error_kmh"]) for row in records if row["status"] == "success")
    denominator = len(records)
    absolute = tuple(abs(value) for value in errors)
    mse = statistics.fmean(value * value for value in errors) if errors else None
    return {
        "denominator": denominator,
        "n": len(errors),
        "success_count": len(errors),
        "rejected_count": sum(row["status"] == "rejected" for row in records),
        "failed_count": sum(row["status"] == "failed" for row in records),
        "coverage": len(errors) / denominator if denominator else 0.0,
        "mae_kmh": statistics.fmean(absolute) if absolute else None,
        "mse_kmh2": mse,
        "rmse_kmh": math.sqrt(mse) if mse is not None else None,
        "bias_kmh": statistics.fmean(errors) if errors else None,
    }


def _paired_summary(candidates: Mapping[str, Any]) -> dict[str, object]:
    baseline = _candidate_records(candidates, "baseline")
    treatment = _candidate_records(candidates, "treatment")
    baseline_success = {
        str(row["measurement_id"]) for row in baseline if row["status"] == "success"
    }
    treatment_success = {
        str(row["measurement_id"]) for row in treatment if row["status"] == "success"
    }
    by_block = {
        block: {
            "success_mask_identical": {
                str(row["measurement_id"])
                for row in baseline
                if row["block_id"] == block and row["status"] == "success"
            }
            == {
                str(row["measurement_id"])
                for row in treatment
                if row["block_id"] == block and row["status"] == "success"
            }
        }
        for block in sorted({str(row["block_id"]) for row in baseline})
    }
    baseline_by_id = {str(row["measurement_id"]): row for row in baseline}
    treatment_by_id = {str(row["measurement_id"]): row for row in treatment}
    common = sorted(baseline_success & treatment_success)
    gains = [
        abs(float(baseline_by_id[key]["signed_error_kmh"]))
        - abs(float(treatment_by_id[key]["signed_error_kmh"]))
        for key in common
    ]
    return {
        "success_mask_identical": baseline_success == treatment_success
        and all(bool(row["success_mask_identical"]) for row in by_block.values()),
        "by_block": by_block,
        "common_success_count": len(common),
        "improved_count": sum(value > _TOLERANCE for value in gains),
        "tied_count": sum(abs(value) <= _TOLERANCE for value in gains),
        "treatment_degraded_count": sum(value < -_TOLERANCE for value in gains),
    }


def _interaction(scenarios: Mapping[str, Any], *, block_id: str | None) -> dict[str, object]:
    cells: dict[str, dict[str, float | None]] = {}
    for calibration, scenario in (("baseline", "baseline_shared"), ("kalman", "kalman_shared")):
        for candidate in _CANDIDATES:
            estimator = "kalman" if candidate == "treatment" else candidate
            payload = _candidate_payload(scenarios, scenario, candidate)
            metrics = payload["metrics"] if block_id is None else payload["by_block"][block_id]
            cells[f"M_{estimator}_{calibration}"] = {
                "mae_kmh": _optional_metric(metrics.get("mae_kmh")),
                "mse_kmh2": _optional_metric(metrics.get("mse_kmh2")),
                "rmse_kmh": _optional_metric(metrics.get("rmse_kmh")),
            }
    return {
        "cells": cells,
        "mae_kmh": _interaction_difference(cells, "mae_kmh"),
        "mse_kmh2": _interaction_difference(cells, "mse_kmh2"),
        "rmse_interaction": None,
    }


def _interaction_difference(
    cells: Mapping[str, Mapping[str, float | None]],
    metric: str,
) -> float | None:
    values = (
        cells["M_kalman_kalman"][metric],
        cells["M_baseline_kalman"][metric],
        cells["M_kalman_baseline"][metric],
        cells["M_baseline_baseline"][metric],
    )
    if any(value is None for value in values):
        return None
    kalman_kalman, baseline_kalman, kalman_baseline, baseline_baseline = values
    assert kalman_kalman is not None
    assert baseline_kalman is not None
    assert kalman_baseline is not None
    assert baseline_baseline is not None
    return (kalman_kalman - baseline_kalman) - (kalman_baseline - baseline_baseline)


def _shared_gate(scenarios: Mapping[str, Any]) -> dict[str, object]:
    reasons: list[str] = []
    for scenario in _SHARED_SCENARIOS:
        payload = scenarios[scenario]
        paired = payload["paired"]
        if paired["success_mask_identical"] is not True:
            reasons.append(f"{scenario}:success_mask_differs")
        if paired["common_success_count"] != _DENOMINATOR:
            reasons.append(f"{scenario}:common_success_count_not_72")
        candidates = payload["candidates"]
        baseline = candidates["baseline"]
        treatment = candidates["treatment"]
        for metric in ("mae_kmh", "rmse_kmh"):
            baseline_value = _optional_metric(baseline["metrics"].get(metric))
            treatment_value = _optional_metric(treatment["metrics"].get(metric))
            if (
                baseline_value is None
                or treatment_value is None
                or not treatment_value < baseline_value - _TOLERANCE
            ):
                reasons.append(f"{scenario}:overall_{metric}_not_strictly_lower")
            for block in baseline["by_block"]:
                baseline_block = baseline["by_block"][block]
                treatment_block = treatment["by_block"][block]
                if (
                    baseline_block["success_count"] != baseline_block["denominator"]
                    or treatment_block["success_count"] != treatment_block["denominator"]
                ):
                    reasons.append(f"{scenario}:{block}_success_count_below_denominator")
                baseline_block_value = _optional_metric(baseline_block.get(metric))
                treatment_block_value = _optional_metric(treatment_block.get(metric))
                if (
                    baseline_block_value is None
                    or treatment_block_value is None
                    or treatment_block_value > baseline_block_value + _TOLERANCE
                ):
                    reasons.append(f"{scenario}:{block}_{metric}_worse")
    return {
        "tie_absolute_tolerance": _TOLERANCE,
        "shared_scenarios": list(_SHARED_SCENARIOS),
        "passed": not reasons,
        "reasons": reasons,
        "claim": "descriptive_calibration_attribution_for_fixed_Set01_pair",
    }


def _candidate_payload(
    scenarios: Mapping[str, Any], scenario: str, candidate: str
) -> Mapping[str, Any]:
    return scenarios[scenario]["candidates"][candidate]


def _candidate_records(candidates: Mapping[str, Any], candidate: str) -> tuple[dict[str, Any], ...]:
    return tuple(candidates[candidate]["records"])


def _optional_metric(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _raw(event: GeometryIntervalEvent) -> float:
    assert event.raw_speed_kmh is not None
    return event.raw_speed_kmh


def _verify_source_manifest(
    config: SharedCalibrationAuditConfig,
    manifest: Mapping[str, Any],
) -> None:
    if (
        manifest.get("artifact_kind") != "utfpr_set01_metric_development"
        or manifest.get("dataset_id") != "utfpr"
        or manifest.get("set_id") != "Set01"
        or manifest.get("split") != "dev"
        or manifest.get("observation_cache_hash") != config.metric_cache_hash
    ):
        raise ValueError("source development manifest differs from frozen Set01 identity")
    output_hashes = _dict(manifest.get("output_hashes"), "source output hashes")
    for key, filename in _SOURCE_FILES.items():
        if (
            key != "development_manifest_sha256"
            and output_hashes.get(filename) != (config.source_hashes[key])
        ):
            raise ValueError(f"source manifest does not bind {filename}")
    source_hashes = _dict(manifest.get("source_hashes"), "source hashes")
    if (
        source_hashes.get("truth_events_sha256") != config.truth_events_sha256
        or source_hashes.get("metric_cache_hash") != config.metric_cache_hash
    ):
        raise ValueError("source manifest truth or cache hash differs from protocol")


def _queue_measurement_ids(
    config: SharedCalibrationAuditConfig,
    payload: Mapping[str, Any],
) -> tuple[str, ...]:
    values = payload.get("measurement_ids")
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError("structure queue measurement IDs are invalid")
    result = tuple(values)
    if (
        len(result) != config.denominator
        or len(set(result)) != len(result)
        or canonical_hash(list(result)) != config.measurement_ids_hash
        or payload.get("structure_eligible_count") != config.denominator
    ):
        raise ValueError("structure queue differs from frozen 72 events")
    return result


def _verify_frozen_folds(
    audit: Mapping[str, Any],
    block_metrics: Mapping[str, Any],
    baseline_candidate_id: str,
    treatment_candidate_id: str,
    baseline_events: tuple[GeometryIntervalEvent, ...],
    treatment_events: tuple[GeometryIntervalEvent, ...],
) -> None:
    audit_folds = _dict(audit.get("folds"), "audit folds")
    for label, candidate_id, events in (
        ("baseline", baseline_candidate_id, baseline_events),
        ("treatment", treatment_candidate_id, treatment_events),
    ):
        frozen_affines, frozen_training_ids = _outer_affines(block_metrics, candidate_id)
        _verify_outer_training_ids(events, frozen_training_ids)
        frozen_validation_ids = _source_validation_ids(block_metrics, candidate_id)
        for block_id in sorted(frozen_affines):
            fold = _dict(audit_folds.get(block_id), f"audit fold {block_id}")
            if tuple(fold.get("training_measurement_ids", ())) != frozen_training_ids[block_id]:
                raise ValueError("audit training IDs differ from frozen source")
            if tuple(fold.get("validation_measurement_ids", ())) != frozen_validation_ids[block_id]:
                raise ValueError("audit validation IDs differ from frozen source")
            calibration = _dict(
                _dict(fold.get("calibrations"), "audit calibrations").get(label),
                f"audit {label} calibration",
            )
            actual_affines = _dict(calibration.get("lane_affines"), "audit lane affines")
            if calibration.get("lane_affine_fallbacks") != {}:
                raise ValueError("audit calibration used a forbidden lane fallback")
            for lane_id, (expected_slope, expected_offset) in frozen_affines[block_id].items():
                actual = _dict(actual_affines.get(lane_id), f"lane {lane_id} affine")
                if not (
                    math.isclose(
                        _float(actual.get("slope"), "affine slope"),
                        expected_slope,
                        rel_tol=0.0,
                        abs_tol=_TOLERANCE,
                    )
                    and math.isclose(
                        _float(actual.get("offset"), "affine offset"),
                        expected_offset,
                        rel_tol=0.0,
                        abs_tol=_TOLERANCE,
                    )
                ):
                    raise ValueError("recomputed outer affine differs from frozen source")


def _source_validation_ids(
    block_metrics: Mapping[str, Any],
    candidate_id: str,
) -> dict[str, tuple[str, ...]]:
    candidates = _dict(block_metrics.get("candidates"), "block candidates")
    candidate = _dict(candidates.get(candidate_id), "block candidate")
    folds = candidate.get("folds")
    if not isinstance(folds, list) or len(folds) != 4:
        raise ValueError("source candidate requires four folds")
    result: dict[str, tuple[str, ...]] = {}
    for value in folds:
        fold = _dict(value, "source fold")
        block_id = _text(fold.get("validation_block"), "validation block")
        measurement_ids = fold.get("validation_measurement_ids")
        if not isinstance(measurement_ids, list) or any(
            not isinstance(item, str) for item in measurement_ids
        ):
            raise ValueError("source validation IDs are invalid")
        result[block_id] = tuple(measurement_ids)
    return result


def _verify_candidate_own_metrics(
    audit: Mapping[str, Any],
    candidate_metrics: Mapping[str, Any],
    block_metrics: Mapping[str, Any],
    baseline_candidate_id: str,
    treatment_candidate_id: str,
) -> None:
    scenario = _dict(
        _dict(audit.get("scenarios"), "audit scenarios").get("candidate_own"),
        "candidate-own scenario",
    )
    actual_candidates = _dict(scenario.get("candidates"), "audit candidates")
    source_candidates = _dict(candidate_metrics.get("candidates"), "source candidates")
    source_blocks = _dict(block_metrics.get("candidates"), "source block candidates")
    for label, candidate_id in (
        ("baseline", baseline_candidate_id),
        ("treatment", treatment_candidate_id),
    ):
        actual = _dict(actual_candidates.get(label), f"actual {label}")
        expected = _dict(
            _dict(source_candidates.get(candidate_id), "source candidate").get("pooled_oof"),
            "source pooled OOF",
        )
        _verify_metric_subset(_dict(actual.get("metrics"), "actual metrics"), expected)
        expected_blocks = _dict(
            _dict(source_blocks.get(candidate_id), "source block candidate").get("blocks"),
            "source blocks",
        )
        actual_blocks = _dict(actual.get("by_block"), "actual blocks")
        for block_id in sorted(expected_blocks):
            _verify_metric_subset(
                _dict(actual_blocks.get(block_id), "actual block metrics"),
                _dict(expected_blocks.get(block_id), "source block metrics"),
            )


def _verify_metric_subset(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    for key in ("denominator", "n", "success_count", "rejected_count", "failed_count"):
        if actual.get(key) != expected.get(key):
            raise ValueError(f"candidate-own {key} differs from frozen source")
    for key in ("coverage", "mae_kmh", "rmse_kmh", "bias_kmh"):
        if not math.isclose(
            _float(actual.get(key), f"actual {key}"),
            _float(expected.get(key), f"expected {key}"),
            rel_tol=0.0,
            abs_tol=_TOLERANCE,
        ):
            raise ValueError(f"candidate-own {key} differs from frozen source")


def _read_verified(path: Path, expected_sha256: str) -> bytes:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"{path.name} SHA256 differs from frozen protocol")
    return content


def _verify_sources_unchanged(
    config: SharedCalibrationAuditConfig,
    source_paths: Mapping[str, Path],
    source_bytes: Mapping[str, bytes],
    truth_bytes: bytes,
) -> None:
    for key, path in source_paths.items():
        if path.read_bytes() != source_bytes[key]:
            raise ValueError(f"{path.name} changed during shared calibration audit")
    if config.truth_events_path.read_bytes() != truth_bytes:
        raise ValueError("truth events changed during shared calibration audit")


def _reproduction_command(config: SharedCalibrationAuditConfig) -> str:
    return (
        "PYTHONPATH=backend uv run --locked python -m "
        "ops.evidence.utfpr.shared_calibration_audit_run "
        f"--config {config.config_path} --repo-root {config.repo_root}"
    )


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _repo_path(root: Path, value: object, label: str) -> Path:
    text = _text(value, label)
    path = (root / text).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must stay inside repository") from exc
    return path


def _require_set01_path(path: Path, label: str) -> None:
    parts = tuple(part.casefold() for part in path.parts)
    if not any("set01" in part for part in parts) or any(
        marker in part for part in parts for marker in ("set02", "set03", "set04", "set05")
    ):
        raise ValueError(f"{label} must refer only to Set01")


def _dict(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _sha256(value: object, label: str) -> str:
    text = _text(value, label)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return text


def _float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UTFPR Set01 shared-calibration audit")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[4])
    args = parser.parse_args(argv)
    print(run_set01_shared_calibration_audit(args.config, args.repo_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
