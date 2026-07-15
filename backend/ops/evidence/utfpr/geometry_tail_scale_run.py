"""Set01-only geometry-conditioned pre-gate NIS covariance-scale experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import yaml
from domain.speed.evidence import GroundTruthAssociation, SpeedGroundTruthEvent
from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_associations_csv,
    load_truth_events_csv,
    repository_provenance,
    sha256_file,
)
from ops.evidence.utfpr import lane_tail_scale_run as lane
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    FrozenAssociationWindows,
    StructureEvaluationQueue,
)
from ops.evidence.utfpr.metric_development.runner import (
    CandidateOOFEvaluation,
    DevelopmentCandidate,
    DevelopmentPrediction,
    Set01MetricDevelopmentConfig,
    _artifact_lane_affines,
    _band,
    _stratified_payload,
    _validate_point_calibration_source,
    aggregate_profile_predictions,
    build_structure_evaluation_queue,
    development_candidates,
    evaluate_oof_candidate,
    freeze_association_windows,
)
from ops.evidence.utfpr.metric_observation_cache import load_metric_observation_cache
from ops.evidence.utfpr.metric_replay import replay_metric_observations_v2
from ops.evidence.utfpr.tuning import (
    assign_set01_block,
    build_nested_folds,
    is_training_event_for_fold,
    measurement_midpoint_s,
)
from ops.evidence.utfpr.tuning_run.point_calibration import load_point_calibration_artifact

_PROTOCOL_SHA256 = "ef217c6c5b7cdd69b4936726c3878b72be41c209ea324aa83613096d4e738ae6"
_CORRECTIVE_PROTOCOL_SHA256 = "03e39a7c44b57ce15313acb249b974686a12d84875b5f17d35de2f56630537d3"
_EXPERIMENT_ID = "kalman_q0.20_zero_geometry_tail_scale_v1"
_CORRECTIVE_EXPERIMENT_ID = "kalman_q0.20_zero_geometry_tail_scale_corrective_v2"
_PROTOCOLS = {
    _PROTOCOL_SHA256: (1, _EXPERIMENT_ID, False, False),
    _CORRECTIVE_PROTOCOL_SHA256: (2, _CORRECTIVE_EXPERIMENT_ID, True, True),
}
_BANDS = ("low", "mid", "high")
_LANE_TAIL_EXPERIMENT_ID = "kalman_q0.20_zero_lane_tail_scale_v1"


class TreatmentNotEngagedError(ValueError):
    """Raised before truth loading when a corrective treatment is a no-op."""


@dataclass(frozen=True)
class GeometryTailScaleConfig(lane.LaneTailScaleConfig):
    lane_tail_audit_path: Path
    lane_tail_audit_sha256: str
    protocol_version: int
    experiment_id: str
    corrective: bool
    covariance_aware_legacy_kalman: bool


@dataclass(frozen=True)
class CorrectiveFoldRun:
    fold: lane.FrozenTailFold
    control_observations: tuple[MetricObservationV2, ...]
    treatment_observations: tuple[MetricObservationV2, ...]
    control_reports: tuple[Mapping[str, Any], ...]
    treatment_reports: tuple[Mapping[str, Any], ...]
    control_predictions: tuple[DevelopmentPrediction, ...]
    treatment_predictions: tuple[DevelopmentPrediction, ...]
    scale_lineage: Mapping[str, object]
    engagement: Mapping[str, object]


@dataclass(frozen=True)
class CorrectiveBlindContext:
    source_manifest: Mapping[str, Any]
    projected_windows: tuple[FrozenAssociationWindow, ...]
    identity_windows_hash: str
    queue: StructureEvaluationQueue
    observations: tuple[MetricObservationV2, ...]
    structural_predictions: Mapping[str, Mapping[str, Any]]
    observations_by_tracker: Mapping[int, Sequence[MetricObservationV2]]
    condition_by_measurement: Mapping[str, str]
    folds: tuple[lane.FrozenTailFold, ...]
    candidate: DevelopmentCandidate
    lane_affines: Mapping[str, tuple[float, float]]
    point_calibration_hash: str
    clip: str
    camera_id: str
    dataset_snapshot: Mapping[str, object]


@dataclass(frozen=True)
class CorrectiveBlindResult:
    context: CorrectiveBlindContext
    fold_runs: tuple[CorrectiveFoldRun, ...]

    @property
    def fold_engagements(self) -> tuple[Mapping[str, object], ...]:
        return tuple(row.engagement for row in self.fold_runs)


@dataclass(frozen=True)
class CorrectiveEffectInputs:
    development: Set01MetricDevelopmentConfig
    truths: tuple[SpeedGroundTruthEvent, ...]
    associations: tuple[GroundTruthAssociation, ...]
    candidate_metrics: Mapping[str, Any]
    block_metrics: Mapping[str, Any]
    comparator: Mapping[str, Any]
    source_folds: tuple[lane.FrozenTailFold, ...]
    provenance: Mapping[str, object]
    dataset_snapshot: Mapping[str, object]
    dependency_lock_hash: str


def _covariance_input_hash(
    observations: Sequence[MetricObservationV2],
    tracker_ids: Collection[int],
) -> str:
    selected = set(tracker_ids)
    payload: list[dict[str, object]] = [
        {
            "frame_index": row.frame_index,
            "timestamp_s": row.timestamp_s,
            "tracker_id": row.tracker_id,
            "component_id": row.component_id,
            "class_id": row.class_id,
            "world_covariance_m2": row.world_covariance_m2,
        }
        for row in observations
        if row.tracker_id in selected
    ]
    payload.sort(key=lambda row: (row["tracker_id"], row["frame_index"], row["timestamp_s"]))
    return canonical_hash({"tracker_ids": sorted(selected), "rows": payload})


def _state_hash(
    reports: Sequence[Mapping[str, Any]],
    tracker_ids: Collection[int],
) -> str:
    selected = set(tracker_ids)
    payload: list[dict[str, object]] = []
    for report in reports:
        report_frame = int(report["frame_index"])
        tracks = report.get("active_tracks", ())
        if not isinstance(tracks, Sequence):
            raise TypeError("active_tracks must be a sequence")
        for track in tracks:
            if not isinstance(track, Mapping):
                raise TypeError("active_tracks must contain mappings")
            tracker_id = int(track["tracker_id"])
            if tracker_id not in selected:
                continue
            payload.append(
                {
                    "frame_index": int(track.get("frame_index", report_frame)),
                    "tracker_id": tracker_id,
                    "velocity_x_mps": track.get("velocity_x_mps"),
                    "velocity_y_mps": track.get("velocity_y_mps"),
                }
            )
    payload.sort(key=lambda row: (row["tracker_id"], row["frame_index"]))
    return canonical_hash({"tracker_ids": sorted(selected), "rows": payload})


def _raw_prediction_hash(
    predictions: Sequence[DevelopmentPrediction],
    measurement_ids: Collection[str],
) -> str:
    selected = set(measurement_ids)
    payload = [
        {
            "measurement_id": row.measurement_id,
            "status": row.status,
            "reason": row.reason,
            "raw_speed_kmh": row.raw_speed_kmh,
        }
        for row in predictions
        if row.measurement_id in selected
    ]
    payload.sort(key=lambda row: str(row["measurement_id"]))
    return canonical_hash({"measurement_ids": sorted(selected), "rows": payload})


def _fold_scale_hash(lineage: Mapping[str, object]) -> str:
    return canonical_hash(dict(lineage))


def _normalized_status_reason_mask(
    value: object,
) -> tuple[tuple[str, str, str | None], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TreatmentNotEngagedError("status/reason mask must be a sequence")
    result: list[tuple[str, str, str | None]] = []
    for item in value:
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 3:
            raise TreatmentNotEngagedError("status/reason mask row is invalid")
        measurement_id, status, reason = item
        if (
            not isinstance(measurement_id, str)
            or not isinstance(status, str)
            or (reason is not None and not isinstance(reason, str))
        ):
            raise TreatmentNotEngagedError("status/reason mask row is invalid")
        result.append((measurement_id, status, reason))
    return tuple(sorted(result, key=lambda row: row[0]))


def _require_treatment_engagement(
    fold_engagements: Sequence[Mapping[str, object]],
) -> None:
    if not fold_engagements:
        raise TreatmentNotEngagedError("corrective engagement requires at least one fold")
    blocks = [str(row.get("validation_block", "unknown")) for row in fold_engagements]
    if len(blocks) != 4 or set(blocks) != {"D0", "D1", "D2", "D3"}:
        raise TreatmentNotEngagedError("corrective engagement requires unique D0-D3 folds")
    for engagement in fold_engagements:
        block = str(engagement.get("validation_block", "unknown"))
        for count_name in (
            "scaled_R_count",
            "state_changed_count",
            "raw_prediction_changed_count",
        ):
            value = engagement.get(count_name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise TreatmentNotEngagedError(f"{block}: {count_name} must be positive")
        control_mask = _normalized_status_reason_mask(engagement.get("control_status_reason_mask"))
        treatment_mask = _normalized_status_reason_mask(
            engagement.get("treatment_status_reason_mask")
        )
        if control_mask != treatment_mask:
            raise TreatmentNotEngagedError(f"{block}: control/treatment status/reason differs")
        control_mask_hash = engagement.get("control_status_reason_mask_hash")
        treatment_mask_hash = engagement.get("treatment_status_reason_mask_hash")
        if control_mask_hash != canonical_hash(
            control_mask
        ) or treatment_mask_hash != canonical_hash(treatment_mask):
            raise TreatmentNotEngagedError(f"{block}: status/reason mask hash is invalid")
        scale_lineage = lane._mapping(engagement.get("scale_lineage"), "engagement scale lineage")
        if engagement.get("fold_scale_hash") != _fold_scale_hash(scale_lineage):
            raise TreatmentNotEngagedError(f"{block}: fold scale hash is invalid")
        for control_hash, treatment_hash in (
            ("control_covariance_input_hash", "treatment_covariance_input_hash"),
            ("control_state_hash", "treatment_state_hash"),
            ("control_raw_prediction_hash", "treatment_raw_prediction_hash"),
        ):
            if engagement.get(control_hash) == engagement.get(treatment_hash):
                raise TreatmentNotEngagedError(
                    f"{block}: control/treatment engagement hash did not change"
                )


def _project_prediction_identity_windows(
    content: bytes,
    expected_measurement_ids: Sequence[str],
) -> tuple[FrozenAssociationWindow, ...]:
    expected = tuple(expected_measurement_ids)
    if len(expected) != len(set(expected)):
        raise ValueError("expected measurement IDs must be unique")
    by_measurement: dict[str, FrozenAssociationWindow] = {}
    for line in content.splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        row = lane._mapping(value, "source prediction identity")
        if row.get("candidate_id") != lane._SOURCE_CANDIDATE_ID:
            continue
        measurement_id = lane._text(row.get("measurement_id"), "measurement_id")
        if measurement_id in by_measurement:
            raise ValueError("source candidate requires exactly one identity row per measurement")
        tracker_id = int(row["tracker_id"])
        by_measurement[measurement_id] = FrozenAssociationWindow(
            dataset_id=lane._text(row.get("dataset_id"), "dataset_id"),
            clip=lane._text(row.get("clip"), "clip"),
            camera_id=lane._text(row.get("camera_id"), "camera_id"),
            measurement_id=measurement_id,
            frame_start=int(row["frame_start"]),
            frame_end=int(row["frame_end"]),
            tracker_id=tracker_id,
            component_id=tracker_id,
        )
    if set(by_measurement) != set(expected) or len(by_measurement) != len(expected):
        raise ValueError("source candidate requires exactly one identity row per measurement")
    return tuple(by_measurement[measurement_id] for measurement_id in expected)


def _gt_blind_folds(
    structural_predictions: Mapping[str, Mapping[str, Any]],
) -> tuple[lane.FrozenTailFold, ...]:
    ordered_ids = tuple(sorted(structural_predictions))
    result: list[lane.FrozenTailFold] = []
    for fold in build_nested_folds():
        training_ids = tuple(
            measurement_id
            for measurement_id in ordered_ids
            if is_training_event_for_fold(
                measurement_midpoint_s(
                    int(structural_predictions[measurement_id]["frame_start"]),
                    int(structural_predictions[measurement_id]["frame_end"]),
                ),
                fold,
            )
        )
        validation_ids = tuple(
            measurement_id
            for measurement_id in ordered_ids
            if assign_set01_block(
                measurement_midpoint_s(
                    int(structural_predictions[measurement_id]["frame_start"]),
                    int(structural_predictions[measurement_id]["frame_end"]),
                )
            )
            == fold.validation_block
        )
        result.append(
            lane.FrozenTailFold(
                validation_block=fold.validation_block,
                training_measurement_ids=training_ids,
                validation_measurement_ids=validation_ids,
            )
        )
    covered_ids = {
        measurement_id for fold in result for measurement_id in fold.validation_measurement_ids
    }
    if covered_ids != set(ordered_ids):
        raise ValueError("GT-blind folds do not cover every projected measurement")
    return tuple(result)


def _status_reason_mask(
    predictions: Sequence[DevelopmentPrediction],
    measurement_ids: Collection[str],
) -> tuple[tuple[str, str, str | None], ...]:
    selected = set(measurement_ids)
    rows = {
        row.measurement_id: (row.measurement_id, row.status, row.reason)
        for row in predictions
        if row.measurement_id in selected
    }
    if set(rows) != selected:
        raise TreatmentNotEngagedError(
            "prediction status/reason mask does not cover validation IDs"
        )
    return tuple(rows[key] for key in sorted(rows))


def _covariance_values_by_identity(
    observations: Sequence[MetricObservationV2],
    tracker_ids: Collection[int],
) -> dict[tuple[int, int, int, int, float], tuple[tuple[float, float], tuple[float, float]]]:
    selected = set(tracker_ids)
    return {
        (
            row.tracker_id,
            row.component_id,
            row.class_id,
            row.frame_index,
            row.timestamp_s,
        ): row.world_covariance_m2
        for row in observations
        if row.tracker_id in selected
    }


def _state_values_by_identity(
    reports: Sequence[Mapping[str, Any]],
    tracker_ids: Collection[int],
) -> dict[tuple[int, int], tuple[object, object]]:
    selected = set(tracker_ids)
    values: dict[tuple[int, int], tuple[object, object]] = {}
    for report in reports:
        report_frame = int(report["frame_index"])
        tracks = report.get("active_tracks", ())
        if not isinstance(tracks, Sequence):
            raise TypeError("active_tracks must be a sequence")
        for track in tracks:
            if not isinstance(track, Mapping):
                raise TypeError("active_tracks must contain mappings")
            tracker_id = int(track["tracker_id"])
            if tracker_id not in selected:
                continue
            identity = (int(track.get("frame_index", report_frame)), tracker_id)
            if identity in values:
                raise TreatmentNotEngagedError("replay repeats a validation state identity")
            values[identity] = (track.get("velocity_x_mps"), track.get("velocity_y_mps"))
    return values


def _run_corrective_fold(
    *,
    fold: lane.FrozenTailFold,
    observations: Sequence[MetricObservationV2],
    structural_predictions: Mapping[str, Mapping[str, Any]],
    observations_by_tracker: Mapping[int, Sequence[MetricObservationV2]],
    condition_by_measurement: Mapping[str, str],
    queue: Any,
    candidate: DevelopmentCandidate,
    lane_affines: Mapping[str, tuple[float, float]],
    point_calibration_hash: str,
    clip: str,
    camera_id: str,
) -> CorrectiveFoldRun:
    training_trackers = {
        int(structural_predictions[measurement_id]["tracker_id"]): measurement_id
        for measurement_id in fold.training_measurement_ids
    }
    validation_trackers = {
        int(structural_predictions[measurement_id]["tracker_id"]): measurement_id
        for measurement_id in fold.validation_measurement_ids
    }
    lane.validate_fold_tracker_isolation(training_trackers, validation_trackers)
    scales, training_event_counts, training_innovation_counts = _fit_fold_scales(
        fold.training_measurement_ids,
        structural_predictions,
        observations_by_tracker,
        condition_by_measurement,
    )
    control_observations = tuple(observations)
    treatment_observations = _scale_observations(
        control_observations,
        tuple(structural_predictions),
        structural_predictions,
        condition_by_measurement,
        scales,
    )
    profile = candidate.profile()
    tuning = candidate.replay_tuning()
    control_replay = replay_metric_observations_v2(
        control_observations,
        profile=profile,
        lane_affines=lane_affines,
        point_calibration_hash=point_calibration_hash,
        clip=clip,
        camera_id=camera_id,
        tuning=tuning,
        covariance_aware_legacy_kalman=True,
    )
    treatment_replay = replay_metric_observations_v2(
        treatment_observations,
        profile=profile,
        lane_affines=lane_affines,
        point_calibration_hash=point_calibration_hash,
        clip=clip,
        camera_id=camera_id,
        tuning=tuning,
        covariance_aware_legacy_kalman=True,
    )
    control_predictions = aggregate_profile_predictions(
        queue,
        control_observations,
        control_replay.reports,
        candidate=candidate,
        lane_affines=lane_affines,
        point_calibration_hash=point_calibration_hash,
    )
    treatment_predictions = aggregate_profile_predictions(
        queue,
        treatment_observations,
        treatment_replay.reports,
        candidate=candidate,
        lane_affines=lane_affines,
        point_calibration_hash=point_calibration_hash,
    )
    validation_tracker_ids = set(validation_trackers)
    control_covariance = _covariance_values_by_identity(
        control_observations, validation_tracker_ids
    )
    treatment_covariance = _covariance_values_by_identity(
        treatment_observations, validation_tracker_ids
    )
    if set(control_covariance) != set(treatment_covariance):
        raise TreatmentNotEngagedError("control/treatment covariance identity differs")
    control_states = _state_values_by_identity(control_replay.reports, validation_tracker_ids)
    treatment_states = _state_values_by_identity(treatment_replay.reports, validation_tracker_ids)
    if set(control_states) != set(treatment_states):
        raise TreatmentNotEngagedError("control/treatment state identity differs")
    control_by_id = {row.measurement_id: row for row in control_predictions}
    treatment_by_id = {row.measurement_id: row for row in treatment_predictions}
    validation_ids = set(fold.validation_measurement_ids)
    if not validation_ids <= set(control_by_id) or not validation_ids <= set(treatment_by_id):
        raise TreatmentNotEngagedError("control/treatment predictions omit validation IDs")

    scale_lineage: dict[str, object] = {
        "validation_block": fold.validation_block,
        "training_measurement_ids_hash": canonical_hash(sorted(fold.training_measurement_ids)),
        "validation_measurement_ids_hash": canonical_hash(sorted(fold.validation_measurement_ids)),
        "distance_band_scales": dict(sorted(scales.items())),
        "training_event_counts_by_distance_band": dict(sorted(training_event_counts.items())),
        "training_innovation_counts_by_distance_band": dict(
            sorted(training_innovation_counts.items())
        ),
        "scale_formula": "clip(finite_sample_p975_nis / 5.99, 0.5, 2.0)",
    }
    fold_scale_hash = _fold_scale_hash(scale_lineage)
    control_mask = _status_reason_mask(control_predictions, validation_ids)
    treatment_mask = _status_reason_mask(treatment_predictions, validation_ids)
    raw_prediction_changed_count = sum(
        control_by_id[measurement_id].status == "success"
        and treatment_by_id[measurement_id].status == "success"
        and control_by_id[measurement_id].raw_speed_kmh is not None
        and treatment_by_id[measurement_id].raw_speed_kmh is not None
        and control_by_id[measurement_id].raw_speed_kmh
        != treatment_by_id[measurement_id].raw_speed_kmh
        for measurement_id in validation_ids
    )
    engagement: dict[str, object] = {
        "validation_block": fold.validation_block,
        "scaled_R_count": sum(
            control_covariance[key] != treatment_covariance[key] for key in control_covariance
        ),
        "state_changed_count": sum(
            control_states[key] != treatment_states[key] for key in control_states
        ),
        "raw_prediction_changed_count": raw_prediction_changed_count,
        "control_status_reason_mask": control_mask,
        "treatment_status_reason_mask": treatment_mask,
        "control_status_reason_mask_hash": canonical_hash(control_mask),
        "treatment_status_reason_mask_hash": canonical_hash(treatment_mask),
        "control_covariance_input_hash": _covariance_input_hash(
            control_observations, validation_tracker_ids
        ),
        "treatment_covariance_input_hash": _covariance_input_hash(
            treatment_observations, validation_tracker_ids
        ),
        "control_state_hash": _state_hash(control_replay.reports, validation_tracker_ids),
        "treatment_state_hash": _state_hash(treatment_replay.reports, validation_tracker_ids),
        "control_raw_prediction_hash": _raw_prediction_hash(control_predictions, validation_ids),
        "treatment_raw_prediction_hash": _raw_prediction_hash(
            treatment_predictions, validation_ids
        ),
        "scale_lineage": scale_lineage,
        "fold_scale_hash": fold_scale_hash,
    }
    return CorrectiveFoldRun(
        fold=fold,
        control_observations=control_observations,
        treatment_observations=treatment_observations,
        control_reports=tuple(control_replay.reports),
        treatment_reports=tuple(treatment_replay.reports),
        control_predictions=tuple(control_predictions),
        treatment_predictions=tuple(treatment_predictions),
        scale_lineage=scale_lineage,
        engagement=engagement,
    )


def _corrective_blind_dataset_paths(
    config: GeometryTailScaleConfig,
) -> tuple[Path, ...]:
    return (
        config.config_path,
        config.development_dir / lane._SOURCE_FILES["development_manifest_sha256"],
        config.development_dir / lane._SOURCE_FILES["structure_queue_sha256"],
        config.development_dir / lane._SOURCE_FILES["predictions_sha256"],
        config.metric_cache_path / "metric_cache_manifest.json",
        config.metric_cache_path / "metric_observations.jsonl",
        config.point_calibration_path,
    )


def load_geometry_tail_scale_config(config_path: Path, repo_root: Path) -> GeometryTailScaleConfig:
    content = config_path.read_bytes()
    payload = lane._mapping(yaml.safe_load(content), "geometry tail scale config")
    if (
        payload.get("dataset_id") != "utfpr"
        or payload.get("set_id") != "Set01"
        or payload.get("split") != "dev"
    ):
        raise ValueError("geometry tail scale accepts only utfpr/Set01/dev")
    access = lane._mapping(payload.get("dataset_access"), "dataset access")
    if access != {"allowed": ["Set01"], "forbidden": ["Set02", "Set03", "Set04", "Set05"]}:
        raise ValueError("geometry tail scale permits only Set01 access")
    config_sha256 = hashlib.sha256(content).hexdigest()
    protocol = _PROTOCOLS.get(config_sha256)
    if protocol is None:
        raise ValueError("geometry tail scale config differs from frozen protocol")
    protocol_version, experiment_id, corrective, covariance_aware = protocol
    if payload.get("protocol_version") != protocol_version or (
        corrective and payload.get("experiment_id") != experiment_id
    ):
        raise ValueError("geometry tail scale protocol identity is invalid")

    root = repo_root.resolve()
    inputs = lane._mapping(payload.get("inputs"), "inputs")
    paths = {
        "development_dir": lane._repo_path(root, inputs.get("development_dir"), "development_dir"),
        "truth_events_path": lane._repo_path(
            root, inputs.get("truth_events_path"), "truth_events_path"
        ),
        "metric_cache_path": lane._repo_path(
            root, inputs.get("metric_cache_path"), "metric_cache_path"
        ),
        "point_calibration_path": lane._repo_path(
            root, inputs.get("point_calibration_path"), "point_calibration_path"
        ),
        "lane_tail_audit_path": lane._repo_path(
            root, inputs.get("lane_tail_audit_path"), "lane_tail_audit_path"
        ),
        "output_path": lane._repo_path(root, payload.get("output_path"), "output_path"),
    }
    for label, path in paths.items():
        lane._require_set01_path(path, label)
    fixed = lane._mapping(payload.get("fixed_queue"), "fixed queue")
    if (
        fixed.get("eligible_truth_count") != 101
        or fixed.get("frozen_associated_count") != 78
        or fixed.get("common_cohort_count") != lane._DENOMINATOR
        or fixed.get("measurement_ids_hash") != lane._MEASUREMENT_IDS_HASH
    ):
        raise ValueError("geometry tail scale requires the frozen 101/78/72 queue")
    point = lane._mapping(payload.get("frozen_point_candidate"), "point candidate")
    if (
        point.get("candidate_id") != lane._SOURCE_CANDIDATE_ID
        or point.get("profile") != "kalman"
        or point.get("q_low") != 0.20
        or point.get("velocity_initialization") != "zero"
        or point.get("full_gap_fill_source_frames") != 0
        or point.get("covariance_aware_legacy_kalman", False) is not covariance_aware
    ):
        raise ValueError("geometry tail scale point candidate differs from protocol")
    feature = lane._mapping(payload.get("conditioning_feature"), "conditioning feature")
    if (
        feature.get("name") != "median_world_y_m_inclusive_window"
        or feature.get("source") != "metric_observation_v2.world_point_m[1]"
        or feature.get("bands") != list(_BANDS)
        or feature.get("boundary_rule")
        != "low_if_less_or_equal_first_mid_if_less_or_equal_second_else_high"
    ):
        raise ValueError("geometry tail scale conditioning feature differs from protocol")
    thresholds = lane._two_floats(feature.get("thresholds_m"), "distance thresholds")
    return GeometryTailScaleConfig(
        config_path=config_path.resolve(),
        config_sha256=config_sha256,
        repo_root=root,
        claim_scope=lane._text(payload.get("claim_scope"), "claim_scope"),
        development_dir=paths["development_dir"],
        source_hashes={key: lane._sha(inputs.get(key), key) for key in lane._SOURCE_FILES},
        truth_events_path=paths["truth_events_path"],
        truth_events_sha256=lane._sha(inputs.get("truth_events_sha256"), "truth_events_sha256"),
        metric_cache_path=paths["metric_cache_path"],
        metric_cache_hash=lane._sha(inputs.get("metric_cache_hash"), "metric_cache_hash"),
        metric_observation_projection_hash=lane._sha(
            inputs.get("metric_observation_projection_hash"),
            "metric_observation_projection_hash",
        ),
        point_calibration_path=paths["point_calibration_path"],
        point_calibration_sha256=lane._sha(
            inputs.get("point_calibration_sha256"), "point_calibration_sha256"
        ),
        point_calibration_hash=lane._sha(
            inputs.get("point_calibration_hash"), "point_calibration_hash"
        ),
        output_path=paths["output_path"],
        distance_thresholds_m=thresholds,
        track_age_thresholds=(0.0, 4.0),
        lane_tail_audit_path=paths["lane_tail_audit_path"],
        lane_tail_audit_sha256=lane._sha(
            inputs.get("lane_tail_audit_sha256"), "lane_tail_audit_sha256"
        ),
        protocol_version=protocol_version,
        experiment_id=experiment_id,
        corrective=corrective,
        covariance_aware_legacy_kalman=covariance_aware,
    )


def distance_band_for_window(
    rows: Sequence[MetricObservationV2],
    prediction: Mapping[str, Any],
    thresholds: tuple[float, float],
) -> str:
    frame_start = int(prediction["frame_start"])
    frame_end = int(prediction["frame_end"])
    if frame_end < frame_start:
        raise ValueError("prediction frame window is invalid")
    values = [
        float(row.world_point_m[1]) for row in rows if frame_start <= row.frame_index <= frame_end
    ]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("geometry tail scale requires finite V2 world-y in the physical window")
    return _band(float(statistics.median(values)), thresholds, _BANDS)


def _conditions_by_measurement(
    predictions: Mapping[str, Mapping[str, Any]],
    observations_by_tracker: Mapping[int, Sequence[MetricObservationV2]],
    thresholds: tuple[float, float],
) -> dict[str, str]:
    result: dict[str, str] = {}
    for measurement_id, prediction in predictions.items():
        tracker_id = int(prediction["tracker_id"])
        rows = observations_by_tracker.get(tracker_id)
        if not rows:
            raise ValueError("fixed-queue tracker has no V2 observations")
        result[measurement_id] = distance_band_for_window(rows, prediction, thresholds)
    return result


def _fit_fold_scales(
    training_ids: Sequence[str],
    predictions: Mapping[str, Mapping[str, Any]],
    observations_by_tracker: Mapping[int, Sequence[MetricObservationV2]],
    condition_by_measurement: Mapping[str, str],
) -> tuple[dict[str, float], dict[str, int], dict[str, int]]:
    values_by_band: dict[str, list[float]] = {band: [] for band in _BANDS}
    events_by_band: dict[str, int] = {band: 0 for band in _BANDS}
    training_trackers: set[int] = set()
    for measurement_id in training_ids:
        prediction = predictions[measurement_id]
        tracker_id = int(prediction["tracker_id"])
        if tracker_id in training_trackers:
            raise ValueError("training tracker is reused by multiple measurements")
        training_trackers.add(tracker_id)
        rows = observations_by_tracker.get(tracker_id)
        if not rows:
            raise ValueError("training tracker has no V2 observations")
        band = condition_by_measurement.get(measurement_id)
        if band not in _BANDS:
            raise ValueError("training measurement has no frozen distance band")
        nis = lane._window_nis(prediction, rows)
        if not nis:
            raise ValueError("training tracker has no finite physical-window NIS")
        events_by_band[band] += 1
        values_by_band[band].extend(nis)
    scales: dict[str, float] = {}
    for band in _BANDS:
        if events_by_band[band] < 9 or len(values_by_band[band]) < 100:
            raise ValueError(f"distance band {band} lacks the frozen training sample count")
        scales[band] = lane.lane_tail_scale(values_by_band[band])
    return scales, events_by_band, {band: len(values) for band, values in values_by_band.items()}


def _scale_observations(
    observations: Sequence[MetricObservationV2],
    measurement_ids: Sequence[str],
    predictions: Mapping[str, Mapping[str, Any]],
    condition_by_measurement: Mapping[str, str],
    scales: Mapping[str, float],
) -> tuple[MetricObservationV2, ...]:
    tracker_bands: dict[int, str] = {}
    for measurement_id in measurement_ids:
        tracker_id = int(predictions[measurement_id]["tracker_id"])
        if tracker_id in tracker_bands:
            raise ValueError("fixed-queue tracker is reused by multiple measurements")
        band = condition_by_measurement.get(measurement_id)
        if band not in _BANDS:
            raise ValueError("fixed-queue measurement has no frozen distance band")
        tracker_bands[tracker_id] = band
    scaled: list[MetricObservationV2] = []
    for row in observations:
        band = tracker_bands.get(row.tracker_id)
        if band is None:
            scaled.append(row)
            continue
        scale = lane._finite(scales.get(band), f"scale for distance band {band}")
        covariance = row.world_covariance_m2
        scaled.append(
            replace(
                row,
                world_covariance_m2=(
                    (float(covariance[0][0]) * scale, float(covariance[0][1]) * scale),
                    (float(covariance[1][0]) * scale, float(covariance[1][1]) * scale),
                ),
            )
        )
    return tuple(scaled)


def _load_lane_tail_comparator(config: GeometryTailScaleConfig) -> dict[str, Mapping[str, Any]]:
    content = lane._read_verified(config.lane_tail_audit_path, config.lane_tail_audit_sha256)
    audit = lane._json_payload(content, "lane-tail comparator audit")
    if (
        audit.get("artifact_kind") != "utfpr_set01_lane_tail_scale_audit"
        or audit.get("dataset_id") != "utfpr"
        or audit.get("set_id") != "Set01"
        or audit.get("split") != "dev"
        or audit.get("experiment_id") != _LANE_TAIL_EXPERIMENT_ID
        or audit.get("fixed_denominator") != lane._DENOMINATOR
        or audit.get("measurement_ids_hash") != lane._MEASUREMENT_IDS_HASH
        or audit.get("selection_eligible") is not False
        or audit.get("may_trigger_set03") is not False
    ):
        raise ValueError("lane-tail comparator identity differs from the frozen protocol")
    point_metrics = lane._mapping(audit.get("point_metrics"), "lane-tail point metrics")
    point = lane._mapping(point_metrics.get(_LANE_TAIL_EXPERIMENT_ID), "lane-tail treatment")
    diagnostics = lane._mapping(audit.get("nis_diagnostics"), "lane-tail NIS diagnostics")
    nis = lane._mapping(diagnostics.get("overall"), "lane-tail overall NIS")
    return {"point": point, "nis": nis}


def _replacement_gate(
    treatment_point: Mapping[str, object],
    treatment_nis: Mapping[str, object],
    comparator: Mapping[str, Mapping[str, Any]],
) -> dict[str, object]:
    point = comparator["point"]
    nis = comparator["nis"]
    checks = {
        "mae_not_above_lane_tail_scale": lane._required_metric(treatment_point, "mae_kmh")
        <= lane._required_metric(point, "mae_kmh"),
        "rmse_not_above_lane_tail_scale": lane._required_metric(treatment_point, "rmse_kmh")
        <= lane._required_metric(point, "rmse_kmh"),
        "coverage_not_below_lane_tail_scale": lane._required_metric(treatment_point, "coverage")
        >= lane._required_metric(point, "coverage"),
        "overall_nis_p95_not_above_lane_tail_scale": lane._required_metric(treatment_nis, "p95")
        <= lane._required_metric(nis, "p95"),
        "overall_nis_tail_not_above_lane_tail_scale": lane._required_metric(
            treatment_nis, "above_9_21_ratio"
        )
        <= lane._required_metric(nis, "above_9_21_ratio"),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _distance_band_nis_gate(values_by_band: Mapping[str, Sequence[float]]) -> dict[str, object]:
    summaries = {band: lane._nis_summary(values_by_band.get(band, ())) for band in _BANDS}
    checks: dict[str, bool] = {}
    for band, summary in summaries.items():
        p95 = lane._optional_metric(summary, "p95")
        tail = lane._optional_metric(summary, "above_9_21_ratio")
        checks[f"{band}_p95_not_above_5_99"] = p95 is not None and p95 <= 5.99
        checks[f"{band}_tail_not_above_1_percent"] = tail is not None and tail <= 0.01
    return {"passed": all(checks.values()), "checks": checks, "summaries": summaries}


def _verify_file_snapshot(snapshot: Mapping[str, object]) -> None:
    for raw_path, expected_hash in snapshot.items():
        path = Path(raw_path)
        if (
            not isinstance(expected_hash, str)
            or not path.is_file()
            or sha256_file(path) != expected_hash
        ):
            raise ValueError(f"input changed during the experiment: {path}")


def _load_corrective_blind_context(
    config: GeometryTailScaleConfig,
) -> CorrectiveBlindContext:
    if not config.corrective or not config.covariance_aware_legacy_kalman:
        raise ValueError("corrective blind context requires the v2 covariance-aware protocol")
    blind_keys = (
        "development_manifest_sha256",
        "structure_queue_sha256",
        "predictions_sha256",
    )
    source_bytes = {
        key: lane._read_verified(
            config.development_dir / lane._SOURCE_FILES[key],
            config.source_hashes[key],
        )
        for key in blind_keys
    }
    source_manifest = lane._json_payload(
        source_bytes["development_manifest_sha256"],
        "source development manifest",
    )
    lane._source_manifest_matches(config, source_manifest)
    queue_payload = lane._json_payload(
        source_bytes["structure_queue_sha256"],
        "structure queue",
    )
    measurement_ids = lane._queue_ids(queue_payload)
    projected_windows = _project_prediction_identity_windows(
        source_bytes["predictions_sha256"], measurement_ids
    )
    identity_windows_hash = canonical_hash([asdict(row) for row in projected_windows])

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
        raise ValueError("Set01 V2 metric cache identity differs from corrective protocol")
    point_calibration = load_point_calibration_artifact(
        config.point_calibration_path,
        expected_sha256=config.point_calibration_sha256,
        expected_artifact_hash=config.point_calibration_hash,
    )
    _validate_point_calibration_source(point_calibration, cache.manifest)
    lane_affines = _artifact_lane_affines(point_calibration)
    frozen = FrozenAssociationWindows(
        eligible_truth_count=101,
        frozen_associated_count=78,
        windows=projected_windows,
    )
    queue = build_structure_evaluation_queue(frozen, cache.observations)
    if (
        queue.eligible_truth_count != 101
        or queue.frozen_associated_count != 78
        or queue.structure_eligible_count != lane._DENOMINATOR
        or queue.measurement_ids_hash != lane._MEASUREMENT_IDS_HASH
    ):
        raise ValueError("corrective GT-blind queue differs from frozen 101/78/72 protocol")
    structural_predictions = lane._structural_predictions(queue)
    observations_by_tracker = lane._observations_by_tracker(cache.observations)
    for measurement_id, prediction in structural_predictions.items():
        tracker_id = int(prediction["tracker_id"])
        rows = observations_by_tracker.get(tracker_id, ())
        if not rows:
            raise ValueError("corrective projected tracker is absent from V2 cache")
        structural_predictions[measurement_id] = {
            **prediction,
            "lane_id": lane._window_lane(
                rows,
                {**prediction, "lane_id": rows[0].lane_id},
            ),
        }
    condition_by_measurement = _conditions_by_measurement(
        structural_predictions,
        observations_by_tracker,
        config.distance_thresholds_m,
    )
    folds = _gt_blind_folds(structural_predictions)
    candidate = next(
        item for item in development_candidates() if item.candidate_id == lane._SOURCE_CANDIDATE_ID
    )
    if (
        candidate.kind.value != "kalman"
        or candidate.q_low != 0.20
        or candidate.velocity_initialization != "zero"
        or candidate.gap_fill_source_frames != 0
    ):
        raise ValueError("corrective point candidate is not canonical kalman q0.20 zero")
    identities = {
        (window.dataset_id, window.clip, window.camera_id) for window in projected_windows
    }
    if len(identities) != 1:
        raise ValueError("corrective identity projection must use one dataset/clip/camera")
    dataset_id, clip, camera_id = next(iter(identities))
    if dataset_id != "utfpr":
        raise ValueError("corrective identity projection must belong to UTFPR")

    dataset_paths = _corrective_blind_dataset_paths(config)
    dataset_snapshot = {str(path): sha256_file(path) for path in dataset_paths}
    expected_hashes = {
        str(config.config_path): config.config_sha256,
        str(
            config.development_dir / lane._SOURCE_FILES["development_manifest_sha256"]
        ): config.source_hashes["development_manifest_sha256"],
        str(
            config.development_dir / lane._SOURCE_FILES["structure_queue_sha256"]
        ): config.source_hashes["structure_queue_sha256"],
        str(
            config.development_dir / lane._SOURCE_FILES["predictions_sha256"]
        ): config.source_hashes["predictions_sha256"],
        str(config.point_calibration_path): config.point_calibration_sha256,
    }
    if any(dataset_snapshot.get(path) != expected for path, expected in expected_hashes.items()):
        raise ValueError("blind provenance snapshot differs from a frozen input hash")
    return CorrectiveBlindContext(
        source_manifest=source_manifest,
        projected_windows=projected_windows,
        identity_windows_hash=identity_windows_hash,
        queue=queue,
        observations=tuple(cache.observations),
        structural_predictions=structural_predictions,
        observations_by_tracker=observations_by_tracker,
        condition_by_measurement=condition_by_measurement,
        folds=folds,
        candidate=candidate,
        lane_affines=lane_affines,
        point_calibration_hash=config.point_calibration_hash,
        clip=clip,
        camera_id=camera_id,
        dataset_snapshot=dataset_snapshot,
    )


def _run_corrective_blind_stage(config: GeometryTailScaleConfig) -> CorrectiveBlindResult:
    context = _load_corrective_blind_context(config)
    fold_runs = tuple(
        _run_corrective_fold(
            fold=fold,
            observations=context.observations,
            structural_predictions=context.structural_predictions,
            observations_by_tracker=context.observations_by_tracker,
            condition_by_measurement=context.condition_by_measurement,
            queue=context.queue,
            candidate=context.candidate,
            lane_affines=context.lane_affines,
            point_calibration_hash=context.point_calibration_hash,
            clip=context.clip,
            camera_id=context.camera_id,
        )
        for fold in context.folds
    )
    return CorrectiveBlindResult(context=context, fold_runs=fold_runs)


def _load_corrective_effect_inputs(
    config: GeometryTailScaleConfig,
    blind: CorrectiveBlindResult,
) -> CorrectiveEffectInputs:
    _source_bytes, source_manifest, candidate_metrics, block_metrics = lane._verify_static_inputs(
        config
    )
    if canonical_hash(source_manifest) != canonical_hash(blind.context.source_manifest):
        raise ValueError("source manifest changed between blind and effect stages")
    development = lane._development_source_config(config, source_manifest)
    if sha256_file(development.bundle_manifest_path) != development.bundle_manifest_sha256:
        raise ValueError("Set01 bundle manifest SHA256 mismatch")
    if (
        association_artifact_hash(development.associations_path)
        != development.association_artifact_hash
    ):
        raise ValueError("Set01 association artifact hash mismatch")
    if sha256_file(config.truth_events_path) != config.truth_events_sha256:
        raise ValueError("Set01 truth events SHA256 mismatch")
    truths = tuple(load_truth_events_csv(config.truth_events_path))
    if sha256_file(config.truth_events_path) != config.truth_events_sha256:
        raise ValueError("Set01 truth events SHA256 mismatch")
    associations = tuple(load_ground_truth_associations_csv(development.associations_path))
    if len(truths) != 101 or any(
        truth.dataset_id != "utfpr" or truth.eligible_group != "Set01" for truth in truths
    ):
        raise ValueError("Set01 eligible truth cohort differs from corrective protocol")
    truth_queue = build_structure_evaluation_queue(
        freeze_association_windows(truths, associations),
        blind.context.observations,
    )
    if (
        truth_queue.eligible_truth_count != 101
        or truth_queue.frozen_associated_count != 78
        or truth_queue.structure_eligible_count != lane._DENOMINATOR
        or truth_queue.measurement_ids_hash != lane._MEASUREMENT_IDS_HASH
    ):
        raise ValueError("truth-opened queue differs from frozen corrective protocol")
    if truth_queue.eligible_windows != blind.context.projected_windows:
        raise ValueError("truth-opened window identity differs from blind projection")
    source_folds = lane._source_folds(block_metrics, blind.context.structural_predictions)
    if source_folds != blind.context.folds:
        raise ValueError("truth-opened source folds differ from GT-blind folds")
    comparator = _load_lane_tail_comparator(config)

    dataset_paths = (
        config.config_path,
        *(config.development_dir / filename for filename in lane._SOURCE_FILES.values()),
        development.bundle_manifest_path,
        config.truth_events_path,
        development.associations_path,
        config.metric_cache_path / "metric_cache_manifest.json",
        config.metric_cache_path / "metric_observations.jsonl",
        config.point_calibration_path,
        config.lane_tail_audit_path,
    )
    provenance = repository_provenance(
        config.repo_root,
        config={
            "config_sha256": config.config_sha256,
            "experiment_id": config.experiment_id,
            "fixed_denominator": lane._DENOMINATOR,
            "protocol_version": config.protocol_version,
            "covariance_aware_legacy_kalman": True,
        },
        dataset_paths=dataset_paths,
        observation_cache_hash=config.metric_cache_hash,
        command=(
            "PYTHONPATH=backend uv run --locked python -m "
            "ops.evidence.utfpr.geometry_tail_scale_run "
            f"--config {config.config_path} --repo-root {config.repo_root}"
        ),
        random_seed=0,
    )
    dataset_snapshot = lane._mapping(
        provenance.get("dataset_file_hashes"), "effect dataset file hashes"
    )
    if set(dataset_snapshot) != {str(path) for path in dataset_paths}:
        raise ValueError("effect provenance snapshot does not cover every frozen input")
    expected_hashes = {
        str(config.config_path): config.config_sha256,
        **{
            str(config.development_dir / filename): config.source_hashes[key]
            for key, filename in lane._SOURCE_FILES.items()
        },
        str(development.bundle_manifest_path): development.bundle_manifest_sha256,
        str(config.truth_events_path): config.truth_events_sha256,
        str(config.point_calibration_path): config.point_calibration_sha256,
        str(config.lane_tail_audit_path): config.lane_tail_audit_sha256,
    }
    if any(dataset_snapshot.get(path) != expected for path, expected in expected_hashes.items()):
        raise ValueError("effect provenance snapshot differs from a frozen input hash")
    dependency_lock_hash = provenance.get("dependency_lock_hash")
    if not isinstance(dependency_lock_hash, str):
        raise ValueError("dependency lock hash is required")
    return CorrectiveEffectInputs(
        development=development,
        truths=truths,
        associations=associations,
        candidate_metrics=candidate_metrics,
        block_metrics=block_metrics,
        comparator=comparator,
        source_folds=source_folds,
        provenance=provenance,
        dataset_snapshot=dataset_snapshot,
        dependency_lock_hash=dependency_lock_hash,
    )


def _engagement_payload(
    config: GeometryTailScaleConfig,
    blind: CorrectiveBlindResult,
    *,
    status: str,
    error: TreatmentNotEngagedError | None,
    provenance: Mapping[str, object],
    dependency_lock_hash: str,
) -> dict[str, object]:
    folds: list[dict[str, object]] = []
    totals = {
        "scaled_R_count": 0,
        "state_changed_count": 0,
        "raw_prediction_changed_count": 0,
    }
    for raw in sorted(
        blind.fold_engagements,
        key=lambda row: str(row.get("validation_block", "")),
    ):
        scale_lineage = lane._mapping(raw.get("scale_lineage"), "fold scale lineage")
        control_mask = _normalized_status_reason_mask(raw.get("control_status_reason_mask"))
        treatment_mask = _normalized_status_reason_mask(raw.get("treatment_status_reason_mask"))
        scaled_count = _engagement_count(raw, "scaled_R_count")
        state_count = _engagement_count(raw, "state_changed_count")
        raw_count = _engagement_count(raw, "raw_prediction_changed_count")
        totals["scaled_R_count"] += scaled_count
        totals["state_changed_count"] += state_count
        totals["raw_prediction_changed_count"] += raw_count
        folds.append(
            {
                "validation_block": str(raw["validation_block"]),
                "scale_lineage": dict(scale_lineage),
                "fold_scale_hash": str(raw["fold_scale_hash"]),
                "control": {
                    "covariance_input_hash": str(raw["control_covariance_input_hash"]),
                    "state_hash": str(raw["control_state_hash"]),
                    "raw_prediction_hash": str(raw["control_raw_prediction_hash"]),
                    "status_reason_mask_hash": str(raw["control_status_reason_mask_hash"]),
                },
                "treatment": {
                    "covariance_input_hash": str(raw["treatment_covariance_input_hash"]),
                    "state_hash": str(raw["treatment_state_hash"]),
                    "raw_prediction_hash": str(raw["treatment_raw_prediction_hash"]),
                    "status_reason_mask_hash": str(raw["treatment_status_reason_mask_hash"]),
                },
                "delta": {
                    "scaled_R_count": scaled_count,
                    "state_changed_count": state_count,
                    "raw_prediction_changed_count": raw_count,
                    "status_reason_masks_equal": control_mask == treatment_mask,
                },
            }
        )
    payload: dict[str, object] = {
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_geometry_tail_scale_corrective_engagement",
        "protocol_version": config.protocol_version,
        "experiment_id": config.experiment_id,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "status": status,
        "reason": None if error is None else "treatment_not_engaged",
        "failure": None if error is None else {"message": str(error)},
        "comparison": {
            "control": {
                "covariance_aware_legacy_kalman": True,
                "covariance_scale": "identity",
            },
            "treatment": {
                "covariance_aware_legacy_kalman": True,
                "covariance_scale": "fold_distance_band",
            },
        },
        "fixed_denominator": lane._DENOMINATOR,
        "measurement_ids_hash": lane._MEASUREMENT_IDS_HASH,
        "lineage": {
            "protocol_sha256": config.config_sha256,
            "git_commit": provenance.get("git_commit"),
            "dependency_lock_hash": dependency_lock_hash,
            "identity_windows_hash": blind.context.identity_windows_hash,
            "structure_queue_sha256": config.source_hashes["structure_queue_sha256"],
            "metric_cache_hash": config.metric_cache_hash,
            "metric_observation_projection_hash": config.metric_observation_projection_hash,
            "point_calibration_hash": config.point_calibration_hash,
        },
        "folds": folds,
        "fold_scales_hash": canonical_hash(
            [
                {
                    "validation_block": row["validation_block"],
                    "fold_scale_hash": row["fold_scale_hash"],
                }
                for row in folds
            ]
        ),
        "totals": totals,
        "selection_eligible": False,
        "may_trigger_set03": False,
    }
    payload["engagement_hash"] = canonical_hash(payload)
    return payload


def _evaluate_corrective_arms(
    config: GeometryTailScaleConfig,
    blind: CorrectiveBlindResult,
    effect_inputs: CorrectiveEffectInputs,
) -> tuple[CandidateOOFEvaluation, CandidateOOFEvaluation]:
    control_evaluations: list[CandidateOOFEvaluation] = []
    treatment_evaluations: list[CandidateOOFEvaluation] = []
    validation_blocks: list[str] = []
    for fold_run in blind.fold_runs:
        control_predictions = tuple(
            replace(row, candidate_id=f"{config.experiment_id}_control")
            for row in fold_run.control_predictions
        )
        treatment_predictions = tuple(
            replace(row, candidate_id=config.experiment_id)
            for row in fold_run.treatment_predictions
        )
        control_evaluations.append(
            evaluate_oof_candidate(
                blind.context.queue,
                control_predictions,
                fold_run.control_observations,
                effect_inputs.truths,
            )
        )
        treatment_evaluations.append(
            evaluate_oof_candidate(
                blind.context.queue,
                treatment_predictions,
                fold_run.treatment_observations,
                effect_inputs.truths,
            )
        )
        validation_blocks.append(fold_run.fold.validation_block)
    control = lane._combine_fold_evaluations(
        blind.context.queue,
        control_evaluations,
        validation_blocks,
        diagnostic_kind="covariance_aware_control_fold_consistent_diagnostic",
    )
    treatment = lane._combine_fold_evaluations(
        blind.context.queue,
        treatment_evaluations,
        validation_blocks,
        diagnostic_kind="covariance_aware_treatment_fold_consistent_diagnostic",
    )
    return control, treatment


def _engagement_count(raw: Mapping[str, object], field: str) -> int:
    value = raw.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"invalid corrective engagement count: {field}")
    return value


def _publish_invalid_corrective_run(
    config: GeometryTailScaleConfig,
    blind: CorrectiveBlindResult,
    error: TreatmentNotEngagedError,
) -> None:
    _verify_file_snapshot(blind.context.dataset_snapshot)
    dataset_paths = _corrective_blind_dataset_paths(config)
    provenance = repository_provenance(
        config.repo_root,
        config={
            "config_sha256": config.config_sha256,
            "experiment_id": config.experiment_id,
            "fixed_denominator": lane._DENOMINATOR,
            "protocol_version": config.protocol_version,
            "covariance_aware_legacy_kalman": True,
        },
        dataset_paths=dataset_paths,
        observation_cache_hash=config.metric_cache_hash,
        command=(
            "PYTHONPATH=backend uv run --locked python -m "
            "ops.evidence.utfpr.geometry_tail_scale_run "
            f"--config {config.config_path} --repo-root {config.repo_root}"
        ),
        random_seed=0,
    )
    runtime_snapshot = lane._mapping(
        provenance.get("dataset_file_hashes"), "invalid dataset file hashes"
    )
    if runtime_snapshot != blind.context.dataset_snapshot:
        raise ValueError("blind inputs changed before invalid publication")
    dependency_lock_hash = provenance.get("dependency_lock_hash")
    if not isinstance(dependency_lock_hash, str):
        raise ValueError("dependency lock hash is required")
    engagement = _engagement_payload(
        config,
        blind,
        status="invalid",
        error=error,
        provenance=provenance,
        dependency_lock_hash=dependency_lock_hash,
    )
    engagement_bytes = lane._json_bytes(engagement)
    manifest = {
        **provenance,
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_geometry_tail_scale_corrective",
        "protocol_version": config.protocol_version,
        "experiment_id": config.experiment_id,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "run_status": "invalid",
        "config_sha256": config.config_sha256,
        "covariance_aware_legacy_kalman": True,
        "engagement_hash": engagement["engagement_hash"],
        "selection_eligible": False,
        "may_trigger_set03": False,
        "output_hashes": {
            "engagement.json": hashlib.sha256(engagement_bytes).hexdigest(),
        },
    }
    lane._publish_outputs(
        config.output_path,
        {
            "engagement.json": engagement_bytes,
            "manifest.json": lane._json_bytes(manifest),
        },
    )


def _corrective_nis_audit_and_gates(
    blind: CorrectiveBlindResult,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    control_overall: list[float] = []
    treatment_overall: list[float] = []
    control_by_block: dict[str, list[float]] = defaultdict(list)
    treatment_by_block: dict[str, list[float]] = defaultdict(list)
    control_by_band: dict[str, list[float]] = defaultdict(list)
    treatment_by_band: dict[str, list[float]] = defaultdict(list)
    for fold_run in blind.fold_runs:
        scales = lane._mapping(
            fold_run.scale_lineage.get("distance_band_scales"),
            "corrective distance band scales",
        )
        block = fold_run.fold.validation_block
        for measurement_id in fold_run.fold.validation_measurement_ids:
            structure = blind.context.structural_predictions[measurement_id]
            tracker_id = int(structure["tracker_id"])
            band = blind.context.condition_by_measurement[measurement_id]
            scale = float(scales[band])
            rows = blind.context.observations_by_tracker[tracker_id]
            control_values = lane._window_nis(structure, rows, covariance_scale=1.0)
            treatment_values = lane._window_nis(
                structure,
                rows,
                covariance_scale=scale,
            )
            if not control_values or not treatment_values:
                raise ValueError("corrective validation tracker has no finite pre-gate NIS")
            control_overall.extend(control_values)
            treatment_overall.extend(treatment_values)
            control_by_block[block].extend(control_values)
            treatment_by_block[block].extend(treatment_values)
            control_by_band[band].extend(control_values)
            treatment_by_band[band].extend(treatment_values)
    payload: dict[str, object] = {
        "control": {
            "overall": lane._nis_summary(control_overall),
            "by_validation_block": {
                key: lane._nis_summary(value) for key, value in sorted(control_by_block.items())
            },
            "by_distance_band": {
                key: lane._nis_summary(value) for key, value in sorted(control_by_band.items())
            },
        },
        "treatment": {
            "overall": lane._nis_summary(treatment_overall),
            "by_validation_block": {
                key: lane._nis_summary(value) for key, value in sorted(treatment_by_block.items())
            },
            "by_distance_band": {
                key: lane._nis_summary(value) for key, value in sorted(treatment_by_band.items())
            },
        },
    }
    treatment = lane._mapping(payload["treatment"], "treatment NIS audit")
    treatment_overall_summary = lane._mapping(treatment["overall"], "treatment overall NIS")
    return (
        payload,
        lane._nis_gate(treatment_overall_summary),
        _distance_band_nis_gate(treatment_by_band),
    )


def _run_corrective_effect_stage(
    config: GeometryTailScaleConfig,
    blind: CorrectiveBlindResult,
    effect_inputs: CorrectiveEffectInputs,
) -> Path:
    _require_treatment_engagement(blind.fold_engagements)
    engagement = _engagement_payload(
        config,
        blind,
        status="engaged",
        error=None,
        provenance=effect_inputs.provenance,
        dependency_lock_hash=effect_inputs.dependency_lock_hash,
    )
    engagement_bytes = lane._json_bytes(engagement)
    control, treatment = _evaluate_corrective_arms(config, blind, effect_inputs)
    control_blocks = lane._mapping(
        control.block_metrics.get("blocks"), "covariance-aware control blocks"
    )
    primary_point_gate = lane._metric_gate(
        treatment.pooled_metrics,
        treatment.block_metrics,
        control.pooled_metrics,
        control_blocks,
    )
    baseline_pooled, baseline_blocks = lane._baseline_metrics(
        effect_inputs.candidate_metrics,
        effect_inputs.block_metrics,
    )
    nis_audit, nis_gate, distance_band_nis_gate = _corrective_nis_audit_and_gates(blind)
    treatment_nis = lane._mapping(nis_audit["treatment"], "treatment NIS")
    treatment_nis_overall = lane._mapping(treatment_nis["overall"], "treatment overall NIS")
    historical_replacement = _replacement_gate(
        treatment.pooled_metrics,
        treatment_nis_overall,
        effect_inputs.comparator,
    )
    hypothesis_passed = all(
        gate.get("passed") is True
        for gate in (primary_point_gate, nis_gate, distance_band_nis_gate)
    )
    audit = {
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_geometry_tail_scale_corrective_audit",
        "protocol_version": config.protocol_version,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "claim_scope": config.claim_scope,
        "experiment_id": config.experiment_id,
        "engagement_hash": engagement["engagement_hash"],
        "primary_comparison": "covariance_aware_treatment_vs_covariance_aware_control",
        "fixed_denominator": lane._DENOMINATOR,
        "eligible_truth_count": 101,
        "frozen_associated_count": 78,
        "measurement_ids_hash": lane._MEASUREMENT_IDS_HASH,
        "point_metrics": {
            "covariance_aware_control": dict(control.pooled_metrics),
            "covariance_aware_treatment": dict(treatment.pooled_metrics),
            "control_blocks": dict(control.block_metrics),
            "treatment_blocks": dict(treatment.block_metrics),
        },
        "historical_references": {
            "baseline_regression": dict(baseline_pooled),
            "baseline_blocks": dict(baseline_blocks),
            _LANE_TAIL_EXPERIMENT_ID: dict(effect_inputs.comparator["point"]),
            "lane_tail_nis": dict(effect_inputs.comparator["nis"]),
        },
        "nis_diagnostics": nis_audit,
        "gates": {
            "primary_control": primary_point_gate,
            "nis": nis_gate,
            "distance_band_nis": distance_band_nis_gate,
            "historical_replacement_reference": historical_replacement,
            "hypothesis_passed": hypothesis_passed,
        },
        "selection_eligible": False,
        "may_trigger_set03": False,
        "promotion_reason": "corrective_set01_treatment_delivery_requires_review",
    }
    stratified = _stratified_payload(
        effect_inputs.development,
        blind.context.queue,
        blind.context.observations,
        (control, treatment),
    )
    payloads = {
        "engagement.json": engagement_bytes,
        "audit.json": lane._json_bytes(audit),
        "control_predictions.jsonl": lane._oof_predictions_payload(control),
        "treatment_predictions.jsonl": lane._oof_predictions_payload(treatment),
        "stratified_metrics.json": lane._json_bytes(stratified),
    }
    output_hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()
    }
    manifest = {
        **effect_inputs.provenance,
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_geometry_tail_scale_corrective",
        "protocol_version": config.protocol_version,
        "experiment_id": config.experiment_id,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "run_status": "completed",
        "claim_scope": config.claim_scope,
        "config_path": str(config.config_path),
        "config_sha256": config.config_sha256,
        "covariance_aware_legacy_kalman": True,
        "identity_windows_hash": blind.context.identity_windows_hash,
        "metric_cache_hash": config.metric_cache_hash,
        "metric_observation_projection_hash": config.metric_observation_projection_hash,
        "point_calibration_hash": config.point_calibration_hash,
        "fixed_denominator": lane._DENOMINATOR,
        "measurement_ids_hash": lane._MEASUREMENT_IDS_HASH,
        "engagement_hash": engagement["engagement_hash"],
        "fold_scales_hash": engagement["fold_scales_hash"],
        "hypothesis_passed": hypothesis_passed,
        "selection_eligible": False,
        "may_trigger_set03": False,
        "output_hashes": output_hashes,
    }
    _verify_file_snapshot(blind.context.dataset_snapshot)
    _verify_file_snapshot(effect_inputs.dataset_snapshot)
    lock_hash = sha256_file(config.repo_root / "uv.lock")
    if lock_hash != effect_inputs.dependency_lock_hash:
        raise ValueError("dependency lock changed during the corrective experiment")
    lane._publish_outputs(
        config.output_path,
        {**payloads, "manifest.json": lane._json_bytes(manifest)},
    )
    return config.output_path


def _run_set01_geometry_tail_scale_corrective(config: GeometryTailScaleConfig) -> Path:
    blind = _run_corrective_blind_stage(config)
    try:
        _require_treatment_engagement(blind.fold_engagements)
    except TreatmentNotEngagedError as error:
        _publish_invalid_corrective_run(config, blind, error)
        raise
    effect_inputs = _load_corrective_effect_inputs(config, blind)
    return _run_corrective_effect_stage(config, blind, effect_inputs)


def run_set01_geometry_tail_scale(config_path: Path, repo_root: Path) -> Path:
    config = load_geometry_tail_scale_config(config_path, repo_root)
    if config.output_path.exists():
        raise FileExistsError(config.output_path)
    if config.corrective:
        return _run_set01_geometry_tail_scale_corrective(config)
    comparator = _load_lane_tail_comparator(config)
    _source_bytes, source_manifest, candidate_metrics, block_metrics = lane._verify_static_inputs(
        config
    )
    development = lane._development_source_config(config, source_manifest)
    dataset_paths = (
        config.config_path,
        *(config.development_dir / filename for filename in lane._SOURCE_FILES.values()),
        development.bundle_manifest_path,
        config.truth_events_path,
        development.associations_path,
        config.metric_cache_path / "metric_cache_manifest.json",
        config.metric_cache_path / "metric_observations.jsonl",
        config.point_calibration_path,
        config.lane_tail_audit_path,
    )
    provenance = repository_provenance(
        config.repo_root,
        config={
            "config_sha256": config.config_sha256,
            "experiment_id": _EXPERIMENT_ID,
            "fixed_denominator": lane._DENOMINATOR,
        },
        dataset_paths=dataset_paths,
        observation_cache_hash=config.metric_cache_hash,
        command=(
            "PYTHONPATH=backend uv run --locked python -m "
            "ops.evidence.utfpr.geometry_tail_scale_run "
            f"--config {config.config_path} --repo-root {config.repo_root}"
        ),
        random_seed=0,
    )
    dataset_snapshot = lane._mapping(provenance.get("dataset_file_hashes"), "dataset file hashes")
    if set(dataset_snapshot) != {str(path) for path in dataset_paths}:
        raise ValueError("provenance snapshot does not cover every frozen input")
    expected_file_hashes = {
        str(config.config_path): config.config_sha256,
        **{
            str(config.development_dir / filename): config.source_hashes[key]
            for key, filename in lane._SOURCE_FILES.items()
        },
        str(development.bundle_manifest_path): development.bundle_manifest_sha256,
        str(config.truth_events_path): config.truth_events_sha256,
        str(config.point_calibration_path): config.point_calibration_sha256,
        str(config.lane_tail_audit_path): config.lane_tail_audit_sha256,
    }
    if any(
        dataset_snapshot.get(path) != expected for path, expected in expected_file_hashes.items()
    ):
        raise ValueError("provenance snapshot differs from a frozen input hash")
    dependency_lock_hash = provenance.get("dependency_lock_hash")
    if not isinstance(dependency_lock_hash, str):
        raise ValueError("dependency lock hash is required")
    if sha256_file(development.bundle_manifest_path) != development.bundle_manifest_sha256:
        raise ValueError("Set01 bundle manifest SHA256 mismatch")
    if (
        association_artifact_hash(development.associations_path)
        != development.association_artifact_hash
    ):
        raise ValueError("Set01 association artifact hash mismatch")

    truths = tuple(load_truth_events_csv(config.truth_events_path))
    associations = tuple(load_ground_truth_associations_csv(development.associations_path))
    if len(truths) != 101 or any(
        truth.dataset_id != "utfpr" or truth.eligible_group != "Set01" for truth in truths
    ):
        raise ValueError("Set01 eligible truth cohort differs from the frozen protocol")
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
        raise ValueError("Set01 V2 metric cache identity differs from the frozen protocol")
    point_calibration = load_point_calibration_artifact(
        config.point_calibration_path,
        expected_sha256=config.point_calibration_sha256,
        expected_artifact_hash=config.point_calibration_hash,
    )
    _validate_point_calibration_source(point_calibration, cache.manifest)
    lane_affines = _artifact_lane_affines(point_calibration)

    queue = build_structure_evaluation_queue(
        freeze_association_windows(truths, associations), cache.observations
    )
    if (
        queue.eligible_truth_count != 101
        or queue.frozen_associated_count != 78
        or queue.structure_eligible_count != lane._DENOMINATOR
        or queue.measurement_ids_hash != lane._MEASUREMENT_IDS_HASH
    ):
        raise ValueError("rebuilt Set01 structure queue differs from frozen 101/78/72 protocol")
    structural_predictions = lane._structural_predictions(queue)
    observations_by_tracker = lane._observations_by_tracker(cache.observations)
    for measurement_id, prediction in structural_predictions.items():
        tracker_id = int(prediction["tracker_id"])
        rows = observations_by_tracker.get(tracker_id, ())
        structural_predictions[measurement_id] = {
            **prediction,
            "lane_id": lane._window_lane(
                rows, {**prediction, "lane_id": rows[0].lane_id if rows else None}
            ),
        }
    condition_by_measurement = _conditions_by_measurement(
        structural_predictions,
        observations_by_tracker,
        config.distance_thresholds_m,
    )
    folds = lane._source_folds(block_metrics, structural_predictions)
    candidate = next(
        item for item in development_candidates() if item.candidate_id == lane._SOURCE_CANDIDATE_ID
    )
    if (
        candidate.kind.value != "kalman"
        or candidate.q_low != 0.20
        or candidate.velocity_initialization != "zero"
        or candidate.gap_fill_source_frames != 0
    ):
        raise ValueError("frozen geometry-tail candidate is not kalman q0.20 zero")

    fold_evaluations: list[CandidateOOFEvaluation] = []
    validation_blocks: list[str] = []
    validation_measurements: set[str] = set()
    fold_audits: list[dict[str, object]] = []
    overall_nis: list[float] = []
    nis_by_block: dict[str, list[float]] = defaultdict(list)
    nis_by_band: dict[str, list[float]] = defaultdict(list)
    first_window = queue.eligible_windows[0]
    for fold in folds:
        block_id = fold.validation_block
        training_ids = fold.training_measurement_ids
        validation_ids = fold.validation_measurement_ids
        training_trackers = {
            int(structural_predictions[measurement_id]["tracker_id"]): measurement_id
            for measurement_id in training_ids
        }
        validation_trackers = {
            int(structural_predictions[measurement_id]["tracker_id"]): measurement_id
            for measurement_id in validation_ids
        }
        lane.validate_fold_tracker_isolation(training_trackers, validation_trackers)
        scales, training_event_counts, training_innovation_counts = _fit_fold_scales(
            training_ids,
            structural_predictions,
            observations_by_tracker,
            condition_by_measurement,
        )
        scaled_observations = _scale_observations(
            cache.observations,
            tuple(structural_predictions),
            structural_predictions,
            condition_by_measurement,
            scales,
        )
        replay = replay_metric_observations_v2(
            scaled_observations,
            profile=candidate.profile(),
            lane_affines=lane_affines,
            point_calibration_hash=config.point_calibration_hash,
            clip=first_window.clip,
            camera_id=first_window.camera_id,
            tuning=candidate.replay_tuning(),
        )
        fold_predictions = aggregate_profile_predictions(
            queue,
            scaled_observations,
            replay.reports,
            candidate=candidate,
            lane_affines=lane_affines,
            point_calibration_hash=config.point_calibration_hash,
        )
        fold_predictions_for_eval = tuple(
            replace(row, candidate_id=_EXPERIMENT_ID) for row in fold_predictions
        )
        fold_evaluations.append(
            evaluate_oof_candidate(
                queue,
                fold_predictions_for_eval,
                scaled_observations,
                truths,
            )
        )
        validation_blocks.append(block_id)
        prediction_rows = {row.measurement_id: row for row in fold_predictions}
        fold_nis: list[float] = []
        for measurement_id in validation_ids:
            if measurement_id in validation_measurements:
                raise ValueError("validation measurement was evaluated more than once")
            if measurement_id not in prediction_rows:
                raise ValueError("fold replay omitted a validation measurement")
            validation_measurements.add(measurement_id)
            structure = structural_predictions[measurement_id]
            tracker_id = int(structure["tracker_id"])
            band = condition_by_measurement[measurement_id]
            values = lane._window_nis(
                structure,
                observations_by_tracker[tracker_id],
                covariance_scale=scales[band],
            )
            if not values:
                raise ValueError("validation tracker has no finite scaled physical-window NIS")
            fold_nis.extend(values)
            overall_nis.extend(values)
            nis_by_block[block_id].extend(values)
            nis_by_band[band].extend(values)
        fold_audits.append(
            {
                "validation_block": block_id,
                "training_measurement_ids": list(training_ids),
                "validation_measurement_ids": list(validation_ids),
                "distance_band_scales": dict(sorted(scales.items())),
                "training_event_counts_by_distance_band": dict(
                    sorted(training_event_counts.items())
                ),
                "training_innovation_counts_by_distance_band": dict(
                    sorted(training_innovation_counts.items())
                ),
                "scale_at_bound_counts": {
                    "minimum": sum(value == lane._MIN_SCALE for value in scales.values()),
                    "maximum": sum(value == lane._MAX_SCALE for value in scales.values()),
                },
                "validation_nis": lane._nis_summary(fold_nis),
            }
        )

    if validation_measurements != set(structural_predictions):
        raise ValueError("blocked folds do not cover the fixed 72-event queue")
    evaluation = lane._combine_fold_evaluations(
        queue,
        fold_evaluations,
        validation_blocks,
        diagnostic_kind="fold_consistent_geometry_tail_scale_resubstitution_diagnostic",
    )
    baseline_pooled, baseline_blocks = lane._baseline_metrics(candidate_metrics, block_metrics)
    point_gate = lane._metric_gate(
        evaluation.pooled_metrics,
        evaluation.block_metrics,
        baseline_pooled,
        baseline_blocks,
    )
    overall_nis_summary = lane._nis_summary(overall_nis)
    nis_gate = lane._nis_gate(overall_nis_summary)
    band_nis_gate = _distance_band_nis_gate(nis_by_band)
    replacement_gate = _replacement_gate(
        evaluation.pooled_metrics,
        overall_nis_summary,
        comparator,
    )
    hypothesis_passed = all(
        gate["passed"] is True for gate in (point_gate, nis_gate, band_nis_gate, replacement_gate)
    )

    audit = {
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_geometry_tail_scale_audit",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "claim_scope": config.claim_scope,
        "experiment_id": _EXPERIMENT_ID,
        "fixed_denominator": lane._DENOMINATOR,
        "eligible_truth_count": 101,
        "frozen_associated_count": 78,
        "measurement_ids_hash": lane._MEASUREMENT_IDS_HASH,
        "conditioning": {
            "feature": "median_world_y_m_inclusive_window",
            "thresholds_m": list(config.distance_thresholds_m),
            "boundary_rule": "less_or_equal",
        },
        "folds": fold_audits,
        "point_metrics": {
            "baseline_regression": dict(baseline_pooled),
            _LANE_TAIL_EXPERIMENT_ID: dict(comparator["point"]),
            _EXPERIMENT_ID: dict(evaluation.pooled_metrics),
            "treatment_blocks": dict(evaluation.block_metrics),
            "baseline_blocks": dict(baseline_blocks),
        },
        "nis_diagnostics": {
            "overall": overall_nis_summary,
            "lane_tail_comparator": dict(comparator["nis"]),
            "by_validation_block": {
                key: lane._nis_summary(value) for key, value in sorted(nis_by_block.items())
            },
            "by_distance_band": {
                key: lane._nis_summary(value) for key, value in sorted(nis_by_band.items())
            },
        },
        "gates": {
            "point": point_gate,
            "nis": nis_gate,
            "distance_band_nis": band_nis_gate,
            "replacement": replacement_gate,
            "hypothesis_passed": hypothesis_passed,
        },
        "selection_eligible": False,
        "may_trigger_set03": False,
        "promotion_reason": "sequential_set01_only_hypothesis_requires_review",
    }
    stratified = _stratified_payload(development, queue, cache.observations, (evaluation,))
    payloads = {
        "audit.json": lane._json_bytes(audit),
        "predictions.jsonl": lane._oof_predictions_payload(evaluation),
        "stratified_metrics.json": lane._json_bytes(stratified),
    }
    output_hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()
    }
    manifest = {
        **provenance,
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_geometry_tail_scale",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "claim_scope": config.claim_scope,
        "config_path": str(config.config_path),
        "config_sha256": config.config_sha256,
        "source_hashes": {
            **dict(sorted(config.source_hashes.items())),
            "truth_events_sha256": config.truth_events_sha256,
            "metric_cache_hash": config.metric_cache_hash,
            "metric_observation_projection_hash": config.metric_observation_projection_hash,
            "point_calibration_sha256": config.point_calibration_sha256,
            "point_calibration_hash": config.point_calibration_hash,
            "lane_tail_audit_sha256": config.lane_tail_audit_sha256,
        },
        "fixed_denominator": lane._DENOMINATOR,
        "measurement_ids_hash": lane._MEASUREMENT_IDS_HASH,
        "hypothesis_passed": hypothesis_passed,
        "selection_eligible": False,
        "may_trigger_set03": False,
        "output_hashes": output_hashes,
    }
    _verify_file_snapshot(dataset_snapshot)
    if sha256_file(config.repo_root / "uv.lock") != dependency_lock_hash:
        raise ValueError("dependency lock changed during the experiment")
    lane._publish_outputs(
        config.output_path,
        {**payloads, "manifest.json": lane._json_bytes(manifest)},
    )
    return config.output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the preregistered Set01 geometry-conditioned tail covariance audit."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[4],
    )
    args = parser.parse_args(argv)
    print(run_set01_geometry_tail_scale(args.config, args.repo_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
