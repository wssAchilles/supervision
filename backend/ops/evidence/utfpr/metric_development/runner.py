from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from itertools import product
from pathlib import Path
from typing import Any, ClassVar

import yaml
from domain.speed.evidence import SpeedExperimentProfile, SpeedGroundTruthEvent
from domain.speed.interval_estimation import (
    IntervalSpeedMethod,
    IntervalSpeedMethodConfig,
    MetricObservationV2,
    estimate_interval_speed,
)
from domain.speed.lane_scale_calibration import (
    LaneScaleCalibrationMode,
    LaneScaleCalibrationSample,
    LaneSpeedCalibration,
    fit_lane_speed_calibration,
)
from domain.speed.uncertainty_propagation import (
    UNCERTAINTY_FORMULA_HASH,
    UNCERTAINTY_MODEL_ID,
)

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_associations_csv,
    load_truth_events_csv,
    repository_provenance,
    sha256_file,
)
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.replay import _connected_tracklets, _tracklet_graph
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
    build_structure_evaluation_queue,
    freeze_association_windows,
)
from ops.evidence.utfpr.metric_development.uncertainty_calibration import (
    StageUncertaintySample,
    build_set01_stage_uncertainty_calibration,
)
from ops.evidence.utfpr.metric_nis import (
    NISObservationSummary,
    summarize_post_gate_nis,
    summarize_pre_gate_nis,
)
from ops.evidence.utfpr.metric_observation_cache import load_metric_observation_cache
from ops.evidence.utfpr.metric_replay import (
    KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
    KALMAN_MOTION_MODEL_CONSTANT_VELOCITY,
    KALMAN_MOTION_MODEL_CONTRACT_HASH,
    MetricReplayTuning,
    replay_metric_observations_v2,
)
from ops.evidence.utfpr.tuning import (
    assign_set01_block,
    build_nested_folds,
    is_training_event_for_fold,
    measurement_midpoint_s,
)
from ops.evidence.utfpr.tuning_run.point_calibration import (
    load_point_calibration_artifact,
)


class CandidateKind(StrEnum):
    BASELINE = "baseline_regression"
    KALMAN = "kalman"
    ADAPTIVE_FUSION = "adaptive_fusion"
    FULL = "full"
    INTERVAL_OLS = "interval_ols"
    INTERVAL_HUBER = "interval_huber"


@dataclass(frozen=True)
class Set01MetricDevelopmentConfig:
    schema_version: int
    config_path: Path
    config_sha256: str
    repo_root: Path
    bundle_manifest_path: Path
    bundle_manifest_sha256: str
    truth_events_path: Path
    truth_events_sha256: str
    associations_path: Path
    association_artifact_hash: str
    metric_cache_path: Path
    metric_cache_hash: str
    metric_observation_projection_hash: str
    point_calibration_path: Path
    point_calibration_sha256: str
    point_calibration_hash: str
    eligible_truth_count: int
    frozen_associated_count: int
    common_cohort_count: int
    measurement_ids_hash: str
    fps: float
    distance_thresholds_m: tuple[float, float]
    track_age_thresholds_source_frames: tuple[float, float]
    output_path: Path
    parallel_process_noise_multiplier: float = 1.0
    primary_candidate_id: str | None = None
    local_asset_receipt_path: Path | None = None
    local_asset_set_hash: str | None = None
    candidate_protocol_id: str | None = None
    speed_lineage_schema_version: int | None = None
    stage_boundary_contract_hash: str | None = None
    uncertainty_model_id: str | None = None
    uncertainty_formula_hash: str | None = None
    uncertainty_calibration_split: str | None = None
    kalman_motion_model: str = KALMAN_MOTION_MODEL_CONSTANT_VELOCITY
    motion_model_contract_hash: str | None = None
    h2_control_signatures_path: Path | None = None
    h2_control_signatures_sha256: str | None = None
    h2_control_signatures_hash: str | None = None


@dataclass(frozen=True)
class DevelopmentCandidate:
    candidate_id: str
    kind: CandidateKind
    q_low: float
    velocity_initialization: str
    gap_fill_source_frames: int
    speed_source_policy: str | None = None

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id must not be empty")
        if not isinstance(self.kind, CandidateKind):
            raise TypeError("kind must be a CandidateKind")
        MetricReplayTuning(
            q_low=self.q_low,
            velocity_initialization=self.velocity_initialization,
            full_gap_fill_source_frames=self.gap_fill_source_frames,
        )
        if self.kind is not CandidateKind.FULL and self.gap_fill_source_frames != 0:
            raise ValueError("only full candidates may fill gaps")
        if self.speed_source_policy is not None:
            expected = {
                CandidateKind.BASELINE: "raw_position",
                CandidateKind.KALMAN: "filtered_velocity",
                CandidateKind.FULL: "reconstructed_position",
            }.get(self.kind)
            if self.speed_source_policy != expected:
                raise ValueError("speed source policy is incompatible with candidate kind")

    @property
    def is_interval(self) -> bool:
        return self.kind in {CandidateKind.INTERVAL_OLS, CandidateKind.INTERVAL_HUBER}

    def profile(self) -> SpeedExperimentProfile:
        if self.is_interval:
            raise ValueError("interval candidates do not have a replay profile")
        return SpeedExperimentProfile.named(self.kind.value)

    def replay_tuning(self) -> MetricReplayTuning:
        if self.is_interval:
            raise ValueError("interval candidates do not have replay tuning")
        return MetricReplayTuning(
            q_low=self.q_low,
            velocity_initialization=self.velocity_initialization,
            full_gap_fill_source_frames=self.gap_fill_source_frames,
        )


@dataclass(frozen=True)
class DevelopmentPrediction:
    candidate_id: str
    dataset_id: str
    clip: str
    camera_id: str
    measurement_id: str
    frame_start: int
    frame_end: int
    tracker_id: int
    status: str
    reason: str | None
    lane_id: str | None
    raw_speed_kmh: float | None
    calibrated_speed_kmh: float | None
    point_calibration_hash: str
    sample_count: int
    speed_uncertainty_kmh: float | None = None
    uncertainty_status: str = "not_applicable"
    uncertainty_reason: str | None = None
    speed_source_counts: Mapping[str, int] = field(default_factory=dict)

    VALID_STATUSES: ClassVar[frozenset[str]] = frozenset({"success", "rejected", "failed"})
    VALID_UNCERTAINTY_STATUSES: ClassVar[frozenset[str]] = frozenset(
        {"success", "failed", "not_applicable"}
    )

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError("prediction status is invalid")
        if self.uncertainty_status not in self.VALID_UNCERTAINTY_STATUSES:
            raise ValueError("uncertainty status is invalid")
        if len(self.point_calibration_hash) != 64:
            raise ValueError("point_calibration_hash must be a SHA256")
        if self.status == "success":
            if self.reason is not None or self.lane_id is None:
                raise ValueError("successful prediction has invalid status fields")
            if self.raw_speed_kmh is None or self.calibrated_speed_kmh is None:
                raise ValueError("successful prediction requires raw and calibrated speeds")
        elif (
            self.reason is None
            or self.raw_speed_kmh is not None
            or self.calibrated_speed_kmh is not None
        ):
            raise ValueError("unsuccessful prediction has invalid status fields")
        if self.status != "success" and self.uncertainty_status != "not_applicable":
            raise ValueError("unsuccessful point prediction cannot carry uncertainty status")
        if self.uncertainty_status == "success":
            if self.speed_uncertainty_kmh is None or self.uncertainty_reason is not None:
                raise ValueError("successful uncertainty cannot have a reason")
            _finite_non_negative(
                self.speed_uncertainty_kmh,
                "speed_uncertainty_kmh",
            )
            if self.speed_uncertainty_kmh <= 0.0:
                raise ValueError("successful uncertainty must be positive")
        elif self.uncertainty_status == "failed":
            if self.speed_uncertainty_kmh is not None or not self.uncertainty_reason:
                raise ValueError("failed uncertainty requires a reason and no value")
        elif self.speed_uncertainty_kmh is not None or self.uncertainty_reason is not None:
            raise ValueError("not-applicable uncertainty cannot carry a value or reason")
        if any(
            not isinstance(source, str)
            or not source
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count <= 0
            for source, count in self.speed_source_counts.items()
        ):
            raise ValueError("speed source counts must contain positive integer counts")

    @classmethod
    def success(
        cls,
        *,
        candidate_id: str,
        window: FrozenAssociationWindow,
        lane_id: str,
        raw_speed_kmh: float,
        calibrated_speed_kmh: float,
        point_calibration_hash: str,
        sample_count: int = 0,
        speed_uncertainty_kmh: float | None = None,
        uncertainty_status: str = "not_applicable",
        uncertainty_reason: str | None = None,
        speed_source_counts: Mapping[str, int] | None = None,
    ) -> DevelopmentPrediction:
        return cls(
            **_window_fields(candidate_id, window),
            status="success",
            reason=None,
            lane_id=lane_id,
            raw_speed_kmh=_finite_non_negative(raw_speed_kmh, "raw_speed_kmh"),
            calibrated_speed_kmh=_finite_non_negative(
                calibrated_speed_kmh,
                "calibrated_speed_kmh",
            ),
            point_calibration_hash=point_calibration_hash,
            sample_count=sample_count,
            speed_uncertainty_kmh=speed_uncertainty_kmh,
            uncertainty_status=uncertainty_status,
            uncertainty_reason=uncertainty_reason,
            speed_source_counts=dict(speed_source_counts or {}),
        )

    @classmethod
    def excluded(
        cls,
        *,
        candidate_id: str,
        window: FrozenAssociationWindow,
        status: str,
        reason: str,
        lane_id: str | None,
        point_calibration_hash: str,
        sample_count: int = 0,
    ) -> DevelopmentPrediction:
        return cls(
            **_window_fields(candidate_id, window),
            status=status,
            reason=reason,
            lane_id=lane_id,
            raw_speed_kmh=None,
            calibrated_speed_kmh=None,
            point_calibration_hash=point_calibration_hash,
            sample_count=sample_count,
            speed_source_counts={},
        )

    @staticmethod
    def validate_complete(
        queue: StructureEvaluationQueue,
        predictions: Iterable[DevelopmentPrediction],
    ) -> tuple[DevelopmentPrediction, ...]:
        rows = tuple(predictions)
        expected = tuple(sorted(window.measurement_id for window in queue.eligible_windows))
        actual = tuple(row.measurement_id for row in rows)
        if actual != expected:
            raise ValueError("predictions require exactly one record per queue measurement")
        if rows and len({row.candidate_id for row in rows}) != 1:
            raise ValueError("predictions must belong to one candidate")
        return rows

    def to_mapping(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "dataset_id": self.dataset_id,
            "clip": self.clip,
            "camera_id": self.camera_id,
            "measurement_id": self.measurement_id,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "tracker_id": self.tracker_id,
            "status": self.status,
            "reason": self.reason,
            "lane_id": self.lane_id,
            "raw_speed_kmh": self.raw_speed_kmh,
            "calibrated_speed_kmh": self.calibrated_speed_kmh,
            "point_calibration_hash": self.point_calibration_hash,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class OOFMeasurement:
    measurement_id: str
    validation_block: str
    status: str
    reason: str | None
    lane_id: str | None
    raw_speed_kmh: float | None
    predicted_speed_kmh: float | None
    gt_speed_kmh: float
    signed_error_kmh: float | None


@dataclass(frozen=True)
class OOFFoldResult:
    validation_block: str
    training_measurement_ids: tuple[str, ...]
    validation_measurement_ids: tuple[str, ...]
    calibration: LaneSpeedCalibration
    metrics: Mapping[str, object]


@dataclass(frozen=True)
class CandidateOOFEvaluation:
    candidate_id: str
    oof_predictions: tuple[OOFMeasurement, ...]
    folds: tuple[OOFFoldResult, ...]
    pooled_metrics: Mapping[str, object]
    block_metrics: Mapping[str, object]
    resubstitution_diagnostic: Mapping[str, object]


def development_candidates() -> tuple[DevelopmentCandidate, ...]:
    rows = [
        DevelopmentCandidate(
            candidate_id=CandidateKind.BASELINE.value,
            kind=CandidateKind.BASELINE,
            q_low=0.05,
            velocity_initialization="zero",
            gap_fill_source_frames=0,
        )
    ]
    for kind in (CandidateKind.KALMAN, CandidateKind.ADAPTIVE_FUSION):
        for q_low, initialization in product((0.05, 0.10, 0.20), ("zero", "two_point")):
            rows.append(
                DevelopmentCandidate(
                    candidate_id=f"{kind.value}_q{q_low:.2f}_{initialization}",
                    kind=kind,
                    q_low=q_low,
                    velocity_initialization=initialization,
                    gap_fill_source_frames=0,
                )
            )
    for q_low, initialization, gap in product(
        (0.05, 0.10, 0.20),
        ("zero", "two_point"),
        (0, 3),
    ):
        rows.append(
            DevelopmentCandidate(
                candidate_id=f"full_q{q_low:.2f}_{initialization}_gap{gap}",
                kind=CandidateKind.FULL,
                q_low=q_low,
                velocity_initialization=initialization,
                gap_fill_source_frames=gap,
            )
        )
    for kind in (CandidateKind.INTERVAL_OLS, CandidateKind.INTERVAL_HUBER):
        rows.append(
            DevelopmentCandidate(
                candidate_id=kind.value,
                kind=kind,
                q_low=0.05,
                velocity_initialization="zero",
                gap_fill_source_frames=0,
            )
        )
    return tuple(sorted(rows, key=lambda row: row.candidate_id))


def stage_isolated_candidates() -> tuple[DevelopmentCandidate, ...]:
    rows = [
        DevelopmentCandidate(
            candidate_id=CandidateKind.BASELINE.value,
            kind=CandidateKind.BASELINE,
            q_low=0.05,
            velocity_initialization="zero",
            gap_fill_source_frames=0,
            speed_source_policy="raw_position",
        )
    ]
    for q_low, initialization in product((0.05, 0.10, 0.20), ("zero", "two_point")):
        rows.append(
            DevelopmentCandidate(
                candidate_id=f"kalman_filtered_velocity_q{q_low:.2f}_{initialization}",
                kind=CandidateKind.KALMAN,
                q_low=q_low,
                velocity_initialization=initialization,
                gap_fill_source_frames=0,
                speed_source_policy="filtered_velocity",
            )
        )
        for gap in (0, 3):
            rows.append(
                DevelopmentCandidate(
                    candidate_id=(f"full_stage_isolated_q{q_low:.2f}_{initialization}_gap{gap}"),
                    kind=CandidateKind.FULL,
                    q_low=q_low,
                    velocity_initialization=initialization,
                    gap_fill_source_frames=gap,
                    speed_source_policy="reconstructed_position",
                )
            )
    return tuple(sorted(rows, key=lambda row: row.candidate_id))


def _candidate_kalman_motion_model(
    config: Set01MetricDevelopmentConfig,
    candidate: DevelopmentCandidate,
) -> str:
    if config.kalman_motion_model not in {
        KALMAN_MOTION_MODEL_CONSTANT_VELOCITY,
        KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
    }:
        raise ValueError("kalman motion model is not frozen")
    if (
        config.kalman_motion_model == KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION
        and candidate.candidate_id == config.primary_candidate_id
    ):
        return KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION
    return KALMAN_MOTION_MODEL_CONSTANT_VELOCITY


def predict_interval_candidate(
    queue: StructureEvaluationQueue,
    observations: Iterable[MetricObservationV2],
    *,
    candidate: DevelopmentCandidate,
    lane_affines: Mapping[str, tuple[float, float]],
    point_calibration_hash: str,
) -> tuple[DevelopmentPrediction, ...]:
    if not candidate.is_interval:
        raise ValueError("interval prediction requires an interval candidate")
    rows = _observation_rows(observations)
    method = (
        IntervalSpeedMethod.OLS
        if candidate.kind is CandidateKind.INTERVAL_OLS
        else IntervalSpeedMethod.HUBER
    )
    config = IntervalSpeedMethodConfig(
        method=method,
        longitudinal_axis=(0.0, 1.0),
        min_samples=int(queue.fixed_conditions["min_samples"]),
        min_span_s=float(queue.fixed_conditions["min_span_s"]),
        min_frame_coverage=float(queue.fixed_conditions["min_frame_coverage"]),
        max_frame_gap=int(queue.fixed_conditions["max_source_frame_gap"]),
        huber_delta_m=0.2,
        lane_speed_scales=(),
    )
    predictions: list[DevelopmentPrediction] = []
    for window in sorted(queue.eligible_windows, key=lambda row: row.measurement_id):
        window_rows = _rows_for_window(rows, window)
        lane_id, lane_reason = _frozen_lane(window_rows, lane_affines)
        if lane_reason is not None:
            predictions.append(
                DevelopmentPrediction.excluded(
                    candidate_id=candidate.candidate_id,
                    window=window,
                    status="rejected",
                    reason=lane_reason,
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=len(window_rows),
                )
            )
            continue
        assert lane_id is not None
        estimate = estimate_interval_speed(
            window_rows,
            frame_start=window.frame_start,
            frame_end=window.frame_end,
            tracker_ids=(window.tracker_id,),
            component_id=window.component_id,
            config=config,
        )
        if estimate.predicted_speed_kmh is None:
            reason = (
                estimate.exclusion_reason.value
                if estimate.exclusion_reason is not None
                else "interval_estimation_failed"
            )
            predictions.append(
                DevelopmentPrediction.excluded(
                    candidate_id=candidate.candidate_id,
                    window=window,
                    status="failed",
                    reason=reason,
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=estimate.sample_count,
                )
            )
            continue
        calibrated = _apply_lane_affine(estimate.predicted_speed_kmh, lane_id, lane_affines)
        predictions.append(
            DevelopmentPrediction.success(
                candidate_id=candidate.candidate_id,
                window=window,
                lane_id=lane_id,
                raw_speed_kmh=estimate.predicted_speed_kmh,
                calibrated_speed_kmh=calibrated,
                point_calibration_hash=point_calibration_hash,
                sample_count=estimate.sample_count,
            )
        )
    return DevelopmentPrediction.validate_complete(queue, predictions)


def aggregate_profile_predictions(
    queue: StructureEvaluationQueue,
    observations: Iterable[MetricObservationV2],
    reports: Iterable[Mapping[str, Any]],
    *,
    candidate: DevelopmentCandidate,
    lane_affines: Mapping[str, tuple[float, float]],
    point_calibration_hash: str,
) -> tuple[DevelopmentPrediction, ...]:
    if candidate.is_interval:
        raise ValueError("profile aggregation requires a replay profile candidate")
    rows = _observation_rows(observations)
    report_rows = tuple(reports)
    tracklet_graph = _tracklet_graph(report_rows) if candidate.kind is CandidateKind.FULL else {}
    predictions: list[DevelopmentPrediction] = []
    for window in sorted(queue.eligible_windows, key=lambda row: row.measurement_id):
        window_rows = _rows_for_window(rows, window)
        lane_id, lane_reason = _frozen_lane(window_rows, lane_affines)
        if lane_reason is not None:
            predictions.append(
                DevelopmentPrediction.excluded(
                    candidate_id=candidate.candidate_id,
                    window=window,
                    status="rejected",
                    reason=lane_reason,
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=len(window_rows),
                )
            )
            continue
        assert lane_id is not None
        tracker_ids = (
            _connected_tracklets(window.tracker_id, tracklet_graph)
            if candidate.kind is CandidateKind.FULL
            else {window.tracker_id}
        )
        frame_values: dict[int, list[float]] = {}
        frame_uncertainties: dict[int, list[float]] = {}
        source_counts: dict[str, int] = {}
        mixed_connected_lane = False
        invalid_lineage = False
        uncertainty_failure = False
        for report in report_rows:
            frame_index = int(report["frame_index"])
            if not window.frame_start <= frame_index <= window.frame_end:
                continue
            for track in report.get("active_tracks", []):
                if not isinstance(track, Mapping):
                    continue
                tracker_id = int(track.get("tracker_id", -1))
                if tracker_id not in tracker_ids:
                    continue
                if track.get("physics_valid") is not True:
                    continue
                if (
                    candidate.kind is CandidateKind.FULL
                    and tracker_id != window.tracker_id
                    and track.get("lane_id") != lane_id
                ):
                    mixed_connected_lane = True
                    break
                if track.get("speed_calibration_applied") is not True:
                    if candidate.speed_source_policy is not None:
                        invalid_lineage = True
                        break
                    continue
                track_calibration_hash = track.get("point_calibration_hash")
                if track_calibration_hash is None and candidate.speed_source_policy is not None:
                    invalid_lineage = True
                    break
                if track_calibration_hash != point_calibration_hash:
                    raise ValueError("profile report point calibration hash mismatch")
                raw = _optional_finite_non_negative(track.get("uncalibrated_speed_kmh"))
                if raw is None:
                    if candidate.speed_source_policy is not None:
                        invalid_lineage = True
                        break
                    continue
                if candidate.speed_source_policy is not None:
                    try:
                        source = _stage_track_source(
                            track,
                            candidate,
                            raw,
                            lane_id=lane_id,
                            lane_affines=lane_affines,
                        )
                    except ValueError:
                        invalid_lineage = True
                        break
                    source_counts[source] = source_counts.get(source, 0) + 1
                    uncertainty = _optional_finite_non_negative(track.get("speed_uncertainty_kmh"))
                    if uncertainty is None or uncertainty <= 0.0:
                        uncertainty_failure = True
                    else:
                        frame_uncertainties.setdefault(frame_index, []).append(uncertainty)
                frame_values.setdefault(frame_index, []).append(raw)
            if mixed_connected_lane or invalid_lineage:
                break
        if mixed_connected_lane:
            predictions.append(
                DevelopmentPrediction.excluded(
                    candidate_id=candidate.candidate_id,
                    window=window,
                    status="rejected",
                    reason="mixed_connected_lane",
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=0,
                )
            )
            continue
        if invalid_lineage:
            predictions.append(
                DevelopmentPrediction.excluded(
                    candidate_id=candidate.candidate_id,
                    window=window,
                    status="failed",
                    reason="invalid_metric_speed_lineage",
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=0,
                )
            )
            continue
        if not frame_values:
            predictions.append(
                DevelopmentPrediction.excluded(
                    candidate_id=candidate.candidate_id,
                    window=window,
                    status="rejected",
                    reason="no_valid_raw_speed_in_window",
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=0,
                )
            )
            continue
        raw_speed = float(
            statistics.median(statistics.median(values) for values in frame_values.values())
        )
        speed_uncertainty = (
            None
            if candidate.speed_source_policy is None or uncertainty_failure
            else float(
                statistics.median(
                    statistics.median(values) for values in frame_uncertainties.values()
                )
            )
        )
        predictions.append(
            DevelopmentPrediction.success(
                candidate_id=candidate.candidate_id,
                window=window,
                lane_id=lane_id,
                raw_speed_kmh=raw_speed,
                calibrated_speed_kmh=_apply_lane_affine(raw_speed, lane_id, lane_affines),
                point_calibration_hash=point_calibration_hash,
                sample_count=len(frame_values),
                speed_uncertainty_kmh=speed_uncertainty,
                uncertainty_status=(
                    "not_applicable"
                    if candidate.speed_source_policy is None
                    else ("failed" if uncertainty_failure else "success")
                ),
                uncertainty_reason=("missing_frame_uncertainty" if uncertainty_failure else None),
                speed_source_counts=source_counts,
            )
        )
    return DevelopmentPrediction.validate_complete(queue, predictions)


def evaluate_oof_candidate(
    queue: StructureEvaluationQueue,
    predictions: Iterable[DevelopmentPrediction],
    observations: Iterable[MetricObservationV2],
    truth_events: Iterable[SpeedGroundTruthEvent],
) -> CandidateOOFEvaluation:
    """Evaluate frozen raw predictions with candidate-specific purged OOF affines."""
    frozen_predictions = DevelopmentPrediction.validate_complete(queue, predictions)
    rows = _observation_rows(observations)
    prediction_by_id = {row.measurement_id: row for row in frozen_predictions}
    window_by_id = {row.measurement_id: row for row in queue.eligible_windows}
    lanes_by_id: dict[str, str] = {}
    for measurement_id, window in window_by_id.items():
        lane_id, reason = _observation_lane(_rows_for_window(rows, window))
        if reason is not None:
            raise ValueError(f"OOF queue measurement {measurement_id} has {reason}")
        assert lane_id is not None
        if prediction_by_id[measurement_id].lane_id != lane_id:
            raise ValueError("OOF prediction lane differs from V2 observations")
        lanes_by_id[measurement_id] = lane_id

    truth_by_id = _truth_by_queue(queue, truth_events)

    fold_results: list[OOFFoldResult] = []
    oof_by_id: dict[str, OOFMeasurement] = {}
    for fold in build_nested_folds():
        training = tuple(
            row
            for row in frozen_predictions
            if row.status == "success"
            and row.raw_speed_kmh is not None
            and row.raw_speed_kmh > 0.0
            and is_training_event_for_fold(
                measurement_midpoint_s(row.frame_start, row.frame_end),
                fold,
            )
        )
        calibration = _fit_oof_affine(training, truth_by_id, lanes_by_id)
        validation = tuple(
            row
            for row in frozen_predictions
            if assign_set01_block(measurement_midpoint_s(row.frame_start, row.frame_end))
            == fold.validation_block
        )
        measurements = tuple(
            _oof_measurement(row, truth_by_id[row.measurement_id], calibration)
            for row in validation
        )
        for measurement in measurements:
            if measurement.measurement_id in oof_by_id:
                raise ValueError("OOF measurement was evaluated more than once")
            oof_by_id[measurement.measurement_id] = measurement
        fold_results.append(
            OOFFoldResult(
                validation_block=fold.validation_block,
                training_measurement_ids=tuple(row.measurement_id for row in training),
                validation_measurement_ids=tuple(row.measurement_id for row in validation),
                calibration=calibration,
                metrics=_measurement_metrics(measurements, len(validation)),
            )
        )
    if set(oof_by_id) != set(window_by_id):
        raise ValueError("OOF folds do not cover the fixed queue")
    oof_predictions = tuple(oof_by_id[key] for key in sorted(oof_by_id))
    pooled = _measurement_metrics(oof_predictions, len(frozen_predictions))
    block_metrics = {
        "blocks": {
            fold.validation_block: dict(fold.metrics)
            for fold in sorted(fold_results, key=lambda row: row.validation_block)
        },
        "macro": _block_macro(fold_results),
    }

    full_training = tuple(
        row
        for row in frozen_predictions
        if row.status == "success" and row.raw_speed_kmh is not None and row.raw_speed_kmh > 0.0
    )
    full_calibration = _fit_oof_affine(full_training, truth_by_id, lanes_by_id)
    resubstitution = tuple(
        _oof_measurement(row, truth_by_id[row.measurement_id], full_calibration)
        for row in frozen_predictions
    )
    diagnostic = {
        "kind": "full_72_fit_resubstitution_diagnostic",
        "selection_eligible": False,
        "training_measurement_ids": [row.measurement_id for row in full_training],
        "metrics": _measurement_metrics(resubstitution, len(frozen_predictions)),
        "calibration": _calibration_mapping(full_calibration),
    }
    return CandidateOOFEvaluation(
        candidate_id=frozen_predictions[0].candidate_id,
        oof_predictions=oof_predictions,
        folds=tuple(sorted(fold_results, key=lambda row: row.validation_block)),
        pooled_metrics=pooled,
        block_metrics=block_metrics,
        resubstitution_diagnostic=diagnostic,
    )


def evaluate_frozen_calibration_candidate(
    queue: StructureEvaluationQueue,
    predictions: Iterable[DevelopmentPrediction],
    truth_events: Iterable[SpeedGroundTruthEvent],
) -> CandidateOOFEvaluation:
    """Score the frozen point calibration without fitting a candidate affine."""
    frozen_predictions = DevelopmentPrediction.validate_complete(queue, predictions)
    truth_by_id = _truth_by_queue(queue, truth_events)
    measurements = tuple(
        _frozen_calibration_measurement(
            prediction,
            truth_by_id[prediction.measurement_id],
        )
        for prediction in frozen_predictions
    )
    blocks: dict[str, Mapping[str, object]] = {}
    for block_id in ("D0", "D1", "D2", "D3"):
        block_rows = tuple(row for row in measurements if row.validation_block == block_id)
        blocks[block_id] = _measurement_metrics(block_rows, len(block_rows))
    return CandidateOOFEvaluation(
        candidate_id=frozen_predictions[0].candidate_id,
        oof_predictions=measurements,
        folds=(),
        pooled_metrics=_measurement_metrics(measurements, len(frozen_predictions)),
        block_metrics={
            "blocks": blocks,
            "macro": _metric_mapping_macro(blocks.values()),
        },
        resubstitution_diagnostic={
            "kind": "not_applicable_frozen_point_calibration",
            "selection_eligible": False,
        },
    )


def build_nis_diagnostics(
    candidate: DevelopmentCandidate,
    queue: StructureEvaluationQueue,
    observations: Iterable[MetricObservationV2],
    *,
    parallel_process_noise_multiplier: float = 1.0,
    kalman_motion_model: str = KALMAN_MOTION_MODEL_CONSTANT_VELOCITY,
) -> dict[str, object]:
    if candidate.kind not in {
        CandidateKind.KALMAN,
        CandidateKind.ADAPTIVE_FUSION,
        CandidateKind.FULL,
    }:
        return {"applicable": False, "reason": "not_applicable"}
    rows = _observation_rows(observations)
    frame_windows_by_tracker: dict[int, tuple[int, int]] = {}
    for window in queue.eligible_windows:
        if window.tracker_id in frame_windows_by_tracker:
            raise ValueError("NIS diagnostics require one fixed window per tracker")
        frame_windows_by_tracker[window.tracker_id] = (window.frame_start, window.frame_end)
    scales: dict[str, object] = {}
    for scale in (1.0, 2.0, 4.0):
        summary = summarize_pre_gate_nis(
            rows,
            frame_windows_by_tracker=frame_windows_by_tracker,
            q_low=candidate.q_low,
            velocity_initialization=candidate.velocity_initialization,
            covariance_scale=scale,
            parallel_process_noise_multiplier=parallel_process_noise_multiplier,
            kalman_motion_model=kalman_motion_model,
        )
        scales[f"{scale:g}"] = {
            "sample_count": summary.sample_count,
            "invalid_count": summary.invalid_count,
            "mean": summary.mean,
            "p95": summary.p95,
            "above_9_21_ratio": summary.above_9_21_ratio,
        }
    return {
        "applicable": True,
        "admission_scale": 1.0,
        "scales": scales,
    }


def build_post_gate_nis(
    candidate: DevelopmentCandidate,
    queue: StructureEvaluationQueue,
    reports: Iterable[Mapping[str, Any]],
) -> dict[str, object]:
    if candidate.kind is CandidateKind.KALMAN:
        return {"applicable": False, "reason": "gate_not_enabled"}
    if candidate.kind is not CandidateKind.FULL:
        return {"applicable": False, "reason": "not_applicable"}
    windows: dict[int, tuple[int, int]] = {}
    for window in queue.eligible_windows:
        if window.tracker_id in windows:
            raise ValueError("post-gate NIS requires one fixed window per tracker")
        windows[window.tracker_id] = (window.frame_start, window.frame_end)
    admitted: list[float] = []
    rejected: list[float] = []
    for report in reports:
        frame_index = int(report["frame_index"])
        for track in report.get("active_tracks", []):
            if not isinstance(track, Mapping):
                continue
            tracker_id = int(track.get("tracker_id", -1))
            frame_window = windows.get(tracker_id)
            if frame_window is None or not frame_window[0] <= frame_index <= frame_window[1]:
                continue
            value = track.get("innovation_nis")
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError("post-gate innovation_nis must be numeric")
            gate_status = track.get("metric_nis_gate_status")
            if gate_status not in {"admitted", "rejected"}:
                raise ValueError("post-gate innovation_nis has no known gate status")
            target = rejected if gate_status == "rejected" else admitted
            target.append(float(value))
    summary = summarize_post_gate_nis(
        admitted_nis=admitted,
        rejected_nis=rejected,
    )
    return {
        "applicable": True,
        "admitted": _nis_summary_mapping(summary.admitted),
        "rejected": _nis_summary_mapping(summary.rejected),
    }


def select_development_recommendation(
    evaluations: Iterable[CandidateOOFEvaluation],
    nis_diagnostics: Mapping[str, Mapping[str, object]],
    *,
    candidate_definitions: Iterable[DevelopmentCandidate] | None = None,
    primary_candidate_id: str | None = None,
    stratified_metrics: Mapping[str, object] | None = None,
    primary_precondition_reasons: Iterable[str] = (),
) -> dict[str, object]:
    rows = tuple(evaluations)
    by_id = {row.candidate_id: row for row in rows}
    if len(by_id) != len(rows) or CandidateKind.BASELINE.value not in by_id:
        raise ValueError("development selection requires one baseline evaluation")
    definitions = {
        row.candidate_id: row
        for row in (
            development_candidates()
            if candidate_definitions is None
            else tuple(candidate_definitions)
        )
    }
    frozen_precondition_reasons = tuple(primary_precondition_reasons)
    if any(not reason for reason in frozen_precondition_reasons) or len(
        set(frozen_precondition_reasons)
    ) != len(frozen_precondition_reasons):
        raise ValueError("primary precondition reasons must be unique non-empty strings")
    if primary_candidate_id is None and frozen_precondition_reasons:
        raise ValueError("primary precondition reasons require a frozen primary")
    if not set(by_id) <= set(definitions):
        raise ValueError("development evaluation contains an unknown candidate")
    if primary_candidate_id is not None:
        primary_definition = definitions.get(primary_candidate_id)
        if (
            primary_candidate_id != _H3_PRIMARY_CANDIDATE_ID
            or primary_definition is None
            or primary_definition.kind is not CandidateKind.KALMAN
            or primary_candidate_id not in by_id
        ):
            raise ValueError("directional primary candidate is not the frozen Kalman candidate")
        if stratified_metrics is None:
            raise ValueError("directional selection requires stratified metrics")
        stratified_candidates = _mapping_field(stratified_metrics, "candidates")
        baseline_strata = _mapping(
            stratified_candidates.get(CandidateKind.BASELINE.value),
            "baseline stratified metrics",
        )
        primary_strata = _mapping(
            stratified_candidates.get(primary_candidate_id),
            "primary stratified metrics",
        )
    else:
        baseline_strata = None
        primary_strata = None
    baseline = by_id[CandidateKind.BASELINE.value]
    baseline_mae = _metric_float(baseline.pooled_metrics, "mae_kmh")
    baseline_rmse = _metric_float(baseline.pooled_metrics, "rmse_kmh")
    baseline_coverage = _metric_float(baseline.pooled_metrics, "coverage")
    baseline_blocks = _mapping_field(baseline.block_metrics, "blocks")
    baseline_measurements = _evaluation_measurements_by_id(baseline)
    block_ids = tuple(
        sorted({measurement.validation_block for measurement in baseline_measurements.values()})
    )
    if not block_ids:
        raise ValueError("baseline evaluation has no validation blocks")

    admissions: list[dict[str, object]] = []
    admitted: list[tuple[CandidateOOFEvaluation, Mapping[str, object]]] = []
    for evaluation in sorted(rows, key=lambda row: row.candidate_id):
        candidate = definitions[evaluation.candidate_id]
        candidate_measurements = _evaluation_measurements_by_id(evaluation)
        paired = _paired_error_metrics(
            baseline_measurements,
            candidate_measurements,
        )
        reasons: list[str] = []
        if candidate.kind is CandidateKind.BASELINE:
            admitted_flag = True
        elif candidate.is_interval:
            reasons.append("outside_preregistered_search_space")
            admitted_flag = False
        else:
            mae = _optional_metric_float(evaluation.pooled_metrics, "mae_kmh")
            rmse = _optional_metric_float(evaluation.pooled_metrics, "rmse_kmh")
            coverage = _metric_float(evaluation.pooled_metrics, "coverage")
            if mae is None or rmse is None:
                reasons.append("no_success")
            else:
                if mae >= baseline_mae:
                    reasons.append("pooled_mae_not_better")
                if rmse >= baseline_rmse:
                    reasons.append("pooled_rmse_not_better")
            if _metric_count(paired, "n") == 0:
                reasons.append("no_paired_success")
            else:
                if _metric_float(paired, "candidate_mae_kmh") >= _metric_float(
                    paired,
                    "baseline_mae_kmh",
                ):
                    reasons.append("paired_mae_not_better")
                if _metric_float(paired, "candidate_rmse_kmh") >= _metric_float(
                    paired,
                    "baseline_rmse_kmh",
                ):
                    reasons.append("paired_rmse_not_better")
            if coverage < baseline_coverage:
                reasons.append("coverage_below_baseline")
            if candidate.candidate_id == primary_candidate_id:
                reasons.extend(frozen_precondition_reasons)
                if _metric_count(evaluation.pooled_metrics, "success_count") != 72:
                    reasons.append("primary_success_count_not_72")
                if coverage != 1.0:
                    reasons.append("primary_coverage_not_1")
                if baseline_strata is None or primary_strata is None:
                    raise ValueError("directional stratified metrics are unavailable")
                if _h3_stratum_degraded(
                    baseline_strata,
                    primary_strata,
                    dimension="lane_id",
                    label="1",
                ):
                    reasons.append("lane_1_degraded")
                if _h3_stratum_degraded(
                    baseline_strata,
                    primary_strata,
                    dimension="track_age",
                    label="mature",
                ):
                    reasons.append("mature_track_age_degraded")
            candidate_blocks = _mapping_field(evaluation.block_metrics, "blocks")
            for block_id in block_ids:
                candidate_block_rows = tuple(
                    measurement
                    for measurement in candidate_measurements.values()
                    if measurement.validation_block == block_id
                )
                if not any(row.signed_error_kmh is not None for row in candidate_block_rows):
                    reasons.append(f"block_{block_id}_no_success")
                    continue
                baseline_block = _mapping(
                    baseline_blocks.get(block_id),
                    f"baseline block {block_id}",
                )
                candidate_block = _mapping(
                    candidate_blocks.get(block_id),
                    f"candidate block {block_id}",
                )
                candidate_block_mae = _optional_metric_float(candidate_block, "mae_kmh")
                candidate_block_rmse = _optional_metric_float(candidate_block, "rmse_kmh")
                baseline_block_mae = _optional_metric_float(baseline_block, "mae_kmh")
                baseline_block_rmse = _optional_metric_float(baseline_block, "rmse_kmh")
                if (
                    candidate_block_mae is None
                    or candidate_block_rmse is None
                    or baseline_block_mae is None
                    or baseline_block_rmse is None
                ):
                    reasons.append(f"block_{block_id}_pooled_metrics_missing")
                elif (
                    candidate_block_mae > baseline_block_mae
                    or candidate_block_rmse > baseline_block_rmse
                ):
                    reasons.append(f"block_{block_id}_pooled_degraded")
                paired_block = _paired_error_metrics(
                    baseline_measurements,
                    candidate_measurements,
                    block_id=block_id,
                )
                if _metric_count(paired_block, "n") == 0:
                    reasons.append(f"block_{block_id}_no_paired_success")
                elif _metric_float(
                    paired_block,
                    "candidate_mae_kmh",
                ) > _metric_float(
                    paired_block,
                    "baseline_mae_kmh",
                ) or _metric_float(
                    paired_block,
                    "candidate_rmse_kmh",
                ) > _metric_float(
                    paired_block,
                    "baseline_rmse_kmh",
                ):
                    reasons.append(f"block_{block_id}_degraded")
            if candidate.kind in {
                CandidateKind.KALMAN,
                CandidateKind.ADAPTIVE_FUSION,
                CandidateKind.FULL,
            }:
                reasons.extend(
                    _nis_admission_reasons(
                        nis_diagnostics.get(candidate.candidate_id),
                        expected_sample_count=(
                            _H3_PRE_GATE_NIS_SAMPLE_COUNT
                            if candidate.candidate_id == primary_candidate_id
                            else None
                        ),
                    )
                )
            admitted_flag = not reasons
            if admitted_flag:
                admitted.append((evaluation, paired))
        admissions.append(
            {
                "candidate_id": candidate.candidate_id,
                "admitted": admitted_flag,
                "reasons": reasons,
                "oof_mae_kmh": _optional_metric_float(evaluation.pooled_metrics, "mae_kmh"),
                "oof_rmse_kmh": _optional_metric_float(evaluation.pooled_metrics, "rmse_kmh"),
                "coverage": _metric_float(evaluation.pooled_metrics, "coverage"),
                "paired_n": paired["n"],
                "paired_measurement_ids_hash": paired["measurement_ids_hash"],
                "paired_candidate_mae_kmh": paired["candidate_mae_kmh"],
                "paired_candidate_rmse_kmh": paired["candidate_rmse_kmh"],
                "paired_baseline_mae_kmh": paired["baseline_mae_kmh"],
                "paired_baseline_rmse_kmh": paired["baseline_rmse_kmh"],
            }
        )
    if primary_candidate_id is None:
        recommended_pair = min(
            admitted,
            key=lambda row: (
                _metric_float(row[0].pooled_metrics, "mae_kmh"),
                _metric_float(row[0].pooled_metrics, "rmse_kmh"),
                row[0].candidate_id,
            ),
            default=None,
        )
        recommendation = baseline if recommended_pair is None else recommended_pair[0]
    else:
        recommendation = (
            by_id[primary_candidate_id]
            if any(row[0].candidate_id == primary_candidate_id for row in admitted)
            else baseline
        )
    may_trigger_set03 = False
    if primary_candidate_id is not None:
        primary_admitted = next(
            (
                admission.get("admitted")
                for admission in admissions
                if admission.get("candidate_id") == primary_candidate_id
            ),
            False,
        )
        may_trigger_set03 = (
            recommendation.candidate_id == primary_candidate_id and primary_admitted is True
        )
    ledger: dict[str, object] = {
        "stage": "Set01_post_freeze_metric_development",
        "may_trigger_set03": may_trigger_set03,
        "existing_formal_selection": CandidateKind.BASELINE.value,
        "development_recommendation": recommendation.candidate_id,
        "selection_basis": "baseline_candidate_paired_success_with_fixed_denominator",
        "candidate_admission": admissions,
    }
    if primary_candidate_id is not None:
        ledger["primary_candidate_id"] = primary_candidate_id
    return ledger


def _h3_stratum_degraded(
    baseline_strata: Mapping[str, object],
    primary_strata: Mapping[str, object],
    *,
    dimension: str,
    label: str,
) -> bool:
    try:
        baseline = _mapping(
            _mapping_field(baseline_strata, dimension).get(label),
            f"baseline {dimension} {label}",
        )
        primary = _mapping(
            _mapping_field(primary_strata, dimension).get(label),
            f"primary {dimension} {label}",
        )
        baseline_denominator = _metric_count(baseline, "denominator")
        primary_denominator = _metric_count(primary, "denominator")
        baseline_success_count = _metric_count(baseline, "success_count")
        primary_success_count = _metric_count(primary, "success_count")
    except ValueError:
        return True
    if (
        baseline_denominator <= 0
        or primary_denominator != baseline_denominator
        or primary_success_count * baseline_denominator
        < baseline_success_count * primary_denominator
    ):
        return True
    baseline_mae = _optional_metric_float(baseline, "mae_kmh")
    baseline_rmse = _optional_metric_float(baseline, "rmse_kmh")
    primary_mae = _optional_metric_float(primary, "mae_kmh")
    primary_rmse = _optional_metric_float(primary, "rmse_kmh")
    return (
        baseline_mae is None
        or baseline_rmse is None
        or primary_mae is None
        or primary_rmse is None
        or primary_mae > baseline_mae
        or primary_rmse > baseline_rmse
    )


_DEVELOPMENT_OUTPUT_FILES_V1 = frozenset(
    {
        "structure_queue.json",
        "predictions.jsonl",
        "candidate_metrics.json",
        "block_metrics.json",
        "stratified_metrics.json",
        "nis_diagnostics.json",
        "ledger.json",
    }
)
_STAGE_ISOLATED_OUTPUT_FILES = frozenset(
    {
        "structure_queue.json",
        "predictions.jsonl",
        "candidate_metrics.json",
        "block_metrics.json",
        "stratified_metrics.json",
        "nis_pre_gate.json",
        "nis_post_gate.json",
        "uncertainty_calibration.json",
        "lineage_audit.json",
        "ledger.json",
    }
)

_STAGE_BOUNDARY_CONTRACT_HASH = "bd3255795e48487bc64bbeba23879789c94fff26a56f383afb15f192e1e96722"
_UNCERTAINTY_MODEL_ID = UNCERTAINTY_MODEL_ID
_UNCERTAINTY_FORMULA_HASH = UNCERTAINTY_FORMULA_HASH
_H3_PRIMARY_CANDIDATE_ID = "kalman_filtered_velocity_q0.20_zero"
_H3_PRE_GATE_NIS_SAMPLE_COUNT = 2161

_MODEL_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _bundle_model_provenance(
    bundle_manifest_path: Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[str | None, str | None]:
    """Read the model identity anchored by the validated Set01 bundle manifest.

    The evidence-chain worktree intentionally does not carry the large model
    weights file.  The bundle manifest is already SHA256-bound by
    ``_build_development_outputs`` and therefore provides the reproducible
    model hash for a clean run.  Unit fixtures may omit the bundle file; in
    that case provenance remains absent rather than inventing an identity.
    """

    try:
        raw = bundle_manifest_path.read_bytes()
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        raise ValueError("Set01 bundle manifest cannot be read") from exc
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Set01 bundle manifest changed before model provenance read")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Set01 bundle manifest is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("Set01 bundle manifest must be a JSON object")
    model_hash = payload.get("model_hash")
    if model_hash is None:
        return None, None
    if not isinstance(model_hash, str) or _MODEL_HASH_PATTERN.fullmatch(model_hash) is None:
        raise ValueError("Set01 bundle manifest model_hash must be a lowercase SHA256")
    model_name = payload.get("model_name", "yolo11n.pt")
    if not isinstance(model_name, str) or not model_name or Path(model_name).name != model_name:
        raise ValueError("Set01 bundle manifest model_name must be a plain filename")
    return model_name, model_hash


def _h3_scoped_repository_state(config: Set01MetricDevelopmentConfig) -> dict[str, object]:
    try:
        config_pathspec = config.config_path.relative_to(config.repo_root).as_posix()
    except ValueError as exc:
        raise ValueError("treatment config must be inside the repository") from exc
    pathspecs = ("backend", config_pathspec, "pyproject.toml", "uv.lock")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=config.repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty_output = subprocess.run(
        [
            "git",
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "--",
            *pathspecs,
        ],
        cwd=config.repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty_output:
        raise ValueError("treatment scoped Git state is dirty")
    return {"git_commit": commit, "git_dirty": False}


def _stage_ledger_may_trigger_set03(source: bytes) -> bool:
    try:
        payload = json.loads(source)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("stage ledger may_trigger_set03 is invalid") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("stage ledger may_trigger_set03 is invalid")
    value = payload.get("may_trigger_set03")
    if not isinstance(value, bool):
        raise ValueError("stage ledger may_trigger_set03 is invalid")
    return value


def run_set01_metric_development(config_path: Path, repo_root: Path) -> Path:
    config = _load_development_config(config_path, repo_root)
    treatment_repository_state = (
        _h3_scoped_repository_state(config) if config.primary_candidate_id is not None else None
    )
    if config.output_path.exists() or config.output_path.is_symlink():
        raise FileExistsError(config.output_path)
    local_asset_receipt_sha256 = (
        _verify_local_asset_receipt(config) if config.schema_version == 2 else None
    )
    payloads = (
        _build_development_outputs(
            config,
            verified_local_asset_receipt_sha256=local_asset_receipt_sha256,
        )
        if config.schema_version == 2
        else _build_development_outputs(config)
    )
    expected_outputs = (
        _STAGE_ISOLATED_OUTPUT_FILES if config.schema_version == 2 else _DEVELOPMENT_OUTPUT_FILES_V1
    )
    if set(payloads) != expected_outputs:
        raise ValueError("metric development output files differ from contract")
    may_trigger_set03 = (
        _stage_ledger_may_trigger_set03(payloads["ledger.json"])
        if config.schema_version == 2
        else False
    )
    output_hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in sorted(payloads.items())
    }
    model_path = config.repo_root / "yolo11n.pt"
    dataset_paths = [
        config.config_path,
        config.bundle_manifest_path,
        config.truth_events_path,
        config.associations_path,
        config.metric_cache_path / "metric_cache_manifest.json",
        config.point_calibration_path,
    ]
    if config.local_asset_receipt_path is not None:
        dataset_paths.append(config.local_asset_receipt_path)
    if config.h2_control_signatures_path is not None:
        dataset_paths.append(config.h2_control_signatures_path)
    repository_state_kwargs: dict[str, Any] = {}
    if treatment_repository_state is not None:
        repository_state_kwargs["repository_state"] = treatment_repository_state
    provenance = repository_provenance(
        config.repo_root,
        config={"config_sha256": config.config_sha256},
        dataset_paths=tuple(dataset_paths),
        model_path=model_path if model_path.exists() else None,
        observation_cache_hash=config.metric_cache_hash,
        command=(
            "PYTHONPATH=backend uv run --locked python -m "
            "ops.evidence.utfpr.metric_development "
            f"--config {config.config_path}"
        ),
        random_seed=0,
        **repository_state_kwargs,
    )
    bundle_model_name, bundle_model_hash = _bundle_model_provenance(
        config.bundle_manifest_path,
        expected_sha256=config.bundle_manifest_sha256,
    )
    if bundle_model_hash is not None:
        recorded_model_hash = provenance.get("model_weights_hash")
        if recorded_model_hash not in {None, bundle_model_hash}:
            raise ValueError("model hash differs from the Set01 bundle manifest")
        provenance["model_name"] = bundle_model_name
        provenance["model_weights_hash"] = bundle_model_hash
    manifest = {
        **provenance,
        "schema_version": config.schema_version,
        "artifact_kind": "utfpr_set01_metric_development",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "stage": (
            "stage_isolated_metric_development"
            if config.schema_version == 2
            else "post_freeze_metric_development"
        ),
        "may_trigger_set03": may_trigger_set03,
        "config_path": str(config.config_path),
        "config_sha256": config.config_sha256,
        "source_hashes": {
            "bundle_manifest_sha256": config.bundle_manifest_sha256,
            "truth_events_sha256": config.truth_events_sha256,
            "association_artifact_hash": config.association_artifact_hash,
            "metric_cache_hash": config.metric_cache_hash,
            "metric_observation_projection_hash": config.metric_observation_projection_hash,
            "point_calibration_sha256": config.point_calibration_sha256,
            "point_calibration_hash": config.point_calibration_hash,
        },
        "queue": {
            "eligible_truth_count": config.eligible_truth_count,
            "frozen_associated_count": config.frozen_associated_count,
            "common_cohort_count": config.common_cohort_count,
            "measurement_ids_hash": config.measurement_ids_hash,
        },
        "candidate_count": len(development_candidates()),
        "output_hashes": output_hashes,
    }
    if config.schema_version == 2:
        lineage = _mapping(
            json.loads(payloads["lineage_audit.json"]),
            "lineage audit",
        )
        uncertainty_calibration = _mapping(
            json.loads(payloads["uncertainty_calibration.json"]),
            "uncertainty calibration",
        )
        uncertainty_calibration_hash = _required_sha(
            uncertainty_calibration,
            "artifact_hash",
        )
        lineage_candidates = _mapping_field(lineage, "candidates")
        manifest.update(
            {
                "candidate_count": len(stage_isolated_candidates()),
                "speed_lineage_schema_version": config.speed_lineage_schema_version,
                "stage_boundary_contract_hash": config.stage_boundary_contract_hash,
                "speed_source_policy": {
                    candidate.candidate_id: candidate.speed_source_policy
                    for candidate in stage_isolated_candidates()
                },
                "candidate_final_speed_source": {
                    candidate_id: _mapping(value, candidate_id).get("final_speed_sources")
                    for candidate_id, value in lineage_candidates.items()
                },
                "speed_source_counts": {
                    candidate_id: _mapping(value, candidate_id).get("speed_source_counts")
                    for candidate_id, value in lineage_candidates.items()
                },
                "source_completeness_counts": {
                    candidate_id: _mapping(value, candidate_id).get("source_completeness_counts")
                    for candidate_id, value in lineage_candidates.items()
                },
                "identifiability_status": {
                    candidate_id: _mapping(value, candidate_id).get("identifiability_status")
                    for candidate_id, value in lineage_candidates.items()
                },
                "pre_gate_nis_hash": output_hashes["nis_pre_gate.json"],
                "post_gate_nis_hash": output_hashes["nis_post_gate.json"],
                "uncertainty_calibration_hash": uncertainty_calibration_hash,
                "uncertainty_calibration_sha256": output_hashes["uncertainty_calibration.json"],
                "local_asset_receipt_sha256": local_asset_receipt_sha256,
                "local_asset_set_hash": config.local_asset_set_hash,
                "observation_cache_hash": config.metric_cache_hash,
                "structure_measurement_ids_hash": config.measurement_ids_hash,
                "calibration_hash": uncertainty_calibration_hash,
                "point_calibration_hash": config.point_calibration_hash,
                "uncertainty_model_id": config.uncertainty_model_id,
                "uncertainty_formula_hash": config.uncertainty_formula_hash,
                "uncertainty_calibration_split": config.uncertainty_calibration_split,
            }
        )
        if config.parallel_process_noise_multiplier != 1.0:
            manifest["parallel_process_noise_multiplier"] = config.parallel_process_noise_multiplier
            manifest["primary_candidate_id"] = config.primary_candidate_id
        if config.kalman_motion_model == KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION:
            manifest["kalman_motion_model"] = config.kalman_motion_model
            manifest["motion_model_contract_hash"] = config.motion_model_contract_hash
            manifest["primary_candidate_id"] = config.primary_candidate_id
            manifest["h2_control_signatures_sha256"] = config.h2_control_signatures_sha256
            manifest["h2_control_signatures_hash"] = config.h2_control_signatures_hash
            manifest["h2_control_parity"] = _mapping(
                json.loads(payloads["ledger.json"]),
                "stage ledger",
            ).get("h2_control_parity")
    if treatment_repository_state is not None:
        final_repository_state = _h3_scoped_repository_state(config)
        if final_repository_state != treatment_repository_state:
            raise ValueError("treatment scoped Git commit changed before publication")
    _publish_development_outputs(
        config.output_path,
        {**payloads, "manifest.json": _json_bytes(manifest)},
    )
    return config.output_path


def _load_development_config(
    config_path: Path,
    repo_root: Path,
) -> Set01MetricDevelopmentConfig:
    if _contains_forbidden_set_reference(str(config_path)):
        raise ValueError("config_path references a forbidden UTFPR test set")
    source = config_path.read_bytes()
    payload = _mapping(yaml.safe_load(source), "metric development config")
    schema_version = payload.get("schema_version")
    if schema_version not in {1, 2}:
        raise ValueError("metric development schema_version must be 1 or 2")
    expected = {
        "schema_version",
        "dataset_id",
        "set_id",
        "split",
        "inputs",
        "fixed_queue",
        "protocol",
        "output_path",
    }
    if schema_version == 2:
        expected.add("candidate_protocol")
    if set(payload) != expected:
        raise ValueError(
            f"metric development config fields differ from schema version {schema_version}"
        )
    if (
        payload.get("dataset_id") != "utfpr"
        or payload.get("set_id") != "Set01"
        or payload.get("split") != "dev"
    ):
        raise ValueError("metric development config accepts only utfpr/Set01/dev")
    inputs = _mapping_field(payload, "inputs")
    input_fields = {
        "bundle_manifest_path",
        "bundle_manifest_sha256",
        "truth_events_path",
        "truth_events_sha256",
        "associations_path",
        "association_artifact_hash",
        "metric_cache_path",
        "metric_cache_hash",
        "metric_observation_projection_hash",
        "point_calibration_path",
        "point_calibration_sha256",
        "point_calibration_hash",
    }
    if schema_version == 2:
        input_fields.update(
            {
                "local_asset_receipt_path",
                "local_asset_set_hash",
            }
        )
    h4_input_fields = {
        *input_fields,
        "h2_control_signatures_path",
        "h2_control_signatures_sha256",
        "h2_control_signatures_hash",
    }
    actual_input_fields = frozenset(inputs)
    if actual_input_fields not in {frozenset(input_fields), frozenset(h4_input_fields)}:
        raise ValueError("metric development input fields differ from contract")
    has_h2_control_signatures = actual_input_fields == h4_input_fields
    fixed = _mapping_field(payload, "fixed_queue")
    if set(fixed) != {
        "eligible_truth_count",
        "frozen_associated_count",
        "common_cohort_count",
        "measurement_ids_hash",
    }:
        raise ValueError("metric development queue fields differ from contract")
    protocol = _mapping_field(payload, "protocol")
    if set(protocol) != {
        "fps",
        "distance_thresholds_m",
        "track_age_thresholds_source_frames",
    }:
        raise ValueError("metric development protocol fields differ from contract")
    fps = _required_positive_float(protocol, "fps")
    if schema_version == 2 and not math.isclose(
        fps,
        30.15,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("stage-isolated FPS is not frozen at 30.15")
    path_names = [
        "bundle_manifest_path",
        "truth_events_path",
        "associations_path",
        "metric_cache_path",
        "point_calibration_path",
    ]
    if schema_version == 2:
        path_names.append("local_asset_receipt_path")
    if has_h2_control_signatures:
        path_names.append("h2_control_signatures_path")
    raw_paths = {name: _required_text(inputs, name) for name in path_names}
    for name, value in raw_paths.items():
        if _contains_forbidden_set_reference(value):
            raise ValueError(f"{name} references a forbidden UTFPR test set")
    paths = {name: _repo_path(repo_root, value) for name, value in raw_paths.items()}
    for name in path_names:
        if name == "h2_control_signatures_path":
            continue
        if not any("set01" in part.casefold() for part in paths[name].parts):
            raise ValueError(f"{name} must be bound to Set01")
    candidate_protocol: Mapping[str, object] = {}
    parallel_process_noise_multiplier = 1.0
    primary_candidate_id: str | None = None
    kalman_motion_model = KALMAN_MOTION_MODEL_CONSTANT_VELOCITY
    motion_model_contract_hash: str | None = None
    if schema_version == 2:
        candidate_protocol = _mapping_field(payload, "candidate_protocol")
        candidate_protocol_fields = {
            "id",
            "speed_lineage_schema_version",
            "stage_boundary_contract_hash",
            "uncertainty_model_id",
            "uncertainty_formula_hash",
            "uncertainty_calibration_split",
        }
        base_protocol_fields = frozenset(candidate_protocol_fields)
        h3_protocol_fields = frozenset(
            {
                *candidate_protocol_fields,
                "parallel_process_noise_multiplier",
                "primary_candidate_id",
            }
        )
        h4_protocol_fields = frozenset(
            {
                *candidate_protocol_fields,
                "kalman_motion_model",
                "motion_model_contract_hash",
                "primary_candidate_id",
            }
        )
        actual_protocol_fields = frozenset(candidate_protocol)
        if actual_protocol_fields not in {
            base_protocol_fields,
            h3_protocol_fields,
            h4_protocol_fields,
        }:
            raise ValueError("stage-isolated candidate protocol fields differ from contract")
        if (
            candidate_protocol.get("id") != "utfpr_stage_isolated_v1"
            or candidate_protocol.get("speed_lineage_schema_version") != 1
            or candidate_protocol.get("stage_boundary_contract_hash")
            != _STAGE_BOUNDARY_CONTRACT_HASH
            or candidate_protocol.get("uncertainty_model_id") != _UNCERTAINTY_MODEL_ID
            or candidate_protocol.get("uncertainty_formula_hash") != _UNCERTAINTY_FORMULA_HASH
            or candidate_protocol.get("uncertainty_calibration_split") != "set01_60s_block_oof"
        ):
            raise ValueError("stage-isolated candidate protocol is not frozen")
        if actual_protocol_fields == h3_protocol_fields:
            parallel_process_noise_multiplier = _required_positive_float(
                candidate_protocol,
                "parallel_process_noise_multiplier",
            )
            if parallel_process_noise_multiplier != 4.0:
                raise ValueError("parallel_process_noise_multiplier treatment must be frozen at 4")
            primary_candidate_id = _required_text(candidate_protocol, "primary_candidate_id")
            if primary_candidate_id != _H3_PRIMARY_CANDIDATE_ID:
                raise ValueError("directional primary candidate is not frozen")
        elif actual_protocol_fields == h4_protocol_fields:
            kalman_motion_model = _required_text(candidate_protocol, "kalman_motion_model")
            if kalman_motion_model != KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION:
                raise ValueError("constant acceleration motion model is not frozen")
            motion_model_contract_hash = _required_sha(
                candidate_protocol,
                "motion_model_contract_hash",
            )
            if motion_model_contract_hash != KALMAN_MOTION_MODEL_CONTRACT_HASH:
                raise ValueError("motion model contract hash differs from frozen H4")
            primary_candidate_id = _required_text(candidate_protocol, "primary_candidate_id")
            if primary_candidate_id != _H3_PRIMARY_CANDIDATE_ID:
                raise ValueError("constant acceleration primary candidate is not frozen")
    if (kalman_motion_model == KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION) != (
        has_h2_control_signatures
    ):
        raise ValueError("H4 treatment requires the frozen H2 control signature artifact")
    raw_output_path = _required_text(payload, "output_path")
    if _contains_forbidden_set_reference(raw_output_path):
        raise ValueError("output_path references a forbidden UTFPR test set")
    return Set01MetricDevelopmentConfig(
        schema_version=int(schema_version),
        config_path=config_path.resolve(),
        config_sha256=hashlib.sha256(source).hexdigest(),
        repo_root=repo_root.resolve(),
        bundle_manifest_path=paths["bundle_manifest_path"],
        bundle_manifest_sha256=_required_sha(inputs, "bundle_manifest_sha256"),
        truth_events_path=paths["truth_events_path"],
        truth_events_sha256=_required_sha(inputs, "truth_events_sha256"),
        associations_path=paths["associations_path"],
        association_artifact_hash=_required_sha(inputs, "association_artifact_hash"),
        metric_cache_path=paths["metric_cache_path"],
        metric_cache_hash=_required_sha(inputs, "metric_cache_hash"),
        metric_observation_projection_hash=_required_sha(
            inputs,
            "metric_observation_projection_hash",
        ),
        point_calibration_path=paths["point_calibration_path"],
        point_calibration_sha256=_required_sha(inputs, "point_calibration_sha256"),
        point_calibration_hash=_required_sha(inputs, "point_calibration_hash"),
        eligible_truth_count=_required_count(fixed, "eligible_truth_count"),
        frozen_associated_count=_required_count(fixed, "frozen_associated_count"),
        common_cohort_count=_required_count(fixed, "common_cohort_count"),
        measurement_ids_hash=_required_sha(fixed, "measurement_ids_hash"),
        fps=fps,
        distance_thresholds_m=_two_thresholds(protocol, "distance_thresholds_m"),
        track_age_thresholds_source_frames=_two_thresholds(
            protocol,
            "track_age_thresholds_source_frames",
        ),
        output_path=_repo_path(repo_root, raw_output_path),
        parallel_process_noise_multiplier=parallel_process_noise_multiplier,
        primary_candidate_id=primary_candidate_id,
        local_asset_receipt_path=paths.get("local_asset_receipt_path"),
        local_asset_set_hash=(
            _required_sha(inputs, "local_asset_set_hash") if schema_version == 2 else None
        ),
        candidate_protocol_id=(
            _required_text(candidate_protocol, "id") if schema_version == 2 else None
        ),
        speed_lineage_schema_version=(1 if schema_version == 2 else None),
        stage_boundary_contract_hash=(
            _required_sha(candidate_protocol, "stage_boundary_contract_hash")
            if schema_version == 2
            else None
        ),
        uncertainty_model_id=(
            _required_text(candidate_protocol, "uncertainty_model_id")
            if schema_version == 2
            else None
        ),
        uncertainty_formula_hash=(
            _required_sha(candidate_protocol, "uncertainty_formula_hash")
            if schema_version == 2
            else None
        ),
        uncertainty_calibration_split=(
            _required_text(candidate_protocol, "uncertainty_calibration_split")
            if schema_version == 2
            else None
        ),
        kalman_motion_model=kalman_motion_model,
        motion_model_contract_hash=motion_model_contract_hash,
        h2_control_signatures_path=paths.get("h2_control_signatures_path"),
        h2_control_signatures_sha256=(
            _required_sha(inputs, "h2_control_signatures_sha256")
            if has_h2_control_signatures
            else None
        ),
        h2_control_signatures_hash=(
            _required_sha(inputs, "h2_control_signatures_hash")
            if has_h2_control_signatures
            else None
        ),
    )


def _load_h2_control_signatures(
    config: Set01MetricDevelopmentConfig,
) -> Mapping[str, object]:
    path = config.h2_control_signatures_path
    expected_sha256 = config.h2_control_signatures_sha256
    expected_artifact_hash = config.h2_control_signatures_hash
    if path is None or expected_sha256 is None or expected_artifact_hash is None:
        raise ValueError("H4 treatment has no frozen H2 control signature artifact")
    try:
        source = path.read_bytes()
        payload = _mapping(json.loads(source), "H2 control signature artifact")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("H2 control signature artifact cannot be read") from exc
    if hashlib.sha256(source).hexdigest() != expected_sha256:
        raise ValueError("H2 control signature artifact SHA256 mismatch")
    artifact_hash = _required_sha(payload, "artifact_hash")
    unsigned = {key: value for key, value in payload.items() if key != "artifact_hash"}
    if artifact_hash != expected_artifact_hash or canonical_hash(unsigned) != artifact_hash:
        raise ValueError("H2 control signature artifact hash mismatch")
    if (
        payload.get("schema_version") != 1
        or payload.get("artifact_kind") != "utfpr_h2_control_signatures"
        or payload.get("dataset_id") != "utfpr"
        or payload.get("set_id") != "Set01"
        or payload.get("source_run") != "set01_kalman_covariance_floor_v1"
        or payload.get("source_predictions_sha256")
        != "6be936a0b45a2c6c07b8aac30d25c4e56fd73b08c23c13007f539071e0a8b9c8"
        or payload.get("source_pre_gate_nis_sha256")
        != "96ad2823013ce799773e1e7d8a94d61344f7fe4f370875366eb8920f264a8343"
        or payload.get("observation_cache_hash") != config.metric_cache_hash
        or payload.get("structure_measurement_ids_hash") != config.measurement_ids_hash
    ):
        raise ValueError("H2 control signature artifact identity differs from frozen H2")
    return payload


def _build_development_outputs(
    config: Set01MetricDevelopmentConfig,
    *,
    verified_local_asset_receipt_sha256: str | None = None,
    include_lineage_records: bool = False,
) -> dict[str, bytes]:
    if include_lineage_records and config.schema_version != 2:
        raise ValueError("lineage records require metric development schema version 2")
    if config.schema_version == 2:
        if verified_local_asset_receipt_sha256 is None:
            verified_local_asset_receipt_sha256 = _verify_local_asset_receipt(config)
        _required_sha(
            {"verified_local_asset_receipt_sha256": verified_local_asset_receipt_sha256},
            "verified_local_asset_receipt_sha256",
        )
    h2_control_signatures = (
        _load_h2_control_signatures(config)
        if config.kalman_motion_model == KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION
        else None
    )
    if sha256_file(config.bundle_manifest_path) != config.bundle_manifest_sha256:
        raise ValueError("Set01 bundle manifest SHA256 mismatch")
    if sha256_file(config.truth_events_path) != config.truth_events_sha256:
        raise ValueError("Set01 truth events SHA256 mismatch")
    if association_artifact_hash(config.associations_path) != config.association_artifact_hash:
        raise ValueError("Set01 association artifact hash mismatch")
    truths = tuple(load_truth_events_csv(config.truth_events_path))
    associations = tuple(load_ground_truth_associations_csv(config.associations_path))
    if len(truths) != config.eligible_truth_count or any(
        truth.dataset_id != "utfpr" or truth.eligible_group != "Set01" for truth in truths
    ):
        raise ValueError("Set01 eligible truth cohort differs from config")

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
        raise ValueError("Set01 metric cache identity differs from config")
    point_calibration = load_point_calibration_artifact(
        config.point_calibration_path,
        expected_sha256=config.point_calibration_sha256,
        expected_artifact_hash=config.point_calibration_hash,
    )
    _validate_point_calibration_source(point_calibration, cache.manifest)
    lane_affines = _artifact_lane_affines(point_calibration)

    frozen = freeze_association_windows(truths, associations)
    queue = build_structure_evaluation_queue(frozen, cache.observations)
    if (
        queue.eligible_truth_count != config.eligible_truth_count
        or queue.frozen_associated_count != config.frozen_associated_count
        or queue.structure_eligible_count != config.common_cohort_count
        or queue.measurement_ids_hash != config.measurement_ids_hash
    ):
        raise ValueError("Set01 fixed structure queue differs from config")
    first_window = queue.eligible_windows[0]

    candidates = (
        stage_isolated_candidates() if config.schema_version == 2 else development_candidates()
    )
    all_predictions: list[DevelopmentPrediction] = []
    evaluations: list[CandidateOOFEvaluation] = []
    pre_nis_by_candidate: dict[str, Mapping[str, object]] = {}
    post_nis_by_candidate: dict[str, Mapping[str, object]] = {}
    replay_reports_by_candidate: dict[str, Iterable[Mapping[str, Any]]] = {}
    candidate_by_id = {candidate.candidate_id: candidate for candidate in candidates}
    for candidate in candidates:
        candidate_motion_model = _candidate_kalman_motion_model(config, candidate)
        if candidate.is_interval:
            predictions = predict_interval_candidate(
                queue,
                cache.observations,
                candidate=candidate,
                lane_affines=lane_affines,
                point_calibration_hash=config.point_calibration_hash,
            )
        else:
            replay = replay_metric_observations_v2(
                cache.observations,
                profile=candidate.profile(),
                lane_affines=lane_affines,
                point_calibration_hash=config.point_calibration_hash,
                clip=first_window.clip,
                camera_id=first_window.camera_id,
                tuning=replace(
                    candidate.replay_tuning(),
                    parallel_process_noise_multiplier=(
                        config.parallel_process_noise_multiplier
                        if candidate.kind is CandidateKind.KALMAN
                        else 1.0
                    ),
                    kalman_motion_model=candidate_motion_model,
                ),
                covariance_aware_legacy_kalman=(
                    config.schema_version == 2 and candidate.kind is CandidateKind.KALMAN
                ),
                speed_source_policy=candidate.speed_source_policy,
            )
            if config.schema_version == 2:
                replay_contract = vars(replay)
                if (
                    replay_contract.get("speed_lineage_schema_version")
                    != config.speed_lineage_schema_version
                    or replay_contract.get("stage_boundary_contract_hash")
                    != config.stage_boundary_contract_hash
                ):
                    raise ValueError("metric replay speed lineage contract mismatch")
                if include_lineage_records:
                    replay_reports_by_candidate[candidate.candidate_id] = replay.reports
            predictions = aggregate_profile_predictions(
                queue,
                cache.observations,
                replay.reports,
                candidate=candidate,
                lane_affines=lane_affines,
                point_calibration_hash=config.point_calibration_hash,
            )
            post_nis_by_candidate[candidate.candidate_id] = build_post_gate_nis(
                candidate,
                queue,
                replay.reports,
            )
        all_predictions.extend(predictions)
        evaluations.append(
            evaluate_frozen_calibration_candidate(queue, predictions, truths)
            if config.schema_version == 2
            else evaluate_oof_candidate(
                queue,
                predictions,
                cache.observations,
                truths,
            )
        )
        pre_nis_by_candidate[candidate.candidate_id] = build_nis_diagnostics(
            candidate,
            queue,
            cache.observations,
            parallel_process_noise_multiplier=(
                config.parallel_process_noise_multiplier
                if candidate.kind is CandidateKind.KALMAN
                else 1.0
            ),
            kalman_motion_model=candidate_motion_model,
        )
        post_nis_by_candidate.setdefault(
            candidate.candidate_id,
            {"applicable": False, "reason": "not_applicable"},
        )

    uncertainty_calibration = (
        _build_stage_uncertainty_calibration(
            candidates,
            all_predictions,
            queue,
            truths,
            fps=config.fps,
        )
        if config.schema_version == 2
        else None
    )
    prediction_signatures = {
        candidate.candidate_id: _prediction_signature(
            row for row in all_predictions if row.candidate_id == candidate.candidate_id
        )
        for candidate in candidates
    }
    uncertainty_signatures = {
        candidate.candidate_id: _uncertainty_signature(
            row for row in all_predictions if row.candidate_id == candidate.candidate_id
        )
        for candidate in candidates
    }
    h2_control_parity = (
        _evaluate_h2_control_parity(
            h2_control_signatures,
            candidates=candidates,
            prediction_signatures=prediction_signatures,
            uncertainty_signatures=uncertainty_signatures,
            pre_nis_by_candidate=pre_nis_by_candidate,
        )
        if h2_control_signatures is not None
        else None
    )
    h2_control_parity_reasons: tuple[str, ...] = ()
    if h2_control_parity is not None:
        raw_reasons = h2_control_parity.get("admission_reasons")
        if not isinstance(raw_reasons, list):
            raise ValueError("H2 control parity admission reasons are invalid")
        h2_control_parity_reasons = tuple(str(reason) for reason in raw_reasons)
    stratified_metrics = _stratified_payload(
        config,
        queue,
        cache.observations,
        evaluations,
    )
    ledger = select_development_recommendation(
        evaluations,
        pre_nis_by_candidate,
        candidate_definitions=candidates,
        primary_candidate_id=config.primary_candidate_id,
        stratified_metrics=stratified_metrics,
        primary_precondition_reasons=h2_control_parity_reasons,
    )
    identifiability = (
        _candidate_identifiability(candidates, prediction_signatures)
        if config.schema_version == 2
        else {}
    )
    ledger.update(
        {
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "split": "dev",
            "candidate_grid_hash": canonical_hash(
                [
                    (
                        _stage_candidate_mapping(candidate)
                        if config.schema_version == 2
                        else _candidate_mapping(candidate)
                    )
                    for candidate in candidates
                ]
            ),
            "queue_measurement_ids_hash": queue.measurement_ids_hash,
            "metric_cache_hash": config.metric_cache_hash,
            "point_calibration_hash": config.point_calibration_hash,
        }
    )
    if config.schema_version == 2:
        candidate_admission = ledger.get("candidate_admission")
        if not isinstance(candidate_admission, list):
            raise ValueError("stage ledger candidate admission is invalid")
        for raw_admission in candidate_admission:
            admission = _mapping(raw_admission, "stage candidate admission")
            if not isinstance(admission, dict):
                raise ValueError("stage candidate admission must be mutable")
            admission["mae_kmh"] = admission.pop("oof_mae_kmh")
            admission["rmse_kmh"] = admission.pop("oof_rmse_kmh")
        stage_may_trigger_set03 = True
        if config.primary_candidate_id is not None:
            stage_may_trigger_set03 = ledger.get("may_trigger_set03") is True
        ledger.update(
            {
                "stage": "Set01_stage_isolated_metric_development",
                "may_trigger_set03": stage_may_trigger_set03,
                "selection_basis": (
                    "frozen_point_calibration_baseline_candidate_paired_success_fixed_denominator"
                ),
                "candidate_protocol_id": config.candidate_protocol_id,
                "candidate_identifiability": identifiability,
                "candidate_prediction_signature_hashes": prediction_signatures,
                "candidate_uncertainty_signature_hashes": uncertainty_signatures,
            }
        )
        if h2_control_parity is not None:
            ledger["h2_control_parity"] = h2_control_parity
    evaluation_by_id = {row.candidate_id: row for row in evaluations}
    source_counts = {
        candidate.candidate_id: _candidate_source_counts(
            row for row in all_predictions if row.candidate_id == candidate.candidate_id
        )
        for candidate in candidates
    }
    candidate_metrics = {
        "denominator": queue.structure_eligible_count,
        "candidates": {
            candidate_id: {
                "candidate": (
                    _stage_candidate_mapping(candidate_by_id[candidate_id])
                    if config.schema_version == 2
                    else _candidate_mapping(candidate_by_id[candidate_id])
                ),
                ("pooled_frozen_calibration" if config.schema_version == 2 else "pooled_oof"): dict(
                    evaluation.pooled_metrics
                ),
                "resubstitution_diagnostic": dict(evaluation.resubstitution_diagnostic),
                **(
                    {
                        "speed_source_counts": source_counts[candidate_id],
                        "prediction_signature_hash": prediction_signatures[candidate_id],
                        "uncertainty_signature_hash": uncertainty_signatures[candidate_id],
                        "identifiability_status": identifiability[candidate_id],
                        "uncertainty_calibration": _candidate_uncertainty_summary(
                            uncertainty_calibration,
                            candidate_id,
                        ),
                    }
                    if config.schema_version == 2
                    else {}
                ),
            }
            for candidate_id, evaluation in sorted(evaluation_by_id.items())
        },
    }
    block_metrics = {
        "candidates": {
            candidate_id: {
                **dict(evaluation.block_metrics),
                "folds": [
                    {
                        "validation_block": fold.validation_block,
                        "training_measurement_ids": list(fold.training_measurement_ids),
                        "validation_measurement_ids": list(fold.validation_measurement_ids),
                        "calibration": _calibration_mapping(fold.calibration),
                    }
                    for fold in evaluation.folds
                ],
            }
            for candidate_id, evaluation in sorted(evaluation_by_id.items())
        }
    }
    structure_queue = {
        "eligible_truth_count": queue.eligible_truth_count,
        "frozen_associated_count": queue.frozen_associated_count,
        "structure_eligible_count": queue.structure_eligible_count,
        "measurement_ids_hash": queue.measurement_ids_hash,
        "measurement_ids": [window.measurement_id for window in queue.eligible_windows],
        "fixed_conditions": dict(queue.fixed_conditions),
        "exclusion_counts": queue.exclusion_counts,
        "metric_cache_hash": config.metric_cache_hash,
        "metric_observation_projection_hash": config.metric_observation_projection_hash,
    }
    prediction_bytes = b"".join(
        _json_bytes(
            {
                **row.to_mapping(),
                "speed_uncertainty_kmh": row.speed_uncertainty_kmh,
                "uncertainty_status": row.uncertainty_status,
                "uncertainty_reason": row.uncertainty_reason,
                "speed_source_counts": dict(row.speed_source_counts),
            }
            if config.schema_version == 2
            else row.to_mapping()
        )
        for row in sorted(
            all_predictions,
            key=lambda row: (row.candidate_id, row.measurement_id),
        )
    )
    common_outputs = {
        "structure_queue.json": _json_bytes(structure_queue),
        "predictions.jsonl": prediction_bytes,
        "candidate_metrics.json": _json_bytes(candidate_metrics),
        "block_metrics.json": _json_bytes(block_metrics),
        "stratified_metrics.json": _json_bytes(stratified_metrics),
        "ledger.json": _json_bytes(ledger),
    }
    if config.schema_version == 1:
        return {
            **common_outputs,
            "nis_diagnostics.json": _json_bytes(dict(sorted(pre_nis_by_candidate.items()))),
        }
    lineage_candidates = {
        candidate.candidate_id: {
            "speed_source_policy": candidate.speed_source_policy,
            "final_speed_sources": sorted(source_counts[candidate.candidate_id]),
            "speed_source_counts": source_counts[candidate.candidate_id],
            "source_completeness_counts": _source_completeness_counts(
                row for row in all_predictions if row.candidate_id == candidate.candidate_id
            ),
            "prediction_signature_hash": prediction_signatures[candidate.candidate_id],
            "uncertainty_signature_hash": uncertainty_signatures[candidate.candidate_id],
            "identifiability_status": identifiability[candidate.candidate_id],
        }
        for candidate in candidates
    }
    outputs = {
        **common_outputs,
        "nis_pre_gate.json": _json_bytes(dict(sorted(pre_nis_by_candidate.items()))),
        "nis_post_gate.json": _json_bytes(dict(sorted(post_nis_by_candidate.items()))),
        "uncertainty_calibration.json": _json_bytes(uncertainty_calibration),
        "lineage_audit.json": _json_bytes(
            {
                "speed_lineage_schema_version": config.speed_lineage_schema_version,
                "stage_boundary_contract_hash": config.stage_boundary_contract_hash,
                "fixed_denominator": queue.structure_eligible_count,
                "candidates": lineage_candidates,
            }
        ),
    }
    if include_lineage_records:
        from ops.evidence.utfpr.metric_development.lineage_audit import (
            build_lineage_records_jsonl,
        )

        outputs["lineage_records.jsonl"] = build_lineage_records_jsonl(replay_reports_by_candidate)
    return outputs


def _publish_development_outputs(output_path: Path, payloads: Mapping[str, bytes]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.", dir=output_path.parent))
    try:
        for name, content in payloads.items():
            (temporary / name).write_bytes(content)
        rename_directory_noreplace(temporary, output_path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _artifact_lane_affines(
    artifact: Mapping[str, object],
) -> dict[str, tuple[float, float]]:
    fit = _mapping_field(artifact, "fit")
    if fit.get("mode") != LaneScaleCalibrationMode.PER_LANE_AFFINE.value:
        raise ValueError("point calibration must contain per-lane affines")
    raw = _mapping_field(fit, "lane_affines")
    result: dict[str, tuple[float, float]] = {}
    for lane_id, value in raw.items():
        affine = _mapping(value, f"lane affine {lane_id}")
        slope = _metric_float(affine, "slope")
        offset = _metric_float(affine, "offset")
        result[str(lane_id)] = (slope, offset)
    if not result:
        raise ValueError("point calibration lane affines must not be empty")
    return result


def _validate_point_calibration_source(
    artifact: Mapping[str, object],
    cache_manifest: Mapping[str, object],
) -> None:
    fit_source = _mapping_field(artifact, "fit_source")
    expected = {
        "set_id": "Set01",
        "split": "dev",
        "observation_cache_hash": cache_manifest.get("source_observation_cache_hash"),
        "lanes_sha256": cache_manifest.get("lanes_sha256"),
        "matrix_sha256": cache_manifest.get("matrix_sha256"),
    }
    if any(fit_source.get(field_name) != value for field_name, value in expected.items()):
        raise ValueError("point calibration source differs from metric cache")


def _candidate_mapping(candidate: DevelopmentCandidate) -> dict[str, object]:
    return {
        "candidate_id": candidate.candidate_id,
        "kind": candidate.kind.value,
        "q_low": candidate.q_low,
        "velocity_initialization": candidate.velocity_initialization,
        "gap_fill_source_frames": candidate.gap_fill_source_frames,
    }


def _stage_candidate_mapping(candidate: DevelopmentCandidate) -> dict[str, object]:
    return {
        **_candidate_mapping(candidate),
        "speed_source_policy": candidate.speed_source_policy,
    }


def _prediction_signature(
    predictions: Iterable[DevelopmentPrediction],
) -> str:
    return canonical_hash(
        [
            {
                "measurement_id": row.measurement_id,
                "status": row.status,
                "reason": row.reason,
                "calibrated_speed_kmh": row.calibrated_speed_kmh,
            }
            for row in sorted(predictions, key=lambda item: item.measurement_id)
        ]
    )


def _uncertainty_signature(
    predictions: Iterable[DevelopmentPrediction],
) -> str:
    return canonical_hash(
        [
            {
                "measurement_id": row.measurement_id,
                "speed_uncertainty_kmh": row.speed_uncertainty_kmh,
                "uncertainty_status": row.uncertainty_status,
                "uncertainty_reason": row.uncertainty_reason,
                "speed_source_counts": dict(sorted(row.speed_source_counts.items())),
            }
            for row in sorted(predictions, key=lambda item: item.measurement_id)
        ]
    )


def _pre_nis_scale_one_signature(payload: Mapping[str, object]) -> str:
    applicable = payload.get("applicable")
    if applicable is False:
        return canonical_hash(
            {
                "applicable": False,
                "reason": _required_text(payload, "reason"),
            }
        )
    if applicable is not True:
        raise ValueError("pre-gate NIS applicability is invalid")
    scale_one = _mapping(_mapping_field(payload, "scales").get("1"), "pre-gate NIS scale 1")
    return canonical_hash(
        {
            "applicable": True,
            "scale": "1",
            "summary": dict(scale_one),
        }
    )


def _evaluate_h2_control_parity(
    expected: Mapping[str, object],
    *,
    candidates: Iterable[DevelopmentCandidate],
    prediction_signatures: Mapping[str, str],
    uncertainty_signatures: Mapping[str, str],
    pre_nis_by_candidate: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    primary_candidate_id = _required_text(expected, "primary_candidate_id")
    if primary_candidate_id != _H3_PRIMARY_CANDIDATE_ID:
        raise ValueError("H2 parity primary candidate is not frozen")
    rows = tuple(candidates)
    expected_control_ids = {
        candidate.candidate_id
        for candidate in rows
        if candidate.candidate_id != primary_candidate_id
    }
    controls = _mapping_field(expected, "controls")
    if set(controls) != expected_control_ids or len(controls) != 18:
        raise ValueError("H2 parity controls differ from the frozen 18 candidates")

    control_mismatches: dict[str, list[str]] = {}
    for candidate_id in sorted(expected_control_ids):
        signatures = _mapping(controls[candidate_id], f"H2 control {candidate_id}")
        expected_fields = {
            "prediction_signature_hash",
            "uncertainty_signature_hash",
            "pre_gate_nis_scale1_signature_hash",
        }
        if set(signatures) != expected_fields:
            raise ValueError("H2 control signature fields differ from contract")
        actual = {
            "prediction_signature_hash": prediction_signatures.get(candidate_id),
            "uncertainty_signature_hash": uncertainty_signatures.get(candidate_id),
            "pre_gate_nis_scale1_signature_hash": _pre_nis_scale_one_signature(
                _mapping(pre_nis_by_candidate.get(candidate_id), f"pre-gate NIS {candidate_id}")
            ),
        }
        mismatched = [
            field
            for field in sorted(expected_fields)
            if actual[field] != _required_sha(signatures, field)
        ]
        if mismatched:
            control_mismatches[candidate_id] = mismatched

    reasons: list[str] = []
    mismatched_fields = {
        signature_field for fields in control_mismatches.values() for signature_field in fields
    }
    for signature_field, reason in (
        ("prediction_signature_hash", "h2_control_prediction_signature_mismatch"),
        ("uncertainty_signature_hash", "h2_control_uncertainty_signature_mismatch"),
        ("pre_gate_nis_scale1_signature_hash", "h2_control_pre_nis_signature_mismatch"),
    ):
        if signature_field in mismatched_fields:
            reasons.append(reason)
    h2_primary_signature = _required_sha(
        expected,
        "h2_primary_prediction_signature_hash",
    )
    h4_primary_signature = prediction_signatures.get(primary_candidate_id)
    if h4_primary_signature == h2_primary_signature:
        reasons.append("h2_primary_prediction_unchanged")
    elif h4_primary_signature is None:
        reasons.append("h4_primary_prediction_signature_missing")
    return {
        "passed": not reasons,
        "admission_reasons": reasons,
        "control_count": len(expected_control_ids),
        "control_mismatches": control_mismatches,
        "h2_primary_prediction_signature_hash": h2_primary_signature,
        "h4_primary_prediction_signature_hash": h4_primary_signature,
    }


def _candidate_identifiability(
    candidates: Iterable[DevelopmentCandidate],
    signatures: Mapping[str, str],
) -> dict[str, str]:
    rows = tuple(candidates)
    result: dict[str, str] = {}
    for candidate in rows:
        if candidate.kind is CandidateKind.BASELINE:
            result[candidate.candidate_id] = "reference"
            continue
        family = tuple(
            row
            for row in rows
            if row.kind is candidate.kind
            and (
                row.kind is not CandidateKind.FULL
                or row.gap_fill_source_frames == candidate.gap_fill_source_frames
            )
        )
        identifiable = len({signatures[row.candidate_id] for row in family}) > 1
        if identifiable:
            result[candidate.candidate_id] = "identifiable"
        elif candidate.kind is CandidateKind.FULL:
            result[candidate.candidate_id] = "reconstruction_dominant_non_identifiable"
        else:
            result[candidate.candidate_id] = "non_identifiable"
    return result


def _candidate_source_counts(
    predictions: Iterable[DevelopmentPrediction],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for prediction in predictions:
        for source, count in prediction.speed_source_counts.items():
            counts[source] = counts.get(source, 0) + count
    return dict(sorted(counts.items()))


def _build_stage_uncertainty_calibration(
    candidates: Iterable[DevelopmentCandidate],
    predictions: Iterable[DevelopmentPrediction],
    queue: StructureEvaluationQueue,
    truth_events: Iterable[SpeedGroundTruthEvent],
    *,
    fps: float,
) -> dict[str, object]:
    candidate_rows = tuple(candidates)
    prediction_rows = tuple(predictions)
    truth_by_id = _truth_by_queue(queue, truth_events)
    profiles = {candidate.candidate_id: candidate.kind.value for candidate in candidate_rows}
    point_success_counts = {
        candidate_id: sum(
            row.candidate_id == candidate_id and row.status == "success" for row in prediction_rows
        )
        for candidate_id in profiles
    }
    uncertainty_failure_counts = {
        candidate_id: sum(
            row.candidate_id == candidate_id
            and row.status == "success"
            and row.uncertainty_status == "failed"
            for row in prediction_rows
        )
        for candidate_id in profiles
    }
    samples: list[StageUncertaintySample] = []
    for row in prediction_rows:
        if row.status != "success":
            continue
        if row.uncertainty_status == "failed":
            continue
        if (
            row.uncertainty_status != "success"
            or row.calibrated_speed_kmh is None
            or row.speed_uncertainty_kmh is None
            or row.speed_uncertainty_kmh <= 0.0
        ):
            raise ValueError("successful stage prediction has incomplete uncertainty lineage")
        truth = truth_by_id[row.measurement_id]
        samples.append(
            StageUncertaintySample(
                candidate_id=row.candidate_id,
                profile=profiles[row.candidate_id],
                measurement_id=row.measurement_id,
                timestamp_s=measurement_midpoint_s(
                    row.frame_start,
                    row.frame_end,
                    fps=fps,
                ),
                gt_speed_kmh=truth.gt_speed_kmh,
                predicted_speed_kmh=row.calibrated_speed_kmh,
                speed_uncertainty_kmh=row.speed_uncertainty_kmh,
            )
        )
    return build_set01_stage_uncertainty_calibration(
        samples,
        candidate_profiles=profiles,
        fixed_denominator=queue.structure_eligible_count,
        point_success_counts=point_success_counts,
        uncertainty_failure_counts=uncertainty_failure_counts,
    )


def _candidate_uncertainty_summary(
    artifact: Mapping[str, object] | None,
    candidate_id: str,
) -> dict[str, object]:
    if artifact is None:
        raise ValueError("stage uncertainty calibration artifact is missing")
    candidate = _mapping(
        _mapping_field(artifact, "candidates").get(candidate_id),
        f"candidate uncertainty {candidate_id}",
    )
    block_oof = candidate.get("block_oof")
    full_fit = candidate.get("full_fit")
    return {
        "calibration_status": candidate.get("calibration_status"),
        "failure_reason": candidate.get("failure_reason"),
        "uncertainty_success_count": candidate.get("uncertainty_success_count"),
        "uncertainty_failure_count": candidate.get("uncertainty_failure_count"),
        "block_oof_metrics": (
            None
            if block_oof is None
            else dict(_mapping_field(_mapping(block_oof, "block OOF"), "metrics"))
        ),
        "full_fit_calibration": (
            None
            if full_fit is None
            else dict(
                _mapping_field(
                    _mapping(full_fit, "full uncertainty fit"),
                    "calibration",
                )
            )
        ),
        "calibration_hash": candidate.get("calibration_hash"),
    }


def _source_completeness_counts(
    predictions: Iterable[DevelopmentPrediction],
) -> dict[str, int]:
    rows = tuple(predictions)
    success = sum(row.status == "success" for row in rows)
    return {
        "fixed_denominator": len(rows),
        "successful_predictions": success,
        "rejected_predictions": sum(row.status == "rejected" for row in rows),
        "failed_predictions": sum(row.status == "failed" for row in rows),
        "predictions_with_source": sum(bool(row.speed_source_counts) for row in rows),
        "predictions_with_uncertainty": sum(row.uncertainty_status == "success" for row in rows),
        "uncertainty_failures": sum(row.uncertainty_status == "failed" for row in rows),
        "selected_source_frames": sum(sum(row.speed_source_counts.values()) for row in rows),
    }


def _verify_local_asset_receipt(config: Set01MetricDevelopmentConfig) -> str:
    receipt_path = config.local_asset_receipt_path
    expected_asset_set_hash = config.local_asset_set_hash
    if receipt_path is None or expected_asset_set_hash is None:
        raise ValueError("stage-isolated run requires a local asset receipt")
    try:
        source = receipt_path.read_bytes()
        payload = _mapping(json.loads(source), "local asset receipt")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("local asset receipt cannot be read") from exc
    receipt_sha256 = _required_sha(payload, "receipt_sha256")
    unsigned = {key: value for key, value in payload.items() if key != "receipt_sha256"}
    if canonical_hash(unsigned) != receipt_sha256:
        raise ValueError("local asset receipt self-hash mismatch")
    entries = payload.get("entries")
    if not isinstance(entries, list) or payload.get("actual_file_count") != len(entries):
        raise ValueError("local asset receipt file count mismatch")
    schema_version = payload.get("schema_version")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ValueError("local asset receipt schema version is invalid")
    normalized_entries: list[dict[str, object]] = []
    parsed_entries: list[tuple[Path, int, str]] = []
    relative_paths: set[str] = set()
    total_bytes = 0
    require_set01_only = config.primary_candidate_id is not None
    for raw_entry in entries:
        entry = _mapping(raw_entry, "local asset receipt entry")
        relative = _required_text(entry, "relative_path")
        if _contains_forbidden_set_reference(relative):
            raise ValueError("local asset receipt references a forbidden UTFPR test set")
        if relative in relative_paths:
            raise ValueError("local asset receipt contains a duplicate relative path")
        relative_paths.add(relative)
        relative_path = Path(relative)
        path_parts = tuple(part.casefold() for part in relative_path.parts)
        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
            or not any("set01" in part or "set03" in part for part in path_parts)
        ):
            raise ValueError("local asset receipt entry is outside Set01/Set03")
        if require_set01_only and (
            not any("set01" in part for part in path_parts)
            or any("set03" in part for part in path_parts)
        ):
            raise ValueError("algorithm treatment requires a Set01-only local asset receipt")
        expected_size = entry.get("size_bytes")
        if (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or expected_size < 0
        ):
            raise ValueError("local asset receipt entry size mismatch")
        expected_sha256 = _required_sha(entry, "sha256")
        normalized_entries.append(
            {
                "relative_path": relative,
                "sha256": expected_sha256,
                "size_bytes": expected_size,
            }
        )
        parsed_entries.append((relative_path, expected_size, expected_sha256))
        total_bytes += expected_size
    if payload.get("actual_total_bytes") != total_bytes:
        raise ValueError("local asset receipt total byte count mismatch")
    asset_set_payload = {
        "actual_file_count": len(entries),
        "actual_total_bytes": total_bytes,
        "entries": sorted(normalized_entries, key=lambda row: str(row["relative_path"])),
        "schema_version": schema_version,
    }
    if canonical_hash(asset_set_payload) != expected_asset_set_hash:
        raise ValueError("local asset receipt asset-set hash mismatch")
    for relative_path, expected_size, expected_sha256 in parsed_entries:
        asset_path = config.repo_root / relative_path
        if asset_path.is_symlink() or not asset_path.is_file():
            raise ValueError("local asset receipt entry must be a regular file")
        if asset_path.stat().st_size != expected_size:
            raise ValueError("local asset receipt entry size mismatch")
        if sha256_file(asset_path) != expected_sha256:
            raise ValueError("local asset receipt entry SHA256 mismatch")
    return receipt_sha256


def _stratified_payload(
    config: Set01MetricDevelopmentConfig,
    queue: StructureEvaluationQueue,
    observations: tuple[MetricObservationV2, ...],
    evaluations: Iterable[CandidateOOFEvaluation],
) -> dict[str, object]:
    first_frame_by_tracker: dict[int, int] = {}
    for row in observations:
        first_frame_by_tracker[row.tracker_id] = min(
            first_frame_by_tracker.get(row.tracker_id, row.frame_index),
            row.frame_index,
        )
    strata: dict[str, dict[str, str]] = {}
    for window in queue.eligible_windows:
        rows = _rows_for_window(observations, window)
        lane_id, lane_reason = _observation_lane(rows)
        distance = statistics.median(row.world_point_m[1] for row in rows)
        track_age = window.frame_start - first_frame_by_tracker[window.tracker_id]
        strata[window.measurement_id] = {
            "lane_id": lane_id if lane_id is not None else str(lane_reason),
            "distance": _band(
                float(distance),
                config.distance_thresholds_m,
                ("low_y", "mid_y", "high_y"),
            ),
            "track_age": _band(
                float(track_age),
                config.track_age_thresholds_source_frames,
                ("young", "middle", "mature"),
            ),
        }
    candidates: dict[str, object] = {}
    for evaluation in evaluations:
        by_id = {row.measurement_id: row for row in evaluation.oof_predictions}
        dimensions: dict[str, object] = {}
        for dimension in ("lane_id", "distance", "track_age"):
            labels = sorted({row[dimension] for row in strata.values()})
            groups = {
                label: _measurement_metrics(
                    tuple(
                        by_id[measurement_id]
                        for measurement_id, values in strata.items()
                        if values[dimension] == label
                    ),
                    sum(values[dimension] == label for values in strata.values()),
                )
                for label in labels
            }
            if (
                sum(
                    int(_metric_float(_mapping(value, label), "denominator"))
                    for label, value in groups.items()
                )
                != queue.structure_eligible_count
            ):
                raise ValueError(f"{dimension} strata do not preserve the fixed denominator")
            dimensions[dimension] = groups
        candidates[evaluation.candidate_id] = dimensions
    return {
        "denominator": queue.structure_eligible_count,
        "distance_thresholds_m": list(config.distance_thresholds_m),
        "track_age_thresholds_source_frames": list(config.track_age_thresholds_source_frames),
        "candidates": dict(sorted(candidates.items())),
    }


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


def _window_fields(candidate_id: str, window: FrozenAssociationWindow) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "dataset_id": window.dataset_id,
        "clip": window.clip,
        "camera_id": window.camera_id,
        "measurement_id": window.measurement_id,
        "frame_start": window.frame_start,
        "frame_end": window.frame_end,
        "tracker_id": window.tracker_id,
    }


def _observation_rows(
    observations: Iterable[MetricObservationV2],
) -> tuple[MetricObservationV2, ...]:
    rows = tuple(observations)
    if any(not isinstance(row, MetricObservationV2) for row in rows):
        raise TypeError("observations must contain MetricObservationV2 rows")
    return rows


def _rows_for_window(
    rows: tuple[MetricObservationV2, ...],
    window: FrozenAssociationWindow,
) -> tuple[MetricObservationV2, ...]:
    return tuple(
        row
        for row in rows
        if row.tracker_id == window.tracker_id
        and row.component_id == window.component_id
        and window.frame_start <= row.frame_index <= window.frame_end
    )


def _fit_oof_affine(
    predictions: tuple[DevelopmentPrediction, ...],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
    lanes_by_id: Mapping[str, str],
) -> LaneSpeedCalibration:
    samples = tuple(
        LaneScaleCalibrationSample(
            measurement_id=row.measurement_id,
            lane_id=lanes_by_id[row.measurement_id],
            predicted_speed_kmh=row.raw_speed_kmh,
            gt_speed_kmh=truth_by_id[row.measurement_id].gt_speed_kmh,
        )
        for row in predictions
        if row.raw_speed_kmh is not None and row.raw_speed_kmh > 0.0
    )
    if not samples:
        raise ValueError("OOF calibration has no positive training predictions")
    return fit_lane_speed_calibration(
        samples,
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
        shrinkage_strength=0.0,
        required_lane_ids=sorted(set(lanes_by_id.values())),
    )


def _truth_by_queue(
    queue: StructureEvaluationQueue,
    truth_events: Iterable[SpeedGroundTruthEvent],
) -> dict[str, SpeedGroundTruthEvent]:
    truths = tuple(truth_events)
    all_truth_by_id = {truth.measurement_id: truth for truth in truths}
    if len(all_truth_by_id) != len(truths):
        raise ValueError("duplicate OOF truth measurement_id")
    window_by_id = {window.measurement_id: window for window in queue.eligible_windows}
    if set(window_by_id) - set(all_truth_by_id):
        raise ValueError("missing fixed-queue truth")
    truth_by_id = {
        measurement_id: all_truth_by_id[measurement_id] for measurement_id in window_by_id
    }
    for measurement_id, window in window_by_id.items():
        truth = truth_by_id[measurement_id]
        if (
            truth.dataset_id,
            truth.clip,
            truth.camera_id,
            truth.frame_start,
            truth.frame_end,
        ) != (
            window.dataset_id,
            window.clip,
            window.camera_id,
            window.frame_start,
            window.frame_end,
        ):
            raise ValueError("OOF truth physical-window identity differs from queue")
    return truth_by_id


def _frozen_calibration_measurement(
    prediction: DevelopmentPrediction,
    truth: SpeedGroundTruthEvent,
) -> OOFMeasurement:
    block = assign_set01_block(measurement_midpoint_s(prediction.frame_start, prediction.frame_end))
    if prediction.status != "success" or prediction.calibrated_speed_kmh is None:
        return OOFMeasurement(
            measurement_id=prediction.measurement_id,
            validation_block=block,
            status=prediction.status,
            reason=prediction.reason,
            lane_id=prediction.lane_id,
            raw_speed_kmh=None,
            predicted_speed_kmh=None,
            gt_speed_kmh=truth.gt_speed_kmh,
            signed_error_kmh=None,
        )
    return OOFMeasurement(
        measurement_id=prediction.measurement_id,
        validation_block=block,
        status="success",
        reason=None,
        lane_id=prediction.lane_id,
        raw_speed_kmh=prediction.raw_speed_kmh,
        predicted_speed_kmh=prediction.calibrated_speed_kmh,
        gt_speed_kmh=truth.gt_speed_kmh,
        signed_error_kmh=prediction.calibrated_speed_kmh - truth.gt_speed_kmh,
    )


def _oof_measurement(
    prediction: DevelopmentPrediction,
    truth: SpeedGroundTruthEvent,
    calibration: LaneSpeedCalibration,
) -> OOFMeasurement:
    block = assign_set01_block(measurement_midpoint_s(prediction.frame_start, prediction.frame_end))
    if prediction.status != "success" or prediction.raw_speed_kmh is None:
        return OOFMeasurement(
            measurement_id=prediction.measurement_id,
            validation_block=block,
            status=prediction.status,
            reason=prediction.reason,
            lane_id=prediction.lane_id,
            raw_speed_kmh=None,
            predicted_speed_kmh=None,
            gt_speed_kmh=truth.gt_speed_kmh,
            signed_error_kmh=None,
        )
    if prediction.raw_speed_kmh <= 0.0:
        return OOFMeasurement(
            measurement_id=prediction.measurement_id,
            validation_block=block,
            status="failed",
            reason="non_positive_raw_speed",
            lane_id=prediction.lane_id,
            raw_speed_kmh=prediction.raw_speed_kmh,
            predicted_speed_kmh=None,
            gt_speed_kmh=truth.gt_speed_kmh,
            signed_error_kmh=None,
        )
    calibrated = calibration.apply(prediction.raw_speed_kmh, prediction.lane_id)
    if calibrated < 0.0:
        return OOFMeasurement(
            measurement_id=prediction.measurement_id,
            validation_block=block,
            status="failed",
            reason="negative_oof_calibrated_speed",
            lane_id=prediction.lane_id,
            raw_speed_kmh=prediction.raw_speed_kmh,
            predicted_speed_kmh=None,
            gt_speed_kmh=truth.gt_speed_kmh,
            signed_error_kmh=None,
        )
    return OOFMeasurement(
        measurement_id=prediction.measurement_id,
        validation_block=block,
        status="success",
        reason=None,
        lane_id=prediction.lane_id,
        raw_speed_kmh=prediction.raw_speed_kmh,
        predicted_speed_kmh=calibrated,
        gt_speed_kmh=truth.gt_speed_kmh,
        signed_error_kmh=calibrated - truth.gt_speed_kmh,
    )


def _measurement_metrics(
    rows: Iterable[OOFMeasurement],
    denominator: int,
) -> dict[str, object]:
    measurements = tuple(rows)
    errors = tuple(row.signed_error_kmh for row in measurements if row.signed_error_kmh is not None)
    absolute = tuple(abs(value) for value in errors)
    rejected = sum(row.status == "rejected" for row in measurements)
    failed = sum(row.status == "failed" for row in measurements)
    metrics: dict[str, object] = {
        "denominator": denominator,
        "n": len(errors),
        "success_count": len(errors),
        "rejected_count": rejected,
        "failed_count": failed,
        "coverage": len(errors) / denominator if denominator else 0.0,
        "rejection_rate": rejected / denominator if denominator else 0.0,
        "failure_rate": failed / denominator if denominator else 0.0,
        "mae_kmh": statistics.fmean(absolute) if absolute else None,
        "rmse_kmh": (
            math.sqrt(statistics.fmean(value * value for value in errors)) if errors else None
        ),
        "median_ae_kmh": statistics.median(absolute) if absolute else None,
        "p95_ae_kmh": _percentile(absolute, 0.95) if absolute else None,
        "bias_kmh": statistics.fmean(errors) if errors else None,
    }
    return metrics


def _evaluation_measurements_by_id(
    evaluation: CandidateOOFEvaluation,
) -> dict[str, OOFMeasurement]:
    rows = tuple(evaluation.oof_predictions)
    if not rows:
        raise ValueError("candidate evaluation has no fixed-cohort measurements")
    by_id = {row.measurement_id: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("candidate evaluation contains duplicate measurements")
    return by_id


def _paired_error_metrics(
    baseline: Mapping[str, OOFMeasurement],
    candidate: Mapping[str, OOFMeasurement],
    *,
    block_id: str | None = None,
) -> dict[str, object]:
    if set(candidate) != set(baseline):
        raise ValueError("candidate evaluation differs from the fixed measurement cohort")
    measurement_ids: list[str] = []
    baseline_errors: list[float] = []
    candidate_errors: list[float] = []
    for measurement_id in sorted(baseline):
        baseline_row = baseline[measurement_id]
        candidate_row = candidate[measurement_id]
        if candidate_row.validation_block != baseline_row.validation_block:
            raise ValueError("candidate evaluation changes a measurement block")
        if block_id is not None and baseline_row.validation_block != block_id:
            continue
        if baseline_row.signed_error_kmh is None or candidate_row.signed_error_kmh is None:
            continue
        measurement_ids.append(measurement_id)
        baseline_errors.append(float(baseline_row.signed_error_kmh))
        candidate_errors.append(float(candidate_row.signed_error_kmh))

    def summarize(errors: list[float]) -> tuple[float | None, float | None]:
        if not errors:
            return None, None
        return (
            statistics.fmean(abs(error) for error in errors),
            math.sqrt(statistics.fmean(error * error for error in errors)),
        )

    baseline_mae, baseline_rmse = summarize(baseline_errors)
    candidate_mae, candidate_rmse = summarize(candidate_errors)
    return {
        "n": len(measurement_ids),
        "measurement_ids_hash": canonical_hash(measurement_ids),
        "baseline_mae_kmh": baseline_mae,
        "baseline_rmse_kmh": baseline_rmse,
        "candidate_mae_kmh": candidate_mae,
        "candidate_rmse_kmh": candidate_rmse,
    }


def _block_macro(folds: Iterable[OOFFoldResult]) -> dict[str, float]:
    return _metric_mapping_macro(row.metrics for row in folds)


def _metric_mapping_macro(
    metrics: Iterable[Mapping[str, object]],
) -> dict[str, float]:
    rows = tuple(metrics)
    keys = ("mae_kmh", "rmse_kmh", "median_ae_kmh", "p95_ae_kmh", "bias_kmh", "coverage")
    result: dict[str, float] = {}
    for key in keys:
        values = [_metric_float(row, key) for row in rows if row.get(key) is not None]
        if values:
            result[key] = statistics.fmean(values)
    return result


def _calibration_mapping(calibration: LaneSpeedCalibration) -> dict[str, object]:
    return {
        "mode": calibration.mode.value,
        "global_scale": calibration.global_scale,
        "lane_scales": dict(calibration.lane_scales),
        "lane_sample_counts": dict(calibration.lane_sample_counts),
        "sample_count": calibration.sample_count,
        "shrinkage_strength": calibration.shrinkage_strength,
        "lane_affines": {
            lane_id: {"slope": affine[0], "offset": affine[1]}
            for lane_id, affine in calibration.lane_affines
        },
        "lane_affine_fallbacks": dict(calibration.lane_affine_fallbacks),
    }


def _nis_admission_reasons(
    diagnostic: Mapping[str, object] | None,
    *,
    expected_sample_count: int | None = None,
) -> list[str]:
    if diagnostic is None or diagnostic.get("applicable") is not True:
        return ["nis_scale1_missing"]
    scales = _mapping_field(diagnostic, "scales")
    scale_one = _mapping(scales.get("1"), "NIS scale 1")
    mean = _optional_metric_float(scale_one, "mean")
    p95 = _optional_metric_float(scale_one, "p95")
    tail = _optional_metric_float(scale_one, "above_9_21_ratio")
    reasons: list[str] = []
    sample_count = scale_one.get("sample_count")
    if expected_sample_count is not None and (
        isinstance(sample_count, bool) or sample_count != expected_sample_count
    ):
        reasons.append(f"nis_sample_count_not_{expected_sample_count}")
    invalid_count = scale_one.get("invalid_count")
    if isinstance(invalid_count, bool) or not isinstance(invalid_count, int) or invalid_count < 0:
        reasons.append("nis_invalid_count_missing")
    elif invalid_count > 0:
        reasons.append("nis_invalid_observation")
    if mean is None or not 1.0 <= mean <= 3.0:
        reasons.append("nis_mean_outside_1_3")
    if p95 is None or p95 > 5.99:
        reasons.append("nis_p95_above_5_99")
    if tail is None or tail > 0.01:
        reasons.append("nis_tail_above_1_percent")
    return reasons


def _nis_summary_mapping(summary: NISObservationSummary) -> dict[str, object]:
    return {
        "sample_count": summary.sample_count,
        "mean": summary.mean,
        "p95": summary.p95,
        "above_9_21_ratio": summary.above_9_21_ratio,
    }


def _mapping_field(payload: Mapping[str, object], field_name: str) -> Mapping[str, object]:
    return _mapping(payload.get(field_name), field_name)


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _metric_float(payload: Mapping[str, object], field_name: str) -> float:
    value = _optional_metric_float(payload, field_name)
    if value is None:
        raise ValueError(f"metric {field_name} must be finite")
    return value


def _metric_count(payload: Mapping[str, object], field_name: str) -> int:
    value = payload.get(field_name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"metric {field_name} must be a non-negative integer")
    return value


def _optional_metric_float(payload: Mapping[str, object], field_name: str) -> float | None:
    value = payload.get(field_name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _repo_path(repo_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (repo_root / path).resolve()


def _contains_forbidden_set_reference(value: str) -> bool:
    folded = value.casefold()
    return any(set_id in folded for set_id in ("set02", "set04", "set05"))


def _required_text(payload: Mapping[str, object], field_name: str) -> str:
    value = payload.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text")
    return value.strip()


def _required_sha(payload: Mapping[str, object], field_name: str) -> str:
    value = _required_text(payload, field_name)
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{field_name} must be a lowercase SHA256")
    return value


def _required_count(payload: Mapping[str, object], field_name: str) -> int:
    value = payload.get(field_name)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _required_positive_float(payload: Mapping[str, object], field_name: str) -> float:
    value = payload.get(field_name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{field_name} must be a positive finite number")
    return result


def _two_thresholds(
    payload: Mapping[str, object],
    field_name: str,
) -> tuple[float, float]:
    value = payload.get(field_name)
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{field_name} must contain two thresholds")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise ValueError(f"{field_name} thresholds must be numeric")
    thresholds = (float(value[0]), float(value[1]))
    if not all(math.isfinite(item) for item in thresholds) or thresholds[0] > thresholds[1]:
        raise ValueError(f"{field_name} thresholds must be finite and ordered")
    return thresholds


def _json_bytes(payload: object) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _observation_lane(
    rows: tuple[MetricObservationV2, ...],
) -> tuple[str | None, str | None]:
    lanes = {row.lane_id for row in rows}
    if not lanes or lanes == {None}:
        return None, "unknown_lane"
    if None in lanes or len(lanes) != 1:
        return None, "mixed_lane"
    lane_id = next(iter(lanes))
    assert lane_id is not None
    return lane_id, None


def _frozen_lane(
    rows: tuple[MetricObservationV2, ...],
    lane_affines: Mapping[str, tuple[float, float]],
) -> tuple[str | None, str | None]:
    lane_id, reason = _observation_lane(rows)
    if reason is not None:
        return lane_id, reason
    assert lane_id is not None
    if lane_id not in lane_affines:
        return lane_id, "unfrozen_lane"
    return lane_id, None


def _apply_lane_affine(
    raw_speed_kmh: float,
    lane_id: str,
    lane_affines: Mapping[str, tuple[float, float]],
) -> float:
    slope, offset = lane_affines[lane_id]
    return _finite_non_negative(
        float(slope) * raw_speed_kmh + float(offset),
        "calibrated_speed_kmh",
    )


def _finite_non_negative(value: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return result


def _optional_finite_non_negative(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0.0 else None


def _stage_track_source(
    track: Mapping[str, object],
    candidate: DevelopmentCandidate,
    raw_speed_kmh: float,
    *,
    lane_id: str,
    lane_affines: Mapping[str, tuple[float, float]],
) -> str:
    required = {
        "raw_position_speed_kmh",
        "filtered_velocity_speed_kmh",
        "reconstructed_position_speed_kmh",
        "final_speed_kmh",
        "metric_speed_source",
        "speed_window_frame_start",
        "speed_window_frame_end",
        "speed_window_duration_s",
        "metric_lineage_valid",
        "metric_lineage_rejection_reason",
        "speed_kmh",
    }
    if not required <= set(track):
        raise ValueError("stage track is missing speed lineage fields")
    if (
        track.get("metric_lineage_valid") is not True
        or track.get("metric_lineage_rejection_reason") is not None
    ):
        raise ValueError("stage track declares invalid speed lineage")
    source = track.get("metric_speed_source")
    allowed_sources = {
        "raw_position": {"raw_position"},
        "filtered_velocity": {"filtered_velocity"},
        "reconstructed_position": (
            {"reconstructed_position", "reconstructed_gap_fill"}
            if candidate.gap_fill_source_frames == 3
            else {"reconstructed_position"}
        ),
    }
    allowed = allowed_sources.get(candidate.speed_source_policy or "")
    if not isinstance(source, str) or allowed is None or source not in allowed:
        raise ValueError("stage track speed source differs from candidate policy")
    selected_field = {
        "raw_position": "raw_position_speed_kmh",
        "filtered_velocity": "filtered_velocity_speed_kmh",
        "reconstructed_position": "reconstructed_position_speed_kmh",
        "reconstructed_gap_fill": "reconstructed_position_speed_kmh",
    }[source]
    selected = _optional_finite_non_negative(track.get(selected_field))
    final_speed = _optional_finite_non_negative(track.get("final_speed_kmh"))
    compatibility_speed = _optional_finite_non_negative(track.get("speed_kmh"))
    expected_final_speed = _apply_lane_affine(raw_speed_kmh, lane_id, lane_affines)
    if (
        selected is None
        or final_speed is None
        or compatibility_speed is None
        or not math.isclose(selected, raw_speed_kmh, rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(final_speed, expected_final_speed, rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(compatibility_speed, final_speed, rel_tol=0.0, abs_tol=1e-9)
    ):
        raise ValueError("stage track selected speed differs from replay raw speed")
    start = track.get("speed_window_frame_start")
    end = track.get("speed_window_frame_end")
    duration = track.get("speed_window_duration_s")
    if (
        isinstance(start, bool)
        or not isinstance(start, int)
        or isinstance(end, bool)
        or not isinstance(end, int)
        or end <= start
        or isinstance(duration, bool)
        or not isinstance(duration, int | float)
        or not math.isfinite(float(duration))
        or float(duration) <= 0.0
    ):
        raise ValueError("stage track has an invalid speed support window")
    return source


def _percentile(values: tuple[float, ...], quantile: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight
