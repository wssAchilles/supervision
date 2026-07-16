from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import statistics
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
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
from ops.evidence.utfpr.metric_nis import (
    NISObservationSummary,
    summarize_post_gate_nis,
    summarize_pre_gate_nis,
)
from ops.evidence.utfpr.metric_observation_cache import load_metric_observation_cache
from ops.evidence.utfpr.metric_replay import (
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
    local_asset_receipt_path: Path | None = None
    local_asset_receipt_sha256: str | None = None
    candidate_protocol_id: str | None = None
    speed_lineage_schema_version: int | None = None
    stage_boundary_contract_hash: str | None = None
    uncertainty_model_id: str | None = None
    uncertainty_formula_hash: str | None = None
    uncertainty_calibration_split: str | None = None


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
    speed_source_counts: Mapping[str, int] = field(default_factory=dict)

    VALID_STATUSES: ClassVar[frozenset[str]] = frozenset({"success", "rejected", "failed"})

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError("prediction status is invalid")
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
        source_counts: dict[str, int] = {}
        mixed_connected_lane = False
        invalid_lineage = False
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
                    continue
                if track.get("point_calibration_hash") != point_calibration_hash:
                    raise ValueError("profile report point calibration hash mismatch")
                raw = _optional_finite_non_negative(track.get("uncalibrated_speed_kmh"))
                if raw is not None:
                    if candidate.speed_source_policy is not None:
                        try:
                            source = _stage_track_source(track, candidate, raw)
                        except ValueError:
                            invalid_lineage = True
                            break
                        source_counts[source] = source_counts.get(source, 0) + 1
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
        predictions.append(
            DevelopmentPrediction.success(
                candidate_id=candidate.candidate_id,
                window=window,
                lane_id=lane_id,
                raw_speed_kmh=raw_speed,
                calibrated_speed_kmh=_apply_lane_affine(raw_speed, lane_id, lane_affines),
                point_calibration_hash=point_calibration_hash,
                sample_count=len(frame_values),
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
        )
        scales[f"{scale:g}"] = {
            "sample_count": summary.sample_count,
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
    if candidate.kind not in {CandidateKind.KALMAN, CandidateKind.FULL}:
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
            target = rejected if track.get("rejection_reason") == "mahalanobis_gate" else admitted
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
    if not set(by_id) <= set(definitions):
        raise ValueError("development evaluation contains an unknown candidate")
    baseline = by_id[CandidateKind.BASELINE.value]
    baseline_mae = _metric_float(baseline.pooled_metrics, "mae_kmh")
    baseline_rmse = _metric_float(baseline.pooled_metrics, "rmse_kmh")
    baseline_coverage = _metric_float(baseline.pooled_metrics, "coverage")
    baseline_blocks = _mapping_field(baseline.block_metrics, "blocks")

    admissions: list[dict[str, object]] = []
    admitted: list[CandidateOOFEvaluation] = []
    for evaluation in sorted(rows, key=lambda row: row.candidate_id):
        candidate = definitions[evaluation.candidate_id]
        reasons: list[str] = []
        if candidate.kind is CandidateKind.BASELINE:
            admitted_flag = True
        elif candidate.is_interval:
            reasons.append("outside_preregistered_search_space")
            admitted_flag = False
        else:
            mae = _metric_float(evaluation.pooled_metrics, "mae_kmh")
            rmse = _metric_float(evaluation.pooled_metrics, "rmse_kmh")
            coverage = _metric_float(evaluation.pooled_metrics, "coverage")
            if mae >= baseline_mae:
                reasons.append("oof_mae_not_better")
            if rmse >= baseline_rmse:
                reasons.append("oof_rmse_not_better")
            if coverage < baseline_coverage:
                reasons.append("coverage_below_baseline")
            candidate_blocks = _mapping_field(evaluation.block_metrics, "blocks")
            for block_id, baseline_raw in baseline_blocks.items():
                baseline_block = _mapping(baseline_raw, f"baseline block {block_id}")
                candidate_block = _mapping(
                    candidate_blocks.get(block_id),
                    f"candidate block {block_id}",
                )
                if _metric_float(candidate_block, "mae_kmh") > _metric_float(
                    baseline_block, "mae_kmh"
                ) or _metric_float(candidate_block, "rmse_kmh") > _metric_float(
                    baseline_block, "rmse_kmh"
                ):
                    reasons.append(f"block_{block_id}_degraded")
            if candidate.kind in {
                CandidateKind.KALMAN,
                CandidateKind.ADAPTIVE_FUSION,
                CandidateKind.FULL,
            }:
                reasons.extend(_nis_admission_reasons(nis_diagnostics.get(candidate.candidate_id)))
            admitted_flag = not reasons
            if admitted_flag:
                admitted.append(evaluation)
        admissions.append(
            {
                "candidate_id": candidate.candidate_id,
                "admitted": admitted_flag,
                "reasons": reasons,
                "oof_mae_kmh": _metric_float(evaluation.pooled_metrics, "mae_kmh"),
                "oof_rmse_kmh": _metric_float(evaluation.pooled_metrics, "rmse_kmh"),
                "coverage": _metric_float(evaluation.pooled_metrics, "coverage"),
            }
        )
    recommendation = min(
        admitted,
        key=lambda row: (
            _metric_float(row.pooled_metrics, "mae_kmh"),
            _metric_float(row.pooled_metrics, "rmse_kmh"),
            row.candidate_id,
        ),
        default=baseline,
    )
    return {
        "stage": "Set01_post_freeze_metric_development",
        "may_trigger_set03": False,
        "existing_formal_selection": CandidateKind.BASELINE.value,
        "development_recommendation": recommendation.candidate_id,
        "selection_basis": "candidate_specific_purged_oof_only",
        "candidate_admission": admissions,
    }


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
        "lineage_audit.json",
        "ledger.json",
    }
)

_STAGE_BOUNDARY_CONTRACT_HASH = "bd3255795e48487bc64bbeba23879789c94fff26a56f383afb15f192e1e96722"
_UNCERTAINTY_MODEL_ID = "offline_covariance_delta_method_v1"
_UNCERTAINTY_FORMULA_HASH = "ef90c0c745245fe3cf5af0b5fb63f4e35e4ae1d419b60d35f3ba2d0744c95b70"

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


def run_set01_metric_development(config_path: Path, repo_root: Path) -> Path:
    config = _load_development_config(config_path, repo_root)
    if config.output_path.exists() or config.output_path.is_symlink():
        raise FileExistsError(config.output_path)
    payloads = _build_development_outputs(config)
    expected_outputs = (
        _STAGE_ISOLATED_OUTPUT_FILES if config.schema_version == 2 else _DEVELOPMENT_OUTPUT_FILES_V1
    )
    if set(payloads) != expected_outputs:
        raise ValueError("metric development output files differ from contract")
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
        "stage": "post_freeze_metric_development",
        "may_trigger_set03": False,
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
                "local_asset_receipt_sha256": config.local_asset_receipt_sha256,
                "observation_cache_hash": config.metric_cache_hash,
                "structure_measurement_ids_hash": config.measurement_ids_hash,
                "calibration_hash": config.point_calibration_hash,
            }
        )
    _publish_development_outputs(
        config.output_path,
        {**payloads, "manifest.json": _json_bytes(manifest)},
    )
    return config.output_path


def _load_development_config(
    config_path: Path,
    repo_root: Path,
) -> Set01MetricDevelopmentConfig:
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
                "local_asset_receipt_sha256",
            }
        )
    if set(inputs) != input_fields:
        raise ValueError("metric development input fields differ from contract")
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
    path_names = [
        "bundle_manifest_path",
        "truth_events_path",
        "associations_path",
        "metric_cache_path",
        "point_calibration_path",
    ]
    if schema_version == 2:
        path_names.append("local_asset_receipt_path")
    raw_paths = {name: _required_text(inputs, name) for name in path_names}
    for name, value in raw_paths.items():
        if _contains_forbidden_set_reference(value):
            raise ValueError(f"{name} references a forbidden UTFPR test set")
    paths = {name: _repo_path(repo_root, value) for name, value in raw_paths.items()}
    for name in path_names:
        if not any("set01" in part.casefold() for part in paths[name].parts):
            raise ValueError(f"{name} must be bound to Set01")
    candidate_protocol: Mapping[str, object] = {}
    if schema_version == 2:
        candidate_protocol = _mapping_field(payload, "candidate_protocol")
        if set(candidate_protocol) != {
            "id",
            "speed_lineage_schema_version",
            "stage_boundary_contract_hash",
            "uncertainty_model_id",
            "uncertainty_formula_hash",
            "uncertainty_calibration_split",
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
        fps=_required_positive_float(protocol, "fps"),
        distance_thresholds_m=_two_thresholds(protocol, "distance_thresholds_m"),
        track_age_thresholds_source_frames=_two_thresholds(
            protocol,
            "track_age_thresholds_source_frames",
        ),
        output_path=_repo_path(repo_root, _required_text(payload, "output_path")),
        local_asset_receipt_path=paths.get("local_asset_receipt_path"),
        local_asset_receipt_sha256=(
            _required_sha(inputs, "local_asset_receipt_sha256") if schema_version == 2 else None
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
    )


def _build_development_outputs(
    config: Set01MetricDevelopmentConfig,
) -> dict[str, bytes]:
    if config.schema_version == 2:
        _verify_local_asset_receipt(config)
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
    candidate_by_id = {candidate.candidate_id: candidate for candidate in candidates}
    for candidate in candidates:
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
                tuning=candidate.replay_tuning(),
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
        )
        post_nis_by_candidate.setdefault(
            candidate.candidate_id,
            {"applicable": False, "reason": "not_applicable"},
        )

    ledger = select_development_recommendation(
        evaluations,
        pre_nis_by_candidate,
        candidate_definitions=candidates,
    )
    prediction_signatures = {
        candidate.candidate_id: _prediction_signature(
            row for row in all_predictions if row.candidate_id == candidate.candidate_id
        )
        for candidate in candidates
    }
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
        ledger.update(
            {
                "stage": "Set01_stage_isolated_metric_development",
                "may_trigger_set03": True,
                "candidate_protocol_id": config.candidate_protocol_id,
                "candidate_identifiability": identifiability,
                "candidate_prediction_signature_hashes": prediction_signatures,
            }
        )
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
                "pooled_oof": dict(evaluation.pooled_metrics),
                "resubstitution_diagnostic": dict(evaluation.resubstitution_diagnostic),
                **(
                    {
                        "speed_source_counts": source_counts[candidate_id],
                        "prediction_signature_hash": prediction_signatures[candidate_id],
                        "identifiability_status": identifiability[candidate_id],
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
            {**row.to_mapping(), "speed_source_counts": dict(row.speed_source_counts)}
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
        "stratified_metrics.json": _json_bytes(
            _stratified_payload(config, queue, cache.observations, evaluations)
        ),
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
            "identifiability_status": identifiability[candidate.candidate_id],
        }
        for candidate in candidates
    }
    return {
        **common_outputs,
        "nis_pre_gate.json": _json_bytes(dict(sorted(pre_nis_by_candidate.items()))),
        "nis_post_gate.json": _json_bytes(dict(sorted(post_nis_by_candidate.items()))),
        "lineage_audit.json": _json_bytes(
            {
                "speed_lineage_schema_version": config.speed_lineage_schema_version,
                "stage_boundary_contract_hash": config.stage_boundary_contract_hash,
                "fixed_denominator": queue.structure_eligible_count,
                "candidates": lineage_candidates,
            }
        ),
    }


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
                "raw_speed_kmh": row.raw_speed_kmh,
                "calibrated_speed_kmh": row.calibrated_speed_kmh,
                "speed_source_counts": dict(sorted(row.speed_source_counts.items())),
            }
            for row in sorted(predictions, key=lambda item: item.measurement_id)
        ]
    )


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
        "selected_source_frames": sum(sum(row.speed_source_counts.values()) for row in rows),
    }


def _verify_local_asset_receipt(config: Set01MetricDevelopmentConfig) -> None:
    receipt_path = config.local_asset_receipt_path
    expected_hash = config.local_asset_receipt_sha256
    if receipt_path is None or expected_hash is None:
        raise ValueError("stage-isolated run requires a local asset receipt")
    try:
        source = receipt_path.read_bytes()
        payload = _mapping(json.loads(source), "local asset receipt")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("local asset receipt cannot be read") from exc
    if payload.get("receipt_sha256") != expected_hash:
        raise ValueError("local asset receipt declared hash mismatch")
    unsigned = {key: value for key, value in payload.items() if key != "receipt_sha256"}
    if canonical_hash(unsigned) != expected_hash:
        raise ValueError("local asset receipt self-hash mismatch")
    entries = payload.get("entries")
    if not isinstance(entries, list) or payload.get("actual_file_count") != len(entries):
        raise ValueError("local asset receipt file count mismatch")
    total_bytes = 0
    for raw_entry in entries:
        entry = _mapping(raw_entry, "local asset receipt entry")
        relative = _required_text(entry, "relative_path")
        if _contains_forbidden_set_reference(relative):
            raise ValueError("local asset receipt references a forbidden UTFPR test set")
        relative_path = Path(relative)
        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
            or not any(
                "set01" in part.casefold() or "set03" in part.casefold()
                for part in relative_path.parts
            )
        ):
            raise ValueError("local asset receipt entry is outside Set01/Set03")
        asset_path = config.repo_root / relative_path
        if asset_path.is_symlink() or not asset_path.is_file():
            raise ValueError("local asset receipt entry must be a regular file")
        expected_size = entry.get("size_bytes")
        if (
            isinstance(expected_size, bool)
            or not isinstance(expected_size, int)
            or expected_size < 0
            or asset_path.stat().st_size != expected_size
        ):
            raise ValueError("local asset receipt entry size mismatch")
        if sha256_file(asset_path) != _required_sha(entry, "sha256"):
            raise ValueError("local asset receipt entry SHA256 mismatch")
        total_bytes += expected_size
    if payload.get("actual_total_bytes") != total_bytes:
        raise ValueError("local asset receipt total byte count mismatch")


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


def _nis_admission_reasons(diagnostic: Mapping[str, object] | None) -> list[str]:
    if diagnostic is None or diagnostic.get("applicable") is not True:
        return ["nis_scale1_missing"]
    scales = _mapping_field(diagnostic, "scales")
    scale_one = _mapping(scales.get("1"), "NIS scale 1")
    mean = _optional_metric_float(scale_one, "mean")
    p95 = _optional_metric_float(scale_one, "p95")
    tail = _optional_metric_float(scale_one, "above_9_21_ratio")
    reasons: list[str] = []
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
    }
    if not required <= set(track):
        raise ValueError("stage track is missing speed lineage fields")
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
    if selected is None or final_speed is None or not math.isclose(selected, raw_speed_kmh):
        raise ValueError("stage track selected speed differs from replay raw speed")
    start = track.get("speed_window_frame_start")
    end = track.get("speed_window_frame_end")
    duration = track.get("speed_window_duration_s")
    if (
        isinstance(start, bool)
        or not isinstance(start, int)
        or isinstance(end, bool)
        or not isinstance(end, int)
        or end < start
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
