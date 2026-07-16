from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Protocol

from domain.speed.evidence import (
    SpeedExperimentProfile,
    SpeedGroundTruthEvent,
)
from domain.speed.interval_calibration import IntervalCalibration
from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.utfpr.evaluation_queue import StructureEvaluationQueue
from ops.evidence.utfpr.interval_validation.reporting import predict_interval_ols
from ops.evidence.utfpr.locked_test.evaluation import (
    LockedMethodEvaluation,
    LockedPrediction,
    evaluate_locked_method,
)
from ops.evidence.utfpr.metric_development.runner import (
    CandidateKind,
    DevelopmentCandidate,
    aggregate_profile_predictions,
    development_candidates,
)
from ops.evidence.utfpr.metric_replay import replay_metric_observations_v2

__all__ = [
    "FrozenAlgorithmInputs",
    "PreparedLockedSet",
    "evaluate_locked_methods",
]


class FrozenAlgorithmInputs(Protocol):
    """Narrow, read-only view of the hashes and parameters admitted to a run."""

    @property
    def primary_lane_affines(self) -> Mapping[str, tuple[float, float]]: ...

    @property
    def baseline_lane_affines(self) -> Mapping[str, tuple[float, float]]: ...

    @property
    def baseline_point_calibration_hash(self) -> str: ...

    @property
    def interval_calibration(self) -> IntervalCalibration: ...

    @property
    def interval_calibration_sha256(self) -> str: ...

    @property
    def interval_calibration_input_hash(self) -> str: ...


class PreparedLockedSet(Protocol):
    """Narrow view of a prepared set; no method-specific state is accepted."""

    @property
    def set_id(self) -> str: ...

    @property
    def clip(self) -> str: ...

    @property
    def camera_id(self) -> str: ...

    @property
    def truth_events(self) -> Iterable[SpeedGroundTruthEvent]: ...

    @property
    def metric_observations(self) -> Iterable[MetricObservationV2]: ...

    @property
    def evaluation_queue(self) -> StructureEvaluationQueue: ...


def evaluate_locked_methods(
    inputs: FrozenAlgorithmInputs,
    prepared: PreparedLockedSet,
    *,
    run_id: str,
) -> dict[str, LockedMethodEvaluation]:
    """Evaluate the two frozen methods on one prepared, profile-independent set.

    Both prediction streams are built before the truth events are materialized or
    handed to the evaluator.  This keeps truth values and truth lanes out of the
    prediction path and ensures every method sees the same observation object.
    """

    observations = tuple(prepared.metric_observations)
    if any(not isinstance(row, MetricObservationV2) for row in observations):
        raise TypeError("metric_observations must contain MetricObservationV2 rows")
    queue = prepared.evaluation_queue

    primary_raw = tuple(
        predict_interval_ols(
            queue,
            observations,
            lane_affines=inputs.primary_lane_affines,
        )
    )
    if any(row.candidate_id != "interval_ols" for row in primary_raw):
        raise ValueError("primary predictions must use the frozen interval_ols candidate")
    primary_predictions = tuple(
        LockedPrediction.from_interval_prediction(
            row,
            interval_calibration_sha256=inputs.interval_calibration_sha256,
            interval_calibration_input_hash=inputs.interval_calibration_input_hash,
        )
        for row in primary_raw
    )

    baseline_candidate = _frozen_baseline_candidate()
    replay = replay_metric_observations_v2(
        observations,
        profile=baseline_candidate.profile(),
        lane_affines=inputs.baseline_lane_affines,
        point_calibration_hash=inputs.baseline_point_calibration_hash,
        clip=prepared.clip,
        camera_id=prepared.camera_id,
        tuning=baseline_candidate.replay_tuning(),
    )
    baseline_raw = tuple(
        aggregate_profile_predictions(
            queue,
            observations,
            replay.reports,
            candidate=baseline_candidate,
            lane_affines=inputs.baseline_lane_affines,
            point_calibration_hash=inputs.baseline_point_calibration_hash,
        )
    )
    if any(row.candidate_id != baseline_candidate.candidate_id for row in baseline_raw):
        raise ValueError("baseline predictions must use the frozen baseline_regression candidate")
    baseline_predictions = tuple(
        LockedPrediction.from_development_prediction(row) for row in baseline_raw
    )

    # Keep this access after both prediction paths: no truth speed or truth lane
    # can influence either method's prediction generation.
    truth_events = tuple(prepared.truth_events)
    primary = evaluate_locked_method(
        truth_events,
        queue,
        observations,
        primary_predictions,
        set_id=prepared.set_id,
        run_id=run_id,
        method="interval_ols",
        point_calibration_hash=None,
        interval_calibration=inputs.interval_calibration,
        interval_calibration_profile="interval_ols",
        interval_calibration_sha256=inputs.interval_calibration_sha256,
        interval_calibration_input_hash=inputs.interval_calibration_input_hash,
    )
    baseline = evaluate_locked_method(
        truth_events,
        queue,
        observations,
        baseline_predictions,
        set_id=prepared.set_id,
        run_id=run_id,
        method="baseline_regression",
        point_calibration_hash=inputs.baseline_point_calibration_hash,
        interval_calibration=None,
        interval_calibration_profile=None,
        interval_calibration_sha256=None,
        interval_calibration_input_hash=None,
    )
    return {
        "interval_ols": primary,
        "baseline_regression": baseline,
    }


def _frozen_baseline_candidate() -> DevelopmentCandidate:
    candidates = tuple(
        candidate
        for candidate in development_candidates()
        if candidate.candidate_id == "baseline_regression"
    )
    if len(candidates) != 1:
        raise ValueError("exactly one frozen baseline_regression candidate is required")
    candidate = candidates[0]
    if (
        candidate.kind is not CandidateKind.BASELINE
        or candidate.q_low != 0.05
        or candidate.velocity_initialization != "zero"
        or candidate.gap_fill_source_frames != 0
    ):
        raise ValueError("baseline_regression candidate parameters are not frozen")
    if candidate.profile() != SpeedExperimentProfile.named("baseline_regression"):
        raise ValueError("baseline_regression profile is not canonical")
    return candidate
