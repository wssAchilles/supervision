from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from statistics import mean

from domain.motion.router import MotionRouter
from domain.speed.estimator import (
    KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
    KALMAN_MOTION_MODEL_CONSTANT_VELOCITY,
    build_frozen_legacy_kalman_filter,
)
from domain.speed.evidence import SpeedExperimentProfile
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.kalman import (
    LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M,
    ConstantAccelerationKalmanFilter2D,
    MetricGroundSpeedFilter,
    floor_measurement_covariance,
)


@dataclass(frozen=True)
class PreGateNISSummary:
    sample_count: int
    invalid_count: int
    mean: float | None
    p95: float | None
    above_9_21_ratio: float | None


@dataclass(frozen=True)
class NISObservationSummary:
    sample_count: int
    mean: float | None
    p95: float | None
    above_9_21_ratio: float | None


@dataclass(frozen=True)
class PostGateNISSummary:
    admitted: NISObservationSummary
    rejected: NISObservationSummary


def summarize_pre_gate_nis(
    observations: Iterable[MetricObservationV2],
    *,
    frame_windows_by_tracker: Mapping[int, tuple[int, int]],
    q_low: float,
    velocity_initialization: str,
    covariance_scale: float,
    parallel_process_noise_multiplier: float = 1.0,
    kalman_motion_model: str = KALMAN_MOTION_MODEL_CONSTANT_VELOCITY,
) -> PreGateNISSummary:
    """Replay metric covariance without gating and summarize position NIS."""
    if q_low not in {0.05, 0.10, 0.20}:
        raise ValueError("q_low must be one of 0.05, 0.10, or 0.20")
    if velocity_initialization not in {"zero", "two_point"}:
        raise ValueError("velocity_initialization must be zero or two_point")
    if covariance_scale not in {1.0, 2.0, 4.0}:
        raise ValueError("covariance_scale must be one of 1, 2, or 4")
    if (
        not math.isfinite(parallel_process_noise_multiplier)
        or parallel_process_noise_multiplier < 1.0
    ):
        raise ValueError("parallel_process_noise_multiplier must be finite and at least 1")
    if parallel_process_noise_multiplier not in {1.0, 4.0}:
        raise ValueError("parallel_process_noise_multiplier must be 1 or 4")
    if kalman_motion_model not in {
        KALMAN_MOTION_MODEL_CONSTANT_VELOCITY,
        KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
    }:
        raise ValueError("kalman_motion_model is not supported")
    if kalman_motion_model == KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION and (
        q_low != 0.20
        or velocity_initialization != "zero"
        or parallel_process_noise_multiplier != 1.0
    ):
        raise ValueError("constant acceleration treatment is not frozen")
    windows: dict[int, tuple[int, int]] = {}
    for tracker_id, frame_window in frame_windows_by_tracker.items():
        if isinstance(tracker_id, bool) or not isinstance(tracker_id, int):
            raise TypeError("frame window tracker IDs must be integers")
        if len(frame_window) != 2:
            raise ValueError("frame windows must contain start and end")
        frame_start, frame_end = frame_window
        if (
            isinstance(frame_start, bool)
            or not isinstance(frame_start, int)
            or isinstance(frame_end, bool)
            or not isinstance(frame_end, int)
            or frame_start < 0
            or frame_end < frame_start
        ):
            raise ValueError("frame windows must be ordered non-negative integers")
        windows[tracker_id] = (frame_start, frame_end)
    selected = frozenset(windows)
    router = MotionRouter()
    filters: dict[int, MetricGroundSpeedFilter | ConstantAccelerationKalmanFilter2D] = {}
    values: list[float] = []
    invalid_count = 0
    rows = sorted(
        (row for row in observations if row.tracker_id in selected),
        key=lambda row: (row.tracker_id, row.frame_index, row.timestamp_s),
    )
    for row in rows:
        if not isinstance(row, MetricObservationV2):
            raise TypeError("observations must contain MetricObservationV2 rows")
        covariance = (
            floor_measurement_covariance(
                row.world_covariance_m2,
                LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M**2,
            )
            * covariance_scale
        ).tolist()
        tracker_filter = filters.get(row.tracker_id)
        if tracker_filter is None:
            profile = router.route_class(row.class_id)
            tracker_filter = build_frozen_legacy_kalman_filter(
                profile.process_noise,
                experiment_profile=SpeedExperimentProfile.named("kalman"),
                covariance_aware=True,
                low_process_noise=q_low,
                velocity_initialization=velocity_initialization,
                parallel_process_noise_multiplier=parallel_process_noise_multiplier,
                kalman_motion_model=kalman_motion_model,
            )
            filters[row.tracker_id] = tracker_filter
            tracker_filter.update(
                row.world_point_m,
                row.timestamp_s,
                measurement_noise=covariance,
            )
            continue
        prediction = tracker_filter.predict_measurement(
            row.world_point_m,
            row.timestamp_s,
            measurement_noise=covariance,
        )
        frame_start, frame_end = windows[row.tracker_id]
        if frame_start <= row.frame_index <= frame_end:
            nis = float(prediction.mahalanobis_d2)
            if math.isfinite(nis) and nis >= 0.0:
                values.append(nis)
            else:
                invalid_count += 1
        tracker_filter.update(
            row.world_point_m,
            row.timestamp_s,
            measurement_noise=covariance,
        )
    if not values:
        return PreGateNISSummary(0, invalid_count, None, None, None)
    return PreGateNISSummary(
        sample_count=len(values),
        invalid_count=invalid_count,
        mean=float(mean(values)),
        p95=_percentile(values, 0.95),
        above_9_21_ratio=sum(value > 9.21 for value in values) / len(values),
    )


def summarize_post_gate_nis(
    *,
    admitted_nis: Iterable[float],
    rejected_nis: Iterable[float],
) -> PostGateNISSummary:
    """Summarize explicit replay gate outcomes without selecting a covariance scale."""
    return PostGateNISSummary(
        admitted=_summarize_explicit_nis(admitted_nis, "admitted_nis"),
        rejected=_summarize_explicit_nis(rejected_nis, "rejected_nis"),
    )


def _summarize_explicit_nis(
    observations: Iterable[float],
    label: str,
) -> NISObservationSummary:
    values: list[float] = []
    for observation in observations:
        if isinstance(observation, bool) or not isinstance(observation, int | float):
            raise TypeError(f"{label} must contain numeric NIS observations")
        value = float(observation)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{label} must contain finite non-negative NIS observations")
        values.append(value)
    if not values:
        return NISObservationSummary(0, None, None, None)
    return NISObservationSummary(
        sample_count=len(values),
        mean=float(mean(values)),
        p95=_percentile(values, 0.95),
        above_9_21_ratio=sum(value > 9.21 for value in values) / len(values),
    )


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    ratio = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * ratio)
