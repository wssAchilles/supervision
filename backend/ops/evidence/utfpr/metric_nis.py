from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import mean

from domain.motion.router import MotionRouter
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.kalman import MetricGroundSpeedFilter, kalman_config_for_motion_profile


@dataclass(frozen=True)
class PreGateNISSummary:
    sample_count: int
    mean: float | None
    p95: float | None
    above_9_21_ratio: float | None


def summarize_pre_gate_nis(
    observations: Iterable[MetricObservationV2],
    *,
    tracker_ids: Iterable[int],
    q_low: float,
    velocity_initialization: str,
    covariance_scale: float,
) -> PreGateNISSummary:
    """Replay metric covariance without gating and summarize position NIS."""
    if q_low not in {0.05, 0.10, 0.20}:
        raise ValueError("q_low must be one of 0.05, 0.10, or 0.20")
    if velocity_initialization not in {"zero", "two_point"}:
        raise ValueError("velocity_initialization must be zero or two_point")
    if covariance_scale not in {1.0, 2.0, 4.0}:
        raise ValueError("covariance_scale must be one of 1, 2, or 4")
    selected = frozenset(int(tracker_id) for tracker_id in tracker_ids)
    router = MotionRouter()
    filters: dict[int, MetricGroundSpeedFilter] = {}
    values: list[float] = []
    rows = sorted(
        (row for row in observations if row.tracker_id in selected),
        key=lambda row: (row.tracker_id, row.frame_index, row.timestamp_s),
    )
    for row in rows:
        if not isinstance(row, MetricObservationV2):
            raise TypeError("observations must contain MetricObservationV2 rows")
        covariance = [
            [value * covariance_scale for value in covariance_row]
            for covariance_row in row.world_covariance_m2
        ]
        tracker_filter = filters.get(row.tracker_id)
        if tracker_filter is None:
            profile = router.route_class(row.class_id)
            tracker_filter = MetricGroundSpeedFilter(
                kalman_config_for_motion_profile(
                    profile.process_noise,
                    low_process_noise=q_low,
                    velocity_initialization=velocity_initialization,
                )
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
        if math.isfinite(prediction.mahalanobis_d2):
            values.append(float(prediction.mahalanobis_d2))
        tracker_filter.update(
            row.world_point_m,
            row.timestamp_s,
            measurement_noise=covariance,
        )
    if not values:
        return PreGateNISSummary(0, None, None, None)
    return PreGateNISSummary(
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
