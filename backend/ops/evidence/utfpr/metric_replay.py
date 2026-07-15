from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
from domain.motion.router import MotionRouter
from domain.speed.estimator import SpeedEstimator
from domain.speed.evidence import PredictedCrossingEvent, SpeedExperimentProfile
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.trajectory_reconstruction import TrajectoryReconstructor
from domain.speed.view_transformer import ViewTransformer


@dataclass(frozen=True)
class MetricReplayResult:
    events: list[PredictedCrossingEvent]
    reports: list[dict[str, Any]]
    rejected_trackers: dict[int, str]


@dataclass(frozen=True)
class MetricReplayTuning:
    q_low: float = 0.05
    velocity_initialization: str = "zero"
    full_gap_fill_source_frames: int = 3

    def __post_init__(self) -> None:
        if self.q_low not in {0.05, 0.10, 0.20}:
            raise ValueError("q_low must be one of 0.05, 0.10, or 0.20")
        if self.velocity_initialization not in {"zero", "two_point"}:
            raise ValueError("velocity_initialization must be zero or two_point")
        if self.full_gap_fill_source_frames not in {0, 3}:
            raise ValueError("full_gap_fill_source_frames must be 0 or 3")


def apply_frozen_lane_affines(
    reports: list[dict[str, Any]],
    *,
    lane_affines: Mapping[str, tuple[float, float]],
    point_calibration_hash: str,
) -> None:
    """Apply frozen lane calibration once, after all profile stages complete."""
    if len(point_calibration_hash) != 64:
        raise ValueError("point_calibration_hash must be a SHA256")

    calibrated_tracks: list[tuple[dict[str, Any], float, float, float | None]] = []
    for report in reports:
        for track in report.get("active_tracks", []):
            if not isinstance(track, dict):
                continue
            if track.get("speed_calibration_applied") is True:
                raise ValueError("speed calibration already applied")
            speed = track.get("speed_kmh")
            if speed is None:
                continue
            raw_speed = float(speed)
            lane_id = track.get("lane_id")
            affine = lane_affines.get(str(lane_id)) if lane_id is not None else None
            if affine is None:
                raise ValueError("speed-bearing track has no frozen lane affine")
            slope, offset = (float(affine[0]), float(affine[1]))
            uncertainty_value = track.get("speed_uncertainty_kmh")
            raw_uncertainty = float(uncertainty_value) if uncertainty_value is not None else None
            if not all(
                math.isfinite(value)
                for value in (
                    raw_speed,
                    slope,
                    offset,
                    *(tuple() if raw_uncertainty is None else (raw_uncertainty,)),
                )
            ):
                raise ValueError("speed calibration inputs must be finite")
            calibrated_tracks.append((track, raw_speed, slope, raw_uncertainty))

    for track, raw_speed, slope, raw_uncertainty in calibrated_tracks:
        lane_id = str(track["lane_id"])
        offset = float(lane_affines[lane_id][1])
        calibrated_speed = slope * raw_speed + offset
        track["uncalibrated_speed_kmh"] = raw_speed
        track["speed_kmh"] = calibrated_speed
        track["uncalibrated_speed_uncertainty_kmh"] = raw_uncertainty
        if raw_uncertainty is not None:
            calibrated_uncertainty = abs(slope) * raw_uncertainty
            track["speed_uncertainty_kmh"] = calibrated_uncertainty
            track["speed_confidence_interval_kmh"] = [
                calibrated_speed - calibrated_uncertainty,
                calibrated_speed + calibrated_uncertainty,
            ]
        track["speed_calibration_applied"] = True
        track["point_calibration_hash"] = point_calibration_hash


def replay_metric_observations_v2(
    observations: Iterable[MetricObservationV2],
    *,
    profile: SpeedExperimentProfile,
    lane_affines: Mapping[str, tuple[float, float]],
    point_calibration_hash: str,
    clip: str,
    camera_id: str,
    tuning: MetricReplayTuning | None = None,
    covariance_aware_legacy_kalman: bool = False,
) -> MetricReplayResult:
    rows = tuple(observations)
    tuning = tuning or MetricReplayTuning()
    if not isinstance(profile, SpeedExperimentProfile):
        raise TypeError("profile must be a SpeedExperimentProfile")
    if not isinstance(tuning, MetricReplayTuning):
        raise TypeError("tuning must be MetricReplayTuning")
    if covariance_aware_legacy_kalman and profile != SpeedExperimentProfile.named("kalman"):
        raise ValueError(
            "covariance-aware legacy Kalman is only valid for the canonical kalman profile"
        )
    if len(point_calibration_hash) != 64:
        raise ValueError("point_calibration_hash must be a SHA256")
    if not clip or not camera_id:
        raise ValueError("clip and camera_id must be non-empty")

    frozen_lanes = frozenset(str(lane_id) for lane_id in lane_affines)
    lanes_by_tracker: dict[int, set[str | None]] = defaultdict(set)
    for row in rows:
        if not isinstance(row, MetricObservationV2):
            raise TypeError("observations must contain MetricObservationV2 rows")
        lanes_by_tracker[row.tracker_id].add(row.lane_id)

    lane_by_tracker: dict[int, str] = {}
    rejected_trackers: dict[int, str] = {}
    for tracker_id, tracker_lanes in lanes_by_tracker.items():
        if len(tracker_lanes) != 1:
            rejected_trackers[tracker_id] = "mixed_lane"
            continue
        lane_id = next(iter(tracker_lanes))
        if lane_id is None:
            rejected_trackers[tracker_id] = "unknown_lane"
            continue
        if lane_id not in frozen_lanes:
            rejected_trackers[tracker_id] = "unfrozen_lane"
            continue
        lane_by_tracker[tracker_id] = lane_id

    replay_profile = (
        replace(
            profile,
            fill_short_gaps=tuning.full_gap_fill_source_frames == 3,
        )
        if profile.name == "full"
        else profile
    )
    estimator = SpeedEstimator(
        ViewTransformer(np.eye(3, dtype=np.float64)),
        experiment_profile=replay_profile,
        kalman_low_process_noise=tuning.q_low,
        kalman_velocity_initialization=tuning.velocity_initialization,
    )
    router = MotionRouter()
    grouped: dict[tuple[int, float], list[MetricObservationV2]] = defaultdict(list)
    for row in rows:
        if row.tracker_id in lane_by_tracker:
            grouped[(row.frame_index, row.timestamp_s)].append(row)

    reports: list[dict[str, Any]] = []
    for (frame_index, timestamp_s), frame_rows in sorted(grouped.items()):
        tracks: list[dict[str, Any]] = []
        for row in sorted(frame_rows, key=lambda item: item.tracker_id):
            covariance = [list(value) for value in row.world_covariance_m2]
            estimator.update(
                row.tracker_id,
                row.world_point_m,
                timestamp_s,
                motion_profile=router.route_class(row.class_id),
                detection_confidence=row.detection_confidence,
                measurement_confidence=1.0,
                pixel_sigma_px=0.0,
                measurement_source="utfpr_metric_observation_v2",
                pixel_covariance_px=covariance,
                bbox_xyxy=list(row.bbox_xyxy),
                plane_id=lane_by_tracker[row.tracker_id],
                legacy_kalman_measurement_covariance_m2=(
                    covariance if covariance_aware_legacy_kalman else None
                ),
            )
            record = estimator.get_record(row.tracker_id)
            track = asdict(record) if record is not None else {}
            track.update(
                {
                    "tracker_id": row.tracker_id,
                    "class_id": row.class_id,
                    "class_name": str(row.class_id),
                    "frame_index": row.frame_index,
                    "xyxy": list(row.bbox_xyxy),
                    "ground_x_m": row.world_point_m[0],
                    "ground_y_m": row.world_point_m[1],
                    "position_covariance": covariance,
                    "world_position_covariance": covariance,
                    "measurement_confidence": 1.0,
                    "detection_confidence": row.detection_confidence,
                    "lane_id": lane_by_tracker[row.tracker_id],
                }
            )
            tracks.append(track)
        reports.append(
            {
                "frame_index": frame_index,
                "timestamp_sec": timestamp_s,
                "active_tracks": tracks,
            }
        )

    reports = TrajectoryReconstructor().reconstruct_reports(
        reports,
        experiment_profile=replay_profile,
    )
    apply_frozen_lane_affines(
        reports,
        lane_affines=lane_affines,
        point_calibration_hash=point_calibration_hash,
    )

    return MetricReplayResult(
        events=[],
        reports=reports,
        rejected_trackers=rejected_trackers,
    )
