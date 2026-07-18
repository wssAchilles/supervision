from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
from domain.motion.router import MotionRouter
from domain.speed.estimator import (
    KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
    KALMAN_MOTION_MODEL_CONSTANT_VELOCITY,
    SpeedEstimator,
)
from domain.speed.evidence import PredictedCrossingEvent, SpeedExperimentProfile
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.trajectory_reconstruction import TrajectoryReconstructor
from domain.speed.uncertainty_propagation import (
    propagate_kalman_velocity_speed_sigma_kmh,
    propagate_position_pair_speed_sigma_kmh,
)
from domain.speed.view_transformer import ViewTransformer

SPEED_LINEAGE_SCHEMA_VERSION = 1
STAGE_BOUNDARY_CONTRACT = {
    "schema_version": SPEED_LINEAGE_SCHEMA_VERSION,
    "raw_position_definition": "adjacent_metric_observation_v2_source_points",
    "lineage_fields": [
        "raw_position_speed_kmh",
        "filtered_velocity_speed_kmh",
        "reconstructed_position_speed_kmh",
        "final_speed_kmh",
        "metric_speed_source",
        "speed_window_frame_start",
        "speed_window_frame_end",
        "speed_window_duration_s",
    ],
    "metric_speed_sources": [
        "raw_position",
        "filtered_velocity",
        "reconstructed_position",
        "reconstructed_gap_fill",
    ],
    "affine_application": "once_after_profile_selection",
    "compatibility_alias": "speed_kmh_equals_final_speed_kmh",
    "max_gap_source_frames": 3,
}
STAGE_BOUNDARY_CONTRACT_HASH = hashlib.sha256(
    json.dumps(
        STAGE_BOUNDARY_CONTRACT,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
).hexdigest()
KALMAN_MOTION_MODEL_CONTRACT = {
    "schema_version": 1,
    "default": KALMAN_MOTION_MODEL_CONSTANT_VELOCITY,
    "treatment": KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
    "filter": "domain.speed.kalman.ConstantAccelerationKalmanFilter2D",
    "state_order": ["x", "y", "vx", "vy", "ax", "ay"],
    "velocity_covariance_slice": [2, 4],
    "q_low": 0.20,
    "velocity_initialization": "zero",
    "parallel_process_noise_multiplier": 1.0,
}
KALMAN_MOTION_MODEL_CONTRACT_HASH = hashlib.sha256(
    json.dumps(
        KALMAN_MOTION_MODEL_CONTRACT,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
).hexdigest()

_POLICY_BY_PROFILE = {
    "baseline_regression": "raw_position",
    "kalman": "filtered_velocity",
    "full": "reconstructed_position",
}


@dataclass(frozen=True)
class MetricReplayResult:
    events: list[PredictedCrossingEvent]
    reports: list[dict[str, Any]]
    rejected_trackers: dict[int, str]
    speed_lineage_schema_version: int = SPEED_LINEAGE_SCHEMA_VERSION
    stage_boundary_contract_hash: str = STAGE_BOUNDARY_CONTRACT_HASH


@dataclass(frozen=True)
class MetricReplayTuning:
    q_low: float = 0.05
    velocity_initialization: str = "zero"
    full_gap_fill_source_frames: int = 3
    parallel_process_noise_multiplier: float = 1.0
    kalman_motion_model: str = KALMAN_MOTION_MODEL_CONSTANT_VELOCITY

    def __post_init__(self) -> None:
        if self.q_low not in {0.05, 0.10, 0.20}:
            raise ValueError("q_low must be one of 0.05, 0.10, or 0.20")
        if self.velocity_initialization not in {"zero", "two_point"}:
            raise ValueError("velocity_initialization must be zero or two_point")
        if self.full_gap_fill_source_frames not in {0, 3}:
            raise ValueError("full_gap_fill_source_frames must be 0 or 3")
        if (
            not math.isfinite(self.parallel_process_noise_multiplier)
            or self.parallel_process_noise_multiplier < 1.0
        ):
            raise ValueError("parallel_process_noise_multiplier must be finite and at least 1")
        if self.parallel_process_noise_multiplier not in {1.0, 4.0}:
            raise ValueError("parallel_process_noise_multiplier must be 1 or 4")
        if self.kalman_motion_model not in {
            KALMAN_MOTION_MODEL_CONSTANT_VELOCITY,
            KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION,
        }:
            raise ValueError("kalman_motion_model is not supported")
        if self.kalman_motion_model == KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION and (
            self.q_low != 0.20
            or self.velocity_initialization != "zero"
            or self.parallel_process_noise_multiplier != 1.0
        ):
            raise ValueError("constant acceleration treatment is not frozen")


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
        track["final_speed_kmh"] = calibrated_speed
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
    speed_source_policy: str | None = None,
) -> MetricReplayResult:
    rows = tuple(observations)
    tuning = tuning or MetricReplayTuning()
    if not isinstance(profile, SpeedExperimentProfile):
        raise TypeError("profile must be a SpeedExperimentProfile")
    if not isinstance(tuning, MetricReplayTuning):
        raise TypeError("tuning must be MetricReplayTuning")
    if speed_source_policy is not None:
        expected_policy = _POLICY_BY_PROFILE.get(profile.name)
        try:
            canonical_profile = SpeedExperimentProfile.named(profile.name)
        except ValueError:
            canonical_profile = None
        if profile != canonical_profile or speed_source_policy != expected_policy:
            raise ValueError("speed_source_policy is incompatible with the experiment profile")
    if covariance_aware_legacy_kalman and profile != SpeedExperimentProfile.named("kalman"):
        raise ValueError(
            "covariance-aware legacy Kalman is only valid for the canonical kalman profile"
        )
    if tuning.parallel_process_noise_multiplier != 1.0 and (
        not covariance_aware_legacy_kalman or profile != SpeedExperimentProfile.named("kalman")
    ):
        raise ValueError("directional process noise requires covariance-aware canonical kalman")
    if tuning.kalman_motion_model == KALMAN_MOTION_MODEL_CONSTANT_ACCELERATION and (
        not covariance_aware_legacy_kalman or profile != SpeedExperimentProfile.named("kalman")
    ):
        raise ValueError("constant acceleration requires covariance-aware canonical kalman")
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
        kalman_parallel_process_noise_multiplier=(tuning.parallel_process_noise_multiplier),
        kalman_motion_model=tuning.kalman_motion_model,
    )
    router = MotionRouter()
    grouped: dict[tuple[int, float], list[MetricObservationV2]] = defaultdict(list)
    source_rows_by_tracker: dict[int, list[MetricObservationV2]] = defaultdict(list)
    for row in rows:
        if row.tracker_id in lane_by_tracker:
            grouped[(row.frame_index, row.timestamp_s)].append(row)
            source_rows_by_tracker[row.tracker_id].append(row)
    for tracker_rows in source_rows_by_tracker.values():
        tracker_rows.sort(key=lambda item: (item.frame_index, item.timestamp_s))

    reports: list[dict[str, Any]] = []
    previous_source_by_tracker: dict[int, MetricObservationV2] = {}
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
            kalman_state = estimator.get_filtered_kalman_state(
                row.tracker_id,
                timestamp_sec=timestamp_s,
            )
            track = asdict(record) if record is not None else {}
            track.setdefault("physics_valid", False)
            track.setdefault("reconstructed", False)
            estimator_record_is_current = bool(
                record is not None
                and math.isclose(
                    record.timestamp_sec,
                    timestamp_s,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            )
            previous_source = previous_source_by_tracker.get(row.tracker_id)
            raw_speed, raw_window = _raw_position_lineage(previous_source, row)
            raw_uncertainty = (
                None
                if previous_source is None or raw_window is None
                else propagate_position_pair_speed_sigma_kmh(
                    previous_source.world_point_m,
                    row.world_point_m,
                    previous_source.world_covariance_m2,
                    row.world_covariance_m2,
                    raw_window[2],
                )
            )
            tracker_sources = source_rows_by_tracker[row.tracker_id]
            first_source = tracker_sources[0]
            filtered_window = _window(
                first_source.frame_index,
                row.frame_index,
                first_source.timestamp_s,
                row.timestamp_s,
            )
            velocity = (
                None
                if kalman_state is None
                else [float(value) for value in kalman_state.velocity_mps]
            )
            velocity_covariance = (
                None
                if kalman_state is None
                else kalman_state.covariance[2:4, 2:4].astype(np.float64).tolist()
            )
            state_covariance = (
                None
                if kalman_state is None
                else kalman_state.covariance.astype(np.float64).tolist()
            )
            filtered_uncertainty = (
                None
                if velocity is None or velocity_covariance is None
                else propagate_kalman_velocity_speed_sigma_kmh(
                    velocity,
                    velocity_covariance,
                )
            )
            innovation_nis = track.get("innovation_nis")
            metric_nis_gate_status = (
                "unavailable"
                if not estimator_record_is_current
                or not isinstance(innovation_nis, int | float)
                or not math.isfinite(float(innovation_nis))
                else (
                    "rejected"
                    if track.get("rejection_reason") == "mahalanobis_gate"
                    else "admitted"
                )
            )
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
                    "raw_position_speed_kmh": raw_speed,
                    "raw_position_speed_uncertainty_kmh": raw_uncertainty,
                    "filtered_velocity_speed_kmh": (
                        None if kalman_state is None else float(kalman_state.speed_kmh)
                    ),
                    "filtered_velocity_speed_uncertainty_kmh": filtered_uncertainty,
                    "filtered_velocity_mps": velocity,
                    "filtered_velocity_covariance_m2ps2": velocity_covariance,
                    "filtered_kalman_state_covariance": state_covariance,
                    "filtered_kalman_motion_model": tuning.kalman_motion_model,
                    "reconstructed_position_speed_kmh": None,
                    "reconstructed_position_speed_uncertainty_kmh": None,
                    "final_speed_kmh": None,
                    "metric_speed_source": None,
                    "speed_window_frame_start": None,
                    "speed_window_frame_end": None,
                    "speed_window_duration_s": None,
                    "raw_position_start_world_covariance_m2": (
                        None
                        if previous_source is None
                        else [list(value) for value in previous_source.world_covariance_m2]
                    ),
                    "raw_position_end_world_covariance_m2": [
                        list(value) for value in row.world_covariance_m2
                    ],
                    "_metric_raw_window": raw_window,
                    "_metric_filtered_window": filtered_window,
                    "_metric_estimator_record_is_current": estimator_record_is_current,
                    "metric_nis_gate_status": metric_nis_gate_status,
                }
            )
            tracks.append(track)
            previous_source_by_tracker[row.tracker_id] = row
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
    _annotate_reconstruction_lineage(reports, source_rows_by_tracker)
    _select_stage_speed(reports, speed_source_policy)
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


def _raw_position_lineage(
    previous: MetricObservationV2 | None,
    current: MetricObservationV2,
) -> tuple[float | None, tuple[int, int, float] | None]:
    if previous is None:
        return None, None
    window = _window(
        previous.frame_index,
        current.frame_index,
        previous.timestamp_s,
        current.timestamp_s,
    )
    if window is None:
        return None, None
    distance_m = math.dist(previous.world_point_m, current.world_point_m)
    speed_kmh = 3.6 * distance_m / window[2]
    return (float(speed_kmh), window) if math.isfinite(speed_kmh) else (None, None)


def _window(
    frame_start: int,
    frame_end: int,
    timestamp_start: float,
    timestamp_end: float,
) -> tuple[int, int, float] | None:
    duration_s = float(timestamp_end - timestamp_start)
    if frame_end <= frame_start or not math.isfinite(duration_s) or duration_s <= 0.0:
        return None
    return (int(frame_start), int(frame_end), duration_s)


def _annotate_reconstruction_lineage(
    reports: list[dict[str, Any]],
    source_rows_by_tracker: Mapping[int, list[MetricObservationV2]],
) -> None:
    previous_reconstructed_by_tracker: dict[int, dict[str, Any]] = {}
    for report in reports:
        frame_index = int(report["frame_index"])
        timestamp_s = float(report["timestamp_sec"])
        for track in report.get("active_tracks", []):
            if not isinstance(track, dict):
                continue
            track.setdefault("raw_position_speed_kmh", None)
            track.setdefault("raw_position_speed_uncertainty_kmh", None)
            track.setdefault("filtered_velocity_speed_kmh", None)
            track.setdefault("filtered_velocity_speed_uncertainty_kmh", None)
            track.setdefault("filtered_velocity_mps", None)
            track.setdefault("filtered_velocity_covariance_m2ps2", None)
            track.setdefault("reconstructed_position_speed_kmh", None)
            track.setdefault("reconstructed_position_speed_uncertainty_kmh", None)
            track.setdefault("final_speed_kmh", None)
            track.setdefault("metric_speed_source", None)
            track.setdefault("speed_window_frame_start", None)
            track.setdefault("speed_window_frame_end", None)
            track.setdefault("speed_window_duration_s", None)
            track.setdefault("raw_position_start_world_covariance_m2", None)
            track.setdefault("raw_position_end_world_covariance_m2", None)

            production_source = track.get("speed_source")
            reconstruction_applied = production_source in {
                "fixed_lag_rts_refined",
                "fixed_lag_rts_backfill",
            }
            if reconstruction_applied and track.get("speed_kmh") is not None:
                track["reconstructed_position_speed_kmh"] = float(track["speed_kmh"])

            tracker_id = int(track.get("tracker_id", -1))
            previous_reconstructed = previous_reconstructed_by_tracker.get(tracker_id)
            if reconstruction_applied:
                current_position = (track.get("ground_x_m"), track.get("ground_y_m"))
                current_covariance = track.get("world_position_covariance")
                if (
                    previous_reconstructed is not None
                    and all(isinstance(value, int | float) for value in current_position)
                    and current_covariance is not None
                ):
                    duration_s = timestamp_s - float(previous_reconstructed["timestamp_s"])
                    if duration_s > 0.0 and math.isfinite(duration_s):
                        track["reconstructed_position_speed_uncertainty_kmh"] = (
                            propagate_position_pair_speed_sigma_kmh(
                                previous_reconstructed["position"],
                                current_position,
                                previous_reconstructed["covariance"],
                                current_covariance,
                                duration_s,
                            )
                        )
                if (
                    all(isinstance(value, int | float) for value in current_position)
                    and current_covariance is not None
                ):
                    previous_reconstructed_by_tracker[tracker_id] = {
                        "timestamp_s": timestamp_s,
                        "position": current_position,
                        "covariance": current_covariance,
                    }
            source_rows = source_rows_by_tracker.get(tracker_id, [])
            if not source_rows or not reconstruction_applied:
                track["_metric_reconstructed_window"] = None
                continue
            if bool(track.get("reconstructed", False)):
                left = next(
                    (row for row in reversed(source_rows) if row.frame_index < frame_index),
                    None,
                )
                right = next(
                    (row for row in source_rows if row.frame_index > frame_index),
                    None,
                )
                track["_metric_reconstructed_window"] = (
                    None
                    if left is None or right is None
                    else _window(
                        left.frame_index,
                        right.frame_index,
                        left.timestamp_s,
                        right.timestamp_s,
                    )
                )
            else:
                first, last = source_rows[0], source_rows[-1]
                track["_metric_reconstructed_window"] = _window(
                    first.frame_index,
                    last.frame_index,
                    first.timestamp_s,
                    last.timestamp_s,
                )


def _select_stage_speed(
    reports: list[dict[str, Any]],
    speed_source_policy: str | None,
) -> None:
    source_keys = {
        "raw_position": "raw_position_speed_kmh",
        "filtered_velocity": "filtered_velocity_speed_kmh",
        "reconstructed_position": "reconstructed_position_speed_kmh",
    }
    uncertainty_keys = {
        "raw_position": "raw_position_speed_uncertainty_kmh",
        "filtered_velocity": "filtered_velocity_speed_uncertainty_kmh",
        "reconstructed_position": "reconstructed_position_speed_uncertainty_kmh",
    }
    window_keys = {
        "raw_position": "_metric_raw_window",
        "filtered_velocity": "_metric_filtered_window",
        "reconstructed_position": "_metric_reconstructed_window",
    }
    source_key = None if speed_source_policy is None else source_keys.get(speed_source_policy)
    uncertainty_key = (
        None if speed_source_policy is None else uncertainty_keys.get(speed_source_policy)
    )
    window_key = None if speed_source_policy is None else window_keys.get(speed_source_policy)

    for report in reports:
        for track in report.get("active_tracks", []):
            if not isinstance(track, dict):
                continue
            raw_window = track.pop("_metric_raw_window", None)
            filtered_window = track.pop("_metric_filtered_window", None)
            reconstructed_window = track.pop("_metric_reconstructed_window", None)
            estimator_record_is_current = bool(
                track.pop("_metric_estimator_record_is_current", False)
            )
            windows = {
                "_metric_raw_window": raw_window,
                "_metric_filtered_window": filtered_window,
                "_metric_reconstructed_window": reconstructed_window,
            }
            if speed_source_policy is None:
                continue
            if source_key is None or window_key is None:
                raise ValueError("unsupported speed_source_policy")

            selected_speed = track.get(source_key)
            selected_uncertainty = None if uncertainty_key is None else track.get(uncertainty_key)
            selected_window = windows[window_key]
            selected_source = (
                "reconstructed_gap_fill"
                if speed_source_policy == "reconstructed_position"
                and bool(track.get("reconstructed", False))
                else speed_source_policy
            )
            rejection_reason: str | None = None
            selected_speed_value = (
                float(selected_speed)
                if isinstance(selected_speed, int | float) and math.isfinite(float(selected_speed))
                else None
            )
            selected_window_value = (
                (
                    int(selected_window[0]),
                    int(selected_window[1]),
                    float(selected_window[2]),
                )
                if isinstance(selected_window, tuple)
                and len(selected_window) == 3
                and isinstance(selected_window[0], int)
                and isinstance(selected_window[1], int)
                and isinstance(selected_window[2], int | float)
                and selected_window[1] > selected_window[0]
                and math.isfinite(float(selected_window[2]))
                and float(selected_window[2]) > 0.0
                else None
            )
            selected_uncertainty_value = (
                float(selected_uncertainty)
                if isinstance(selected_uncertainty, int | float)
                and math.isfinite(float(selected_uncertainty))
                and float(selected_uncertainty) >= 0.0
                else None
            )
            if selected_speed_value is None:
                rejection_reason = "missing_source_speed"
            elif selected_window_value is None:
                rejection_reason = "invalid_speed_window"
            elif (
                speed_source_policy in {"raw_position", "filtered_velocity"}
                and not estimator_record_is_current
            ):
                rejection_reason = "physics_gate"
            elif track.get("physics_valid") is not True:
                rejection_reason = "physics_gate"

            track["metric_speed_source"] = selected_source
            track["metric_lineage_valid"] = rejection_reason is None
            track["metric_lineage_rejection_reason"] = rejection_reason
            track["uncalibrated_speed_kmh"] = (
                None if rejection_reason is not None else selected_speed_value
            )
            track["final_speed_kmh"] = None
            track["speed_kmh"] = None if rejection_reason is not None else selected_speed_value
            track["speed_uncertainty_kmh"] = (
                None if rejection_reason is not None else selected_uncertainty_value
            )
            track["speed_confidence_interval_kmh"] = None
            track["speed_calibration_applied"] = False
            if rejection_reason is None:
                if selected_window_value is None:
                    raise RuntimeError("validated speed window is missing")
                track["speed_window_frame_start"] = selected_window_value[0]
                track["speed_window_frame_end"] = selected_window_value[1]
                track["speed_window_duration_s"] = selected_window_value[2]
