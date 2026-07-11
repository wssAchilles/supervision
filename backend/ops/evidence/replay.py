from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict
from typing import Any

import numpy as np
from domain.motion.router import MotionRouter
from domain.speed.estimator import SpeedEstimator
from domain.speed.evidence import (
    MeasurementLine,
    PredictedCrossingEvent,
    SpeedExperimentProfile,
    predicted_crossing_events_from_frame_reports,
)
from domain.speed.trajectory_reconstruction import TrajectoryReconstructor
from domain.speed.view_transformer import ViewTransformer


def replay_observations(
    observations: Iterable[Mapping[str, Any]],
    *,
    profile: SpeedExperimentProfile,
    clip: str,
    camera_id: str,
    measurement_line: tuple[str, tuple[float, float], tuple[float, float]],
) -> tuple[list[PredictedCrossingEvent], list[dict[str, Any]]]:
    """Replay one immutable world-point cache through a selected speed profile."""
    estimator = SpeedEstimator(
        ViewTransformer(np.eye(3, dtype=np.float64)),
        experiment_profile=profile,
    )
    router = MotionRouter()
    grouped: dict[tuple[int, float], list[Mapping[str, Any]]] = {}
    for observation in observations:
        key = (int(observation["frame_index"]), float(observation["timestamp_s"]))
        grouped.setdefault(key, []).append(observation)

    reports: list[dict[str, Any]] = []
    for (frame_index, timestamp_s), frame_observations in sorted(grouped.items()):
        tracks: list[dict[str, Any]] = []
        for observation in frame_observations:
            tracker_id = int(observation["tracker_id"])
            class_id = int(observation["class_id"])
            world_point = observation["world_point"]
            if not isinstance(world_point, (list, tuple)) or len(world_point) != 2:
                raise ValueError("observation world_point must contain x and y")
            world_x, world_y = float(world_point[0]), float(world_point[1])
            estimator.update(
                tracker_id,
                (world_x, world_y),
                timestamp_s,
                motion_profile=router.route_class(class_id),
                detection_confidence=float(observation.get("detection_confidence", 1.0)),
                measurement_confidence=float(observation.get("calibration_quality", 1.0)),
                measurement_source="cached_world_observation",
            )
            record = estimator.get_record(tracker_id)
            track = asdict(record) if record is not None else {}
            track.update(
                {
                    "tracker_id": tracker_id,
                    "class_id": class_id,
                    "class_name": str(observation.get("class_name") or class_id),
                    # The event extractor uses bbox bottom-center; here it represents world x/y.
                    "xyxy": [world_x - 0.5, world_y - 1.0, world_x + 0.5, world_y],
                    "ground_x_m": world_x,
                    "ground_y_m": world_y,
                    "lane_id": observation.get("lane_id"),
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

    if profile.name == "full":
        reports = TrajectoryReconstructor().reconstruct_reports(
            reports,
            experiment_profile=profile,
        )
    line = MeasurementLine(*measurement_line)
    events = predicted_crossing_events_from_frame_reports(
        reports,
        clip=clip,
        camera_id=camera_id,
        lines=[line],
    )
    return events, reports
