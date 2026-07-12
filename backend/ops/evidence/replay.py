from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from statistics import median
from typing import Any

import numpy as np
from domain.motion.router import MotionRouter
from domain.speed.estimator import SpeedEstimator
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    MatchStatus,
    MeasurementLine,
    PredictedCrossingEvent,
    SpeedExperimentProfile,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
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
    measurement_line: tuple[str, tuple[float, float], tuple[float, float]] | None,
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
    events: list[PredictedCrossingEvent] = []
    if measurement_line is not None:
        line = MeasurementLine(*measurement_line)
        events = predicted_crossing_events_from_frame_reports(
            reports,
            clip=clip,
            camera_id=camera_id,
            lines=[line],
        )
    return events, reports


def build_interval_matches(
    truth_events: Iterable[SpeedGroundTruthEvent],
    associations: Iterable[GroundTruthAssociation],
    frame_reports: Iterable[Mapping[str, Any]],
    *,
    run_id: str,
) -> list[SpeedGroundTruthMatch]:
    """Aggregate profile speeds inside frozen evaluation/aggregation windows."""
    truths = sorted(
        truth_events,
        key=lambda item: (item.clip, item.camera_id, item.measurement_id),
    )
    association_by_key = validate_interval_association_coverage(truths, associations)
    reports = list(frame_reports)
    tracklet_graph = _tracklet_graph(reports)
    matches: list[SpeedGroundTruthMatch] = []
    for truth in truths:
        if truth.frame_start is None or truth.frame_end is None:
            raise ValueError("interval matching requires frame_start and frame_end")
        association = association_by_key[_truth_key(truth)]
        if association.status is not AssociationStatus.ASSOCIATED:
            matches.append(
                _excluded_interval_match(
                    truth,
                    association,
                    run_id=run_id,
                    status=(
                        MatchStatus.AMBIGUOUS
                        if association.status is AssociationStatus.AMBIGUOUS
                        else MatchStatus.UNMATCHED_TRUTH
                    ),
                    reason=association.exclusion_reason or "association_excluded",
                )
            )
            continue

        assert association.tracker_id is not None
        tracker_ids = _connected_tracklets(association.tracker_id, tracklet_graph)
        samples_by_frame: dict[int, list[Mapping[str, Any]]] = {}
        for report in reports:
            frame_index = int(report["frame_index"])
            if not truth.frame_start <= frame_index <= truth.frame_end:
                continue
            for track in report.get("active_tracks", []):
                tracker_id = int(track["tracker_id"])
                if tracker_id not in tracker_ids or track.get("physics_valid") is not True:
                    continue
                if _finite_number(track.get("speed_kmh")) is None:
                    continue
                samples_by_frame.setdefault(frame_index, []).append(track)
        if not samples_by_frame:
            matches.append(
                _excluded_interval_match(
                    truth,
                    association,
                    run_id=run_id,
                    status=MatchStatus.UNMATCHED_TRUTH,
                    reason="no_valid_speed_in_window",
                )
            )
            continue

        frame_speeds = {
            frame_index: median(
                float(track["speed_kmh"])
                for track in tracks
                if _finite_number(track.get("speed_kmh")) is not None
            )
            for frame_index, tracks in samples_by_frame.items()
        }
        matches.append(
            SpeedGroundTruthMatch(
                run_id=run_id,
                status=MatchStatus.MATCHED,
                clip=truth.clip,
                camera_id=truth.camera_id,
                measurement_line=truth.measurement_line,
                measurement_id=truth.measurement_id,
                tracker_id=association.tracker_id,
                gt_speed_kmh=truth.gt_speed_kmh,
                predicted_speed_kmh=float(median(frame_speeds.values())),
                class_name=truth.class_name,
                lane_id=truth.lane_id,
                truth_frame_index=truth.frame_index,
                speed_uncertainty_kmh=_median_report_field(
                    samples_by_frame,
                    "speed_uncertainty_kmh",
                ),
                speed_confidence=_median_report_field(
                    samples_by_frame,
                    "speed_confidence",
                ),
                distance_band=_majority_report_field(samples_by_frame, "distance_band"),
                occlusion_band=_majority_report_field(samples_by_frame, "occlusion_band"),
                eligible_group=truth.eligible_group,
            )
        )
    return matches


def validate_interval_association_coverage(
    truths: Iterable[SpeedGroundTruthEvent],
    associations: Iterable[GroundTruthAssociation],
) -> dict[tuple[str, str, str, str], GroundTruthAssociation]:
    truth_list = list(truths)
    association_list = list(associations)
    truth_keys = [_truth_key(truth) for truth in truth_list]
    association_keys = [_association_key(item) for item in association_list]
    if len(set(truth_keys)) != len(truth_keys):
        raise ValueError("duplicate interval truth key")
    if len(set(association_keys)) != len(association_keys):
        raise ValueError("duplicate interval association key")
    missing = sorted(set(truth_keys) - set(association_keys))
    extra = sorted(set(association_keys) - set(truth_keys))
    if missing or extra:
        raise ValueError(
            f"association coverage mismatch: missing={len(missing)}, extra={len(extra)}"
        )
    associated_tracker_ids = [
        item.tracker_id
        for item in association_list
        if item.status is AssociationStatus.ASSOCIATED
    ]
    if len(set(associated_tracker_ids)) != len(associated_tracker_ids):
        raise ValueError("associated tracker_id must be one-to-one")
    return dict(zip(association_keys, association_list, strict=True))


def _truth_key(truth: SpeedGroundTruthEvent) -> tuple[str, str, str, str]:
    return (truth.dataset_id, truth.clip, truth.camera_id, truth.measurement_id)


def _association_key(association: GroundTruthAssociation) -> tuple[str, str, str, str]:
    return (
        association.dataset_id,
        association.clip,
        association.camera_id,
        association.measurement_id,
    )


def _tracklet_graph(reports: Iterable[Mapping[str, Any]]) -> dict[int, set[int]]:
    graph: dict[int, set[int]] = {}
    for report in reports:
        for track in report.get("active_tracks", []):
            tracker_id = int(track["tracker_id"])
            graph.setdefault(tracker_id, set())
            parent = track.get("tracklet_parent_id")
            if parent is None:
                continue
            parent_id = int(parent)
            graph.setdefault(parent_id, set()).add(tracker_id)
            graph[tracker_id].add(parent_id)
    return graph


def _connected_tracklets(tracker_id: int, graph: Mapping[int, set[int]]) -> set[int]:
    connected = {tracker_id}
    pending = [tracker_id]
    while pending:
        current = pending.pop()
        for neighbor in graph.get(current, set()):
            if neighbor in connected:
                continue
            connected.add(neighbor)
            pending.append(neighbor)
    return connected


def _median_report_field(
    samples_by_frame: Mapping[int, list[Mapping[str, Any]]],
    field: str,
) -> float | None:
    frame_values: list[float] = []
    for tracks in samples_by_frame.values():
        values = [
            value
            for track in tracks
            if (value := _finite_number(track.get(field))) is not None
        ]
        if values:
            frame_values.append(float(median(values)))
    return float(median(frame_values)) if frame_values else None


def _majority_report_field(
    samples_by_frame: Mapping[int, list[Mapping[str, Any]]],
    field: str,
) -> str | None:
    frame_values: list[str] = []
    for tracks in samples_by_frame.values():
        values = [
            value
            for track in tracks
            if (value := _optional_text(track.get(field))) is not None
        ]
        if values:
            frame_values.append(_deterministic_mode(values))
    return _deterministic_mode(frame_values) if frame_values else None


def _deterministic_mode(values: Iterable[str]) -> str:
    counts = Counter(values)
    highest = max(counts.values())
    return min(value for value, count in counts.items() if count == highest)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _optional_text(value: Any) -> str | None:
    return str(value) if value is not None and str(value).strip() else None


def _excluded_interval_match(
    truth: SpeedGroundTruthEvent,
    association: GroundTruthAssociation,
    *,
    run_id: str,
    status: MatchStatus,
    reason: str,
) -> SpeedGroundTruthMatch:
    return SpeedGroundTruthMatch(
        run_id=run_id,
        status=status,
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_line=truth.measurement_line,
        measurement_id=truth.measurement_id,
        tracker_id=association.tracker_id,
        gt_speed_kmh=truth.gt_speed_kmh,
        class_name=truth.class_name,
        lane_id=truth.lane_id,
        truth_frame_index=truth.frame_index,
        exclusion_reason=reason,
        eligible_group=truth.eligible_group,
    )
