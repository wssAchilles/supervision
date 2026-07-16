from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)

_CLOUD_COPY_SUFFIX = re.compile(r"\s*(?:（\s*副本(?:\s*\d+)?\s*）|\(\s*副本(?:\s*\d+)?\s*\))\s*$")
_ROAD_VEHICLE_CLASSES = frozenset({"bus", "car", "truck", "van", "vehicle"})
_MOTORCYCLE_CLASSES = frozenset({"motorbike", "motorcycle"})


def canonicalize_utfpr_clip(clip: str) -> str:
    """Remove explicit cloud-copy suffixes without rewriting ordinary parentheses."""
    clip = _nonempty(clip, "clip")
    suffix = Path(clip).suffix
    stem = clip[: -len(suffix)] if suffix else clip
    return f"{_CLOUD_COPY_SUFFIX.sub('', stem)}{suffix}"


class UTFPRSpeedAdapter:
    """Convert official UTFPR XML annotations into inductive-loop truth events.

    The XML ``radar`` names are retained as legacy schema labels only.
    """

    def load_ground_truth(
        self,
        path: Path,
        *,
        set_id: str,
        clip: str,
    ) -> list[SpeedGroundTruthEvent]:
        set_id = _nonempty(set_id, "set_id")
        clip = canonicalize_utfpr_clip(clip)
        root = _parse_root(path)
        gtruth = root.find("gtruth")
        if gtruth is None:
            raise ValueError("UTFPR XML must contain a gtruth element")

        events: list[SpeedGroundTruthEvent] = []
        raw_identities: set[
            tuple[
                str,
                int,
                int,
                str,
                float,
                str,
            ]
        ] = set()
        for ordinal, vehicle in enumerate(gtruth.findall("vehicle"), start=1):
            has_plate = _boolean(_attribute(vehicle, "plate"), "plate")
            if not has_plate:
                continue
            if not _boolean(_attribute(vehicle, "radar"), "radar"):
                continue
            if _boolean(_attribute(vehicle, "sema"), "sema"):
                continue

            legacy_radar = vehicle.find("radar")
            if legacy_radar is None:
                continue
            speed = _legal_loop_speed(legacy_radar)
            if speed is None:
                continue

            iframe = _nonnegative_int(_attribute(vehicle, "iframe"), "iframe")
            lane = _nonempty(_attribute(vehicle, "lane"), "lane")
            motorcycle = _boolean(_attribute(vehicle, "moto"), "moto")
            region = vehicle.find("region")
            if region is None:
                raise ValueError(f"eligible vehicle {ordinal} has no region element")
            frame_start = _nonnegative_int(
                _attribute(legacy_radar, "frame_start"),
                "frame_start",
            )
            frame_end = _nonnegative_int(
                _attribute(legacy_radar, "frame_end"),
                "frame_end",
            )
            if frame_end <= frame_start:
                raise ValueError(
                    "frame_end must be greater than frame_start for an annotation window"
                )
            anchor_bbox = _region_bbox(region)
            class_name = "motorcycle" if motorcycle else "vehicle"
            raw_identity = (
                clip,
                frame_start,
                frame_end,
                lane,
                speed,
                class_name,
            )
            if raw_identity in raw_identities:
                raise ValueError(f"duplicate UTFPR raw measurement at vehicle {ordinal}")
            raw_identities.add(raw_identity)

            measurement_id = f"{set_id}:{clip}:{ordinal:06d}"
            events.append(
                SpeedGroundTruthEvent(
                    dataset_id="utfpr",
                    clip=clip,
                    camera_id=f"utfpr_{set_id.lower()}",
                    measurement_id=measurement_id,
                    measurement_line="utfpr_annotation_window",
                    gt_speed_kmh=speed,
                    source="utfpr_inductive_loop",
                    confidence=1.0,
                    frame_index=iframe,
                    lane_id=lane,
                    class_name=class_name,
                    frame_start=frame_start,
                    frame_end=frame_end,
                    anchor_bbox_xyxy=anchor_bbox,
                    eligible_group=set_id,
                )
            )

        return sorted(
            events,
            key=lambda event: (int(event.frame_index or 0), event.measurement_id),
        )


def build_utfpr_associations(
    truth_events: Iterable[SpeedGroundTruthEvent],
    observations: Iterable[Mapping[str, Any]],
    *,
    min_anchor_coverage: float,
    ambiguity_coverage_margin: float,
) -> list[GroundTruthAssociation]:
    """Associate UTFPR plate-region anchors with profile-independent vehicle tracks."""
    if not 0.0 <= min_anchor_coverage <= 1.0:
        raise ValueError("min_anchor_coverage must be between 0 and 1")
    if not 0.0 <= ambiguity_coverage_margin <= 1.0:
        raise ValueError("ambiguity_coverage_margin must be between 0 and 1")

    truths = list(truth_events)
    identities = {(truth.clip, truth.camera_id) for truth in truths}
    if len(identities) > 1:
        raise ValueError("UTFPR associations require one clip and camera per observation cache")
    rows = list(observations)
    by_frame: dict[int, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_frame.setdefault(int(row["frame_index"]), []).append(row)

    associations: list[GroundTruthAssociation] = []
    for truth in truths:
        if (
            truth.frame_index is None
            or truth.frame_start is None
            or truth.frame_end is None
            or truth.anchor_bbox_xyxy is None
        ):
            raise ValueError(
                "UTFPR association truth requires anchor bbox and annotation interval"
            )
        anchor_bbox = list(truth.anchor_bbox_xyxy)
        candidate_coverages: dict[int, float] = {}
        for row in by_frame.get(truth.frame_index, []):
            if not _class_compatible(truth.class_name, row.get("class_name")):
                continue
            tracker_id = int(row["tracker_id"])
            bbox = _observation_bbox(row)
            candidate_coverages[tracker_id] = max(
                candidate_coverages.get(tracker_id, 0.0),
                _anchor_coverage(anchor_bbox, bbox),
            )
        ranked = sorted(candidate_coverages.items(), key=lambda item: (-item[1], item[0]))
        if not ranked:
            associations.append(
                _excluded_association(
                    truth,
                    reason="no_compatible_anchor_candidate",
                    spatial_compatible=False,
                )
            )
            continue
        tracker_id, top_coverage = ranked[0]
        if top_coverage < min_anchor_coverage:
            associations.append(
                _excluded_association(
                    truth,
                    reason="anchor_coverage_below_threshold",
                    spatial_compatible=False,
                )
            )
            continue
        if (
            len(ranked) > 1
            and top_coverage <= ranked[1][1] + ambiguity_coverage_margin
        ):
            associations.append(
                GroundTruthAssociation(
                    dataset_id=truth.dataset_id,
                    clip=truth.clip,
                    camera_id=truth.camera_id,
                    measurement_id=truth.measurement_id,
                    status=AssociationStatus.AMBIGUOUS,
                    spatial_compatible=True,
                    exclusion_reason="ambiguous_anchor_coverage",
                )
            )
            continue

        overlap_frames = {
            int(row["frame_index"])
            for row in rows
            if int(row["tracker_id"]) == tracker_id
            and truth.frame_start <= int(row["frame_index"]) <= truth.frame_end
        }
        if not overlap_frames:
            associations.append(
                _excluded_association(
                    truth,
                    reason="no_temporal_overlap",
                    spatial_compatible=True,
                    temporal_overlap_frames=0,
                )
            )
            continue
        associations.append(
            GroundTruthAssociation(
                dataset_id=truth.dataset_id,
                clip=truth.clip,
                camera_id=truth.camera_id,
                measurement_id=truth.measurement_id,
                status=AssociationStatus.ASSOCIATED,
                tracker_id=tracker_id,
                spatial_compatible=True,
                temporal_overlap_frames=len(overlap_frames),
            )
        )
    tracker_counts = Counter(
        item.tracker_id
        for item in associations
        if item.status is AssociationStatus.ASSOCIATED
    )
    shared_trackers = {
        tracker_id
        for tracker_id, count in tracker_counts.items()
        if tracker_id is not None and count > 1
    }
    associations = [
        GroundTruthAssociation(
            dataset_id=item.dataset_id,
            clip=item.clip,
            camera_id=item.camera_id,
            measurement_id=item.measurement_id,
            status=AssociationStatus.AMBIGUOUS,
            spatial_compatible=True,
            temporal_overlap_frames=item.temporal_overlap_frames,
            exclusion_reason="shared_tracker_conflict",
        )
        if item.tracker_id in shared_trackers
        else item
        for item in associations
    ]
    return sorted(
        associations,
        key=lambda item: (item.clip, item.camera_id, item.measurement_id),
    )


def _parse_root(path: Path) -> ET.Element:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"invalid UTFPR XML: {path}") from exc
    if root.tag != "GroundTruthRoot":
        raise ValueError("UTFPR XML root must be GroundTruthRoot")
    return root


def _observation_bbox(row: Mapping[str, Any]) -> list[float]:
    bbox = row.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("observation bbox must contain four coordinates")
    coordinates = [float(value) for value in bbox]
    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError("observation bbox coordinates must be finite")
    return coordinates


def _anchor_coverage(anchor_bbox: list[float], vehicle_bbox: list[float]) -> float:
    anchor_x1, anchor_y1, anchor_x2, anchor_y2 = anchor_bbox
    vehicle_x1, vehicle_y1, vehicle_x2, vehicle_y2 = vehicle_bbox
    anchor_area = (anchor_x2 - anchor_x1) * (anchor_y2 - anchor_y1)
    if anchor_area <= 0.0:
        raise ValueError("UTFPR plate-region anchor must have positive area")
    intersection_width = max(
        0.0,
        min(anchor_x2, vehicle_x2) - max(anchor_x1, vehicle_x1),
    )
    intersection_height = max(
        0.0,
        min(anchor_y2, vehicle_y2) - max(anchor_y1, vehicle_y1),
    )
    return intersection_width * intersection_height / anchor_area


def _class_compatible(truth_class: str, observed_class: Any) -> bool:
    observed = str(observed_class or "").strip().casefold()
    if truth_class.casefold() == "motorcycle":
        return observed in _MOTORCYCLE_CLASSES
    return observed in _ROAD_VEHICLE_CLASSES


def _excluded_association(
    truth: SpeedGroundTruthEvent,
    *,
    reason: str,
    spatial_compatible: bool,
    temporal_overlap_frames: int | None = None,
) -> GroundTruthAssociation:
    return GroundTruthAssociation(
        dataset_id=truth.dataset_id,
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_id=truth.measurement_id,
        status=AssociationStatus.UNMATCHED,
        spatial_compatible=spatial_compatible,
        temporal_overlap_frames=temporal_overlap_frames,
        exclusion_reason=reason,
    )


def _attribute(element: ET.Element, name: str) -> str:
    value = element.get(name)
    if value is None:
        raise ValueError(f"UTFPR XML element is missing {name} attribute")
    return value


def _boolean(value: str, field: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"{field} must be True or False")


def _nonempty(value: str, field: str) -> str:
    if not value.strip():
        raise ValueError(f"{field} must not be empty")
    return value


def _nonnegative_int(value: str, field: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer") from exc
    if number < 0:
        raise ValueError(f"{field} must be non-negative")
    return number


def _positive_float(value: float, field: str) -> float:
    number = _finite_float(value, field)
    if number <= 0:
        raise ValueError(f"{field} must be positive")
    return number


def _legal_loop_speed(legacy_radar: ET.Element) -> float | None:
    value = legacy_radar.get("speed")
    if value is None:
        return None
    try:
        speed = float(value)
    except ValueError:
        return None
    return speed if math.isfinite(speed) and speed >= 0 else None


def _finite_float(value: str | float | int, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _region_bbox(region: ET.Element) -> tuple[float, float, float, float]:
    x = _finite_float(_attribute(region, "x"), "region x")
    y = _finite_float(_attribute(region, "y"), "region y")
    width = _positive_float(_finite_float(_attribute(region, "w"), "region w"), "region w")
    height = _positive_float(
        _finite_float(_attribute(region, "h"), "region h"),
        "region h",
    )
    return (x, y, x + width, y + height)
