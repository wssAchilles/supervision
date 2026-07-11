from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from domain.speed.evidence import SpeedGroundTruthEvent

_CLOUD_COPY_SUFFIX = re.compile(r"\s*[（(]\s*副本(?:\s*\d+)?\s*[）)]\s*$")


def canonicalize_utfpr_clip(clip: str) -> str:
    """Remove explicit cloud-copy suffixes without rewriting ordinary parentheses."""
    clip = _nonempty(clip, "clip")
    suffix = Path(clip).suffix
    stem = clip[: -len(suffix)] if suffix else clip
    return f"{_CLOUD_COPY_SUFFIX.sub('', stem)}{suffix}"


class UTFPRSpeedAdapter:
    """Convert official UTFPR XML annotations into interval truth events."""

    def load_ground_truth(
        self,
        path: Path,
        *,
        set_id: str,
        clip: str,
        fps: float,
    ) -> list[SpeedGroundTruthEvent]:
        set_id = _nonempty(set_id, "set_id")
        clip = canonicalize_utfpr_clip(clip)
        _positive_float(fps, "fps")
        root = _parse_root(path)
        gtruth = root.find("gtruth")
        if gtruth is None:
            raise ValueError("UTFPR XML must contain a gtruth element")

        events: list[SpeedGroundTruthEvent] = []
        measurement_ids: set[str] = set()
        raw_identities: set[
            tuple[
                str,
                int,
                int,
                int,
                str,
                tuple[float, float, float, float],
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

            radar = vehicle.find("radar")
            if radar is None:
                continue
            speed = _legal_radar_speed(radar)
            if speed is None:
                continue

            iframe = _nonnegative_int(_attribute(vehicle, "iframe"), "iframe")
            lane = _nonempty(_attribute(vehicle, "lane"), "lane")
            motorcycle = _boolean(_attribute(vehicle, "moto"), "moto")
            region = vehicle.find("region")
            if region is None:
                raise ValueError(f"eligible vehicle {ordinal} has no region element")
            frame_start = _nonnegative_int(
                _attribute(radar, "frame_start"),
                "frame_start",
            )
            frame_end = _nonnegative_int(_attribute(radar, "frame_end"), "frame_end")
            if frame_end <= frame_start:
                raise ValueError("frame_end must be greater than frame_start for a radar window")
            anchor_bbox = _region_bbox(region)
            class_name = "motorcycle" if motorcycle else "vehicle"
            raw_identity = (
                clip,
                iframe,
                frame_start,
                frame_end,
                lane,
                anchor_bbox,
                speed,
                class_name,
            )
            if raw_identity in raw_identities:
                raise ValueError(f"duplicate UTFPR raw measurement at vehicle {ordinal}")
            raw_identities.add(raw_identity)

            measurement_id = f"{set_id}:{clip}:{ordinal:06d}"
            if measurement_id in measurement_ids:
                raise ValueError(f"duplicate UTFPR measurement_id: {measurement_id}")
            measurement_ids.add(measurement_id)

            events.append(
                SpeedGroundTruthEvent(
                    dataset_id="utfpr",
                    clip=clip,
                    camera_id=f"utfpr_{set_id.lower()}",
                    measurement_id=measurement_id,
                    measurement_line="radar_window",
                    gt_speed_kmh=speed,
                    source="utfpr_official_radar",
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


def _parse_root(path: Path) -> ET.Element:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise ValueError(f"invalid UTFPR XML: {path}") from exc
    if root.tag != "GroundTruthRoot":
        raise ValueError("UTFPR XML root must be GroundTruthRoot")
    return root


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


def _legal_radar_speed(radar: ET.Element) -> float | None:
    value = radar.get("speed")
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
