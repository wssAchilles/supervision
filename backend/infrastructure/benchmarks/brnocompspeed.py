from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from domain.speed.evidence import SpeedGroundTruthEvent


@dataclass(frozen=True)
class BenchmarkCamera:
    location_id: str
    camera_id: str
    split: str
    video_path: Path
    ground_truth_path: Path
    start_s: float = 0.0
    end_s: float = 360.0


class BrnoCompSpeedAdapter:
    """Read the official ``gt_data.pkl`` dictionary into stable truth events."""

    def load_ground_truth(
        self,
        path: Path,
        *,
        session_id: str,
        camera_id: str,
        clip: str,
        start_s: float = 0.0,
        end_s: float | None = None,
    ) -> list[SpeedGroundTruthEvent]:
        payload = self._load_payload(path)
        fps = _positive_float(payload.get("fps"), "fps")
        cars = payload.get("cars")
        if not isinstance(cars, list):
            raise ValueError("ground-truth payload has no cars list")

        events: list[SpeedGroundTruthEvent] = []
        for raw_car in cars:
            if not isinstance(raw_car, Mapping) or not bool(raw_car.get("valid", True)):
                continue
            intersections = raw_car.get("intersections")
            if not isinstance(intersections, list) or not intersections:
                continue
            final_intersection = intersections[-1]
            if not isinstance(final_intersection, Mapping):
                continue
            timestamp_s = _finite_float(final_intersection.get("videoTime"), "videoTime")
            if timestamp_s < start_s or (end_s is not None and timestamp_s > end_s):
                continue
            car_id = int(raw_car["carId"])
            events.append(
                SpeedGroundTruthEvent(
                    dataset_id="brnocompspeed",
                    clip=clip,
                    camera_id=f"{session_id}_{camera_id}",
                    measurement_id=f"{session_id}:{camera_id}:{car_id}",
                    measurement_line="exit",
                    lane_id=_lane_id(raw_car.get("laneIndex")),
                    timestamp_s=timestamp_s,
                    frame_index=round(timestamp_s * fps),
                    class_name="vehicle",
                    gt_speed_kmh=_positive_float(raw_car.get("speed"), "speed", allow_zero=True),
                    source="brnocompspeed_optical_gate_lidar",
                    confidence=1.0,
                )
            )
        return sorted(
            events,
            key=lambda event: (float(event.timestamp_s or 0.0), event.measurement_id),
        )

    def load_exit_measurement_line(
        self,
        path: Path,
        *,
        width: float = 1920.0,
        height: float = 1080.0,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        lines = self._load_payload(path).get("measurementLines")
        if not isinstance(lines, list) or not lines:
            raise ValueError("ground-truth payload has no measurement lines")
        line = lines[0]
        if not isinstance(line, (list, tuple)) or len(line) != 3:
            raise ValueError("invalid BrnoCompSpeed measurement line")
        a, b, c = (float(value) for value in line)
        points: list[tuple[float, float]] = []
        if abs(b) > 1e-12:
            points.extend(((0.0, -c / b), (width, -(a * width + c) / b)))
        if abs(a) > 1e-12:
            points.extend(((-c / a, 0.0), (-(b * height + c) / a, height)))
        visible: list[tuple[float, float]] = []
        for x, y in points:
            point = (round(x, 9), round(y, 9))
            if 0.0 <= x <= width and 0.0 <= y <= height and point not in visible:
                visible.append(point)
        if len(visible) != 2:
            raise ValueError("measurement line does not cross the video frame twice")
        return visible[0], visible[1]

    @staticmethod
    def _load_payload(path: Path) -> Mapping[str, Any]:
        if path.name != "gt_data.pkl":
            raise ValueError("BrnoCompSpeed ground truth must be named gt_data.pkl")
        with path.open("rb") as handle:
            # The official file is a Python 2 pickle distributed by the dataset authors.
            payload = pickle.load(handle, encoding="latin1")  # noqa: S301
        if not isinstance(payload, Mapping):
            raise ValueError("invalid BrnoCompSpeed ground-truth payload")
        return payload


def validate_location_splits(cameras: list[BenchmarkCamera]) -> None:
    location_splits: dict[str, set[str]] = {}
    for camera in cameras:
        if camera.split not in {"dev", "validation", "test"}:
            raise ValueError(f"invalid benchmark split: {camera.split}")
        location_splits.setdefault(camera.location_id, set()).add(camera.split)
    leaked = sorted(location for location, splits in location_splits.items() if len(splits) > 1)
    if leaked:
        raise ValueError(f"location leakage across splits: {', '.join(leaked)}")


def _lane_id(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (set, list, tuple)):
        return "|".join(str(item) for item in sorted(value)) if value else None
    return str(value)


def _positive_float(value: Any, field: str, *, allow_zero: bool = False) -> float:
    number = _finite_float(value, field)
    if number < 0 or (number == 0 and not allow_zero):
        raise ValueError(f"{field} must be positive")
    return number


def _finite_float(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if number != number or number in {float("inf"), float("-inf")}:
        raise ValueError(f"{field} must be finite")
    return number
