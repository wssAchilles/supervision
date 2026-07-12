from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn, cast

LegacySchemaKind = Literal["projected_only", "camera_3d", "lidar_3d"]
CoordinateMode = Literal["normalized", "pixel"]

_CORNER_NAMES = (
    "bottom_left_front",
    "bottom_left_back",
    "bottom_right_back",
    "bottom_right_front",
    "top_left_front",
    "top_left_back",
    "top_right_back",
    "top_right_front",
)
_SUBSET = re.compile(r"R([01])_S\d+")
_ALLOWED_METRICS = ("detection_coverage", "id_continuity", "rejection_rate")


@dataclass(frozen=True)
class LegacyLabel:
    object_id: int | str | None
    category: str
    projected_corners_px: Mapping[str, tuple[float, float]]


@dataclass(frozen=True)
class LegacyFrame:
    release: str
    subset: str
    sensor_id: str
    schema_kind: LegacySchemaKind
    coordinate_mode: CoordinateMode
    timestamp_s: float
    media_name: str
    media_path: Path | None
    labels: tuple[LegacyLabel, ...]
    no_speed_ground_truth: bool = True


@dataclass(frozen=True)
class LegacyAuditRow:
    release: str
    subset: str
    sensor_id: str
    schema_kind: LegacySchemaKind
    coordinate_mode: CoordinateMode
    timestamp_s: float
    label_count: int
    detection_coverage: float
    id_continuity: float | None
    rejected: bool
    exclusion_reasons: tuple[str, ...]
    no_speed_ground_truth: bool = True


def classify_legacy_schema(payload: Mapping[str, Any]) -> LegacySchemaKind:
    if "openlabel" in payload:
        raise ValueError("TUMTraf R0/R1 legacy JSON must not contain OpenLABEL")
    labels = payload.get("labels")
    if not isinstance(labels, list):
        raise ValueError("TUMTraf R0/R1 legacy JSON must contain top-level labels")
    image_name = payload.get("image_file_name")
    point_cloud_name = payload.get("point_cloud_file_name")
    has_image = isinstance(image_name, str) and bool(image_name)
    has_point_cloud = isinstance(point_cloud_name, str) and bool(point_cloud_name)
    if has_image == has_point_cloud:
        raise ValueError("legacy JSON must contain exactly one media file name")

    label_shapes: set[bool] = set()
    for raw_label in labels:
        label = _mapping(raw_label, "legacy label")
        has_box3d = "box3d" in label
        label_shapes.add(has_box3d)
        if has_image and "box3d_projected" not in label:
            raise ValueError("legacy image labels must contain box3d_projected")
        if has_box3d:
            _validate_box3d(label.get("box3d"))
        if has_point_cloud and not has_box3d:
            raise ValueError("legacy LiDAR labels must contain box3d")
    if len(label_shapes) > 1:
        raise ValueError("mixed legacy label schemas are not allowed")
    if has_point_cloud:
        return "lidar_3d"
    return "camera_3d" if label_shapes == {True} else "projected_only"


def load_legacy_frame(
    path: Path,
    *,
    release: str,
    subset: str,
    sensor_id: str,
    coordinate_mode: str,
    image_size: tuple[int, int],
    available_media: Sequence[Path],
) -> LegacyFrame:
    mode = _validate_release_config(release, subset, coordinate_mode)
    width, height = _image_size(image_size)
    payload = _load_json(path)
    schema_kind = classify_legacy_schema(payload)
    timestamp_s = _timestamp(payload)
    media_field = "point_cloud_file_name" if schema_kind == "lidar_3d" else "image_file_name"
    media_name = _nonempty_string(payload.get(media_field), media_field)
    media_path = _resolve_media(media_name, available_media, image=schema_kind != "lidar_3d")
    labels = _parse_labels(payload["labels"], mode, width, height)
    return LegacyFrame(
        release=release,
        subset=subset,
        sensor_id=_nonempty_string(sensor_id, "sensor_id"),
        schema_kind=schema_kind,
        coordinate_mode=mode,
        timestamp_s=timestamp_s,
        media_name=media_name,
        media_path=media_path,
        labels=labels,
    )


def audit_legacy_sequence(frames: Sequence[LegacyFrame]) -> tuple[LegacyAuditRow, ...]:
    previous: dict[tuple[str, str, str], LegacyFrame] = {}
    rows: list[LegacyAuditRow] = []
    for frame in sorted(frames, key=lambda item: item.timestamp_s):
        reasons = _descriptive_exclusions(frame)
        stable_id_missing = "stable_object_id_missing" in reasons
        rejected = "r0_s2_sensor_conflict" in reasons or stable_id_missing
        sequence_key = (frame.release, frame.subset, frame.sensor_id)
        prior = previous.get(sequence_key)
        continuity: float | None = None
        if prior is not None:
            delta_s = frame.timestamp_s - prior.timestamp_s
            if delta_s <= 0:
                reasons.append("non_increasing_timestamp")
                rejected = True
                continuity = 0.0
            elif delta_s > 0.2 + 1e-12:
                reasons.append("timestamp_gap_exceeds_0_2s")
                rejected = True
                continuity = 0.0
            else:
                continuity = _id_continuity(prior, frame)
        if stable_id_missing:
            continuity = None
        else:
            previous[sequence_key] = frame
        rows.append(
            LegacyAuditRow(
                release=frame.release,
                subset=frame.subset,
                sensor_id=frame.sensor_id,
                schema_kind=frame.schema_kind,
                coordinate_mode=frame.coordinate_mode,
                timestamp_s=frame.timestamp_s,
                label_count=len(frame.labels),
                detection_coverage=1.0 if frame.labels else 0.0,
                id_continuity=continuity,
                rejected=rejected,
                exclusion_reasons=tuple(reasons),
            )
        )
    return tuple(rows)


def summarize_legacy_audit(
    rows: Sequence[LegacyAuditRow],
    *,
    metrics: Sequence[str] = _ALLOWED_METRICS,
) -> dict[str, bool | float | dict[str, int]]:
    requested = tuple(metrics)
    forbidden = [metric for metric in requested if metric not in _ALLOWED_METRICS]
    if forbidden:
        raise ValueError(
            "TUMTraf R0/R1 has no speed ground truth; "
            f"metric requests are forbidden: {', '.join(forbidden)}"
        )

    result: dict[str, bool | float | dict[str, int]] = {
        "no_speed_ground_truth": True,
        "coordinate_mode_counts": dict(Counter(row.coordinate_mode for row in rows)),
        "schema_kind_counts": dict(Counter(row.schema_kind for row in rows)),
    }
    if "detection_coverage" in requested:
        result["detection_coverage"] = _mean([row.detection_coverage for row in rows])
    if "id_continuity" in requested:
        result["id_continuity"] = _mean(
            [row.id_continuity for row in rows if row.id_continuity is not None]
        )
    if "rejection_rate" in requested:
        result["rejection_rate"] = (
            sum(1 for row in rows if row.rejected) / len(rows) if rows else 0.0
        )
    return result


def build_speed_ground_truth_events(frames: Sequence[LegacyFrame]) -> NoReturn:
    del frames
    raise ValueError("SpeedGroundTruthEvent generation is forbidden for TUMTraf R0/R1")


def _validate_release_config(
    release: str,
    subset: str,
    coordinate_mode: str,
) -> CoordinateMode:
    match = _SUBSET.fullmatch(subset)
    if release not in {"R0", "R1"} or match is None or subset[:2] != release:
        raise ValueError("legacy TUMTraf release/subset must be R0 or R1")
    expected = "normalized" if release == "R0" else "pixel"
    if coordinate_mode != expected:
        raise ValueError(f"{release} requires {expected} coordinate_mode")
    return cast(CoordinateMode, coordinate_mode)


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid TUMTraf legacy JSON: {path}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("TUMTraf legacy JSON must contain an object")
    return payload


def _timestamp(payload: Mapping[str, Any]) -> float:
    seconds = payload.get("timestamp_secs")
    nanoseconds = payload.get("timestamp_nsecs")
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int)
        or isinstance(nanoseconds, bool)
        or not isinstance(nanoseconds, int)
    ):
        raise ValueError("timestamp_secs and timestamp_nsecs must be integers")
    if seconds < 0 or not 0 <= nanoseconds < 1_000_000_000:
        raise ValueError("invalid legacy timestamp")
    return seconds + nanoseconds / 1_000_000_000


def _resolve_media(
    media_name: str,
    available_media: Sequence[Path],
    *,
    image: bool,
) -> Path | None:
    if not available_media and not image:
        return None
    requested = Path(media_name)
    candidates = []
    for path in available_media:
        if not path.is_file():
            continue
        if path.stem != requested.stem:
            continue
        if image and path.suffix.lower() != ".png":
            continue
        if not image and path.suffix.lower() != requested.suffix.lower():
            continue
        candidates.append(path)
    if not candidates:
        raise ValueError(f"legacy media file not found for label: {media_name}")
    if len(candidates) != 1:
        raise ValueError(f"legacy media mapping is ambiguous for label: {media_name}")
    return candidates[0]


def _parse_labels(
    raw_labels: list[Any],
    coordinate_mode: CoordinateMode,
    width: int,
    height: int,
) -> tuple[LegacyLabel, ...]:
    labels: list[LegacyLabel] = []
    for raw_label in raw_labels:
        label = _mapping(raw_label, "legacy label")
        corners: dict[str, tuple[float, float]] = {}
        if "box3d_projected" in label:
            raw_corners = _mapping(label.get("box3d_projected"), "box3d_projected")
            if set(raw_corners) != set(_CORNER_NAMES):
                raise ValueError("box3d_projected must contain the eight official corners")
            for name in _CORNER_NAMES:
                x, y = _point(raw_corners[name], f"box3d_projected.{name}")
                if coordinate_mode == "normalized":
                    x, y = x * width, y * height
                corners[name] = (x, y)
        labels.append(
            LegacyLabel(
                object_id=_label_id(label),
                category=_nonempty_string(label.get("category"), "label category"),
                projected_corners_px=corners,
            )
        )
    return tuple(labels)


def _validate_box3d(value: Any) -> None:
    box3d = _mapping(value, "box3d")
    official_fields = {
        "dimension": {"length", "width", "height"},
        "location": {"x", "y", "z"},
        "orientation": {"rotationYaw"},
    }
    for field, expected in official_fields.items():
        values = _mapping(box3d.get(field), f"box3d.{field}")
        if not values:
            raise ValueError(f"box3d.{field} must be a non-empty object")
        if set(values) != expected:
            raise ValueError(f"box3d.{field} must contain exactly the official fields")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in values.values()
        ):
            raise ValueError(f"box3d.{field} values must be finite numeric values")


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _nonempty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _point(value: Any, field: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} must be an [x, y] pair")
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float)) for item in value
    ):
        raise ValueError(f"{field} values must be numeric")
    x, y = float(value[0]), float(value[1])
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError(f"{field} values must be finite")
    return x, y


def _label_id(label: Mapping[str, Any]) -> int | str | None:
    values = []
    for field in ("id", "track_id", "uuid"):
        value = label.get(field)
        if value is None or isinstance(value, str) and not value.strip():
            continue
        values.append(value)
    if not values:
        return None
    if any(isinstance(value, bool) or not isinstance(value, (int, str)) for value in values):
        raise ValueError("legacy label id must be an integer or string")
    if len(set(values)) > 1:
        raise ValueError("legacy label id fields conflict")
    return cast(int | str, values[0])


def _image_size(value: tuple[int, int]) -> tuple[int, int]:
    if len(value) != 2 or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise ValueError("image_size must be a (width, height) integer tuple")
    if value[0] <= 0 or value[1] <= 0:
        raise ValueError("image_size values must be positive")
    return value


def _descriptive_exclusions(frame: LegacyFrame) -> list[str]:
    reasons = ["world_coordinates_missing"]
    if frame.schema_kind == "lidar_3d":
        reasons.append("camera_frame_missing")
    if frame.subset == "R0_S2":
        configured_direction = _sensor_direction(frame.sensor_id)
        media_direction = _sensor_direction(frame.media_name)
        if (
            configured_direction is not None
            and media_direction is not None
            and configured_direction != media_direction
        ):
            reasons.append("r0_s2_sensor_conflict")
    if any(label.object_id is None for label in frame.labels):
        reasons.append("stable_object_id_missing")
    return reasons


def _sensor_direction(value: str) -> str | None:
    for token in value.lower().split("_"):
        if token == "north":
            return "north"
        if token.startswith("south"):
            return "south"
    return None


def _id_continuity(previous: LegacyFrame, current: LegacyFrame) -> float:
    previous_ids = {label.object_id for label in previous.labels if label.object_id is not None}
    current_ids = {label.object_id for label in current.labels if label.object_id is not None}
    if not current_ids:
        return 0.0
    return len(previous_ids & current_ids) / len(current_ids)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
