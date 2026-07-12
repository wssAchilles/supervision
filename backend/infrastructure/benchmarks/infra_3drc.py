from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

_TRANSFORM_KEYS = (
    "lidar_01_to_camera_01",
    "radar_01_to_camera_01",
    "lidar_01_to_ground",
    "radar_01_to_lidar_01",
)
_SCENE_18_ALIASES = {
    "lidar_01_to_camera_01": "lidar_01_01_to_camera_01",
    "lidar_01_to_ground": "lidar_01_01_to_ground",
    "radar_01_to_lidar_01": "radar_01_to_lidar_01_01",
}
_SCENE_ID = re.compile(r"(?:INFRA-3DRC_)?scene-(\d{2})")
_RADAR_FIELDS = (
    "index",
    "range",
    "azimuth_angle",
    "elevation_angle",
    "range_rate",
    "rcs",
    "x",
    "y",
    "z",
)
_RADAR_DTYPES = ("uint16",) + ("float32",) * 8
_CLAIM_SCOPE = "projection_coverage_sanity_only"
_MAX_SYNCHRONIZATION_DELTA_S = 0.05


@dataclass(frozen=True)
class InfraCalibration:
    lidar_to_camera: NDArray[np.float64]
    radar_to_camera: NDArray[np.float64]
    lidar_to_ground: NDArray[np.float64]
    radar_to_lidar: NDArray[np.float64]
    camera_matrix: NDArray[np.float64]
    distortion: NDArray[np.float64]
    provenance: Mapping[str, str]


@dataclass(frozen=True)
class TimedSensorFrame:
    sensor: str
    timestamp_s: float | Decimal
    path: Path

    def __post_init__(self) -> None:
        if self.sensor not in {"radar_01", "lidar_01"}:
            raise ValueError(f"unsupported INFRA-3DRC sensor: {self.sensor}")
        _decimal_number(self.timestamp_s, "sensor timestamp")


@dataclass(frozen=True)
class ProjectionRejection:
    index: int
    reason: str


@dataclass(frozen=True)
class ProjectionSanity:
    accepted_indices: tuple[int, ...]
    pixels: tuple[tuple[float, float], ...]
    rejections: tuple[ProjectionRejection, ...]
    coverage: float
    claim_scope: str = _CLAIM_SCOPE


@dataclass(frozen=True)
class InfraObject:
    image_id: int | str
    association_key: str
    det_id: int | str | None
    track_id: int | str | None
    bbox_xywh: tuple[float, float, float, float]
    radar_points_xyz: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class ObjectProjectionAudit:
    image_id: int | str
    association_key: str
    total_point_count: int
    projected_point_count: int
    projection_coverage: float
    rejection_reasons: tuple[str, ...]
    claim_scope: str = _CLAIM_SCOPE


@dataclass(frozen=True)
class InfraScene:
    scene_id: str
    root: Path
    location: str
    weather: str
    daylight: str


def load_calibration(path: Path, *, scene_id: str) -> InfraCalibration:
    payload = _load_json_object(path, "calibration")
    raw_entries = payload.get("calibration")
    if not isinstance(raw_entries, list):
        raise ValueError("INFRA-3DRC calibration JSON must contain a calibration list")

    entries: dict[str, Mapping[str, Any]] = {}
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, Mapping):
            raise ValueError("INFRA-3DRC calibration entries must be objects")
        name = raw_entry.get("calibration")
        if not isinstance(name, str) or not name:
            raise ValueError("INFRA-3DRC calibration entry has no calibration name")
        if name in entries:
            raise ValueError(f"duplicate INFRA-3DRC calibration: {name}")
        entries[name] = raw_entry

    canonical_scene_id = _canonical_scene_id(scene_id)
    provenance: dict[str, str] = {}
    transforms: dict[str, NDArray[np.float64]] = {}
    for name in _TRANSFORM_KEYS:
        source_name = name
        if source_name not in entries and canonical_scene_id == "scene-18":
            source_name = _SCENE_18_ALIASES.get(name, name)
        entry = entries.get(source_name)
        if entry is None:
            raise ValueError(f"missing INFRA-3DRC calibration: {name}")
        if entry.get("calibration_type") != "extrinsic":
            raise ValueError(f"{source_name} must be an extrinsic calibration")
        transforms[name] = _array(entry.get("T"), (3, 4), f"{source_name} T")
        provenance[name] = source_name

    camera = entries.get("camera_01")
    if camera is None:
        raise ValueError("missing INFRA-3DRC calibration: camera_01")
    if camera.get("calibration_type") != "intrinsic":
        raise ValueError("camera_01 must be an intrinsic calibration")
    camera_matrix = _array(camera.get("k"), (3, 3), "camera_01 k")
    distortion = _array(camera.get("D"), (5,), "camera_01 D", length_error="length 5")
    provenance["camera_01"] = "camera_01"

    return InfraCalibration(
        lidar_to_camera=transforms["lidar_01_to_camera_01"],
        radar_to_camera=transforms["radar_01_to_camera_01"],
        lidar_to_ground=transforms["lidar_01_to_ground"],
        radar_to_lidar=transforms["radar_01_to_lidar_01"],
        camera_matrix=camera_matrix,
        distortion=distortion,
        provenance=provenance,
    )


def load_scene_metadata(path: Path) -> Mapping[str, Any]:
    payload = _load_json_object(path, "scene")
    _required_string(payload, "description", "scene")
    if not isinstance(payload.get("info"), list):
        raise ValueError("scene must contain info as a list")
    total_frames_count = payload.get("total_frames_count")
    if (
        isinstance(total_frames_count, bool)
        or not isinstance(total_frames_count, int)
        or total_frames_count <= 0
    ):
        raise ValueError("scene total_frames_count must be a positive integer")
    return payload


def validate_dataset_layout(dataset_root: Path) -> tuple[InfraScene, ...]:
    expected_names = [f"INFRA-3DRC_scene-{number:02d}" for number in range(1, 26)]
    scene_roots = [dataset_root / name for name in expected_names]
    missing = [root.name for root in scene_roots if not root.is_dir()]
    if missing:
        raise ValueError(
            f"INFRA-3DRC dataset must contain 25 scenes; missing: {', '.join(missing)}"
        )

    scenes: list[InfraScene] = []
    for root in scene_roots:
        calibration_path = root / "calibration.json"
        scene_path = root / "scene.json"
        if not calibration_path.is_file() or not scene_path.is_file():
            raise ValueError(f"{root.name} must contain calibration.json and scene.json")
        load_calibration(calibration_path, scene_id=root.name)
        metadata = load_scene_metadata(scene_path)
        location = _required_string(metadata, "location", root.name)
        if location != "Ingolstadt, Germany":
            raise ValueError(f"{root.name} location must be Ingolstadt, Germany")
        scenes.append(
            InfraScene(
                scene_id=root.name,
                root=root,
                location=location,
                weather=_required_string(metadata, "weather", root.name),
                daylight=_required_string(metadata, "day_light", root.name),
            )
        )
    return tuple(scenes)


def select_synchronized_frame(
    camera_timestamp_s: float | Decimal,
    candidates: Sequence[TimedSensorFrame],
    *,
    max_delta_s: float | Decimal = _MAX_SYNCHRONIZATION_DELTA_S,
) -> TimedSensorFrame:
    camera_timestamp = _decimal_number(camera_timestamp_s, "camera timestamp")
    max_delta = _decimal_number(max_delta_s, "max synchronization delta")
    if max_delta < 0:
        raise ValueError("max synchronization delta must be finite numeric and non-negative")
    if max_delta > Decimal(str(_MAX_SYNCHRONIZATION_DELTA_S)):
        raise ValueError("max synchronization delta must not exceed 0.050s")
    if not candidates:
        raise ValueError("synchronized sensor frame is missing")
    if len({frame.sensor for frame in candidates}) != 1:
        raise ValueError("synchronization candidates must belong to one sensor")

    deltas = [
        (abs(_decimal_number(frame.timestamp_s, "sensor timestamp") - camera_timestamp), frame)
        for frame in candidates
    ]
    nearest_delta = min(delta for delta, _ in deltas)
    if nearest_delta > max_delta:
        raise ValueError(f"synchronization delta exceeds {max_delta:.3f}s")
    nearest = [frame for delta, frame in deltas if delta == nearest_delta]
    if len(nearest) != 1:
        raise ValueError("synchronization is ambiguous between equidistant frames")
    return nearest[0]


def project_points(
    points_xyz: NDArray[np.float64],
    *,
    sensor_to_camera: NDArray[np.float64],
    camera_matrix: NDArray[np.float64],
    distortion: NDArray[np.float64],
    image_size: tuple[int, int],
) -> ProjectionSanity:
    points = _array(points_xyz, (-1, 3), "points_xyz")
    transform = _array(sensor_to_camera, (3, 4), "sensor_to_camera")
    intrinsics = _array(camera_matrix, (3, 3), "camera_matrix")
    # The official INFRA-3DRC projection is K @ T; D is schema-validated only.
    _array(distortion, (5,), "distortion", length_error="length 5")
    width, height = _image_size(image_size)
    if len(points) == 0:
        return ProjectionSanity((), (), (), 0.0)

    camera_points = points @ transform[:, :3].T + transform[:, 3]
    positive_depth = camera_points[:, 2] > 0
    positive_indices = np.flatnonzero(positive_depth).tolist()
    rejections = [
        ProjectionRejection(index, "non_positive_depth")
        for index, is_positive in enumerate(positive_depth)
        if not is_positive
    ]
    accepted_indices: list[int] = []
    accepted_pixels: list[tuple[float, float]] = []
    if positive_indices:
        homogeneous_points = np.column_stack(
            (points[positive_indices], np.ones(len(positive_indices)))
        )
        projected = homogeneous_points @ (intrinsics @ transform).T
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = projected[:, :2] / projected[:, 2, None]
        for index, raw_pixel in zip(positive_indices, pixels, strict=True):
            u, v = float(raw_pixel[0]), float(raw_pixel[1])
            if not math.isfinite(u) or not math.isfinite(v):
                rejections.append(ProjectionRejection(index, "non_finite_projection"))
            elif not (0.0 <= u < width and 0.0 <= v < height):
                rejections.append(ProjectionRejection(index, "outside_image"))
            else:
                accepted_indices.append(index)
                accepted_pixels.append((u, v))

    rejections.sort(key=lambda item: item.index)
    return ProjectionSanity(
        accepted_indices=tuple(accepted_indices),
        pixels=tuple(accepted_pixels),
        rejections=tuple(rejections),
        coverage=len(accepted_indices) / len(points),
    )


def load_frame_objects(
    camera_annotation_path: Path,
    radar_annotation_path: Path,
) -> tuple[InfraObject, ...]:
    camera = _load_json_object(camera_annotation_path, "camera annotation")
    radar = _load_json_object(radar_annotation_path, "radar annotation")
    camera_image = _mapping(camera.get("image"), "camera image")
    radar_image = _mapping(radar.get("image"), "radar image")
    image_id = _object_id(camera_image.get("id"), "camera image id")
    if _object_id(radar_image.get("id"), "radar image id") != image_id:
        raise ValueError("camera and radar annotation image ids differ")

    metadata = _mapping(radar.get("radar_pcd_metadata"), "radar_pcd_metadata")
    fields = tuple(str(item) for item in _literal_sequence(metadata.get("fields"), "fields"))
    dtypes = tuple(str(item) for item in _literal_sequence(metadata.get("dtypes"), "dtypes"))
    if fields != _RADAR_FIELDS:
        raise ValueError("radar fields must contain the official 9-column schema")
    if dtypes != _RADAR_DTYPES:
        raise ValueError("radar dtypes must contain the official 9-column schema")

    raw_radar_objects = radar.get("objects")
    raw_camera_objects = camera.get("annotations")
    if not isinstance(raw_radar_objects, list) or not isinstance(raw_camera_objects, list):
        raise ValueError("INFRA-3DRC annotations must contain object lists")
    radar_by_det, radar_by_track = _radar_indices(raw_radar_objects)

    objects: list[InfraObject] = []
    seen_associations: set[str] = set()
    for raw_camera_object in raw_camera_objects:
        camera_object = _mapping(raw_camera_object, "camera object")
        if _object_id(camera_object.get("image_id"), "camera object image_id") != image_id:
            raise ValueError("camera object image_id differs from frame image id")
        det_id = _optional_object_id(camera_object.get("det_id"), "det_id")
        track_id = _optional_object_id(camera_object.get("track_id"), "track_id")
        radar_object, association_key = _matched_radar_object(
            det_id,
            track_id,
            radar_by_det,
            radar_by_track,
        )
        if association_key in seen_associations:
            raise ValueError(f"duplicate camera association: {association_key}")
        seen_associations.add(association_key)
        objects.append(
            InfraObject(
                image_id=image_id,
                association_key=association_key,
                det_id=det_id,
                track_id=track_id,
                bbox_xywh=_bbox(camera_object.get("bbox")),
                radar_points_xyz=_radar_points(radar_object.get("points") if radar_object else []),
            )
        )
    return tuple(objects)


def audit_object_projection(
    frame_object: InfraObject,
    *,
    calibration: InfraCalibration,
    image_size: tuple[int, int],
) -> ObjectProjectionAudit:
    points = np.asarray(frame_object.radar_points_xyz, dtype=np.float64).reshape(-1, 3)
    projection = project_points(
        points,
        sensor_to_camera=calibration.radar_to_camera,
        camera_matrix=calibration.camera_matrix,
        distortion=calibration.distortion,
        image_size=image_size,
    )
    return ObjectProjectionAudit(
        image_id=frame_object.image_id,
        association_key=frame_object.association_key,
        total_point_count=len(points),
        projected_point_count=len(projection.pixels),
        projection_coverage=projection.coverage,
        rejection_reasons=tuple(item.reason for item in projection.rejections),
    )


def _canonical_scene_id(scene_id: str) -> str:
    match = _SCENE_ID.fullmatch(scene_id)
    if match is None or not 1 <= int(match.group(1)) <= 25:
        raise ValueError(f"invalid INFRA-3DRC scene id: {scene_id}")
    return f"scene-{match.group(1)}"


def _load_json_object(path: Path, label: str) -> Mapping[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid INFRA-3DRC {label} JSON: {path}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"INFRA-3DRC {label} JSON must contain an object")
    return payload


def _array(
    value: Any,
    shape: tuple[int, ...],
    field: str,
    *,
    length_error: str | None = None,
) -> NDArray[np.float64]:
    if isinstance(value, str):
        value = _literal_sequence(value, field)
    if isinstance(value, np.ndarray) and (
        np.issubdtype(value.dtype, np.integer)
        or np.issubdtype(value.dtype, np.floating)
    ):
        array = np.asarray(value, dtype=np.float64)
    else:
        try:
            raw_array = np.asarray(value, dtype=object)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be numeric") from exc
        if any(not _is_real_number(item) for item in raw_array.flat):
            raise ValueError(f"{field} must be numeric")
        array = np.asarray(value, dtype=np.float64)
    if shape[0] == -1:
        valid_shape = array.ndim == len(shape) and array.shape[1:] == shape[1:]
    else:
        valid_shape = array.shape == shape
    if not valid_shape:
        expected = length_error or "x".join(str(size) for size in shape)
        raise ValueError(f"{field} must have shape {expected}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{field} must contain only finite values")
    return array


def _image_size(value: tuple[int, int]) -> tuple[int, int]:
    if len(value) != 2 or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        raise ValueError("image_size must be a (width, height) integer tuple")
    if value[0] <= 0 or value[1] <= 0:
        raise ValueError("image_size values must be positive")
    return value


def _required_string(payload: Mapping[str, Any], field: str, context: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context} must contain {field}")
    return value


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _literal_sequence(value: Any, field: str) -> Sequence[Any]:
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"{field} must be a Python literal sequence") from exc
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be a sequence")
    return value


def _object_id(value: Any, field: str) -> int | str:
    if isinstance(value, bool) or not isinstance(value, (int, str)) or value == "":
        raise ValueError(f"{field} must be a non-empty integer or string")
    return value


def _optional_object_id(value: Any, field: str) -> int | str | None:
    return None if value is None else _object_id(value, field)


def _bbox(value: Any) -> tuple[float, float, float, float]:
    sequence = _literal_sequence(value, "bbox")
    if len(sequence) != 4:
        raise ValueError("bbox must be [x, y, width, height]")
    if any(not _is_real_number(item) for item in sequence):
        raise ValueError("bbox values must be numeric")
    x, y, width, height = (float(item) for item in sequence)
    if not all(math.isfinite(item) for item in (x, y, width, height)):
        raise ValueError("bbox values must be finite")
    if width <= 0 or height <= 0:
        raise ValueError("bbox width and height must be positive")
    return x, y, width, height


def _radar_indices(
    raw_objects: list[Any],
) -> tuple[dict[int | str, Mapping[str, Any]], dict[int | str, Mapping[str, Any]]]:
    by_det: dict[int | str, Mapping[str, Any]] = {}
    by_track: dict[int | str, Mapping[str, Any]] = {}
    for raw_object in raw_objects:
        radar_object = _mapping(raw_object, "radar object")
        det_id = _optional_object_id(radar_object.get("det_id"), "radar det_id")
        track_id = _optional_object_id(radar_object.get("track_id"), "radar track_id")
        if det_id is None and track_id is None:
            raise ValueError("radar object must contain det_id or track_id")
        for key, index, field in (
            (det_id, by_det, "det_id"),
            (track_id, by_track, "track_id"),
        ):
            if key is None:
                continue
            if key in index:
                raise ValueError(f"duplicate radar {field}: {key}")
            index[key] = radar_object
    return by_det, by_track


def _matched_radar_object(
    det_id: int | str | None,
    track_id: int | str | None,
    by_det: Mapping[int | str, Mapping[str, Any]],
    by_track: Mapping[int | str, Mapping[str, Any]],
) -> tuple[Mapping[str, Any] | None, str]:
    det_match = by_det.get(det_id) if det_id is not None else None
    track_match = by_track.get(track_id) if track_id is not None else None
    if det_match is not None and track_match is not None and det_match is not track_match:
        raise ValueError("camera det_id and track_id point to different radar objects")
    if det_match is not None:
        return det_match, f"det_id:{det_id}"
    if track_match is not None:
        return track_match, f"track_id:{track_id}"
    if det_id is not None:
        return None, f"det_id:{det_id}"
    if track_id is not None:
        return None, f"track_id:{track_id}"
    raise ValueError("camera object must contain det_id or track_id")


def _radar_points(value: Any) -> tuple[tuple[float, float, float], ...]:
    if not isinstance(value, list):
        raise ValueError("radar object points must be a list")
    points: list[tuple[float, float, float]] = []
    for raw_point in value:
        if not isinstance(raw_point, (list, tuple)) or len(raw_point) != 9:
            raise ValueError("radar points must contain exactly 9 columns")
        if any(not _is_real_number(item) for item in raw_point):
            raise ValueError("radar point values must be numeric")
        point = tuple(float(item) for item in raw_point)
        if not all(math.isfinite(item) for item in point):
            raise ValueError("radar point values must be finite")
        points.append((point[6], point[7], point[8]))
    return tuple(points)


def _is_real_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (Real, Decimal))


def _decimal_number(value: Any, field: str) -> Decimal:
    if not _is_real_number(value):
        raise ValueError(f"{field} must be finite numeric")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field} must be finite numeric") from exc
    if not number.is_finite():
        raise ValueError(f"{field} must be finite numeric")
    return number
