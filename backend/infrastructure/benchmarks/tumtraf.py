from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from scipy.signal import savgol_filter

TrackIdentity: TypeAlias = tuple[str, str, str]
Point3: TypeAlias = tuple[float, float, float]

_ALLOWED_VEHICLE_CLASSES = frozenset({"CAR", "TRUCK", "BUS", "MOTORCYCLE"})
_MAX_GAP_NS = 200_000_000
_MIN_DURATION_NS = 1_000_000_000
_MIN_POINTS = 10
_MIN_PATH_LENGTH_M = 2.0
_SPEED_METHOD = "time_resampled_savgol_w5_p2_median_step_speed_v2"
_HOMOGENEOUS_MATRIX_ATOL = 1e-9


@dataclass(frozen=True)
class CoordinateSystemPose:
    parent: str | None
    matrix4x4: tuple[float, ...] | None


@dataclass(frozen=True)
class FrameTransform:
    source: str
    destination: str
    matrix4x4: tuple[float, ...]


@dataclass(frozen=True)
class CameraIntrinsics:
    camera_matrix_3x4: tuple[float, ...]
    width_px: int
    height_px: int
    coordinate_system: str


@dataclass(frozen=True)
class EmbeddedCalibration:
    coordinate_systems: dict[str, CoordinateSystemPose]
    frame_transforms: dict[str, FrameTransform]
    camera_intrinsics: dict[str, CameraIntrinsics]
    stream_coordinate_systems: dict[str, str]


@dataclass(frozen=True)
class R2ObjectSample:
    subset: str
    sensor_id: str
    uuid: str
    frame_id: str
    timestamp_ns: int
    class_name: str
    center_m: Point3
    quaternion_xyzw: tuple[float, float, float, float]
    size_lwh_m: Point3
    coordinate_system: str | None
    body_color: str | None
    occlusion_level: str | None
    num_points: int | None
    track_history_m: tuple[Point3, ...]
    bboxes_cxcywh: tuple[tuple[float, float, float, float], ...]

    @property
    def identity(self) -> TrackIdentity:
        return (self.subset, self.sensor_id, self.uuid)


@dataclass(frozen=True)
class R2Frame:
    subset: str
    frame_id: str
    timestamp_ns: int
    samples: tuple[R2ObjectSample, ...]
    calibration: EmbeddedCalibration


@dataclass(frozen=True)
class LidarAnnotationSpeed:
    """LiDAR annotation trajectory-derived reference with within-track MAD dispersion."""

    identity: TrackIdentity
    segment_index: int
    class_name: str
    start_timestamp_ns: int
    end_timestamp_ns: int
    reference_timestamp_ns: int
    point_count: int
    duration_s: float
    path_length_m: float
    speed_mps: float
    speed_kmh: float
    within_track_speed_sigma_mps: float
    method: str = _SPEED_METHOD
    source: str = "tumtraf_lidar_annotation_track"


@dataclass(frozen=True)
class TrackExclusion:
    identity: TrackIdentity
    segment_index: int | None
    reason: str


def load_r2_frame(path: Path, *, subset: str) -> R2Frame:
    """Parse one TUMTraf R2 OpenLABEL JSON without deriving state across files."""
    subset = _nonempty_text(subset, "subset")
    timestamp_ns = _timestamp_ns_from_filename(path)
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid OpenLABEL JSON: {path}") from exc

    openlabel = _mapping(_mapping(payload, "root").get("openlabel"), "openlabel")
    frames = _mapping(openlabel.get("frames"), "openlabel.frames")
    if len(frames) != 1:
        raise ValueError("TUMTraf R2 JSON must contain exactly one dynamic frame")
    frame_id, raw_frame = next(iter(frames.items()))
    frame = _mapping(raw_frame, f"openlabel.frames.{frame_id}")
    calibration = _parse_calibration(openlabel, frame)
    objects = _mapping(frame.get("objects", {}), f"openlabel.frames.{frame_id}.objects")
    samples = tuple(
        _parse_object_sample(
            raw_object,
            coordinate_systems=calibration.coordinate_systems,
            subset=subset,
            frame_id=str(frame_id),
            timestamp_ns=timestamp_ns,
            uuid=str(uuid),
        )
        for uuid, raw_object in sorted(objects.items())
    )
    referenced_coordinate_systems = set(calibration.stream_coordinate_systems.values())
    for sample in samples:
        referenced_coordinate_systems.add(
            _require_declared_coordinate_system(
                sample.coordinate_system,
                calibration.coordinate_systems,
                f"object {sample.uuid} cuboid",
            )
        )
        referenced_coordinate_systems.add(
            _require_declared_coordinate_system(
                sample.sensor_id,
                calibration.coordinate_systems,
                f"object {sample.uuid} sensor_id",
            )
        )
    _validate_referenced_coordinate_system_connectivity(
        referenced_coordinate_systems,
        calibration.coordinate_systems,
        calibration.frame_transforms,
    )
    return R2Frame(
        subset=subset,
        frame_id=str(frame_id),
        timestamp_ns=timestamp_ns,
        samples=samples,
        calibration=calibration,
    )


def derive_lidar_annotation_speeds(
    samples: Iterable[R2ObjectSample],
) -> tuple[list[LidarAnnotationSpeed], list[TrackExclusion]]:
    """Derive references from LiDAR annotation trajectories in a fixed coordinate system."""
    grouped: dict[TrackIdentity, list[R2ObjectSample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.identity].append(sample)

    references: list[LidarAnnotationSpeed] = []
    exclusions: list[TrackExclusion] = []
    for identity in sorted(grouped):
        track = grouped[identity]
        classes = {sample.class_name.upper() for sample in track}
        if len(classes) != 1:
            exclusions.append(TrackExclusion(identity, None, "inconsistent_class"))
            continue
        class_name = next(iter(classes))
        if class_name not in _ALLOWED_VEHICLE_CLASSES:
            exclusions.append(TrackExclusion(identity, None, f"class_not_allowed:{class_name}"))
            continue
        if any(
            sample.coordinate_system is None or not sample.coordinate_system.strip()
            for sample in track
        ):
            exclusions.append(TrackExclusion(identity, None, "coordinate_system_missing"))
            continue
        if len({sample.coordinate_system for sample in track}) != 1:
            exclusions.append(TrackExclusion(identity, None, "inconsistent_coordinate_system"))
            continue

        ordered = sorted(track, key=lambda sample: sample.timestamp_ns)
        if any(
            current.timestamp_ns <= previous.timestamp_ns
            for previous, current in zip(ordered, ordered[1:], strict=False)
        ):
            exclusions.append(TrackExclusion(identity, None, "non_increasing_timestamps"))
            continue

        for segment_index, segment in enumerate(_split_track(ordered)):
            reason = _quality_gate_reason(segment)
            if reason is not None:
                exclusions.append(TrackExclusion(identity, segment_index, reason))
                continue
            references.append(_derive_speed(identity, class_name, segment_index, segment))

    return references, exclusions


def _parse_object_sample(
    raw_object: Any,
    *,
    coordinate_systems: Mapping[str, CoordinateSystemPose],
    subset: str,
    frame_id: str,
    timestamp_ns: int,
    uuid: str,
) -> R2ObjectSample:
    object_data = _mapping(
        _mapping(raw_object, f"object {uuid}").get("object_data"),
        f"object {uuid}.object_data",
    )
    class_name = _nonempty_text(object_data.get("type"), f"object {uuid} type").upper()
    cuboid = _mapping(object_data.get("cuboid"), f"object {uuid} cuboid")
    values = _numbers(cuboid.get("val"), f"object {uuid} cuboid.val", expected=10)
    attributes = _mapping(cuboid.get("attributes", {}), f"object {uuid} attributes")
    text = _named_attributes(attributes.get("text", []), f"object {uuid} text attributes")
    numbers = _named_attributes(attributes.get("num", []), f"object {uuid} num attributes")
    vectors = _named_attributes(attributes.get("vec", []), f"object {uuid} vec attributes")
    sensor_id = _nonempty_text(text.get("sensor_id"), f"object {uuid} sensor_id")
    history = _numbers(
        vectors.get("track_history", []),
        f"object {uuid} track_history",
    )
    if len(history) % 3:
        raise ValueError(f"object {uuid} track_history must contain complete 3D points")

    if "coordinate_system" in cuboid:
        coordinate_system = _require_declared_coordinate_system(
            cuboid["coordinate_system"],
            coordinate_systems,
            f"object {uuid} cuboid",
        )
    else:
        # TUMTraf R2 omits this field; sensor_id is the only permitted anchor.
        coordinate_system = _require_declared_coordinate_system(
            sensor_id,
            coordinate_systems,
            f"object {uuid} sensor_id",
        )

    return R2ObjectSample(
        subset=subset,
        sensor_id=sensor_id,
        uuid=_nonempty_text(uuid, "object uuid"),
        frame_id=frame_id,
        timestamp_ns=timestamp_ns,
        class_name=class_name,
        center_m=(values[0], values[1], values[2]),
        quaternion_xyzw=(values[3], values[4], values[5], values[6]),
        size_lwh_m=(values[7], values[8], values[9]),
        coordinate_system=coordinate_system,
        body_color=_optional_text(text.get("body_color"), "body_color"),
        occlusion_level=_optional_text(text.get("occlusion_level"), "occlusion_level"),
        num_points=_optional_nonnegative_int(numbers.get("num_points"), "num_points"),
        track_history_m=tuple(
            (history[index], history[index + 1], history[index + 2])
            for index in range(0, len(history), 3)
        ),
        bboxes_cxcywh=_parse_bboxes(object_data.get("bbox", []), uuid),
    )


def _parse_calibration(
    openlabel: Mapping[str, Any],
    frame: Mapping[str, Any],
) -> EmbeddedCalibration:
    coordinate_systems: dict[str, CoordinateSystemPose] = {}
    raw_coordinate_systems = _mapping(
        openlabel.get("coordinate_systems", {}),
        "openlabel.coordinate_systems",
    )
    for name, raw_coordinate in sorted(raw_coordinate_systems.items()):
        coordinate = _mapping(raw_coordinate, f"coordinate_systems.{name}")
        if "parent" not in coordinate:
            raise ValueError(f"coordinate_systems.{name}.parent field is required")
        raw_parent = coordinate["parent"]
        parent = (
            None
            if raw_parent == ""
            else _nonempty_text(raw_parent, f"coordinate_systems.{name}.parent")
        )
        raw_pose = coordinate.get("pose_wrt_parent")
        pose_matrix = None
        if raw_pose is not None:
            pose = _mapping(raw_pose, f"coordinate_systems.{name}.pose_wrt_parent")
            pose_matrix = _transform_matrix4x4(
                pose.get("matrix4x4"),
                f"coordinate_systems.{name}.pose_wrt_parent.matrix4x4",
            )
        coordinate_systems[str(name)] = CoordinateSystemPose(parent, pose_matrix)

    frame_properties = _mapping(frame.get("frame_properties", {}), "frame_properties")
    raw_transforms = _mapping(frame_properties.get("transforms", {}), "frame_properties.transforms")
    frame_transforms: dict[str, FrameTransform] = {}
    for name, raw_transform in sorted(raw_transforms.items()):
        transform = _mapping(raw_transform, f"frame transform {name}")
        source = _nonempty_text(transform.get("src"), f"frame transform {name}.src")
        destination = _nonempty_text(transform.get("dst"), f"frame transform {name}.dst")
        for endpoint in (source, destination):
            if endpoint not in coordinate_systems:
                raise ValueError(
                    f"frame transform {name} references undeclared coordinate system: {endpoint}"
                )
        transform_value = _mapping(
            transform.get("transform_src_to_dst"),
            f"frame transform {name}.transform_src_to_dst",
        )
        frame_transforms[str(name)] = FrameTransform(
            source=source,
            destination=destination,
            matrix4x4=_transform_matrix4x4(
                transform_value.get("matrix4x4"),
                f"frame transform {name}.transform_src_to_dst.matrix4x4",
            ),
        )

    _validate_coordinate_system_graph(coordinate_systems, frame_transforms)

    camera_intrinsics: dict[str, CameraIntrinsics] = {}
    stream_coordinate_systems: dict[str, str] = {}
    streams = _mapping(openlabel.get("streams", {}), "openlabel.streams")
    for name, raw_stream in sorted(streams.items()):
        stream = _mapping(raw_stream, f"stream {name}")
        if "coordinate_system" in stream:
            coordinate_system = _require_declared_coordinate_system(
                stream["coordinate_system"],
                coordinate_systems,
                f"stream {name}",
            )
        else:
            # R2 may omit this field when the stream name is the declared CS.
            coordinate_system = _require_declared_coordinate_system(
                name,
                coordinate_systems,
                f"stream {name}",
            )
        stream_coordinate_systems[str(name)] = coordinate_system
        properties = _mapping(stream.get("stream_properties", {}), f"stream {name} properties")
        raw_intrinsics = properties.get("intrinsics_pinhole")
        if raw_intrinsics is None:
            continue
        intrinsics = _mapping(raw_intrinsics, f"stream {name} intrinsics_pinhole")
        camera_intrinsics[str(name)] = CameraIntrinsics(
            camera_matrix_3x4=_matrix(
                intrinsics.get("camera_matrix_3x4"),
                f"stream {name} camera_matrix_3x4",
                rows=3,
                columns=4,
            ),
            width_px=_positive_int(intrinsics.get("width_px"), f"stream {name} width_px"),
            height_px=_positive_int(intrinsics.get("height_px"), f"stream {name} height_px"),
            coordinate_system=coordinate_system,
        )
    return EmbeddedCalibration(
        coordinate_systems=coordinate_systems,
        frame_transforms=frame_transforms,
        camera_intrinsics=camera_intrinsics,
        stream_coordinate_systems=stream_coordinate_systems,
    )


def _split_track(samples: list[R2ObjectSample]) -> list[list[R2ObjectSample]]:
    segments: list[list[R2ObjectSample]] = []
    start = 0
    for index in range(1, len(samples)):
        if samples[index].timestamp_ns - samples[index - 1].timestamp_ns > _MAX_GAP_NS:
            segments.append(samples[start:index])
            start = index
    segments.append(samples[start:])
    return segments


def _quality_gate_reason(samples: list[R2ObjectSample]) -> str | None:
    if len(samples) < _MIN_POINTS:
        return "too_few_points"
    if samples[-1].timestamp_ns - samples[0].timestamp_ns < _MIN_DURATION_NS:
        return "duration_below_1s"
    if _path_length(samples) < _MIN_PATH_LENGTH_M:
        return "path_length_below_2m"
    return None


def _derive_speed(
    identity: TrackIdentity,
    class_name: str,
    segment_index: int,
    samples: list[R2ObjectSample],
) -> LidarAnnotationSpeed:
    coordinates = np.asarray([sample.center_m for sample in samples], dtype=float)
    timestamps = np.asarray([sample.timestamp_ns for sample in samples], dtype=np.int64)
    timestamps_s = (timestamps - timestamps[0]).astype(float) / 1e9
    resampled_timestamps_s = np.linspace(0.0, timestamps_s[-1], len(samples))
    resampled_coordinates = np.column_stack(
        [
            np.interp(resampled_timestamps_s, timestamps_s, coordinates[:, axis])
            for axis in range(coordinates.shape[1])
        ]
    )
    smoothed = np.asarray(
        savgol_filter(
            resampled_coordinates,
            window_length=5,
            polyorder=2,
            axis=0,
            mode="interp",
        ),
        dtype=float,
    )
    elapsed_s = np.diff(resampled_timestamps_s)
    speeds = np.linalg.norm(np.diff(smoothed, axis=0), axis=1) / elapsed_s
    speed_mps = float(np.median(speeds))
    within_track_speed_sigma_mps = 1.4826 * float(np.median(np.abs(speeds - speed_mps)))
    start_ns = samples[0].timestamp_ns
    end_ns = samples[-1].timestamp_ns
    return LidarAnnotationSpeed(
        identity=identity,
        segment_index=segment_index,
        class_name=class_name,
        start_timestamp_ns=start_ns,
        end_timestamp_ns=end_ns,
        reference_timestamp_ns=(start_ns + end_ns) // 2,
        point_count=len(samples),
        duration_s=(end_ns - start_ns) / 1e9,
        path_length_m=_path_length(samples),
        speed_mps=speed_mps,
        speed_kmh=speed_mps * 3.6,
        within_track_speed_sigma_mps=within_track_speed_sigma_mps,
    )


def _path_length(samples: list[R2ObjectSample]) -> float:
    return sum(
        math.dist(previous.center_m, current.center_m)
        for previous, current in zip(samples, samples[1:], strict=False)
    )


def _validate_coordinate_system_graph(
    coordinate_systems: Mapping[str, CoordinateSystemPose],
    frame_transforms: Mapping[str, FrameTransform],
) -> None:
    direct_transforms = {
        frozenset((transform.source, transform.destination))
        for transform in frame_transforms.values()
    }
    for name, coordinate in coordinate_systems.items():
        parent = coordinate.parent
        if parent is None:
            continue
        if parent not in coordinate_systems:
            raise ValueError(f"coordinate system {name} parent is undeclared: {parent}")
        if coordinate.matrix4x4 is None and frozenset((name, parent)) not in direct_transforms:
            raise ValueError(
                f"coordinate system {name} requires pose_wrt_parent or a direct frame transform"
            )

    for origin in coordinate_systems:
        visited: set[str] = set()
        current: str | None = origin
        while current is not None:
            if current in visited:
                raise ValueError(f"coordinate system parent cycle includes: {current}")
            visited.add(current)
            current = coordinate_systems[current].parent


def _validate_referenced_coordinate_system_connectivity(
    referenced: set[str],
    coordinate_systems: Mapping[str, CoordinateSystemPose],
    frame_transforms: Mapping[str, FrameTransform],
) -> None:
    if len(referenced) < 2:
        return
    neighbors = {name: set[str]() for name in coordinate_systems}
    for name, coordinate in coordinate_systems.items():
        if coordinate.parent is not None and coordinate.matrix4x4 is not None:
            neighbors[name].add(coordinate.parent)
            neighbors[coordinate.parent].add(name)
    for transform in frame_transforms.values():
        neighbors[transform.source].add(transform.destination)
        neighbors[transform.destination].add(transform.source)

    reachable: set[str] = set()
    pending = [next(iter(referenced))]
    while pending:
        current = pending.pop()
        if current in reachable:
            continue
        reachable.add(current)
        pending.extend(neighbors[current] - reachable)
    disconnected = sorted(referenced - reachable)
    if disconnected:
        raise ValueError(
            "referenced coordinate systems are disconnected: " + ", ".join(disconnected)
        )


def _require_declared_coordinate_system(
    value: Any,
    coordinate_systems: Mapping[str, CoordinateSystemPose],
    field: str,
) -> str:
    name = _nonempty_text(value, f"{field} coordinate system")
    if name not in coordinate_systems:
        raise ValueError(f"{field} references undeclared coordinate system: {name}")
    return name


def _timestamp_ns_from_filename(path: Path) -> int:
    parts = path.stem.split("_", 2)
    if path.suffix.lower() != ".json" or len(parts) != 3 or not parts[2]:
        raise ValueError("TUMTraf timestamp filename must be <sec>_<nanos>_<sensor>.json")
    try:
        seconds = int(parts[0])
        nanoseconds = int(parts[1])
    except ValueError as exc:
        raise ValueError("TUMTraf timestamp filename must be <sec>_<nanos>_<sensor>.json") from exc
    if seconds < 0 or not 0 <= nanoseconds < 1_000_000_000:
        raise ValueError("TUMTraf filename timestamp is outside the supported range")
    return seconds * 1_000_000_000 + nanoseconds


def _parse_bboxes(value: Any, uuid: str) -> tuple[tuple[float, float, float, float], ...]:
    if isinstance(value, Mapping):
        raw_boxes: Sequence[Any] = [value]
    else:
        raw_boxes = _sequence(value, f"object {uuid} bbox")
    boxes: list[tuple[float, float, float, float]] = []
    for index, raw_box in enumerate(raw_boxes):
        box = _mapping(raw_box, f"object {uuid} bbox {index}")
        values = _numbers(box.get("val"), f"object {uuid} bbox {index}.val", expected=4)
        boxes.append((values[0], values[1], values[2], values[3]))
    return tuple(boxes)


def _named_attributes(value: Any, field: str) -> dict[str, Any]:
    attributes: dict[str, Any] = {}
    for raw_attribute in _sequence(value, field):
        attribute = _mapping(raw_attribute, field)
        name = _nonempty_text(attribute.get("name"), f"{field} name")
        if name in attributes:
            raise ValueError(f"duplicate {field} attribute: {name}")
        attributes[name] = attribute.get("val")
    return attributes


def _numbers(value: Any, field: str, *, expected: int | None = None) -> tuple[float, ...]:
    raw_values = _sequence(value, field)
    flattened: list[Any] = []
    for item in raw_values:
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            flattened.extend(item)
        else:
            flattened.append(item)
    if expected is not None and len(flattened) != expected:
        raise ValueError(f"{field} must contain {expected} numbers")
    return tuple(_finite_float(item, field) for item in flattened)


def _matrix(
    value: Any,
    field: str,
    *,
    rows: int,
    columns: int,
) -> tuple[float, ...]:
    raw_rows = _sequence(value, field)
    if len(raw_rows) == rows * columns and all(
        not isinstance(item, Sequence) or isinstance(item, (str, bytes, bytearray))
        for item in raw_rows
    ):
        return tuple(_finite_float(item, field) for item in raw_rows)
    if len(raw_rows) != rows or any(
        not isinstance(row, Sequence)
        or isinstance(row, (str, bytes, bytearray))
        or len(row) != columns
        for row in raw_rows
    ):
        raise ValueError(f"{field} must be a {rows}x{columns} matrix")
    return tuple(_finite_float(item, field) for row in raw_rows for item in row)


def _transform_matrix4x4(value: Any, field: str) -> tuple[float, ...]:
    matrix = _matrix(value, field, rows=4, columns=4)
    array = np.asarray(matrix, dtype=float).reshape(4, 4)
    if not np.allclose(
        array[3],
        (0.0, 0.0, 0.0, 1.0),
        atol=_HOMOGENEOUS_MATRIX_ATOL,
        rtol=0.0,
    ):
        raise ValueError(
            f"{field} must have homogeneous last row [0, 0, 0, 1] "
            f"within atol={_HOMOGENEOUS_MATRIX_ATOL:g}"
        )
    try:
        np.linalg.inv(array)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{field} must be invertible") from exc
    return matrix


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _sequence(value: Any, field: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{field} must be an array")
    return value


def _optional_text(value: Any, field: str) -> str | None:
    if value is None or value == "":
        return None
    return _nonempty_text(value, field)


def _nonempty_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _optional_nonnegative_int(value: Any, field: str) -> int | None:
    if value is None:
        return None
    number = _integer(value, field)
    if number < 0:
        raise ValueError(f"{field} must be non-negative")
    return number


def _positive_int(value: Any, field: str) -> int:
    number = _integer(value, field)
    if number <= 0:
        raise ValueError(f"{field} must be positive")
    return number


def _integer(value: Any, field: str) -> int:
    number = _finite_float(value, field)
    if not number.is_integer():
        raise ValueError(f"{field} must be an integer")
    return int(number)


def _finite_float(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number
