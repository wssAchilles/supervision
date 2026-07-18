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
_MAX_INTRINSIC_CONDITION_NUMBER = 1_000_000.0
_MIN_RAY_PLANE_INCIDENCE_COSINE = 0.01
_MAX_ROAD_INTERSECTION_DISTANCE_M = 300.0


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
class RoadPlane:
    """Frozen road plane in one declared OpenLABEL coordinate system."""

    coordinate_system: str
    normal: Point3
    offset_m: float

    def __post_init__(self) -> None:
        coordinate_system = _nonempty_text(self.coordinate_system, "road plane coordinate system")
        normal = np.asarray(_point3(self.normal, "road plane normal"), dtype=float)
        length = float(np.linalg.norm(normal))
        if not math.isfinite(length) or length <= 0.0:
            raise ValueError("road plane normal must be non-zero")
        offset = _finite_float(self.offset_m, "road plane offset_m") / length
        normalized = normal / length
        object.__setattr__(self, "coordinate_system", coordinate_system)
        object.__setattr__(
            self,
            "normal",
            (float(normalized[0]), float(normalized[1]), float(normalized[2])),
        )
        object.__setattr__(self, "offset_m", offset)


@dataclass(frozen=True)
class CameraRoadProjection:
    camera_stream: str
    road_coordinate_system: str
    road_longitudinal_axis: Point3
    world_point_m: Point3
    world_covariance_m2: tuple[Point3, Point3, Point3]
    longitudinal_position_m: float
    longitudinal_variance_m2: float


@dataclass(frozen=True)
class ReferenceLongitudinalSpeed:
    identity: TrackIdentity
    reference_window_start_timestamp_ns: int
    reference_window_end_timestamp_ns: int
    actual_start_timestamp_ns: int
    actual_end_timestamp_ns: int
    sample_span_s: float
    window_coverage: float
    sample_count: int
    road_coordinate_system: str
    road_longitudinal_axis: Point3
    slope_mps: float
    speed_kmh: float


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


def project_camera_pixel_to_road_plane(
    calibration: EmbeddedCalibration,
    *,
    camera_stream: str,
    bottom_center_px: tuple[float, float],
    pixel_covariance_px: tuple[tuple[float, float], tuple[float, float]],
    road_plane: RoadPlane,
    road_longitudinal_axis: Point3,
) -> CameraRoadProjection:
    """Intersect a camera pixel ray with frozen static road geometry.

    OpenLABEL transforms are interpreted as column-vector source-to-destination
    matrices, matching ``transform_src_to_dst`` and ``pose_wrt_parent``.
    """
    if not isinstance(calibration, EmbeddedCalibration):
        raise TypeError("calibration must be EmbeddedCalibration")
    if not isinstance(road_plane, RoadPlane):
        raise TypeError("road_plane must be RoadPlane")
    stream = _nonempty_text(camera_stream, "camera stream")
    intrinsics = calibration.camera_intrinsics.get(stream)
    stream_coordinate_system = calibration.stream_coordinate_systems.get(stream)
    if intrinsics is None or stream_coordinate_system is None:
        raise ValueError(f"camera stream is not declared with intrinsics: {stream}")
    if intrinsics.coordinate_system != stream_coordinate_system:
        raise ValueError("camera stream coordinate system differs from intrinsics")
    if road_plane.coordinate_system not in calibration.coordinate_systems:
        raise ValueError("road plane coordinate system is not declared")

    pixel = np.asarray(_finite_pair(bottom_center_px, "bottom_center_px"), dtype=float)
    if not (0.0 <= pixel[0] < intrinsics.width_px and 0.0 <= pixel[1] < intrinsics.height_px):
        raise ValueError("bottom_center_px is outside camera image bounds")
    pixel_covariance = _pixel_covariance(pixel_covariance_px)
    axis = _road_axis(road_longitudinal_axis, road_plane)

    camera_matrix = np.asarray(intrinsics.camera_matrix_3x4, dtype=float).reshape(3, 4)
    if not np.allclose(camera_matrix[:, 3], 0.0, atol=1e-12, rtol=0.0):
        raise ValueError("camera intrinsic matrix must have a zero fourth column")
    intrinsic = camera_matrix[:, :3]
    intrinsic_condition = float(np.linalg.cond(intrinsic))
    if (
        not math.isfinite(intrinsic_condition)
        or intrinsic_condition > _MAX_INTRINSIC_CONDITION_NUMBER
    ):
        raise ValueError("camera intrinsic matrix is ill-conditioned")
    try:
        inverse_intrinsic = np.linalg.inv(intrinsic)
    except np.linalg.LinAlgError as exc:
        raise ValueError("camera intrinsic matrix must be invertible") from exc

    camera_to_road = _transform_between(
        calibration,
        stream_coordinate_system,
        road_plane.coordinate_system,
    )
    _require_rigid_transform(camera_to_road, "camera-to-road transform")
    rotation = camera_to_road[:3, :3]
    origin = camera_to_road[:3, 3]
    homogeneous_pixel = np.asarray([pixel[0], pixel[1], 1.0], dtype=float)
    camera_ray = inverse_intrinsic @ homogeneous_pixel
    direction = rotation @ camera_ray
    normal = np.asarray(road_plane.normal, dtype=float)
    denominator = float(normal @ direction)
    direction_norm = float(np.linalg.norm(direction))
    incidence_cosine = abs(denominator) / direction_norm
    if not math.isfinite(incidence_cosine) or incidence_cosine < _MIN_RAY_PLANE_INCIDENCE_COSINE:
        raise ValueError("camera ray incidence is too close to the road-plane horizon")
    distance = -(float(normal @ origin) + road_plane.offset_m) / denominator
    if not math.isfinite(distance) or distance <= 0.0:
        raise ValueError("road plane intersection is not in front of the camera")
    point = origin + distance * direction
    intersection_distance = float(np.linalg.norm(point - origin))
    if (
        not math.isfinite(intersection_distance)
        or intersection_distance > _MAX_ROAD_INTERSECTION_DISTANCE_M
    ):
        raise ValueError("road plane intersection exceeds the frozen distance gate")

    direction_derivative = rotation @ inverse_intrinsic[:, :2]
    jacobian = np.column_stack(
        [
            distance * (derivative - direction * (float(normal @ derivative) / denominator))
            for derivative in direction_derivative.T
        ]
    )
    covariance = jacobian @ pixel_covariance @ jacobian.T
    covariance = (covariance + covariance.T) * 0.5
    if not np.all(np.isfinite(covariance)):
        raise ValueError("road projection covariance is non-finite")
    longitudinal_position = float(axis @ point)
    longitudinal_variance = float(axis @ covariance @ axis)
    if longitudinal_variance < -1e-12 or not math.isfinite(longitudinal_variance):
        raise ValueError("road projection longitudinal variance is invalid")
    longitudinal_variance = max(longitudinal_variance, 0.0)
    return CameraRoadProjection(
        camera_stream=stream,
        road_coordinate_system=road_plane.coordinate_system,
        road_longitudinal_axis=_point3_tuple(axis),
        world_point_m=_point3_tuple(point),
        world_covariance_m2=tuple(_point3_tuple(row) for row in covariance),  # type: ignore[arg-type]
        longitudinal_position_m=longitudinal_position,
        longitudinal_variance_m2=longitudinal_variance,
    )


def estimate_reference_longitudinal_speed(
    samples: Iterable[R2ObjectSample],
    *,
    calibration: EmbeddedCalibration,
    reference_window_start_timestamp_ns: int,
    reference_window_end_timestamp_ns: int,
    road_plane: RoadPlane,
    road_longitudinal_axis: Point3,
) -> ReferenceLongitudinalSpeed:
    """Fit longitudinal OLS in an explicitly reference-clock window.

    Prediction-seal and synchronization contracts are runner responsibilities;
    this pure helper makes no claim that either has already been verified.
    """
    start = _nonnegative_int(
        reference_window_start_timestamp_ns,
        "reference_window_start_timestamp_ns",
    )
    end = _nonnegative_int(
        reference_window_end_timestamp_ns,
        "reference_window_end_timestamp_ns",
    )
    if end <= start:
        raise ValueError("reference window must have positive duration")
    if not isinstance(calibration, EmbeddedCalibration):
        raise TypeError("calibration must be EmbeddedCalibration")
    if not isinstance(road_plane, RoadPlane):
        raise TypeError("road_plane must be RoadPlane")
    axis = _road_axis(road_longitudinal_axis, road_plane)
    rows = tuple(samples)
    if any(not isinstance(sample, R2ObjectSample) for sample in rows):
        raise TypeError("reference samples must contain R2ObjectSample values")
    selected = tuple(
        sorted(
            (sample for sample in rows if start <= sample.timestamp_ns <= end),
            key=lambda sample: sample.timestamp_ns,
        )
    )
    if len(selected) < 2:
        raise ValueError("reference longitudinal OLS requires at least two in-window samples")
    identity = selected[0].identity
    if any(sample.identity != identity for sample in selected):
        raise ValueError("reference longitudinal OLS cannot mix track identities")
    if any(
        current.timestamp_ns <= previous.timestamp_ns
        for previous, current in zip(selected, selected[1:], strict=False)
    ):
        raise ValueError("reference longitudinal OLS timestamps must be strictly increasing")

    longitudinal_positions: list[float] = []
    for sample in selected:
        if sample.coordinate_system is None:
            raise ValueError("reference sample coordinate system is missing")
        transform = _transform_between(
            calibration,
            sample.coordinate_system,
            road_plane.coordinate_system,
        )
        _require_rigid_transform(transform, "reference-to-road transform")
        source = np.asarray((*sample.center_m, 1.0), dtype=float)
        point = (transform @ source)[:3]
        longitudinal_positions.append(float(axis @ point))
    times_s = [(sample.timestamp_ns - selected[0].timestamp_ns) / 1e9 for sample in selected]
    slope = _ols_slope(times_s, longitudinal_positions)
    speed_kmh = abs(slope) * 3.6
    if not math.isfinite(speed_kmh):
        raise ValueError("reference longitudinal OLS produced non-finite speed")
    actual_start = selected[0].timestamp_ns
    actual_end = selected[-1].timestamp_ns
    sample_span_s = (actual_end - actual_start) / 1e9
    window_coverage = sample_span_s / ((end - start) / 1e9)
    return ReferenceLongitudinalSpeed(
        identity=identity,
        reference_window_start_timestamp_ns=start,
        reference_window_end_timestamp_ns=end,
        actual_start_timestamp_ns=actual_start,
        actual_end_timestamp_ns=actual_end,
        sample_span_s=sample_span_s,
        window_coverage=window_coverage,
        sample_count=len(selected),
        road_coordinate_system=road_plane.coordinate_system,
        road_longitudinal_axis=_point3_tuple(axis),
        slope_mps=slope,
        speed_kmh=speed_kmh,
    )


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


def _transform_between(
    calibration: EmbeddedCalibration,
    source: str,
    destination: str,
) -> np.ndarray:
    if source not in calibration.coordinate_systems:
        raise ValueError(f"source coordinate system is not declared: {source}")
    if destination not in calibration.coordinate_systems:
        raise ValueError(f"destination coordinate system is not declared: {destination}")
    if source == destination:
        return np.eye(4, dtype=float)
    neighbors: dict[str, dict[str, np.ndarray]] = {
        name: {} for name in calibration.coordinate_systems
    }
    for name, coordinate in calibration.coordinate_systems.items():
        if coordinate.parent is None or coordinate.matrix4x4 is None:
            continue
        _add_transform_edge(
            neighbors,
            name,
            coordinate.parent,
            np.asarray(coordinate.matrix4x4, dtype=float).reshape(4, 4),
        )
    for transform in calibration.frame_transforms.values():
        _add_transform_edge(
            neighbors,
            transform.source,
            transform.destination,
            np.asarray(transform.matrix4x4, dtype=float).reshape(4, 4),
        )

    transforms = {source: np.eye(4, dtype=float)}
    pending = [source]
    while pending:
        current = pending.pop(0)
        for neighbor, edge in sorted(neighbors[current].items()):
            candidate = edge @ transforms[current]
            existing = transforms.get(neighbor)
            if existing is None:
                transforms[neighbor] = candidate
                pending.append(neighbor)
            elif not np.allclose(existing, candidate, atol=1e-9, rtol=0.0):
                raise ValueError("calibration contains inconsistent transform paths")
    try:
        return transforms[destination]
    except KeyError as exc:
        raise ValueError(f"no transform path from {source} to {destination}") from exc


def _add_transform_edge(
    neighbors: dict[str, dict[str, np.ndarray]],
    source: str,
    destination: str,
    matrix: np.ndarray,
) -> None:
    if source not in neighbors or destination not in neighbors:
        raise ValueError("transform edge references undeclared coordinate system")
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("transform edge must be invertible") from exc
    for left, right, value in (
        (source, destination, matrix),
        (destination, source, inverse),
    ):
        existing = neighbors[left].get(right)
        if existing is not None and not np.allclose(existing, value, atol=1e-9, rtol=0.0):
            raise ValueError("calibration contains conflicting direct transforms")
        neighbors[left][right] = value


def _require_rigid_transform(matrix: np.ndarray, field: str) -> None:
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{field} must be a finite 4x4 matrix")
    if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9, rtol=0.0):
        raise ValueError(f"{field} must be homogeneous")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9, rtol=0.0) or not math.isclose(
        float(np.linalg.det(rotation)),
        1.0,
        abs_tol=1e-9,
        rel_tol=0.0,
    ):
        raise ValueError(f"{field} must be rigid with a proper rotation")


def _road_axis(value: Any, plane: RoadPlane) -> np.ndarray:
    axis = np.asarray(_point3(value, "road longitudinal axis"), dtype=float)
    length = float(np.linalg.norm(axis))
    if not math.isclose(length, 1.0, abs_tol=1e-9, rel_tol=0.0):
        raise ValueError("road longitudinal axis must be a frozen unit vector")
    if not math.isclose(
        float(axis @ np.asarray(plane.normal, dtype=float)),
        0.0,
        abs_tol=1e-9,
        rel_tol=0.0,
    ):
        raise ValueError("road longitudinal axis must lie in the road plane")
    return axis


def _pixel_covariance(value: Any) -> np.ndarray:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError("pixel_covariance_px must be a 2x2 matrix")
    rows = [_finite_pair(row, "pixel_covariance_px") for row in value]
    covariance = np.asarray(rows, dtype=float)
    if not np.allclose(covariance, covariance.T, atol=1e-12, rtol=0.0):
        raise ValueError("pixel_covariance_px must be symmetric")
    if float(np.min(np.linalg.eigvalsh(covariance))) < -1e-12:
        raise ValueError("pixel_covariance_px must be positive semidefinite")
    return (covariance + covariance.T) * 0.5


def _finite_pair(value: Any, field: str) -> tuple[float, float]:
    values = _numbers(value, field, expected=2)
    return values[0], values[1]


def _point3(value: Any, field: str) -> Point3:
    values = _numbers(value, field, expected=3)
    return values[0], values[1], values[2]


def _point3_tuple(value: Sequence[float] | np.ndarray) -> Point3:
    return float(value[0]), float(value[1]), float(value[2])


def _nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _ols_slope(times_s: Sequence[float], positions_m: Sequence[float]) -> float:
    if len(times_s) != len(positions_m) or len(times_s) < 2:
        raise ValueError("longitudinal OLS requires aligned samples")
    time_mean = math.fsum(times_s) / len(times_s)
    position_mean = math.fsum(positions_m) / len(positions_m)
    denominator = math.fsum((time - time_mean) ** 2 for time in times_s)
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("longitudinal OLS timestamps must have positive variance")
    numerator = math.fsum(
        (time - time_mean) * (position - position_mean)
        for time, position in zip(times_s, positions_m, strict=True)
    )
    slope = numerator / denominator
    if not math.isfinite(slope):
        raise ValueError("longitudinal OLS slope must be finite")
    return slope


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
