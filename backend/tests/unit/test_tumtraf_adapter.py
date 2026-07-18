from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from infrastructure.benchmarks import tumtraf as tumtraf_module
from infrastructure.benchmarks.tumtraf import (
    CameraIntrinsics,
    CoordinateSystemPose,
    EmbeddedCalibration,
    FrameTransform,
    R2ObjectSample,
    RoadPlane,
    derive_lidar_annotation_speeds,
    estimate_reference_longitudinal_speed,
    load_r2_frame,
    project_camera_pixel_to_road_plane,
)


def test_load_r2_frame_parses_dynamic_objects_and_embedded_calibration(tmp_path: Path) -> None:
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(_r2_payload()), encoding="utf-8")

    frame = load_r2_frame(path, subset="R2_S1")

    assert frame.frame_id == "321"
    assert frame.timestamp_ns == 1_688_626_890_123_456_789
    assert len(frame.samples) == 1
    sample = frame.samples[0]
    assert sample.identity == ("R2_S1", "s110_lidar_ouster_south", "vehicle-1")
    assert sample.class_name == "CAR"
    assert sample.center_m == (1.5, 2.5, 0.5)
    assert sample.quaternion_xyzw == (0.0, 0.0, 0.0, 1.0)
    assert sample.size_lwh_m == (4.5, 1.8, 1.6)
    assert sample.body_color == "BLUE"
    assert sample.occlusion_level == "NOT_OCCLUDED"
    assert sample.num_points == 42
    assert sample.track_history_m == ((-1.0, 2.5, 0.5), (0.0, 2.5, 0.5))
    assert sample.bboxes_cxcywh == ()

    pose = frame.calibration.coordinate_systems["s110_base"]
    assert pose.parent is None
    assert pose.matrix4x4 == _identity4()
    transform = frame.calibration.frame_transforms["south_to_base"]
    assert transform.source == "s110_lidar_ouster_south"
    assert transform.destination == "s110_base"
    assert transform.matrix4x4 == _identity4()
    intrinsics = frame.calibration.camera_intrinsics["s110_camera_basler_south1_8mm"]
    assert intrinsics.camera_matrix_3x4 == (
        1400.0,
        0.0,
        960.0,
        0.0,
        0.0,
        1400.0,
        600.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
    )
    assert (intrinsics.width_px, intrinsics.height_px) == (1920, 1200)


def test_load_r2_frame_accepts_flat_openlabel_matrices_and_omitted_coordinate_systems(
    tmp_path: Path,
) -> None:
    payload = _r2_payload()
    payload["openlabel"]["coordinate_systems"]["s110_base"]["pose_wrt_parent"]["matrix4x4"] = [
        item for row in _matrix4() for item in row
    ]
    del payload["openlabel"]["streams"]["s110_camera_basler_south1_8mm"]["coordinate_system"]
    del payload["openlabel"]["frames"]["321"]["objects"]["vehicle-1"]["object_data"]["cuboid"][
        "coordinate_system"
    ]
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    frame = load_r2_frame(path, subset="R2_S1")

    assert frame.calibration.coordinate_systems["s110_base"].matrix4x4 == _identity4()
    assert (
        frame.calibration.stream_coordinate_systems["s110_camera_basler_south1_8mm"]
        == "s110_camera_basler_south1_8mm"
    )
    assert frame.samples[0].coordinate_system == "s110_lidar_ouster_south"


def test_load_r2_frame_rejects_omitted_stream_coordinate_system_when_name_is_undeclared(
    tmp_path: Path,
) -> None:
    payload = _r2_payload()
    stream = payload["openlabel"]["streams"].pop("s110_camera_basler_south1_8mm")
    del stream["coordinate_system"]
    payload["openlabel"]["streams"]["camera_stream_alias"] = stream
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="undeclared coordinate system"):
        load_r2_frame(path, subset="R2_S1")


def test_load_r2_frame_rejects_omitted_cuboid_coordinate_system_with_unknown_sensor(
    tmp_path: Path,
) -> None:
    payload = _r2_payload()
    cuboid = payload["openlabel"]["frames"]["321"]["objects"]["vehicle-1"]["object_data"]["cuboid"]
    del cuboid["coordinate_system"]
    sensor = next(
        attribute for attribute in cuboid["attributes"]["text"] if attribute["name"] == "sensor_id"
    )
    sensor["val"] = "unknown_sensor"
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="undeclared coordinate system"):
        load_r2_frame(path, subset="R2_S1")


def test_load_r2_frame_requires_one_dynamic_frame_and_timestamp_filename(
    tmp_path: Path,
) -> None:
    bad_name = tmp_path / "frame.json"
    bad_name.write_text(json.dumps(_r2_payload()), encoding="utf-8")
    with pytest.raises(ValueError, match="timestamp filename"):
        load_r2_frame(bad_name, subset="R2_S1")

    two_frames = _r2_payload()
    two_frames["openlabel"]["frames"]["322"] = {"objects": {}}
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(two_frames), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one dynamic frame"):
        load_r2_frame(path, subset="R2_S1")


@pytest.mark.parametrize("target", ["pose", "transform"])
def test_load_r2_frame_rejects_2x8_matrices(tmp_path: Path, target: str) -> None:
    payload = _r2_payload()
    matrix_2x8 = [[1, 0, 0, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 0, 0, 1]]
    if target == "pose":
        payload["openlabel"]["coordinate_systems"]["s110_base"]["pose_wrt_parent"]["matrix4x4"] = (
            matrix_2x8
        )
    else:
        payload["openlabel"]["frames"]["321"]["frame_properties"]["transforms"]["south_to_base"][
            "transform_src_to_dst"
        ]["matrix4x4"] = matrix_2x8
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="4x4"):
        load_r2_frame(path, subset="R2_S1")


def test_load_r2_frame_rejects_4x3_camera_matrix(tmp_path: Path) -> None:
    payload = _r2_payload()
    payload["openlabel"]["streams"]["s110_camera_basler_south1_8mm"]["stream_properties"][
        "intrinsics_pinhole"
    ]["camera_matrix_3x4"] = [
        [1400, 0, 960],
        [0, 1400, 600],
        [0, 0, 1],
        [0, 0, 0],
    ]
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="3x4"):
        load_r2_frame(path, subset="R2_S1")


def test_load_r2_frame_preserves_stream_coordinate_system_when_names_differ(
    tmp_path: Path,
) -> None:
    payload = _r2_payload()
    stream = payload["openlabel"]["streams"].pop("s110_camera_basler_south1_8mm")
    payload["openlabel"]["streams"]["camera_stream_alias"] = stream
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    frame = load_r2_frame(path, subset="R2_S1")

    intrinsics = frame.calibration.camera_intrinsics["camera_stream_alias"]
    assert intrinsics.coordinate_system == "s110_camera_basler_south1_8mm"
    assert (
        frame.calibration.stream_coordinate_systems["camera_stream_alias"]
        == "s110_camera_basler_south1_8mm"
    )


def test_load_r2_frame_rejects_disconnected_referenced_camera_root(tmp_path: Path) -> None:
    payload = _r2_payload()
    payload["openlabel"]["coordinate_systems"]["s110_camera_basler_south1_8mm"]["parent"] = ""
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="referenced coordinate systems are disconnected"):
        load_r2_frame(path, subset="R2_S1")


@pytest.mark.parametrize("target", ["pose", "transform"])
@pytest.mark.parametrize("matrix_kind", ["zero", "singular", "bad_last_row"])
def test_load_r2_frame_rejects_invalid_homogeneous_transform_matrices(
    tmp_path: Path,
    target: str,
    matrix_kind: str,
) -> None:
    payload = _r2_payload()
    if matrix_kind == "zero":
        matrix = [[0, 0, 0, 0] for _ in range(4)]
        expected = "homogeneous last row"
    elif matrix_kind == "singular":
        matrix = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 1],
        ]
        expected = "invertible"
    else:
        matrix = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 2],
        ]
        expected = "homogeneous last row"
    if target == "pose":
        payload["openlabel"]["coordinate_systems"]["s110_lidar_ouster_south"]["pose_wrt_parent"][
            "matrix4x4"
        ] = matrix
    else:
        payload["openlabel"]["frames"]["321"]["frame_properties"]["transforms"]["south_to_base"][
            "transform_src_to_dst"
        ]["matrix4x4"] = matrix
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=expected):
        load_r2_frame(path, subset="R2_S1")


def test_load_r2_frame_accepts_static_pose_without_frame_transform(tmp_path: Path) -> None:
    payload = _r2_payload()
    payload["openlabel"]["frames"]["321"]["frame_properties"]["transforms"] = {}
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    frame = load_r2_frame(path, subset="R2_S1")

    assert frame.calibration.coordinate_systems["s110_lidar_ouster_south"].matrix4x4 == _identity4()


def test_load_r2_frame_accepts_root_with_explicit_empty_parent(tmp_path: Path) -> None:
    payload = _r2_payload()
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    frame = load_r2_frame(path, subset="R2_S1")

    assert payload["openlabel"]["coordinate_systems"]["s110_base"]["parent"] == ""
    assert frame.calibration.coordinate_systems["s110_base"].parent is None


@pytest.mark.parametrize(
    "coordinate_system",
    ["s110_lidar_ouster_south", "s110_camera_basler_south1_8mm"],
)
def test_load_r2_frame_rejects_referenced_coordinate_system_without_parent_field(
    tmp_path: Path,
    coordinate_system: str,
) -> None:
    payload = _r2_payload()
    coordinate = payload["openlabel"]["coordinate_systems"][coordinate_system]
    del coordinate["parent"]
    del coordinate["pose_wrt_parent"]
    payload["openlabel"]["frames"]["321"]["frame_properties"]["transforms"] = {}
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="parent field is required"):
        load_r2_frame(path, subset="R2_S1")


@pytest.mark.parametrize("reverse", [False, True])
def test_load_r2_frame_accepts_current_frame_transform_without_static_pose(
    tmp_path: Path,
    reverse: bool,
) -> None:
    payload = _r2_payload()
    del payload["openlabel"]["coordinate_systems"]["s110_lidar_ouster_south"]["pose_wrt_parent"]
    if reverse:
        transform = payload["openlabel"]["frames"]["321"]["frame_properties"]["transforms"][
            "south_to_base"
        ]
        transform["src"], transform["dst"] = transform["dst"], transform["src"]
        transform["transform_src_to_dst"]["matrix4x4"][0][3] = 2
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    frame = load_r2_frame(path, subset="R2_S1")

    assert frame.calibration.coordinate_systems["s110_lidar_ouster_south"].matrix4x4 is None
    if reverse:
        assert frame.calibration.frame_transforms["south_to_base"].matrix4x4[3] == 2.0


def test_load_r2_frame_rejects_non_root_without_pose_or_current_frame_transform(
    tmp_path: Path,
) -> None:
    payload = _r2_payload()
    del payload["openlabel"]["coordinate_systems"]["s110_lidar_ouster_south"]["pose_wrt_parent"]
    payload["openlabel"]["frames"]["321"]["frame_properties"]["transforms"] = {}
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="requires pose_wrt_parent or a direct frame transform"):
        load_r2_frame(path, subset="R2_S1")


def test_load_r2_frame_rejects_indirect_transform_for_missing_static_pose(
    tmp_path: Path,
) -> None:
    payload = _r2_payload()
    payload["openlabel"]["coordinate_systems"]["relay"] = {
        "parent": "s110_base",
        "pose_wrt_parent": {"matrix4x4": _matrix4()},
    }
    del payload["openlabel"]["coordinate_systems"]["s110_lidar_ouster_south"]["pose_wrt_parent"]
    payload["openlabel"]["frames"]["321"]["frame_properties"]["transforms"]["south_to_base"][
        "dst"
    ] = "relay"
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="requires pose_wrt_parent or a direct frame transform"):
        load_r2_frame(path, subset="R2_S1")


def test_load_r2_frame_rejects_undeclared_parent(tmp_path: Path) -> None:
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    payload = _r2_payload()
    payload["openlabel"]["coordinate_systems"]["s110_lidar_ouster_south"]["parent"] = (
        "unknown_parent"
    )
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="parent is undeclared"):
        load_r2_frame(path, subset="R2_S1")


def test_load_r2_frame_rejects_coordinate_system_parent_cycle(tmp_path: Path) -> None:
    payload = _r2_payload()
    payload["openlabel"]["coordinate_systems"]["s110_base"]["parent"] = "s110_lidar_ouster_south"
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="coordinate system parent cycle"):
        load_r2_frame(path, subset="R2_S1")


@pytest.mark.parametrize("field", ["src", "dst"])
def test_load_r2_frame_rejects_transform_coordinate_system_not_declared(
    tmp_path: Path,
    field: str,
) -> None:
    payload = _r2_payload()
    payload["openlabel"]["frames"]["321"]["frame_properties"]["transforms"]["south_to_base"][
        field
    ] = "unknown_coordinate_system"
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="undeclared coordinate system"):
        load_r2_frame(path, subset="R2_S1")


@pytest.mark.parametrize(
    ("target", "failure"),
    [
        ("stream", "undeclared"),
        ("cuboid", "undeclared"),
        ("sample", "missing"),
        ("sample", "undeclared"),
    ],
)
def test_load_r2_frame_rejects_unclosed_coordinate_system_references(
    tmp_path: Path,
    target: str,
    failure: str,
) -> None:
    payload = _r2_payload()
    if target == "stream":
        owner = payload["openlabel"]["streams"]["s110_camera_basler_south1_8mm"]
        field = "coordinate_system"
    elif target == "cuboid":
        owner = payload["openlabel"]["frames"]["321"]["objects"]["vehicle-1"]["object_data"][
            "cuboid"
        ]
        field = "coordinate_system"
    else:
        attributes = payload["openlabel"]["frames"]["321"]["objects"]["vehicle-1"]["object_data"][
            "cuboid"
        ]["attributes"]["text"]
        owner = next(attribute for attribute in attributes if attribute["name"] == "sensor_id")
        field = "val"
    if failure == "missing":
        del owner[field]
    else:
        owner[field] = "unknown_coordinate_system"
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    expected = "sensor_id" if target == "sample" and failure == "missing" else "coordinate system"
    with pytest.raises(ValueError, match=expected):
        load_r2_frame(path, subset="R2_S1")


@pytest.mark.parametrize(
    ("needle", "replacement"),
    [
        ('"frames": {"321":', '"frames": {"321": {}, "321":'),
        ('"objects": {"vehicle-1":', '"objects": {"vehicle-1": {}, "vehicle-1":'),
    ],
)
def test_load_r2_frame_rejects_duplicate_frame_and_object_keys(
    tmp_path: Path,
    needle: str,
    replacement: str,
) -> None:
    raw_payload = json.dumps(_r2_payload())
    assert needle in raw_payload
    path = tmp_path / "1688626890_123456789_s110_lidar_ouster_south.json"
    path.write_text(raw_payload.replace(needle, replacement, 1), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_r2_frame(path, subset="R2_S1")


def test_reference_speed_is_four_mps_and_segments_gaps_over_point_two_seconds() -> None:
    identity = ("R2_S1", "s110_lidar_ouster_south", "vehicle-1")
    first = _linear_track(identity, start_ns=0, start_x=0.0)
    second = _linear_track(identity, start_ns=1_300_000_000, start_x=5.2)

    references, exclusions = derive_lidar_annotation_speeds([*first, *second])

    assert exclusions == []
    assert [reference.segment_index for reference in references] == [0, 1]
    assert all(reference.identity == identity for reference in references)
    assert all(reference.speed_mps == pytest.approx(4.0, abs=1e-9) for reference in references)
    assert all(reference.speed_kmh == pytest.approx(14.4, abs=1e-9) for reference in references)
    assert all(reference.path_length_m == pytest.approx(4.0, abs=1e-9) for reference in references)
    assert all(reference.source == "tumtraf_lidar_annotation_track" for reference in references)
    assert all(
        reference.method == "time_resampled_savgol_w5_p2_median_step_speed_v2"
        for reference in references
    )
    assert all(
        reference.within_track_speed_sigma_mps == pytest.approx(0.0, abs=1e-9)
        for reference in references
    )


def test_reference_speed_reports_annotation_track_step_dispersion() -> None:
    identity = ("R2_S1", "s110_lidar_ouster_south", "variable-speed")
    positions = (0.0, 0.2, 0.8, 1.0, 1.6, 1.8, 2.4, 2.6, 3.2, 3.4, 4.0)
    samples = [
        _sample(identity, timestamp_ns=index * 100_000_000, x=position)
        for index, position in enumerate(positions)
    ]

    references, exclusions = derive_lidar_annotation_speeds(samples)

    assert exclusions == []
    assert len(references) == 1
    assert references[0].within_track_speed_sigma_mps == pytest.approx(1.10136, abs=1e-9)


def test_reference_speed_uses_true_time_for_uneven_sampling() -> None:
    identity = ("R2_S1", "s110_lidar_ouster_south", "uneven-sampling")
    timestamps_ns = (
        0,
        100_000_000,
        300_000_000,
        400_000_000,
        600_000_000,
        700_000_000,
        900_000_000,
        1_000_000_000,
        1_200_000_000,
        1_300_000_000,
        1_500_000_000,
    )
    samples = [
        _sample(identity, timestamp_ns=timestamp_ns, x=4.0 * timestamp_ns / 1e9)
        for timestamp_ns in timestamps_ns
    ]

    references, exclusions = derive_lidar_annotation_speeds(samples)

    assert exclusions == []
    assert len(references) == 1
    assert references[0].speed_mps == pytest.approx(4.0, abs=1e-9)
    assert references[0].within_track_speed_sigma_mps == pytest.approx(0.0, abs=1e-9)
    assert references[0].path_length_m == pytest.approx(6.0, abs=1e-9)


def test_identity_keeps_north_and_south_separate_and_excludes_non_allowed_classes() -> None:
    uuid = "shared-uuid"
    north = _linear_track(("R2_S1", "s110_lidar_ouster_north", uuid), start_ns=0)
    south = _linear_track(("R2_S1", "s110_lidar_ouster_south", uuid), start_ns=0)
    van = _linear_track(
        ("R2_S1", "s110_lidar_ouster_south", "van-1"),
        start_ns=0,
        class_name="VAN",
    )
    pedestrian = _linear_track(
        ("R2_S1", "s110_lidar_ouster_south", "person-1"),
        start_ns=0,
        class_name="PEDESTRIAN",
    )

    references, exclusions = derive_lidar_annotation_speeds([*north, *south, *van, *pedestrian])

    assert {reference.identity for reference in references} == {
        ("R2_S1", "s110_lidar_ouster_north", uuid),
        ("R2_S1", "s110_lidar_ouster_south", uuid),
    }
    assert {exclusion.reason for exclusion in exclusions} == {
        "class_not_allowed:PEDESTRIAN",
        "class_not_allowed:VAN",
    }


def test_reference_speed_rejects_non_increasing_timestamps() -> None:
    identity = ("R2_S1", "s110_lidar_ouster_south", "vehicle-1")
    samples = _linear_track(identity, start_ns=0)
    samples.append(_sample(identity, timestamp_ns=500_000_000, x=99.0))

    references, exclusions = derive_lidar_annotation_speeds(samples)

    assert references == []
    assert [exclusion.reason for exclusion in exclusions] == ["non_increasing_timestamps"]


def test_reference_speed_excludes_missing_coordinate_system() -> None:
    identity = ("R2_S1", "s110_lidar_ouster_south", "missing-coordinates")
    samples = _linear_track(identity, start_ns=0, coordinate_system=None)

    references, exclusions = derive_lidar_annotation_speeds(samples)

    assert references == []
    assert [exclusion.reason for exclusion in exclusions] == ["coordinate_system_missing"]


def test_reference_speed_excludes_mixed_coordinate_systems() -> None:
    identity = ("R2_S1", "s110_lidar_ouster_south", "mixed-coordinates")
    samples = _linear_track(identity, start_ns=0)
    samples[-1] = replace(samples[-1], coordinate_system="s110_lidar_ouster_south")

    references, exclusions = derive_lidar_annotation_speeds(samples)

    assert references == []
    assert [exclusion.reason for exclusion in exclusions] == ["inconsistent_coordinate_system"]


def test_reference_speed_reports_each_quality_gate() -> None:
    too_few = _linear_track(
        ("R2_S1", "s110_lidar_ouster_south", "few"),
        start_ns=0,
        point_count=9,
        duration_ns=1_000_000_000,
    )
    too_short = _linear_track(
        ("R2_S1", "s110_lidar_ouster_south", "short"),
        start_ns=0,
        duration_ns=900_000_000,
    )
    too_still = _linear_track(
        ("R2_S1", "s110_lidar_ouster_south", "still"),
        start_ns=0,
        speed_mps=1.0,
    )

    references, exclusions = derive_lidar_annotation_speeds([*too_few, *too_short, *too_still])

    assert references == []
    assert {exclusion.identity[2]: exclusion.reason for exclusion in exclusions} == {
        "few": "too_few_points",
        "short": "duration_below_1s",
        "still": "path_length_below_2m",
    }


def test_static_camera_projection_propagates_pixel_covariance_without_objects() -> None:
    calibration = _downward_camera_calibration()
    plane = RoadPlane(
        coordinate_system="map",
        normal=(0.0, 0.0, 1.0),
        offset_m=0.0,
    )

    first = project_camera_pixel_to_road_plane(
        calibration,
        camera_stream="camera",
        bottom_center_px=(0.0, 0.0),
        pixel_covariance_px=((4.0, 0.0), (0.0, 9.0)),
        road_plane=plane,
        road_longitudinal_axis=(1.0, 0.0, 0.0),
    )
    second = project_camera_pixel_to_road_plane(
        calibration,
        camera_stream="camera",
        bottom_center_px=(0.0, 0.0),
        pixel_covariance_px=((4.0, 0.0), (0.0, 9.0)),
        road_plane=plane,
        road_longitudinal_axis=(1.0, 0.0, 0.0),
    )

    assert first == second
    assert first.world_point_m == pytest.approx((0.0, 0.0, 0.0))
    assert first.longitudinal_position_m == pytest.approx(0.0)
    assert first.world_covariance_m2[0] == pytest.approx((0.0004, 0.0, 0.0))
    assert first.world_covariance_m2[1] == pytest.approx((0.0, 0.0009, 0.0))
    assert first.world_covariance_m2[2] == pytest.approx((0.0, 0.0, 0.0))
    assert first.longitudinal_variance_m2 == pytest.approx(0.0004)


def test_static_camera_projection_rejects_nonplanar_axis_and_missing_stream() -> None:
    calibration = _downward_camera_calibration()
    plane = RoadPlane("map", (0.0, 0.0, 1.0), 0.0)
    arguments = {
        "bottom_center_px": (0.0, 0.0),
        "pixel_covariance_px": ((1.0, 0.0), (0.0, 1.0)),
        "road_plane": plane,
    }

    with pytest.raises(ValueError, match="road plane"):
        project_camera_pixel_to_road_plane(
            calibration,
            camera_stream="camera",
            road_longitudinal_axis=(2**-0.5, 0.0, 2**-0.5),
            **arguments,
        )
    with pytest.raises(ValueError, match="camera stream"):
        project_camera_pixel_to_road_plane(
            calibration,
            camera_stream="missing",
            road_longitudinal_axis=(1.0, 0.0, 0.0),
            **arguments,
        )


def test_reference_longitudinal_ols_reports_reference_clock_support() -> None:
    calibration = _downward_camera_calibration()
    plane = RoadPlane("map", (0.0, 0.0, 1.0), 0.0)
    identity = ("R2_S1", "map", "sealed-reference")
    samples = [
        _sample(
            identity,
            timestamp_ns=index * 100_000_000,
            x=float(index),
            coordinate_system="map",
        )
        for index in range(11)
    ]

    estimate = estimate_reference_longitudinal_speed(
        samples,
        calibration=calibration,
        reference_window_start_timestamp_ns=0,
        reference_window_end_timestamp_ns=1_000_000_000,
        road_plane=plane,
        road_longitudinal_axis=(1.0, 0.0, 0.0),
    )

    assert estimate.sample_count == 11
    assert estimate.actual_start_timestamp_ns == 0
    assert estimate.actual_end_timestamp_ns == 1_000_000_000
    assert estimate.sample_span_s == pytest.approx(1.0)
    assert estimate.window_coverage == pytest.approx(1.0)
    assert estimate.slope_mps == pytest.approx(10.0)
    assert estimate.speed_kmh == pytest.approx(36.0)


def test_static_projection_rejects_ill_conditioned_intrinsics_and_near_horizon() -> None:
    plane = RoadPlane("map", (0.0, 0.0, 1.0), 0.0)
    calibration = _downward_camera_calibration()
    intrinsic = calibration.camera_intrinsics["camera"]
    ill_conditioned = replace(
        calibration,
        camera_intrinsics={
            "camera": replace(
                intrinsic,
                camera_matrix_3x4=(
                    1e-5,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    100.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                ),
            )
        },
    )
    with pytest.raises(ValueError, match="ill-conditioned"):
        project_camera_pixel_to_road_plane(
            ill_conditioned,
            camera_stream="camera",
            bottom_center_px=(0.0, 0.0),
            pixel_covariance_px=((1.0, 0.0), (0.0, 1.0)),
            road_plane=plane,
            road_longitudinal_axis=(1.0, 0.0, 0.0),
        )

    angle = math.pi / 2.0 + 0.005
    near_horizon = replace(
        calibration,
        coordinate_systems={
            "map": CoordinateSystemPose(None, _identity4()),
            "camera": CoordinateSystemPose(
                "map",
                (
                    math.cos(angle),
                    0.0,
                    math.sin(angle),
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    -math.sin(angle),
                    0.0,
                    math.cos(angle),
                    10.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
            ),
        },
    )
    with pytest.raises(ValueError, match="horizon"):
        project_camera_pixel_to_road_plane(
            near_horizon,
            camera_stream="camera",
            bottom_center_px=(0.0, 0.0),
            pixel_covariance_px=((1.0, 0.0), (0.0, 1.0)),
            road_plane=plane,
            road_longitudinal_axis=(1.0, 0.0, 0.0),
        )


def test_static_projection_enforces_frozen_intersection_distance_gate() -> None:
    plane = RoadPlane("map", (0.0, 0.0, 1.0), 0.0)
    calibration = _downward_camera_calibration()

    def calibration_with_incidence(incidence_cosine: float) -> EmbeddedCalibration:
        angle = math.pi / 2.0 + math.asin(incidence_cosine)
        return replace(
            calibration,
            coordinate_systems={
                "map": CoordinateSystemPose(None, _identity4()),
                "camera": CoordinateSystemPose(
                    "map",
                    (
                        math.cos(angle),
                        0.0,
                        math.sin(angle),
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                        0.0,
                        -math.sin(angle),
                        0.0,
                        math.cos(angle),
                        10.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                    ),
                ),
            },
        )

    arguments = {
        "camera_stream": "camera",
        "bottom_center_px": (0.0, 0.0),
        "pixel_covariance_px": ((1.0, 0.0), (0.0, 1.0)),
        "road_plane": plane,
        "road_longitudinal_axis": (1.0, 0.0, 0.0),
    }
    with pytest.raises(ValueError, match="distance gate"):
        project_camera_pixel_to_road_plane(
            calibration_with_incidence(0.02),
            **arguments,
        )

    projection = project_camera_pixel_to_road_plane(
        calibration_with_incidence(0.04),
        **arguments,
    )
    assert np.linalg.norm(np.asarray(projection.world_point_m) - np.asarray((0.0, 0.0, 10.0))) == (
        pytest.approx(250.0)
    )


def test_noncommuting_pose_and_frame_transform_have_frozen_direction() -> None:
    calibration = _noncommuting_camera_calibration()
    camera_to_map = tumtraf_module._transform_between(calibration, "camera", "map")
    map_to_camera = tumtraf_module._transform_between(calibration, "map", "camera")
    assert camera_to_map == pytest.approx(
        np.asarray(
            (
                (0.0, 1.0, 0.0, 3.0),
                (1.0, 0.0, 0.0, -2.0),
                (0.0, 0.0, -1.0, 10.0),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
    )
    assert map_to_camera @ camera_to_map == pytest.approx(np.eye(4))

    projection = project_camera_pixel_to_road_plane(
        calibration,
        camera_stream="camera",
        bottom_center_px=(10.0, 20.0),
        pixel_covariance_px=((1.0, 0.0), (0.0, 1.0)),
        road_plane=RoadPlane("map", (0.0, 0.0, 1.0), 0.0),
        road_longitudinal_axis=(1.0, 0.0, 0.0),
    )
    assert projection.world_point_m == pytest.approx((5.0, -1.0, 0.0))


def _downward_camera_calibration() -> EmbeddedCalibration:
    camera_to_map = (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    return EmbeddedCalibration(
        coordinate_systems={
            "map": CoordinateSystemPose(None, _identity4()),
            "camera": CoordinateSystemPose("map", camera_to_map),
        },
        frame_transforms={},
        camera_intrinsics={
            "camera": CameraIntrinsics(
                camera_matrix_3x4=(
                    100.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    100.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                ),
                width_px=200,
                height_px=200,
                coordinate_system="camera",
            )
        },
        stream_coordinate_systems={"camera": "camera"},
    )


def _noncommuting_camera_calibration() -> EmbeddedCalibration:
    camera_to_rig = (
        1.0,
        0.0,
        0.0,
        1.0,
        0.0,
        -1.0,
        0.0,
        2.0,
        0.0,
        0.0,
        -1.0,
        10.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    rig_to_map = (
        0.0,
        -1.0,
        0.0,
        5.0,
        1.0,
        0.0,
        0.0,
        -3.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    return EmbeddedCalibration(
        coordinate_systems={
            "camera": CoordinateSystemPose("rig", camera_to_rig),
            "rig": CoordinateSystemPose(None, None),
            "map": CoordinateSystemPose(None, None),
        },
        frame_transforms={"rig_to_map": FrameTransform("rig", "map", rig_to_map)},
        camera_intrinsics={
            "camera": CameraIntrinsics(
                camera_matrix_3x4=(
                    100.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    100.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                ),
                width_px=200,
                height_px=200,
                coordinate_system="camera",
            )
        },
        stream_coordinate_systems={"camera": "camera"},
    )


def _linear_track(
    identity: tuple[str, str, str],
    *,
    start_ns: int,
    start_x: float = 0.0,
    speed_mps: float = 4.0,
    class_name: str = "CAR",
    point_count: int = 11,
    duration_ns: int = 1_000_000_000,
    coordinate_system: str | None = "s110_base",
) -> list[R2ObjectSample]:
    return [
        _sample(
            identity,
            timestamp_ns=start_ns + round(index * duration_ns / (point_count - 1)),
            x=start_x + speed_mps * index * duration_ns / (point_count - 1) / 1e9,
            class_name=class_name,
            coordinate_system=coordinate_system,
        )
        for index in range(point_count)
    ]


def _sample(
    identity: tuple[str, str, str],
    *,
    timestamp_ns: int,
    x: float,
    class_name: str = "CAR",
    coordinate_system: str | None = "s110_base",
) -> R2ObjectSample:
    subset, sensor_id, uuid = identity
    return R2ObjectSample(
        subset=subset,
        sensor_id=sensor_id,
        uuid=uuid,
        frame_id=str(timestamp_ns),
        timestamp_ns=timestamp_ns,
        class_name=class_name,
        center_m=(x, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        size_lwh_m=(4.5, 1.8, 1.6),
        coordinate_system=coordinate_system,
        body_color=None,
        occlusion_level=None,
        num_points=20,
        track_history_m=(),
        bboxes_cxcywh=(),
    )


def _r2_payload() -> dict[str, Any]:
    return {
        "openlabel": {
            "objects": {"wrong-level-object": {}},
            "coordinate_systems": {
                "s110_base": {
                    "parent": "",
                    "pose_wrt_parent": {"matrix4x4": _matrix4()},
                },
                "s110_lidar_ouster_south": {
                    "parent": "s110_base",
                    "pose_wrt_parent": {"matrix4x4": _matrix4()},
                },
                "s110_camera_basler_south1_8mm": {
                    "parent": "s110_base",
                    "pose_wrt_parent": {"matrix4x4": _matrix4()},
                },
            },
            "streams": {
                "s110_camera_basler_south1_8mm": {
                    "coordinate_system": "s110_camera_basler_south1_8mm",
                    "stream_properties": {
                        "intrinsics_pinhole": {
                            "camera_matrix_3x4": [
                                [1400, 0, 960, 0],
                                [0, 1400, 600, 0],
                                [0, 0, 1, 0],
                            ],
                            "width_px": 1920,
                            "height_px": 1200,
                        }
                    },
                }
            },
            "frames": {
                "321": {
                    "frame_properties": {
                        "timestamp": 1688626890.1234567,
                        "transforms": {
                            "south_to_base": {
                                "src": "s110_lidar_ouster_south",
                                "dst": "s110_base",
                                "transform_src_to_dst": {"matrix4x4": _matrix4()},
                            }
                        },
                    },
                    "objects": {
                        "vehicle-1": {
                            "object_data": {
                                "type": "CAR",
                                "cuboid": {
                                    "coordinate_system": "s110_base",
                                    "val": [
                                        1.5,
                                        2.5,
                                        0.5,
                                        0,
                                        0,
                                        0,
                                        1,
                                        4.5,
                                        1.8,
                                        1.6,
                                    ],
                                    "attributes": {
                                        "text": [
                                            {"name": "body_color", "val": "BLUE"},
                                            {
                                                "name": "occlusion_level",
                                                "val": "NOT_OCCLUDED",
                                            },
                                            {
                                                "name": "sensor_id",
                                                "val": "s110_lidar_ouster_south",
                                            },
                                        ],
                                        "num": [{"name": "num_points", "val": 42}],
                                        "vec": [
                                            {
                                                "name": "track_history",
                                                "val": [-1, 2.5, 0.5, 0, 2.5, 0.5],
                                            }
                                        ],
                                    },
                                },
                                "bbox": [],
                            }
                        }
                    },
                }
            },
        }
    }


def _matrix4() -> list[list[int]]:
    return [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]


def _identity4() -> tuple[float, ...]:
    return (
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
