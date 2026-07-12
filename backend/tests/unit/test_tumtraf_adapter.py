from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from infrastructure.benchmarks.tumtraf import (
    R2ObjectSample,
    derive_lidar_annotation_speeds,
    load_r2_frame,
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
    assert all(reference.source == "tumtraf_lidar_annotation_track" for reference in references)
    assert all(reference.method == "savgol_w5_p2_median_step_speed_v1" for reference in references)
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
    assert references[0].within_track_speed_sigma_mps > 0.0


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
        "still": "displacement_below_2m",
    }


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


def _r2_payload() -> dict[str, object]:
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
            },
            "streams": {
                "s110_camera_basler_south1_8mm": {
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
                    }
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
