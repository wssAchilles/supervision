from __future__ import annotations

import importlib
import json
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest


def _infra() -> ModuleType:
    return importlib.import_module("infrastructure.benchmarks.infra_3drc")


def _calibration_payload(*, scene_18_aliases: bool = False) -> dict[str, Any]:
    aliases = {
        "lidar_01_to_camera_01": "lidar_01_01_to_camera_01",
        "lidar_01_to_ground": "lidar_01_01_to_ground",
        "radar_01_to_lidar_01": "radar_01_to_lidar_01_01",
    }
    transforms = []
    for name in (
        "lidar_01_to_camera_01",
        "radar_01_to_camera_01",
        "lidar_01_to_ground",
        "radar_01_to_lidar_01",
    ):
        transforms.append(
            {
                "calibration": aliases.get(name, name) if scene_18_aliases else name,
                "calibration_type": "extrinsic",
                "T": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            }
        )
    transforms.append(
        {
            "calibration": "camera_01",
            "calibration_type": "intrinsic",
            "k": [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]],
            "D": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    return {"calibration": transforms}


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_scene_18_accepts_only_exact_aliases_and_records_provenance(tmp_path: Path) -> None:
    module = _infra()
    calibration_path = _write_json(
        tmp_path / "calibration.json",
        _calibration_payload(scene_18_aliases=True),
    )

    calibration = module.load_calibration(calibration_path, scene_id="INFRA-3DRC_scene-18")

    assert calibration.provenance == {
        "lidar_01_to_camera_01": "lidar_01_01_to_camera_01",
        "radar_01_to_camera_01": "radar_01_to_camera_01",
        "lidar_01_to_ground": "lidar_01_01_to_ground",
        "radar_01_to_lidar_01": "radar_01_to_lidar_01_01",
        "camera_01": "camera_01",
    }

    payload = _calibration_payload(scene_18_aliases=True)
    payload["calibration"][0]["calibration"] = "prefix_lidar_01_01_to_camera_01"
    _write_json(calibration_path, payload)
    with pytest.raises(ValueError, match="lidar_01_to_camera_01"):
        module.load_calibration(calibration_path, scene_id="INFRA-3DRC_scene-18")


def test_scene_20_malformed_scene_json_fails_strictly(tmp_path: Path) -> None:
    module = _infra()
    path = tmp_path / "scene.json"
    path.write_text('{"location": "Ingolstadt, Germany"', encoding="utf-8")

    with pytest.raises(ValueError, match="invalid INFRA-3DRC scene JSON"):
        module.load_scene_metadata(path)


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda payload: payload.pop("description"), "description"),
        (lambda payload: payload.update(description=""), "description"),
        (lambda payload: payload.pop("info"), "info"),
        (lambda payload: payload.update(info={}), "info"),
        (lambda payload: payload.pop("total_frames_count"), "total_frames_count"),
        (lambda payload: payload.update(total_frames_count=True), "total_frames_count"),
        (lambda payload: payload.update(total_frames_count=0), "total_frames_count"),
    ],
)
def test_scene_metadata_requires_strict_audit_fields(
    tmp_path: Path,
    mutate: Any,
    error: str,
) -> None:
    module = _infra()
    payload = {
        "location": "Ingolstadt, Germany",
        "weather": "Normal",
        "day_light": "day",
        "description": "official scene metadata",
        "info": [],
        "total_frames_count": 1,
    }
    mutate(payload)

    with pytest.raises(ValueError, match=error):
        module.load_scene_metadata(_write_json(tmp_path / "scene.json", payload))


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda payload: payload["calibration"][0].update(T=[[1.0, 0.0, 0.0, 0.0]]), "3x4"),
        (lambda payload: payload["calibration"][-1]["k"][0].__setitem__(0, float("nan")), "finite"),
        (lambda payload: payload["calibration"][-1].update(D=[0.0] * 4), "length 5"),
    ],
)
def test_calibration_rejects_wrong_shapes_and_non_finite_values(
    tmp_path: Path,
    mutate: Any,
    error: str,
) -> None:
    module = _infra()
    payload = _calibration_payload()
    mutate(payload)
    path = _write_json(tmp_path / "calibration.json", payload)

    with pytest.raises(ValueError, match=error):
        module.load_calibration(path, scene_id="INFRA-3DRC_scene-01")


@pytest.mark.parametrize("invalid", [True, "1.0"])
def test_calibration_rejects_coerced_numeric_values(
    tmp_path: Path,
    invalid: object,
) -> None:
    module = _infra()
    payload = _calibration_payload()
    payload["calibration"][0]["T"][0][0] = invalid

    with pytest.raises(ValueError, match="must be numeric"):
        module.load_calibration(
            _write_json(tmp_path / "calibration.json", payload),
            scene_id="INFRA-3DRC_scene-01",
        )


def test_project_points_uses_sensor_to_camera_direction_and_rejects_invalid_pixels() -> None:
    module = _infra()
    transform = np.array(
        [[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    camera_matrix = np.array(
        [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    result = module.project_points(
        np.array([[0.0, 0.0, 10.0], [0.0, 0.0, -1.0], [100.0, 0.0, 1.0]]),
        sensor_to_camera=transform,
        camera_matrix=camera_matrix,
        distortion=np.zeros(5),
        image_size=(100, 80),
    )

    assert result.accepted_indices == (0,)
    assert result.pixels[0] == pytest.approx((60.0, 40.0))
    assert [(item.index, item.reason) for item in result.rejections] == [
        (1, "non_positive_depth"),
        (2, "outside_image"),
    ]
    assert result.coverage == pytest.approx(1 / 3)
    assert result.claim_scope == "projection_coverage_sanity_only"


def test_numeric_ndarray_projection_avoids_object_boxing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _infra()
    original_asarray = module.np.asarray

    def tracked_asarray(value: Any, dtype: Any = None) -> Any:
        assert dtype is not object
        return original_asarray(value, dtype=dtype)

    monkeypatch.setattr(module.np, "asarray", tracked_asarray)

    result = module.project_points(
        np.array([[0.0, 0.0, 10.0]], dtype=np.float64),
        sensor_to_camera=np.eye(3, 4, dtype=np.float64),
        camera_matrix=np.eye(3, dtype=np.float64),
        distortion=np.zeros(5, dtype=np.float64),
        image_size=(100, 80),
    )

    assert result.accepted_indices == (0,)


def test_project_points_matches_official_matrix_projection_with_nonzero_distortion() -> None:
    module = _infra()

    result = module.project_points(
        np.array([[4.0, 0.0, 10.0]]),
        sensor_to_camera=np.eye(3, 4),
        camera_matrix=np.array(
            [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]],
        ),
        distortion=np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        image_size=(120, 80),
    )

    assert len(result.pixels) == 1
    assert result.pixels[0] == pytest.approx((90.0, 40.0))


def test_object_projection_audit_reports_in_image_coverage_only() -> None:
    module = _infra()
    calibration = module.InfraCalibration(
        lidar_to_camera=np.eye(3, 4),
        radar_to_camera=np.eye(3, 4),
        lidar_to_ground=np.eye(3, 4),
        radar_to_lidar=np.eye(3, 4),
        camera_matrix=np.array(
            [[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]],
        ),
        distortion=np.zeros(5),
        provenance={},
    )
    frame_object = module.InfraObject(
        image_id=7,
        association_key="det_id:11",
        det_id=11,
        track_id=101,
        bbox_xywh=(40.0, 30.0, 20.0, 20.0),
        radar_points_xyz=((0.0, 0.0, 10.0), (4.0, 0.0, 10.0)),
    )

    row = module.audit_object_projection(
        frame_object,
        calibration=calibration,
        image_size=(100, 80),
    )

    assert asdict(row) == {
        "image_id": 7,
        "association_key": "det_id:11",
        "total_point_count": 2,
        "projected_point_count": 2,
        "projection_coverage": 1.0,
        "rejection_reasons": (),
        "claim_scope": "projection_coverage_sanity_only",
    }


def test_synchronization_accepts_exact_50ms_boundary() -> None:
    module = _infra()
    frame = module.TimedSensorFrame("radar_01", 9.95, Path("radar.pcd"))

    selected = module.select_synchronized_frame(10.0, [frame])

    assert selected == frame


def test_synchronization_accepts_decimal_50ms_hard_limit() -> None:
    module = _infra()
    frame = module.TimedSensorFrame("radar_01", Decimal("9.95"), Path("radar.pcd"))

    selected = module.select_synchronized_frame(
        Decimal("10.0"),
        [frame],
        max_delta_s=Decimal("0.050"),
    )

    assert selected == frame


def test_synchronization_rejects_unparseable_real_type() -> None:
    module = _infra()
    frame = module.TimedSensorFrame("radar_01", 9.99, Path("radar.pcd"))

    with pytest.raises(ValueError, match="delta must be finite numeric"):
        module.select_synchronized_frame(10.0, [frame], max_delta_s=Fraction(1, 20))


@pytest.mark.parametrize("invalid", [True, "9.95"])
def test_sensor_frame_rejects_coerced_timestamp_values(invalid: object) -> None:
    module = _infra()

    with pytest.raises(ValueError, match="sensor timestamp must be finite numeric"):
        module.TimedSensorFrame("radar_01", invalid, Path("radar.pcd"))


@pytest.mark.parametrize("invalid", [True, "10.0"])
def test_synchronization_rejects_coerced_camera_timestamps(invalid: object) -> None:
    module = _infra()
    frame = module.TimedSensorFrame("radar_01", 9.99, Path("radar.pcd"))

    with pytest.raises(ValueError, match="camera timestamp must be finite numeric"):
        module.select_synchronized_frame(invalid, [frame])


@pytest.mark.parametrize("invalid", [True, "0.05"])
def test_synchronization_rejects_coerced_max_delta_values(invalid: object) -> None:
    module = _infra()
    frame = module.TimedSensorFrame("radar_01", 9.99, Path("radar.pcd"))

    with pytest.raises(ValueError, match="delta must be finite numeric"):
        module.select_synchronized_frame(10.0, [frame], max_delta_s=invalid)


def test_synchronization_rejects_any_value_above_50ms() -> None:
    module = _infra()
    frame = module.TimedSensorFrame("radar_01", 9.9499999999995, Path("radar.pcd"))

    with pytest.raises(ValueError, match="exceeds 0.050s"):
        module.select_synchronized_frame(10.0, [frame])


def test_synchronization_rejects_attempt_to_relax_50ms_hard_limit() -> None:
    module = _infra()
    frame = module.TimedSensorFrame("radar_01", 9.99, Path("radar.pcd"))

    with pytest.raises(ValueError, match="must not exceed 0.050s"):
        module.select_synchronized_frame(10.0, [frame], max_delta_s=0.051)


def test_synchronization_rejects_decimal_excess_above_50ms() -> None:
    module = _infra()
    frame = module.TimedSensorFrame("radar_01", 9.99, Path("radar.pcd"))

    with pytest.raises(ValueError, match="must not exceed 0.050s"):
        module.select_synchronized_frame(
            10.0,
            [frame],
            max_delta_s=Decimal("0.050000000000000001"),
        )


@pytest.mark.parametrize(
    ("frames", "error"),
    [
        ([], "missing"),
        ([("radar_01", 9.949, "old.pcd")], "exceeds"),
        ([("lidar_01", 9.99, "a.pcd"), ("lidar_01", 10.01, "b.pcd")], "ambiguous"),
    ],
)
def test_synchronization_rejects_missing_over_limit_and_equidistant_candidates(
    frames: list[tuple[str, float, str]],
    error: str,
) -> None:
    module = _infra()
    candidates = [
        module.TimedSensorFrame(sensor, timestamp, Path(path)) for sensor, timestamp, path in frames
    ]

    with pytest.raises(ValueError, match=error):
        module.select_synchronized_frame(10.0, candidates)


def test_frame_objects_join_camera_and_radar_by_det_or_track_id(tmp_path: Path) -> None:
    module = _infra()
    camera = {
        "image": {"id": 7, "width": 100, "height": 80},
        "annotations": [
            {"image_id": 7, "det_id": 11, "track_id": 101, "bbox": [40, 30, 20, 20]},
            {"image_id": 7, "track_id": 102, "bbox": [10, 10, 5, 5]},
        ],
    }
    fields = (
        "['index', 'range', 'azimuth_angle', 'elevation_angle', 'range_rate', 'rcs', 'x', 'y', 'z']"
    )
    dtypes = str(["uint16", *(["float32"] * 8)])
    radar = {
        "image": {"id": 7},
        "radar_pcd_metadata": {"fields": fields, "dtypes": dtypes},
        "objects": [
            {"det_id": 11, "points": [[0, 10, 0, 0, 0, 1, 0, 0, 10]]},
            {"track_id": 102, "points": [[1, 12, 0, 0, 0, 1, 1, 0, 10]]},
        ],
    }

    objects = module.load_frame_objects(
        _write_json(tmp_path / "camera.json", camera),
        _write_json(tmp_path / "radar.json", radar),
    )

    assert [item.association_key for item in objects] == ["det_id:11", "track_id:102"]
    assert objects[0].bbox_xywh == (40.0, 30.0, 20.0, 20.0)
    assert objects[0].radar_points_xyz == ((0.0, 0.0, 10.0),)


@pytest.mark.parametrize("invalid", [True, "40"])
def test_frame_objects_rejects_coerced_bbox_values(
    tmp_path: Path,
    invalid: object,
) -> None:
    module = _infra()
    camera = {
        "image": {"id": 7, "width": 100, "height": 80},
        "annotations": [{"image_id": 7, "det_id": 11, "bbox": [invalid, 30, 20, 20]}],
    }
    radar = {
        "image": {"id": 7},
        "radar_pcd_metadata": {
            "fields": list(module._RADAR_FIELDS),
            "dtypes": list(module._RADAR_DTYPES),
        },
        "objects": [{"det_id": 11, "points": [[0] * 9]}],
    }

    with pytest.raises(ValueError, match="bbox values must be numeric"):
        module.load_frame_objects(
            _write_json(tmp_path / "camera.json", camera),
            _write_json(tmp_path / "radar.json", radar),
        )


@pytest.mark.parametrize("invalid", [True, "0"])
def test_frame_objects_rejects_coerced_radar_point_values(
    tmp_path: Path,
    invalid: object,
) -> None:
    module = _infra()
    camera = {
        "image": {"id": 7, "width": 100, "height": 80},
        "annotations": [{"image_id": 7, "det_id": 11, "bbox": [40, 30, 20, 20]}],
    }
    point = [0] * 9
    point[6] = invalid
    radar = {
        "image": {"id": 7},
        "radar_pcd_metadata": {
            "fields": list(module._RADAR_FIELDS),
            "dtypes": list(module._RADAR_DTYPES),
        },
        "objects": [{"det_id": 11, "points": [point]}],
    }

    with pytest.raises(ValueError, match="radar point values must be numeric"):
        module.load_frame_objects(
            _write_json(tmp_path / "camera.json", camera),
            _write_json(tmp_path / "radar.json", radar),
        )


def test_radar_string_metadata_uses_literal_eval_only(tmp_path: Path) -> None:
    module = _infra()
    marker = tmp_path / "executed"
    camera = {
        "image": {"id": 1, "width": 100, "height": 80},
        "annotations": [{"image_id": 1, "det_id": 1, "bbox": [0, 0, 10, 10]}],
    }
    radar = {
        "image": {"id": 1},
        "radar_pcd_metadata": {
            "fields": f"__import__('pathlib').Path({str(marker)!r}).touch()",
            "dtypes": "['uint16']",
        },
        "objects": [{"det_id": 1, "points": [[0] * 9]}],
    }

    with pytest.raises(ValueError, match="fields"):
        module.load_frame_objects(
            _write_json(tmp_path / "camera.json", camera),
            _write_json(tmp_path / "radar.json", radar),
        )
    assert not marker.exists()


def test_dataset_layout_requires_25_ingolstadt_scenes(tmp_path: Path) -> None:
    module = _infra()
    for number in range(1, 26):
        scene_root = tmp_path / f"INFRA-3DRC_scene-{number:02d}"
        scene_root.mkdir()
        _write_json(scene_root / "calibration.json", _calibration_payload())
        _write_json(
            scene_root / "scene.json",
            {
                "location": "Ingolstadt, Germany",
                "weather": "Normal",
                "day_light": "day",
                "description": "synthetic fixture",
                "info": [],
                "total_frames_count": 1,
            },
        )

    scenes = module.validate_dataset_layout(tmp_path)

    assert len(scenes) == 25
    assert {scene.location for scene in scenes} == {"Ingolstadt, Germany"}

    _write_json(
        tmp_path / "INFRA-3DRC_scene-25" / "scene.json",
        {
            "location": "Munich, Germany",
            "weather": "Normal",
            "day_light": "day",
            "description": "synthetic fixture",
            "info": [],
            "total_frames_count": 1,
        },
    )
    with pytest.raises(ValueError, match="Ingolstadt"):
        module.validate_dataset_layout(tmp_path)
