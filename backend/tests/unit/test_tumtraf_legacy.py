from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_NORMALIZED_CORNERS = {
    "bottom_left_front": [0.10, 0.20],
    "bottom_left_back": [0.20, 0.20],
    "bottom_right_back": [0.30, 0.20],
    "bottom_right_front": [0.40, 0.20],
    "top_left_front": [0.10, 0.10],
    "top_left_back": [0.20, 0.10],
    "top_right_back": [0.30, 0.10],
    "top_right_front": [0.40, 0.10],
}


def _legacy() -> ModuleType:
    return importlib.import_module("infrastructure.benchmarks.tumtraf_legacy")


def _payload(
    *,
    image_file_name: str | None = "frame.jpg",
    point_cloud_file_name: str | None = None,
    timestamp_s: float = 1.0,
    object_id: str = "track-1",
    corners: dict[str, list[float]] | None = None,
    include_box3d: bool = False,
) -> dict[str, Any]:
    seconds = int(timestamp_s)
    payload: dict[str, Any] = {
        "labels": [
            {
                "id": object_id,
                "category": "CAR",
                "box3d_projected": corners or _NORMALIZED_CORNERS,
            }
        ],
        "timestamp_secs": seconds,
        "timestamp_nsecs": round((timestamp_s - seconds) * 1_000_000_000),
    }
    if image_file_name is not None:
        payload["image_file_name"] = image_file_name
    if point_cloud_file_name is not None:
        payload["point_cloud_file_name"] = point_cloud_file_name
    if include_box3d:
        payload["labels"][0]["box3d"] = {
            "dimension": {"length": 4.2, "width": 1.8, "height": 1.5},
            "location": {"x": 10.0, "y": 2.0, "z": 0.0},
            "orientation": {"rotationYaw": 0.1},
        }
    return payload


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _load(
    tmp_path: Path,
    payload: dict[str, Any],
    *,
    release: str,
    subset: str,
    sensor_id: str,
    coordinate_mode: str,
    image_size: tuple[int, int] = (1920, 1200),
) -> Any:
    module = _legacy()
    media_paths: list[Path] = []
    if "image_file_name" in payload:
        media_path = tmp_path / Path(payload["image_file_name"]).with_suffix(".png").name
        media_path.write_bytes(b"png")
        media_paths.append(media_path)
    return module.load_legacy_frame(
        _write_json(tmp_path / f"{release}_{subset}_{len(list(tmp_path.iterdir()))}.json", payload),
        release=release,
        subset=subset,
        sensor_id=sensor_id,
        coordinate_mode=coordinate_mode,
        image_size=image_size,
        available_media=media_paths,
    )


def test_r0_projected_labels_are_legacy_not_openlabel_and_map_jpg_to_png(tmp_path: Path) -> None:
    frame = _load(
        tmp_path,
        _payload(image_file_name="1650000000_s040_camera_basler_north_16mm.jpg"),
        release="R0",
        subset="R0_S1",
        sensor_id="s040_camera_basler_north_16mm",
        coordinate_mode="normalized",
    )

    assert frame.coordinate_mode == "normalized"
    assert frame.schema_kind == "projected_only"
    assert frame.media_path is not None
    assert frame.media_path.name == "1650000000_s040_camera_basler_north_16mm.png"
    assert frame.labels[0].projected_corners_px["bottom_left_front"] == (192.0, 240.0)
    assert frame.no_speed_ground_truth is True


@pytest.mark.parametrize("invalid", [True, "0.10"])
def test_projected_corners_reject_coerced_numeric_values(
    tmp_path: Path,
    invalid: object,
) -> None:
    corners = {name: list(point) for name, point in _NORMALIZED_CORNERS.items()}
    corners["bottom_left_front"][0] = invalid

    with pytest.raises(ValueError, match="values must be numeric"):
        _load(
            tmp_path,
            _payload(corners=corners),
            release="R0",
            subset="R0_S1",
            sensor_id="s040_camera_basler_north_16mm",
            coordinate_mode="normalized",
        )


def test_openlabel_payload_is_rejected_by_legacy_gate(tmp_path: Path) -> None:
    module = _legacy()
    path = _write_json(tmp_path / "openlabel.json", {"openlabel": {"frames": {}}})

    with pytest.raises(ValueError, match="OpenLABEL"):
        module.load_legacy_frame(
            path,
            release="R0",
            subset="R0_S1",
            sensor_id="s040_camera_basler_north_16mm",
            coordinate_mode="normalized",
            image_size=(1920, 1200),
            available_media=[],
        )


def test_hybrid_openlabel_and_legacy_payload_is_rejected() -> None:
    module = _legacy()
    payload = _payload()
    payload["openlabel"] = {"frames": {}}

    with pytest.raises(ValueError, match="OpenLABEL"):
        module.classify_legacy_schema(payload)


def test_schema_classifier_distinguishes_projected_camera3d_and_lidar3d() -> None:
    module = _legacy()

    assert module.classify_legacy_schema(_payload()) == "projected_only"
    assert module.classify_legacy_schema(_payload(include_box3d=True)) == "camera_3d"
    assert (
        module.classify_legacy_schema(
            _payload(
                image_file_name=None,
                point_cloud_file_name="frame.pcd",
                include_box3d=True,
            )
        )
        == "lidar_3d"
    )


def test_schema_classifier_rejects_mixed_label_shapes() -> None:
    module = _legacy()
    payload = _payload(include_box3d=True)
    payload["labels"].append(
        {"id": "track-2", "category": "TRUCK", "box3d_projected": _NORMALIZED_CORNERS}
    )

    with pytest.raises(ValueError, match="mixed legacy label schemas"):
        module.classify_legacy_schema(payload)


@pytest.mark.parametrize("field", ["dimension", "location", "orientation"])
def test_camera_3d_rejects_empty_required_mappings(field: str) -> None:
    module = _legacy()
    payload = _payload(include_box3d=True)
    payload["labels"][0]["box3d"][field] = {}

    with pytest.raises(ValueError, match=rf"box3d\.{field}.*non-empty"):
        module.classify_legacy_schema(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dimension", {"garbage": 1.0}),
        ("location", {"x": 1.0, "y": 2.0, "z": 3.0, "extra": 4.0}),
        ("orientation", {"yaw": 0.1}),
    ],
)
def test_camera_3d_requires_exact_official_fields(
    field: str,
    value: dict[str, float],
) -> None:
    module = _legacy()
    payload = _payload(include_box3d=True)
    payload["labels"][0]["box3d"][field] = value

    with pytest.raises(ValueError, match=rf"box3d\.{field}.*official fields"):
        module.classify_legacy_schema(payload)


@pytest.mark.parametrize("invalid", [None, True, float("nan"), float("inf")])
def test_camera_3d_requires_finite_numeric_values(invalid: Any) -> None:
    module = _legacy()
    payload = _payload(include_box3d=True)
    payload["labels"][0]["box3d"]["orientation"]["rotationYaw"] = invalid

    with pytest.raises(ValueError, match=r"box3d\.orientation.*finite numeric"):
        module.classify_legacy_schema(payload)


@pytest.mark.parametrize(
    ("release", "mode", "error"),
    [("R0", "pixel", "R0 requires normalized"), ("R1", "normalized", "R1 requires pixel")],
)
def test_coordinate_mode_must_be_explicit_and_match_release(
    tmp_path: Path,
    release: str,
    mode: str,
    error: str,
) -> None:
    module = _legacy()
    path = _write_json(tmp_path / "labels.json", _payload())

    with pytest.raises(ValueError, match=error):
        module.load_legacy_frame(
            path,
            release=release,
            subset=f"{release}_S1",
            sensor_id="s040_camera_basler_north_16mm",
            coordinate_mode=mode,
            image_size=(1920, 1200),
            available_media=[],
        )


def test_r1_pixel_coordinates_are_not_numerically_reclassified(tmp_path: Path) -> None:
    frame = _load(
        tmp_path,
        _payload(corners=_NORMALIZED_CORNERS),
        release="R1",
        subset="R1_S1",
        sensor_id="s040_camera_basler_north_16mm",
        coordinate_mode="pixel",
    )

    assert frame.coordinate_mode == "pixel"
    assert frame.labels[0].projected_corners_px["bottom_left_front"] == (0.1, 0.2)


def test_r0_s2_north_south_sensor_conflict_is_an_explicit_exclusion(tmp_path: Path) -> None:
    module = _legacy()
    frame = _load(
        tmp_path,
        _payload(image_file_name="1650000000_s050_camera_basler_south_16mm.jpg"),
        release="R0",
        subset="R0_S2",
        sensor_id="s040_camera_basler_north_16mm",
        coordinate_mode="normalized",
    )

    row = module.audit_legacy_sequence([frame])[0]

    assert row.rejected is True
    assert "r0_s2_sensor_conflict" in row.exclusion_reasons


def test_time_gap_over_200ms_breaks_id_continuity(tmp_path: Path) -> None:
    module = _legacy()
    first = _load(
        tmp_path,
        _payload(image_file_name="first.jpg", timestamp_s=1.0),
        release="R0",
        subset="R0_S1",
        sensor_id="s040_camera_basler_north_16mm",
        coordinate_mode="normalized",
    )
    second = _load(
        tmp_path,
        _payload(image_file_name="second.jpg", timestamp_s=1.201),
        release="R0",
        subset="R0_S1",
        sensor_id="s040_camera_basler_north_16mm",
        coordinate_mode="normalized",
    )

    rows = module.audit_legacy_sequence([second, first])

    assert rows[1].id_continuity == 0.0
    assert "timestamp_gap_exceeds_0_2s" in rows[1].exclusion_reasons


def test_blank_stable_id_is_rejected_and_excluded_from_continuity(tmp_path: Path) -> None:
    module = _legacy()
    frames = [
        _load(
            tmp_path,
            _payload(image_file_name="first.jpg", timestamp_s=1.0),
            release="R0",
            subset="R0_S1",
            sensor_id="s040_camera_basler_north_16mm",
            coordinate_mode="normalized",
        ),
        _load(
            tmp_path,
            _payload(image_file_name="second.jpg", timestamp_s=1.1),
            release="R0",
            subset="R0_S1",
            sensor_id="s040_camera_basler_north_16mm",
            coordinate_mode="normalized",
        ),
        _load(
            tmp_path,
            _payload(image_file_name="blank.jpg", timestamp_s=1.2, object_id="   "),
            release="R0",
            subset="R0_S1",
            sensor_id="s040_camera_basler_north_16mm",
            coordinate_mode="normalized",
        ),
    ]

    rows = module.audit_legacy_sequence(frames)
    summary = module.summarize_legacy_audit(rows)

    assert frames[2].labels[0].object_id is None
    assert rows[2].rejected is True
    assert rows[2].id_continuity is None
    assert "stable_object_id_missing" in rows[2].exclusion_reasons
    assert summary["id_continuity"] == 1.0


def test_missing_world_coordinates_and_camera_are_descriptive_exclusions(tmp_path: Path) -> None:
    module = _legacy()
    projected = _load(
        tmp_path,
        _payload(),
        release="R0",
        subset="R0_S1",
        sensor_id="s040_camera_basler_north_16mm",
        coordinate_mode="normalized",
    )
    lidar = _load(
        tmp_path,
        _payload(
            image_file_name=None,
            point_cloud_file_name="frame.pcd",
            include_box3d=True,
        ),
        release="R0",
        subset="R0_S3",
        sensor_id="s040_lidar",
        coordinate_mode="normalized",
    )

    projected_row, lidar_row = module.audit_legacy_sequence([projected, lidar])

    assert "world_coordinates_missing" in projected_row.exclusion_reasons
    assert "camera_frame_missing" in lidar_row.exclusion_reasons
    assert projected_row.no_speed_ground_truth is True
    assert lidar_row.no_speed_ground_truth is True


def test_summary_exposes_only_descriptive_metrics(tmp_path: Path) -> None:
    module = _legacy()
    first = _load(
        tmp_path,
        _payload(image_file_name="first.jpg", timestamp_s=1.0),
        release="R0",
        subset="R0_S1",
        sensor_id="s040_camera_basler_north_16mm",
        coordinate_mode="normalized",
    )
    second = _load(
        tmp_path,
        _payload(image_file_name="second.jpg", timestamp_s=1.1),
        release="R0",
        subset="R0_S1",
        sensor_id="s040_camera_basler_north_16mm",
        coordinate_mode="normalized",
    )

    rows = module.audit_legacy_sequence([first, second])
    summary = module.summarize_legacy_audit(rows)

    assert {(row.coordinate_mode, row.schema_kind) for row in rows} == {
        ("normalized", "projected_only")
    }
    assert summary == {
        "no_speed_ground_truth": True,
        "coordinate_mode_counts": {"normalized": 2},
        "schema_kind_counts": {"projected_only": 2},
        "detection_coverage": 1.0,
        "id_continuity": 1.0,
        "rejection_rate": 0.0,
    }


@pytest.mark.parametrize("metric", ["speed_mae", "mae", "rmse", "speed_kmh"])
def test_any_speed_metric_request_hard_fails(metric: str) -> None:
    module = _legacy()

    with pytest.raises(ValueError, match="no speed ground truth"):
        module.summarize_legacy_audit([], metrics=[metric])


def test_speed_ground_truth_event_generation_hard_fails() -> None:
    module = _legacy()

    with pytest.raises(ValueError, match="SpeedGroundTruthEvent"):
        module.build_speed_ground_truth_events([])
