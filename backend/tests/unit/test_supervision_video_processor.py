from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from domain.calibration.models import CalibrationPoint
from domain.calibration.service import CalibrationService
from domain.detection.models import Detection, Detections
from domain.speed.ground_contact import GroundContactPoint
from domain.speed.models import SpeedRecord
from domain.tracking.models import Track
from domain.zones.models import ZoneConfig, ZoneStats
from infrastructure.cv.video_processor import (
    OpenCVImageSequenceFrameSource,
    OpenCVVideoFrameSource,
    SupervisionVideoProcessor,
    VideoFrame,
)


class FakeDetector:
    def detect(self, _frame: object, frame_index: int, timestamp_sec: float) -> Detections:
        x1 = 10.0 + frame_index * 3.0
        return Detections(
            items=[Detection([x1, 0.0, x1 + 20.0, 10.0], 0.9, 2, "car")],
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
        )


class FakeAdapter:
    def track_and_count(
        self,
        detections: Detections,
        line_start: tuple[float, float],
        line_end: tuple[float, float],
        zone_name: str = "main_gate",
    ) -> object:
        detection = detections.items[0]
        return type(
            "AdapterResult",
            (),
            {
                "tracks": [detection.to_track(1, detections.frame_index)],
                "zone_stats": ZoneStats(zone_name, in_count=1, out_count=0),
            },
        )()


class MultiObjectAdapter:
    def track_and_count(
        self,
        detections: Detections,
        line_start: tuple[float, float],
        line_end: tuple[float, float],
        zone_name: str = "main_gate",
    ) -> object:
        tracks = [
            detection.to_track(
                90 if detection.class_id == 9 else index + 1,
                detections.frame_index,
            )
            for index, detection in enumerate(detections.items)
        ]
        return type(
            "AdapterResult",
            (),
            {
                "tracks": tracks,
                "zone_stats": ZoneStats(zone_name, in_count=1, out_count=0),
            },
        )()


class ZeroCountAdapter:
    def track_and_count(
        self,
        detections: Detections,
        line_start: tuple[float, float],
        line_end: tuple[float, float],
        zone_name: str = "main_gate",
    ) -> object:
        tracks = [
            detection.to_track(1, detections.frame_index)
            for detection in detections.items
        ]
        return type(
            "AdapterResult",
            (),
            {
                "tracks": tracks,
                "zone_stats": ZoneStats(zone_name, in_count=0, out_count=0),
            },
        )()


class SequenceDetector:
    def __init__(self, frames: dict[int, list[Detection]]) -> None:
        self.frames = frames

    def detect(self, _frame: object, frame_index: int, timestamp_sec: float) -> Detections:
        return Detections(
            items=self.frames.get(frame_index, []),
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
        )


def test_opencv_frame_source_uses_explicit_fps_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cv2

    class FakeCapture:
        def __init__(self) -> None:
            self.frames = [
                np.zeros((2, 2, 3), dtype=np.uint8),
                np.ones((2, 2, 3), dtype=np.uint8),
            ]

        def isOpened(self) -> bool:
            return True

        def get(self, property_id: int) -> float:
            if property_id == cv2.CAP_PROP_FPS:
                return 25.0
            return 0.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            if not self.frames:
                return False, None
            return True, self.frames.pop(0)

        def release(self) -> None:
            return None

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: FakeCapture())

    frames = list(OpenCVVideoFrameSource("raw.h264", fps_override=30.15).frames())

    assert [frame.frame_index for frame in frames] == [1, 2]
    assert [frame.timestamp_sec for frame in frames] == pytest.approx(
        [1 / 30.15, 2 / 30.15]
    )


@pytest.mark.parametrize("fps_override", [0.0, -1.0, float("nan"), float("inf")])
def test_opencv_frame_source_rejects_invalid_fps_override(fps_override: float) -> None:
    with pytest.raises(ValueError, match="fps_override must be finite and positive"):
        OpenCVVideoFrameSource("raw.h264", fps_override=fps_override)


def test_opencv_image_sequence_uses_frozen_order_and_timestamps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cv2

    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    decoded = {
        str(first): np.zeros((2, 2, 3), dtype=np.uint8),
        str(second): np.ones((2, 2, 3), dtype=np.uint8),
    }
    calls: list[str] = []

    def imread(path: str) -> np.ndarray | None:
        calls.append(path)
        return decoded.get(path)

    monkeypatch.setattr(cv2, "imread", imread)

    frames = list(
        OpenCVImageSequenceFrameSource(((first, 1_000_000_000), (second, 1_125_000_000))).frames()
    )

    assert calls == [str(first), str(second)]
    assert [frame.frame_index for frame in frames] == [1, 2]
    assert [frame.timestamp_sec for frame in frames] == pytest.approx([1.0, 1.125])
    assert np.array_equal(frames[0].image, decoded[str(first)])
    assert np.array_equal(frames[1].image, decoded[str(second)])


@pytest.mark.parametrize(
    "timestamps_ns",
    [(1_000_000_000, 1_000_000_000), (1_000_000_001, 1_000_000_000)],
)
def test_opencv_image_sequence_rejects_nonincreasing_timestamps(
    tmp_path: Path,
    timestamps_ns: tuple[int, int],
) -> None:
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    with pytest.raises(ValueError, match="timestamps must be strictly increasing"):
        OpenCVImageSequenceFrameSource(((first, timestamps_ns[0]), (second, timestamps_ns[1])))


def test_opencv_image_sequence_rejects_non_regular_files(tmp_path: Path) -> None:
    directory = tmp_path / "images"
    directory.mkdir()

    with pytest.raises(ValueError, match="image path must be a regular file"):
        OpenCVImageSequenceFrameSource(((directory, 1_000_000_000),))


def test_opencv_image_sequence_fails_closed_on_decode_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cv2

    image_path = tmp_path / "broken.jpg"
    image_path.write_bytes(b"not an image")
    monkeypatch.setattr(cv2, "imread", lambda _path: None)

    source = OpenCVImageSequenceFrameSource(((image_path, 1_000_000_000),))

    with pytest.raises(ValueError, match="could not decode image"):
        list(source.frames())


def test_process_frames_can_preserve_evidence_state_across_batches() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 100, 0),
            CalibrationPoint(100, 100, 100, 100),
            CalibrationPoint(0, 100, 0, 100),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("tracking_only", [0, 0], [100, 0]),
        fps=30.15,
        frame_width=100,
        frame_height=100,
        calibration_context={
            "calibration_source": "utfpr_pixel_proxy",
            "calibration_trusted": False,
        },
        trajectory_reconstruction_enabled=False,
    )

    processor.process_frames(
        [
            VideoFrame(
                np.zeros((8, 8, 3), dtype=np.uint8),
                frame_index=1,
                timestamp_sec=1 / 30.15,
            )
        ]
    )
    processor.process_frames(
        [
            VideoFrame(
                np.zeros((8, 8, 3), dtype=np.uint8),
                frame_index=2,
                timestamp_sec=2 / 30.15,
            )
        ],
        reset_evidence_geometry_state=False,
    )

    assert processor.evidence_observations()[0]["ground_contact_point"] == pytest.approx(
        [25.16, 9.6]
    )


def test_supervision_video_processor_generates_math_enriched_frame_report() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    frames = [
            VideoFrame(
                np.zeros((8, 8, 3), dtype=np.uint8),
                frame_index=frame_index,
                timestamp_sec=(frame_index - 1) / 24.0,
            )
            for frame_index in range(1, 25)
        ]

    report = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
        },
    ).process_frames(frames)

    assert report["active_tracks"][0]["speed_kmh"] is not None
    assert report["active_tracks"][0]["speed_confidence"] is not None
    assert report["active_tracks"][0]["speed_confidence_interval_kmh"] is not None
    assert report["active_tracks"][0]["ground_x_m"] is not None
    assert report["active_tracks"][0]["ground_y_m"] is not None
    assert report["active_tracks"][0]["velocity_x_mps"] is not None
    assert report["active_tracks"][0]["velocity_y_mps"] is not None
    assert report["active_tracks"][0]["heading_deg"] is not None
    assert report["active_tracks"][0]["scale_confidence_label"] == "stable"
    assert (
        report["active_tracks"][0]["calibration_speed_posterior"]["model_reference"]
        == "homography_monte_carlo_speed_posterior"
    )
    assert (
        report["active_tracks"][0]["joint_speed_posterior"]["model_reference"]
        == "joint_speed_uncertainty_posterior_v1"
    )
    assert (
        report["active_tracks"][0]["joint_physics_posterior"]["model_reference"]
        == "joint_physics_posterior_v5"
    )
    assert "primary_risk_source" in report["active_tracks"][0]["joint_physics_posterior"]
    assert "speed_p05_p50_p95_kmh" in report["active_tracks"][0]["joint_physics_posterior"]
    assert "uncertainty_component_ratios" in report["active_tracks"][0]["joint_physics_posterior"]
    assert "near_far_speed_drift_metrics" in report["active_tracks"][0]["joint_physics_posterior"]
    assert report["active_tracks"][0]["body_ground_projection"] is not None
    assert report["active_tracks"][0]["support_contact_anchor"] is not None
    assert report["active_tracks"][0]["contact_phase_probabilities"] is not None
    assert report["active_tracks"][0]["foot_skate_risk"] is not None
    assert report["active_tracks"][0]["near_far_speed_drift_metrics"] is not None
    assert "speed_body_kmh" in report["active_tracks"][0]
    assert "speed_periodic_kmh" in report["active_tracks"][0]
    assert "support_zero_velocity_residual_mps" in report["active_tracks"][0]
    assert "near_far_speed_drift_score" in report["active_tracks"][0]
    assert "geometry_status" in report["active_tracks"][0]
    assert "identity_posterior" in report["active_tracks"][0]
    assert "joint_physics_posterior_v5" in report["active_tracks"][0]
    assert report["active_tracks"][0]["joint_physics_posterior"]["geometry_status"] in {
        "accepted",
        "weak_scale",
        "periodic_inconsistent",
        "foot_skate_invalid",
        "body_periodic_inconsistent",
        "foot_skate_or_wrong_geometry",
        None,
    }
    assert report["active_tracks"][0]["contact_state"] == "unknown"
    assert report["active_tracks"][0]["measurement_policy"] is not None
    assert (
        report["speed_nis_diagnostics"]["model_reference"]
        == "nis_consistency_diagnostics_v1"
    )
    assert report["speed_nis_diagnostics"]["sample_count"] > 0
    assert (
        report["speed_geometry_diagnostics"]["model_reference"]
        == "pedestrian_perspective_geometry_guard_v1"
    )
    assert "pedestrian_scale_drift_count" in report["speed_geometry_diagnostics"]
    assert "pedestrian_speed_suppressed_count" in report["speed_geometry_diagnostics"]
    assert "pose_geometry_used_count" in report["speed_geometry_diagnostics"]
    assert "bbox_height_consistency_fail_count" in report["speed_geometry_diagnostics"]
    assert "pedestrian_scale_drift_detected" in report["active_tracks"][0]
    assert "speed_inverse_height_correlation" in report["active_tracks"][0]
    assert "height_consistency_score" in report["active_tracks"][0]
    assert "recommended_speed_scale_factor" in report["active_tracks"][0]
    assert "pedestrian_geometry_model_reference" in report["active_tracks"][0]
    assert "contact_innovation_score" in report["active_tracks"][0]
    assert report["calibration_quality"] == "excellent"
    assert (
        report["calibration_diagnostics"]["pedestrian_geometry_self_supervision"][
            "model_reference"
        ]
        == "pedestrian_head_foot_scale_drift_v1"
    )
    assert report["homography_grid"]["generated_from"] == "inverse_homography_projection"
    assert report["homography_grid"]["calibration_trusted"] is True
    assert report["homography_grid"]["lines"]
    assert report["traffic_flow"]["density_k_veh_per_km"] > 0
    assert report["regional_people_count"]["people_count"] == 0
    assert report["regional_people_count"]["estimation_method"] == "direct_detection_count"
    assert report["infrastructure_semantics"]["dynamic_vehicle_count"] == 1
    assert report["infrastructure_semantics"]["traffic_light_state"] == "unknown"
    assert report["safety_metrics"]["risk_level"] == "nominal"


def test_evidence_observations_are_pre_speed_defensive_and_reset_per_run() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    frames = [
        VideoFrame(
            np.zeros((8, 8, 3), dtype=np.uint8),
            frame_index=frame_index,
            timestamp_sec=(frame_index - 1) / 24.0,
        )
        for frame_index in range(1, 13)
    ]
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
        },
    )

    final_report = processor.process_frames(frames)
    observations = processor.evidence_observations()

    assert len(observations) == len(frames)
    assert set(observations[0]) == {
        "frame_index",
        "timestamp_s",
        "tracker_id",
        "class_id",
        "class_name",
        "bbox",
        "detection_confidence",
        "ground_contact_point",
        "world_point",
        "calibration_quality",
    }
    assert observations[0]["calibration_quality"] == 1.0
    contact_point = cast(list[float], observations[0]["ground_contact_point"])
    expected_world = processor.view_transformer.transform_point(*contact_point)
    assert np.allclose(observations[0]["world_point"], expected_world)
    assert final_report["active_tracks"][0]["speed_kmh"] is not None

    final_report["active_tracks"][0]["ground_x_m"] = 999.0
    returned = processor.evidence_observations()
    cast(list[float], returned[0]["world_point"])[0] = 999.0
    assert np.allclose(processor.evidence_observations()[0]["world_point"], expected_world)

    processor.process_frames(frames[:1])
    assert len(processor.evidence_observations()) == 1


def test_evidence_observations_keep_raw_tracker_when_metric_calibration_is_rejected() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=replace(calibration, calibration_quality="unstable"),
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": False,
        },
    )

    processor.process_frames(
        [VideoFrame(np.zeros((8, 8, 3), dtype=np.uint8), frame_index=1, timestamp_sec=0.0)]
    )

    assert processor.metric_speed_admitted is False
    observations = processor.evidence_observations()
    assert len(observations) == 1
    assert observations[0] == {
        "frame_index": 1,
        "timestamp_s": 0.0,
        "tracker_id": 1,
        "class_id": 2,
        "class_name": "car",
        "bbox": [13.0, 0.0, 33.0, 10.0],
        "detection_confidence": 0.9,
        "ground_contact_point": [23.0, 9.6],
        "world_point": pytest.approx([2.3, 0.96]),
        "calibration_quality": 0.0,
    }


@pytest.mark.parametrize(
    "bbox",
    [
        [float("nan"), 0.0, 20.0, 10.0],
        [20.0, 0.0, 20.0, 10.0],
        [10.0, 10.0, 20.0, 10.0],
    ],
    ids=["non_finite", "non_positive_width", "non_positive_height"],
)
def test_evidence_geometry_rejects_invalid_raw_bbox_before_correction(
    bbox: list[float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
        },
    )
    track = Track(
        tracker_id=1,
        class_id=2,
        class_name="car",
        confidence=0.9,
        xyxy=bbox,
        first_seen_frame=1,
        last_seen_frame=1,
    )
    corrector_called = False

    def correct(**_: object) -> GroundContactPoint:
        nonlocal corrector_called
        corrector_called = True
        return GroundContactPoint(
            pixel=(15.0, 9.6),
            raw_pixel=(15.0, 9.6),
            confidence=1.0,
            source="bbox_ground_contact",
            measurement_source="bbox_ground_contact",
        )

    monkeypatch.setattr(processor._evidence_ground_contact_corrector, "correct", correct)

    with pytest.raises(ValueError, match="cannot project evidence observation"):
        processor._evidence_geometry(track, frame_index=1, timestamp_sec=0.0)

    assert corrector_called is False


def test_evidence_observations_exclude_flow_gap_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=SequenceDetector(
            {1: [Detection([10.0, 0.0, 30.0, 10.0], 0.9, 2, "car")]}
        ),
        adapter=ZeroCountAdapter(),
        calibration=calibration,
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
        },
        trajectory_reconstruction_enabled=False,
    )
    flow_calls = 0

    def refine_contact_point(**_: object) -> GroundContactPoint:
        nonlocal flow_calls
        flow_calls += 1
        return GroundContactPoint(
            pixel=(24.0, 9.6),
            raw_pixel=(24.0, 9.6),
            confidence=0.8,
            source="flow_refined_ground_contact",
            measurement_source="flow_refined_ground_contact",
        )

    monkeypatch.setattr(
        processor.optical_flow_estimator,
        "refine_contact_point",
        refine_contact_point,
    )

    processor.process_frames(
        [
            VideoFrame(np.zeros((8, 8, 3), dtype=np.uint8), frame_index=1, timestamp_sec=0.0),
            VideoFrame(np.zeros((8, 8, 3), dtype=np.uint8), frame_index=2, timestamp_sec=1 / 24),
        ]
    )

    assert flow_calls >= 1
    assert [
        (row["frame_index"], row["tracker_id"])
        for row in processor.evidence_observations()
    ] == [(1, 1)]


def test_evidence_observations_fail_when_raw_geometry_cannot_be_projected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
        },
    )
    processor.plane_transformers = {}
    monkeypatch.setattr(
        processor.view_transformer,
        "transform_point",
        lambda *_: (float("inf"), 0.0),
    )

    with pytest.raises(ValueError, match="cannot project evidence observation"):
        processor.process_frames(
            [
                VideoFrame(
                    np.zeros((8, 8, 3), dtype=np.uint8),
                    frame_index=1,
                    timestamp_sec=0.0,
                )
            ]
        )


def test_evidence_observations_fail_when_coordinate_contract_rejects_geometry() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
            "image_coordinate_space": "raw_distorted_pixel",
            "homography_coordinate_space": "undistorted_pixel",
            "control_point_coordinate_space": "undistorted_pixel",
        },
    )
    assert processor.coordinate_contract.gate_reason == "distortion_model_missing"

    with pytest.raises(ValueError, match="cannot project evidence observation"):
        processor.process_frames(
            [
                VideoFrame(
                    np.zeros((8, 8, 3), dtype=np.uint8),
                    frame_index=1,
                    timestamp_sec=0.0,
                )
            ]
        )


@pytest.mark.parametrize("projection_failure", ["exception", "non_finite"])
def test_evidence_observations_fail_when_selected_plane_projection_fails(
    monkeypatch: pytest.MonkeyPatch,
    projection_failure: str,
) -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
        },
    )
    plane = processor.metric_plane_set.select((23.0, 9.6)).plane
    assert plane is not None

    base_transform_calls = 0

    def invalid_plane_projection(*_: object) -> tuple[float, float]:
        if projection_failure == "exception":
            raise ValueError("plane projection failed")
        return (float("inf"), 0.0)

    def base_projection(*_: object) -> tuple[float, float]:
        nonlocal base_transform_calls
        base_transform_calls += 1
        return (2.3, 0.96)

    monkeypatch.setattr(
        processor.plane_transformers[plane.plane_id],
        "transform_point",
        invalid_plane_projection,
    )
    monkeypatch.setattr(processor.view_transformer, "transform_point", base_projection)
    monkeypatch.setattr(processor, "_update_track_speeds", lambda *_: {})

    with pytest.raises(ValueError, match="cannot project evidence observation"):
        processor.process_frames(
            [
                VideoFrame(
                    np.zeros((8, 8, 3), dtype=np.uint8),
                    frame_index=1,
                    timestamp_sec=0.0,
                )
            ]
        )

    assert base_transform_calls == 0


@pytest.mark.parametrize(
    ("quality", "context", "expected"),
    [
        (
            "excellent",
            {"calibration_source": "video_manual_preset", "calibration_trusted": True},
            1.0,
        ),
        (
            "usable",
            {"calibration_source": "video_manual_preset", "calibration_trusted": True},
            0.7,
        ),
        (
            "unstable",
            {"calibration_source": "video_manual_preset", "calibration_trusted": True},
            0.0,
        ),
        (
            "usable",
            {
                "calibration_source": "auto_vp_lane_vehicle_size_candidate",
                "auto_calibration": {"auto_calibration_confidence": 0.6},
            },
            0.6,
        ),
    ],
)
def test_evidence_calibration_quality_uses_pre_speed_calibration_state(
    quality: str,
    context: dict[str, object],
    expected: float,
) -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=replace(calibration, calibration_quality=quality),
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context=context,
    )

    assert processor._evidence_calibration_quality() == expected


def test_evidence_calibration_quality_rejects_unknown_category() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=replace(calibration, calibration_quality="unknown"),
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
        },
    )

    with pytest.raises(ValueError, match="unknown calibration quality"):
        processor._evidence_calibration_quality()


def test_camera_profile_rules_are_bound_to_runtime_report() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    frames = [
        VideoFrame(np.zeros((8, 8, 3), dtype=np.uint8), frame_index=1, timestamp_sec=0.0),
        VideoFrame(np.zeros((8, 8, 3), dtype=np.uint8), frame_index=2, timestamp_sec=1.0),
        VideoFrame(np.zeros((8, 8, 3), dtype=np.uint8), frame_index=3, timestamp_sec=2.0),
    ]

    report = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("profile_stop_line", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "camera_profile_id": "test_fixed_camera",
            "profile_tuning": {"speed_limit_kmh": 5.0},
            "profile_polygon_zones": [
                {"name": "pedestrian_density_area", "points_ratio": []},
            ],
            "profile_risk_areas": [{"name": "crosswalk_stop_line", "kind": "stop_line"}],
            "profile_traffic_light_rois": [{"name": "right_signal", "xyxy_ratio": []}],
        },
    ).process_frames(frames)

    assert report["calibration_diagnostics"]["profile_polygon_zones"]
    assert report["calibration_diagnostics"]["profile_risk_areas"]
    assert report["regional_people_count"]["region_name"] == "pedestrian_density_area"
    assert report["infrastructure_semantics"]["configured_traffic_light_rois"] == [
        {"name": "right_signal", "xyxy_ratio": []},
    ]
    assert report["safety_metrics"]["speed_limit_kmh"] == 5.0
    assert report["safety_metrics"]["rule_source"] == "camera_profile_rules"
    assert report["safety_metrics"]["configured_risk_areas"] == [
        {"name": "crosswalk_stop_line", "kind": "stop_line"},
    ]


def test_supervision_video_processor_renders_processed_mp4(tmp_path: Path) -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    output_path = tmp_path / "processed.mp4"
    frames = [
        VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), frame_index=1, timestamp_sec=0.0),
        VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), frame_index=2, timestamp_sec=1.0),
        VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), frame_index=3, timestamp_sec=2.0),
    ]

    SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=12.0,
        frame_width=100,
        frame_height=100,
        rendered_video_path=output_path,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
        },
    ).process_frames(frames)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_scene_profile_preset_does_not_generate_homography_grid() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )

    report = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("analysis_line", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "scene_profile_preset",
            "calibration_trusted": False,
        },
    ).process_frames(
        [VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), frame_index=1, timestamp_sec=0.0)]
    )

    assert report["homography_grid"] is None
    assert report["calibration_diagnostics"]["calibration_trusted"] is False
    assert report["calibration_diagnostics"]["metric_speed_admitted"] is False
    assert (
        report["calibration_diagnostics"]["metric_speed_gate_reason"]
        == "metric_calibration_not_trusted"
    )
    assert report["calibration_diagnostics"]["weak_scale_mode"] is True
    assert report["active_tracks"][0]["speed_kmh"] is None
    assert report["active_tracks"][0]["physics_valid"] is False
    assert report["active_tracks"][0]["quality_label"] == "weak_scale"
    assert report["active_tracks"][0]["scale_confidence_label"] == "weak_scale"
    assert report["active_tracks"][0]["calibration_speed_posterior"] is None
    assert report["active_tracks"][0]["joint_speed_posterior"] is None
    assert report["active_tracks"][0]["weak_calibration_reason"] is not None
    assert (
        "untrusted_calibration_grid_suppressed"
        in report["calibration_diagnostics"]["error_sources"]
    )


def test_metric_speed_gate_rejects_missing_independent_validation() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )

    report = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("analysis_line", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
            "manual_control_point_count": 6,
            "independent_validation_segment_count": 0,
        },
    ).process_frames(
        [VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), frame_index=1, timestamp_sec=0.0)]
    )

    assert report["calibration_diagnostics"]["calibration_trusted"] is True
    assert report["calibration_diagnostics"]["metric_speed_admitted"] is False
    assert (
        report["calibration_diagnostics"]["metric_speed_gate_reason"]
        == "missing_independent_metric_validation_segment"
    )
    assert report["active_tracks"][0]["speed_kmh"] is None
    assert report["active_tracks"][0]["physics_valid"] is False
    assert report["active_tracks"][0]["quality_label"] == "weak_scale"


def test_metric_plane_selection_is_propagated_to_track_report() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    detector = SequenceDetector(
        {
            1: [Detection([60.0, 10.0, 72.0, 42.0], 0.9, 0, "person")],
            2: [Detection([62.0, 10.0, 74.0, 42.0], 0.9, 0, "person")],
        }
    )

    report = SupervisionVideoProcessor(
        detector=detector,
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("analysis_line", [0, 50], [100, 50]),
        fps=24.0,
        frame_width=100,
        frame_height=100,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": False,
            "metric_planes": [
                {
                    "plane_id": "sidewalk",
                    "plane_kind": "sidewalk",
                    "trusted": True,
                    "pixel_polygon": [[50, 0], [100, 0], [100, 100], [50, 100]],
                    "world_polygon": [[0, 0], [5, 0], [5, 10], [0, 10]],
                    "control_points": [
                        {"pixel_x": 50, "pixel_y": 0, "world_x": 0, "world_y": 0},
                        {"pixel_x": 100, "pixel_y": 0, "world_x": 5, "world_y": 0},
                        {"pixel_x": 100, "pixel_y": 100, "world_x": 5, "world_y": 10},
                        {"pixel_x": 50, "pixel_y": 100, "world_x": 0, "world_y": 10},
                    ],
                }
            ],
        },
    ).process_frames(
        [
            VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), 1, 0.0),
            VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), 2, 1.0),
        ]
    )

    track = report["active_tracks"][0]

    assert report["calibration_diagnostics"]["metric_speed_admitted"] is True
    assert report["calibration_diagnostics"]["metric_planes"][0]["plane_id"] == "sidewalk"
    assert track["plane_id"] == "sidewalk"
    assert track["contact_source"] is not None
    assert track["world_position_covariance"] is not None
    assert track["speed_geometry_diagnostics"]["plane_status"] == "selected"
    assert report["calibration_diagnostics"]["trusted_person_plane"] is True
    assert (
        report["calibration_diagnostics"]["point_geometry_posterior_summary"][
            "checked_count"
        ]
        >= 1
    )
    assert track["point_extrapolation_risk"] == "inside_metric_plane"
    assert track["real_speed_acceptance_status"] in {"accepted", "pending"}


def test_pedestrian_point_geometry_gate_blocks_high_jacobian_metric_speed() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 50, 0),
            CalibrationPoint(100, 100, 50, 50),
            CalibrationPoint(0, 100, 0, 50),
        ]
    )
    detector = SequenceDetector(
        {1: [Detection([60.0, 10.0, 72.0, 42.0], 0.9, 0, "person")]}
    )

    report = SupervisionVideoProcessor(
        detector=detector,
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("analysis_line", [0, 50], [100, 50]),
        fps=24.0,
        frame_width=100,
        frame_height=100,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": False,
            "metric_planes": [
                {
                    "plane_id": "person_corridor",
                    "plane_kind": "person_corridor",
                    "trusted": True,
                    "pixel_polygon": [[50, 0], [100, 0], [100, 100], [50, 100]],
                    "world_polygon": [[0, 0], [25, 0], [25, 50], [0, 50]],
                    "control_points": [
                        {"pixel_x": 50, "pixel_y": 0, "world_x": 0, "world_y": 0},
                        {"pixel_x": 100, "pixel_y": 0, "world_x": 25, "world_y": 0},
                        {"pixel_x": 100, "pixel_y": 100, "world_x": 25, "world_y": 50},
                        {"pixel_x": 50, "pixel_y": 100, "world_x": 0, "world_y": 50},
                    ],
                }
            ],
        },
    ).process_frames([VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), 1, 0.0)])

    track = report["active_tracks"][0]

    assert track["speed_kmh"] is None
    assert track["physics_valid"] is False
    assert track["rejection_reason"] == "jacobian_amplification_high"
    assert track["point_metric_gate_reason"] == "jacobian_amplification_high"
    assert track["real_speed_acceptance_status"] == "rejected"
    assert (
        report["calibration_diagnostics"]["point_geometry_posterior_summary"][
            "gate_counts"
        ]["jacobian_amplification_high"]
        == 1
    )


def test_pedestrian_default_road_plane_does_not_output_metric_speed() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    detector = SequenceDetector(
        {1: [Detection([20.0, 10.0, 32.0, 52.0], 0.9, 0, "person")]}
    )

    report = SupervisionVideoProcessor(
        detector=detector,
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("analysis_line", [0, 50], [100, 50]),
        fps=24.0,
        frame_width=100,
        frame_height=100,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
        },
    ).process_frames([VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), 1, 0.0)])

    track = report["active_tracks"][0]

    assert track["speed_kmh"] is None
    assert track["physics_valid"] is False
    assert track["rejection_reason"] == "person_metric_plane_required"
    assert track["speed_geometry_diagnostics"]["pedestrian_metric_admitted"] is False
    assert (
        track["speed_geometry_diagnostics"]["pedestrian_metric_rejection_reason"]
        == "person_metric_plane_required"
    )


def test_pedestrian_bbox_contact_contamination_blocks_sidewalk_speed() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    detector = SequenceDetector(
        {1: [Detection([55.0, 20.0, 95.0, 55.0], 0.9, 0, "person")]}
    )

    report = SupervisionVideoProcessor(
        detector=detector,
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("analysis_line", [0, 50], [100, 50]),
        fps=24.0,
        frame_width=100,
        frame_height=100,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": False,
            "metric_planes": [
                {
                    "plane_id": "sidewalk_main",
                    "plane_kind": "sidewalk",
                    "trusted": True,
                    "pixel_polygon": [[50, 0], [100, 0], [100, 100], [50, 100]],
                    "world_polygon": [[0, 0], [5, 0], [5, 10], [0, 10]],
                    "control_points": [
                        {"pixel_x": 50, "pixel_y": 0, "world_x": 0, "world_y": 0},
                        {"pixel_x": 100, "pixel_y": 0, "world_x": 5, "world_y": 0},
                        {"pixel_x": 100, "pixel_y": 100, "world_x": 5, "world_y": 10},
                        {"pixel_x": 50, "pixel_y": 100, "world_x": 0, "world_y": 10},
                    ],
                }
            ],
        },
    ).process_frames([VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), 1, 0.0)])

    track = report["active_tracks"][0]

    assert track["speed_kmh"] is None
    assert track["physics_valid"] is False
    assert track["rejection_reason"] == "pedestrian_contact_contaminated"
    assert track["speed_geometry_diagnostics"]["bbox_contact_contaminated"] is True


def test_real_video_processor_counts_line_crossing_from_persistent_track_geometry() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    frames = [
        VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), frame_index=1, timestamp_sec=0.0),
        VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), frame_index=2, timestamp_sec=0.1),
    ]
    detector = SequenceDetector(
        {
            1: [Detection([10, 0, 30, 8], 0.9, 2, "car")],
            2: [Detection([10, 12, 30, 24], 0.9, 2, "car")],
        }
    )

    report = SupervisionVideoProcessor(
        detector=detector,
        adapter=ZeroCountAdapter(),
        calibration=calibration,
        zone=ZoneConfig("stop_line", [0, 10], [60, 10]),
        fps=10.0,
        frame_width=100,
        frame_height=100,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
        },
    ).process_frames(frames)

    assert report["zone_stats"] == [{"name": "stop_line", "in_count": 1, "out_count": 0}]
    assert report["total_in"] == 1
    assert report["total_out"] == 0


def test_validation_error_suppresses_manual_homography_grid() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )

    report = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("analysis_line", [0, 5], [100, 5]),
        fps=24.0,
        calibration_context={
            "calibration_source": "video_manual_preset",
            "calibration_trusted": True,
            "validation_max_error_px": 31.0,
        },
    ).process_frames(
        [VideoFrame(np.zeros((100, 100, 3), dtype=np.uint8), frame_index=1, timestamp_sec=0.0)]
    )

    assert report["homography_grid"] is None
    assert report["calibration_diagnostics"]["calibration_trusted"] is False
    assert report["calibration_diagnostics"]["validation_max_error_px"] == 31.0


def test_traffic_flow_ignores_stale_speed_records_for_inactive_tracks() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("main_gate", [0, 5], [100, 5]),
        fps=24.0,
    )

    flow = processor._build_traffic_flow(  # noqa: SLF001
        tracks=[],
        speed_records={
            99: SpeedRecord(
                tracker_id=99,
                speed_kmh=88.0,
                timestamp_sec=2.0,
                world_x=0.0,
                world_y=0.0,
            ),
        },
        timestamp_sec=2.0,
    )

    assert flow["space_mean_speed_kmh"] is None


def test_regional_people_count_uses_density_field_integral_for_crowds() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("hospital_gate", [0, 50], [100, 50]),
        fps=24.0,
        segment_width_m=10.0,
        segment_length_m=20.0,
    )
    crowd_tracks = [
        Track(
            tracker_id=index,
            class_id=0,
            class_name="person",
            confidence=0.8,
            xyxy=[
                float(10 + (index % 10) * 4),
                float(10 + (index // 10) * 5),
                float(12 + (index % 10) * 4),
                float(18 + (index // 10) * 5),
            ],
            first_seen_frame=1,
            last_seen_frame=1,
        )
        for index in range(42)
    ]

    people = processor._build_regional_people_count(crowd_tracks)  # noqa: SLF001
    density_field = cast(dict[str, Any], people["density_field"])

    assert people["estimation_method"] == "density_field_integral"
    assert people["density_integral_triggered"] is True
    assert float(cast(float, people["integrated_people_count"])) >= 42
    assert float(cast(float, people["density_people_per_sqm"])) > 0
    assert float(cast(float, density_field["cell_size_m"])) > 0
    assert "density_integral_fallback" not in str(people)


def test_regional_people_count_uses_profile_density_polygon_area() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    processor = SupervisionVideoProcessor(
        detector=FakeDetector(),
        adapter=FakeAdapter(),
        calibration=calibration,
        zone=ZoneConfig("main_gate", [0, 50], [100, 50]),
        fps=24.0,
        segment_width_m=10.0,
        segment_length_m=20.0,
        calibration_context={
            "profile_polygon_zones": [
                {
                    "name": "pedestrian_density_area",
                    "points_ratio": [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]],
                }
            ]
        },
    )
    people_tracks = [
        Track(
            tracker_id=index,
            class_id=0,
            class_name="person",
            confidence=0.8,
            xyxy=[10.0 + index * 3, 10.0, 12.0 + index * 3, 18.0],
            first_seen_frame=1,
            last_seen_frame=1,
        )
        for index in range(4)
    ]

    people = processor._build_regional_people_count(people_tracks)  # noqa: SLF001
    density_field = cast(dict[str, Any], people["density_field"])

    assert people["region_name"] == "pedestrian_density_area"
    assert people["density_people_per_sqm"] == 0.04
    assert density_field["visible_area_sqm"] == 100.0
    assert density_field["visible_area_source"] == "configured_roi_polygon"


def test_red_light_roi_state_and_stop_line_violation_are_reported() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[5:24, 80:95] = [0, 0, 255]
    detector = SequenceDetector(
        {
            1: [
                Detection([10.0, 20.0, 30.0, 44.0], 0.9, 2, "car"),
                Detection([80.0, 5.0, 95.0, 35.0], 0.9, 9, "traffic light"),
            ],
            2: [
                Detection([10.0, 40.0, 30.0, 62.0], 0.9, 2, "car"),
                Detection([80.0, 5.0, 95.0, 35.0], 0.9, 9, "traffic light"),
            ],
        }
    )

    report = SupervisionVideoProcessor(
        detector=detector,
        adapter=MultiObjectAdapter(),
        calibration=calibration,
        zone=ZoneConfig("stop_line", [0, 50], [100, 50]),
        fps=24.0,
    ).process_frames(
        [
            VideoFrame(frame, frame_index=1, timestamp_sec=0.0),
            VideoFrame(frame, frame_index=2, timestamp_sec=1.0),
        ]
    )

    assert report["infrastructure_semantics"]["traffic_light_state"] == "red"
    assert report["infrastructure_semantics"]["violation_on_crosswalk"] is True
    assert report["infrastructure_semantics"]["red_light_violation_candidate_track_ids"] == [1]
    assert report["safety_metrics"]["red_light_violation_track_ids"] == [1]
    assert report["safety_metrics"]["risk_level"] == "critical"
    traffic_light_track = next(
        track for track in report["active_tracks"] if track["class_id"] == 9
    )
    assert traffic_light_track["physics_valid"] is False
    assert traffic_light_track["quality_label"] == "not_applicable"


def test_green_light_roi_state_does_not_emit_red_light_violation() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[18:35, 80:95] = [0, 255, 0]
    detector = SequenceDetector(
        {
            1: [
                Detection([10.0, 20.0, 30.0, 44.0], 0.9, 2, "car"),
                Detection([80.0, 5.0, 95.0, 35.0], 0.9, 9, "traffic light"),
            ],
            2: [
                Detection([10.0, 40.0, 30.0, 62.0], 0.9, 2, "car"),
                Detection([80.0, 5.0, 95.0, 35.0], 0.9, 9, "traffic light"),
            ],
        }
    )

    report = SupervisionVideoProcessor(
        detector=detector,
        adapter=MultiObjectAdapter(),
        calibration=calibration,
        zone=ZoneConfig("stop_line", [0, 50], [100, 50]),
        fps=24.0,
    ).process_frames(
        [
            VideoFrame(frame, frame_index=1, timestamp_sec=0.0),
            VideoFrame(frame, frame_index=2, timestamp_sec=1.0),
        ]
    )

    assert report["infrastructure_semantics"]["traffic_light_state"] == "green"
    assert report["infrastructure_semantics"]["violation_on_crosswalk"] is False
    assert report["safety_metrics"]["red_light_violation_track_ids"] == []


def test_signal_state_uses_last_reliable_roi_state_when_current_crop_is_unclear() -> None:
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0, 0, 0, 0),
            CalibrationPoint(100, 0, 10, 0),
            CalibrationPoint(100, 100, 10, 10),
            CalibrationPoint(0, 100, 0, 10),
        ]
    )
    red_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    red_frame[5:24, 80:95] = [0, 0, 255]
    dark_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detector = SequenceDetector(
        {
            1: [Detection([80.0, 5.0, 95.0, 35.0], 0.9, 9, "traffic light")],
            2: [Detection([80.0, 5.0, 95.0, 35.0], 0.9, 9, "traffic light")],
        }
    )

    report = SupervisionVideoProcessor(
        detector=detector,
        adapter=MultiObjectAdapter(),
        calibration=calibration,
        zone=ZoneConfig("stop_line", [0, 50], [100, 50]),
        fps=24.0,
    ).process_frames(
        [
            VideoFrame(red_frame, frame_index=1, timestamp_sec=0.0),
            VideoFrame(dark_frame, frame_index=2, timestamp_sec=1.0),
        ]
    )

    assert report["infrastructure_semantics"]["traffic_light_state"] == "red"
    assert report["infrastructure_semantics"]["traffic_light_state_source"] == (
        "last_reliable_roi_color_rule"
    )
