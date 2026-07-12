from __future__ import annotations

from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from typing import Protocol

from domain.calibration.models import CalibrationPoint, HomographyResult
from domain.calibration.service import CalibrationService
from domain.detection.service import DetectionService
from domain.zones.models import ZoneConfig
from infrastructure.cv.supervision_adapter import SupervisionRuntimeAdapter
from infrastructure.cv.video_processor import SupervisionVideoProcessor, VideoFrame

_UTFPR_VEHICLE_CLASS_IDS = {2, 3, 5, 7}


class EvidenceObservationProcessor(Protocol):
    def process_frames(
        self,
        frames: Iterable[VideoFrame],
        *,
        reset_evidence_geometry_state: bool = True,
    ) -> object:
        ...

    def evidence_observations(self) -> list[dict[str, object]]:
        ...


def inspect_video_frame_dimensions(video_path: Path) -> tuple[int, int]:
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("opencv-python is required to inspect UTFPR videos") from exc

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {video_path}")
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"could not decode first video frame: {video_path}")
        height, width = frame.shape[:2]
        return int(width), int(height)
    finally:
        capture.release()


def build_utfpr_pixel_proxy(
    frame_width: int,
    frame_height: int,
) -> tuple[HomographyResult, dict[str, object]]:
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive")
    calibration = CalibrationService().compute_homography(
        [
            CalibrationPoint(0.0, 0.0, 0.0, 0.0),
            CalibrationPoint(float(frame_width), 0.0, float(frame_width), 0.0),
            CalibrationPoint(
                float(frame_width),
                float(frame_height),
                float(frame_width),
                float(frame_height),
            ),
            CalibrationPoint(0.0, float(frame_height), 0.0, float(frame_height)),
        ]
    )
    return calibration, {
        "calibration_source": "utfpr_pixel_proxy",
        "calibration_trusted": False,
        "pilot_only": True,
        "metric_units": "pixel_proxy_not_meters",
    }


def build_utfpr_pilot_processor(
    video_path: Path,
    *,
    model_path: Path,
    device: str,
    fps_override: float,
    confidence_threshold: float,
) -> SupervisionVideoProcessor:
    frame_width, frame_height = inspect_video_frame_dimensions(video_path)
    calibration, calibration_context = build_utfpr_pixel_proxy(
        frame_width,
        frame_height,
    )
    return SupervisionVideoProcessor(
        detector=DetectionService(
            model_path=str(model_path),
            device=device,
            confidence_threshold=confidence_threshold,
            allowed_class_ids=_UTFPR_VEHICLE_CLASS_IDS,
        ),
        adapter=SupervisionRuntimeAdapter(frame_rate=fps_override),
        calibration=calibration,
        zone=ZoneConfig(
            name="tracking_only_boundary_not_measurement",
            line_start=[0.0, 0.0],
            line_end=[float(frame_width), 0.0],
        ),
        fps=fps_override,
        frame_width=frame_width,
        frame_height=frame_height,
        calibration_context=calibration_context,
        trajectory_reconstruction_enabled=False,
    )


def collect_evidence_observations(
    processor: EvidenceObservationProcessor,
    frames: Iterable[VideoFrame],
    *,
    chunk_size: int,
) -> list[dict[str, object]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    observations: list[dict[str, object]] = []
    iterator = iter(frames)
    reset_evidence_geometry_state = True
    while batch := list(islice(iterator, chunk_size)):
        processor.process_frames(
            batch,
            reset_evidence_geometry_state=reset_evidence_geometry_state,
        )
        observations.extend(processor.evidence_observations())
        reset_evidence_geometry_state = False
    return observations
