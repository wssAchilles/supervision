from __future__ import annotations

from collections.abc import Iterable
from itertools import islice
from typing import Protocol

from domain.calibration.models import CalibrationPoint, HomographyResult
from domain.calibration.service import CalibrationService
from infrastructure.cv.video_processor import VideoFrame


class EvidenceObservationProcessor(Protocol):
    def process_frames(self, frames: Iterable[VideoFrame]) -> object:
        ...

    def evidence_observations(self) -> list[dict[str, object]]:
        ...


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
    while batch := list(islice(iterator, chunk_size)):
        processor.process_frames(batch)
        observations.extend(processor.evidence_observations())
    return observations
