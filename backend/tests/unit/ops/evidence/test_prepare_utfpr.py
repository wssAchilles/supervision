from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest
from infrastructure.cv.video_processor import VideoFrame
from ops.evidence import prepare_utfpr


class FakeEvidenceProcessor:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self._observations: list[dict[str, object]] = []

    def process_frames(self, frames: Iterable[VideoFrame]) -> dict[str, object]:
        batch = list(frames)
        self.batch_sizes.append(len(batch))
        self._observations = [
            {"frame_index": frame.frame_index, "timestamp_s": frame.timestamp_sec}
            for frame in batch
        ]
        return {}

    def evidence_observations(self) -> list[dict[str, object]]:
        return list(self._observations)


def test_collect_evidence_observations_processes_frames_in_bounded_batches() -> None:
    processor = FakeEvidenceProcessor()
    frames = [
        VideoFrame(image=object(), frame_index=index, timestamp_sec=index / 30.15)
        for index in range(1, 6)
    ]

    observations = prepare_utfpr.collect_evidence_observations(
        processor,
        frames,
        chunk_size=2,
    )

    assert processor.batch_sizes == [2, 2, 1]
    assert [row["frame_index"] for row in observations] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_collect_evidence_observations_rejects_nonpositive_chunk_size(
    chunk_size: int,
) -> None:
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        prepare_utfpr.collect_evidence_observations(
            FakeEvidenceProcessor(),
            [],
            chunk_size=chunk_size,
        )


def test_build_utfpr_pixel_proxy_is_explicitly_nonmetric_and_pilot_only() -> None:
    calibration, context = prepare_utfpr.build_utfpr_pixel_proxy(1920, 1080)

    assert np.allclose(calibration.homography_matrix, np.eye(3))
    assert context["calibration_source"] == "utfpr_pixel_proxy"
    assert context["calibration_trusted"] is False
    assert context["pilot_only"] is True
    assert context["metric_units"] == "pixel_proxy_not_meters"


@pytest.mark.parametrize(
    ("frame_width", "frame_height"),
    [(0, 1080), (1920, 0), (-1, 1080)],
)
def test_build_utfpr_pixel_proxy_rejects_nonpositive_frame_dimensions(
    frame_width: int,
    frame_height: int,
) -> None:
    with pytest.raises(ValueError, match="frame dimensions must be positive"):
        prepare_utfpr.build_utfpr_pixel_proxy(frame_width, frame_height)


def test_inspect_video_frame_dimensions_uses_the_decoded_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cv2

    class FakeCapture:
        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            return True, np.zeros((1080, 1920, 3), dtype=np.uint8)

        def release(self) -> None:
            return None

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: FakeCapture())

    assert prepare_utfpr.inspect_video_frame_dimensions(Path("set01.h264")) == (
        1920,
        1080,
    )
