from __future__ import annotations

from collections.abc import Iterable

import pytest
from infrastructure.cv.video_processor import VideoFrame
from ops.evidence.prepare_utfpr import collect_evidence_observations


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

    observations = collect_evidence_observations(processor, frames, chunk_size=2)

    assert processor.batch_sizes == [2, 2, 1]
    assert [row["frame_index"] for row in observations] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_collect_evidence_observations_rejects_nonpositive_chunk_size(
    chunk_size: int,
) -> None:
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        collect_evidence_observations(
            FakeEvidenceProcessor(),
            [],
            chunk_size=chunk_size,
        )
