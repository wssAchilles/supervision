from __future__ import annotations

from collections.abc import Iterable
from itertools import islice
from typing import Protocol

from infrastructure.cv.video_processor import VideoFrame


class EvidenceObservationProcessor(Protocol):
    def process_frames(self, frames: Iterable[VideoFrame]) -> object:
        ...

    def evidence_observations(self) -> list[dict[str, object]]:
        ...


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
