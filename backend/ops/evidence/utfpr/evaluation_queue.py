from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from domain.speed.interval_estimation import (
    IntervalSpeedMethod,
    IntervalSpeedMethodConfig,
    MetricObservationV2,
    estimate_interval_speed,
)

from ops.evidence.core import canonical_hash
from ops.evidence.replay import validate_interval_association_coverage

_FIXED_CONDITIONS: dict[str, int | float] = {
    "min_samples": 8,
    "min_span_s": 0.4,
    "min_frame_coverage": 0.5,
    "max_source_frame_gap": 20,
}


@dataclass(frozen=True)
class FrozenAssociationWindow:
    dataset_id: str
    clip: str
    camera_id: str
    measurement_id: str
    frame_start: int
    frame_end: int
    tracker_id: int
    component_id: int


@dataclass(frozen=True)
class FrozenAssociationWindows:
    eligible_truth_count: int
    frozen_associated_count: int
    windows: tuple[FrozenAssociationWindow, ...]


@dataclass(frozen=True)
class StructureExclusion:
    measurement_id: str
    reason: str
    sample_count: int
    span_s: float
    frame_coverage: float
    maximum_frame_gap: int


@dataclass(frozen=True)
class StructureEvaluationQueue:
    eligible_truth_count: int
    frozen_associated_count: int
    eligible_windows: tuple[FrozenAssociationWindow, ...]
    exclusions: tuple[StructureExclusion, ...]
    measurement_ids_hash: str

    @property
    def structure_eligible_count(self) -> int:
        return len(self.eligible_windows)

    @property
    def exclusion_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(item.reason for item in self.exclusions).items()))

    @property
    def fixed_conditions(self) -> Mapping[str, int | float]:
        return dict(_FIXED_CONDITIONS)


def freeze_association_windows(
    truth_events: Iterable[SpeedGroundTruthEvent],
    associations: Iterable[GroundTruthAssociation],
) -> FrozenAssociationWindows:
    """Project frozen associations onto identity and physical-window fields only."""
    truths = tuple(truth_events)
    association_by_key = validate_interval_association_coverage(truths, associations)
    windows: list[FrozenAssociationWindow] = []
    for truth in truths:
        if truth.frame_start is None or truth.frame_end is None:
            raise ValueError("structure evaluation requires physical truth windows")
        key = (truth.dataset_id, truth.clip, truth.camera_id, truth.measurement_id)
        association = association_by_key[key]
        if association.status is not AssociationStatus.ASSOCIATED:
            continue
        assert association.tracker_id is not None
        windows.append(
            FrozenAssociationWindow(
                dataset_id=truth.dataset_id,
                clip=truth.clip,
                camera_id=truth.camera_id,
                measurement_id=truth.measurement_id,
                frame_start=truth.frame_start,
                frame_end=truth.frame_end,
                tracker_id=association.tracker_id,
                component_id=association.tracker_id,
            )
        )
    ordered = tuple(
        sorted(
            windows,
            key=lambda item: (
                item.dataset_id,
                item.clip,
                item.camera_id,
                item.measurement_id,
            ),
        )
    )
    return FrozenAssociationWindows(
        eligible_truth_count=len(truths),
        frozen_associated_count=len(ordered),
        windows=ordered,
    )


def build_structure_evaluation_queue(
    frozen: FrozenAssociationWindows,
    observations: Iterable[MetricObservationV2],
) -> StructureEvaluationQueue:
    """Freeze the profile-independent cohort from metric observations only."""
    if not isinstance(frozen, FrozenAssociationWindows):
        raise TypeError("frozen must be FrozenAssociationWindows")
    rows = tuple(observations)
    config = _structure_config()
    eligible: list[FrozenAssociationWindow] = []
    exclusions: list[StructureExclusion] = []
    for window in frozen.windows:
        estimate = estimate_interval_speed(
            rows,
            frame_start=window.frame_start,
            frame_end=window.frame_end,
            tracker_ids=(window.tracker_id,),
            component_id=window.component_id,
            config=config,
        )
        if estimate.exclusion_reason is None:
            eligible.append(window)
            continue
        exclusions.append(
            StructureExclusion(
                measurement_id=window.measurement_id,
                reason=estimate.exclusion_reason.value,
                sample_count=estimate.sample_count,
                span_s=estimate.span_s,
                frame_coverage=estimate.frame_coverage,
                maximum_frame_gap=estimate.maximum_frame_gap,
            )
        )
    eligible_windows = tuple(eligible)
    return StructureEvaluationQueue(
        eligible_truth_count=frozen.eligible_truth_count,
        frozen_associated_count=frozen.frozen_associated_count,
        eligible_windows=eligible_windows,
        exclusions=tuple(exclusions),
        measurement_ids_hash=canonical_hash([window.measurement_id for window in eligible_windows]),
    )


def _structure_config() -> IntervalSpeedMethodConfig:
    return IntervalSpeedMethodConfig(
        method=IntervalSpeedMethod.HUBER,
        longitudinal_axis=(0.0, 1.0),
        min_samples=int(_FIXED_CONDITIONS["min_samples"]),
        min_span_s=float(_FIXED_CONDITIONS["min_span_s"]),
        min_frame_coverage=float(_FIXED_CONDITIONS["min_frame_coverage"]),
        max_frame_gap=int(_FIXED_CONDITIONS["max_source_frame_gap"]),
        huber_delta_m=0.2,
        lane_speed_scales=(),
    )
