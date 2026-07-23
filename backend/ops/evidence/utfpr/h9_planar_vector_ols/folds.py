from __future__ import annotations

import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.tuning import (
    PURGE_SECONDS,
    SET01_BLOCKS,
    UTFPR_FPS,
    assign_set01_block,
    measurement_midpoint_s,
    should_purge_training_event,
)

H9_COMMON_COHORT_COUNT = 72
H9_FOLD_IDS = tuple(block.block_id for block in SET01_BLOCKS)
H9_STRUCTURE_WINDOW_FIELDS = frozenset(
    {
        "dataset_id",
        "clip",
        "camera_id",
        "measurement_id",
        "frame_start",
        "frame_end",
        "tracker_id",
        "component_id",
    }
)

_LOWER_HEX = frozenset(string.hexdigits.lower())
_BLOCK_CONTRACT = {
    "fps": UTFPR_FPS,
    "assignment": "measurement_midpoint_s_then_assign_set01_block",
    "blocks": [
        {
            "block_id": block.block_id,
            "start_s": block.start_s,
            "end_s": block.end_s,
            "include_end": block.include_end,
        }
        for block in SET01_BLOCKS
    ],
}
_PURGE_CONTRACT = {
    "purge_seconds": PURGE_SECONDS,
    "validation_events_are_never_purged": True,
    "before_interval": "block_start_minus_purge_seconds_lte_t_lt_block_start",
    "after_interval": "block_end_lte_t_lt_block_end_plus_purge_seconds",
}
H9_BLOCK_CONTRACT_HASH = canonical_hash(_BLOCK_CONTRACT)
H9_PURGE_CONTRACT_HASH = canonical_hash(_PURGE_CONTRACT)


class H9FoldContractError(ValueError):
    """A frozen H9 structure queue or fold partition is invalid."""


@dataclass(frozen=True, slots=True)
class H9StructureWindow:
    dataset_id: str
    clip: str
    camera_id: str
    measurement_id: str
    frame_start: int
    frame_end: int
    tracker_id: int
    component_id: int

    def __post_init__(self) -> None:
        for field in ("dataset_id", "clip", "camera_id", "measurement_id"):
            _require_text(getattr(self, field), field)
        for field in ("frame_start", "frame_end", "tracker_id", "component_id"):
            _require_nonnegative_integer(getattr(self, field), field)
        if self.frame_end < self.frame_start:
            raise H9FoldContractError("frame_end must be greater than or equal to frame_start")

    def to_mapping(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "clip": self.clip,
            "camera_id": self.camera_id,
            "measurement_id": self.measurement_id,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "tracker_id": self.tracker_id,
            "component_id": self.component_id,
        }


@dataclass(frozen=True, slots=True)
class H9FoldRecord:
    validation_block: str
    training_measurement_ids: tuple[str, ...]
    training_measurement_ids_hash: str
    validation_measurement_ids: tuple[str, ...]
    validation_measurement_ids_hash: str
    purged_measurement_ids: tuple[str, ...]
    purged_measurement_ids_hash: str
    train_validation_intersection_count: int
    train_purged_intersection_count: int

    def __post_init__(self) -> None:
        if self.validation_block not in H9_FOLD_IDS:
            raise H9FoldContractError("validation_block is not a frozen Set01 block")
        for field in (
            "training_measurement_ids",
            "validation_measurement_ids",
            "purged_measurement_ids",
        ):
            values = _require_measurement_ids(getattr(self, field), field)
            object.__setattr__(self, field, values)
        for ids_field, hash_field in (
            ("training_measurement_ids", "training_measurement_ids_hash"),
            ("validation_measurement_ids", "validation_measurement_ids_hash"),
            ("purged_measurement_ids", "purged_measurement_ids_hash"),
        ):
            claimed = _require_sha256(getattr(self, hash_field), hash_field)
            if canonical_hash(list(getattr(self, ids_field))) != claimed:
                raise H9FoldContractError(f"{hash_field} does not bind {ids_field}")
        for field in (
            "train_validation_intersection_count",
            "train_purged_intersection_count",
        ):
            _require_nonnegative_integer(getattr(self, field), field)

    def to_mapping(self) -> dict[str, object]:
        return {
            "validation_block": self.validation_block,
            "training_measurement_ids": list(self.training_measurement_ids),
            "training_measurement_ids_hash": self.training_measurement_ids_hash,
            "validation_measurement_ids": list(self.validation_measurement_ids),
            "validation_measurement_ids_hash": self.validation_measurement_ids_hash,
            "purged_measurement_ids": list(self.purged_measurement_ids),
            "purged_measurement_ids_hash": self.purged_measurement_ids_hash,
            "train_validation_intersection_count": (self.train_validation_intersection_count),
            "train_purged_intersection_count": self.train_purged_intersection_count,
        }


def parse_h9_structure_windows(
    rows: Sequence[Mapping[str, object]],
    *,
    expected_measurement_ids_hash: str,
    expected_structure_payload_hash: str,
) -> tuple[H9StructureWindow, ...]:
    """Parse the exact GT-blind structure queue without changing frozen order."""

    expected_hash = _require_sha256(
        expected_measurement_ids_hash,
        "expected_measurement_ids_hash",
    )
    expected_payload_hash = _require_sha256(
        expected_structure_payload_hash,
        "expected_structure_payload_hash",
    )
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise H9FoldContractError("structure rows must be a sequence")
    if len(rows) != H9_COMMON_COHORT_COUNT:
        raise H9FoldContractError(
            f"structure queue must contain exactly {H9_COMMON_COHORT_COUNT} rows"
        )

    windows: list[H9StructureWindow] = []
    for index, value in enumerate(rows):
        if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
            raise H9FoldContractError(f"structure row {index} must be a string-keyed mapping")
        if set(value) != H9_STRUCTURE_WINDOW_FIELDS:
            raise H9FoldContractError(f"structure row {index} has missing or extra fields")
        row = cast(Mapping[str, object], value)
        windows.append(
            H9StructureWindow(
                dataset_id=_require_text(row["dataset_id"], "dataset_id"),
                clip=_require_text(row["clip"], "clip"),
                camera_id=_require_text(row["camera_id"], "camera_id"),
                measurement_id=_require_text(row["measurement_id"], "measurement_id"),
                frame_start=_require_nonnegative_integer(row["frame_start"], "frame_start"),
                frame_end=_require_nonnegative_integer(row["frame_end"], "frame_end"),
                tracker_id=_require_nonnegative_integer(row["tracker_id"], "tracker_id"),
                component_id=_require_nonnegative_integer(
                    row["component_id"],
                    "component_id",
                ),
            )
        )

    measurement_ids = tuple(window.measurement_id for window in windows)
    if len(measurement_ids) != len(set(measurement_ids)):
        raise H9FoldContractError("structure measurement IDs must be unique")
    if canonical_hash(list(measurement_ids)) != expected_hash:
        raise H9FoldContractError("structure measurement ID hash drifted")
    if canonical_hash([window.to_mapping() for window in windows]) != expected_payload_hash:
        raise H9FoldContractError("structure payload hash drifted")
    return tuple(windows)


def build_h9_fold_records(
    windows: Sequence[H9StructureWindow],
    *,
    expected_measurement_ids_hash: str,
    expected_structure_payload_hash: str,
) -> tuple[H9FoldRecord, ...]:
    """Build the four frozen block-purged folds from GT-blind windows."""

    queue = _require_windows(
        windows,
        expected_measurement_ids_hash,
        expected_structure_payload_hash,
    )
    midpoints = {
        window.measurement_id: measurement_midpoint_s(
            window.frame_start,
            window.frame_end,
            fps=UTFPR_FPS,
        )
        for window in queue
    }
    block_ids = {
        measurement_id: assign_set01_block(midpoint)
        for measurement_id, midpoint in midpoints.items()
    }

    records: list[H9FoldRecord] = []
    for validation_block in H9_FOLD_IDS:
        validation_ids = tuple(
            window.measurement_id
            for window in queue
            if block_ids[window.measurement_id] == validation_block
        )
        purged_ids = tuple(
            window.measurement_id
            for window in queue
            if block_ids[window.measurement_id] != validation_block
            and should_purge_training_event(
                midpoints[window.measurement_id],
                validation_block,
                purge_seconds=PURGE_SECONDS,
            )
        )
        excluded = set(validation_ids) | set(purged_ids)
        training_ids = tuple(
            window.measurement_id for window in queue if window.measurement_id not in excluded
        )
        records.append(
            H9FoldRecord(
                validation_block=validation_block,
                training_measurement_ids=training_ids,
                training_measurement_ids_hash=canonical_hash(list(training_ids)),
                validation_measurement_ids=validation_ids,
                validation_measurement_ids_hash=canonical_hash(list(validation_ids)),
                purged_measurement_ids=purged_ids,
                purged_measurement_ids_hash=canonical_hash(list(purged_ids)),
                train_validation_intersection_count=len(set(training_ids) & set(validation_ids)),
                train_purged_intersection_count=len(set(training_ids) & set(purged_ids)),
            )
        )
    result = tuple(records)
    verify_h9_fold_records(
        queue,
        result,
        expected_measurement_ids_hash=expected_measurement_ids_hash,
        expected_structure_payload_hash=expected_structure_payload_hash,
    )
    return result


def verify_h9_fold_records(
    windows: Sequence[H9StructureWindow],
    folds: Sequence[H9FoldRecord],
    *,
    expected_measurement_ids_hash: str,
    expected_structure_payload_hash: str,
) -> None:
    """Recompute every H9 fold and reject ordering, hash, or partition drift."""

    queue = _require_windows(
        windows,
        expected_measurement_ids_hash,
        expected_structure_payload_hash,
    )
    if isinstance(folds, (str, bytes)) or not isinstance(folds, Sequence):
        raise H9FoldContractError("folds must be a sequence")
    actual = tuple(folds)
    if any(type(record) is not H9FoldRecord for record in actual):
        raise H9FoldContractError("folds must contain exact H9FoldRecord values")
    if tuple(record.validation_block for record in actual) != H9_FOLD_IDS:
        raise H9FoldContractError("fold order must be D0, D1, D2, D3")

    queue_ids = tuple(window.measurement_id for window in queue)
    queue_set = set(queue_ids)
    validation_occurrences: dict[str, int] = {measurement_id: 0 for measurement_id in queue_ids}
    midpoints = {
        window.measurement_id: measurement_midpoint_s(
            window.frame_start,
            window.frame_end,
            fps=UTFPR_FPS,
        )
        for window in queue
    }

    for record in actual:
        validation_set = set(record.validation_measurement_ids)
        training_set = set(record.training_measurement_ids)
        purged_set = set(record.purged_measurement_ids)
        if (
            training_set & validation_set
            or training_set & purged_set
            or validation_set & purged_set
        ):
            raise H9FoldContractError("fold partitions must be pairwise disjoint")
        if training_set | validation_set | purged_set != queue_set:
            raise H9FoldContractError("fold partitions must cover the frozen queue")
        if record.train_validation_intersection_count != 0:
            raise H9FoldContractError("train/validation intersection must be zero")
        if record.train_purged_intersection_count != 0:
            raise H9FoldContractError("train/purged intersection must be zero")

        expected_validation = tuple(
            measurement_id
            for measurement_id in queue_ids
            if assign_set01_block(midpoints[measurement_id]) == record.validation_block
        )
        expected_purged = tuple(
            measurement_id
            for measurement_id in queue_ids
            if measurement_id not in set(expected_validation)
            and should_purge_training_event(
                midpoints[measurement_id],
                record.validation_block,
                purge_seconds=PURGE_SECONDS,
            )
        )
        excluded = set(expected_validation) | set(expected_purged)
        expected_training = tuple(
            measurement_id for measurement_id in queue_ids if measurement_id not in excluded
        )
        if (
            record.validation_measurement_ids != expected_validation
            or record.purged_measurement_ids != expected_purged
            or record.training_measurement_ids != expected_training
        ):
            raise H9FoldContractError("fold membership or frozen queue order drifted")
        for measurement_id in record.validation_measurement_ids:
            validation_occurrences[measurement_id] += 1

    if set(validation_occurrences) != queue_set or any(
        count != 1 for count in validation_occurrences.values()
    ):
        raise H9FoldContractError("each measurement must be validation exactly once")


def _require_windows(
    windows: Sequence[H9StructureWindow],
    expected_measurement_ids_hash: str,
    expected_structure_payload_hash: str,
) -> tuple[H9StructureWindow, ...]:
    expected_hash = _require_sha256(
        expected_measurement_ids_hash,
        "expected_measurement_ids_hash",
    )
    expected_payload_hash = _require_sha256(
        expected_structure_payload_hash,
        "expected_structure_payload_hash",
    )
    if isinstance(windows, (str, bytes)) or not isinstance(windows, Sequence):
        raise H9FoldContractError("windows must be a sequence")
    values = tuple(windows)
    if len(values) != H9_COMMON_COHORT_COUNT:
        raise H9FoldContractError(f"windows must contain exactly {H9_COMMON_COHORT_COUNT} values")
    if any(type(window) is not H9StructureWindow for window in values):
        raise H9FoldContractError("windows must contain exact H9StructureWindow values")
    ids = tuple(window.measurement_id for window in values)
    if len(ids) != len(set(ids)):
        raise H9FoldContractError("window measurement IDs must be unique")
    if canonical_hash(list(ids)) != expected_hash:
        raise H9FoldContractError("window measurement ID hash drifted")
    if canonical_hash([window.to_mapping() for window in values]) != expected_payload_hash:
        raise H9FoldContractError("window structure payload hash drifted")
    return values


def _require_measurement_ids(value: object, label: str) -> tuple[str, ...]:
    if type(value) is not tuple:
        raise H9FoldContractError(f"{label} must be an exact tuple")
    values = cast(tuple[object, ...], value)
    if any(type(item) is not str or not item for item in values):
        raise H9FoldContractError(f"{label} must contain nonempty exact strings")
    result = cast(tuple[str, ...], values)
    if len(result) != len(set(result)):
        raise H9FoldContractError(f"{label} must contain unique measurement IDs")
    return result


def _require_text(value: object, label: str) -> str:
    if type(value) is not str or not value:
        raise H9FoldContractError(f"{label} must be nonempty exact text")
    return cast(str, value)


def _require_nonnegative_integer(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise H9FoldContractError(f"{label} must be a nonnegative exact integer")
    return cast(int, value)


def _require_sha256(value: object, label: str) -> str:
    text = _require_text(value, label)
    if len(text) != 64 or any(character not in _LOWER_HEX for character in text):
        raise H9FoldContractError(f"{label} must be a lowercase SHA256")
    return text
