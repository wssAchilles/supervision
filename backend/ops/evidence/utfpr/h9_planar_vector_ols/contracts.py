from __future__ import annotations

import math
import string
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import cast

from ops.evidence.core import canonical_hash

H9_MIN_SAMPLES = 8
H9_MIN_SPAN_S = 0.4
H9_MIN_FRAME_COVERAGE = 0.5
H9_MAX_SOURCE_FRAME_GAP = 20

H9_PROJECTION_CHART_IDS = frozenset({"utfpr_v2_chart_1", "utfpr_v2_chart_2", "utfpr_v2_chart_3"})

_RAW_OBSERVATION_FIELDS = frozenset(
    {
        "tracker_id",
        "component_id",
        "frame_index",
        "timestamp_s",
        "world_x_m",
        "world_y_m",
        "projection_chart_id",
    }
)
_RAW_WINDOW_FIELDS = frozenset(
    {
        "measurement_id",
        "tracker_id",
        "component_id",
        "frame_start",
        "frame_end",
        "observations",
    }
)
H9_STRUCTURAL_CONDITIONS: Mapping[str, int | float] = MappingProxyType(
    {
        "min_samples": H9_MIN_SAMPLES,
        "min_span_s": H9_MIN_SPAN_S,
        "min_frame_coverage": H9_MIN_FRAME_COVERAGE,
        "max_source_frame_gap": H9_MAX_SOURCE_FRAME_GAP,
    }
)
H9_STRUCTURAL_CONDITIONS_HASH = canonical_hash(dict(H9_STRUCTURAL_CONDITIONS))


class H9ContractError(ValueError):
    """An H9 narrow DTO violates its frozen contract."""


class H9SelectionError(ValueError):
    """An H9 window cannot produce a complete raw prediction."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class H9RawObservation:
    tracker_id: int
    component_id: int
    frame_index: int
    timestamp_s: float
    world_x_m: float
    world_y_m: float
    projection_chart_id: str

    def __post_init__(self) -> None:
        _require_nonnegative_integer(self.tracker_id, "tracker_id")
        _require_nonnegative_integer(self.component_id, "component_id")
        _require_nonnegative_integer(self.frame_index, "frame_index")
        object.__setattr__(
            self,
            "timestamp_s",
            _canonical_float(self.timestamp_s, "timestamp_s"),
        )
        object.__setattr__(
            self,
            "world_x_m",
            _canonical_float(self.world_x_m, "world_x_m"),
        )
        object.__setattr__(
            self,
            "world_y_m",
            _canonical_float(self.world_y_m, "world_y_m"),
        )
        if not isinstance(self.projection_chart_id, str) or not self.projection_chart_id:
            raise H9ContractError("raw_failure_projection_chart")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> H9RawObservation:
        _require_exact_keys(mapping, _RAW_OBSERVATION_FIELDS, "H9RawObservation")
        return cls(
            tracker_id=_integer_value(mapping["tracker_id"], "tracker_id"),
            component_id=_integer_value(mapping["component_id"], "component_id"),
            frame_index=_integer_value(mapping["frame_index"], "frame_index"),
            timestamp_s=_float_value(mapping["timestamp_s"], "timestamp_s"),
            world_x_m=_float_value(mapping["world_x_m"], "world_x_m"),
            world_y_m=_float_value(mapping["world_y_m"], "world_y_m"),
            projection_chart_id=_projection_chart_value(mapping["projection_chart_id"]),
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "tracker_id": self.tracker_id,
            "component_id": self.component_id,
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
            "world_x_m": self.world_x_m,
            "world_y_m": self.world_y_m,
            "projection_chart_id": self.projection_chart_id,
        }


@dataclass(frozen=True, slots=True)
class H9RawWindow:
    measurement_id: str
    tracker_id: int
    component_id: int
    frame_start: int
    frame_end: int
    observations: tuple[H9RawObservation, ...]

    def __post_init__(self) -> None:
        _require_nonempty_text(self.measurement_id, "measurement_id")
        _require_nonnegative_integer(self.tracker_id, "tracker_id")
        _require_nonnegative_integer(self.component_id, "component_id")
        _require_nonnegative_integer(self.frame_start, "frame_start")
        _require_nonnegative_integer(self.frame_end, "frame_end")
        if self.frame_end < self.frame_start:
            raise H9ContractError("frame_end must be greater than or equal to frame_start")
        if type(self.observations) is not tuple or not all(
            type(observation) is H9RawObservation for observation in self.observations
        ):
            raise H9ContractError("observations must be a tuple of exact H9RawObservation values")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> H9RawWindow:
        _require_exact_keys(mapping, _RAW_WINDOW_FIELDS, "H9RawWindow")
        raw_observations = mapping["observations"]
        if not isinstance(raw_observations, list):
            raise H9ContractError("observations must be a list")
        observations: list[H9RawObservation] = []
        for value in raw_observations:
            if not isinstance(value, Mapping):
                raise H9ContractError("each observation must be a mapping")
            observations.append(H9RawObservation.from_mapping(cast(Mapping[str, object], value)))
        return cls(
            measurement_id=_text_value(mapping["measurement_id"], "measurement_id"),
            tracker_id=_integer_value(mapping["tracker_id"], "tracker_id"),
            component_id=_integer_value(mapping["component_id"], "component_id"),
            frame_start=_integer_value(mapping["frame_start"], "frame_start"),
            frame_end=_integer_value(mapping["frame_end"], "frame_end"),
            observations=tuple(observations),
        )

    def to_mapping(self) -> dict[str, object]:
        return {
            "measurement_id": self.measurement_id,
            "tracker_id": self.tracker_id,
            "component_id": self.component_id,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "observations": [observation.to_mapping() for observation in self.observations],
        }


@dataclass(frozen=True, slots=True)
class H9SelectionMetadataV1:
    measurement_id: str
    tracker_id: int
    component_id: int
    frame_start: int
    frame_end: int
    selected_frame_indices: tuple[int, ...]
    selected_timestamps_s: tuple[float, ...]
    selected_observation_count: int
    selected_span_s: float
    maximum_source_frame_gap: int
    projection_chart_id: str
    selected_observations_hash: str
    structural_conditions_hash: str

    def __post_init__(self) -> None:
        _require_nonempty_text(self.measurement_id, "measurement_id")
        _require_nonnegative_integer(self.tracker_id, "tracker_id")
        _require_nonnegative_integer(self.component_id, "component_id")
        _require_nonnegative_integer(self.frame_start, "frame_start")
        _require_nonnegative_integer(self.frame_end, "frame_end")
        if self.frame_end < self.frame_start:
            raise H9ContractError("frame_end must be greater than or equal to frame_start")
        if type(self.selected_frame_indices) is not tuple:
            raise H9ContractError("selected_frame_indices must be an exact tuple")
        if type(self.selected_timestamps_s) is not tuple:
            raise H9ContractError("selected_timestamps_s must be an exact tuple")
        for frame_index in self.selected_frame_indices:
            _require_nonnegative_integer(frame_index, "selected_frame_indices item")
        normalized_timestamps = tuple(
            _canonical_float(timestamp, "selected_timestamps_s item")
            for timestamp in self.selected_timestamps_s
        )
        object.__setattr__(self, "selected_timestamps_s", normalized_timestamps)
        _require_nonnegative_integer(self.selected_observation_count, "selected_observation_count")
        object.__setattr__(
            self,
            "selected_span_s",
            _canonical_float(self.selected_span_s, "selected_span_s"),
        )
        _require_nonnegative_integer(self.maximum_source_frame_gap, "maximum_source_frame_gap")
        if self.projection_chart_id not in H9_PROJECTION_CHART_IDS:
            raise H9ContractError("raw_failure_projection_chart")
        _require_sha256(self.selected_observations_hash, "selected_observations_hash")
        _require_sha256(self.structural_conditions_hash, "structural_conditions_hash")
        if self.structural_conditions_hash != H9_STRUCTURAL_CONDITIONS_HASH:
            raise H9ContractError("structural_conditions_hash does not match frozen H9 conditions")
        if len(self.selected_frame_indices) != self.selected_observation_count:
            raise H9ContractError("selected frame count does not match")
        if len(self.selected_timestamps_s) != self.selected_observation_count:
            raise H9ContractError("selected timestamp count does not match")
        if self.selected_observation_count == 0:
            raise H9ContractError("selection metadata cannot be empty")
        if any(
            current <= previous
            for previous, current in zip(
                self.selected_frame_indices,
                self.selected_frame_indices[1:],
                strict=False,
            )
        ):
            raise H9ContractError("selected_frame_indices must be strictly increasing and unique")
        if any(
            current <= previous
            for previous, current in zip(
                self.selected_timestamps_s,
                self.selected_timestamps_s[1:],
                strict=False,
            )
        ):
            raise H9ContractError("selected_timestamps_s must be strictly increasing and unique")
        if (
            self.selected_frame_indices[0] < self.frame_start
            or self.selected_frame_indices[-1] > self.frame_end
        ):
            raise H9ContractError("selected_frame_indices must be inside the frozen frame window")
        if self.selected_span_s != (self.selected_timestamps_s[-1] - self.selected_timestamps_s[0]):
            raise H9ContractError("selected_span_s does not match selected_timestamps_s")

    def to_mapping(self) -> dict[str, object]:
        return {
            "measurement_id": self.measurement_id,
            "tracker_id": self.tracker_id,
            "component_id": self.component_id,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "selected_frame_indices": list(self.selected_frame_indices),
            "selected_timestamps_s": list(self.selected_timestamps_s),
            "selected_observation_count": self.selected_observation_count,
            "selected_span_s": self.selected_span_s,
            "maximum_source_frame_gap": self.maximum_source_frame_gap,
            "projection_chart_id": self.projection_chart_id,
            "selected_observations_hash": self.selected_observations_hash,
            "structural_conditions_hash": self.structural_conditions_hash,
        }


@dataclass(frozen=True, slots=True)
class H9RawPrediction:
    measurement_id: str
    tracker_id: int
    component_id: int
    frame_start: int
    frame_end: int
    beta_x_mps: float
    beta_y_mps: float
    raw_speed_kmh: float
    selection_hash: str
    selection: H9SelectionMetadataV1

    def __post_init__(self) -> None:
        _require_nonempty_text(self.measurement_id, "measurement_id")
        _require_nonnegative_integer(self.tracker_id, "tracker_id")
        _require_nonnegative_integer(self.component_id, "component_id")
        _require_nonnegative_integer(self.frame_start, "frame_start")
        _require_nonnegative_integer(self.frame_end, "frame_end")
        if self.frame_end < self.frame_start:
            raise H9ContractError("frame_end must be greater than or equal to frame_start")
        object.__setattr__(
            self,
            "beta_x_mps",
            _canonical_float(self.beta_x_mps, "beta_x_mps"),
        )
        object.__setattr__(
            self,
            "beta_y_mps",
            _canonical_float(self.beta_y_mps, "beta_y_mps"),
        )
        object.__setattr__(
            self,
            "raw_speed_kmh",
            _canonical_float(self.raw_speed_kmh, "raw_speed_kmh"),
        )
        _require_sha256(self.selection_hash, "selection_hash")
        if type(self.selection) is not H9SelectionMetadataV1:
            raise H9ContractError("selection must be H9SelectionMetadataV1")
        if (
            self.measurement_id,
            self.tracker_id,
            self.component_id,
            self.frame_start,
            self.frame_end,
        ) != (
            self.selection.measurement_id,
            self.selection.tracker_id,
            self.selection.component_id,
            self.selection.frame_start,
            self.selection.frame_end,
        ):
            raise H9ContractError("raw prediction identity/window does not match selection")
        if canonical_hash(self.selection.to_mapping()) != self.selection_hash:
            raise H9ContractError("selection_hash does not bind selection metadata")
        expected_speed_kmh = 3.6 * math.hypot(self.beta_x_mps, self.beta_y_mps)
        if not math.isfinite(expected_speed_kmh) or self.raw_speed_kmh != expected_speed_kmh:
            raise H9ContractError("raw_speed_kmh does not equal 3.6 * hypot(beta_x, beta_y)")

    def to_mapping(self) -> dict[str, object]:
        return {
            "measurement_id": self.measurement_id,
            "tracker_id": self.tracker_id,
            "component_id": self.component_id,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "beta_x_mps": self.beta_x_mps,
            "beta_y_mps": self.beta_y_mps,
            "raw_speed_kmh": self.raw_speed_kmh,
            "selection_hash": self.selection_hash,
            "selection": self.selection.to_mapping(),
        }


def _require_exact_keys(
    mapping: Mapping[str, object],
    expected: frozenset[str],
    label: str,
) -> None:
    if any(type(key) is not str for key in mapping):
        raise H9ContractError(f"{label} keys must be strings")
    actual = set(mapping)
    if actual != expected:
        raise H9ContractError(
            f"{label} must have exact fields {sorted(expected)}; got {sorted(actual)}"
        )


def _integer_value(value: object, field: str) -> int:
    _require_nonnegative_integer(value, field)
    return cast(int, value)


def _float_value(value: object, field: str) -> float:
    return _canonical_float(value, field)


def _text_value(value: object, field: str) -> str:
    _require_nonempty_text(value, field)
    return cast(str, value)


def _projection_chart_value(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise H9ContractError("raw_failure_projection_chart")
    return value


def _require_nonnegative_integer(value: object, field: str) -> None:
    if type(value) is not int or value < 0:
        raise H9ContractError(f"{field} must be a nonnegative integer")


def _require_finite_number(value: object, field: str) -> None:
    if type(value) not in (int, float):
        raise H9ContractError(f"{field} must be a finite number")
    if not math.isfinite(cast(float | int, value)):
        raise H9ContractError(f"{field} must be a finite number")


def _canonical_float(value: object, field: str) -> float:
    _require_finite_number(value, field)
    normalized = float(cast(float | int, value))
    return 0.0 if normalized == 0.0 else normalized


def _require_nonempty_text(value: object, field: str) -> None:
    if not isinstance(value, str) or not value:
        raise H9ContractError(f"{field} must be nonempty text")


def _require_sha256(value: str, field: str) -> None:
    if len(value) != 64 or any(character not in string.hexdigits for character in value):
        raise H9ContractError(f"{field} must be lowercase SHA256")
    if value.lower() != value:
        raise H9ContractError(f"{field} must be lowercase SHA256")
