"""Pure binary64 kernels for the preregistered TUMTraf axial-heading stage."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from typing import Literal, TypeGuard

Axis2 = tuple[float, float]
LookupState = Literal[
    "valid",
    "no_coverage",
    "overlap_collision",
    "multiple_roads",
    "multiple_structural_clusters",
    "R_computed_zero",
    "nonfinite",
]


class AxialHeadingError(ValueError):
    """Fail-closed error raised by the pure axial kernel."""


@dataclass(frozen=True)
class AxialResultant:
    components: Axis2
    doubled_axis: Axis2
    resultant_raw: float
    resultant_diagnostic: float


@dataclass(frozen=True)
class AxialMeanResult(AxialResultant):
    vertex_doubled_axes: tuple[Axis2, ...]


@dataclass(frozen=True)
class AxialContribution:
    """One rendered cell contribution with complete structural provenance."""

    camera_id: str
    road_id: int
    lane_section_s: float
    strip_index: int
    triangle_index: int
    grid_cell: tuple[int, int]
    doubled_axis: Axis2

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id:
            raise AxialHeadingError("camera_id must be non-empty")
        if isinstance(self.road_id, bool) or not isinstance(self.road_id, int):
            raise AxialHeadingError("road_id must be an integer")
        if not _is_finite_number(self.lane_section_s):
            raise AxialHeadingError("lane_section_s must be finite")
        for name in ("strip_index", "triangle_index"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise AxialHeadingError(f"{name} must be a non-negative integer")
        if (
            not isinstance(self.grid_cell, tuple)
            or len(self.grid_cell) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) for value in self.grid_cell
            )
        ):
            raise AxialHeadingError("grid_cell must contain two integer indices")
        resultant = normalize_resultant(*self.doubled_axis)
        object.__setattr__(self, "lane_section_s", float(self.lane_section_s))
        object.__setattr__(self, "doubled_axis", resultant.doubled_axis)

    @property
    def structural_cluster(self) -> tuple[int, float, int]:
        return (self.road_id, self.lane_section_s, self.strip_index)

    @property
    def provenance_identity(self) -> tuple[object, ...]:
        return (
            self.camera_id,
            self.road_id,
            self.lane_section_s,
            self.strip_index,
            self.triangle_index,
            *self.grid_cell,
            *self.doubled_axis,
        )


@dataclass(frozen=True)
class LookupResult:
    state: LookupState
    doubled_axis: Axis2 | None = None
    resultant_raw: float | None = None
    resultant_diagnostic: float | None = None
    road_cardinality: int = 0
    structural_cluster_cardinality: int = 0
    unique_cell_count: int = 0


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _finite_float(value: object, label: str) -> float:
    if not _is_finite_number(value):
        raise AxialHeadingError(f"{label} must be finite")
    return float(value)


def _positive_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _unit_axis(axis: Sequence[float], label: str) -> Axis2:
    if isinstance(axis, (str, bytes)) or len(axis) != 2:
        raise AxialHeadingError(f"{label} must contain two finite values")
    x = _finite_float(axis[0], label)
    y = _finite_float(axis[1], label)
    length = math.hypot(x, y)
    if not math.isfinite(length) or length == 0.0:
        raise AxialHeadingError(f"{label} must be non-zero and finite")
    return (_positive_zero(x / length), _positive_zero(y / length))


def normalize_segment_axis(start: Sequence[float], end: Sequence[float]) -> Axis2:
    """Return the unoriented unit axis of one finite, non-zero segment."""

    if isinstance(start, (str, bytes)) or isinstance(end, (str, bytes)):
        raise AxialHeadingError("segment endpoints must contain two finite values")
    if len(start) != 2 or len(end) != 2:
        raise AxialHeadingError("segment endpoints must contain two finite values")
    start_x = _finite_float(start[0], "segment start")
    start_y = _finite_float(start[1], "segment start")
    end_x = _finite_float(end[0], "segment end")
    end_y = _finite_float(end[1], "segment end")
    return _unit_axis((end_x - start_x, end_y - start_y), "lane segment")


def doubled_axis(axis: Sequence[float]) -> Axis2:
    """Map an unoriented unit axis to its doubled-angle representation."""

    x, y = _unit_axis(axis, "axis")
    return (_positive_zero(x * x - y * y), _positive_zero(2.0 * x * y))


def normalize_resultant(component_c: object, component_s: object) -> AxialResultant:
    """Normalize one computed doubled-axis resultant without a semantic threshold."""

    c = _finite_float(component_c, "resultant C")
    s = _finite_float(component_s, "resultant S")
    if c == 0.0 and s == 0.0:
        raise AxialHeadingError("R_computed_zero")
    resultant_raw = math.hypot(c, s)
    if not math.isfinite(resultant_raw) or resultant_raw == 0.0:
        raise AxialHeadingError("resultant is non-finite")
    return AxialResultant(
        components=(_positive_zero(c), _positive_zero(s)),
        doubled_axis=(
            _positive_zero(c / resultant_raw),
            _positive_zero(s / resultant_raw),
        ),
        resultant_raw=resultant_raw,
        resultant_diagnostic=min(1.0, resultant_raw),
    )


def weighted_axial_mean(
    axes: Sequence[Sequence[float]],
    weights: Sequence[float],
) -> AxialMeanResult:
    """Compute the preregistered non-negative weighted doubled-axis mean."""

    if not axes or len(axes) != len(weights):
        raise AxialHeadingError("axes and weights must have the same non-zero length")
    normalized_axes = tuple(_unit_axis(axis, "axis") for axis in axes)
    normalized_weights_source = tuple(_finite_float(weight, "weight") for weight in weights)
    if any(weight < 0.0 for weight in normalized_weights_source):
        raise AxialHeadingError("weights must be non-negative")
    weight_sum = math.fsum(normalized_weights_source)
    if not math.isfinite(weight_sum) or weight_sum <= 0.0:
        raise AxialHeadingError("weight sum must be finite and positive")
    normalized_weights = tuple(weight / weight_sum for weight in normalized_weights_source)
    vertex_axes = tuple(doubled_axis(axis) for axis in normalized_axes)
    component_c = math.fsum(
        weight * axis[0] for weight, axis in zip(normalized_weights, vertex_axes, strict=True)
    )
    component_s = math.fsum(
        weight * axis[1] for weight, axis in zip(normalized_weights, vertex_axes, strict=True)
    )
    resultant = normalize_resultant(component_c, component_s)
    return AxialMeanResult(
        components=resultant.components,
        doubled_axis=resultant.doubled_axis,
        resultant_raw=resultant.resultant_raw,
        resultant_diagnostic=resultant.resultant_diagnostic,
        vertex_doubled_axes=vertex_axes,
    )


def resolve_lookup(contributions: Sequence[AxialContribution]) -> LookupResult:
    """Resolve a frozen stencil in road, cluster, then cell-collision order."""

    if not all(isinstance(value, AxialContribution) for value in contributions):
        return LookupResult(state="nonfinite")
    unique = {canonical_json_bytes(value.provenance_identity): value for value in contributions}
    rows = tuple(unique[key] for key in sorted(unique))
    if not rows:
        return LookupResult(state="no_coverage")
    roads = {row.road_id for row in rows}
    if len(roads) != 1:
        return LookupResult(state="multiple_roads", road_cardinality=len(roads))
    clusters = {row.structural_cluster for row in rows}
    if len(clusters) != 1:
        return LookupResult(
            state="multiple_structural_clusters",
            road_cardinality=1,
            structural_cluster_cardinality=len(clusters),
        )
    cells: dict[tuple[int, int], list[AxialContribution]] = {}
    for row in rows:
        cells.setdefault(row.grid_cell, []).append(row)
    if any(len(values) > 1 for values in cells.values()):
        return LookupResult(
            state="overlap_collision",
            road_cardinality=1,
            structural_cluster_cardinality=1,
            unique_cell_count=len(cells),
        )
    try:
        mean = normalize_resultant(
            math.fsum(row.doubled_axis[0] for row in rows) / len(rows),
            math.fsum(row.doubled_axis[1] for row in rows) / len(rows),
        )
    except AxialHeadingError as exc:
        state: LookupState = "R_computed_zero" if str(exc) == "R_computed_zero" else "nonfinite"
        return LookupResult(
            state=state,
            road_cardinality=1,
            structural_cluster_cardinality=1,
            unique_cell_count=len(cells),
        )
    return LookupResult(
        state="valid",
        doubled_axis=mean.doubled_axis,
        resultant_raw=mean.resultant_raw,
        resultant_diagnostic=mean.resultant_diagnostic,
        road_cardinality=1,
        structural_cluster_cardinality=1,
        unique_cell_count=len(cells),
    )


def canonical_float_bytes(value: object) -> bytes:
    """Serialize a finite binary64 value with signed zero canonicalized."""

    return struct.pack(">d", _positive_zero(_finite_float(value, "canonical float")))


def _canonical_value(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return _canonical_value(asdict(value))
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("canonical mappings require string keys")
        return {key: _canonical_value(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical JSON rejects non-finite floats")
        return _positive_zero(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"unsupported canonical JSON value: {type(value).__name__}")


def canonical_json_bytes(value: object) -> bytes:
    """Return deterministic UTF-8 JSON bytes for hashes and receipts."""

    return (
        json.dumps(
            _canonical_value(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


__all__ = [
    "AxialContribution",
    "AxialHeadingError",
    "AxialMeanResult",
    "AxialResultant",
    "LookupResult",
    "canonical_float_bytes",
    "canonical_json_bytes",
    "canonical_sha256",
    "doubled_axis",
    "normalize_resultant",
    "normalize_segment_axis",
    "resolve_lookup",
    "weighted_axial_mean",
]
