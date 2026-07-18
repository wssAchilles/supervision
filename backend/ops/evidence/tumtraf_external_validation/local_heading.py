"""GT-blind local-heading geometry for the frozen TUMTraf R2 stage.

This module deliberately accepts only a statically verified receipt and synthetic
camera observations.  Dynamic reference data is outside this boundary.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from domain.speed.interval_estimation import _linear_fit

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RECEIPT_KIND = "tumtraf_r2_official_hd_map_local_heading_geometry_freeze_receipt"
_EXPECTED_STAGE_ID = "tumtraf_r2_official_hd_map_local_heading_v1"
_LEGACY_STOP_STATUS = "blocked_no_unique_official_longitudinal_axis"
_TOKEN_PROVENANCE = object()
_FORBIDDEN_RECEIPT_KEYS = frozenset(
    {
        "reference_speed",
        "truth_speed",
        "reference_lane",
        "truth_lane",
        "reference_trajectory",
        "reference_association",
        "lidar_uuid",
    }
)
_RECEIPT_FIELDS = frozenset(
    {
        "artifact_kind",
        "stage_id",
        "phase_a_authorized",
        "reference_derived",
        "legacy_feasibility",
        "map_code_sha256",
        "map_archive_sha256",
        "lane_samples_sha256",
        "calibration_sha256",
        "heading_lookup_contract_sha256",
        "projection_gate_sha256",
        "geometry_receipt_sha256",
    }
)
_LEGACY_FIELDS = frozenset({"sha256", "status", "phase_a_authorized", "longitudinal_axis"})
_MIN_SAMPLES = 8
_MIN_SPAN_S = 0.4
_MIN_FRAME_COVERAGE = 0.5
_MAX_SOURCE_FRAME_GAP = 20


def _sha256_text(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA256 hex digest")
    return value


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _non_negative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _identifier(value: object, label: str) -> int | str:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{label} must be an integer or non-empty string")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{label} must be an integer or non-empty string")
    return value


@dataclass(frozen=True)
class HeadingCandidate:
    """One static map heading hit for a source observation."""

    road_id: int | str
    heading_cluster: int | str
    angle_rad: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "road_id", _identifier(self.road_id, "road_id"))
        object.__setattr__(
            self,
            "heading_cluster",
            _identifier(self.heading_cluster, "heading_cluster"),
        )
        object.__setattr__(self, "angle_rad", _finite(self.angle_rad, "angle_rad"))


@dataclass(frozen=True)
class LocalHeadingObservation:
    """A GT-blind projected camera point and its static map heading hits."""

    frame_index: int
    timestamp_ns: int
    point_m: tuple[float, float, float]
    candidates: tuple[HeadingCandidate, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame_index", _non_negative_int(self.frame_index, "frame_index"))
        object.__setattr__(
            self,
            "timestamp_ns",
            _non_negative_int(self.timestamp_ns, "timestamp_ns"),
        )
        if not isinstance(self.point_m, (tuple, list)) or len(self.point_m) != 3:
            raise ValueError("point_m must contain three finite values")
        point = tuple(_finite(value, "point_m") for value in self.point_m)
        if not math.isclose(point[2], 0.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("point_m must lie on the frozen z=0 ground plane")
        object.__setattr__(self, "point_m", point)
        if not isinstance(self.candidates, (tuple, list)) or not self.candidates:
            raise ValueError("candidates must be non-empty")
        candidates = tuple(self.candidates)
        if not all(isinstance(value, HeadingCandidate) for value in candidates):
            raise TypeError("candidates must contain HeadingCandidate values")
        object.__setattr__(self, "candidates", candidates)


@dataclass(frozen=True)
class LocalHeadingStaticContract:
    """Hashes that identify the approved static geometry inputs."""

    stage_id: str
    legacy_feasibility_sha256: str
    map_code_sha256: str
    map_archive_sha256: str
    lane_samples_sha256: str
    calibration_sha256: tuple[str, ...]
    heading_lookup_contract_sha256: str
    projection_gate_sha256: str
    geometry_receipt_sha256: str

    def __post_init__(self) -> None:
        if self.stage_id != _EXPECTED_STAGE_ID:
            raise ValueError(f"stage_id must be {_EXPECTED_STAGE_ID}")
        for field in (
            "legacy_feasibility_sha256",
            "map_code_sha256",
            "map_archive_sha256",
            "lane_samples_sha256",
            "heading_lookup_contract_sha256",
            "projection_gate_sha256",
            "geometry_receipt_sha256",
        ):
            object.__setattr__(self, field, _sha256_text(getattr(self, field), field))
        if (
            not isinstance(self.calibration_sha256, (tuple, list))
            or len(self.calibration_sha256) != 2
        ):
            raise ValueError("calibration_sha256 must contain south1 and south2 hashes")
        calibration = tuple(
            _sha256_text(value, "calibration_sha256") for value in self.calibration_sha256
        )
        object.__setattr__(self, "calibration_sha256", calibration)


class ApprovedLocalHeadingToken:
    """Opaque authorization minted only by :func:`authorize_local_heading`."""

    contract: LocalHeadingStaticContract
    receipt_sha256: str
    _provenance: object
    __slots__ = ("contract", "receipt_sha256", "_provenance", "__weakref__")

    def __new__(cls, *_args: object, **_kwargs: object) -> ApprovedLocalHeadingToken:
        return object.__new__(cls)

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("ApprovedLocalHeadingToken must be created by the factory")

    def __setattr__(self, name: str, value: object) -> None:
        if hasattr(self, name):
            raise AttributeError("ApprovedLocalHeadingToken is immutable")
        object.__setattr__(self, name, value)


_MINTED_TOKENS: weakref.WeakSet[ApprovedLocalHeadingToken] = weakref.WeakSet()


@dataclass(frozen=True)
class LocalHeadingCoordinateResult:
    coordinate_m: tuple[float, ...]
    oriented_tangents: tuple[tuple[float, float], ...]
    frame_indices: tuple[int, ...]
    timestamp_ns: tuple[int, ...]
    road_id: int | str
    heading_cluster: int | str


@dataclass(frozen=True)
class LocalHeadingSpeedEstimate:
    speed_kmh: float
    raw_slope_mps: float
    coordinate_m: tuple[float, ...]
    frame_start: int
    frame_end: int
    sample_count: int
    span_s: float
    frame_coverage: float
    max_source_frame_gap: int
    road_id: int | str
    heading_cluster: int | str


def _strict_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate receipt key: {key}")
        result[key] = value
    return result


def _reject_unrecognized_fields(value: object, allowed: frozenset[str], label: str) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"{label} contains unrecognized field: {sorted(unknown)[0]}")


def authorize_local_heading(
    *,
    receipt_bytes: bytes,
    receipt: Mapping[str, object],
    expected: LocalHeadingStaticContract,
) -> ApprovedLocalHeadingToken:
    """Validate a static freeze receipt and mint an opaque authorization token."""

    if not isinstance(expected, LocalHeadingStaticContract):
        raise TypeError("expected must be LocalHeadingStaticContract")
    if not isinstance(receipt, Mapping):
        raise TypeError("receipt must be a mapping")
    if not isinstance(receipt_bytes, bytes):
        raise TypeError("receipt_bytes must be bytes")

    if receipt.get("artifact_kind") != _RECEIPT_KIND:
        raise ValueError("receipt artifact kind is not the local-heading freeze receipt")
    if receipt.get("stage_id") != _EXPECTED_STAGE_ID:
        raise ValueError("receipt stage_id is not the frozen local-heading stage")
    if receipt.get("stage_id") != expected.stage_id:
        raise ValueError("receipt stage_id differs from the static contract")
    if receipt.get("phase_a_authorized") is not True:
        raise ValueError("receipt is not phase-a authorized")
    if receipt.get("reference_derived") is not False:
        raise ValueError("local-heading geometry must not be reference-derived")
    _reject_unrecognized_fields(receipt, _RECEIPT_FIELDS, "receipt")
    forbidden = _FORBIDDEN_RECEIPT_KEYS.intersection(receipt)
    if forbidden:
        raise ValueError(f"receipt contains forbidden reference field: {sorted(forbidden)[0]}")

    legacy = receipt.get("legacy_feasibility")
    if not isinstance(legacy, Mapping):
        raise ValueError("legacy feasibility section is missing")
    _reject_unrecognized_fields(legacy, _LEGACY_FIELDS, "legacy feasibility")
    if (
        legacy.get("sha256") != expected.legacy_feasibility_sha256
        or legacy.get("status") != _LEGACY_STOP_STATUS
        or legacy.get("phase_a_authorized") is not False
        or legacy.get("longitudinal_axis") is not None
    ):
        raise ValueError("legacy feasibility stop is not bound to the approved failure")

    expected_hashes = {
        "map_code_sha256": expected.map_code_sha256,
        "map_archive_sha256": expected.map_archive_sha256,
        "lane_samples_sha256": expected.lane_samples_sha256,
        "heading_lookup_contract_sha256": expected.heading_lookup_contract_sha256,
        "projection_gate_sha256": expected.projection_gate_sha256,
    }
    for field, value in expected_hashes.items():
        if receipt.get(field) != value:
            label = field.removesuffix("_sha256").replace("_", " ")
            raise ValueError(f"{label} hash differs from the static contract")
    receipt_geometry_hash = receipt.get("geometry_receipt_sha256")
    if (
        receipt_geometry_hash is not None
        and receipt_geometry_hash != expected.geometry_receipt_sha256
    ):
        raise ValueError("geometry receipt hash differs from the static contract")
    calibration = receipt.get("calibration_sha256")
    normalized_calibration = tuple(calibration) if isinstance(calibration, (tuple, list)) else None
    if normalized_calibration != expected.calibration_sha256:
        raise ValueError("calibration hash differs from the static contract")

    receipt_sha256 = hashlib.sha256(receipt_bytes).hexdigest()
    if receipt_sha256 != expected.geometry_receipt_sha256:
        raise ValueError("geometry receipt SHA256 differs from the static contract")
    try:
        parsed = json.loads(
            receipt_bytes.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("receipt_bytes must contain valid JSON") from exc
    if not isinstance(parsed, dict) or parsed != dict(receipt):
        raise ValueError("receipt bytes do not match the receipt mapping")
    token = object.__new__(ApprovedLocalHeadingToken)
    object.__setattr__(token, "contract", expected)
    object.__setattr__(token, "receipt_sha256", receipt_sha256)
    object.__setattr__(token, "_provenance", _TOKEN_PROVENANCE)
    _MINTED_TOKENS.add(token)
    return token


def _check_token(token: ApprovedLocalHeadingToken) -> None:
    if (
        not isinstance(token, ApprovedLocalHeadingToken)
        or token not in _MINTED_TOKENS
        or getattr(token, "_provenance", None) is not _TOKEN_PROVENANCE
        or token.contract.stage_id != _EXPECTED_STAGE_ID
    ):
        raise TypeError(
            "local-heading operation requires a token minted by authorize_local_heading"
        )


def _selected_candidates(
    observations: tuple[LocalHeadingObservation, ...],
) -> tuple[HeadingCandidate, ...]:
    if not observations:
        raise ValueError("observations must not be empty")
    for left, right in zip(observations, observations[1:], strict=False):
        if right.frame_index <= left.frame_index:
            raise ValueError("frame indices must be strictly increasing")
        if right.timestamp_ns <= left.timestamp_ns:
            raise ValueError("timestamps must be strictly increasing")
    selected: list[HeadingCandidate] = []
    for observation in observations:
        if len(observation.candidates) != 1:
            raise ValueError("each observation must have exactly one heading candidate")
        selected.append(observation.candidates[0])
    roads = {candidate.road_id for candidate in selected}
    if len(roads) != 1:
        raise ValueError("window contains more than one road")
    clusters = {candidate.heading_cluster for candidate in selected}
    if len(clusters) != 1:
        raise ValueError("window contains more than one heading cluster")
    return tuple(selected)


def _oriented_tangents(candidates: Sequence[HeadingCandidate]) -> tuple[tuple[float, float], ...]:
    tangents: list[tuple[float, float]] = []
    for index, candidate in enumerate(candidates):
        x = math.cos(candidate.angle_rad)
        y = math.sin(candidate.angle_rad)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("heading tangent is non-finite")
        norm = math.hypot(x, y)
        if norm <= 0.0 or not math.isfinite(norm):
            raise ValueError("heading tangent is degenerate")
        tangent = (x / norm, y / norm)
        if index == 0:
            if tangent[0] < 0.0 or (tangent[0] == 0.0 and tangent[1] < 0.0):
                tangent = (-tangent[0], -tangent[1])
        elif tangent[0] * tangents[-1][0] + tangent[1] * tangents[-1][1] < 0.0:
            tangent = (-tangent[0], -tangent[1])
        tangents.append(tangent)
    return tuple(tangents)


def build_cumulative_coordinate(
    token: ApprovedLocalHeadingToken,
    observations: Sequence[LocalHeadingObservation],
) -> LocalHeadingCoordinateResult:
    """Build a deterministic local curvilinear coordinate without reference data."""

    _check_token(token)
    rows = tuple(observations)
    if not all(isinstance(row, LocalHeadingObservation) for row in rows):
        raise TypeError("observations must contain LocalHeadingObservation values")
    candidates = _selected_candidates(rows)
    tangents = _oriented_tangents(candidates)
    coordinates = [0.0]
    for previous, current, left, right in zip(
        tangents[:-1],
        tangents[1:],
        rows[:-1],
        rows[1:],
        strict=True,
    ):
        sum_x = previous[0] + current[0]
        sum_y = previous[1] + current[1]
        norm = math.hypot(sum_x, sum_y)
        if norm <= 0.0 or not math.isfinite(norm):
            raise ValueError("adjacent heading tangents cannot be averaged")
        average = (sum_x / norm, sum_y / norm)
        dx = right.point_m[0] - left.point_m[0]
        dy = right.point_m[1] - left.point_m[1]
        increment = average[0] * dx + average[1] * dy
        if not math.isfinite(increment):
            raise ValueError("cumulative coordinate is non-finite")
        coordinates.append(coordinates[-1] + increment)
    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError("cumulative coordinate is non-finite")
    return LocalHeadingCoordinateResult(
        coordinate_m=tuple(coordinates),
        oriented_tangents=tangents,
        frame_indices=tuple(row.frame_index for row in rows),
        timestamp_ns=tuple(row.timestamp_ns for row in rows),
        road_id=candidates[0].road_id,
        heading_cluster=candidates[0].heading_cluster,
    )


def estimate_local_heading_speed(
    token: ApprovedLocalHeadingToken,
    observations: Sequence[LocalHeadingObservation],
) -> LocalHeadingSpeedEstimate:
    """Estimate speed from local coordinate and actual nanosecond timestamps."""

    coordinate = build_cumulative_coordinate(token, observations)
    timestamps = coordinate.timestamp_ns
    if any(right <= left for left, right in zip(timestamps, timestamps[1:], strict=False)):
        raise ValueError("timestamps must be strictly increasing")
    sample_count = len(timestamps)
    if sample_count < _MIN_SAMPLES:
        raise ValueError("insufficient samples for local-heading speed")
    span_s = (timestamps[-1] - timestamps[0]) / 1_000_000_000.0
    if not math.isfinite(span_s) or span_s < _MIN_SPAN_S:
        raise ValueError("insufficient timestamp span")
    frame_indices = coordinate.frame_indices
    frame_coverage = sample_count / (frame_indices[-1] - frame_indices[0] + 1)
    if frame_coverage < _MIN_FRAME_COVERAGE:
        raise ValueError("insufficient frame coverage")
    max_gap = max(
        (right - left for left, right in zip(frame_indices, frame_indices[1:], strict=False)),
        default=0,
    )
    if max_gap > _MAX_SOURCE_FRAME_GAP:
        raise ValueError("source frame gap exceeds frozen maximum")
    timestamps_s = [value / 1_000_000_000.0 for value in timestamps]
    try:
        slope, _ = _linear_fit(timestamps_s, list(coordinate.coordinate_m))
    except (ArithmeticError, ValueError) as exc:
        raise ValueError("local-heading regression is rank deficient") from exc
    if not math.isfinite(slope):
        raise ValueError("local-heading regression is non-finite")
    speed_kmh = 3.6 * abs(slope)
    if not math.isfinite(speed_kmh):
        raise ValueError("local-heading speed is non-finite")
    return LocalHeadingSpeedEstimate(
        speed_kmh=speed_kmh,
        raw_slope_mps=slope,
        coordinate_m=coordinate.coordinate_m,
        frame_start=frame_indices[0],
        frame_end=frame_indices[-1],
        sample_count=sample_count,
        span_s=span_s,
        frame_coverage=frame_coverage,
        max_source_frame_gap=max_gap,
        road_id=coordinate.road_id,
        heading_cluster=coordinate.heading_cluster,
    )


__all__ = [
    "ApprovedLocalHeadingToken",
    "HeadingCandidate",
    "LocalHeadingCoordinateResult",
    "LocalHeadingObservation",
    "LocalHeadingSpeedEstimate",
    "LocalHeadingStaticContract",
    "authorize_local_heading",
    "build_cumulative_coordinate",
    "estimate_local_heading_speed",
]
