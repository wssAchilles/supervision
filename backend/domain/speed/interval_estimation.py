from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar


@dataclass(frozen=True)
class MetricObservationV2:
    """GT-blind metric observation used by offline interval estimators."""

    schema_version: int
    frame_index: int
    timestamp_s: float
    tracker_id: int
    component_id: int
    class_id: int
    bbox_xyxy: tuple[float, float, float, float]
    detection_confidence: float
    ground_contact_point_px: tuple[float, float]
    ground_contact_source: str
    ground_contact_sigma_px: tuple[float, float]
    world_point_m: tuple[float, float]
    world_covariance_m2: tuple[tuple[float, float], tuple[float, float]]
    lane_id: str | None
    auxiliary_velocity_mps: tuple[float, float] | None
    auxiliary_velocity_covariance_m2ps2: tuple[tuple[float, float], tuple[float, float]] | None
    auxiliary_velocity_confidence: float | None

    FIELD_NAMES: ClassVar[frozenset[str]] = frozenset(
        {
            "schema_version",
            "frame_index",
            "timestamp_s",
            "tracker_id",
            "component_id",
            "class_id",
            "bbox_xyxy",
            "detection_confidence",
            "ground_contact_point_px",
            "ground_contact_source",
            "ground_contact_sigma_px",
            "world_point_m",
            "world_covariance_m2",
            "lane_id",
            "auxiliary_velocity_mps",
            "auxiliary_velocity_covariance_m2ps2",
            "auxiliary_velocity_confidence",
        }
    )

    def __post_init__(self) -> None:
        schema_version = _non_negative_int(self.schema_version, "schema_version")
        if schema_version != 2:
            raise ValueError("schema_version must be 2")
        frame_index = _non_negative_int(self.frame_index, "frame_index")
        tracker_id = _non_negative_int(self.tracker_id, "tracker_id")
        component_id = _non_negative_int(self.component_id, "component_id")
        class_id = _non_negative_int(self.class_id, "class_id")
        timestamp_s = _finite_number(self.timestamp_s, "timestamp_s", minimum=0.0)
        bbox = _finite_vector(self.bbox_xyxy, 4, "bbox_xyxy")
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError("bbox_xyxy must have positive area")
        detection_confidence = _unit_interval(
            self.detection_confidence,
            "detection_confidence",
        )
        contact_point = _finite_vector(
            self.ground_contact_point_px,
            2,
            "ground_contact_point_px",
        )
        if (
            not isinstance(self.ground_contact_source, str)
            or not self.ground_contact_source.strip()
        ):
            raise ValueError("ground_contact_source must be a non-empty string")
        contact_sigma = _finite_vector(
            self.ground_contact_sigma_px,
            2,
            "ground_contact_sigma_px",
            minimum=0.0,
        )
        world_point = _finite_vector(self.world_point_m, 2, "world_point_m")
        world_covariance = _covariance_2d(self.world_covariance_m2, "world_covariance_m2")

        if self.lane_id is not None and (
            not isinstance(self.lane_id, str) or not self.lane_id.strip()
        ):
            raise ValueError("lane_id must be null or a non-empty string")
        lane_id = self.lane_id.strip() if isinstance(self.lane_id, str) else None

        auxiliary_values = (
            self.auxiliary_velocity_mps,
            self.auxiliary_velocity_covariance_m2ps2,
            self.auxiliary_velocity_confidence,
        )
        if any(value is None for value in auxiliary_values) and not all(
            value is None for value in auxiliary_values
        ):
            raise ValueError("auxiliary velocity fields must be provided together")
        if self.auxiliary_velocity_mps is None:
            auxiliary_velocity = None
            auxiliary_covariance = None
            auxiliary_confidence = None
        else:
            auxiliary_velocity_values = _finite_vector(
                self.auxiliary_velocity_mps,
                2,
                "auxiliary_velocity_mps",
            )
            auxiliary_velocity = (
                auxiliary_velocity_values[0],
                auxiliary_velocity_values[1],
            )
            auxiliary_covariance = _covariance_2d(
                self.auxiliary_velocity_covariance_m2ps2,
                "auxiliary_velocity_covariance_m2ps2",
            )
            auxiliary_confidence = _unit_interval(
                self.auxiliary_velocity_confidence,
                "auxiliary_velocity_confidence",
            )

        normalized = {
            "schema_version": schema_version,
            "frame_index": frame_index,
            "timestamp_s": timestamp_s,
            "tracker_id": tracker_id,
            "component_id": component_id,
            "class_id": class_id,
            "bbox_xyxy": (bbox[0], bbox[1], bbox[2], bbox[3]),
            "detection_confidence": detection_confidence,
            "ground_contact_point_px": (contact_point[0], contact_point[1]),
            "ground_contact_source": self.ground_contact_source.strip(),
            "ground_contact_sigma_px": (contact_sigma[0], contact_sigma[1]),
            "world_point_m": (world_point[0], world_point[1]),
            "world_covariance_m2": world_covariance,
            "lane_id": lane_id,
            "auxiliary_velocity_mps": auxiliary_velocity,
            "auxiliary_velocity_covariance_m2ps2": auxiliary_covariance,
            "auxiliary_velocity_confidence": auxiliary_confidence,
        }
        for field_name, value in normalized.items():
            object.__setattr__(self, field_name, value)

    @classmethod
    def from_mapping(cls, row: Mapping[str, object]) -> MetricObservationV2:
        missing = sorted(cls.FIELD_NAMES - row.keys())
        unexpected = sorted(row.keys() - cls.FIELD_NAMES)
        if missing or unexpected:
            details = []
            if missing:
                details.append("missing: " + ", ".join(missing))
            if unexpected:
                details.append("unexpected: " + ", ".join(unexpected))
            raise ValueError("metric observation v2 field mismatch: " + "; ".join(details))
        values: dict[str, Any] = {field_name: row[field_name] for field_name in cls.FIELD_NAMES}
        return cls(**values)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
            "tracker_id": self.tracker_id,
            "component_id": self.component_id,
            "class_id": self.class_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "detection_confidence": self.detection_confidence,
            "ground_contact_point_px": list(self.ground_contact_point_px),
            "ground_contact_source": self.ground_contact_source,
            "ground_contact_sigma_px": list(self.ground_contact_sigma_px),
            "world_point_m": list(self.world_point_m),
            "world_covariance_m2": [list(row) for row in self.world_covariance_m2],
            "lane_id": self.lane_id,
            "auxiliary_velocity_mps": (
                list(self.auxiliary_velocity_mps)
                if self.auxiliary_velocity_mps is not None
                else None
            ),
            "auxiliary_velocity_covariance_m2ps2": (
                [list(row) for row in self.auxiliary_velocity_covariance_m2ps2]
                if self.auxiliary_velocity_covariance_m2ps2 is not None
                else None
            ),
            "auxiliary_velocity_confidence": self.auxiliary_velocity_confidence,
        }


class IntervalSpeedMethod(StrEnum):
    OLS = "ols"
    HUBER = "huber"
    COVARIANCE_WLS = "covariance_wls"


class IntervalSpeedExclusionReason(StrEnum):
    NO_OBSERVATIONS = "no_observations"
    DUPLICATE_FRAME = "duplicate_frame"
    DUPLICATE_TIMESTAMP = "duplicate_timestamp"
    NON_MONOTONIC_TIMESTAMPS = "non_monotonic_timestamps"
    INSUFFICIENT_SAMPLES = "insufficient_samples"
    INSUFFICIENT_SPAN = "insufficient_span"
    INSUFFICIENT_FRAME_COVERAGE = "insufficient_frame_coverage"
    FRAME_GAP_EXCEEDED = "frame_gap_exceeded"
    MIXED_LANES = "mixed_lanes"
    NON_FINITE_FIT = "non_finite_fit"


@dataclass(frozen=True)
class IntervalSpeedMethodConfig:
    method: IntervalSpeedMethod
    longitudinal_axis: tuple[float, float]
    min_samples: int = 8
    min_span_s: float = 0.4
    min_frame_coverage: float = 0.5
    max_frame_gap: int = 5
    huber_delta_m: float = 0.2
    lane_speed_scales: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.method, IntervalSpeedMethod):
            raise ValueError("method must be an IntervalSpeedMethod")
        axis = _finite_vector(self.longitudinal_axis, 2, "longitudinal_axis")
        if math.hypot(*axis) <= 0.0:
            raise ValueError("longitudinal_axis must be non-zero")
        if (
            isinstance(self.min_samples, bool)
            or not isinstance(self.min_samples, int)
            or self.min_samples < 2
        ):
            raise ValueError("min_samples must be at least 2")
        _finite_number(self.min_span_s, "min_span_s", minimum=0.0, strict_minimum=True)
        _unit_interval(self.min_frame_coverage, "min_frame_coverage")
        if (
            isinstance(self.max_frame_gap, bool)
            or not isinstance(self.max_frame_gap, int)
            or self.max_frame_gap < 0
        ):
            raise ValueError("max_frame_gap must be a non-negative integer")
        _finite_number(
            self.huber_delta_m,
            "huber_delta_m",
            minimum=0.0,
            strict_minimum=True,
        )
        normalized: list[tuple[str, float]] = []
        seen: set[str] = set()
        for lane_id, scale in self.lane_speed_scales:
            lane = str(lane_id).strip()
            if not lane:
                raise ValueError("lane speed scale lane_id must not be empty")
            if lane in seen:
                raise ValueError(f"duplicate lane speed scale: {lane}")
            seen.add(lane)
            normalized.append(
                (
                    lane,
                    _finite_number(
                        scale,
                        f"lane speed scale {lane}",
                        minimum=0.0,
                        strict_minimum=True,
                    ),
                )
            )
        if self.method is IntervalSpeedMethod.COVARIANCE_WLS:
            if tuple(axis) != (0.0, 1.0):
                raise ValueError("covariance WLS longitudinal_axis must be (0.0, 1.0)")
            if normalized:
                raise ValueError("covariance WLS lane_speed_scales must be empty")
        object.__setattr__(self, "longitudinal_axis", (axis[0], axis[1]))
        object.__setattr__(self, "lane_speed_scales", tuple(sorted(normalized)))

    def lane_speed_scale(self, lane_id: str | None) -> float:
        if lane_id is None:
            return 1.0
        return dict(self.lane_speed_scales).get(lane_id, 1.0)


@dataclass(frozen=True)
class CovarianceWLSDiagnostics:
    residual_q: float
    residual_degrees_of_freedom: int
    reduced_chi2: float | None
    effective_n: float
    max_weight_share: float
    floor_hit_rate: float
    weight_sum: float
    squared_weight_sum: float
    max_weight: float
    floor_hit_count: int


@dataclass(frozen=True)
class IntervalSpeedEstimate:
    frame_start: int
    frame_end: int
    tracker_ids: tuple[int, ...]
    component_id: int
    predicted_speed_kmh: float | None
    speed_uncertainty_kmh: float | None
    velocity_mps: tuple[float, float] | None
    sample_count: int
    span_s: float
    frame_coverage: float
    missing_frame_count: int
    maximum_frame_gap: int
    residual_rms_m: float | None
    exclusion_reason: IntervalSpeedExclusionReason | None
    active_stages: tuple[str, ...]
    covariance_wls_diagnostics: CovarianceWLSDiagnostics | None = None


def estimate_interval_speed(
    observations: Iterable[MetricObservationV2],
    *,
    frame_start: int,
    frame_end: int,
    tracker_ids: Iterable[int],
    component_id: int,
    config: IntervalSpeedMethodConfig,
) -> IntervalSpeedEstimate:
    """Estimate one GT-blind longitudinal speed over an inclusive frame interval."""
    start = _non_negative_int(frame_start, "frame_start")
    end = _non_negative_int(frame_end, "frame_end")
    if end < start:
        raise ValueError("frame_end must be greater than or equal to frame_start")
    component = _non_negative_int(component_id, "component_id")
    selected_trackers = tuple(
        sorted({_non_negative_int(value, "tracker_id") for value in tracker_ids})
    )
    if not selected_trackers:
        raise ValueError("tracker_ids must not be empty")

    samples = []
    for observation in observations:
        if not isinstance(observation, MetricObservationV2):
            raise TypeError("observations must contain MetricObservationV2 values")
        if (
            observation.component_id == component
            and observation.tracker_id in selected_trackers
            and start <= observation.frame_index <= end
        ):
            samples.append(observation)
    samples.sort(key=lambda item: (item.frame_index, item.timestamp_s, item.tracker_id))

    frame_indices = [sample.frame_index for sample in samples]
    unique_frames = sorted(set(frame_indices))
    expected_frames = end - start + 1
    sample_count = len(samples)
    coverage = len(unique_frames) / expected_frames
    missing_count = expected_frames - len(unique_frames)
    maximum_gap = _maximum_frame_gap(unique_frames, start, end)
    timestamps = [sample.timestamp_s for sample in samples]
    span_s = max(timestamps) - min(timestamps) if timestamps else 0.0

    common: dict[str, Any] = {
        "frame_start": start,
        "frame_end": end,
        "tracker_ids": selected_trackers,
        "component_id": component,
        "sample_count": sample_count,
        "span_s": span_s,
        "frame_coverage": coverage,
        "missing_frame_count": missing_count,
        "maximum_frame_gap": maximum_gap,
    }
    if not samples:
        return _excluded_estimate(common, IntervalSpeedExclusionReason.NO_OBSERVATIONS)
    if len(unique_frames) != sample_count:
        return _excluded_estimate(common, IntervalSpeedExclusionReason.DUPLICATE_FRAME)
    if len(set(timestamps)) != sample_count:
        return _excluded_estimate(common, IntervalSpeedExclusionReason.DUPLICATE_TIMESTAMP)
    if any(right <= left for left, right in zip(timestamps, timestamps[1:], strict=False)):
        return _excluded_estimate(
            common,
            IntervalSpeedExclusionReason.NON_MONOTONIC_TIMESTAMPS,
        )
    if sample_count < config.min_samples:
        return _excluded_estimate(common, IntervalSpeedExclusionReason.INSUFFICIENT_SAMPLES)
    if span_s < config.min_span_s:
        return _excluded_estimate(common, IntervalSpeedExclusionReason.INSUFFICIENT_SPAN)
    if maximum_gap > config.max_frame_gap:
        return _excluded_estimate(common, IntervalSpeedExclusionReason.FRAME_GAP_EXCEEDED)
    if coverage < config.min_frame_coverage:
        return _excluded_estimate(
            common,
            IntervalSpeedExclusionReason.INSUFFICIENT_FRAME_COVERAGE,
        )

    lane_ids = {sample.lane_id for sample in samples if sample.lane_id is not None}
    if len(lane_ids) > 1:
        return _excluded_estimate(common, IntervalSpeedExclusionReason.MIXED_LANES)
    lane_id = next(iter(lane_ids), None)

    axis_length = math.hypot(*config.longitudinal_axis)
    axis = (
        config.longitudinal_axis[0] / axis_length,
        config.longitudinal_axis[1] / axis_length,
    )
    positions = [
        sample.world_point_m[0] * axis[0] + sample.world_point_m[1] * axis[1] for sample in samples
    ]
    covariance_wls_sigma_kmh: float | None = None
    covariance_wls_diagnostics: CovarianceWLSDiagnostics | None = None
    try:
        if config.method is IntervalSpeedMethod.OLS:
            slope, intercept = _linear_fit(timestamps, positions)
        elif config.method is IntervalSpeedMethod.HUBER:
            slope, intercept = _huber_fit(
                timestamps,
                positions,
                delta=config.huber_delta_m,
            )
        elif config.method is IntervalSpeedMethod.COVARIANCE_WLS:
            (
                slope,
                intercept,
                covariance_wls_sigma_kmh,
                covariance_wls_diagnostics,
            ) = _covariance_wls_fit(samples, timestamps, positions, axis)
        else:
            raise ValueError(f"unsupported interval speed method: {config.method}")
    except (ArithmeticError, ValueError):
        return _excluded_estimate(common, IntervalSpeedExclusionReason.NON_FINITE_FIT)
    if not math.isfinite(slope) or not math.isfinite(intercept):
        return _excluded_estimate(common, IntervalSpeedExclusionReason.NON_FINITE_FIT)
    residuals = [
        position - (intercept + slope * timestamp)
        for timestamp, position in zip(timestamps, positions, strict=True)
    ]
    if not all(math.isfinite(value) for value in residuals):
        return _excluded_estimate(common, IntervalSpeedExclusionReason.NON_FINITE_FIT)
    residual_sse = sum(value * value for value in residuals)
    residual_rms = math.sqrt(residual_sse / sample_count)
    lane_scale = config.lane_speed_scale(lane_id)
    scaled_slope = slope * lane_scale
    predicted_speed_kmh = abs(scaled_slope) * 3.6
    velocity_mps = (axis[0] * scaled_slope, axis[1] * scaled_slope)
    if not all(
        math.isfinite(value) for value in (residual_rms, predicted_speed_kmh, *velocity_mps)
    ):
        return _excluded_estimate(common, IntervalSpeedExclusionReason.NON_FINITE_FIT)
    active_stages = ["longitudinal_projection", config.method.value]
    if lane_scale != 1.0:
        active_stages.append("lane_speed_scale")
    speed_uncertainty_kmh = covariance_wls_sigma_kmh
    if config.method is IntervalSpeedMethod.OLS and sample_count > 2:
        time_mean = sum(timestamps) / sample_count
        time_sum_of_squares = sum((timestamp - time_mean) ** 2 for timestamp in timestamps)
        if (
            residual_sse > 0.0
            and math.isfinite(residual_sse)
            and time_sum_of_squares > 0.0
            and math.isfinite(time_sum_of_squares)
        ):
            uncertainty = (
                math.sqrt((residual_sse / (sample_count - 2)) / time_sum_of_squares)
                * 3.6
                * abs(lane_scale)
            )
            if uncertainty > 0.0 and math.isfinite(uncertainty):
                speed_uncertainty_kmh = uncertainty
    return IntervalSpeedEstimate(
        **common,
        predicted_speed_kmh=predicted_speed_kmh,
        speed_uncertainty_kmh=speed_uncertainty_kmh,
        velocity_mps=velocity_mps,
        residual_rms_m=residual_rms,
        exclusion_reason=None,
        active_stages=tuple(active_stages),
        covariance_wls_diagnostics=covariance_wls_diagnostics,
    )


def _excluded_estimate(
    common: Mapping[str, Any],
    reason: IntervalSpeedExclusionReason,
) -> IntervalSpeedEstimate:
    return IntervalSpeedEstimate(
        **common,
        predicted_speed_kmh=None,
        speed_uncertainty_kmh=None,
        velocity_mps=None,
        residual_rms_m=None,
        exclusion_reason=reason,
        active_stages=(),
    )


_COVARIANCE_WLS_VARIANCE_FLOOR_M2 = 0.01


def _covariance_wls_fit(
    samples: list[MetricObservationV2],
    timestamps: list[float],
    positions: list[float],
    axis: tuple[float, float],
) -> tuple[float, float, float, CovarianceWLSDiagnostics]:
    raw_variances = [
        axis[0] * axis[0] * sample.world_covariance_m2[0][0]
        + 2.0 * axis[0] * axis[1] * sample.world_covariance_m2[0][1]
        + axis[1] * axis[1] * sample.world_covariance_m2[1][1]
        for sample in samples
    ]
    if not all(math.isfinite(value) and value >= 0.0 for value in raw_variances):
        raise ValueError("longitudinal covariance must be finite and non-negative")
    variances = [max(value, _COVARIANCE_WLS_VARIANCE_FLOOR_M2) for value in raw_variances]
    weights = [1.0 / value for value in variances]
    slope, intercept = _linear_fit(timestamps, positions, weights)

    total_weight = sum(weights)
    time_mean = (
        sum(weight * timestamp for weight, timestamp in zip(weights, timestamps, strict=True))
        / total_weight
    )
    time_sum_of_squares = sum(
        weight * (timestamp - time_mean) ** 2
        for weight, timestamp in zip(weights, timestamps, strict=True)
    )
    if not math.isfinite(time_sum_of_squares) or time_sum_of_squares <= 0.0:
        raise ValueError("weighted timestamps must have positive finite variance")
    speed_uncertainty_kmh = 3.6 / math.sqrt(time_sum_of_squares)

    residual_q = sum(
        (position - (intercept + slope * timestamp)) ** 2 / variance
        for timestamp, position, variance in zip(
            timestamps,
            positions,
            variances,
            strict=True,
        )
    )
    squared_weight_sum = sum(weight * weight for weight in weights)
    effective_n = total_weight * total_weight / squared_weight_sum
    max_weight = max(weights)
    max_weight_share = max_weight / total_weight
    floor_hit_count = sum(value < _COVARIANCE_WLS_VARIANCE_FLOOR_M2 for value in raw_variances)
    floor_hit_rate = floor_hit_count / len(raw_variances)
    degrees_of_freedom = len(samples) - 2
    reduced_chi2 = residual_q / degrees_of_freedom if degrees_of_freedom > 0 else None
    finite_diagnostics = (
        residual_q,
        effective_n,
        max_weight_share,
        floor_hit_rate,
        speed_uncertainty_kmh,
        total_weight,
        squared_weight_sum,
        max_weight,
    )
    if not all(math.isfinite(value) for value in finite_diagnostics):
        raise ArithmeticError("covariance WLS produced non-finite diagnostics")
    return (
        slope,
        intercept,
        speed_uncertainty_kmh,
        CovarianceWLSDiagnostics(
            residual_q=residual_q,
            residual_degrees_of_freedom=degrees_of_freedom,
            reduced_chi2=reduced_chi2,
            effective_n=effective_n,
            max_weight_share=max_weight_share,
            floor_hit_rate=floor_hit_rate,
            weight_sum=total_weight,
            squared_weight_sum=squared_weight_sum,
            max_weight=max_weight,
            floor_hit_count=floor_hit_count,
        ),
    )


def _linear_fit(
    timestamps: list[float],
    positions: list[float],
    weights: list[float] | None = None,
) -> tuple[float, float]:
    sample_weights = weights or [1.0] * len(timestamps)
    total_weight = sum(sample_weights)
    time_mean = sum(w * t for w, t in zip(sample_weights, timestamps, strict=True)) / total_weight
    position_mean = (
        sum(w * p for w, p in zip(sample_weights, positions, strict=True)) / total_weight
    )
    denominator = sum(
        weight * (timestamp - time_mean) ** 2
        for weight, timestamp in zip(sample_weights, timestamps, strict=True)
    )
    if denominator <= 0.0:
        raise ValueError("timestamps must have positive variance")
    slope = (
        sum(
            weight * (timestamp - time_mean) * (position - position_mean)
            for weight, timestamp, position in zip(
                sample_weights,
                timestamps,
                positions,
                strict=True,
            )
        )
        / denominator
    )
    return slope, position_mean - slope * time_mean


def _huber_fit(
    timestamps: list[float],
    positions: list[float],
    *,
    delta: float,
) -> tuple[float, float]:
    slope, intercept = _linear_fit(timestamps, positions)
    for _ in range(20):
        residuals = [
            position - (intercept + slope * timestamp)
            for timestamp, position in zip(timestamps, positions, strict=True)
        ]
        weights = [1.0 if abs(value) <= delta else delta / abs(value) for value in residuals]
        next_slope, next_intercept = _linear_fit(timestamps, positions, weights)
        if abs(next_slope - slope) <= 1e-12 and abs(next_intercept - intercept) <= 1e-12:
            return next_slope, next_intercept
        slope, intercept = next_slope, next_intercept
    return slope, intercept


def _maximum_frame_gap(frame_indices: list[int], frame_start: int, frame_end: int) -> int:
    if not frame_indices:
        return frame_end - frame_start + 1
    gaps = [frame_indices[0] - frame_start, frame_end - frame_indices[-1]]
    gaps.extend(
        right - left - 1 for left, right in zip(frame_indices, frame_indices[1:], strict=False)
    )
    return max(gaps)


def _non_negative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _finite_number(
    value: object,
    label: str,
    *,
    minimum: float | None = None,
    strict_minimum: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    if minimum is not None and (result < minimum or (strict_minimum and result == minimum)):
        comparator = "greater than" if strict_minimum else "at least"
        raise ValueError(f"{label} must be {comparator} {minimum}")
    return result


def _unit_interval(value: object, label: str) -> float:
    result = _finite_number(value, label)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{label} must be within [0, 1]")
    return result


def _finite_vector(
    value: object,
    length: int,
    label: str,
    *,
    minimum: float | None = None,
) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label} must contain {length} finite numbers")
    try:
        return [_finite_number(item, label, minimum=minimum) for item in value]
    except ValueError as exc:
        raise ValueError(f"{label} must contain {length} finite numbers") from exc


def _covariance_2d(
    value: object,
    label: str,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must be a 2x2 covariance matrix")
    rows = [_finite_vector(row, 2, label) for row in value]
    xx, xy = rows[0]
    yx, yy = rows[1]
    if xx < 0.0 or yy < 0.0 or not math.isclose(xy, yx, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{label} must be a symmetric positive-semidefinite matrix")
    if xx * yy - xy * yx < -1e-12:
        raise ValueError(f"{label} must be a symmetric positive-semidefinite matrix")
    return (xx, xy), (yx, yy)
