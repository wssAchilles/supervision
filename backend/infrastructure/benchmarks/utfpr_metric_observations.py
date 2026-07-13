from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from domain.speed.interval_estimation import MetricObservationV2
from numpy.typing import NDArray

from infrastructure.benchmarks.utfpr_geometry import Point, UTFPRLaneGeometry
from infrastructure.benchmarks.utfpr_metric_candidate import (
    _point_in_polygon,
    _project_point,
)

_V1_OBSERVATION_FIELDS = frozenset(
    {
        "frame_index",
        "timestamp_s",
        "tracker_id",
        "class_id",
        "class_name",
        "bbox",
        "detection_confidence",
        "ground_contact_point",
        "world_point",
        "calibration_quality",
    }
)


class ContactPointMode(StrEnum):
    CACHED = "cached"
    BBOX_INSET = "bbox_inset"


@dataclass(frozen=True)
class MetricObservationProjectionConfig:
    contact_point_mode: ContactPointMode = ContactPointMode.CACHED
    vertical_inset_ratio: float = 0.04
    base_sigma_ratio: float = 0.025
    minimum_sigma_px: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.contact_point_mode, ContactPointMode):
            raise ValueError("contact_point_mode must be a ContactPointMode")
        _finite_in_range(
            self.vertical_inset_ratio,
            "vertical_inset_ratio",
            minimum=0.0,
            maximum=0.5,
        )
        _finite_in_range(
            self.base_sigma_ratio,
            "base_sigma_ratio",
            minimum=0.0,
            maximum=0.5,
            strict_minimum=True,
        )
        _finite_in_range(
            self.minimum_sigma_px,
            "minimum_sigma_px",
            minimum=0.0,
            maximum=100.0,
            strict_minimum=True,
        )


@dataclass(frozen=True)
class MetricObservationProjection:
    observations: tuple[MetricObservationV2, ...]
    total_count: int
    projected_count: int
    outside_lane_count: int
    ambiguous_lane_count: int


def project_utfpr_metric_observations_v2(
    observations: Iterable[Mapping[str, object]],
    lanes: Iterable[UTFPRLaneGeometry],
    config: MetricObservationProjectionConfig,
) -> MetricObservationProjection:
    """Project strict V1 rows unscaled, with a bbox-sized heuristic covariance prior."""
    lane_rows = tuple(lanes)
    lane_ids = [lane.lane_id for lane in lane_rows]
    if not lane_rows or len(set(lane_ids)) != len(lane_ids):
        raise ValueError("UTFPR metric projection requires unique lane geometry")

    projected: list[MetricObservationV2] = []
    total_count = 0
    outside_lane_count = 0
    ambiguous_lane_count = 0
    for row in observations:
        total_count += 1
        bbox = _validate_v1_observation(row)
        contact_point, contact_source = _contact_point(row, bbox, config)
        matches = [
            lane for lane in lane_rows if _point_in_polygon(contact_point, lane.lane_polygon_px)
        ]
        if not matches:
            outside_lane_count += 1
            continue
        if len(matches) != 1:
            ambiguous_lane_count += 1
            continue
        lane = matches[0]
        sigma_x, sigma_y = _contact_sigma(bbox, config)
        world_point = _project_point(lane, contact_point)
        world_covariance = _project_covariance(
            lane.image_to_ipm_metric,
            contact_point,
            sigma_x,
            sigma_y,
        )
        projected.append(
            MetricObservationV2(
                schema_version=2,
                frame_index=row["frame_index"],
                timestamp_s=row["timestamp_s"],
                tracker_id=row["tracker_id"],
                component_id=row["tracker_id"],
                class_id=row["class_id"],
                bbox_xyxy=bbox,
                detection_confidence=row["detection_confidence"],
                ground_contact_point_px=contact_point,
                ground_contact_source=contact_source,
                ground_contact_sigma_px=(sigma_x, sigma_y),
                world_point_m=world_point,
                world_covariance_m2=world_covariance,
                lane_id=str(lane.lane_id),
                auxiliary_velocity_mps=None,
                auxiliary_velocity_covariance_m2ps2=None,
                auxiliary_velocity_confidence=None,
            )
        )
    return MetricObservationProjection(
        observations=tuple(projected),
        total_count=total_count,
        projected_count=len(projected),
        outside_lane_count=outside_lane_count,
        ambiguous_lane_count=ambiguous_lane_count,
    )


def _validate_v1_observation(
    row: Mapping[str, object],
) -> tuple[float, float, float, float]:
    if set(row) != _V1_OBSERVATION_FIELDS:
        raise ValueError("v1 observation fields differ from schema")
    for field_name in ("frame_index", "tracker_id", "class_id"):
        value = row[field_name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{field_name} must be a non-negative integer")
    _finite_in_range(
        row["timestamp_s"],
        "timestamp_s",
        minimum=0.0,
        maximum=math.inf,
    )
    class_name = row["class_name"]
    if not isinstance(class_name, str) or not class_name.strip():
        raise ValueError("class_name must be a non-empty string")
    bbox_values = _finite_vector(row["bbox"], 4, "bbox")
    bbox = (bbox_values[0], bbox_values[1], bbox_values[2], bbox_values[3])
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError("bbox must have positive area")
    _finite_vector(row["ground_contact_point"], 2, "ground_contact_point")
    _finite_vector(row["world_point"], 2, "world_point")
    for field_name in ("detection_confidence", "calibration_quality"):
        _finite_in_range(
            row[field_name],
            field_name,
            minimum=0.0,
            maximum=1.0,
        )
    return bbox


def _contact_point(
    row: Mapping[str, object],
    bbox: tuple[float, float, float, float],
    config: MetricObservationProjectionConfig,
) -> tuple[Point, str]:
    if config.contact_point_mode is ContactPointMode.CACHED:
        point = _finite_vector(row["ground_contact_point"], 2, "ground_contact_point")
        return (point[0], point[1]), "cached_temporal_ground_contact_v1"
    height = bbox[3] - bbox[1]
    return (
        ((bbox[0] + bbox[2]) / 2.0, bbox[3] - height * config.vertical_inset_ratio),
        ContactPointMode.BBOX_INSET.value,
    )


def _contact_sigma(
    bbox: tuple[float, float, float, float],
    config: MetricObservationProjectionConfig,
) -> tuple[float, float]:
    size = max(bbox[2] - bbox[0], bbox[3] - bbox[1], 1.0)
    sigma_y = max(config.minimum_sigma_px, size * config.base_sigma_ratio)
    return sigma_y * 0.75, sigma_y


def _project_covariance(
    transform: NDArray[np.float64],
    point: Point,
    sigma_x: float,
    sigma_y: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    x, y = point
    numerator_x = transform[0, 0] * x + transform[0, 1] * y + transform[0, 2]
    numerator_y = transform[1, 0] * x + transform[1, 1] * y + transform[1, 2]
    denominator = transform[2, 0] * x + transform[2, 1] * y + transform[2, 2]
    if not math.isfinite(float(denominator)) or abs(float(denominator)) < 1e-12:
        raise ValueError("UTFPR covariance projection denominator is invalid")
    denominator_squared = denominator * denominator
    jacobian = np.asarray(
        [
            [
                (transform[0, 0] * denominator - numerator_x * transform[2, 0])
                / denominator_squared,
                (transform[0, 1] * denominator - numerator_x * transform[2, 1])
                / denominator_squared,
            ],
            [
                (transform[1, 0] * denominator - numerator_y * transform[2, 0])
                / denominator_squared,
                (transform[1, 1] * denominator - numerator_y * transform[2, 1])
                / denominator_squared,
            ],
        ],
        dtype=np.float64,
    )
    pixel_covariance = np.diag([sigma_x**2, sigma_y**2])
    covariance = jacobian @ pixel_covariance @ jacobian.T
    covariance = (covariance + covariance.T) * 0.5
    if covariance.shape != (2, 2) or not np.all(np.isfinite(covariance)):
        raise ValueError("UTFPR world covariance is invalid")
    return (
        (float(covariance[0, 0]), float(covariance[0, 1])),
        (float(covariance[1, 0]), float(covariance[1, 1])),
    )


def _finite_vector(
    value: object,
    length: int,
    label: str,
) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must contain {length} finite numbers")
    converted: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{label} must contain {length} finite numbers")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{label} must contain {length} finite numbers")
        converted.append(number)
    return tuple(converted)


def _finite_in_range(
    value: object,
    label: str,
    *,
    minimum: float,
    maximum: float,
    strict_minimum: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    minimum_invalid = number <= minimum if strict_minimum else number < minimum
    if not math.isfinite(number) or minimum_invalid or number > maximum:
        raise ValueError(f"{label} is outside the allowed range")
    return number
