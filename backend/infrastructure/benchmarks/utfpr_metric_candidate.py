from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import yaml

from infrastructure.benchmarks.utfpr_geometry import Point, UTFPRLaneGeometry

_FIELDS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "set_id",
        "pixels_per_meter",
        "expected_decoded_frames",
        "lane_speed_corrections",
        "calibration_source",
        "calibration_trusted",
        "metric_speed_admitted",
        "calibration_quality",
    }
)
_LANE_IDS = (1, 2, 3)
METRIC_CANDIDATE_SCHEMA_VERSION = 2
METRIC_CANDIDATE_CALIBRATION_SOURCE = (
    "utfpr_official_ipm_60px_per_m_lane_speed_candidate_v2"
)
METRIC_CANDIDATE_SPEED_CORRECTION_APPLICATION = "isotropic_world_scale"
METRIC_CANDIDATE_LANE_SPEED_CORRECTIONS = MappingProxyType(
    {1: 0.972, 2: 0.933, 3: 0.901}
)
METRIC_CANDIDATE_OFFICIAL_SPEED_REFERENCE = MappingProxyType(
    {
        "repository": "https://github.com/dluvizon/vehicle-dsm",
        "commit": "7f1ac866d06c6b51dc55c16546d25f0e00c7b037",
        "path": "gst-plugin/src/speed/speed.cpp",
        "function": "metric_calc_velocity_ipm",
        "source_lines": "14-20,136-150",
    }
)


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise ValueError("YAML mapping keys must be hashable") from exc
        if duplicate:
            raise ValueError(f"duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class UTFPRMetricCandidateParameters:
    source_sha256: str
    expected_decoded_frames: int
    lane_speed_corrections: Mapping[int, float]
    calibration_source: str
    calibration_trusted: bool
    metric_speed_admitted: bool
    calibration_quality: float

    def __post_init__(self) -> None:
        _require_sha256(self.source_sha256, "source_sha256")
        if (
            type(self.expected_decoded_frames) is not int
            or self.expected_decoded_frames != 24301
        ):
            raise ValueError("expected_decoded_frames must be integer 24301")
        corrections = _lane_corrections(self.lane_speed_corrections)
        _require_frozen_lane_corrections(corrections)
        object.__setattr__(self, "lane_speed_corrections", corrections)
        if (
            self.calibration_source != METRIC_CANDIDATE_CALIBRATION_SOURCE
        ):
            raise ValueError("unexpected metric candidate calibration_source")
        if self.calibration_trusted is not False:
            raise ValueError("metric candidate calibration_trusted must be false")
        if self.metric_speed_admitted is not False:
            raise ValueError("metric candidate metric_speed_admitted must be false")
        if (
            isinstance(self.calibration_quality, bool)
            or not isinstance(self.calibration_quality, (int, float))
            or self.calibration_quality != 0.0
        ):
            raise ValueError("metric candidate calibration_quality must be 0.0")


def metric_candidate_v2_metadata(
    parameters: UTFPRMetricCandidateParameters,
) -> dict[str, object]:
    return {
        "candidate_schema_version": METRIC_CANDIDATE_SCHEMA_VERSION,
        "calibration_source": parameters.calibration_source,
        "calibration_mode": parameters.calibration_source,
        "pilot_only": False,
        "calibration_trusted": parameters.calibration_trusted,
        "metric_speed_admitted": parameters.metric_speed_admitted,
        "metric_units": "meters_candidate_untrusted",
        "candidate_only": True,
        "lane_speed_corrections": {
            str(key): value for key, value in parameters.lane_speed_corrections.items()
        },
        "speed_correction_application": METRIC_CANDIDATE_SPEED_CORRECTION_APPLICATION,
        "official_speed_reference": dict(METRIC_CANDIDATE_OFFICIAL_SPEED_REFERENCE),
    }


def metric_candidate_calibration_config_payload(
    parameters: UTFPRMetricCandidateParameters,
    *,
    utfpr_config_sha256: str,
    asset_manifest_sha256: str,
    lanes_sha256: str,
    matrix_sha256: str,
) -> dict[str, object]:
    return {
        "utfpr_config_sha256": utfpr_config_sha256,
        "asset_manifest_sha256": asset_manifest_sha256,
        "candidate_parameters_sha256": parameters.source_sha256,
        "lanes_sha256": lanes_sha256,
        "matrix_sha256": matrix_sha256,
        **metric_candidate_v2_metadata(parameters),
    }


@dataclass(frozen=True)
class MetricCandidateProjection:
    observations: tuple[dict[str, object], ...]
    total_count: int
    projected_count: int
    outside_lane_count: int
    ambiguous_lane_count: int


def load_utfpr_metric_candidate_parameters(
    path: Path,
) -> UTFPRMetricCandidateParameters:
    source = path.read_bytes()
    payload = yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader)
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError("metric candidate config must be a YAML object")
    if set(payload) != _FIELDS:
        raise ValueError("metric candidate config fields differ from schema")
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != METRIC_CANDIDATE_SCHEMA_VERSION
    ):
        raise ValueError("metric candidate schema_version must be integer 2")
    if payload["dataset_id"] != "utfpr" or payload["set_id"] != "Set03":
        raise ValueError("metric candidate config must target UTFPR Set03")
    if type(payload["pixels_per_meter"]) is not int or payload["pixels_per_meter"] != 60:
        raise ValueError("metric candidate pixels_per_meter must be integer 60")
    expected_decoded_frames = payload["expected_decoded_frames"]
    if type(expected_decoded_frames) is not int or expected_decoded_frames != 24301:
        raise ValueError("expected_decoded_frames must be integer 24301")
    corrections = _lane_corrections(payload["lane_speed_corrections"])
    _require_frozen_lane_corrections(corrections)
    calibration_source = payload["calibration_source"]
    if calibration_source != METRIC_CANDIDATE_CALIBRATION_SOURCE:
        raise ValueError("unexpected metric candidate calibration_source")
    if payload["calibration_trusted"] is not False:
        raise ValueError("metric candidate calibration_trusted must be false")
    if payload["metric_speed_admitted"] is not False:
        raise ValueError("metric candidate metric_speed_admitted must be false")
    quality = payload["calibration_quality"]
    if isinstance(quality, bool) or not isinstance(quality, (int, float)) or quality != 0.0:
        raise ValueError("metric candidate calibration_quality must be 0.0")
    return UTFPRMetricCandidateParameters(
        source_sha256=hashlib.sha256(source).hexdigest(),
        expected_decoded_frames=expected_decoded_frames,
        lane_speed_corrections=corrections,
        calibration_source=calibration_source,
        calibration_trusted=False,
        metric_speed_admitted=False,
        calibration_quality=0.0,
    )


def project_metric_candidate_observations(
    observations: Iterable[Mapping[str, object]],
    lanes: Iterable[UTFPRLaneGeometry],
    parameters: UTFPRMetricCandidateParameters,
) -> MetricCandidateProjection:
    lane_rows = tuple(lanes)
    if tuple(lane.lane_id for lane in lane_rows) != _LANE_IDS:
        raise ValueError("metric candidate geometry must contain lanes 1, 2, and 3 in order")
    projected: list[dict[str, object]] = []
    total_count = 0
    outside_lane_count = 0
    ambiguous_lane_count = 0
    for observation in observations:
        total_count += 1
        point = _ground_contact_point(observation.get("ground_contact_point"))
        matches = [lane for lane in lane_rows if _point_in_polygon(point, lane.lane_polygon_px)]
        if not matches:
            outside_lane_count += 1
            continue
        if len(matches) != 1:
            ambiguous_lane_count += 1
            continue
        lane = matches[0]
        world_x, world_y = _project_point(lane, point)
        speed_correction = parameters.lane_speed_corrections[lane.lane_id]
        row = dict(observation)
        row["world_point"] = [
            world_x * speed_correction,
            world_y * speed_correction,
        ]
        row["calibration_quality"] = parameters.calibration_quality
        projected.append(row)
    return MetricCandidateProjection(
        observations=tuple(projected),
        total_count=total_count,
        projected_count=len(projected),
        outside_lane_count=outside_lane_count,
        ambiguous_lane_count=ambiguous_lane_count,
    )


def _lane_corrections(value: object) -> Mapping[int, float]:
    if (
        not isinstance(value, Mapping)
        or any(type(key) is not int for key in value)
        or set(value) != set(_LANE_IDS)
    ):
        raise ValueError("lane corrections must contain integer lanes 1, 2, and 3")
    corrections: dict[int, float] = {}
    for lane_id in _LANE_IDS:
        correction = value[lane_id]
        if (
            isinstance(correction, bool)
            or not isinstance(correction, (int, float))
            or not math.isfinite(correction)
            or correction <= 0.0
        ):
            raise ValueError(f"lane {lane_id} correction must be positive and finite")
        if correction > 1.0:
            raise ValueError(f"lane {lane_id} correction must be at most 1.0")
        corrections[lane_id] = float(correction)
    return MappingProxyType(corrections)


def _require_frozen_lane_corrections(corrections: Mapping[int, float]) -> None:
    if dict(corrections) != dict(METRIC_CANDIDATE_LANE_SPEED_CORRECTIONS):
        raise ValueError("lane corrections must match the frozen schema v2 values")


def _require_sha256(value: object, field_name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field_name} must be a lowercase SHA256 digest")


def _ground_contact_point(value: object) -> Point:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("ground_contact_point must contain x and y")
    x, y = value
    if (
        isinstance(x, bool)
        or isinstance(y, bool)
        or not isinstance(x, (int, float))
        or not isinstance(y, (int, float))
        or not math.isfinite(x)
        or not math.isfinite(y)
    ):
        raise ValueError("ground_contact_point must contain finite numbers")
    return (float(x), float(y))


def _project_point(lane: UTFPRLaneGeometry, point: Point) -> Point:
    projected = lane.image_to_ipm_metric @ np.asarray([point[0], point[1], 1.0])
    denominator = float(projected[2])
    if not math.isfinite(denominator) or abs(denominator) < 1e-12:
        raise ValueError(f"UTFPR lane {lane.lane_id} projection denominator is invalid")
    world = (float(projected[0] / denominator), float(projected[1] / denominator))
    if not all(math.isfinite(value) for value in world):
        raise ValueError(f"UTFPR lane {lane.lane_id} projection is non-finite")
    return world


def _point_in_polygon(point: Point, polygon: tuple[Point, ...]) -> bool:
    if any(_point_on_segment(point, start, end) for start, end in _edges(polygon)):
        return True
    x, y = point
    inside = False
    for start, end in _edges(polygon):
        if (start[1] > y) == (end[1] > y):
            continue
        crossing_x = (end[0] - start[0]) * (y - start[1]) / (end[1] - start[1]) + start[0]
        if x < crossing_x:
            inside = not inside
    return inside


def _point_on_segment(point: Point, start: Point, end: Point) -> bool:
    cross = (point[0] - start[0]) * (end[1] - start[1]) - (point[1] - start[1]) * (
        end[0] - start[0]
    )
    if abs(cross) > 1e-9:
        return False
    return (
        min(start[0], end[0]) - 1e-9 <= point[0] <= max(start[0], end[0]) + 1e-9
        and min(start[1], end[1]) - 1e-9 <= point[1] <= max(start[1], end[1]) + 1e-9
    )


def _edges(polygon: tuple[Point, ...]) -> Iterable[tuple[Point, Point]]:
    return zip(polygon, polygon[1:] + polygon[:1], strict=True)
