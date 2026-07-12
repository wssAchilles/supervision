from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

Point: TypeAlias = tuple[float, float]
Polygon: TypeAlias = tuple[Point, Point, Point, Point]

_LANE_IDS = (1, 2, 3)
_POLYGON_POINT_NAMES = ("pTopLeft", "pTopRight", "pBotRight", "pBotLeft")


@dataclass(frozen=True, eq=False)
class UTFPRLaneGeometry:
    lane_id: int
    lane_polygon_px: Polygon
    measure_polygon_px: Polygon
    image_to_ipm_px: NDArray[np.float64]
    image_to_ipm_metric: NDArray[np.float64]

    def __post_init__(self) -> None:
        self.image_to_ipm_px.setflags(write=False)
        self.image_to_ipm_metric.setflags(write=False)


def load_utfpr_geometry(
    lanes_path: Path,
    matrix_path: Path,
) -> tuple[UTFPRLaneGeometry, ...]:
    """Load official UTFPR Set03 lane polygons and image-to-IPM transforms."""
    try:
        root = ET.parse(lanes_path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"invalid UTFPR lanes XML: {lanes_path}") from exc
    lanes_root = root.find("lanes")
    if lanes_root is None:
        raise ValueError("UTFPR lanes XML must contain a lanes element")

    lane_polygons = _polygons(lanes_root, "lane")
    measure_polygons = _polygons(lanes_root, "measure")
    matrices = _matrices(matrix_path)
    return tuple(
        UTFPRLaneGeometry(
            lane_id=lane_id,
            lane_polygon_px=lane_polygons[lane_id],
            measure_polygon_px=measure_polygons[lane_id],
            image_to_ipm_px=image_to_ipm_px,
            image_to_ipm_metric=(np.diag([1.0 / 60.0, 1.0 / 60.0, 1.0]) @ image_to_ipm_px),
        )
        for lane_id, image_to_ipm_px in zip(_LANE_IDS, matrices, strict=True)
    )


def _polygons(parent: ET.Element, tag: str) -> dict[int, Polygon]:
    polygons: dict[int, Polygon] = {}
    for element in parent.findall(tag):
        lane_id = _lane_id(element, tag)
        if lane_id in polygons:
            raise ValueError(f"duplicate UTFPR {tag} id: {lane_id}")
        polygons[lane_id] = _polygon(element, f"{tag} {lane_id}")
    if tuple(sorted(polygons)) != _LANE_IDS:
        raise ValueError(f"UTFPR {tag} ids must be exactly 1, 2, and 3")
    return polygons


def _lane_id(element: ET.Element, tag: str) -> int:
    value = element.get("id")
    if value is None:
        raise ValueError(f"UTFPR {tag} is missing id")
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"UTFPR {tag} id must be an integer") from exc


def _polygon(element: ET.Element, field: str) -> Polygon:
    points: list[Point] = []
    for name in _POLYGON_POINT_NAMES:
        matches = element.findall(name)
        if len(matches) != 1:
            raise ValueError(f"UTFPR {field} must contain exactly one {name}")
        points.append(_point(matches[0], f"{field} {name}"))
    polygon: Polygon = (
        points[0],
        points[1],
        points[2],
        points[3],
    )
    if len(set(polygon)) != len(polygon):
        raise ValueError(f"UTFPR {field} must not contain duplicate coordinates")
    area_twice = sum(
        point[0] * next_point[1] - next_point[0] * point[1]
        for point, next_point in zip(polygon, polygon[1:] + polygon[:1], strict=True)
    )
    if area_twice == 0.0:
        raise ValueError(f"UTFPR {field} must have non-zero area")
    return polygon


def _point(element: ET.Element, field: str) -> Point:
    return (
        _finite_float(element.get("x"), f"{field} x"),
        _finite_float(element.get("y"), f"{field} y"),
    )


def _finite_float(value: str | None, field: str) -> float:
    if value is None:
        raise ValueError(f"{field} is missing")
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _matrices(path: Path) -> tuple[NDArray[np.float64], ...]:
    blocks: list[list[list[str]]] = []
    rows: list[list[str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(line.split())
        elif rows:
            blocks.append(rows)
            rows = []
    if rows:
        blocks.append(rows)
    if len(blocks) != len(_LANE_IDS):
        raise ValueError("UTFPR matrix file must contain exactly three matrices")

    matrices: list[NDArray[np.float64]] = []
    for lane_id, block in zip(_LANE_IDS, blocks, strict=True):
        if len(block) != 3 or any(len(row) != 3 for row in block):
            raise ValueError(f"UTFPR lane {lane_id} matrix must be 3x3")
        try:
            matrix = np.asarray(
                [[float(value) for value in row] for row in block],
                dtype=np.float64,
            )
        except ValueError as exc:
            raise ValueError(f"UTFPR lane {lane_id} matrix must be numeric") from exc
        if not np.isfinite(matrix).all():
            raise ValueError(f"UTFPR lane {lane_id} matrix must be finite")
        if np.linalg.matrix_rank(matrix) < 3:
            raise ValueError(f"UTFPR lane {lane_id} matrix must have full rank")
        matrices.append(matrix)
    return tuple(matrices)
