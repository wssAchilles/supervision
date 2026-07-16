from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from infrastructure.benchmarks.utfpr_geometry import UTFPRLaneGeometry, load_utfpr_geometry


def test_load_utfpr_geometry_reorders_polygons_and_scales_lane_matrices(
    tmp_path: Path,
) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)

    lanes = load_utfpr_geometry(lanes_path, matrix_path)

    assert tuple(lane.lane_id for lane in lanes) == (1, 2, 3)
    assert lanes[0].lane_polygon_px == (
        (-5.0, 10.0),
        (20.0, 11.0),
        (50.0, 1900.0),
        (-100.0, 2000.0),
    )
    assert lanes[0].measure_polygon_px == (
        (1000.0, 1000.0),
        (1100.0, 1000.0),
        (1100.0, 1100.0),
        (1000.0, 1100.0),
    )
    expected_matrices = (
        np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        ),
        np.array(
            [[2.0, 0.0, 12.0], [0.0, 3.0, 18.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        ),
        np.array(
            [[0.5, 0.0, 4.0], [0.0, 0.25, 8.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        ),
    )
    for lane, expected in zip(lanes, expected_matrices, strict=True):
        np.testing.assert_array_equal(lane.image_to_ipm_px, expected)
        np.testing.assert_allclose(
            lane.image_to_ipm_metric,
            np.diag([1.0 / 60.0, 1.0 / 60.0, 1.0]) @ expected,
        )


def test_load_utfpr_geometry_returns_read_only_matrices(tmp_path: Path) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)

    lane = load_utfpr_geometry(lanes_path, matrix_path)[0]

    for matrix in (lane.image_to_ipm_px, lane.image_to_ipm_metric):
        assert not matrix.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            matrix[0, 0] = matrix[0, 0]


def test_utfpr_lane_geometry_equality_does_not_compare_ndarrays(tmp_path: Path) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)

    lane = load_utfpr_geometry(lanes_path, matrix_path)[0]
    duplicate = UTFPRLaneGeometry(
        lane_id=lane.lane_id,
        lane_polygon_px=lane.lane_polygon_px,
        measure_polygon_px=lane.measure_polygon_px,
        image_to_ipm_px=lane.image_to_ipm_px.copy(),
        image_to_ipm_metric=lane.image_to_ipm_metric.copy(),
    )

    assert lane == lane
    assert lane != duplicate


@pytest.mark.parametrize(
    ("tag", "duplicate"),
    [("lane", False), ("lane", True), ("measure", False), ("measure", True)],
)
def test_load_utfpr_geometry_rejects_missing_or_duplicate_lane_records(
    tmp_path: Path,
    tag: str,
    duplicate: bool,
) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)
    root = ET.parse(lanes_path).getroot()
    lanes = _required_element(root, "lanes")
    records = lanes.findall(tag)
    if duplicate:
        lanes.append(copy.deepcopy(records[0]))
    else:
        lanes.remove(records[-1])
    ET.ElementTree(root).write(lanes_path, encoding="unicode")

    with pytest.raises(ValueError, match=tag):
        load_utfpr_geometry(lanes_path, matrix_path)


def test_load_utfpr_geometry_rejects_missing_polygon_point(tmp_path: Path) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)
    root = ET.parse(lanes_path).getroot()
    lane = _required_element(root, "./lanes/lane[@id='2']")
    lane.remove(_required_element(lane, "pBotLeft"))
    ET.ElementTree(root).write(lanes_path, encoding="unicode")

    with pytest.raises(ValueError, match="pBotLeft"):
        load_utfpr_geometry(lanes_path, matrix_path)


@pytest.mark.parametrize("tag", ["lane", "measure"])
@pytest.mark.parametrize("name", ["pTopLeft", "pTopRight", "pBotLeft", "pBotRight"])
def test_load_utfpr_geometry_rejects_duplicate_polygon_point(
    tmp_path: Path,
    tag: str,
    name: str,
) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)
    root = ET.parse(lanes_path).getroot()
    polygon = _required_element(root, f"./lanes/{tag}[@id='2']")
    polygon.append(copy.deepcopy(_required_element(polygon, name)))
    ET.ElementTree(root).write(lanes_path, encoding="unicode")

    with pytest.raises(ValueError, match=name):
        load_utfpr_geometry(lanes_path, matrix_path)


@pytest.mark.parametrize("tag", ["lane", "measure"])
def test_load_utfpr_geometry_rejects_duplicate_polygon_coordinates(
    tmp_path: Path,
    tag: str,
) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)
    root = ET.parse(lanes_path).getroot()
    polygon = _required_element(root, f"./lanes/{tag}[@id='2']")
    top_left = _required_element(polygon, "pTopLeft")
    top_right = _required_element(polygon, "pTopRight")
    top_right.set("x", top_left.get("x", ""))
    top_right.set("y", top_left.get("y", ""))
    ET.ElementTree(root).write(lanes_path, encoding="unicode")

    with pytest.raises(ValueError, match="duplicate coordinates"):
        load_utfpr_geometry(lanes_path, matrix_path)


@pytest.mark.parametrize("tag", ["lane", "measure"])
def test_load_utfpr_geometry_rejects_zero_area_polygon(
    tmp_path: Path,
    tag: str,
) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)
    root = ET.parse(lanes_path).getroot()
    polygon = _required_element(root, f"./lanes/{tag}[@id='2']")
    for index, name in enumerate(("pTopLeft", "pTopRight", "pBotRight", "pBotLeft")):
        point = _required_element(polygon, name)
        point.set("x", str(index))
        point.set("y", str(index))
    ET.ElementTree(root).write(lanes_path, encoding="unicode")

    with pytest.raises(ValueError, match="non-zero area"):
        load_utfpr_geometry(lanes_path, matrix_path)


def test_load_utfpr_geometry_rejects_non_finite_polygon_coordinate(tmp_path: Path) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)
    root = ET.parse(lanes_path).getroot()
    point = _required_element(root, "./lanes/measure[@id='3']/pTopRight")
    point.set("x", "nan")
    ET.ElementTree(root).write(lanes_path, encoding="unicode")

    with pytest.raises(ValueError, match="finite"):
        load_utfpr_geometry(lanes_path, matrix_path)


def test_load_utfpr_geometry_rejects_non_finite_matrix_entry(tmp_path: Path) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)
    blocks = _matrix_blocks()
    blocks[1] = "nan 0 12\n0 3 18\n0 0 1"
    matrix_path.write_text("\n\n".join(blocks), encoding="utf-8")

    with pytest.raises(ValueError, match="finite"):
        load_utfpr_geometry(lanes_path, matrix_path)


def test_load_utfpr_geometry_rejects_rank_deficient_matrix(tmp_path: Path) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)
    blocks = _matrix_blocks()
    blocks[1] = "1 0 0\n2 0 0\n0 0 1"
    matrix_path.write_text("\n\n".join(blocks), encoding="utf-8")

    with pytest.raises(ValueError, match="full rank"):
        load_utfpr_geometry(lanes_path, matrix_path)


@pytest.mark.parametrize("extra", [False, True], ids=["missing", "extra"])
def test_load_utfpr_geometry_rejects_invalid_matrix_count(
    tmp_path: Path,
    extra: bool,
) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)
    blocks = _matrix_blocks()
    if extra:
        blocks.append(blocks[-1])
    else:
        blocks.pop()
    matrix_path.write_text("\n\n".join(blocks), encoding="utf-8")

    with pytest.raises(ValueError, match="three"):
        load_utfpr_geometry(lanes_path, matrix_path)


@pytest.mark.parametrize(
    "invalid_block",
    [
        "1 0 0\n0 1 0",
        "1 0 0\n0 1 0\n0 0 1\n0 0 0",
        "1 0\n0 1\n0 0",
        "1 0 0 0\n0 1 0 0\n0 0 1 0",
    ],
    ids=["missing-row", "extra-row", "missing-column", "extra-column"],
)
def test_load_utfpr_geometry_rejects_invalid_matrix_shape(
    tmp_path: Path,
    invalid_block: str,
) -> None:
    lanes_path, matrix_path = _write_geometry_fixture(tmp_path)
    blocks = _matrix_blocks()
    blocks[0] = invalid_block
    matrix_path.write_text("\n\n".join(blocks), encoding="utf-8")

    with pytest.raises(ValueError, match="3x3"):
        load_utfpr_geometry(lanes_path, matrix_path)


def _write_geometry_fixture(tmp_path: Path) -> tuple[Path, Path]:
    lanes_path = tmp_path / "lanes.xml"
    lanes_path.write_text(
        """<?xml version="1.0"?>
<RegionOfInterest>
  <lanes>
    <lane id="1">
      <pTopLeft x="-5" y="10"/><pTopRight x="20" y="11"/>
      <pBotLeft x="-100" y="2000"/><pBotRight x="50" y="1900"/>
    </lane>
    <measure id="1">
      <pTopLeft x="1000" y="1000"/><pTopRight x="1100" y="1000"/>
      <pBotLeft x="1000" y="1100"/><pBotRight x="1100" y="1100"/>
    </measure>
    <lane id="2">
      <pTopLeft x="20" y="11"/><pTopRight x="40" y="12"/>
      <pBotLeft x="50" y="1900"/><pBotRight x="80" y="1800"/>
    </lane>
    <measure id="2">
      <pTopLeft x="21" y="20"/><pTopRight x="39" y="20"/>
      <pBotLeft x="25" y="100"/><pBotRight x="42" y="100"/>
    </measure>
    <lane id="3">
      <pTopLeft x="40" y="12"/><pTopRight x="60" y="13"/>
      <pBotLeft x="80" y="1800"/><pBotRight x="120" y="1700"/>
    </lane>
    <measure id="3">
      <pTopLeft x="41" y="20"/><pTopRight x="59" y="20"/>
      <pBotLeft x="42" y="100"/><pBotRight x="65" y="100"/>
    </measure>
  </lanes>
  <nLanes total="3"/>
</RegionOfInterest>
""",
        encoding="utf-8",
    )
    matrix_path = tmp_path / "matrix.txt"
    matrix_path.write_text("\n\n".join(_matrix_blocks()), encoding="utf-8")
    return lanes_path, matrix_path


def _matrix_blocks() -> list[str]:
    return [
        "1 0 0\n0 1 0\n0 0 1",
        "2 0 12\n0 3 18\n0 0 1",
        "0.5 0 4\n0 0.25 8\n0 0 1",
    ]


def _required_element(parent: ET.Element, path: str) -> ET.Element:
    element = parent.find(path)
    assert element is not None
    return element
