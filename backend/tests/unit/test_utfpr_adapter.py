from __future__ import annotations

from pathlib import Path

import pytest
from infrastructure.benchmarks.utfpr import UTFPRSpeedAdapter

FIXTURE = Path(__file__).parents[1] / "fixtures" / "benchmarks" / "utfpr" / "set01_minimal.xml"


def test_load_ground_truth_maps_official_radar_events() -> None:
    events = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
        fps=30.15,
    )

    assert [event.measurement_id for event in events] == [
        "Set01:set01.mp4:000003",
        "Set01:set01.mp4:000001",
    ]
    assert len(events) == 2
    event = events[1]
    assert event.dataset_id == "utfpr"
    assert event.camera_id == "utfpr_set01"
    assert event.measurement_line == "radar_window"
    assert event.frame_index == 71
    assert event.timestamp_s == pytest.approx(71 / 30.15)
    assert event.frame_start == 71
    assert event.frame_end == 111
    assert event.anchor_bbox_xyxy == (1632.0, 930.0, 1738.0, 965.0)
    assert event.lane_id == "3"
    assert event.gt_speed_kmh == 56.65
    assert event.source == "utfpr_official_radar"
    assert event.eligible_group == "Set01"


def test_load_ground_truth_skips_noneligible_vehicles() -> None:
    events = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
        fps=30.15,
    )

    assert all(event.frame_index != 80 for event in events)


def test_load_ground_truth_maps_motorcycle_class() -> None:
    events = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
        fps=30.15,
    )

    assert events[0].class_name == "motorcycle"


def test_load_ground_truth_is_deterministic() -> None:
    adapter = UTFPRSpeedAdapter()

    first = adapter.load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
        fps=30.15,
    )
    second = adapter.load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
        fps=30.15,
    )

    assert first == second
    assert len({event.measurement_id for event in first}) == len(first)


@pytest.mark.parametrize(
    "radar_xml, error",
    [
        ("", "radar element"),
        ('<radar frame_start="71" frame_end="111" speed="NaN" />', "speed"),
        ('<radar frame_start="bad" frame_end="111" speed="56.65" />', "frame_start"),
        ('<radar frame_start="112" frame_end="111" speed="56.65" />', "frame_end"),
    ],
)
def test_load_ground_truth_rejects_invalid_eligible_radar(
    tmp_path: Path,
    radar_xml: str,
    error: str,
) -> None:
    xml = _write_xml(tmp_path, _vehicle_xml(radar_xml=radar_xml))

    with pytest.raises(ValueError, match=error):
        UTFPRSpeedAdapter().load_ground_truth(
            xml,
            set_id="Set01",
            clip="set01.mp4",
            fps=30.15,
        )


def test_load_ground_truth_rejects_missing_eligible_region(tmp_path: Path) -> None:
    xml = _write_xml(
        tmp_path,
        _vehicle_xml(
            region_xml="",
            radar_xml='<radar frame_start="71" frame_end="111" speed="56.65" />',
        ),
    )

    with pytest.raises(ValueError, match="region element"):
        UTFPRSpeedAdapter().load_ground_truth(
            xml,
            set_id="Set01",
            clip="set01.mp4",
            fps=30.15,
        )


@pytest.mark.parametrize(
    "payload, error",
    [
        ("<WrongRoot><gtruth /></WrongRoot>", "GroundTruthRoot"),
        ("<GroundTruthRoot />", "gtruth"),
        (
            """<GroundTruthRoot><gtruth>
            <vehicle iframe="71" lane="3" moto="False" plate="yes"
                     radar="True" sema="False" />
            </gtruth></GroundTruthRoot>""",
            "plate",
        ),
    ],
)
def test_load_ground_truth_rejects_invalid_xml_structure(
    tmp_path: Path,
    payload: str,
    error: str,
) -> None:
    xml = _write_xml(tmp_path, payload)

    with pytest.raises(ValueError, match=error):
        UTFPRSpeedAdapter().load_ground_truth(
            xml,
            set_id="Set01",
            clip="set01.mp4",
            fps=30.15,
        )


def _vehicle_xml(
    *,
    region_xml: str = '<region x="1632" y="930" w="106" h="35" />',
    radar_xml: str,
) -> str:
    return f"""<GroundTruthRoot><gtruth>
    <vehicle iframe="71" lane="3" moto="False" plate="True" radar="True" sema="False">
      {region_xml}
      {radar_xml}
    </vehicle>
    </gtruth></GroundTruthRoot>"""


def _write_xml(tmp_path: Path, payload: str) -> Path:
    path = tmp_path / "ground_truth.xml"
    path.write_text(payload, encoding="utf-8")
    return path
