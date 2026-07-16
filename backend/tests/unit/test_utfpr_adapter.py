from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from domain.speed.evidence import AssociationStatus
from infrastructure.benchmarks.utfpr import (
    UTFPRSpeedAdapter,
    build_utfpr_associations,
    canonicalize_utfpr_clip,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "benchmarks" / "utfpr" / "set01_minimal.xml"


def test_load_ground_truth_maps_legacy_radar_schema_to_inductive_loop_events() -> None:
    events = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )

    assert [event.measurement_id for event in events] == [
        "Set01:set01.mp4:000003",
        "Set01:set01.mp4:000001",
    ]
    assert len(events) == 2
    event = events[1]
    assert event.dataset_id == "utfpr"
    assert event.camera_id == "utfpr_set01"
    assert event.measurement_line == "utfpr_annotation_window"
    assert event.frame_index == 71
    assert event.timestamp_s is None
    assert event.frame_start == 71
    assert event.frame_end == 111
    assert event.anchor_bbox_xyxy == (1632.0, 930.0, 1738.0, 965.0)
    assert event.lane_id == "3"
    assert event.gt_speed_kmh == 56.65
    assert event.source == "utfpr_inductive_loop"
    assert event.eligible_group == "Set01"


def test_load_ground_truth_skips_noneligible_vehicles() -> None:
    events = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )

    assert len(events) == 2


@pytest.mark.parametrize(
    "attributes",
    [
        'plate="False"',
        'plate="True" radar="False"',
        'plate="True" radar="True" sema="True"',
    ],
)
def test_load_ground_truth_short_circuits_noneligible_flags(
    tmp_path: Path,
    attributes: str,
) -> None:
    xml = _write_xml(
        tmp_path,
        f"<GroundTruthRoot><gtruth><vehicle {attributes} /></gtruth></GroundTruthRoot>",
    )

    events = UTFPRSpeedAdapter().load_ground_truth(
        xml,
        set_id="Set01",
        clip="set01.mp4",
    )

    assert events == []


def test_load_ground_truth_maps_motorcycle_class() -> None:
    events = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )

    assert events[0].class_name == "motorcycle"


def test_load_ground_truth_rejects_invalid_semaphore_flag(tmp_path: Path) -> None:
    xml = _write_xml(
        tmp_path,
        """<GroundTruthRoot><gtruth>
        <vehicle plate="True" radar="True" sema="invalid" />
        </gtruth></GroundTruthRoot>""",
    )

    with pytest.raises(ValueError, match="sema"):
        UTFPRSpeedAdapter().load_ground_truth(
            xml,
            set_id="Set01",
            clip="set01.mp4",
        )


def test_load_ground_truth_excludes_official_semaphore_cohort(tmp_path: Path) -> None:
    xml = _write_xml(
        tmp_path,
        _vehicle_xml(
            sema="True",
            radar_xml='<radar frame_start="71" frame_end="111" speed="56.65" />',
        ),
    )

    events = UTFPRSpeedAdapter().load_ground_truth(
        xml,
        set_id="Set01",
        clip="set01.mp4",
    )

    assert events == []


def test_load_ground_truth_is_deterministic() -> None:
    adapter = UTFPRSpeedAdapter()

    first = adapter.load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )
    second = adapter.load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )

    assert first == second
    assert len({event.measurement_id for event in first}) == len(first)


def test_build_utfpr_associations_uses_plate_coverage_not_vehicle_box_iou() -> None:
    truth = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )[1]
    observations = [
        _observation(71, 7, [1263.0, 446.0, 1918.0, 1051.0]),
        _observation(71, 8, [1200.0, 700.0, 1280.0, 730.0]),
        _observation(72, 7, [1250.0, 440.0, 1910.0, 1040.0]),
    ]

    association = build_utfpr_associations(
        [truth],
        observations,
        min_anchor_coverage=1.0,
        ambiguity_coverage_margin=0.05,
    )[0]
    changed_speed = build_utfpr_associations(
        [replace(truth, gt_speed_kmh=5.0)],
        observations,
        min_anchor_coverage=1.0,
        ambiguity_coverage_margin=0.05,
    )[0]

    assert association == changed_speed
    assert association.status is AssociationStatus.ASSOCIATED
    assert association.tracker_id == 7
    assert association.temporal_overlap_frames == 2


def test_build_utfpr_associations_rejects_plate_coverage_below_threshold() -> None:
    truth = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )[1]

    association = build_utfpr_associations(
        [truth],
        [_observation(71, 7, [1500.0, 700.0, 1685.0, 1000.0])],
        min_anchor_coverage=0.9,
        ambiguity_coverage_margin=0.05,
    )[0]

    assert association.status is AssociationStatus.UNMATCHED
    assert association.tracker_id is None
    assert association.spatial_compatible is False
    assert association.exclusion_reason == "anchor_coverage_below_threshold"


def test_build_utfpr_associations_marks_near_equal_anchor_candidates_ambiguous() -> None:
    truth = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )[1]
    observations = [
        _observation(71, 7, [1263.0, 446.0, 1918.0, 1051.0]),
        _observation(71, 8, [1500.0, 700.0, 1800.0, 1000.0]),
    ]

    association = build_utfpr_associations(
        [truth],
        observations,
        min_anchor_coverage=0.9,
        ambiguity_coverage_margin=0.05,
    )[0]

    assert association.status is AssociationStatus.AMBIGUOUS
    assert association.tracker_id is None
    assert association.exclusion_reason == "ambiguous_anchor_coverage"


def test_build_utfpr_associations_marks_exact_coverage_margin_ambiguous() -> None:
    truth = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )[1]
    truth = replace(truth, anchor_bbox_xyxy=(0.0, 0.0, 20.0, 1.0))

    association = build_utfpr_associations(
        [truth],
        [
            _observation(71, 7, [-1.0, -1.0, 21.0, 2.0]),
            _observation(71, 8, [-1.0, -1.0, 19.0, 2.0]),
        ],
        min_anchor_coverage=0.9,
        ambiguity_coverage_margin=0.05,
    )[0]

    assert association.status is AssociationStatus.AMBIGUOUS
    assert association.tracker_id is None
    assert association.exclusion_reason == "ambiguous_anchor_coverage"


def test_build_utfpr_associations_keeps_candidate_unique_just_outside_margin() -> None:
    truth = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )[1]
    truth = replace(truth, anchor_bbox_xyxy=(0.0, 0.0, 100_000.0, 1.0))

    association = build_utfpr_associations(
        [truth],
        [
            _observation(71, 7, [-1.0, -1.0, 100_001.0, 2.0]),
            _observation(71, 8, [-1.0, -1.0, 94_999.0, 2.0]),
        ],
        min_anchor_coverage=0.9,
        ambiguity_coverage_margin=0.05,
    )[0]

    assert association.status is AssociationStatus.ASSOCIATED
    assert association.tracker_id == 7


def test_build_utfpr_associations_rejects_anchor_without_window_overlap() -> None:
    truth = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )[1]
    truth = replace(truth, frame_index=60)

    association = build_utfpr_associations(
        [truth],
        [_observation(60, 7, [1263.0, 446.0, 1918.0, 1051.0])],
        min_anchor_coverage=0.9,
        ambiguity_coverage_margin=0.05,
    )[0]

    assert association.status is AssociationStatus.UNMATCHED
    assert association.spatial_compatible is True
    assert association.temporal_overlap_frames == 0
    assert association.exclusion_reason == "no_temporal_overlap"


def test_build_utfpr_associations_rejects_obvious_class_conflict() -> None:
    truth = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )[1]

    association = build_utfpr_associations(
        [truth],
        [
            _observation(
                71,
                7,
                [1263.0, 446.0, 1918.0, 1051.0],
                class_name="pedestrian",
            )
        ],
        min_anchor_coverage=0.9,
        ambiguity_coverage_margin=0.05,
    )[0]

    assert association.status is AssociationStatus.UNMATCHED
    assert association.exclusion_reason == "no_compatible_anchor_candidate"


def test_build_utfpr_associations_marks_shared_tracker_conflict_ambiguous() -> None:
    truth = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01.mp4",
    )[1]
    associations = build_utfpr_associations(
        [truth, replace(truth, measurement_id="second-truth")],
        [
            _observation(71, 7, [1263.0, 446.0, 1918.0, 1051.0]),
            _observation(72, 7, [1250.0, 440.0, 1910.0, 1040.0]),
        ],
        min_anchor_coverage=0.9,
        ambiguity_coverage_margin=0.05,
    )

    assert [item.status for item in associations] == [
        AssociationStatus.AMBIGUOUS,
        AssociationStatus.AMBIGUOUS,
    ]
    assert {item.exclusion_reason for item in associations} == {"shared_tracker_conflict"}
    assert all(item.tracker_id is None for item in associations)


def test_load_ground_truth_canonicalizes_explicit_cloud_copy_suffix() -> None:
    events = UTFPRSpeedAdapter().load_ground_truth(
        FIXTURE,
        set_id="Set01",
        clip="set01（副本）.mp4",
    )

    assert {event.clip for event in events} == {"set01.mp4"}
    assert events[0].measurement_id == "Set01:set01.mp4:000003"


@pytest.mark.parametrize(
    ("clip", "expected"),
    [
        ("set01（副本）.mp4", "set01.mp4"),
        ("set01 (副本 2).mp4", "set01.mp4"),
        ("set01（副本).mp4", "set01（副本).mp4"),
        ("set01(副本）.mp4", "set01(副本）.mp4"),
        ("set01(near).mp4", "set01(near).mp4"),
        ("set01（雨天）.mp4", "set01（雨天）.mp4"),
    ],
)
def test_canonicalize_utfpr_clip_only_removes_explicit_copy_suffix(
    clip: str,
    expected: str,
) -> None:
    assert canonicalize_utfpr_clip(clip) == expected


@pytest.mark.parametrize(
    "radar_xml",
    [
        "",
        '<radar frame_start="71" frame_end="111" />',
        '<radar frame_start="71" frame_end="111" speed="bad" />',
        '<radar frame_start="71" frame_end="111" speed="NaN" />',
        '<radar frame_start="71" frame_end="111" speed="Inf" />',
        '<radar frame_start="71" frame_end="111" speed="-1" />',
    ],
)
def test_load_ground_truth_skips_legacy_schema_without_legal_loop_speed(
    tmp_path: Path,
    radar_xml: str,
) -> None:
    xml = _write_xml(tmp_path, _vehicle_xml(radar_xml=radar_xml))

    events = UTFPRSpeedAdapter().load_ground_truth(
        xml,
        set_id="Set01",
        clip="set01.mp4",
    )

    assert events == []


@pytest.mark.parametrize(
    ("radar_xml", "error"),
    [
        ('<radar frame_start="bad" frame_end="111" speed="56.65" />', "frame_start"),
        ('<radar frame_start="112" frame_end="111" speed="56.65" />', "frame_end"),
        ('<radar frame_start="111" frame_end="111" speed="56.65" />', "window"),
    ],
)
def test_load_ground_truth_rejects_invalid_eligible_interval(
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
        )


def test_load_ground_truth_rejects_duplicate_raw_measurement(tmp_path: Path) -> None:
    vehicle = _vehicle_xml(
        radar_xml='<radar frame_start="71" frame_end="111" speed="56.65" />',
        include_root=False,
    )
    xml = _write_xml(
        tmp_path,
        f"<GroundTruthRoot><gtruth>{vehicle}{vehicle}</gtruth></GroundTruthRoot>",
    )

    with pytest.raises(ValueError, match="duplicate UTFPR raw measurement"):
        UTFPRSpeedAdapter().load_ground_truth(
            xml,
            set_id="Set01",
            clip="set01.mp4",
        )


def test_load_ground_truth_rejects_duplicate_legacy_record_with_different_anchors(
    tmp_path: Path,
) -> None:
    radar_xml = '<radar frame_start="71" frame_end="111" speed="56.65" />'
    first = _vehicle_xml(radar_xml=radar_xml, include_root=False)
    second = _vehicle_xml(
        iframe=72,
        region_xml='<region x="1200" y="700" w="80" h="30" />',
        radar_xml=radar_xml,
        include_root=False,
    )
    xml = _write_xml(
        tmp_path,
        f"<GroundTruthRoot><gtruth>{first}{second}</gtruth></GroundTruthRoot>",
    )

    with pytest.raises(ValueError, match="duplicate UTFPR raw measurement"):
        UTFPRSpeedAdapter().load_ground_truth(
            xml,
            set_id="Set01",
            clip="set01.mp4",
        )


@pytest.mark.parametrize(
    "payload, error",
    [
        ("<WrongRoot><gtruth /></WrongRoot>", "GroundTruthRoot"),
        ("<GroundTruthRoot />", "gtruth"),
        (
            """<GroundTruthRoot><gtruth>
            <vehicle iframe="71" lane="3" moto="False" plate="yes"
                     radar="True" />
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
        )


def test_load_ground_truth_propagates_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing.xml"

    with pytest.raises(FileNotFoundError):
        UTFPRSpeedAdapter().load_ground_truth(
            missing,
            set_id="Set01",
            clip="set01.mp4",
        )


def _vehicle_xml(
    *,
    iframe: int = 71,
    region_xml: str = '<region x="1632" y="930" w="106" h="35" />',
    radar_xml: str,
    sema: str = "False",
    include_root: bool = True,
) -> str:
    vehicle = f"""<vehicle iframe="{iframe}" lane="3" moto="False"
      plate="True" radar="True" sema="{sema}">
      {region_xml}
      {radar_xml}
    </vehicle>"""
    if not include_root:
        return vehicle
    return f"<GroundTruthRoot><gtruth>{vehicle}</gtruth></GroundTruthRoot>"


def _write_xml(tmp_path: Path, payload: str) -> Path:
    path = tmp_path / "ground_truth.xml"
    path.write_text(payload, encoding="utf-8")
    return path


def _observation(
    frame_index: int,
    tracker_id: int,
    bbox: list[float],
    *,
    class_name: str = "car",
) -> dict[str, object]:
    return {
        "frame_index": frame_index,
        "tracker_id": tracker_id,
        "bbox": bbox,
        "class_name": class_name,
    }
