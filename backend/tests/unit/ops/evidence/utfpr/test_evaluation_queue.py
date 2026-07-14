from __future__ import annotations

from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.utfpr.evaluation_queue import (
    build_structure_evaluation_queue,
    freeze_association_windows,
)


def test_frozen_association_windows_exclude_truth_speed_and_lane() -> None:
    truths = (
        _truth("m1", frame_start=0, frame_end=15, gt_speed_kmh=99.0, lane_id="secret"),
        _truth("m2", frame_start=20, frame_end=35, gt_speed_kmh=1.0, lane_id="other"),
        _truth("m3", frame_start=40, frame_end=55, gt_speed_kmh=55.0, lane_id="truth"),
    )
    associations = (
        _association("m1", tracker_id=1),
        _association("m2", tracker_id=2),
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="clip",
            camera_id="camera",
            measurement_id="m3",
            status=AssociationStatus.UNMATCHED,
            exclusion_reason="frozen_unmatched",
        ),
    )

    frozen = freeze_association_windows(truths, associations)

    assert frozen.eligible_truth_count == 3
    assert frozen.frozen_associated_count == 2
    assert [window.measurement_id for window in frozen.windows] == ["m1", "m2"]
    assert not hasattr(frozen.windows[0], "gt_speed_kmh")
    assert not hasattr(frozen.windows[0], "lane_id")


def test_structure_queue_uses_fixed_gt_blind_conditions_and_denominator() -> None:
    truths = (
        _truth("m1", frame_start=0, frame_end=15, gt_speed_kmh=99.0, lane_id="secret"),
        _truth("m2", frame_start=20, frame_end=35, gt_speed_kmh=1.0, lane_id="other"),
        _truth("m3", frame_start=40, frame_end=55, gt_speed_kmh=55.0, lane_id="truth"),
    )
    associations = (
        _association("m1", tracker_id=1),
        _association("m2", tracker_id=2),
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="clip",
            camera_id="camera",
            measurement_id="m3",
            status=AssociationStatus.UNMATCHED,
            exclusion_reason="frozen_unmatched",
        ),
    )
    observations = tuple(
        _observation(frame_index, tracker_id=1) for frame_index in range(16)
    ) + tuple(_observation(frame_index, tracker_id=2) for frame_index in range(20, 27))

    queue = build_structure_evaluation_queue(
        freeze_association_windows(truths, associations),
        observations,
    )

    assert queue.eligible_truth_count == 3
    assert queue.frozen_associated_count == 2
    assert queue.structure_eligible_count == 1
    assert [window.measurement_id for window in queue.eligible_windows] == ["m1"]
    assert queue.exclusion_counts == {"insufficient_samples": 1}
    assert queue.fixed_conditions == {
        "min_samples": 8,
        "min_span_s": 0.4,
        "min_frame_coverage": 0.5,
        "max_source_frame_gap": 20,
    }
    assert len(queue.measurement_ids_hash) == 64


def _truth(
    measurement_id: str,
    *,
    frame_start: int,
    frame_end: int,
    gt_speed_kmh: float,
    lane_id: str,
) -> SpeedGroundTruthEvent:
    return SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="clip",
        camera_id="camera",
        measurement_id=measurement_id,
        measurement_line="radar_window",
        gt_speed_kmh=gt_speed_kmh,
        source="radar",
        lane_id=lane_id,
        frame_start=frame_start,
        frame_end=frame_end,
        eligible_group="utfpr_radar_plate",
    )


def _association(measurement_id: str, *, tracker_id: int) -> GroundTruthAssociation:
    return GroundTruthAssociation(
        dataset_id="utfpr",
        clip="clip",
        camera_id="camera",
        measurement_id=measurement_id,
        status=AssociationStatus.ASSOCIATED,
        tracker_id=tracker_id,
        spatial_compatible=True,
        temporal_overlap_frames=8,
    )


def _observation(frame_index: int, *, tracker_id: int) -> MetricObservationV2:
    return MetricObservationV2.from_mapping(
        {
            "schema_version": 2,
            "frame_index": frame_index,
            "timestamp_s": frame_index / 30.15,
            "tracker_id": tracker_id,
            "component_id": tracker_id,
            "class_id": 2,
            "bbox_xyxy": [100.0, 80.0, 140.0, 120.0],
            "detection_confidence": 0.8,
            "ground_contact_point_px": [120.0, 120.0],
            "ground_contact_source": "bbox_bottom",
            "ground_contact_sigma_px": [1.0, 1.0],
            "world_point_m": [3.0, frame_index * 0.1],
            "world_covariance_m2": [[0.04, 0.0], [0.0, 0.09]],
            "lane_id": "1",
            "auxiliary_velocity_mps": None,
            "auxiliary_velocity_covariance_m2ps2": None,
            "auxiliary_velocity_confidence": None,
        }
    )
