from __future__ import annotations

from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.utfpr.metric_nis import summarize_pre_gate_nis


def test_covariance_scale_changes_only_pre_gate_nis_diagnostics() -> None:
    observations = tuple(
        _observation(
            frame_index=frame_index,
            world_y=frame_index * 0.2 + (0.08 if frame_index % 2 else -0.08),
        )
        for frame_index in range(20)
    )

    scale_one = summarize_pre_gate_nis(
        observations,
        tracker_ids=(7,),
        q_low=0.2,
        velocity_initialization="zero",
        covariance_scale=1.0,
    )
    scale_four = summarize_pre_gate_nis(
        observations,
        tracker_ids=(7,),
        q_low=0.2,
        velocity_initialization="zero",
        covariance_scale=4.0,
    )

    assert scale_one.sample_count == scale_four.sample_count == 19
    assert scale_four.mean < scale_one.mean
    assert scale_four.p95 < scale_one.p95
    assert scale_four.above_9_21_ratio <= scale_one.above_9_21_ratio


def _observation(*, frame_index: int, world_y: float) -> MetricObservationV2:
    return MetricObservationV2.from_mapping(
        {
            "schema_version": 2,
            "frame_index": frame_index,
            "timestamp_s": frame_index / 30.15,
            "tracker_id": 7,
            "component_id": 7,
            "class_id": 2,
            "bbox_xyxy": [100.0, 80.0, 140.0, 120.0],
            "detection_confidence": 0.8,
            "ground_contact_point_px": [120.0, 120.0],
            "ground_contact_source": "bbox_bottom",
            "ground_contact_sigma_px": [1.0, 1.0],
            "world_point_m": [3.0, world_y],
            "world_covariance_m2": [[0.01, 0.0], [0.0, 0.01]],
            "lane_id": "1",
            "auxiliary_velocity_mps": None,
            "auxiliary_velocity_covariance_m2ps2": None,
            "auxiliary_velocity_confidence": None,
        }
    )
