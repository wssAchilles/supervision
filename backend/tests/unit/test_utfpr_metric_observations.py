from __future__ import annotations

import numpy as np
import pytest
from domain.speed.interval_estimation import MetricObservationV2
from infrastructure.benchmarks.utfpr_geometry import UTFPRLaneGeometry
from infrastructure.benchmarks.utfpr_metric_observations import (
    ContactPointMode,
    MetricObservationProjectionConfig,
    project_utfpr_metric_observations_v2,
)


def _lane(
    lane_id: int,
    polygon: tuple[tuple[float, float], ...],
    matrix: np.ndarray | None = None,
) -> UTFPRLaneGeometry:
    transform = np.eye(3, dtype=np.float64) if matrix is None else matrix
    return UTFPRLaneGeometry(
        lane_id=lane_id,
        lane_polygon_px=polygon,
        measure_polygon_px=polygon,
        image_to_ipm_px=transform.copy(),
        image_to_ipm_metric=transform.copy(),
    )


def _observation(**updates: object) -> dict[str, object]:
    row: dict[str, object] = {
        "frame_index": 10,
        "timestamp_s": 10 / 30.15,
        "tracker_id": 7,
        "class_id": 2,
        "class_name": "car",
        "bbox": [10.0, 10.0, 30.0, 110.0],
        "detection_confidence": 0.8,
        "ground_contact_point": [20.0, 106.0],
        "world_point": [999.0, 999.0],
        "calibration_quality": 1.0,
    }
    row.update(updates)
    return row


def test_cached_contact_is_projected_without_lane_speed_scaling() -> None:
    lane = _lane(1, ((0.0, 0.0), (40.0, 0.0), (40.0, 120.0), (0.0, 120.0)))

    result = project_utfpr_metric_observations_v2(
        [_observation()],
        [lane],
        MetricObservationProjectionConfig(contact_point_mode=ContactPointMode.CACHED),
    )

    assert result.total_count == 1
    assert result.projected_count == 1
    assert result.outside_lane_count == 0
    assert result.ambiguous_lane_count == 0
    metric = result.observations[0]
    assert isinstance(metric, MetricObservationV2)
    assert metric.world_point_m == pytest.approx((20.0, 106.0))
    assert metric.world_point_m != (999.0, 999.0)
    assert metric.lane_id == "1"
    assert metric.component_id == metric.tracker_id == 7
    assert metric.ground_contact_source == "cached_temporal_ground_contact_v1"
    assert metric.ground_contact_sigma_px == pytest.approx((1.875, 2.5))
    np.testing.assert_allclose(
        metric.world_covariance_m2,
        ((1.875**2, 0.0), (0.0, 2.5**2)),
    )


def test_bbox_contact_mode_recomputes_the_declared_vertical_inset() -> None:
    lane = _lane(1, ((0.0, 0.0), (40.0, 0.0), (40.0, 120.0), (0.0, 120.0)))

    result = project_utfpr_metric_observations_v2(
        [_observation(ground_contact_point=[5.0, 5.0])],
        [lane],
        MetricObservationProjectionConfig(
            contact_point_mode=ContactPointMode.BBOX_INSET,
            vertical_inset_ratio=0.02,
        ),
    )

    metric = result.observations[0]
    assert metric.ground_contact_point_px == pytest.approx((20.0, 108.0))
    assert metric.world_point_m == pytest.approx((20.0, 108.0))
    assert metric.ground_contact_source == "bbox_inset"


def test_projection_uses_homography_jacobian_for_world_covariance() -> None:
    matrix = np.array(
        [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    lane = _lane(
        1,
        ((0.0, 0.0), (40.0, 0.0), (40.0, 120.0), (0.0, 120.0)),
        matrix,
    )

    metric = project_utfpr_metric_observations_v2(
        [_observation()],
        [lane],
        MetricObservationProjectionConfig(contact_point_mode=ContactPointMode.CACHED),
    ).observations[0]

    assert metric.world_point_m == pytest.approx((40.0, 318.0))
    np.testing.assert_allclose(
        metric.world_covariance_m2,
        (((2.0 * 1.875) ** 2, 0.0), (0.0, (3.0 * 2.5) ** 2)),
    )


def test_projection_uses_projective_homography_jacobian() -> None:
    matrix = np.array(
        [[1.7, 0.2, 3.0], [-0.1, 2.3, 4.0], [0.002, -0.003, 1.0]],
        dtype=np.float64,
    )
    lane = _lane(
        1,
        ((0.0, 0.0), (40.0, 0.0), (40.0, 120.0), (0.0, 120.0)),
        matrix,
    )

    metric = project_utfpr_metric_observations_v2(
        [_observation()],
        [lane],
        MetricObservationProjectionConfig(contact_point_mode=ContactPointMode.CACHED),
    ).observations[0]

    assert metric.world_point_m == pytest.approx((80.60941828, 340.44321330))
    np.testing.assert_allclose(
        metric.world_covariance_m2,
        ((18.30967390, 9.49038556), (9.49038556, 136.37280564)),
        rtol=1e-8,
    )


def test_projection_rejects_v1_schema_drift_and_derived_speed_fields() -> None:
    lane = _lane(1, ((0.0, 0.0), (40.0, 0.0), (40.0, 120.0), (0.0, 120.0)))

    with pytest.raises(ValueError, match="v1 observation fields differ from schema"):
        project_utfpr_metric_observations_v2(
            [_observation(predicted_speed_kmh=42.0)],
            [lane],
            MetricObservationProjectionConfig(),
        )


@pytest.mark.parametrize(
    ("updates", "field"),
    [
        ({"ground_contact_point": "invalid"}, "ground_contact_point"),
        ({"class_name": ""}, "class_name"),
        ({"world_point": [float("nan"), 0.0]}, "world_point"),
        ({"calibration_quality": 9.0}, "calibration_quality"),
    ],
)
def test_bbox_contact_mode_still_validates_all_v1_fields(
    updates: dict[str, object],
    field: str,
) -> None:
    lane = _lane(1, ((0.0, 0.0), (40.0, 0.0), (40.0, 120.0), (0.0, 120.0)))

    with pytest.raises(ValueError, match=field):
        project_utfpr_metric_observations_v2(
            [_observation(**updates)],
            [lane],
            MetricObservationProjectionConfig(contact_point_mode=ContactPointMode.BBOX_INSET),
        )


def test_outside_and_ambiguous_lane_contacts_are_counted_not_guessed() -> None:
    lane_one = _lane(1, ((0.0, 0.0), (30.0, 0.0), (30.0, 120.0), (0.0, 120.0)))
    lane_two = _lane(2, ((15.0, 0.0), (45.0, 0.0), (45.0, 120.0), (15.0, 120.0)))
    rows = [
        _observation(tracker_id=1, ground_contact_point=[20.0, 106.0]),
        _observation(tracker_id=2, ground_contact_point=[80.0, 106.0]),
    ]

    result = project_utfpr_metric_observations_v2(
        rows,
        [lane_one, lane_two],
        MetricObservationProjectionConfig(contact_point_mode=ContactPointMode.CACHED),
    )

    assert result.projected_count == 0
    assert result.ambiguous_lane_count == 1
    assert result.outside_lane_count == 1
