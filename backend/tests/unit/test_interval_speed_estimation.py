from __future__ import annotations

import math
from dataclasses import fields, replace
from typing import Any

import pytest
from domain.speed.interval_estimation import (
    IntervalSpeedEstimate,
    IntervalSpeedExclusionReason,
    IntervalSpeedMethod,
    IntervalSpeedMethodConfig,
    MetricObservationV2,
    estimate_interval_speed,
)
from ops.evidence.core import canonical_hash


def _row(
    frame_index: int,
    timestamp_s: float,
    world_x: float,
    *,
    lane_id: str | None = "1",
) -> dict[str, object]:
    return {
        "schema_version": 2,
        "frame_index": frame_index,
        "timestamp_s": timestamp_s,
        "tracker_id": 7,
        "component_id": 70,
        "class_id": 2,
        "bbox_xyxy": [10.0, 20.0, 30.0, 40.0],
        "detection_confidence": 0.9,
        "ground_contact_point_px": [20.0, 40.0],
        "ground_contact_source": "raw_bbox_bottom_center",
        "ground_contact_sigma_px": [1.0, 2.0],
        "world_point_m": [world_x, 3.0],
        "world_covariance_m2": [[0.04, 0.0], [0.0, 0.09]],
        "lane_id": lane_id,
        "auxiliary_velocity_mps": None,
        "auxiliary_velocity_covariance_m2ps2": None,
        "auxiliary_velocity_confidence": None,
    }


def _observations(
    samples: list[tuple[int, float, float]],
    *,
    lane_id: str | None = "1",
) -> list[MetricObservationV2]:
    return [
        MetricObservationV2.from_mapping(_row(frame, timestamp, x, lane_id=lane_id))
        for frame, timestamp, x in samples
    ]


def _covariance_observations(
    samples: list[tuple[int, float, float, float]],
) -> list[MetricObservationV2]:
    observations: list[MetricObservationV2] = []
    for frame, timestamp, longitudinal_position, longitudinal_variance in samples:
        row = _row(frame, timestamp, 0.0)
        row["world_point_m"] = [0.0, longitudinal_position]
        row["world_covariance_m2"] = [
            [0.04, 0.0],
            [0.0, longitudinal_variance],
        ]
        observations.append(MetricObservationV2.from_mapping(row))
    return observations


def test_metric_observation_v2_round_trips_and_hashes_canonically() -> None:
    row = _row(3, 0.1, 2.0)
    row["detection_confidence"] = 0.0
    row["auxiliary_velocity_mps"] = [4.0, 0.0]
    row["auxiliary_velocity_covariance_m2ps2"] = [[0.1, 0.0], [0.0, 0.2]]
    row["auxiliary_velocity_confidence"] = 0.0
    observation = MetricObservationV2.from_mapping(row)

    assert observation.to_mapping() == row
    assert canonical_hash(observation.to_mapping()) == canonical_hash(
        dict(reversed(list(row.items())))
    )


@pytest.mark.parametrize(
    "field_name",
    ["gt_speed_kmh", "profile", "speed_kmh", "calibration_quality", "admission_trust"],
)
def test_metric_observation_v2_rejects_truth_profile_and_speed_fields(field_name: str) -> None:
    row = _row(3, 0.1, 2.0)
    row[field_name] = 42.0

    with pytest.raises(ValueError, match=f"unexpected: {field_name}"):
        MetricObservationV2.from_mapping(row)


def test_metric_observation_v2_requires_complete_auxiliary_velocity() -> None:
    row = _row(3, 0.1, 2.0)
    row["auxiliary_velocity_mps"] = [4.0, 0.0]

    with pytest.raises(ValueError, match="auxiliary velocity fields must be provided together"):
        MetricObservationV2.from_mapping(row)


def test_metric_observation_v2_direct_construction_and_replace_validate_finite_values() -> None:
    observation = MetricObservationV2.from_mapping(_row(3, 0.1, 2.0))
    values: dict[str, Any] = {
        field.name: getattr(observation, field.name) for field in fields(MetricObservationV2)
    }
    values["world_point_m"] = (float("nan"), 3.0)

    with pytest.raises(ValueError, match="world_point_m must contain 2 finite numbers"):
        MetricObservationV2(**values)
    with pytest.raises(ValueError, match="timestamp_s must be a finite number"):
        replace(observation, timestamp_s=float("inf"))


def test_ols_uses_real_timestamps_and_inclusive_frame_boundaries() -> None:
    observations = _observations(
        [
            (9, 0.00, 0.00),
            (10, 0.10, 0.50),
            (11, 0.23, 1.15),
            (12, 0.31, 1.55),
            (13, 0.49, 2.45),
            (14, 0.70, 3.50),
            (15, 0.90, 99.00),
        ]
    )

    estimate = estimate_interval_speed(
        observations,
        frame_start=10,
        frame_end=14,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
            min_samples=5,
            min_span_s=0.5,
        ),
    )

    assert estimate.exclusion_reason is None
    assert estimate.predicted_speed_kmh == pytest.approx(18.0)
    assert estimate.velocity_mps == pytest.approx((5.0, 0.0))
    assert estimate.sample_count == 5
    assert estimate.span_s == pytest.approx(0.6)
    assert estimate.frame_coverage == 1.0


def test_ols_reports_classic_slope_standard_error_without_changing_point_speed() -> None:
    observations = _observations(
        [
            (0, 0.0, 1.0),
            (1, 1.0, 3.2),
            (2, 2.0, 4.8),
            (3, 3.0, 7.4),
            (4, 4.0, 8.9),
        ]
    )
    common: dict[str, Any] = {
        "frame_start": 0,
        "frame_end": 4,
        "tracker_ids": (7,),
        "component_id": 70,
    }

    estimate = estimate_interval_speed(
        observations,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
            min_samples=5,
            min_span_s=4.0,
        ),
        **common,
    )
    scaled = estimate_interval_speed(
        observations,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
            min_samples=5,
            min_span_s=4.0,
            lane_speed_scales=(("1", 1.25),),
        ),
        **common,
    )

    expected_uncertainty = math.sqrt((0.232 / 3) / 10) * 3.6
    assert estimate.predicted_speed_kmh is not None
    assert estimate.predicted_speed_kmh.hex() == "0x1.ccccccccccccdp+2"
    assert estimate.speed_uncertainty_kmh == pytest.approx(expected_uncertainty)
    assert scaled.speed_uncertainty_kmh == pytest.approx(expected_uncertainty * 1.25)


def test_slope_standard_error_is_absent_without_noise_or_ols_degrees_of_freedom() -> None:
    noiseless = estimate_interval_speed(
        _observations([(index, float(index), 2.0 * index) for index in range(4)]),
        frame_start=0,
        frame_end=3,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
            min_samples=4,
            min_span_s=3.0,
        ),
    )
    huber = estimate_interval_speed(
        _observations([(index, float(index), 2.0 * index + index % 2) for index in range(4)]),
        frame_start=0,
        frame_end=3,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.HUBER,
            longitudinal_axis=(1.0, 0.0),
            min_samples=4,
            min_span_s=3.0,
        ),
    )
    two_samples = estimate_interval_speed(
        _observations([(0, 0.0, 0.0), (1, 1.0, 2.1)]),
        frame_start=0,
        frame_end=1,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
            min_samples=2,
            min_span_s=1.0,
        ),
    )

    assert noiseless.exclusion_reason is None
    assert noiseless.speed_uncertainty_kmh is None
    assert huber.exclusion_reason is None
    assert huber.speed_uncertainty_kmh is None
    assert two_samples.exclusion_reason is None
    assert two_samples.speed_uncertainty_kmh is None


def test_lane_scale_changes_only_final_velocity() -> None:
    observations = _observations([(index, index / 10.0, index / 2.0) for index in range(6)])
    original_points = [observation.world_point_m for observation in observations]

    estimate = estimate_interval_speed(
        observations,
        frame_start=0,
        frame_end=5,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
            min_samples=6,
            min_span_s=0.5,
            lane_speed_scales=(("1", 1.1),),
        ),
    )

    assert estimate.predicted_speed_kmh == pytest.approx(19.8)
    assert estimate.velocity_mps == pytest.approx((5.5, 0.0))
    assert estimate.residual_rms_m == pytest.approx(0.0, abs=1e-12)
    assert [observation.world_point_m for observation in observations] == original_points


def test_huber_irls_limits_one_position_outlier() -> None:
    samples = [(index, index / 10.0, 4.0 * index / 10.0) for index in range(11)]
    samples[8] = (8, 0.8, 8.2)
    observations = _observations(samples)
    common: dict[str, Any] = {
        "frame_start": 0,
        "frame_end": 10,
        "tracker_ids": (7,),
        "component_id": 70,
    }

    ols = estimate_interval_speed(
        observations,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
        ),
        **common,
    )
    huber = estimate_interval_speed(
        observations,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.HUBER,
            longitudinal_axis=(1.0, 0.0),
            huber_delta_m=0.2,
        ),
        **common,
    )

    assert huber.predicted_speed_kmh is not None
    assert ols.predicted_speed_kmh is not None
    assert abs(huber.predicted_speed_kmh - 14.4) < abs(ols.predicted_speed_kmh - 14.4)
    assert huber.predicted_speed_kmh == pytest.approx(14.4, abs=0.8)


def test_duplicate_timestamp_is_rejected_deterministically() -> None:
    observations = _observations([(0, 0.0, 0.0), (1, 0.1, 0.5), (2, 0.1, 1.0)])
    config = IntervalSpeedMethodConfig(
        method=IntervalSpeedMethod.OLS,
        longitudinal_axis=(1.0, 0.0),
        min_samples=2,
        min_span_s=0.05,
    )

    first = estimate_interval_speed(
        observations,
        frame_start=0,
        frame_end=2,
        tracker_ids=(7,),
        component_id=70,
        config=config,
    )
    second = estimate_interval_speed(
        reversed(observations),
        frame_start=0,
        frame_end=2,
        tracker_ids=(7,),
        component_id=70,
        config=config,
    )

    assert first == second
    assert first.exclusion_reason is IntervalSpeedExclusionReason.DUPLICATE_TIMESTAMP
    assert first.predicted_speed_kmh is None


def test_frame_coverage_reports_missing_frames_and_fails_closed() -> None:
    estimate = estimate_interval_speed(
        _observations([(0, 0.0, 0.0), (2, 0.2, 1.0), (4, 0.4, 2.0)]),
        frame_start=0,
        frame_end=4,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
            min_samples=3,
            min_span_s=0.4,
            min_frame_coverage=0.8,
        ),
    )

    assert estimate.exclusion_reason is IntervalSpeedExclusionReason.INSUFFICIENT_FRAME_COVERAGE
    assert estimate.sample_count == 3
    assert estimate.frame_coverage == pytest.approx(0.6)
    assert estimate.missing_frame_count == 2
    assert estimate.maximum_frame_gap == 1


def test_default_gap_policy_rejects_two_points_spanning_one_hundred_frames() -> None:
    estimate = estimate_interval_speed(
        _observations([(0, 0.0, 0.0), (100, 1.0, 5.0)]),
        frame_start=0,
        frame_end=100,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
            min_samples=2,
            min_span_s=0.5,
        ),
    )

    assert estimate.predicted_speed_kmh is None
    assert estimate.frame_coverage == pytest.approx(2 / 101)
    assert estimate.maximum_frame_gap == 99
    assert estimate.exclusion_reason is IntervalSpeedExclusionReason.FRAME_GAP_EXCEEDED


def test_frame_order_requires_strictly_increasing_timestamps() -> None:
    estimate = estimate_interval_speed(
        _observations([(0, 0.0, 0.0), (1, 0.2, 1.0), (2, 0.1, 0.5)]),
        frame_start=0,
        frame_end=2,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
            min_samples=2,
            min_span_s=0.05,
        ),
    )

    assert estimate.predicted_speed_kmh is None
    assert estimate.exclusion_reason is IntervalSpeedExclusionReason.NON_MONOTONIC_TIMESTAMPS


def test_non_finite_fit_is_rejected() -> None:
    observations = _observations(
        [(index, index / 10.0, 1e308 if index % 2 else -1e308) for index in range(8)]
    )

    estimate = estimate_interval_speed(
        observations,
        frame_start=0,
        frame_end=7,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
        ),
    )

    assert estimate.predicted_speed_kmh is None
    assert estimate.exclusion_reason is IntervalSpeedExclusionReason.NON_FINITE_FIT


def test_short_window_reports_insufficient_samples_without_truth_fields() -> None:
    estimate = estimate_interval_speed(
        _observations([(0, 0.0, 0.0)]),
        frame_start=0,
        frame_end=4,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.OLS,
            longitudinal_axis=(1.0, 0.0),
            min_samples=2,
        ),
    )

    assert estimate.exclusion_reason is IntervalSpeedExclusionReason.INSUFFICIENT_SAMPLES
    assert all(
        "gt" not in field.name and "truth" not in field.name
        for field in fields(IntervalSpeedEstimate)
    )


def test_covariance_wls_exact_line_reports_known_covariance_diagnostics() -> None:
    estimate = estimate_interval_speed(
        _covariance_observations(
            [(0, 0.0, 1.0, 0.04), (1, 1.0, 3.0, 0.04), (2, 2.0, 5.0, 0.04), (3, 3.0, 7.0, 0.04)]
        ),
        frame_start=0,
        frame_end=3,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.COVARIANCE_WLS,
            longitudinal_axis=(0.0, 1.0),
            min_samples=2,
            min_span_s=0.1,
            max_frame_gap=20,
        ),
    )

    assert estimate.exclusion_reason is None
    assert estimate.predicted_speed_kmh == pytest.approx(7.2)
    assert estimate.speed_uncertainty_kmh == pytest.approx(3.6 / math.sqrt(125.0))
    assert estimate.velocity_mps == pytest.approx((0.0, 2.0))
    diagnostics = estimate.covariance_wls_diagnostics
    assert diagnostics is not None
    assert diagnostics.residual_q == pytest.approx(0.0)
    assert diagnostics.residual_degrees_of_freedom == 2
    assert diagnostics.reduced_chi2 == pytest.approx(0.0)
    assert diagnostics.effective_n == pytest.approx(4.0)
    assert diagnostics.max_weight_share == pytest.approx(0.25)
    assert diagnostics.floor_hit_rate == pytest.approx(0.0)
    assert diagnostics.weight_sum == pytest.approx(100.0)
    assert diagnostics.squared_weight_sum == pytest.approx(2_500.0)
    assert diagnostics.max_weight == pytest.approx(25.0)
    assert diagnostics.floor_hit_count == 0


def test_covariance_wls_sigma_does_not_use_residual_scale() -> None:
    estimate = estimate_interval_speed(
        _covariance_observations(
            [(0, 0.0, 1.0, 0.04), (1, 1.0, 3.0, 0.04), (2, 2.0, 5.0, 0.04), (3, 3.0, 107.0, 0.04)]
        ),
        frame_start=0,
        frame_end=3,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.COVARIANCE_WLS,
            longitudinal_axis=(0.0, 1.0),
            min_samples=2,
            min_span_s=0.1,
            max_frame_gap=20,
        ),
    )

    assert estimate.speed_uncertainty_kmh == pytest.approx(3.6 / math.sqrt(125.0))
    diagnostics = estimate.covariance_wls_diagnostics
    assert diagnostics is not None
    assert diagnostics.residual_q == pytest.approx(75_000.0)
    assert diagnostics.reduced_chi2 == pytest.approx(37_500.0)


def test_covariance_wls_uses_heteroscedastic_longitudinal_weights() -> None:
    estimate = estimate_interval_speed(
        _covariance_observations([(0, 0.0, 0.0, 1.0), (1, 1.0, 1.0, 1.0), (2, 2.0, 10.0, 4.0)]),
        frame_start=0,
        frame_end=2,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.COVARIANCE_WLS,
            longitudinal_axis=(0.0, 1.0),
            min_samples=2,
            min_span_s=0.1,
            max_frame_gap=20,
        ),
    )

    assert estimate.predicted_speed_kmh == pytest.approx(13.2)
    assert estimate.speed_uncertainty_kmh == pytest.approx(3.6)
    diagnostics = estimate.covariance_wls_diagnostics
    assert diagnostics is not None
    assert diagnostics.residual_q == pytest.approx(64.0 / 9.0)
    assert diagnostics.residual_degrees_of_freedom == 1
    assert diagnostics.effective_n == pytest.approx(27.0 / 11.0)
    assert diagnostics.max_weight_share == pytest.approx(4.0 / 9.0)
    assert diagnostics.floor_hit_rate == pytest.approx(0.0)
    assert diagnostics.weight_sum == pytest.approx(9.0 / 4.0)
    assert diagnostics.squared_weight_sum == pytest.approx(33.0 / 16.0)
    assert diagnostics.max_weight == pytest.approx(1.0)
    assert diagnostics.floor_hit_count == 0


def test_covariance_wls_floor_is_fixed_and_strictly_counted() -> None:
    estimate = estimate_interval_speed(
        _covariance_observations([(0, 0.0, 0.0, 0.0), (1, 1.0, 2.0, 0.01), (2, 2.0, 4.0, 0.04)]),
        frame_start=0,
        frame_end=2,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.COVARIANCE_WLS,
            longitudinal_axis=(0.0, 1.0),
            min_samples=2,
            min_span_s=0.1,
            max_frame_gap=20,
        ),
    )

    assert estimate.predicted_speed_kmh == pytest.approx(7.2)
    assert estimate.speed_uncertainty_kmh == pytest.approx(0.36)
    diagnostics = estimate.covariance_wls_diagnostics
    assert diagnostics is not None
    assert diagnostics.floor_hit_rate == pytest.approx(1.0 / 3.0)
    assert diagnostics.weight_sum == pytest.approx(225.0)
    assert diagnostics.squared_weight_sum == pytest.approx(20_625.0)
    assert diagnostics.max_weight == pytest.approx(100.0)
    assert diagnostics.floor_hit_count == 1


def test_covariance_wls_is_time_translation_invariant_and_keeps_slope_sign() -> None:
    common = dict(
        frame_start=0,
        frame_end=3,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.COVARIANCE_WLS,
            longitudinal_axis=(0.0, 1.0),
            min_samples=2,
            min_span_s=0.1,
            max_frame_gap=20,
        ),
    )
    original = estimate_interval_speed(
        _covariance_observations(
            [(0, 0.0, 7.0, 0.04), (1, 1.0, 5.0, 0.04), (2, 2.0, 3.0, 0.04), (3, 3.0, 1.0, 0.04)]
        ),
        **common,
    )
    shifted = estimate_interval_speed(
        _covariance_observations(
            [
                (0, 1_000_000.0, 7.0, 0.04),
                (1, 1_000_001.0, 5.0, 0.04),
                (2, 1_000_002.0, 3.0, 0.04),
                (3, 1_000_003.0, 1.0, 0.04),
            ]
        ),
        **common,
    )

    assert shifted.predicted_speed_kmh == pytest.approx(original.predicted_speed_kmh)
    assert shifted.speed_uncertainty_kmh == pytest.approx(original.speed_uncertainty_kmh)
    assert original.predicted_speed_kmh == pytest.approx(7.2)
    assert original.velocity_mps == pytest.approx((0.0, -2.0))


def test_covariance_wls_rejects_unfrozen_config_and_rank_failure() -> None:
    with pytest.raises(ValueError, match="covariance WLS longitudinal_axis"):
        IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.COVARIANCE_WLS,
            longitudinal_axis=(1.0, 0.0),
        )
    with pytest.raises(ValueError, match="covariance WLS lane_speed_scales"):
        IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.COVARIANCE_WLS,
            longitudinal_axis=(0.0, 1.0),
            lane_speed_scales=(("1", 1.0),),
        )

    tiny = math.nextafter(0.0, 1.0)
    estimate = estimate_interval_speed(
        _covariance_observations([(0, 0.0, 0.0, 0.04), (1, tiny, 1.0, 0.04)]),
        frame_start=0,
        frame_end=1,
        tracker_ids=(7,),
        component_id=70,
        config=IntervalSpeedMethodConfig(
            method=IntervalSpeedMethod.COVARIANCE_WLS,
            longitudinal_axis=(0.0, 1.0),
            min_samples=2,
            min_span_s=tiny,
            max_frame_gap=20,
        ),
    )

    assert estimate.exclusion_reason is IntervalSpeedExclusionReason.NON_FINITE_FIT
    assert estimate.covariance_wls_diagnostics is None
