from __future__ import annotations

from dataclasses import replace

import pytest
from domain.speed.evidence import SpeedGroundTruthEvent
from domain.speed.interval_estimation import CovarianceWLSDiagnostics, MetricObservationV2
from domain.speed.lane_scale_calibration import (
    LaneScaleCalibrationMode,
    LaneSpeedCalibration,
)
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
)
from ops.evidence.utfpr.h5_interval_regression.estimation import H5RawPrediction
from ops.evidence.utfpr.h5_interval_regression.evaluation import (
    H5CandidateEvaluation,
    H5OOFMeasurement,
    adjudicate_h5,
    aggregate_wls_residuals,
    apply_affine_speed_and_sigma,
    build_stratified_point_metrics,
    cluster_bootstrap_metrics,
    evaluate_h5_candidate,
    fixed_denominator_interval_metrics,
    interval_pareto_status,
    strict_order_statistic,
)


def _diagnostics(
    *,
    q: float,
    dof: int,
    weight_sum: float,
    squared_weight_sum: float,
    max_weight: float,
    floor_hits: int,
    sample_count: int,
) -> CovarianceWLSDiagnostics:
    return CovarianceWLSDiagnostics(
        residual_q=q,
        residual_degrees_of_freedom=dof,
        reduced_chi2=q / dof,
        effective_n=weight_sum * weight_sum / squared_weight_sum,
        max_weight_share=max_weight / weight_sum,
        floor_hit_rate=floor_hits / sample_count,
        weight_sum=weight_sum,
        squared_weight_sum=squared_weight_sum,
        max_weight=max_weight,
        floor_hit_count=floor_hits,
    )


def _wls_prediction(
    measurement_id: str,
    *,
    frame_start: int,
    diagnostics: CovarianceWLSDiagnostics,
    sample_count: int,
) -> H5RawPrediction:
    return H5RawPrediction(
        candidate_id="h5_covariance_wls_floor0.01",
        dataset_id="utfpr",
        clip="Set01",
        camera_id="set01_camera",
        measurement_id=measurement_id,
        frame_start=frame_start,
        frame_end=frame_start + 12,
        tracker_id=1,
        component_id=10,
        status="success",
        reason=None,
        lane_id="1",
        raw_speed_kmh=20.0,
        raw_sigma_kmh=1.0,
        final_speed_kmh=None,
        raw_estimator="interval_longitudinal_regression",
        point_calibration_hash="a" * 64,
        sample_count=sample_count,
        uncertainty_status="success",
        uncertainty_reason=None,
        covariance_wls_diagnostics=diagnostics,
    )


def _oof_row(
    measurement_id: str,
    *,
    gt: float = 20.0,
    lower_p50: float | None = 19.0,
    upper_p50: float | None = 21.0,
    lower_p90: float | None = 18.0,
    upper_p90: float | None = 22.0,
    interval_status: str = "success",
) -> H5OOFMeasurement:
    return H5OOFMeasurement(
        candidate_id="h5_covariance_wls_floor0.01",
        measurement_id=measurement_id,
        validation_block="D0",
        lane_id="1",
        status="success",
        reason=None,
        raw_speed_kmh=20.0,
        raw_sigma_kmh=1.0,
        final_speed_kmh=20.0,
        final_sigma_kmh=1.0,
        gt_speed_kmh=gt,
        signed_error_kmh=20.0 - gt,
        interval_status=interval_status,
        interval_reason=None if interval_status == "success" else "uncertainty_failure",
        p50_lower_kmh=lower_p50,
        p50_upper_kmh=upper_p50,
        p90_lower_kmh=lower_p90,
        p90_upper_kmh=upper_p90,
    )


def test_strict_order_statistic_never_clips_rank() -> None:
    scores = tuple(float(value) for value in range(1, 9))

    with pytest.raises(ValueError, match="rank exceeds"):
        strict_order_statistic(scores, 0.90)
    assert strict_order_statistic(scores + (9.0,), 0.90) == 9.0
    with pytest.raises(ValueError, match="finite"):
        strict_order_statistic((1.0, float("nan")), 0.50)


def test_affine_applies_speed_and_absolute_slope_sigma_once() -> None:
    calibration = LaneSpeedCalibration(
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
        global_scale=1.0,
        lane_scales=(),
        lane_sample_counts=(("1", 3),),
        sample_count=3,
        shrinkage_strength=0.0,
        lane_affines=(("1", (-2.0, 30.0)),),
    )

    final_speed, final_sigma = apply_affine_speed_and_sigma(
        10.0,
        1.5,
        "1",
        calibration,
    )

    assert final_speed == pytest.approx(10.0)
    assert final_sigma == pytest.approx(3.0)
    with pytest.raises(ValueError, match="unseen lane"):
        apply_affine_speed_and_sigma(10.0, 1.5, "2", calibration)


def test_residual_aggregation_sums_event_statistics_without_refit() -> None:
    first = _wls_prediction(
        "m-1",
        frame_start=0,
        sample_count=4,
        diagnostics=_diagnostics(
            q=4.0,
            dof=2,
            weight_sum=10.0,
            squared_weight_sum=50.0,
            max_weight=5.0,
            floor_hits=2,
            sample_count=4,
        ),
    )
    second = _wls_prediction(
        "m-2",
        frame_start=2100,
        sample_count=6,
        diagnostics=_diagnostics(
            q=6.0,
            dof=3,
            weight_sum=20.0,
            squared_weight_sum=100.0,
            max_weight=8.0,
            floor_hits=1,
            sample_count=6,
        ),
    )

    result = aggregate_wls_residuals((first, second))
    pooled = result["pooled"]

    assert pooled["q"] == pytest.approx(10.0)
    assert pooled["degrees_of_freedom"] == 5
    assert pooled["reduced_chi2"] == pytest.approx(2.0)
    assert pooled["effective_n"] == pytest.approx(6.0)
    assert pooled["max_weight_share"] == pytest.approx(8.0 / 30.0)
    assert pooled["floor_hit_rate"] == pytest.approx(0.3)
    assert pooled["reference_status"] == "passed"
    assert set(result["blocks"]) == {"D0", "D1"}


def test_interval_metrics_keep_fixed_denominator_and_pareto_requires_improvement() -> None:
    rows = (
        _oof_row("m-1"),
        _oof_row("m-2", gt=21.5),
        _oof_row("m-3", gt=23.0),
        replace(
            _oof_row("m-4"),
            interval_status="failed",
            interval_reason="uncertainty_failure",
            p50_lower_kmh=None,
            p50_upper_kmh=None,
            p90_lower_kmh=None,
            p90_upper_kmh=None,
        ),
    )

    metrics = fixed_denominator_interval_metrics(rows, denominator=4)

    assert metrics["interval_available_count"] == 3
    assert metrics["uncertainty_failure_count"] == 1
    assert metrics["P50"]["coverage_count"] == 1
    assert metrics["P50"]["fixed_denominator_coverage"] == pytest.approx(0.25)
    assert metrics["P90"]["coverage_count"] == 2
    assert metrics["P90"]["fixed_denominator_coverage"] == pytest.approx(0.5)
    assert metrics["P50"]["mean_width_kmh"] is None

    comparator = {
        "P50": {"fixed_denominator_coverage": 0.50, "mean_width_kmh": 4.0},
        "P90": {"fixed_denominator_coverage": 0.90, "mean_width_kmh": 8.0},
    }
    assert interval_pareto_status(comparator, comparator) == "failed"
    improved = {
        "P50": {"fixed_denominator_coverage": 0.50, "mean_width_kmh": 3.0},
        "P90": {"fixed_denominator_coverage": 0.90, "mean_width_kmh": 8.0},
    }
    assert interval_pareto_status(improved, comparator) == "passed"
    incomplete = {"P50": comparator["P50"], "P90": None}
    assert interval_pareto_status(improved, incomplete) == "undefined"


def _nested_oof_fixture() -> tuple[
    StructureEvaluationQueue,
    tuple[H5RawPrediction, ...],
    tuple[SpeedGroundTruthEvent, ...],
]:
    windows: list[FrozenAssociationWindow] = []
    predictions: list[H5RawPrediction] = []
    truth: list[SpeedGroundTruthEvent] = []
    index = 0
    for block_index, base_time in enumerate((20.0, 80.0, 140.0, 200.0)):
        for within_block in range(3):
            midpoint_frame = round((base_time + 5.0 * within_block) * 30.15)
            frame_start = midpoint_frame - 6
            frame_end = midpoint_frame + 6
            measurement_id = f"D{block_index}-m{within_block}"
            raw_speed = 10.0 + index
            gt_speed = 2.0 * raw_speed + 3.0
            windows.append(
                FrozenAssociationWindow(
                    dataset_id="utfpr",
                    clip="Set01",
                    camera_id="set01_camera",
                    measurement_id=measurement_id,
                    frame_start=frame_start,
                    frame_end=frame_end,
                    tracker_id=index + 1,
                    component_id=100 + index,
                )
            )
            predictions.append(
                H5RawPrediction(
                    candidate_id="h5_covariance_wls_floor0.01",
                    dataset_id="utfpr",
                    clip="Set01",
                    camera_id="set01_camera",
                    measurement_id=measurement_id,
                    frame_start=frame_start,
                    frame_end=frame_end,
                    tracker_id=index + 1,
                    component_id=100 + index,
                    status="success",
                    reason=None,
                    lane_id="1",
                    raw_speed_kmh=raw_speed,
                    raw_sigma_kmh=0.5,
                    final_speed_kmh=None,
                    raw_estimator="interval_longitudinal_regression",
                    point_calibration_hash="a" * 64,
                    sample_count=8,
                    uncertainty_status="success",
                    uncertainty_reason=None,
                    covariance_wls_diagnostics=_diagnostics(
                        q=6.0,
                        dof=6,
                        weight_sum=200.0,
                        squared_weight_sum=5000.0,
                        max_weight=25.0,
                        floor_hits=0,
                        sample_count=8,
                    ),
                )
            )
            truth.append(
                SpeedGroundTruthEvent(
                    dataset_id="utfpr",
                    clip="Set01",
                    camera_id="set01_camera",
                    measurement_id=measurement_id,
                    measurement_line="official_window",
                    gt_speed_kmh=gt_speed,
                    source="synthetic",
                    frame_start=frame_start,
                    frame_end=frame_end,
                )
            )
            index += 1
    return (
        StructureEvaluationQueue(
            eligible_truth_count=12,
            frozen_associated_count=12,
            eligible_windows=tuple(windows),
            exclusions=(),
            measurement_ids_hash="b" * 64,
        ),
        tuple(predictions),
        tuple(truth),
    )


def test_nested_oof_is_hash_bound_and_held_out_lane_is_training_blind() -> None:
    queue, predictions, truth = _nested_oof_fixture()

    evaluation = evaluate_h5_candidate(queue, predictions, truth)

    assert len(evaluation.oof_predictions) == 12
    assert evaluation.point_metrics["success_count"] == 12
    assert evaluation.interval_metrics["interval_available_count"] == 12
    assert evaluation.interval_metrics["P90"]["coverage_count"] == 12
    assert len(evaluation.folds) == 4
    assert all(len(fold.inner_folds) == 3 for fold in evaluation.folds)
    assert all(fold.calibration_sample_count == 9 for fold in evaluation.folds)
    assert all(
        fold.oof_affine_fit_source == "set01_purged_outer_training_truth"
        for fold in evaluation.folds
    )
    assert all(
        inner.oof_affine_fit_source == "set01_purged_inner_training_truth"
        for fold in evaluation.folds
        for inner in fold.inner_folds
    )
    assert all(
        row.final_speed_kmh == pytest.approx(row.gt_speed_kmh) for row in evaluation.oof_predictions
    )
    extra_truth = replace(truth[0], measurement_id="eligible-extra")
    eligible_evaluation = evaluate_h5_candidate(
        replace(queue, eligible_truth_count=13),
        predictions,
        (*truth, extra_truth),
    )
    assert len(eligible_evaluation.oof_predictions) == 12

    with pytest.raises(ValueError, match="fixed queue window"):
        evaluate_h5_candidate(
            queue,
            (replace(predictions[0], frame_start=predictions[0].frame_start + 1), *predictions[1:]),
            truth,
        )
    with pytest.raises(ValueError, match="truth window"):
        evaluate_h5_candidate(
            queue,
            predictions,
            (replace(truth[0], frame_start=truth[0].frame_start + 1), *truth[1:]),
        )
    with pytest.raises(ValueError, match="truth cohort differs"):
        evaluate_h5_candidate(
            queue,
            predictions,
            (replace(truth[0], measurement_id="extra"), *truth[1:]),
        )
    assert all(row.final_sigma_kmh == pytest.approx(1.0) for row in evaluation.oof_predictions)

    held_out_mutation = tuple(
        replace(row, lane_id="2") if row.measurement_id.startswith("D0-") else row
        for row in predictions
    )
    mutated = evaluate_h5_candidate(queue, held_out_mutation, truth)
    original_d0 = next(fold for fold in evaluation.folds if fold.validation_block == "D0")
    mutated_d0 = next(fold for fold in mutated.folds if fold.validation_block == "D0")

    assert mutated_d0.training_measurement_ids_hash == original_d0.training_measurement_ids_hash
    assert mutated_d0.oof_affine_parameters_hash == original_d0.oof_affine_parameters_hash
    assert all(
        row.status == "failed" and row.reason == "unseen_validation_lane"
        for row in mutated.oof_predictions
        if row.validation_block == "D0"
    )


def _admission_evaluation(
    candidate_id: str,
    *,
    mae: float,
    rmse: float,
    success_count: int = 72,
    interval_available: bool = True,
) -> H5CandidateEvaluation:
    primary = candidate_id == "h5_covariance_wls_floor0.01"
    interval_metrics: dict[str, object] = {
        "denominator": 72,
        "interval_available_count": 72 if interval_available else 0,
        "uncertainty_failure_count": 0,
        "calibration_failure_count": 0,
        "P50": {
            "coverage_count": 36,
            "fixed_denominator_coverage": 0.50,
            "coverage_shortfall": 0.0,
            "mean_width_kmh": (3.0 if primary else 4.0) if interval_available else None,
        },
        "P90": {
            "coverage_count": 65,
            "fixed_denominator_coverage": 65 / 72,
            "coverage_shortfall": 0.0,
            "mean_width_kmh": (7.0 if primary else 8.0) if interval_available else None,
        },
    }
    point = {
        "denominator": 72,
        "success_count": success_count,
        "mae_kmh": mae,
        "rmse_kmh": rmse,
    }
    return H5CandidateEvaluation(
        candidate_id=candidate_id,
        oof_predictions=(),
        folds=(),
        point_metrics=point,
        block_metrics={block: dict(point) for block in ("D0", "D1", "D2", "D3")},
        interval_metrics=interval_metrics,
    )


def _stratified_metrics(*candidate_ids: str) -> dict[str, object]:
    result: dict[str, object] = {}
    for candidate_id in candidate_ids:
        mae = 0.8 if candidate_id != "baseline_regression" else 1.0
        values = {"denominator": 20, "success_count": 20, "mae_kmh": mae, "rmse_kmh": mae}
        result[candidate_id] = {
            "lane_id": {"1": dict(values)},
            "track_age": {"mature": dict(values)},
        }
    return {"denominator": 72, "candidates": result}


def test_admission_separates_residual_gate_and_never_selects_huber() -> None:
    baseline = _admission_evaluation("baseline_regression", mae=1.0, rmse=1.2)
    ols = _admission_evaluation("interval_ols_stage_isolated", mae=0.9, rmse=1.1)
    h5 = _admission_evaluation("h5_covariance_wls_floor0.01", mae=0.8, rmse=1.0)
    huber = _admission_evaluation(
        "interval_huber_delta0.2",
        mae=0.85,
        rmse=1.05,
        interval_available=False,
    )
    evaluations = (baseline, ols, huber, h5)
    strata = _stratified_metrics(*(row.candidate_id for row in evaluations))
    residual = {
        "aggregation": "sum_event_q_and_degrees_of_freedom",
        "pooled_refit": False,
        "pooled": {
            "event_count": 72,
            "q": 40.0,
            "degrees_of_freedom": 40,
            "reference_status": "passed",
        },
        "blocks": {
            block: {
                "event_count": 18,
                "q": 10.0,
                "degrees_of_freedom": 10,
                "reference_status": "passed",
            }
            for block in ("D0", "D1", "D2", "D3")
        },
    }

    admitted = adjudicate_h5(evaluations, residual, strata)

    assert admitted["promotion_status"] == "admitted"
    assert admitted["retained_winner_candidate_id"] == "h5_covariance_wls_floor0.01"

    failed_residual = {
        **residual,
        "blocks": {**residual["blocks"], "D2": {"reference_status": "failed"}},
    }
    retained = adjudicate_h5(evaluations, failed_residual, strata)

    assert retained["promotion_status"] == "not_admitted"
    assert retained["point_model_status"] == "passed"
    assert retained["interval_model_status"] == "failed"
    assert retained["retained_winner_candidate_id"] == "interval_ols_stage_isolated"
    assert "interval_huber_delta0.2" not in str(retained["retained_winner_candidate_id"])

    with pytest.raises(ValueError, match="exactly four"):
        adjudicate_h5((baseline, ols, h5), residual, strata)
    with pytest.raises(ValueError, match="duplicate"):
        adjudicate_h5((*evaluations, h5), residual, strata)

    incomplete_residual = {
        **residual,
        "pooled": {**residual["pooled"], "event_count": 71},
    }
    rejected = adjudicate_h5(evaluations, incomplete_residual, strata)
    assert rejected["promotion_status"] == "not_admitted"
    assert rejected["interval_model_status"] == "failed"


def test_cluster_bootstrap_is_deterministic_and_uses_four_whole_blocks() -> None:
    rows = tuple(
        replace(
            _oof_row(f"{block}-m{index}", gt=20.0 + index),
            validation_block=block,
            signed_error_kmh=-float(index),
        )
        for block in ("D0", "D1", "D2", "D3")
        for index in range(2)
    )

    first = cluster_bootstrap_metrics(rows)
    second = cluster_bootstrap_metrics(reversed(rows))

    assert first == second
    assert first["iterations"] == 10000
    assert first["seed"] == 0
    assert first["cluster_ids"] == ["D0", "D1", "D2", "D3"]
    assert first["mae_kmh_95ci"]["lower"] <= first["mae_kmh_95ci"]["upper"]


def test_cluster_bootstrap_disables_interval_ci_on_fixed_denominator_failure() -> None:
    rows = tuple(
        replace(
            _oof_row(f"{block}-m{index}", gt=20.0 + index),
            validation_block=block,
            signed_error_kmh=-float(index),
        )
        for block in ("D0", "D1", "D2", "D3")
        for index in range(2)
    )
    incomplete = replace(rows[0], p50_lower_kmh=None)

    result = cluster_bootstrap_metrics((incomplete, *rows[1:]))

    assert result["interval_bootstrap_status"] == "unavailable_fixed_denominator_failure"
    assert result["interval_valid_iterations"] == 0
    assert result["p50_coverage_95ci"] is None
    assert result["p90_mean_width_kmh_95ci"] is None
    assert result["mae_kmh_95ci"] is not None


def test_stratified_metrics_use_frozen_lane_distance_and_track_age_thresholds() -> None:
    windows: list[FrozenAssociationWindow] = []
    observations: list[MetricObservationV2] = []
    oof_rows: list[H5OOFMeasurement] = []
    for index, (frame_start, distance) in enumerate(((0, 8.0), (5, 8.6), (10, 9.0))):
        measurement_id = f"m-{index}"
        tracker_id = index + 1
        component_id = 100 + index
        windows.append(
            FrozenAssociationWindow(
                dataset_id="utfpr",
                clip="Set01",
                camera_id="set01_camera",
                measurement_id=measurement_id,
                frame_start=frame_start,
                frame_end=frame_start + 1,
                tracker_id=tracker_id,
                component_id=component_id,
            )
        )
        for frame_index in sorted({0, frame_start}):
            observations.append(
                MetricObservationV2.from_mapping(
                    {
                        "schema_version": 2,
                        "frame_index": frame_index,
                        "timestamp_s": frame_index / 30.15,
                        "tracker_id": tracker_id,
                        "component_id": component_id,
                        "class_id": 2,
                        "bbox_xyxy": [0.0, 0.0, 10.0, 10.0],
                        "detection_confidence": 0.9,
                        "ground_contact_point_px": [5.0, 10.0],
                        "ground_contact_source": "raw_bbox_bottom_center",
                        "ground_contact_sigma_px": [1.0, 1.0],
                        "world_point_m": [0.0, distance],
                        "world_covariance_m2": [[0.01, 0.0], [0.0, 0.01]],
                        "lane_id": "1",
                        "auxiliary_velocity_mps": None,
                        "auxiliary_velocity_covariance_m2ps2": None,
                        "auxiliary_velocity_confidence": None,
                    }
                )
            )
        oof_rows.append(replace(_oof_row(measurement_id), validation_block="D0"))
    queue = StructureEvaluationQueue(
        eligible_truth_count=3,
        frozen_associated_count=3,
        eligible_windows=tuple(windows),
        exclusions=(),
        measurement_ids_hash="b" * 64,
    )
    evaluation = H5CandidateEvaluation(
        candidate_id="h5_covariance_wls_floor0.01",
        oof_predictions=tuple(oof_rows),
        folds=(),
        point_metrics={},
        block_metrics={},
        interval_metrics={},
    )

    payload = build_stratified_point_metrics(
        queue,
        observations,
        (evaluation,),
        distance_thresholds_m=(8.424386653777736, 8.823666832684635),
        track_age_thresholds_source_frames=(0.0, 4.0),
    )
    candidate = payload["candidates"]["h5_covariance_wls_floor0.01"]

    assert candidate["lane_id"]["1"]["denominator"] == 3
    assert candidate["distance"]["low_y"]["denominator"] == 1
    assert candidate["distance"]["mid_y"]["denominator"] == 1
    assert candidate["distance"]["high_y"]["denominator"] == 1
    assert candidate["track_age"]["mature"]["denominator"] == 2

    with pytest.raises(ValueError, match="frozen"):
        build_stratified_point_metrics(
            queue,
            observations,
            (evaluation,),
            distance_thresholds_m=(8.4, 8.823666832684635),
            track_age_thresholds_source_frames=(0.0, 4.0),
        )
