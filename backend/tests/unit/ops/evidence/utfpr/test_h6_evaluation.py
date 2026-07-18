from __future__ import annotations

import json
from dataclasses import replace

import pytest
from domain.speed.evidence import SpeedGroundTruthEvent
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
)
from ops.evidence.utfpr.h5_interval_regression.estimation import H5RawPrediction
from ops.evidence.utfpr.h6_positive_scale_calibration import H6_CANDIDATE_ID
from ops.evidence.utfpr.h6_positive_scale_calibration.estimation import (
    RAW_PROJECTION_FIELDS,
    canonical_raw_projection_hash,
)
from ops.evidence.utfpr.h6_positive_scale_calibration.evaluation import (
    H6CandidateEvaluation,
    H6ScientificFeasibilityError,
    adjudicate_h6,
    evaluate_h6_candidate,
    preflight_fold_lane_support,
)
from ops.evidence.utfpr.h6_positive_scale_calibration.runner import _prediction_lines


def _nested_fixture() -> tuple[
    StructureEvaluationQueue,
    tuple[H5RawPrediction, ...],
    tuple[SpeedGroundTruthEvent, ...],
]:
    windows: list[FrozenAssociationWindow] = []
    predictions: list[H5RawPrediction] = []
    truths: list[SpeedGroundTruthEvent] = []
    scales = {"1": 1.2, "2": 0.8, "3": 1.5}
    index = 0
    for block, midpoint_s in enumerate((20.0, 80.0, 140.0, 200.0)):
        for lane in ("1", "2", "3"):
            midpoint_frame = round(midpoint_s * 30.15)
            frame_start = midpoint_frame - 6
            frame_end = midpoint_frame + 6
            measurement_id = f"D{block}-lane{lane}"
            raw_speed = 10.0 + index
            windows.append(
                FrozenAssociationWindow(
                    dataset_id="utfpr",
                    clip="Set01",
                    camera_id="set01_camera",
                    measurement_id=measurement_id,
                    frame_start=frame_start,
                    frame_end=frame_end,
                    tracker_id=index + 1,
                    component_id=index + 101,
                )
            )
            predictions.append(
                H5RawPrediction(
                    candidate_id=H6_CANDIDATE_ID,
                    dataset_id="utfpr",
                    clip="Set01",
                    camera_id="set01_camera",
                    measurement_id=measurement_id,
                    frame_start=frame_start,
                    frame_end=frame_end,
                    tracker_id=index + 1,
                    component_id=index + 101,
                    status="success",
                    reason=None,
                    lane_id=lane,
                    raw_speed_kmh=raw_speed,
                    raw_sigma_kmh=0.5,
                    final_speed_kmh=None,
                    raw_estimator="interval_longitudinal_regression",
                    point_calibration_hash="a" * 64,
                    sample_count=8,
                    uncertainty_status="success",
                    uncertainty_reason=None,
                    speed_source_counts={"interval_regression_ols": 8},
                )
            )
            truths.append(
                SpeedGroundTruthEvent(
                    dataset_id="utfpr",
                    clip="Set01",
                    camera_id="set01_camera",
                    measurement_id=measurement_id,
                    measurement_line="official_window",
                    gt_speed_kmh=scales[lane] * raw_speed,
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
        tuple(truths),
    )


def test_h6_nested_oof_uses_strict_positive_scale_for_speed_and_sigma_once() -> None:
    queue, predictions, truths = _nested_fixture()

    evaluation = evaluate_h6_candidate(queue, reversed(predictions), truths)

    assert len(evaluation.folds) == 4
    assert all(len(fold.inner_folds) == 3 for fold in evaluation.folds)
    assert all(
        dict(fold.lane_scales) == pytest.approx({"1": 1.2, "2": 0.8, "3": 1.5})
        for fold in evaluation.folds
    )
    assert all(fold.calibration_status == "success" for fold in evaluation.folds)
    assert evaluation.point_metrics["success_count"] == 12
    assert evaluation.point_metrics["mae_kmh"] == pytest.approx(0.0)
    assert evaluation.interval_diagnostics["uncertainty_failure_count"] == 0
    assert evaluation.interval_diagnostics["calibration_failure_count"] == 0
    assert all(row.scale_application_count == 1 for row in evaluation.oof_predictions)
    assert all(
        row.final_speed_kmh == pytest.approx(row.gt_speed_kmh) for row in evaluation.oof_predictions
    )
    assert {
        row.lane_id: row.final_sigma_kmh for row in evaluation.oof_predictions[:3]
    } == pytest.approx({"1": 0.6, "2": 0.4, "3": 0.75})

    output_rows = tuple(
        json.loads(line)
        for line in _prediction_lines(evaluation, predictions).decode().splitlines()
    )
    assert set(RAW_PROJECTION_FIELDS).issubset(output_rows[0])
    assert all(row["final_speed_kmh"] is not None for row in output_rows)
    assert canonical_raw_projection_hash(output_rows, expected_count=12) == (
        canonical_raw_projection_hash(predictions, expected_count=12)
    )


def test_h6_preflights_every_fold_and_fails_before_partial_fit() -> None:
    _queue, predictions, _truths = _nested_fixture()
    missing_lane = tuple(
        replace(row, lane_id="2") if row.lane_id == "3" else row for row in predictions
    )

    with pytest.raises(H6ScientificFeasibilityError, match="missing a frozen lane"):
        preflight_fold_lane_support(missing_lane)

    invalid_speed = (replace(predictions[0], raw_speed_kmh=0.0), *predictions[1:])
    with pytest.raises(H6ScientificFeasibilityError, match="invalid point"):
        preflight_fold_lane_support(invalid_speed)

    invalid_sigma = (
        replace(
            predictions[0],
            raw_sigma_kmh=None,
            uncertainty_status="failed",
            uncertainty_reason="synthetic_failure",
        ),
        *predictions[1:],
    )
    with pytest.raises(H6ScientificFeasibilityError, match="invalid point"):
        preflight_fold_lane_support(invalid_sigma)

    unknown = tuple(replace(row, candidate_id="unknown") for row in predictions)
    with pytest.raises(ValueError, match="unknown H6 candidate"):
        preflight_fold_lane_support(unknown)


def _control_metrics() -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    pooled = {"mae_kmh": 0.6823151975083869, "rmse_kmh": 0.9242906302773573}
    blocks = {
        "D0": {"mae_kmh": 0.706042905755207, "rmse_kmh": 0.8824887094426255},
        "D1": {"mae_kmh": 0.7518650300600046, "rmse_kmh": 1.0544462087920174},
        "D2": {"mae_kmh": 0.5342271497987138, "rmse_kmh": 0.7644292684551516},
        "D3": {"mae_kmh": 0.789478333859433, "rmse_kmh": 0.9225207778791377},
    }
    strata = {
        "candidates": {
            "interval_ols_stage_isolated": {
                "lane_id": {
                    "1": {
                        "mae_kmh": 0.7666794835043179,
                        "rmse_kmh": 1.1054692247164009,
                    }
                },
                "track_age": {
                    "mature": {
                        "mae_kmh": 0.7915637522689152,
                        "rmse_kmh": 1.192147408934116,
                    }
                },
            }
        }
    }
    return (
        {"interval_ols_stage_isolated": {"point": pooled}},
        {"interval_ols_stage_isolated": blocks},
        strata,
    )


def _admission_fixture() -> tuple[H6CandidateEvaluation, dict[str, object]]:
    queue, predictions, truths = _nested_fixture()
    base = evaluate_h6_candidate(queue, predictions, truths)
    rows = tuple(
        replace(
            base.oof_predictions[index % len(base.oof_predictions)],
            measurement_id=f"m-{index:03d}",
            final_speed_kmh=20.0,
            gt_speed_kmh=20.0,
            signed_error_kmh=0.0,
        )
        for index in range(72)
    )
    point = {
        "denominator": 72,
        "success_count": 72,
        "rejected_count": 0,
        "failed_count": 0,
        "mae_kmh": 0.5,
        "rmse_kmh": 0.7,
    }
    evaluation = replace(
        base,
        oof_predictions=rows,
        point_metrics=point,
        block_metrics={block: dict(point) for block in ("D0", "D1", "D2", "D3")},
        interval_diagnostics={
            **base.interval_diagnostics,
            "denominator": 72,
            "uncertainty_failure_count": 0,
            "calibration_failure_count": 0,
            "P50": {"fixed_denominator_coverage": 0.0, "mean_width_kmh": 999.0},
            "P90": {"fixed_denominator_coverage": 0.0, "mean_width_kmh": 999.0},
        },
    )
    strata = {
        "candidates": {
            H6_CANDIDATE_ID: {
                "lane_id": {"1": dict(point)},
                "track_age": {"mature": dict(point)},
            }
        }
    }
    return evaluation, strata


def test_h6_admission_uses_fixed_point_scopes_and_interval_integrity_only() -> None:
    evaluation, strata = _admission_fixture()
    control_candidate, control_blocks, control_strata = _control_metrics()

    admitted = adjudicate_h6(
        evaluation,
        strata,
        control_candidate,
        control_blocks,
        control_strata,
        research_artifact_hashes_complete=True,
        raw_prediction_invariance_passed=True,
        output_hashes_complete=True,
    )

    assert admitted["promotion_status"] == "admitted_as_retained_point_method"
    assert admitted["interval_numeric_values_used_for_selection"] is False
    assert admitted["may_trigger_set03"] is False

    research_incomplete = adjudicate_h6(
        evaluation,
        strata,
        control_candidate,
        control_blocks,
        control_strata,
        research_artifact_hashes_complete=False,
        raw_prediction_invariance_passed=True,
        output_hashes_complete=True,
    )
    assert research_incomplete["promotion_status"] == "not_admitted"
    assert research_incomplete["admission_checks"]["research_artifact_hashes_complete"] is False

    incomplete = replace(
        evaluation,
        interval_diagnostics={**evaluation.interval_diagnostics, "calibration_failure_count": 1},
    )
    rejected = adjudicate_h6(
        incomplete,
        strata,
        control_candidate,
        control_blocks,
        control_strata,
        research_artifact_hashes_complete=True,
        raw_prediction_invariance_passed=True,
        output_hashes_complete=True,
    )
    assert rejected["promotion_status"] == "not_admitted"
    assert rejected["admission_checks"]["calibration_failure_zero"] is False


def test_h6_admission_fails_closed_on_scope_count_hash_or_unknown_candidate() -> None:
    evaluation, strata = _admission_fixture()
    control_candidate, control_blocks, control_strata = _control_metrics()

    degraded = replace(
        evaluation,
        block_metrics={
            **evaluation.block_metrics,
            "D2": {**evaluation.block_metrics["D2"], "mae_kmh": 0.6},
        },
    )
    result = adjudicate_h6(
        degraded,
        strata,
        control_candidate,
        control_blocks,
        control_strata,
        research_artifact_hashes_complete=True,
        raw_prediction_invariance_passed=True,
        output_hashes_complete=True,
    )
    assert result["promotion_status"] == "not_admitted"
    assert result["point_scope_checks"]["D2"] is False

    short = replace(
        evaluation,
        point_metrics={**evaluation.point_metrics, "success_count": 71},
    )
    result = adjudicate_h6(
        short,
        strata,
        control_candidate,
        control_blocks,
        control_strata,
        research_artifact_hashes_complete=True,
        raw_prediction_invariance_passed=True,
        output_hashes_complete=False,
    )
    assert result["admission_checks"]["point_success_72_of_72"] is False
    assert result["admission_checks"]["all_output_and_fold_hashes_complete"] is False

    with pytest.raises(ValueError, match="unknown H6 candidate"):
        adjudicate_h6(
            replace(evaluation, candidate_id="unknown"),
            strata,
            control_candidate,
            control_blocks,
            control_strata,
            research_artifact_hashes_complete=True,
            raw_prediction_invariance_passed=True,
            output_hashes_complete=True,
        )
