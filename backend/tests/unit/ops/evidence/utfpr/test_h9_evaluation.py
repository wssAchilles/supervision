from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h9_planar_vector_ols import (
    H9_STRUCTURAL_CONDITIONS_HASH,
    H9ComparatorPrediction,
    H9EvaluationError,
    H9FoldRecord,
    H9RawPrediction,
    H9Scope,
    H9SelectionMetadataV1,
    H9StructureWindow,
    H9Truth,
    build_h9_fold_records,
    evaluate_h9_oof,
    parse_h9_structure_windows,
)
from ops.evidence.utfpr.h9_planar_vector_ols import evaluation as evaluation_module


def _selection(measurement_id: str, seed: int) -> H9SelectionMetadataV1:
    timestamps = tuple(index / 10.0 for index in range(8))
    return H9SelectionMetadataV1(
        measurement_id=measurement_id,
        tracker_id=seed,
        component_id=seed,
        frame_start=0,
        frame_end=7,
        selected_frame_indices=tuple(range(8)),
        selected_timestamps_s=timestamps,
        selected_observation_count=8,
        selected_span_s=timestamps[-1],
        maximum_source_frame_gap=0,
        projection_chart_id=f"utfpr_v2_chart_{seed % 3 + 1}",
        selected_observations_hash=canonical_hash({"measurement_id": measurement_id, "seed": seed}),
        structural_conditions_hash=H9_STRUCTURAL_CONDITIONS_HASH,
    )


def _raw_prediction(
    measurement_id: str,
    seed: int,
    *,
    beta_x_mps: float | None = None,
) -> H9RawPrediction:
    selection = _selection(measurement_id, seed)
    beta_x = 5.0 + seed / 100.0 if beta_x_mps is None else beta_x_mps
    beta_y = 0.0
    raw_speed = 3.6 * math.hypot(beta_x, beta_y)
    return H9RawPrediction(
        measurement_id=measurement_id,
        tracker_id=seed,
        component_id=seed,
        frame_start=0,
        frame_end=7,
        beta_x_mps=beta_x,
        beta_y_mps=beta_y,
        raw_speed_kmh=raw_speed,
        selection_hash=canonical_hash(selection.to_mapping()),
        selection=selection,
    )


def _structure_rows() -> list[dict[str, object]]:
    seconds = [
        *(10.0 + index * 2.0 for index in range(18)),
        *(70.0 + index * 2.0 for index in range(18)),
        *(130.0 + index * 2.0 for index in range(18)),
        *(190.0 + index * 2.0 for index in range(18)),
    ]
    return [
        {
            "dataset_id": "UTFPR",
            "clip": "Set01",
            "camera_id": "camera-1",
            "measurement_id": f"measurement-{index:03d}",
            "frame_start": round(timestamp * 30.15),
            "frame_end": round(timestamp * 30.15),
            "tracker_id": index,
            "component_id": index,
        }
        for index, timestamp in enumerate(seconds)
    ]


def _block_id(index: int) -> str:
    return ("D0", "D1", "D2", "D3")[index // 18]


def _lane_id(index: int) -> str:
    return ("1", "2", "3")[index % 3]


def _truth_speed(raw_speed: float, lane_id: str) -> float:
    slope, offset = {
        "1": (1.05, 1.0),
        "2": (0.95, 2.0),
        "3": (1.10, 0.5),
    }[lane_id]
    return slope * raw_speed + offset


def _inputs() -> tuple[
    tuple[H9RawPrediction, ...],
    tuple[H9FoldRecord, ...],
    tuple[H9Truth, ...],
    tuple[H9Scope, ...],
    tuple[H9ComparatorPrediction, ...],
    tuple[H9StructureWindow, ...],
    str,
    str,
]:
    rows = _structure_rows()
    measurement_ids_hash = canonical_hash([row["measurement_id"] for row in rows])
    payload_hash = canonical_hash(rows)
    windows = parse_h9_structure_windows(
        rows,
        expected_measurement_ids_hash=measurement_ids_hash,
        expected_structure_payload_hash=payload_hash,
    )
    folds = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=measurement_ids_hash,
        expected_structure_payload_hash=payload_hash,
    )
    raw = tuple(_raw_prediction(f"measurement-{index:03d}", index) for index in range(72))
    scopes = tuple(
        H9Scope(
            measurement_id=row.measurement_id,
            lane_id=_lane_id(index),
            block_id=_block_id(index),
            distance_stratum="near" if index % 2 == 0 else "far",
            track_age_stratum="mature" if index % 2 == 0 else "young",
        )
        for index, row in enumerate(raw)
    )
    truths = tuple(
        H9Truth(
            measurement_id=row.measurement_id,
            gt_speed_kmh=_truth_speed(row.raw_speed_kmh, scopes[index].lane_id),
        )
        for index, row in enumerate(raw)
    )
    comparator = tuple(
        H9ComparatorPrediction(
            measurement_id=row.measurement_id,
            candidate_id="interval_ols_stage_isolated",
            raw_speed_kmh=truths[index].gt_speed_kmh + 20.0,
            final_speed_kmh=truths[index].gt_speed_kmh + 10.0,
        )
        for index, row in enumerate(raw)
    )
    return (
        raw,
        folds,
        truths,
        scopes,
        comparator,
        windows,
        measurement_ids_hash,
        payload_hash,
    )


def _contains_forbidden_key(value: object) -> bool:
    forbidden = {"interval", "bootstrap", "covariance", "uncertainty", "kalman", "hac"}
    if isinstance(value, dict):
        return any(
            any(token in key.lower() for token in forbidden) or _contains_forbidden_key(nested)
            for key, nested in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_forbidden_key(nested) for nested in value)
    return False


def test_oof_evaluation_recovers_lane_affines_and_passes_all_numerical_gates() -> None:
    raw, folds, truths, scopes, comparator, windows, ids_hash, payload_hash = _inputs()

    result = evaluate_h9_oof(
        raw,
        folds,
        truths,
        scopes,
        comparator,
        windows,
        ids_hash,
        payload_hash,
    )

    assert len(result.predictions) == 72
    assert all(row.raw_status == "success" for row in result.predictions)
    assert all(row.final_status == "success" for row in result.predictions)
    assert all(result.numerical_admission_predicates.values())
    assert len(result.fold_affines) == 4
    assert all(
        set(record)
        == {
            "candidate_id",
            "validation_block",
            "training_measurement_ids_hash",
            "validation_measurement_ids_hash",
            "purged_measurement_ids_hash",
            "oof_affine_parameters_hash",
            "oof_affine_fit_source",
            "lane_parameters",
        }
        for record in result.fold_affines
    )
    first = result.predictions[0]
    assert first.final_speed_kmh == pytest.approx(first.gt_speed_kmh)
    assert first.final_signed_error_kmh == pytest.approx(0.0)
    assert first.affine_slope is not None
    assert first.affine_offset is not None
    assert first.final_speed_kmh == pytest.approx(
        first.affine_slope * first.raw_speed_kmh + first.affine_offset
    )


def test_metrics_use_the_same_scope_hash_and_exact_seven_scopes() -> None:
    result = evaluate_h9_oof(*_inputs())
    candidate_scopes = result.candidate_metrics["scopes"]
    stratified_scopes = result.stratified_metrics["scopes"]

    assert set(candidate_scopes) == {"pooled", "D0", "D1", "D2", "D3"}
    assert set(stratified_scopes) == {"lane_1", "mature"}
    pooled = candidate_scopes["pooled"]
    assert pooled["candidate"]["raw"]["denominator"] == 72
    assert pooled["candidate"]["final"]["success_count"] == 72
    assert pooled["measurement_ids_hash"] == canonical_hash(
        [f"measurement-{index:03d}" for index in range(72)]
    )
    assert not _contains_forbidden_key(result.candidate_metrics)
    assert not _contains_forbidden_key(result.stratified_metrics)


def test_held_out_truth_does_not_change_its_fold_affine_parameters() -> None:
    raw, folds, truths, scopes, comparator, windows, ids_hash, payload_hash = _inputs()
    baseline = evaluate_h9_oof(
        raw, folds, truths, scopes, comparator, windows, ids_hash, payload_hash
    )
    changed_truths = list(truths)
    changed_truths[0] = replace(
        changed_truths[0],
        gt_speed_kmh=changed_truths[0].gt_speed_kmh + 1000.0,
    )

    changed = evaluate_h9_oof(
        raw,
        folds,
        tuple(changed_truths),
        scopes,
        comparator,
        windows,
        ids_hash,
        payload_hash,
    )

    baseline_d0 = next(
        record for record in baseline.fold_affines if record["validation_block"] == "D0"
    )
    changed_d0 = next(
        record for record in changed.fold_affines if record["validation_block"] == "D0"
    )
    assert baseline_d0 == changed_d0


def test_zero_raw_speed_is_preserved_then_causes_deterministic_affine_failure() -> None:
    raw, folds, truths, scopes, comparator, windows, ids_hash, payload_hash = _inputs()
    zero_raw = list(raw)
    zero_raw[0] = _raw_prediction(zero_raw[0].measurement_id, 0, beta_x_mps=0.0)
    zero_truths = list(truths)
    zero_truths[0] = replace(
        zero_truths[0],
        gt_speed_kmh=_truth_speed(0.0, scopes[0].lane_id),
    )

    result = evaluate_h9_oof(
        tuple(zero_raw),
        folds,
        tuple(zero_truths),
        scopes,
        comparator,
        windows,
        ids_hash,
        payload_hash,
    )

    assert result.predictions[0].raw_speed_kmh == 0.0
    assert result.predictions[0].raw_status == "success"
    assert (
        sum(
            record["oof_affine_fit_source"] == "fold_affine_failure_zero_raw_speed"
            for record in result.fold_affines
        )
        == 3
    )
    assert not result.numerical_admission_predicates["final_success_72_of_72"]
    assert not result.numerical_admission_predicates["all_28_scope_mae_rmse_non_degraded"]


def test_evaluation_fails_closed_on_id_block_or_candidate_drift() -> None:
    raw, folds, truths, scopes, comparator, windows, ids_hash, payload_hash = _inputs()
    with pytest.raises(H9EvaluationError, match="candidate ID"):
        H9ComparatorPrediction(
            measurement_id="measurement-000",
            candidate_id="wrong",
            raw_speed_kmh=1.0,
            final_speed_kmh=1.0,
        )

    drifted_scopes = list(scopes)
    drifted_scopes[0] = replace(drifted_scopes[0], block_id="D1")
    with pytest.raises(H9EvaluationError, match="scope block"):
        evaluate_h9_oof(
            raw,
            folds,
            truths,
            tuple(drifted_scopes),
            comparator,
            windows,
            ids_hash,
            payload_hash,
        )

    with pytest.raises(H9EvaluationError, match="truths must contain exactly 72"):
        evaluate_h9_oof(
            raw,
            folds,
            truths[:-1],
            scopes,
            comparator,
            windows,
            ids_hash,
            payload_hash,
        )


def test_evaluation_rejects_self_consistent_fold_overlap() -> None:
    raw, folds, truths, scopes, comparator, windows, ids_hash, payload_hash = _inputs()
    contaminated = list(folds)
    d0 = contaminated[0]
    training_ids = (*d0.training_measurement_ids, d0.validation_measurement_ids[0])
    contaminated[0] = replace(
        d0,
        training_measurement_ids=training_ids,
        training_measurement_ids_hash=canonical_hash(list(training_ids)),
        train_validation_intersection_count=1,
    )

    with pytest.raises(H9EvaluationError, match="fold partitions"):
        evaluate_h9_oof(
            raw,
            tuple(contaminated),
            truths,
            scopes,
            comparator,
            windows,
            ids_hash,
            payload_hash,
        )


def test_failed_final_predictions_cannot_pass_same_cohort_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs()
    original = evaluation_module._fit_fold_affine

    def fail_one_validation_lane(*args: object, **kwargs: object):
        record, parameters = original(*args, **kwargs)
        fold = args[0]
        if fold.validation_block == "D0":
            assert parameters is not None
            parameters = dict(parameters)
            parameters["1"] = (0.0, -1.0)
        return record, parameters

    monkeypatch.setattr(evaluation_module, "_fit_fold_affine", fail_one_validation_lane)

    result = evaluate_h9_oof(*inputs)

    assert not result.numerical_admission_predicates["final_success_72_of_72"]
    assert not result.numerical_admission_predicates["all_28_scope_mae_rmse_non_degraded"]
    assert not result.numerical_admission_predicates["pooled_final_mae_or_rmse_strict_improvement"]


def test_evaluation_result_artifacts_are_deeply_read_only() -> None:
    result = evaluate_h9_oof(*_inputs())
    scopes = result.candidate_metrics["scopes"]
    pooled = scopes["pooled"]
    candidate = pooled["candidate"]
    raw = candidate["raw"]

    with pytest.raises(TypeError):
        raw["mae_kmh"] = 999.0


def test_evaluation_artifact_export_is_canonical_and_detached() -> None:
    result = evaluate_h9_oof(*_inputs())

    artifacts = result.to_artifacts()
    expected_hash = canonical_hash(artifacts)
    assert json.loads(json.dumps(artifacts, sort_keys=True)) == artifacts

    artifacts["candidate_metrics"]["scopes"]["pooled"]["candidate"]["raw"]["mae_kmh"] = 999.0
    assert canonical_hash(result.to_artifacts()) == expected_hash


def test_prediction_mapping_has_frozen_exact_fields() -> None:
    result = evaluate_h9_oof(*_inputs())

    assert set(result.predictions[0].to_mapping()) == {
        "measurement_id",
        "candidate_id",
        "validation_block",
        "lane_id",
        "gt_speed_kmh",
        "beta_x_mps",
        "beta_y_mps",
        "raw_speed_kmh",
        "raw_status",
        "raw_reason",
        "oof_affine_parameters_hash",
        "affine_slope",
        "affine_offset",
        "final_speed_kmh",
        "final_status",
        "final_reason",
        "raw_signed_error_kmh",
        "final_signed_error_kmh",
        "selection_hash",
    }
