from __future__ import annotations

import hashlib
import inspect
import json
import math
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ops.evidence.utfpr.metric_development as metric_development
import pytest
import yaml
from domain.speed.evidence import SpeedGroundTruthEvent
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
)
from ops.evidence.utfpr.metric_development import __main__ as metric_main
from ops.evidence.utfpr.metric_development import lineage_audit
from ops.evidence.utfpr.metric_development import runner as metric_runner
from ops.evidence.utfpr.metric_development.runner import (
    CandidateKind,
    CandidateOOFEvaluation,
    DevelopmentCandidate,
    DevelopmentPrediction,
    aggregate_profile_predictions,
    build_nis_diagnostics,
    development_candidates,
    evaluate_oof_candidate,
    predict_interval_candidate,
    run_set01_metric_development,
    select_development_recommendation,
    stage_isolated_candidates,
)

_QUEUE_HASH = "f" * 64
_POINT_HASH = "a" * 64


def test_prediction_api_is_gt_blind_and_candidate_grid_is_exact() -> None:
    parameters = inspect.signature(predict_interval_candidate).parameters
    assert "truth_events" not in parameters
    assert "gt_speed" not in parameters
    assert "truth_lane" not in parameters

    candidates = development_candidates()
    by_kind = {kind: [row for row in candidates if row.kind is kind] for kind in CandidateKind}
    assert len(by_kind[CandidateKind.BASELINE]) == 1
    assert len(by_kind[CandidateKind.KALMAN]) == 6
    assert len(by_kind[CandidateKind.ADAPTIVE_FUSION]) == 6
    assert len(by_kind[CandidateKind.FULL]) == 12
    assert len(by_kind[CandidateKind.INTERVAL_OLS]) == 1
    assert len(by_kind[CandidateKind.INTERVAL_HUBER]) == 1
    assert len(candidates) == 27
    assert all(row.gap_fill_source_frames == 0 for row in by_kind[CandidateKind.KALMAN])
    assert all(row.gap_fill_source_frames == 0 for row in by_kind[CandidateKind.ADAPTIVE_FUSION])
    assert (
        metric_runner.canonical_hash([metric_runner._candidate_mapping(row) for row in candidates])
        == "223f40737bcdd986b9b4b17b9943c065b65baa9953da7f5b9c8f05b5530c7eec"
    )


def test_stage_isolated_candidate_grid_has_exact_19_offline_policies() -> None:
    candidates = stage_isolated_candidates()
    by_kind = {kind: [row for row in candidates if row.kind is kind] for kind in CandidateKind}

    assert len(candidates) == 19
    assert len(by_kind[CandidateKind.BASELINE]) == 1
    assert len(by_kind[CandidateKind.KALMAN]) == 6
    assert len(by_kind[CandidateKind.FULL]) == 12
    assert not by_kind[CandidateKind.ADAPTIVE_FUSION]
    assert not by_kind[CandidateKind.INTERVAL_OLS]
    assert not by_kind[CandidateKind.INTERVAL_HUBER]
    assert {row.speed_source_policy for row in by_kind[CandidateKind.BASELINE]} == {"raw_position"}
    assert {row.speed_source_policy for row in by_kind[CandidateKind.KALMAN]} == {
        "filtered_velocity"
    }
    assert {row.speed_source_policy for row in by_kind[CandidateKind.FULL]} == {
        "reconstructed_position"
    }
    assert sum(row.gap_fill_source_frames == 0 for row in by_kind[CandidateKind.FULL]) == 6
    assert sum(row.gap_fill_source_frames == 3 for row in by_kind[CandidateKind.FULL]) == 6


def test_h4_constant_acceleration_engages_only_frozen_primary() -> None:
    primary = "kalman_filtered_velocity_q0.20_zero"
    config = SimpleNamespace(
        kalman_motion_model="constant_acceleration_existing_v1",
        primary_candidate_id=primary,
    )
    models = {
        candidate.candidate_id: metric_runner._candidate_kalman_motion_model(config, candidate)
        for candidate in stage_isolated_candidates()
    }

    assert len(models) == 19
    assert models[primary] == "constant_acceleration_existing_v1"
    assert {
        candidate_id
        for candidate_id, motion_model in models.items()
        if motion_model == "constant_acceleration_existing_v1"
    } == {primary}
    assert all(
        motion_model == "constant_velocity"
        for candidate_id, motion_model in models.items()
        if candidate_id != primary
    )


def test_h2_control_parity_blocks_drift_and_unchanged_h4_primary() -> None:
    primary = "kalman_filtered_velocity_q0.20_zero"
    controls = {
        candidate.candidate_id: {
            "prediction_signature_hash": "1" * 64,
            "uncertainty_signature_hash": "2" * 64,
            "pre_gate_nis_scale1_signature_hash": "3" * 64,
        }
        for candidate in stage_isolated_candidates()
        if candidate.candidate_id != primary
    }
    expected = {
        "primary_candidate_id": primary,
        "h2_primary_prediction_signature_hash": "4" * 64,
        "controls": controls,
    }
    prediction = {candidate_id: "1" * 64 for candidate_id in controls}
    prediction[primary] = "4" * 64
    uncertainty = {candidate_id: "2" * 64 for candidate_id in controls}
    pre_nis = {
        candidate_id: {"applicable": False, "reason": "not_applicable"} for candidate_id in controls
    }
    expected_with_nis = {
        **expected,
        "controls": {
            candidate_id: {
                **signatures,
                "pre_gate_nis_scale1_signature_hash": metric_runner._pre_nis_scale_one_signature(
                    pre_nis[candidate_id]
                ),
            }
            for candidate_id, signatures in controls.items()
        },
    }

    unchanged = metric_runner._evaluate_h2_control_parity(
        expected_with_nis,
        candidates=stage_isolated_candidates(),
        prediction_signatures=prediction,
        uncertainty_signatures=uncertainty,
        pre_nis_by_candidate=pre_nis,
    )
    assert unchanged["passed"] is False
    assert unchanged["admission_reasons"] == ["h2_primary_prediction_unchanged"]

    prediction[primary] = "5" * 64
    prediction["baseline_regression"] = "9" * 64
    drifted = metric_runner._evaluate_h2_control_parity(
        expected_with_nis,
        candidates=stage_isolated_candidates(),
        prediction_signatures=prediction,
        uncertainty_signatures=uncertainty,
        pre_nis_by_candidate=pre_nis,
    )
    assert drifted["passed"] is False
    assert drifted["admission_reasons"] == ["h2_control_prediction_signature_mismatch"]
    assert drifted["control_mismatches"] == {"baseline_regression": ["prediction_signature_hash"]}
    ledger = select_development_recommendation(
        (
            _evaluation("baseline_regression", mae=3.0, rmse=4.0),
            _evaluation(primary, mae=2.0, rmse=3.0),
        ),
        {primary: _passing_h3_nis()},
        candidate_definitions=stage_isolated_candidates(),
        primary_candidate_id=primary,
        stratified_metrics=_h3_stratified_metrics(primary),
        primary_precondition_reasons=tuple(drifted["admission_reasons"]),
    )
    primary_admission = next(
        row for row in ledger["candidate_admission"] if row["candidate_id"] == primary
    )
    assert primary_admission["admitted"] is False
    assert "h2_control_prediction_signature_mismatch" in primary_admission["reasons"]
    assert ledger["may_trigger_set03"] is False


def test_interval_prediction_keeps_fixed_denominator_and_rejects_nonunique_lanes() -> None:
    queue = _queue(3)
    rows = (
        *_window_rows(1, 0, lane_id="1"),
        *_window_rows(2, 20, lane_id=None),
        *_window_rows(3, 40, lane_id="1"),
    )
    rows = tuple(
        replace(row, lane_id=None if row.frame_index == 40 else row.lane_id) for row in rows
    )
    candidate = next(
        row for row in development_candidates() if row.kind is CandidateKind.INTERVAL_OLS
    )

    predictions = predict_interval_candidate(
        queue,
        rows,
        candidate=candidate,
        lane_affines={"1": (2.0, 3.0)},
        point_calibration_hash=_POINT_HASH,
    )

    assert len(predictions) == 3
    assert [row.measurement_id for row in predictions] == ["m1", "m2", "m3"]
    assert predictions[0].status == "success"
    assert predictions[0].calibrated_speed_kmh == pytest.approx(
        predictions[0].raw_speed_kmh * 2.0 + 3.0
    )
    assert predictions[0].point_calibration_hash == _POINT_HASH
    assert predictions[1].status == "rejected"
    assert predictions[1].reason == "unknown_lane"
    assert predictions[2].status == "rejected"
    assert predictions[2].reason == "mixed_lane"


def test_profile_aggregation_uses_uncalibrated_speed_and_rejects_unfrozen_lane() -> None:
    queue = _queue(2)
    observations = (
        *_window_rows(1, 0, lane_id="1"),
        *_window_rows(2, 20, lane_id="9"),
    )
    candidate = DevelopmentCandidate(
        candidate_id="baseline_regression",
        kind=CandidateKind.BASELINE,
        q_low=0.05,
        velocity_initialization="zero",
        gap_fill_source_frames=0,
    )
    reports = [
        {
            "frame_index": frame_index,
            "active_tracks": [
                {
                    "tracker_id": 1,
                    "lane_id": "1",
                    "physics_valid": True,
                    "uncalibrated_speed_kmh": raw,
                    "speed_kmh": 999.0,
                    "speed_calibration_applied": True,
                    "point_calibration_hash": _POINT_HASH,
                },
                {
                    "tracker_id": 2,
                    "lane_id": "9",
                    "physics_valid": True,
                    "uncalibrated_speed_kmh": 20.0,
                    "speed_kmh": 23.0,
                    "speed_calibration_applied": True,
                    "point_calibration_hash": _POINT_HASH,
                },
            ],
        }
        for frame_index, raw in ((0, 10.0), (1, 14.0))
    ]

    predictions = aggregate_profile_predictions(
        queue,
        observations,
        reports,
        candidate=candidate,
        lane_affines={"1": (2.0, 3.0)},
        point_calibration_hash=_POINT_HASH,
    )

    assert len(predictions) == 2
    assert predictions[0].raw_speed_kmh == pytest.approx(12.0)
    assert predictions[0].calibrated_speed_kmh == pytest.approx(27.0)
    assert predictions[1].status == "rejected"
    assert predictions[1].reason == "unfrozen_lane"


def test_stage_profile_aggregation_requires_lineage_and_counts_selected_sources() -> None:
    queue = _queue(1)
    observations = _window_rows(1, 0, lane_id="1")
    candidate = next(
        row for row in stage_isolated_candidates() if row.kind is CandidateKind.BASELINE
    )

    def report(frame_index: int, raw_speed: float, source: str) -> dict[str, object]:
        calibrated_speed = raw_speed + 3.0
        return {
            "frame_index": frame_index,
            "active_tracks": [
                {
                    "tracker_id": 1,
                    "lane_id": "1",
                    "physics_valid": True,
                    "raw_position_speed_kmh": raw_speed,
                    "filtered_velocity_speed_kmh": None,
                    "reconstructed_position_speed_kmh": None,
                    "final_speed_kmh": calibrated_speed,
                    "speed_kmh": calibrated_speed,
                    "metric_speed_source": source,
                    "metric_lineage_valid": True,
                    "metric_lineage_rejection_reason": None,
                    "speed_window_frame_start": 0,
                    "speed_window_frame_end": frame_index + 1,
                    "speed_window_duration_s": (frame_index + 1) / 30.15,
                    "uncalibrated_speed_kmh": raw_speed,
                    "speed_uncertainty_kmh": raw_speed / 10.0,
                    "speed_calibration_applied": True,
                    "point_calibration_hash": _POINT_HASH,
                }
            ],
        }

    prediction = aggregate_profile_predictions(
        queue,
        observations,
        (report(0, 10.0, "raw_position"), report(1, 14.0, "raw_position")),
        candidate=candidate,
        lane_affines={"1": (1.0, 3.0)},
        point_calibration_hash=_POINT_HASH,
    )[0]
    invalid = aggregate_profile_predictions(
        queue,
        observations,
        (report(0, 10.0, "filtered_velocity"),),
        candidate=candidate,
        lane_affines={"1": (1.0, 3.0)},
        point_calibration_hash=_POINT_HASH,
    )[0]

    assert prediction.status == "success"
    assert prediction.raw_speed_kmh == pytest.approx(12.0)
    assert prediction.speed_uncertainty_kmh == pytest.approx(1.2)
    assert prediction.uncertainty_status == "success"
    assert prediction.uncertainty_reason is None
    assert prediction.speed_source_counts == {"raw_position": 2}
    assert invalid.status == "failed"
    assert invalid.reason == "invalid_metric_speed_lineage"


@pytest.mark.parametrize(
    ("field_name", "value"),
    (
        ("metric_lineage_valid", False),
        ("metric_lineage_rejection_reason", "missing_source_speed"),
        ("speed_kmh", 999.0),
        ("final_speed_kmh", 999.0),
        ("speed_window_frame_end", 0),
    ),
)
def test_stage_profile_aggregation_fails_closed_for_tampered_lineage(
    field_name: str,
    value: object,
) -> None:
    queue = _queue(1)
    observations = _window_rows(1, 0, lane_id="1")
    candidate = next(
        row for row in stage_isolated_candidates() if row.kind is CandidateKind.BASELINE
    )
    track = {
        "tracker_id": 1,
        "lane_id": "1",
        "physics_valid": True,
        "raw_position_speed_kmh": 10.0,
        "filtered_velocity_speed_kmh": None,
        "reconstructed_position_speed_kmh": None,
        "final_speed_kmh": 13.0,
        "speed_kmh": 13.0,
        "metric_speed_source": "raw_position",
        "metric_lineage_valid": True,
        "metric_lineage_rejection_reason": None,
        "speed_window_frame_start": 0,
        "speed_window_frame_end": 1,
        "speed_window_duration_s": 1 / 30.15,
        "uncalibrated_speed_kmh": 10.0,
        "speed_uncertainty_kmh": 1.0,
        "speed_calibration_applied": True,
        "point_calibration_hash": _POINT_HASH,
    }
    track[field_name] = value

    prediction = aggregate_profile_predictions(
        queue,
        observations,
        ({"frame_index": 0, "active_tracks": [track]},),
        candidate=candidate,
        lane_affines={"1": (1.0, 3.0)},
        point_calibration_hash=_POINT_HASH,
    )[0]

    assert prediction.status == "failed"
    assert prediction.reason == "invalid_metric_speed_lineage"


@pytest.mark.parametrize(
    "missing_field",
    ("speed_calibration_applied", "uncalibrated_speed_kmh", "metric_lineage_valid"),
)
def test_stage_profile_bad_physics_valid_frame_fails_the_event(
    missing_field: str,
) -> None:
    queue = _queue(1)
    observations = _window_rows(1, 0, lane_id="1")
    candidate = next(
        row for row in stage_isolated_candidates() if row.kind is CandidateKind.BASELINE
    )

    def track(frame_index: int) -> dict[str, object]:
        raw_speed = 10.0 + frame_index
        return {
            "tracker_id": 1,
            "lane_id": "1",
            "physics_valid": True,
            "raw_position_speed_kmh": raw_speed,
            "filtered_velocity_speed_kmh": None,
            "reconstructed_position_speed_kmh": None,
            "final_speed_kmh": raw_speed,
            "speed_kmh": raw_speed,
            "metric_speed_source": "raw_position",
            "metric_lineage_valid": True,
            "metric_lineage_rejection_reason": None,
            "speed_window_frame_start": frame_index,
            "speed_window_frame_end": frame_index + 1,
            "speed_window_duration_s": 1 / 30.15,
            "uncalibrated_speed_kmh": raw_speed,
            "speed_uncertainty_kmh": 1.0,
            "speed_calibration_applied": True,
            "point_calibration_hash": _POINT_HASH,
        }

    good = track(0)
    bad = track(1)
    bad.pop(missing_field)
    prediction = aggregate_profile_predictions(
        queue,
        observations,
        (
            {"frame_index": 0, "active_tracks": [good]},
            {"frame_index": 1, "active_tracks": [bad]},
        ),
        candidate=candidate,
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash=_POINT_HASH,
    )[0]

    assert prediction.status == "failed"
    assert prediction.reason == "invalid_metric_speed_lineage"


def test_stage_uncertainty_failure_does_not_remove_point_prediction() -> None:
    queue = _queue(1)
    observations = _window_rows(1, 0, lane_id="1")
    candidate = next(
        row for row in stage_isolated_candidates() if row.kind is CandidateKind.BASELINE
    )

    def track(frame_index: int, uncertainty: float | None) -> dict[str, object]:
        raw_speed = 10.0 + 4.0 * frame_index
        return {
            "tracker_id": 1,
            "lane_id": "1",
            "physics_valid": True,
            "raw_position_speed_kmh": raw_speed,
            "filtered_velocity_speed_kmh": None,
            "reconstructed_position_speed_kmh": None,
            "final_speed_kmh": raw_speed,
            "speed_kmh": raw_speed,
            "metric_speed_source": "raw_position",
            "metric_lineage_valid": True,
            "metric_lineage_rejection_reason": None,
            "speed_window_frame_start": frame_index,
            "speed_window_frame_end": frame_index + 1,
            "speed_window_duration_s": 1 / 30.15,
            "uncalibrated_speed_kmh": raw_speed,
            "speed_uncertainty_kmh": uncertainty,
            "speed_calibration_applied": True,
            "point_calibration_hash": _POINT_HASH,
        }

    prediction = aggregate_profile_predictions(
        queue,
        observations,
        (
            {"frame_index": 0, "active_tracks": [track(0, 1.0)]},
            {"frame_index": 1, "active_tracks": [track(1, None)]},
        ),
        candidate=candidate,
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash=_POINT_HASH,
    )[0]

    assert prediction.status == "success"
    assert prediction.raw_speed_kmh == pytest.approx(12.0)
    assert prediction.speed_uncertainty_kmh is None
    assert prediction.uncertainty_status == "failed"
    assert prediction.uncertainty_reason == "missing_frame_uncertainty"


def test_prediction_contract_rejects_duplicate_or_missing_queue_records() -> None:
    queue = _queue(2)
    row = DevelopmentPrediction.success(
        candidate_id="interval_ols",
        window=queue.eligible_windows[0],
        lane_id="1",
        raw_speed_kmh=10.0,
        calibrated_speed_kmh=12.0,
        point_calibration_hash=_POINT_HASH,
    )

    with pytest.raises(ValueError, match="exactly one record per queue measurement"):
        DevelopmentPrediction.validate_complete(queue, (row, row))


def test_oof_calibration_excludes_held_out_and_purged_events_and_uses_v2_lane() -> None:
    event_times = (10.0, 55.1, 65.0, 90.0, 125.0, 150.0, 185.0, 210.0)
    queue = _queue_at_times(event_times)
    observations = tuple(
        _single_observation(window, lane_id="1") for window in queue.eligible_windows
    )
    predictions = tuple(
        DevelopmentPrediction.success(
            candidate_id="interval_ols",
            window=window,
            lane_id="1",
            raw_speed_kmh=10.0 + index,
            calibrated_speed_kmh=1000.0,
            point_calibration_hash=_POINT_HASH,
        )
        for index, window in enumerate(queue.eligible_windows)
    )
    truths = tuple(
        _truth(
            window,
            gt_speed_kmh=20.0 + index,
            lane_id="truth-lane-must-not-be-used",
        )
        for index, window in enumerate(queue.eligible_windows)
    )

    result = evaluate_oof_candidate(queue, predictions, observations, truths)

    assert len(result.oof_predictions) == len(event_times)
    d1 = next(fold for fold in result.folds if fold.validation_block == "D1")
    assert set(d1.validation_measurement_ids) == {"m3", "m4"}
    assert not set(d1.validation_measurement_ids) & set(d1.training_measurement_ids)
    assert "m2" not in d1.training_measurement_ids  # 55 s is purged before D1.
    assert result.resubstitution_diagnostic["selection_eligible"] is False
    assert result.pooled_metrics["denominator"] == len(event_times)
    assert result.pooled_metrics["n"] == len(event_times)


def test_oof_projects_truth_superset_and_rejects_duplicate_or_missing_queue_truth() -> None:
    event_times = (10.0, 20.0, 70.0, 80.0, 130.0, 140.0, 190.0, 200.0)
    queue = _queue_at_times(event_times)
    observations = tuple(
        _single_observation(window, lane_id="1") for window in queue.eligible_windows
    )
    predictions = tuple(
        DevelopmentPrediction.success(
            candidate_id="interval_ols",
            window=window,
            lane_id="1",
            raw_speed_kmh=10.0 + index,
            calibrated_speed_kmh=20.0 + index,
            point_calibration_hash=_POINT_HASH,
        )
        for index, window in enumerate(queue.eligible_windows)
    )
    truths = tuple(
        _truth(window, gt_speed_kmh=20.0 + index, lane_id="truth-lane")
        for index, window in enumerate(queue.eligible_windows)
    )
    outside = FrozenAssociationWindow(
        dataset_id="utfpr",
        clip="Set01_video01.h264",
        camera_id="utfpr_set01",
        measurement_id="outside_queue",
        frame_start=1,
        frame_end=1,
        tracker_id=99,
        component_id=99,
    )

    result = evaluate_oof_candidate(
        queue,
        predictions,
        observations,
        (*truths, _truth(outside, gt_speed_kmh=30.0, lane_id="truth-only")),
    )

    assert {row.measurement_id for row in result.oof_predictions} == {
        window.measurement_id for window in queue.eligible_windows
    }
    with pytest.raises(ValueError, match="duplicate OOF truth"):
        evaluate_oof_candidate(queue, predictions, observations, (*truths, truths[0]))
    with pytest.raises(ValueError, match="missing fixed-queue truth"):
        evaluate_oof_candidate(queue, predictions, observations, truths[:-1])


def test_stage_scoring_uses_frozen_affine_without_candidate_specific_refit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = _queue(2)
    truths = tuple(
        _truth(window, gt_speed_kmh=20.0 + index, lane_id="1")
        for index, window in enumerate(queue.eligible_windows)
    )
    predictions = tuple(
        DevelopmentPrediction.success(
            candidate_id="baseline_regression",
            window=window,
            lane_id="1",
            raw_speed_kmh=100.0,
            calibrated_speed_kmh=truths[index].gt_speed_kmh + 1.0,
            point_calibration_hash=_POINT_HASH,
            speed_source_counts={"raw_position": 1},
        )
        for index, window in enumerate(queue.eligible_windows)
    )
    monkeypatch.setattr(
        metric_runner,
        "_fit_oof_affine",
        lambda *_args, **_kwargs: pytest.fail("stage scoring refit the lane affine"),
    )

    result = metric_runner.evaluate_frozen_calibration_candidate(
        queue,
        predictions,
        truths,
    )

    assert result.pooled_metrics["mae_kmh"] == pytest.approx(1.0)
    assert result.pooled_metrics["rmse_kmh"] == pytest.approx(1.0)
    assert result.pooled_metrics["coverage"] == 1.0
    assert result.folds == ()


def test_only_full_profile_aggregates_connected_child_tracklet_speed() -> None:
    queue = _queue(1)
    observations = _window_rows(1, 0, lane_id="1")
    reports = [
        {
            "frame_index": frame_index,
            "active_tracks": [
                {
                    "tracker_id": 101,
                    "tracklet_parent_id": 1,
                    "lane_id": "1",
                    "physics_valid": True,
                    "uncalibrated_speed_kmh": raw_speed,
                    "speed_calibration_applied": True,
                    "point_calibration_hash": _POINT_HASH,
                }
            ],
        }
        for frame_index, raw_speed in ((0, 10.0), (1, 14.0))
    ]
    full = next(
        row
        for row in development_candidates()
        if row.kind is CandidateKind.FULL
        and row.q_low == 0.05
        and row.velocity_initialization == "zero"
        and row.gap_fill_source_frames == 0
    )
    baseline = next(row for row in development_candidates() if row.kind is CandidateKind.BASELINE)

    full_prediction = aggregate_profile_predictions(
        queue,
        observations,
        reports,
        candidate=full,
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash=_POINT_HASH,
    )[0]
    baseline_prediction = aggregate_profile_predictions(
        queue,
        observations,
        reports,
        candidate=baseline,
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash=_POINT_HASH,
    )[0]

    assert full_prediction.status == "success"
    assert full_prediction.raw_speed_kmh == pytest.approx(12.0)
    assert baseline_prediction.status == "rejected"
    assert baseline_prediction.reason == "no_valid_raw_speed_in_window"


@pytest.mark.parametrize("conflicting_lane", [None, "2"])
def test_full_profile_rejects_mixed_connected_child_lane_after_partial_collection(
    conflicting_lane: str | None,
) -> None:
    queue = _queue(1)
    observations = _window_rows(1, 0, lane_id="1")
    full = next(
        row
        for row in development_candidates()
        if row.kind is CandidateKind.FULL
        and row.q_low == 0.05
        and row.velocity_initialization == "zero"
        and row.gap_fill_source_frames == 0
    )
    reports = [
        {
            "frame_index": 0,
            "active_tracks": [
                {
                    "tracker_id": 101,
                    "tracklet_parent_id": 1,
                    "lane_id": "1",
                    "physics_valid": True,
                    "uncalibrated_speed_kmh": 10.0,
                    "speed_calibration_applied": True,
                    "point_calibration_hash": _POINT_HASH,
                }
            ],
        },
        {
            "frame_index": 1,
            "active_tracks": [
                {
                    "tracker_id": 101,
                    "tracklet_parent_id": 1,
                    "lane_id": conflicting_lane,
                    "physics_valid": True,
                    "uncalibrated_speed_kmh": 14.0,
                    "speed_calibration_applied": True,
                    "point_calibration_hash": _POINT_HASH,
                }
            ],
        },
    ]

    prediction = aggregate_profile_predictions(
        queue,
        observations,
        reports,
        candidate=full,
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash=_POINT_HASH,
    )[0]

    assert prediction.status == "rejected"
    assert prediction.reason == "mixed_connected_lane"
    assert prediction.raw_speed_kmh is None


def test_selection_uses_oof_only_and_enforces_profile_nis_and_each_block() -> None:
    baseline = _evaluation("baseline_regression", mae=2.0, rmse=3.0)
    misleading_full = _evaluation(
        "full_q0.05_zero_gap0",
        mae=2.1,
        rmse=3.1,
        resubstitution_mae=0.01,
    )
    better_kalman = _evaluation("kalman_q0.05_zero", mae=1.0, rmse=2.0)
    diagnostics = {
        "baseline_regression": {"applicable": False, "reason": "not_applicable"},
        "full_q0.05_zero_gap0": _passing_nis(),
        "kalman_q0.05_zero": {
            "applicable": True,
            "admission_scale": 1.0,
            "scales": {"1": {"mean": 2.0, "p95": 6.1, "above_9_21_ratio": 0.0}},
        },
    }

    ledger = select_development_recommendation(
        (baseline, misleading_full, better_kalman),
        diagnostics,
    )

    assert ledger["existing_formal_selection"] == "baseline_regression"
    assert ledger["development_recommendation"] == "baseline_regression"
    by_id = {row["candidate_id"]: row for row in ledger["candidate_admission"]}
    assert "paired_mae_not_better" in by_id["full_q0.05_zero_gap0"]["reasons"]
    assert "nis_p95_above_5_99" in by_id["kalman_q0.05_zero"]["reasons"]
    assert ledger["selection_basis"] == "baseline_candidate_paired_success_with_fixed_denominator"


def test_directional_selection_uses_only_frozen_primary_or_baseline() -> None:
    primary_candidate_id = "kalman_filtered_velocity_q0.20_zero"
    alternate_candidate_id = "kalman_filtered_velocity_q0.05_zero"
    primary_nis = _passing_h3_nis()
    evaluations = (
        _evaluation("baseline_regression", mae=3.0, rmse=4.0),
        _evaluation(primary_candidate_id, mae=2.0, rmse=3.0),
        _evaluation(alternate_candidate_id, mae=1.0, rmse=2.0),
    )
    diagnostics = {
        "baseline_regression": {"applicable": False, "reason": "not_applicable"},
        primary_candidate_id: primary_nis,
        alternate_candidate_id: _passing_nis(),
    }

    ledger = select_development_recommendation(
        evaluations,
        diagnostics,
        candidate_definitions=stage_isolated_candidates(),
        primary_candidate_id=primary_candidate_id,
        stratified_metrics=_h3_stratified_metrics(primary_candidate_id),
    )

    assert ledger["primary_candidate_id"] == primary_candidate_id
    assert ledger["development_recommendation"] == primary_candidate_id
    assert ledger["may_trigger_set03"] is True

    primary_nis["scales"]["1"]["sample_count"] = 2160
    rejected_ledger = select_development_recommendation(
        evaluations,
        diagnostics,
        candidate_definitions=stage_isolated_candidates(),
        primary_candidate_id=primary_candidate_id,
        stratified_metrics=_h3_stratified_metrics(primary_candidate_id),
    )

    assert rejected_ledger["development_recommendation"] == "baseline_regression"
    assert rejected_ledger["may_trigger_set03"] is False
    primary_admission = next(
        row
        for row in rejected_ledger["candidate_admission"]
        if row["candidate_id"] == primary_candidate_id
    )
    assert "nis_sample_count_not_2161" in primary_admission["reasons"]


def test_directional_selection_rejects_primary_with_71_of_72_successes() -> None:
    primary_candidate_id = "kalman_filtered_velocity_q0.20_zero"
    primary_rows = list(_evaluation(primary_candidate_id, mae=2.0, rmse=3.0).oof_predictions)
    primary_rows[-1] = replace(
        primary_rows[-1],
        status="rejected",
        reason="no_prediction",
        raw_speed_kmh=None,
        predicted_speed_kmh=None,
        signed_error_kmh=None,
    )

    ledger = select_development_recommendation(
        (
            _evaluation("baseline_regression", mae=3.0, rmse=4.0),
            _evaluation_from_measurements(primary_candidate_id, tuple(primary_rows)),
        ),
        {
            "baseline_regression": {"applicable": False, "reason": "not_applicable"},
            primary_candidate_id: _passing_h3_nis(),
        },
        candidate_definitions=stage_isolated_candidates(),
        primary_candidate_id=primary_candidate_id,
        stratified_metrics=_h3_stratified_metrics(primary_candidate_id),
    )

    assert ledger["development_recommendation"] == "baseline_regression"
    admission = next(
        row for row in ledger["candidate_admission"] if row["candidate_id"] == primary_candidate_id
    )
    assert "primary_success_count_not_72" in admission["reasons"]


@pytest.mark.parametrize(
    ("degraded_dimension", "expected_reason"),
    (
        ("lane_id", "lane_1_degraded"),
        ("track_age", "mature_track_age_degraded"),
    ),
)
def test_directional_selection_rejects_degraded_preregistered_stratum(
    degraded_dimension: str,
    expected_reason: str,
) -> None:
    primary_candidate_id = "kalman_filtered_velocity_q0.20_zero"

    ledger = select_development_recommendation(
        (
            _evaluation("baseline_regression", mae=3.0, rmse=4.0),
            _evaluation(primary_candidate_id, mae=2.0, rmse=3.0),
        ),
        {
            "baseline_regression": {"applicable": False, "reason": "not_applicable"},
            primary_candidate_id: _passing_h3_nis(),
        },
        candidate_definitions=stage_isolated_candidates(),
        primary_candidate_id=primary_candidate_id,
        stratified_metrics=_h3_stratified_metrics(
            primary_candidate_id,
            degraded_dimension=degraded_dimension,
        ),
    )

    assert ledger["development_recommendation"] == "baseline_regression"
    admission = next(
        row for row in ledger["candidate_admission"] if row["candidate_id"] == primary_candidate_id
    )
    assert expected_reason in admission["reasons"]


def test_selection_keeps_interval_estimators_outside_preregistered_admission() -> None:
    baseline = _evaluation("baseline_regression", mae=2.0, rmse=3.0)
    interval = _evaluation("interval_ols", mae=0.5, rmse=1.0)

    ledger = select_development_recommendation(
        (baseline, interval),
        {
            "baseline_regression": {"applicable": False, "reason": "not_applicable"},
            "interval_ols": {"applicable": False, "reason": "not_applicable"},
        },
    )

    assert ledger["development_recommendation"] == "baseline_regression"
    by_id = {row["candidate_id"]: row for row in ledger["candidate_admission"]}
    assert by_id["interval_ols"]["candidate_id"] == "interval_ols"
    assert by_id["interval_ols"]["admitted"] is False
    assert by_id["interval_ols"]["reasons"] == ["outside_preregistered_search_space"]
    assert by_id["interval_ols"]["oof_mae_kmh"] == 0.5
    assert by_id["interval_ols"]["oof_rmse_kmh"] == 1.0
    assert by_id["interval_ols"]["coverage"] == 1.0
    assert by_id["interval_ols"]["paired_n"] == 72


def test_selection_compares_candidate_on_baseline_paired_successes() -> None:
    baseline = _evaluation_from_measurements(
        "baseline_regression",
        (
            _measurement("m1", "D0", 1.0),
            _measurement("m2", "D0", 100.0),
            _measurement("m3", "D0", None),
        ),
    )
    candidate = _evaluation_from_measurements(
        "kalman_q0.05_zero",
        (
            _measurement("m1", "D0", 2.0),
            _measurement("m2", "D0", None),
            _measurement("m3", "D0", 0.0),
        ),
    )

    ledger = select_development_recommendation(
        (baseline, candidate),
        {
            "baseline_regression": {"applicable": False, "reason": "not_applicable"},
            "kalman_q0.05_zero": _passing_nis(),
        },
    )

    admission = next(
        row for row in ledger["candidate_admission"] if row["candidate_id"] == "kalman_q0.05_zero"
    )
    assert candidate.pooled_metrics["mae_kmh"] < baseline.pooled_metrics["mae_kmh"]
    assert admission["paired_n"] == 1
    assert admission["paired_candidate_mae_kmh"] == 2.0
    assert admission["paired_baseline_mae_kmh"] == 1.0
    assert "paired_mae_not_better" in admission["reasons"]
    assert admission["admitted"] is False


def test_selection_records_zero_success_block_without_aborting_grid() -> None:
    baseline_rows = tuple(
        _measurement(f"m{index}", block_id, 2.0)
        for index, block_id in enumerate(("D0", "D1", "D2", "D3"), start=1)
    )
    candidate_rows = tuple(
        _measurement(
            f"m{index}",
            block_id,
            None if block_id == "D2" else 1.0,
        )
        for index, block_id in enumerate(("D0", "D1", "D2", "D3"), start=1)
    )

    ledger = select_development_recommendation(
        (
            _evaluation_from_measurements("baseline_regression", baseline_rows),
            _evaluation_from_measurements("kalman_q0.05_zero", candidate_rows),
        ),
        {
            "baseline_regression": {"applicable": False, "reason": "not_applicable"},
            "kalman_q0.05_zero": _passing_nis(),
        },
    )

    admission = next(
        row for row in ledger["candidate_admission"] if row["candidate_id"] == "kalman_q0.05_zero"
    )
    assert "block_D2_no_success" in admission["reasons"]
    assert admission["admitted"] is False


def test_selection_rejects_swapped_success_ids_with_worse_pooled_error() -> None:
    baseline = _evaluation_from_measurements(
        "baseline_regression",
        (
            _measurement("m1", "D0", 2.0),
            _measurement("m2", "D0", 2.0),
            _measurement("m3", "D0", None),
        ),
    )
    candidate = _evaluation_from_measurements(
        "kalman_q0.05_zero",
        (
            _measurement("m1", "D0", 1.0),
            _measurement("m2", "D0", None),
            _measurement("m3", "D0", 100.0),
        ),
    )

    ledger = select_development_recommendation(
        (baseline, candidate),
        {
            "baseline_regression": {"applicable": False, "reason": "not_applicable"},
            "kalman_q0.05_zero": _passing_nis(),
        },
    )

    admission = next(
        row for row in ledger["candidate_admission"] if row["candidate_id"] == "kalman_q0.05_zero"
    )
    assert admission["paired_candidate_mae_kmh"] < admission["paired_baseline_mae_kmh"]
    assert admission["coverage"] == 2 / 3
    assert "pooled_mae_not_better" in admission["reasons"]
    assert "pooled_rmse_not_better" in admission["reasons"]
    assert admission["admitted"] is False


def test_point_prediction_signature_ignores_uncertainty_lineage() -> None:
    window = _queue(1).eligible_windows[0]
    first = DevelopmentPrediction.success(
        candidate_id="baseline_regression",
        window=window,
        lane_id="1",
        raw_speed_kmh=10.0,
        calibrated_speed_kmh=11.0,
        point_calibration_hash=_POINT_HASH,
        speed_uncertainty_kmh=1.0,
        uncertainty_status="success",
        speed_source_counts={"raw_position": 1},
    )
    changed_uncertainty = replace(
        first,
        speed_uncertainty_kmh=2.0,
        speed_source_counts={"raw_position": 2},
    )

    assert metric_runner._prediction_signature((first,)) == metric_runner._prediction_signature(
        (changed_uncertainty,)
    )
    assert metric_runner._uncertainty_signature((first,)) != metric_runner._uncertainty_signature(
        (changed_uncertainty,)
    )


def test_selection_rejects_candidate_with_invalid_pre_gate_nis() -> None:
    diagnostics = _passing_nis()
    diagnostics["scales"]["1"]["invalid_count"] = 1

    ledger = select_development_recommendation(
        (
            _evaluation("baseline_regression", mae=2.0, rmse=3.0),
            _evaluation("kalman_q0.05_zero", mae=1.0, rmse=2.0),
        ),
        {
            "baseline_regression": {"applicable": False, "reason": "not_applicable"},
            "kalman_q0.05_zero": diagnostics,
        },
    )

    admission = next(
        row for row in ledger["candidate_admission"] if row["candidate_id"] == "kalman_q0.05_zero"
    )
    assert "nis_invalid_observation" in admission["reasons"]
    assert admission["admitted"] is False


def test_nis_is_diagnostic_only_for_kalman_profiles() -> None:
    queue = _queue(1)
    observations = _window_rows(1, 0, lane_id="1")
    interval = next(
        row for row in development_candidates() if row.kind is CandidateKind.INTERVAL_OLS
    )
    kalman = next(row for row in development_candidates() if row.kind is CandidateKind.KALMAN)

    assert build_nis_diagnostics(interval, queue, observations) == {
        "applicable": False,
        "reason": "not_applicable",
    }
    kalman_result = build_nis_diagnostics(kalman, queue, observations)
    assert kalman_result["admission_scale"] == 1.0
    assert set(kalman_result["scales"]) == {"1", "2", "4"}


def test_nis_diagnostics_forwards_directional_multiplier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[float] = []

    def fake_summary(*args: object, **kwargs: object) -> SimpleNamespace:
        captured.append(float(kwargs["parallel_process_noise_multiplier"]))
        return SimpleNamespace(
            sample_count=1,
            invalid_count=0,
            mean=1.0,
            p95=1.0,
            above_9_21_ratio=0.0,
        )

    monkeypatch.setattr(metric_runner, "summarize_pre_gate_nis", fake_summary)
    candidate = next(row for row in stage_isolated_candidates() if row.kind is CandidateKind.KALMAN)

    build_nis_diagnostics(
        candidate,
        _queue(1),
        _window_rows(1, 0, lane_id="1"),
        parallel_process_noise_multiplier=4.0,
    )

    assert captured == [4.0, 4.0, 4.0]


def test_nis_diagnostics_do_not_count_post_window_observations() -> None:
    queue = _queue(1)
    observations = _window_rows(1, 0, lane_id="1")
    candidate = next(row for row in development_candidates() if row.kind is CandidateKind.KALMAN)
    post_window_outlier = replace(
        observations[-1],
        frame_index=16,
        timestamp_s=16 / 30.15,
        world_point_m=(1.0, 1000.0),
    )

    scoped = build_nis_diagnostics(candidate, queue, observations)
    with_outlier = build_nis_diagnostics(candidate, queue, (*observations, post_window_outlier))

    assert with_outlier == scoped
    assert scoped["scales"]["1"]["sample_count"] == 15


def test_post_gate_nis_is_not_applicable_when_kalman_gate_is_disabled() -> None:
    queue = _queue(1)
    candidate = next(row for row in stage_isolated_candidates() if row.kind is CandidateKind.KALMAN)

    assert metric_runner.build_post_gate_nis(candidate, queue, ()) == {
        "applicable": False,
        "reason": "gate_not_enabled",
    }


def test_post_gate_nis_uses_explicit_replay_admission_and_rejection() -> None:
    queue = _queue(1)
    candidate = next(row for row in stage_isolated_candidates() if row.kind is CandidateKind.FULL)
    reports = (
        {
            "frame_index": 1,
            "active_tracks": [
                {
                    "tracker_id": 1,
                    "innovation_nis": 2.0,
                    "metric_nis_gate_status": "admitted",
                    "rejection_reason": "mahalanobis_gate",
                }
            ],
        },
        {
            "frame_index": 2,
            "active_tracks": [
                {
                    "tracker_id": 1,
                    "innovation_nis": 10.0,
                    "metric_nis_gate_status": "rejected",
                    "rejection_reason": None,
                }
            ],
        },
        {
            "frame_index": 16,
            "active_tracks": [
                {
                    "tracker_id": 1,
                    "innovation_nis": 999.0,
                    "metric_nis_gate_status": "admitted",
                    "rejection_reason": None,
                }
            ],
        },
    )

    result = metric_runner.build_post_gate_nis(candidate, queue, reports)

    assert result["admitted"]["sample_count"] == 1
    assert result["admitted"]["mean"] == 2.0
    assert result["rejected"]["sample_count"] == 1
    assert result["rejected"]["mean"] == 10.0


@pytest.mark.parametrize("gate_status", ("unavailable", "unknown"))
def test_post_gate_nis_fails_closed_for_numeric_nis_without_known_gate_status(
    gate_status: str,
) -> None:
    queue = _queue(1)
    candidate = next(row for row in stage_isolated_candidates() if row.kind is CandidateKind.FULL)
    reports = (
        {
            "frame_index": 1,
            "active_tracks": [
                {
                    "tracker_id": 1,
                    "innovation_nis": 2.0,
                    "metric_nis_gate_status": gate_status,
                }
            ],
        },
    )

    with pytest.raises(ValueError, match="gate status"):
        metric_runner.build_post_gate_nis(candidate, queue, reports)


def test_set01_runner_publishes_exact_hashed_outputs_without_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "development.yaml"
    config_path.write_text(_development_config_yaml(), encoding="utf-8")
    payloads = {
        "structure_queue.json": b'{"queue":72}\n',
        "predictions.jsonl": b'{"measurement_id":"m1"}\n',
        "candidate_metrics.json": b'{"metrics":true}\n',
        "block_metrics.json": b'{"blocks":4}\n',
        "stratified_metrics.json": b'{"strata":true}\n',
        "nis_diagnostics.json": b'{"nis":true}\n',
        "ledger.json": b'{"recommendation":"baseline_regression"}\n',
    }
    monkeypatch.setattr(
        metric_runner,
        "_build_development_outputs",
        lambda _config: payloads,
    )
    monkeypatch.setattr(
        metric_runner,
        "repository_provenance",
        lambda *_args, **_kwargs: {
            "git_commit": "b" * 40,
            "git_dirty": True,
            "dependency_lock_hash": "c" * 64,
            "configuration_hash": "d" * 64,
            "dataset_file_hashes": {},
            "command": "set01-command",
            "random_seed": 0,
            "observation_cache_hash": "a" * 64,
        },
    )

    output_dir = run_set01_metric_development(config_path, tmp_path)

    assert {path.name for path in output_dir.iterdir()} == {
        "manifest.json",
        *payloads,
    }
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_id"] == "utfpr"
    assert manifest["set_id"] == "Set01"
    assert manifest["split"] == "dev"
    assert manifest["output_hashes"] == {
        name: hashlib.sha256(content).hexdigest() for name, content in sorted(payloads.items())
    }
    with pytest.raises(FileExistsError):
        run_set01_metric_development(config_path, tmp_path)


def test_set01_manifest_includes_repository_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "development.yaml"
    config_path.write_text(_development_config_yaml(), encoding="utf-8")
    model_path = tmp_path / "yolo11n.pt"
    model_path.write_bytes(b"model")
    payloads = {
        "structure_queue.json": b"{}\n",
        "predictions.jsonl": b"",
        "candidate_metrics.json": b"{}\n",
        "block_metrics.json": b"{}\n",
        "stratified_metrics.json": b"{}\n",
        "nis_diagnostics.json": b"{}\n",
        "ledger.json": b"{}\n",
    }
    monkeypatch.setattr(metric_runner, "_build_development_outputs", lambda _config: payloads)
    captured: dict[str, object] = {}
    provenance = {
        "git_commit": "b" * 40,
        "git_dirty": True,
        "dependency_lock_hash": "c" * 64,
        "configuration_hash": "d" * 64,
        "dataset_file_hashes": {"truth.csv": "e" * 64},
        "command": "set01-command",
        "random_seed": 0,
        "observation_cache_hash": "a" * 64,
    }

    def fake_repository_provenance(
        repo_root: Path,
        *,
        config: object,
        dataset_paths: object,
        model_path: Path | None,
        observation_cache_hash: str,
        command: str,
        random_seed: int,
    ) -> dict[str, object]:
        captured.update(
            {
                "repo_root": repo_root,
                "config": config,
                "dataset_paths": tuple(dataset_paths),
                "model_path": model_path,
                "observation_cache_hash": observation_cache_hash,
                "command": command,
                "random_seed": random_seed,
            }
        )
        return provenance

    monkeypatch.setattr(
        metric_runner,
        "repository_provenance",
        fake_repository_provenance,
        raising=False,
    )

    output_dir = run_set01_metric_development(config_path, tmp_path)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))

    assert {field: manifest[field] for field in provenance} == provenance
    assert captured["config"] == {"config_sha256": manifest["config_sha256"]}
    assert {path.name for path in captured["dataset_paths"]} == {
        "development.yaml",
        "bundle_manifest.json",
        "truth_events.csv",
        "associations.csv",
        "metric_cache_manifest.json",
        "set01_point_calibration.json",
    }
    assert captured["observation_cache_hash"] == "a" * 64
    assert captured["model_path"] == model_path
    assert "ops.evidence.utfpr.metric_development" in str(captured["command"])
    assert captured["random_seed"] == 0


def test_stage_runner_publishes_frozen_lineage_and_separate_nis_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "stage.yaml"
    config_path.write_text(
        _stage_development_config_yaml("f" * 64).replace(
            "  uncertainty_calibration_split: set01_60s_block_oof\n",
            "  uncertainty_calibration_split: set01_60s_block_oof\n"
            "  parallel_process_noise_multiplier: 4.0\n"
            "  primary_candidate_id: kalman_filtered_velocity_q0.20_zero\n",
        ),
        encoding="utf-8",
    )
    payloads = {
        "structure_queue.json": b"{}\n",
        "predictions.jsonl": b"",
        "candidate_metrics.json": b"{}\n",
        "block_metrics.json": b"{}\n",
        "stratified_metrics.json": b"{}\n",
        "nis_pre_gate.json": b'{"pre":true}\n',
        "nis_post_gate.json": b'{"post":true}\n',
        "uncertainty_calibration.json": (
            b'{"artifact_hash":"9999999999999999999999999999999999999999999999999999999999999999"}\n'
        ),
        "lineage_audit.json": b'{"candidates":{}}\n',
        "ledger.json": b'{"may_trigger_set03":false}\n',
    }
    scoped_state = {"git_commit": "b" * 40, "git_dirty": False}
    provenance_kwargs: dict[str, object] = {}

    def fake_repository_provenance(*_args: object, **kwargs: object) -> dict[str, object]:
        provenance_kwargs.update(kwargs)
        return {
            **scoped_state,
            "dependency_lock_hash": "c" * 64,
            "configuration_hash": "d" * 64,
            "dataset_file_hashes": {},
            "command": "stage-command",
            "random_seed": 0,
            "observation_cache_hash": "a" * 64,
        }

    monkeypatch.setattr(
        metric_runner,
        "_h3_scoped_repository_state",
        lambda _config: dict(scoped_state),
    )
    monkeypatch.setattr(
        metric_runner,
        "_verify_local_asset_receipt",
        lambda _config: "e" * 64,
    )
    monkeypatch.setattr(
        metric_runner,
        "_build_development_outputs",
        lambda _config, **_kwargs: payloads,
    )
    monkeypatch.setattr(
        metric_runner,
        "repository_provenance",
        fake_repository_provenance,
    )

    output_dir = run_set01_metric_development(config_path, tmp_path)
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))

    assert {path.name for path in output_dir.iterdir()} == {"manifest.json", *payloads}
    assert manifest["schema_version"] == 2
    assert manifest["candidate_count"] == 19
    assert manifest["parallel_process_noise_multiplier"] == 4.0
    assert manifest["primary_candidate_id"] == "kalman_filtered_velocity_q0.20_zero"
    assert manifest["git_dirty"] is False
    assert provenance_kwargs["repository_state"] == scoped_state
    assert manifest["stage_boundary_contract_hash"] == metric_runner._STAGE_BOUNDARY_CONTRACT_HASH
    assert manifest["local_asset_receipt_sha256"] == "e" * 64
    assert manifest["local_asset_set_hash"] == "f" * 64
    assert manifest["stage"] == "stage_isolated_metric_development"
    ledger = json.loads(payloads["ledger.json"])
    assert ledger["may_trigger_set03"] is False
    assert manifest["may_trigger_set03"] is ledger["may_trigger_set03"]
    assert (
        manifest["pre_gate_nis_hash"] == hashlib.sha256(payloads["nis_pre_gate.json"]).hexdigest()
    )
    assert (
        manifest["post_gate_nis_hash"] == hashlib.sha256(payloads["nis_post_gate.json"]).hexdigest()
    )
    assert manifest["uncertainty_calibration_hash"] == "9" * 64
    assert (
        manifest["uncertainty_calibration_sha256"]
        == hashlib.sha256(payloads["uncertainty_calibration.json"]).hexdigest()
    )
    assert manifest["uncertainty_model_id"] == metric_runner._UNCERTAINTY_MODEL_ID
    assert manifest["uncertainty_formula_hash"] == metric_runner._UNCERTAINTY_FORMULA_HASH
    assert manifest["uncertainty_calibration_split"] == "set01_60s_block_oof"

    h4_config_path = tmp_path / "h4.yaml"
    h4_config_path.write_text(
        _stage_development_config_yaml("f" * 64)
        .replace(
            f"  local_asset_set_hash: {'f' * 64}\n",
            f"  local_asset_set_hash: {'f' * 64}\n"
            "  h2_control_signatures_path: data/tests/utfpr_h2_control_signatures_v1.json\n"
            f'  h2_control_signatures_sha256: "{"8" * 64}"\n'
            f'  h2_control_signatures_hash: "{"7" * 64}"\n',
        )
        .replace(
            "  uncertainty_calibration_split: set01_60s_block_oof\n",
            "  uncertainty_calibration_split: set01_60s_block_oof\n"
            "  kalman_motion_model: constant_acceleration_existing_v1\n"
            f"  motion_model_contract_hash: {metric_runner.KALMAN_MOTION_MODEL_CONTRACT_HASH}\n"
            "  primary_candidate_id: kalman_filtered_velocity_q0.20_zero\n",
        )
        .replace("outputs/set01_stage_isolated_v1", "outputs/set01_h4"),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        metric_runner,
        "_load_h2_control_signatures",
        lambda _config: {
            "primary_candidate_id": "kalman_filtered_velocity_q0.20_zero",
            "h2_primary_prediction_signature_hash": "1" * 64,
            "controls": {},
        },
    )
    h4_output = run_set01_metric_development(h4_config_path, tmp_path)
    h4_manifest = json.loads((h4_output / "manifest.json").read_text(encoding="utf-8"))
    assert h4_manifest["kalman_motion_model"] == "constant_acceleration_existing_v1"
    assert (
        h4_manifest["motion_model_contract_hash"] == metric_runner.KALMAN_MOTION_MODEL_CONTRACT_HASH
    )
    assert h4_manifest["primary_candidate_id"] == "kalman_filtered_velocity_q0.20_zero"
    assert h4_manifest["git_dirty"] is False


@pytest.mark.parametrize(
    "ledger_bytes",
    (
        b"{}\n",
        b'{"may_trigger_set03":"false"}\n',
        b"[]\n",
        b"not-json\n",
    ),
)
def test_stage_ledger_set03_authorization_fails_closed(ledger_bytes: bytes) -> None:
    with pytest.raises(ValueError, match="ledger may_trigger_set03"):
        metric_runner._stage_ledger_may_trigger_set03(ledger_bytes)


def test_directional_runner_rejects_scoped_dirty_git_before_asset_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "stage.yaml"
    config_path.write_text(
        _stage_development_config_yaml("f" * 64).replace(
            "  uncertainty_calibration_split: set01_60s_block_oof\n",
            "  uncertainty_calibration_split: set01_60s_block_oof\n"
            "  parallel_process_noise_multiplier: 4.0\n"
            "  primary_candidate_id: kalman_filtered_velocity_q0.20_zero\n",
        ),
        encoding="utf-8",
    )
    commands: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        commands.append(command)
        stdout = "b" * 40 if command[1:3] == ["rev-parse", "HEAD"] else " M backend/x.py\n"
        return SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        metric_runner,
        "_verify_local_asset_receipt",
        lambda *_args, **_kwargs: pytest.fail("receipt accessed before scoped Git gate"),
    )
    monkeypatch.setattr(
        metric_runner,
        "_build_development_outputs",
        lambda *_args, **_kwargs: pytest.fail("experiment inputs accessed before scoped Git gate"),
    )
    monkeypatch.setattr(
        metric_runner,
        "repository_provenance",
        lambda *_args, **_kwargs: pytest.fail("unscoped provenance reached"),
    )

    with pytest.raises(ValueError, match="scoped Git state is dirty"):
        run_set01_metric_development(config_path, tmp_path)

    status_command = next(command for command in commands if command[1] == "status")
    separator = status_command.index("--")
    pathspecs = status_command[separator + 1 :]
    assert "backend" in pathspecs
    assert "stage.yaml" in pathspecs
    assert "uv.lock" in pathspecs
    assert "pyproject.toml" in pathspecs
    assert all("data/cache" not in pathspec for pathspec in pathspecs)
    assert all(
        f"set0{set_number}" not in " ".join(pathspecs).casefold() for set_number in range(2, 6)
    )


def test_lineage_audit_export_is_deterministic_hash_bound_and_gt_blind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, source_dir, payloads, source_manifest = _prepare_lineage_source_run(tmp_path)
    records = (
        {
            "candidate_id": "baseline_regression",
            "frame_index": 1,
            "timestamp_sec": 0.1,
            "tracker_id": 7,
        },
        {
            "candidate_id": "full_stage_isolated_q0.05_two_point_gap0",
            "frame_index": 2,
            "timestamp_sec": 0.2,
            "tracker_id": 8,
        },
    )
    lineage_bytes = b"".join(metric_runner._json_bytes(record) for record in records)

    def fake_build(_config: object, **kwargs: object) -> dict[str, bytes]:
        assert kwargs["include_lineage_records"] is True
        return {**payloads, "lineage_records.jsonl": lineage_bytes}

    monkeypatch.setattr(metric_runner, "_build_development_outputs", fake_build)
    monkeypatch.setattr(metric_runner, "_verify_local_asset_receipt", lambda _config: "e" * 64)
    monkeypatch.setattr(
        metric_runner,
        "repository_provenance",
        lambda *_args, **_kwargs: {"git_commit": "b" * 40, "git_dirty": True},
    )

    output_one_path = _lineage_audit_output(tmp_path, "audit-one")
    output_two_path = _lineage_audit_output(tmp_path, "audit-two")
    output_one = metric_development.export_set01_lineage_audit(
        config_path,
        tmp_path,
        output_one_path,
    )
    output_two = metric_development.export_set01_lineage_audit(
        config_path,
        tmp_path,
        output_two_path,
    )

    assert {path.name for path in output_one.iterdir()} == {
        "lineage_records.jsonl",
        "manifest.json",
    }
    assert (output_one / "lineage_records.jsonl").read_bytes() == lineage_bytes
    assert (output_one / "lineage_records.jsonl").read_bytes() == (
        output_two / "lineage_records.jsonl"
    ).read_bytes()
    assert (output_one / "manifest.json").read_bytes() == (
        output_two / "manifest.json"
    ).read_bytes()
    manifest = json.loads((output_one / "manifest.json").read_bytes())
    assert manifest["schema_version"] == 1
    assert manifest["artifact_kind"] == "utfpr_set01_metric_lineage_audit"
    assert manifest["dataset_id"] == "utfpr"
    assert manifest["set_id"] == "Set01"
    assert manifest["split"] == "dev"
    assert manifest["candidate_count"] == 19
    assert manifest["lineage_record_count"] == 2
    assert manifest["config_sha256"] == hashlib.sha256(config_path.read_bytes()).hexdigest()
    assert manifest["observation_cache_hash"] == "a" * 64
    assert manifest["point_calibration_hash"] == "a" * 64
    assert manifest["speed_lineage_schema_version"] == 1
    assert manifest["stage_boundary_contract_hash"] == metric_runner._STAGE_BOUNDARY_CONTRACT_HASH
    assert manifest["candidate_grid_hash"] == metric_runner.canonical_hash(
        [metric_runner._stage_candidate_mapping(row) for row in stage_isolated_candidates()]
    )
    assert manifest["lineage_records_sha256"] == hashlib.sha256(lineage_bytes).hexdigest()
    assert (
        manifest["source_manifest_sha256"]
        == hashlib.sha256((source_dir / "manifest.json").read_bytes()).hexdigest()
    )
    assert manifest["source_output_hashes_canonical_hash"] == metric_runner.canonical_hash(
        source_manifest["output_hashes"]
    )
    assert manifest["source_outputs_reproduced"] is True
    assert manifest["alters_frozen_selection"] is False
    assert manifest["requires_set03_revalidation"] is False
    assert manifest["git_commit"] == "b" * 40
    assert manifest["git_dirty"] is True
    assert "created_at" not in manifest
    assert set(manifest["candidate_records"]) == {
        candidate.candidate_id for candidate in stage_isolated_candidates()
    }
    assert manifest["candidate_records"]["baseline_regression"] == {
        "lineage_record_count": 1,
        "lineage_records_sha256": hashlib.sha256(metric_runner._json_bytes(records[0])).hexdigest(),
    }


def test_lineage_audit_export_rejects_source_and_reproduction_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, source_dir, payloads, source_manifest = _prepare_lineage_source_run(tmp_path)
    monkeypatch.setattr(metric_runner, "_verify_local_asset_receipt", lambda _config: "e" * 64)
    drifted_manifest = {**source_manifest, "observation_cache_hash": "9" * 64}
    (source_dir / "manifest.json").write_bytes(metric_runner._json_bytes(drifted_manifest))
    monkeypatch.setattr(
        metric_runner,
        "_build_development_outputs",
        lambda *_args, **_kwargs: pytest.fail("build ran before source validation"),
    )

    source_drift_output = _lineage_audit_output(tmp_path, "audit-source-drift")
    with pytest.raises(ValueError, match="source manifest.*cache"):
        metric_development.export_set01_lineage_audit(
            config_path,
            tmp_path,
            source_drift_output,
        )
    assert not source_drift_output.exists()

    (source_dir / "manifest.json").write_bytes(metric_runner._json_bytes(source_manifest))
    changed = {**payloads, "ledger.json": b'{"changed":true}\n'}
    monkeypatch.setattr(
        metric_runner,
        "_build_development_outputs",
        lambda *_args, **_kwargs: {**changed, "lineage_records.jsonl": b""},
    )
    code_drift_output = _lineage_audit_output(tmp_path, "audit-code-drift")
    with pytest.raises(ValueError, match="reproduce"):
        metric_development.export_set01_lineage_audit(
            config_path,
            tmp_path,
            code_drift_output,
        )
    assert not code_drift_output.exists()


def test_lineage_audit_export_rejects_existing_directory_or_symlink_without_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, source_dir, _payloads, _manifest = _prepare_lineage_source_run(tmp_path)
    monkeypatch.setattr(
        metric_runner,
        "_build_development_outputs",
        lambda *_args, **_kwargs: pytest.fail("build ran for an existing target"),
    )
    existing = _lineage_audit_output(tmp_path, "audit-existing")
    existing.mkdir()
    symlink = _lineage_audit_output(tmp_path, "audit-symlink")
    symlink.symlink_to(source_dir, target_is_directory=True)

    with pytest.raises(FileExistsError):
        metric_development.export_set01_lineage_audit(config_path, tmp_path, existing)

    original_exists = Path.exists

    def reject_following_final_symlink(path: Path) -> bool:
        if path == symlink:
            pytest.fail("final lineage audit symlink was followed")
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", reject_following_final_symlink)
    with pytest.raises(FileExistsError):
        metric_development.export_set01_lineage_audit(config_path, tmp_path, symlink)


def test_lineage_audit_export_rejects_parent_symlink_before_config_or_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, _source_dir, _payloads, _manifest = _prepare_lineage_source_run(tmp_path)
    trusted_root = _lineage_audit_output(tmp_path, "placeholder").parent
    outside = tmp_path / "outside"
    outside.mkdir()
    alias = trusted_root / "alias"
    alias.symlink_to(outside, target_is_directory=True)
    output = alias / "audit"
    monkeypatch.setattr(
        metric_runner,
        "_load_development_config",
        lambda *_args, **_kwargs: pytest.fail("config loaded before output preflight"),
    )

    with pytest.raises(ValueError, match="symlink"):
        metric_development.export_set01_lineage_audit(config_path, tmp_path, output)
    assert not (outside / "audit").exists()


def test_lineage_audit_export_rejects_output_outside_trusted_root_before_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path, _source_dir, _payloads, _manifest = _prepare_lineage_source_run(tmp_path)
    monkeypatch.setattr(
        metric_runner,
        "_load_development_config",
        lambda *_args, **_kwargs: pytest.fail("config loaded for an untrusted output"),
    )

    with pytest.raises(ValueError, match="data/outputs/evidence/utfpr"):
        metric_development.export_set01_lineage_audit(
            config_path,
            tmp_path,
            tmp_path / "outside-audit",
        )


def test_lineage_records_reject_missing_required_track_field() -> None:
    report = _valid_lineage_report()
    del report["active_tracks"][0]["physics_valid"]

    with pytest.raises(ValueError, match="physics_valid"):
        lineage_audit.build_lineage_records_jsonl({"baseline_regression": (report,)})


@pytest.mark.parametrize(
    ("field_name", "value"),
    (
        ("tracker_id", True),
        ("physics_valid", 1),
        ("metric_lineage_valid", "true"),
        ("reconstructed", None),
        ("speed_calibration_applied", "true"),
    ),
)
def test_lineage_records_reject_invalid_required_track_field_type(
    field_name: str,
    value: object,
) -> None:
    report = _valid_lineage_report()
    report["active_tracks"][0][field_name] = value

    with pytest.raises(TypeError, match=field_name):
        lineage_audit.build_lineage_records_jsonl({"baseline_regression": (report,)})


def test_lineage_audit_cli_does_not_run_normal_metric_development(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "audit"
    monkeypatch.setattr(
        metric_main,
        "run_set01_metric_development",
        lambda *_args: pytest.fail("normal runner was called"),
    )
    monkeypatch.setattr(
        metric_main,
        "export_set01_lineage_audit",
        lambda *_args: output,
        raising=False,
    )

    assert (
        metric_main.main(
            [
                "--config",
                str(tmp_path / "config.yaml"),
                "--repo-root",
                str(tmp_path),
                "--lineage-audit-output",
                str(output),
            ]
        )
        == 0
    )


def test_bundle_model_provenance_is_bound_to_manifest_hash(tmp_path: Path) -> None:
    bundle_manifest = tmp_path / "bundle_manifest.json"
    model_hash = "f" * 64
    bundle_manifest.write_text(
        json.dumps({"model_hash": model_hash}),
        encoding="utf-8",
    )
    expected_sha256 = hashlib.sha256(bundle_manifest.read_bytes()).hexdigest()

    assert metric_runner._bundle_model_provenance(
        bundle_manifest,
        expected_sha256=expected_sha256,
    ) == (
        "yolo11n.pt",
        model_hash,
    )

    bundle_manifest.write_text(
        json.dumps({"model_hash": model_hash, "changed": True}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="changed"):
        metric_runner._bundle_model_provenance(
            bundle_manifest,
            expected_sha256=expected_sha256,
        )

    bundle_manifest.write_text(
        json.dumps({"model_hash": "not-a-sha256"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="model_hash"):
        metric_runner._bundle_model_provenance(bundle_manifest)


def test_point_calibration_path_is_case_insensitive_set01_only(tmp_path: Path) -> None:
    valid_path = tmp_path / "valid.yaml"
    valid_path.write_text(
        _development_config_yaml().replace(
            "set01_point_calibration.json",
            "SeT01_point_calibration.json",
        ),
        encoding="utf-8",
    )
    metric_runner._load_development_config(valid_path, tmp_path)

    invalid_path = tmp_path / "invalid.yaml"
    invalid_path.write_text(
        _development_config_yaml().replace(
            "set01_point_calibration.json",
            "Set03_point_calibration.json",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="point_calibration_path must be bound to Set01"):
        metric_runner._load_development_config(invalid_path, tmp_path)


def test_point_calibration_source_must_match_v2_cache_source_and_geometry() -> None:
    source_hash = "1" * 64
    lanes_hash = "2" * 64
    matrix_hash = "3" * 64
    artifact = {
        "fit_source": {
            "set_id": "Set01",
            "split": "dev",
            "observation_cache_hash": source_hash,
            "lanes_sha256": lanes_hash,
            "matrix_sha256": matrix_hash,
        }
    }
    cache_manifest = {
        "source_observation_cache_hash": source_hash,
        "lanes_sha256": lanes_hash,
        "matrix_sha256": matrix_hash,
        "metric_cache_hash": "9" * 64,
    }

    metric_runner._validate_point_calibration_source(artifact, cache_manifest)

    mismatches = (
        ("set_id", "Other"),
        ("split", "other"),
        ("observation_cache_hash", "4" * 64),
        ("lanes_sha256", "5" * 64),
        ("matrix_sha256", "6" * 64),
    )
    for field_name, value in mismatches:
        changed = {"fit_source": {**artifact["fit_source"], field_name: value}}
        with pytest.raises(ValueError, match="point calibration source differs from metric cache"):
            metric_runner._validate_point_calibration_source(changed, cache_manifest)


def test_stage_config_and_local_asset_receipt_are_hash_bound_and_set_scoped(
    tmp_path: Path,
) -> None:
    asset = tmp_path / "data/cache/evidence/utfpr/Set01/asset.bin"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"set01")
    receipt_path = (
        tmp_path / "data/cache/evidence/local_sync/main_1a31d7c_set01_set03_v1/manifest.json"
    )
    receipt_path.parent.mkdir(parents=True)
    unsigned = {
        "schema_version": 1,
        "actual_file_count": 1,
        "actual_total_bytes": asset.stat().st_size,
        "entries": [
            {
                "relative_path": "data/cache/evidence/utfpr/Set01/asset.bin",
                "size_bytes": asset.stat().st_size,
                "sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
            }
        ],
        "forbidden_reference_strings": ["data/utfpr/Set02/path-string-only"],
    }
    receipt_hash = metric_runner.canonical_hash(unsigned)
    asset_set_hash = metric_runner.canonical_hash(
        {
            "schema_version": 1,
            "actual_file_count": 1,
            "actual_total_bytes": asset.stat().st_size,
            "entries": [
                {
                    "relative_path": "data/cache/evidence/utfpr/Set01/asset.bin",
                    "size_bytes": asset.stat().st_size,
                    "sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
                }
            ],
        }
    )
    receipt_path.write_text(
        json.dumps({**unsigned, "receipt_sha256": receipt_hash}),
        encoding="utf-8",
    )
    config_path = tmp_path / "stage.yaml"
    config_path.write_text(
        _stage_development_config_yaml(asset_set_hash),
        encoding="utf-8",
    )
    config = metric_runner._load_development_config(config_path, tmp_path)

    assert metric_runner._verify_local_asset_receipt(config) == receipt_hash

    assert config.schema_version == 2
    assert config.candidate_protocol_id == "utfpr_stage_isolated_v1"
    assert config.parallel_process_noise_multiplier == 1.0
    assert config.stage_boundary_contract_hash == metric_runner._STAGE_BOUNDARY_CONTRACT_HASH
    assert config.local_asset_set_hash == asset_set_hash

    environment_variant = {
        **unsigned,
        "created_at": "later",
        "target_worktree": "/different/worktree",
        "entries": [
            {
                **unsigned["entries"][0],
                "action": "copied",
                "dataset_role": "Set01",
                "source_worktree": "/different/source",
                "tier": "B",
            }
        ],
    }
    variant_hash = metric_runner.canonical_hash(environment_variant)
    receipt_path.write_text(
        json.dumps({**environment_variant, "receipt_sha256": variant_hash}),
        encoding="utf-8",
    )
    assert metric_runner._verify_local_asset_receipt(config) == variant_hash

    changed_asset = {
        **environment_variant,
        "entries": [
            {
                **environment_variant["entries"][0],
                "sha256": "9" * 64,
            }
        ],
    }
    changed_hash = metric_runner.canonical_hash(changed_asset)
    receipt_path.write_text(
        json.dumps({**changed_asset, "receipt_sha256": changed_hash}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="asset-set hash"):
        metric_runner._verify_local_asset_receipt(config)

    forbidden = {
        **unsigned,
        "entries": [
            {
                **unsigned["entries"][0],
                "relative_path": "data/cache/evidence/utfpr/Set02/never-open.bin",
            }
        ],
    }
    forbidden_hash = metric_runner.canonical_hash(forbidden)
    receipt_path.write_text(
        json.dumps({**forbidden, "receipt_sha256": forbidden_hash}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden UTFPR test set"):
        metric_runner._verify_local_asset_receipt(config)


def test_directional_treatment_rejects_shared_receipt_before_asset_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = [
        {
            "relative_path": "data/cache/evidence/utfpr/Set01/asset.bin",
            "size_bytes": 1,
            "sha256": "1" * 64,
        },
        {
            "relative_path": "data/cache/evidence/utfpr/Set03/never-open.bin",
            "size_bytes": 1,
            "sha256": "3" * 64,
        },
    ]
    unsigned = {
        "schema_version": 1,
        "actual_file_count": len(entries),
        "actual_total_bytes": 2,
        "entries": entries,
    }
    receipt_path = (
        tmp_path / "data/cache/evidence/local_sync/main_1a31d7c_set01_set03_v1/manifest.json"
    )
    receipt_path.parent.mkdir(parents=True)
    receipt_path.write_text(
        json.dumps(
            {
                **unsigned,
                "receipt_sha256": metric_runner.canonical_hash(unsigned),
            }
        ),
        encoding="utf-8",
    )
    asset_set_hash = metric_runner.canonical_hash(
        {
            "schema_version": 1,
            "actual_file_count": len(entries),
            "actual_total_bytes": 2,
            "entries": entries,
        }
    )
    config_path = tmp_path / "directional.yaml"
    config_path.write_text(
        _stage_development_config_yaml(asset_set_hash).replace(
            "  uncertainty_calibration_split: set01_60s_block_oof\n",
            "  uncertainty_calibration_split: set01_60s_block_oof\n"
            "  parallel_process_noise_multiplier: 4.0\n"
            "  primary_candidate_id: kalman_filtered_velocity_q0.20_zero\n",
        ),
        encoding="utf-8",
    )
    config = metric_runner._load_development_config(config_path, tmp_path)

    asset_names = {"asset.bin", "never-open.bin"}
    original_is_file = Path.is_file
    original_stat = Path.stat

    def guarded_is_file(path: Path) -> bool:
        if path.name in asset_names:
            pytest.fail("asset entity is_file occurred before receipt scope validation")
        return original_is_file(path)

    def guarded_stat(path: Path, *args: object, **kwargs: object) -> object:
        if path.name in asset_names:
            pytest.fail("asset entity stat occurred before receipt scope validation")
        return original_stat(path, *args, **kwargs)

    def forbidden_sha256(*args: object, **kwargs: object) -> str:
        pytest.fail("asset entity sha256 occurred before receipt scope validation")

    monkeypatch.setattr(Path, "is_file", guarded_is_file)
    monkeypatch.setattr(Path, "stat", guarded_stat)
    monkeypatch.setattr(metric_runner, "sha256_file", forbidden_sha256)

    with pytest.raises(ValueError, match="Set01-only local asset receipt"):
        metric_runner._verify_local_asset_receipt(config)


def test_stage_config_freezes_directional_process_noise_treatment(tmp_path: Path) -> None:
    config_path = tmp_path / "directional.yaml"
    config_path.write_text(
        _stage_development_config_yaml("f" * 64)
        .replace(
            "  uncertainty_calibration_split: set01_60s_block_oof\n",
            "  uncertainty_calibration_split: set01_60s_block_oof\n"
            "  parallel_process_noise_multiplier: 4.0\n"
            "  primary_candidate_id: kalman_filtered_velocity_q0.20_zero\n",
        )
        .replace(
            "output_path: outputs/set01_stage_isolated_v1",
            "output_path: outputs/set01_kalman_directional_process_noise_v1",
        ),
        encoding="utf-8",
    )

    config = metric_runner._load_development_config(config_path, tmp_path)

    assert config.parallel_process_noise_multiplier == 4.0
    assert config.primary_candidate_id == "kalman_filtered_velocity_q0.20_zero"
    assert config.output_path == (tmp_path / "outputs/set01_kalman_directional_process_noise_v1")


def test_versioned_directional_config_uses_set01_only_receipt() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = metric_runner._load_development_config(
        repo_root / "data/tests/utfpr_set01_kalman_directional_process_noise_v1.yaml",
        repo_root,
    )

    assert config.parallel_process_noise_multiplier == 4.0
    assert config.primary_candidate_id == "kalman_filtered_velocity_q0.20_zero"
    assert config.local_asset_receipt_path == (
        repo_root / "data/cache/evidence/local_sync/main_1a31d7c_set01_only_v1/manifest.json"
    )
    assert (
        config.local_asset_set_hash
        == "7f80b8d15126fe3e887ac6a88494832eb82e753ef78b964de8c46b13e4aeca7e"
    )


def test_versioned_directional_v2_changes_only_output_path() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    v1_path = repo_root / "data/tests/utfpr_set01_kalman_directional_process_noise_v1.yaml"
    v2_path = repo_root / "data/tests/utfpr_set01_kalman_directional_process_noise_v2.yaml"
    v1 = yaml.safe_load(v1_path.read_text(encoding="utf-8"))
    v2 = yaml.safe_load(v2_path.read_text(encoding="utf-8"))

    assert v2["output_path"] == (
        "data/outputs/evidence/utfpr/set01_kalman_directional_process_noise_v2"
    )
    assert {key: value for key, value in v2.items() if key != "output_path"} == {
        key: value for key, value in v1.items() if key != "output_path"
    }


def test_versioned_h4_config_freezes_existing_ca_on_set01_only_primary() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = metric_runner._load_development_config(
        repo_root / "data/tests/utfpr_set01_kalman_constant_acceleration_v1.yaml",
        repo_root,
    )

    assert config.kalman_motion_model == "constant_acceleration_existing_v1"
    assert config.motion_model_contract_hash == metric_runner.KALMAN_MOTION_MODEL_CONTRACT_HASH
    assert config.parallel_process_noise_multiplier == 1.0
    assert config.primary_candidate_id == "kalman_filtered_velocity_q0.20_zero"
    assert config.h2_control_signatures_path == (
        repo_root / "data/tests/utfpr_h2_control_signatures_v1.json"
    )
    assert config.h2_control_signatures_sha256 == (
        "d7318d5293949e697987a1a98c218ad5cd31e3d96c06041a63512941afce23c8"
    )
    assert config.h2_control_signatures_hash == (
        "c8b6bf37a4c4cb5822afe93ee435778fd204615e0a08f0b2929f9656d2a38fb3"
    )
    artifact = metric_runner._load_h2_control_signatures(config)
    assert artifact["source_run"] == "set01_kalman_covariance_floor_v1"
    assert artifact["h2_primary_prediction_signature_hash"] == (
        "58ec9f4efc0475739a391daba03a278843202197865dc7e9aa4ae48585f489c9"
    )
    assert len(artifact["controls"]) == 18
    assert config.local_asset_receipt_path == (
        repo_root / "data/cache/evidence/local_sync/main_1a31d7c_set01_only_v1/manifest.json"
    )


def test_stage_config_rejects_forbidden_config_name_before_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "synthetic-Set02-config.yaml"
    config_path.write_text(_stage_development_config_yaml("f" * 64), encoding="utf-8")
    original_read_bytes = Path.read_bytes
    reads = 0

    def counted_read_bytes(path: Path) -> bytes:
        nonlocal reads
        if path == config_path:
            reads += 1
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counted_read_bytes)

    with pytest.raises(ValueError, match="forbidden UTFPR test set"):
        metric_runner._load_development_config(config_path, tmp_path)
    assert reads == 0


def test_stage_config_rejects_forbidden_output_before_path_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "stage.yaml"
    config_path.write_text(
        _stage_development_config_yaml("f" * 64).replace(
            "outputs/set01_stage_isolated_v1",
            "outputs/synthetic-SeT04-stage",
        ),
        encoding="utf-8",
    )
    original_repo_path = metric_runner._repo_path

    def guarded_repo_path(repo_root: Path, value: str) -> Path:
        if metric_runner._contains_forbidden_set_reference(value):
            pytest.fail("forbidden output reached path resolution")
        return original_repo_path(repo_root, value)

    monkeypatch.setattr(metric_runner, "_repo_path", guarded_repo_path)

    with pytest.raises(ValueError, match="output_path references a forbidden"):
        metric_runner._load_development_config(config_path, tmp_path)


def test_stage_config_rejects_fps_drift(tmp_path: Path) -> None:
    config_path = tmp_path / "stage.yaml"
    config_path.write_text(
        _stage_development_config_yaml("f" * 64).replace("fps: 30.15", "fps: 30.0"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="FPS is not frozen"):
        metric_runner._load_development_config(config_path, tmp_path)


def test_stage_build_produces_19_candidates_on_fixed_72_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "stage.yaml"
    config_path.write_text(_stage_development_config_yaml("f" * 64), encoding="utf-8")
    config = metric_runner._load_development_config(config_path, tmp_path)
    times = tuple(
        block_start + offset for block_start in (10.0, 70.0, 130.0, 190.0) for offset in range(18)
    )
    queue = replace(
        _queue_at_times(times),
        eligible_truth_count=101,
        frozen_associated_count=78,
        measurement_ids_hash="a" * 64,
    )
    observations = tuple(
        _single_observation(window, lane_id="1") for window in queue.eligible_windows
    )
    queue_truths = tuple(
        replace(
            _truth(window, gt_speed_kmh=20.0, lane_id="1"),
            eligible_group="Set01",
        )
        for window in queue.eligible_windows
    )
    extra_truths = tuple(
        replace(
            _truth(
                FrozenAssociationWindow(
                    dataset_id="utfpr",
                    clip="Set01_video01.h264",
                    camera_id="utfpr_set01",
                    measurement_id=f"extra-{index}",
                    frame_start=8000 + index,
                    frame_end=8000 + index,
                    tracker_id=8000 + index,
                    component_id=8000 + index,
                ),
                gt_speed_kmh=20.0,
                lane_id="1",
            ),
            eligible_group="Set01",
        )
        for index in range(29)
    )
    cache = SimpleNamespace(
        observations=observations,
        manifest={
            "set_id": "Set01",
            "split": "dev",
            "metric_observation_projection_hash": "a" * 64,
        },
    )

    def fake_replay(
        _observations: object,
        *,
        speed_source_policy: str,
        **_kwargs: object,
    ) -> SimpleNamespace:
        reports = []
        for row in observations:
            selected_field = {
                "raw_position": "raw_position_speed_kmh",
                "filtered_velocity": "filtered_velocity_speed_kmh",
                "reconstructed_position": "reconstructed_position_speed_kmh",
            }[speed_source_policy]
            track = {
                "tracker_id": row.tracker_id,
                "lane_id": "1",
                "physics_valid": True,
                "raw_position_speed_kmh": None,
                "filtered_velocity_speed_kmh": None,
                "reconstructed_position_speed_kmh": None,
                "final_speed_kmh": 20.0,
                "speed_kmh": 20.0,
                "metric_speed_source": speed_source_policy,
                "metric_lineage_valid": True,
                "metric_lineage_rejection_reason": None,
                "speed_window_frame_start": max(0, row.frame_index - 1),
                "speed_window_frame_end": row.frame_index,
                "speed_window_duration_s": 1 / 30.15,
                "uncalibrated_speed_kmh": 20.0,
                "speed_uncertainty_kmh": 1.0,
                "speed_calibration_applied": True,
                "reconstructed": speed_source_policy == "reconstructed_position",
                "point_calibration_hash": "a" * 64,
                "innovation_nis": 2.0,
                "metric_nis_gate_status": "admitted",
                "rejection_reason": None,
                "_metric_private": "must-not-persist",
                "gt_speed_kmh": 20.0,
            }
            track[selected_field] = 20.0
            reports.append(
                {
                    "frame_index": row.frame_index,
                    "timestamp_sec": row.timestamp_s,
                    "active_tracks": [track],
                }
            )
        return SimpleNamespace(
            reports=list(reversed(reports)),
            speed_lineage_schema_version=1,
            stage_boundary_contract_hash=metric_runner._STAGE_BOUNDARY_CONTRACT_HASH,
        )

    monkeypatch.setattr(
        metric_runner,
        "_verify_local_asset_receipt",
        lambda _config: "e" * 64,
    )
    monkeypatch.setattr(metric_runner, "sha256_file", lambda _path: "a" * 64)
    monkeypatch.setattr(metric_runner, "association_artifact_hash", lambda _path: "a" * 64)
    monkeypatch.setattr(
        metric_runner,
        "load_truth_events_csv",
        lambda _path: (*queue_truths, *extra_truths),
    )
    monkeypatch.setattr(metric_runner, "load_ground_truth_associations_csv", lambda _path: ())
    monkeypatch.setattr(metric_runner, "load_metric_observation_cache", lambda *_a, **_k: cache)
    monkeypatch.setattr(
        metric_runner,
        "load_point_calibration_artifact",
        lambda *_a, **_k: {},
    )
    monkeypatch.setattr(metric_runner, "_validate_point_calibration_source", lambda *_a: None)
    monkeypatch.setattr(
        metric_runner, "_artifact_lane_affines", lambda _artifact: {"1": (1.0, 0.0)}
    )
    monkeypatch.setattr(metric_runner, "freeze_association_windows", lambda *_a: ())
    monkeypatch.setattr(metric_runner, "build_structure_evaluation_queue", lambda *_a: queue)
    monkeypatch.setattr(metric_runner, "replay_metric_observations_v2", fake_replay)
    monkeypatch.setattr(
        metric_runner,
        "build_nis_diagnostics",
        lambda candidate, *_a, **_k: (
            {"applicable": False, "reason": "not_applicable"}
            if candidate.kind is CandidateKind.BASELINE
            else _passing_nis()
        ),
    )
    original_stratified_payload = metric_runner._stratified_payload
    original_selection = metric_runner.select_development_recommendation
    stratified_payloads: list[dict[str, object]] = []

    def counted_stratified_payload(*args: object, **kwargs: object) -> dict[str, object]:
        payload = original_stratified_payload(*args, **kwargs)
        stratified_payloads.append(payload)
        return payload

    def checked_selection(
        *args: object,
        stratified_metrics: object = None,
        **kwargs: object,
    ) -> dict[str, object]:
        assert stratified_metrics is stratified_payloads[-1]
        return original_selection(
            *args,
            stratified_metrics=stratified_metrics,
            **kwargs,
        )

    monkeypatch.setattr(metric_runner, "_stratified_payload", counted_stratified_payload)
    monkeypatch.setattr(metric_runner, "select_development_recommendation", checked_selection)

    outputs = metric_runner._build_development_outputs(config)
    audit_outputs = metric_runner._build_development_outputs(
        config,
        include_lineage_records=True,
    )
    metrics = json.loads(outputs["candidate_metrics.json"])
    lineage = json.loads(outputs["lineage_audit.json"])

    assert len(stratified_payloads) == 2
    assert json.loads(outputs["stratified_metrics.json"]) == stratified_payloads[0]
    assert set(outputs) == metric_runner._STAGE_ISOLATED_OUTPUT_FILES
    assert {
        name: content for name, content in audit_outputs.items() if name != "lineage_records.jsonl"
    } == outputs
    records = [json.loads(line) for line in audit_outputs["lineage_records.jsonl"].splitlines()]
    expected_fields = {
        "candidate_id",
        "frame_index",
        "timestamp_sec",
        "tracker_id",
        "lane_id",
        "raw_position_speed_kmh",
        "filtered_velocity_speed_kmh",
        "reconstructed_position_speed_kmh",
        "uncalibrated_speed_kmh",
        "final_speed_kmh",
        "speed_kmh",
        "metric_speed_source",
        "speed_window_frame_start",
        "speed_window_frame_end",
        "speed_window_duration_s",
        "metric_lineage_valid",
        "metric_lineage_rejection_reason",
        "physics_valid",
        "reconstructed",
        "speed_calibration_applied",
    }
    assert len(records) == 19 * 72
    assert all(set(record) == expected_fields for record in records)
    assert records == sorted(
        records,
        key=lambda record: (
            record["candidate_id"],
            record["frame_index"],
            record["timestamp_sec"],
            record["tracker_id"],
        ),
    )
    assert len(metrics["candidates"]) == 19
    assert metrics["denominator"] == 72
    assert lineage["fixed_denominator"] == 72
    assert lineage["stage_boundary_contract_hash"] == metric_runner._STAGE_BOUNDARY_CONTRACT_HASH
    assert lineage["candidates"]["baseline_regression"]["speed_source_counts"] == {
        "raw_position": 72
    }
    assert "pooled_frozen_calibration" in metrics["candidates"]["baseline_regression"]
    assert "pooled_oof" not in metrics["candidates"]["baseline_regression"]
    ledger = json.loads(outputs["ledger.json"])
    assert ledger["selection_basis"] == (
        "frozen_point_calibration_baseline_candidate_paired_success_fixed_denominator"
    )
    assert ledger["may_trigger_set03"] is True


def _queue(count: int) -> StructureEvaluationQueue:
    windows = tuple(
        FrozenAssociationWindow(
            dataset_id="utfpr",
            clip="Set01_video01.h264",
            camera_id="utfpr_set01",
            measurement_id=f"m{index}",
            frame_start=(index - 1) * 20,
            frame_end=(index - 1) * 20 + 15,
            tracker_id=index,
            component_id=index,
        )
        for index in range(1, count + 1)
    )
    return StructureEvaluationQueue(
        eligible_truth_count=101,
        frozen_associated_count=78,
        eligible_windows=windows,
        exclusions=(),
        measurement_ids_hash=_QUEUE_HASH,
    )


def _evaluation(
    candidate_id: str,
    *,
    mae: float,
    rmse: float,
    resubstitution_mae: float = 0.0,
) -> CandidateOOFEvaluation:
    sample_count = 72
    spread = math.sqrt(max(0.0, rmse * rmse - mae * mae))
    low_error = mae - spread / math.sqrt(sample_count - 1)
    high_error = mae + spread * math.sqrt(sample_count - 1)
    measurements = tuple(
        _measurement(
            f"m{index:02d}",
            f"D{index // 18}",
            high_error if index == 0 else low_error,
        )
        for index in range(sample_count)
    )
    block = {
        "denominator": 18,
        "n": 18,
        "success_count": 18,
        "coverage": 1.0,
        "mae_kmh": mae,
        "rmse_kmh": rmse,
        "median_ae_kmh": mae,
        "p95_ae_kmh": rmse,
        "bias_kmh": 0.0,
    }
    return CandidateOOFEvaluation(
        candidate_id=candidate_id,
        oof_predictions=measurements,
        folds=(),
        pooled_metrics={**block, "denominator": 72, "n": 72, "success_count": 72},
        block_metrics={
            "blocks": {block_id: dict(block) for block_id in ("D0", "D1", "D2", "D3")},
            "macro": {"mae_kmh": mae, "rmse_kmh": rmse, "coverage": 1.0},
        },
        resubstitution_diagnostic={
            "selection_eligible": False,
            "metrics": {"mae_kmh": resubstitution_mae},
        },
    )


def _measurement(
    measurement_id: str,
    block_id: str,
    signed_error_kmh: float | None,
) -> metric_runner.OOFMeasurement:
    success = signed_error_kmh is not None
    return metric_runner.OOFMeasurement(
        measurement_id=measurement_id,
        validation_block=block_id,
        status="success" if success else "rejected",
        reason=None if success else "no_prediction",
        lane_id="1",
        raw_speed_kmh=(100.0 + signed_error_kmh if success else None),
        predicted_speed_kmh=(100.0 + signed_error_kmh if success else None),
        gt_speed_kmh=100.0,
        signed_error_kmh=signed_error_kmh,
    )


def _evaluation_from_measurements(
    candidate_id: str,
    measurements: tuple[metric_runner.OOFMeasurement, ...],
) -> CandidateOOFEvaluation:
    blocks = {
        block_id: metric_runner._measurement_metrics(
            (row for row in measurements if row.validation_block == block_id),
            sum(row.validation_block == block_id for row in measurements),
        )
        for block_id in ("D0", "D1", "D2", "D3")
    }
    return CandidateOOFEvaluation(
        candidate_id=candidate_id,
        oof_predictions=measurements,
        folds=(),
        pooled_metrics=metric_runner._measurement_metrics(measurements, len(measurements)),
        block_metrics={
            "blocks": blocks,
            "macro": metric_runner._metric_mapping_macro(blocks.values()),
        },
        resubstitution_diagnostic={"selection_eligible": False},
    )


def _passing_nis() -> dict[str, object]:
    return {
        "applicable": True,
        "admission_scale": 1.0,
        "scales": {
            "1": {
                "sample_count": 10,
                "invalid_count": 0,
                "mean": 2.0,
                "p95": 5.0,
                "above_9_21_ratio": 0.005,
            }
        },
    }


def _passing_h3_nis() -> dict[str, object]:
    diagnostic = _passing_nis()
    diagnostic["scales"]["1"]["sample_count"] = 2161
    return diagnostic


def _h3_stratified_metrics(
    primary_candidate_id: str,
    *,
    degraded_dimension: str | None = None,
) -> dict[str, object]:
    def metrics(
        *,
        denominator: int,
        success_count: int,
        mae: float,
        rmse: float,
    ) -> dict[str, object]:
        return {
            "denominator": denominator,
            "success_count": success_count,
            "coverage": success_count / denominator,
            "mae_kmh": mae,
            "rmse_kmh": rmse,
        }

    baseline_lane = metrics(denominator=72, success_count=72, mae=3.0, rmse=4.0)
    baseline_mature = metrics(denominator=40, success_count=40, mae=3.0, rmse=4.0)
    primary_lane = metrics(
        denominator=72,
        success_count=71 if degraded_dimension == "lane_id" else 72,
        mae=2.0,
        rmse=3.0,
    )
    primary_mature = metrics(
        denominator=40,
        success_count=40,
        mae=3.1 if degraded_dimension == "track_age" else 2.0,
        rmse=4.1 if degraded_dimension == "track_age" else 3.0,
    )
    return {
        "denominator": 72,
        "candidates": {
            "baseline_regression": {
                "lane_id": {"1": baseline_lane},
                "track_age": {"mature": baseline_mature},
            },
            primary_candidate_id: {
                "lane_id": {"1": primary_lane},
                "track_age": {"mature": primary_mature},
            },
        },
    }


def _lineage_audit_output(tmp_path: Path, name: str) -> Path:
    root = tmp_path / "data/outputs/evidence/utfpr"
    root.mkdir(parents=True, exist_ok=True)
    return root / name


def _valid_lineage_report() -> dict[str, Any]:
    return {
        "frame_index": 1,
        "timestamp_sec": 0.1,
        "active_tracks": [
            {
                "tracker_id": 7,
                "lane_id": "1",
                "raw_position_speed_kmh": None,
                "filtered_velocity_speed_kmh": None,
                "reconstructed_position_speed_kmh": None,
                "uncalibrated_speed_kmh": None,
                "final_speed_kmh": None,
                "speed_kmh": None,
                "metric_speed_source": "raw_position",
                "speed_window_frame_start": None,
                "speed_window_frame_end": None,
                "speed_window_duration_s": None,
                "metric_lineage_valid": False,
                "metric_lineage_rejection_reason": "missing_source_speed",
                "physics_valid": True,
                "reconstructed": False,
                "speed_calibration_applied": False,
            }
        ],
    }


def _prepare_lineage_source_run(
    tmp_path: Path,
) -> tuple[Path, Path, dict[str, bytes], dict[str, object]]:
    config_path = tmp_path / "stage.yaml"
    config_path.write_text(_stage_development_config_yaml("f" * 64), encoding="utf-8")
    candidate_grid_hash = metric_runner.canonical_hash(
        [metric_runner._stage_candidate_mapping(row) for row in stage_isolated_candidates()]
    )
    payloads = {
        name: (
            metric_runner._json_bytes({"candidate_grid_hash": candidate_grid_hash})
            if name == "ledger.json"
            else f"{name}\n".encode()
        )
        for name in metric_runner._STAGE_ISOLATED_OUTPUT_FILES
    }
    source_dir = tmp_path / "outputs/set01_stage_isolated_v1"
    source_dir.mkdir(parents=True)
    for name, content in payloads.items():
        (source_dir / name).write_bytes(content)
    output_hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in sorted(payloads.items())
    }
    digest = "a" * 64
    manifest: dict[str, object] = {
        "schema_version": 2,
        "artifact_kind": "utfpr_set01_metric_development",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "observation_cache_hash": digest,
        "point_calibration_hash": digest,
        "speed_lineage_schema_version": 1,
        "stage_boundary_contract_hash": metric_runner._STAGE_BOUNDARY_CONTRACT_HASH,
        "source_hashes": {
            "metric_cache_hash": digest,
            "point_calibration_hash": digest,
        },
        "output_hashes": output_hashes,
    }
    (source_dir / "manifest.json").write_bytes(metric_runner._json_bytes(manifest))
    return config_path, source_dir, payloads, manifest


def _development_config_yaml() -> str:
    digest = "a" * 64
    return f"""\
schema_version: 1
dataset_id: utfpr
set_id: Set01
split: dev
inputs:
  bundle_manifest_path: data/cache/evidence/utfpr/Set01/bundle_manifest.json
  bundle_manifest_sha256: {digest}
  truth_events_path: data/cache/evidence/utfpr/Set01/truth_events.csv
  truth_events_sha256: {digest}
  associations_path: data/cache/evidence/utfpr/Set01/associations.csv
  association_artifact_hash: {digest}
  metric_cache_path: data/cache/evidence/utfpr/Set01/metric_observation_v2_v1
  metric_cache_hash: {digest}
  metric_observation_projection_hash: {digest}
  point_calibration_path: data/outputs/evidence/utfpr/set01_point_calibration.json
  point_calibration_sha256: {digest}
  point_calibration_hash: {digest}
fixed_queue:
  eligible_truth_count: 101
  frozen_associated_count: 78
  common_cohort_count: 72
  measurement_ids_hash: {digest}
protocol:
  fps: 30.15
  distance_thresholds_m: [8.4, 8.8]
  track_age_thresholds_source_frames: [0.0, 4.0]
output_path: outputs/set01_metric_development_v1
"""


def _stage_development_config_yaml(asset_set_hash: str) -> str:
    digest = "a" * 64
    return f"""\
schema_version: 2
dataset_id: utfpr
set_id: Set01
split: dev
inputs:
  bundle_manifest_path: data/cache/evidence/utfpr/Set01/bundle_manifest.json
  bundle_manifest_sha256: {digest}
  truth_events_path: data/cache/evidence/utfpr/Set01/truth_events.csv
  truth_events_sha256: {digest}
  associations_path: data/cache/evidence/utfpr/Set01/associations.csv
  association_artifact_hash: {digest}
  metric_cache_path: data/cache/evidence/utfpr/Set01/metric_observation_v2_v1
  metric_cache_hash: {digest}
  metric_observation_projection_hash: {digest}
  point_calibration_path: data/outputs/evidence/utfpr/Set01/point_calibration.json
  point_calibration_sha256: {digest}
  point_calibration_hash: {digest}
  local_asset_receipt_path: data/cache/evidence/local_sync/main_1a31d7c_set01_set03_v1/manifest.json
  local_asset_set_hash: {asset_set_hash}
fixed_queue:
  eligible_truth_count: 101
  frozen_associated_count: 78
  common_cohort_count: 72
  measurement_ids_hash: {digest}
protocol:
  fps: 30.15
  distance_thresholds_m: [8.4, 8.8]
  track_age_thresholds_source_frames: [0.0, 4.0]
candidate_protocol:
  id: utfpr_stage_isolated_v1
  speed_lineage_schema_version: 1
  stage_boundary_contract_hash: {metric_runner._STAGE_BOUNDARY_CONTRACT_HASH}
  uncertainty_model_id: {metric_runner._UNCERTAINTY_MODEL_ID}
  uncertainty_formula_hash: {metric_runner._UNCERTAINTY_FORMULA_HASH}
  uncertainty_calibration_split: set01_60s_block_oof
output_path: outputs/set01_stage_isolated_v1
"""


def _queue_at_times(times_s: tuple[float, ...]) -> StructureEvaluationQueue:
    windows = tuple(
        FrozenAssociationWindow(
            dataset_id="utfpr",
            clip="Set01_video01.h264",
            camera_id="utfpr_set01",
            measurement_id=f"m{index}",
            frame_start=round(timestamp_s * 30.15),
            frame_end=round(timestamp_s * 30.15),
            tracker_id=index,
            component_id=index,
        )
        for index, timestamp_s in enumerate(times_s, start=1)
    )
    return StructureEvaluationQueue(
        eligible_truth_count=len(windows),
        frozen_associated_count=len(windows),
        eligible_windows=windows,
        exclusions=(),
        measurement_ids_hash=_QUEUE_HASH,
    )


def _single_observation(
    window: FrozenAssociationWindow,
    *,
    lane_id: str | None,
) -> MetricObservationV2:
    return MetricObservationV2.from_mapping(
        {
            "schema_version": 2,
            "frame_index": window.frame_start,
            "timestamp_s": window.frame_start / 30.15,
            "tracker_id": window.tracker_id,
            "component_id": window.component_id,
            "class_id": 2,
            "bbox_xyxy": [0.0, 0.0, 10.0, 10.0],
            "detection_confidence": 0.9,
            "ground_contact_point_px": [5.0, 10.0],
            "ground_contact_source": "bbox_bottom",
            "ground_contact_sigma_px": [1.0, 1.0],
            "world_point_m": [1.0, 2.0],
            "world_covariance_m2": [[0.1, 0.0], [0.0, 0.1]],
            "lane_id": lane_id,
            "auxiliary_velocity_mps": None,
            "auxiliary_velocity_covariance_m2ps2": None,
            "auxiliary_velocity_confidence": None,
        }
    )


def _truth(
    window: FrozenAssociationWindow,
    *,
    gt_speed_kmh: float,
    lane_id: str,
) -> SpeedGroundTruthEvent:
    return SpeedGroundTruthEvent(
        dataset_id=window.dataset_id,
        clip=window.clip,
        camera_id=window.camera_id,
        measurement_id=window.measurement_id,
        measurement_line="radar_window",
        gt_speed_kmh=gt_speed_kmh,
        source="radar",
        lane_id=lane_id,
        frame_start=window.frame_start,
        frame_end=window.frame_end,
        eligible_group="utfpr_radar_plate",
    )


def _window_rows(
    tracker_id: int,
    frame_start: int,
    *,
    lane_id: str | None,
) -> tuple[MetricObservationV2, ...]:
    return tuple(
        MetricObservationV2.from_mapping(
            {
                "schema_version": 2,
                "frame_index": frame,
                "timestamp_s": frame / 30.15,
                "tracker_id": tracker_id,
                "component_id": tracker_id,
                "class_id": 2,
                "bbox_xyxy": [0.0, 0.0, 10.0, 10.0],
                "detection_confidence": 0.9,
                "ground_contact_point_px": [5.0, 10.0],
                "ground_contact_source": "bbox_bottom",
                "ground_contact_sigma_px": [1.0, 1.0],
                "world_point_m": [float(tracker_id), (frame - frame_start) * 0.2],
                "world_covariance_m2": [[0.1, 0.0], [0.0, 0.1]],
                "lane_id": lane_id,
                "auxiliary_velocity_mps": None,
                "auxiliary_velocity_covariance_m2ps2": None,
                "auxiliary_velocity_confidence": None,
            }
        )
        for frame in range(frame_start, frame_start + 16)
    )
