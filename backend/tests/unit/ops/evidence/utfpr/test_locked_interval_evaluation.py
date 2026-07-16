from __future__ import annotations

import importlib
from dataclasses import replace
from types import ModuleType
from typing import Any

import pytest
from domain.speed.evidence import MatchStatus, SpeedGroundTruthEvent, SpeedGroundTruthMatch
from domain.speed.interval_calibration import IntervalCalibration
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
    StructureExclusion,
)
from ops.evidence.utfpr.interval_validation.reporting import IntervalPrediction
from ops.evidence.utfpr.metric_development.runner import DevelopmentPrediction


def _evaluation_api() -> ModuleType:
    try:
        return importlib.import_module("ops.evidence.utfpr.locked_test.evaluation")
    except ModuleNotFoundError as error:
        raise AssertionError("locked-test evaluation layer is not implemented") from error


def test_locked_prediction_converts_existing_prediction_contracts() -> None:
    api = _evaluation_api()
    interval = IntervalPrediction(
        candidate_id="interval_ols",
        dataset_id="utfpr",
        clip="clip",
        camera_id="camera",
        measurement_id="m1",
        frame_start=0,
        frame_end=20,
        tracker_id=1,
        component_id=1,
        status="success",
        reason=None,
        lane_id="1",
        raw_speed_kmh=10.0,
        predicted_speed_kmh=11.0,
        raw_speed_uncertainty_kmh=1.5,
        speed_uncertainty_kmh=2.0,
        sample_count=21,
    )
    development = DevelopmentPrediction(
        candidate_id="baseline_regression",
        dataset_id="utfpr",
        clip="clip",
        camera_id="camera",
        measurement_id="m2",
        frame_start=30,
        frame_end=50,
        tracker_id=2,
        status="rejected",
        reason="mixed_lane",
        lane_id=None,
        raw_speed_kmh=None,
        calibrated_speed_kmh=None,
        point_calibration_hash="1" * 64,
        sample_count=10,
    )

    locked_interval = api.LockedPrediction.from_interval_prediction(
        interval,
        interval_calibration_sha256="2" * 64,
        interval_calibration_input_hash="3" * 64,
    )
    locked_development = api.LockedPrediction.from_development_prediction(development)

    assert locked_interval.method == "interval_ols"
    assert locked_interval.predicted_speed_kmh == 11.0
    assert locked_interval.speed_uncertainty_kmh == 2.0
    assert locked_interval.interval_calibration_profile == "interval_ols"
    assert locked_interval.interval_calibration_sha256 == "2" * 64
    assert locked_interval.interval_calibration_input_hash == "3" * 64
    assert locked_interval.point_calibration_hash is None
    assert locked_development.method == "baseline_regression"
    assert locked_development.status == "rejected"
    assert locked_development.predicted_speed_kmh is None
    assert locked_development.speed_uncertainty_kmh is None
    assert locked_development.point_calibration_hash == "1" * 64
    assert locked_interval.to_mapping() == {
        "method": "interval_ols",
        "dataset_id": "utfpr",
        "clip": "clip",
        "camera_id": "camera",
        "measurement_id": "m1",
        "frame_start": 0,
        "frame_end": 20,
        "tracker_id": 1,
        "status": "success",
        "reason": None,
        "lane_id": "1",
        "raw_speed_kmh": 10.0,
        "predicted_speed_kmh": 11.0,
        "speed_uncertainty_kmh": 2.0,
        "sample_count": 21,
        "point_calibration_hash": None,
        "interval_calibration_profile": "interval_ols",
        "interval_calibration_sha256": "2" * 64,
        "interval_calibration_input_hash": "3" * 64,
    }


def test_evaluation_preserves_fixed_denominator_and_never_reads_truth_lane() -> None:
    api = _evaluation_api()
    queue, truths, observations = _cohort("Set04")
    predictions = _baseline_predictions(api)

    evaluation = api.evaluate_locked_method(
        truths,
        queue,
        observations,
        predictions,
        set_id="Set04",
        run_id="locked-run",
        method="baseline_regression",
        point_calibration_hash="1" * 64,
        fps=30.0,
        distance_thresholds_m=(5.0, 10.0),
        track_age_thresholds_source_frames=(0.0, 4.0),
    )

    assert evaluation.predictions == tuple(predictions)
    assert evaluation.method == "baseline_regression"
    assert evaluation.point_calibration_hash == "1" * 64
    assert evaluation.interval_calibration_sha256 is None
    assert [match.lane_id for match in evaluation.matches] == ["1", "2", "3"]
    assert all(match.lane_id != "truth-secret" for match in evaluation.matches)
    assert [match.status for match in evaluation.matches] == [
        MatchStatus.MATCHED,
        MatchStatus.UNMATCHED_TRUTH,
        MatchStatus.UNMATCHED_TRUTH,
    ]
    assert evaluation.metrics["n"] == 1
    assert evaluation.metrics["common_cohort_count"] == 3
    assert evaluation.metrics["truth_count"] == 3
    assert evaluation.metrics["prediction_success_count"] == 1
    assert evaluation.metrics["prediction_rejected_count"] == 1
    assert evaluation.metrics["prediction_failed_count"] == 1
    assert evaluation.metrics["fixed_denominator_coverage"] == pytest.approx(1 / 3)
    assert evaluation.metrics["prediction_rejection_reason_counts"] == {"mixed_lane": 1}
    assert evaluation.metrics["prediction_failure_reason_counts"] == {"fit_failed": 1}
    assert evaluation.metrics["mae_kmh"] == 1.0
    assert evaluation.metrics["rmse_kmh"] == 1.0
    assert evaluation.metrics["median_absolute_error_kmh"] == 1.0
    assert evaluation.metrics["p95_absolute_error_kmh"] == 1.0
    assert evaluation.metrics["signed_bias_kmh"] == 1.0
    assert evaluation.metrics["within_3_kmh"] == 1.0
    assert evaluation.metrics["within_5_kmh"] == 1.0
    assert evaluation.metrics["within_10_kmh"] == 1.0
    assert "p50_coverage" not in evaluation.metrics
    assert "p90_coverage" not in evaluation.metrics
    assert "uncertainty_to_rmse_ratio" not in evaluation.metrics
    assert "p50_interval_coverage" not in evaluation.metrics
    assert "p90_interval_coverage" not in evaluation.metrics

    blocks = evaluation.block_metrics["blocks"]
    first_block_id = "Set04:utfpr:clip:camera:000000-000060"
    second_block_id = "Set04:utfpr:clip:camera:000060-000120"
    assert set(blocks) == {first_block_id, second_block_id}
    assert blocks[first_block_id]["n"] == 1
    assert blocks[first_block_id]["common_cohort_count"] == 1
    assert blocks[second_block_id]["n"] == 0
    assert blocks[second_block_id]["common_cohort_count"] == 2
    assert blocks[second_block_id]["mae_kmh"] is None
    for dimension in ("lane_id", "distance", "track_age"):
        groups = evaluation.stratified_metrics[dimension]
        assert sum(group["common_cohort_count"] for group in groups.values()) == 3
        assert all("n" in group and "common_cohort_count" in group for group in groups.values())


def test_evaluation_reports_waterfall_and_synthesizes_missing_prediction() -> None:
    api = _evaluation_api()
    queue, truths, observations = _cohort("Set05")
    queue = replace(
        queue,
        eligible_truth_count=5,
        frozen_associated_count=4,
        exclusions=(
            StructureExclusion(
                measurement_id="m4",
                reason="insufficient_samples",
                sample_count=0,
                span_s=0.0,
                frame_coverage=0.0,
                maximum_frame_gap=0,
            ),
        ),
    )
    truths = (
        *truths,
        _truth("m4", 1_860, 1_880, "Set05"),
        _truth("m5", 1_890, 1_910, "Set05"),
    )
    predictions = _baseline_predictions(api)

    evaluation = api.evaluate_locked_method(
        truths,
        queue,
        observations,
        predictions[:-1],
        set_id="Set05",
        run_id="locked-run",
        method="baseline_regression",
        point_calibration_hash="1" * 64,
        fps=30.0,
    )

    assert evaluation.eligible_truth_count == 5
    assert evaluation.frozen_associated_count == 4
    assert evaluation.structure_eligible_count == 3
    assert evaluation.metrics["common_cohort_count"] == 3
    assert evaluation.metrics["prediction_success_count"] == 1
    assert evaluation.metrics["prediction_rejected_count"] == 1
    assert evaluation.metrics["prediction_failed_count"] == 1
    assert evaluation.metrics["fixed_denominator_coverage"] == pytest.approx(1 / 3)
    assert evaluation.predictions[-1].measurement_id == "m3"
    assert evaluation.predictions[-1].status == "failed"
    assert evaluation.predictions[-1].reason == "missing_prediction"

    all_missing = api.evaluate_locked_method(
        truths,
        queue,
        observations,
        (),
        set_id="Set05",
        run_id="locked-run",
        method="baseline_regression",
        point_calibration_hash="1" * 64,
        fps=30.0,
    )
    assert len(all_missing.predictions) == 3
    assert all(row.reason == "missing_prediction" for row in all_missing.predictions)

    with pytest.raises(ValueError, match="exactly one prediction"):
        api.evaluate_locked_method(
            truths,
            queue,
            observations,
            (predictions[0], predictions[0], predictions[2]),
            set_id="Set05",
            run_id="locked-run",
            method="baseline_regression",
            point_calibration_hash="1" * 64,
            fps=30.0,
        )


def test_calibration_enables_interval_coverage_and_correct_uncertainty_ratio() -> None:
    api = _evaluation_api()
    queue, truths, observations = _cohort("Set02")
    predictions = _interval_predictions(api)
    predictions[0] = replace(
        predictions[0],
        predicted_speed_kmh=12.0,
        speed_uncertainty_kmh=4.0,
    )

    evaluation = api.evaluate_locked_method(
        truths,
        queue,
        observations,
        predictions,
        set_id="Set02",
        run_id="locked-run",
        method="interval_ols",
        interval_calibration=IntervalCalibration(p50_radius=0.25, p90_radius=0.5),
        interval_calibration_profile="interval_ols",
        interval_calibration_sha256="2" * 64,
        interval_calibration_input_hash="3" * 64,
        fps=30.0,
    )

    assert evaluation.metrics["p50_interval_coverage"] == 0.0
    assert evaluation.metrics["p90_interval_coverage"] == 1.0
    assert evaluation.metrics["p50_coverage"] == 0.0
    assert evaluation.metrics["p90_coverage"] == 1.0
    assert evaluation.metrics["mean_interval_width_kmh"] == 4.0
    assert evaluation.metrics["uncertainty_to_rmse_ratio"] == 2.0
    assert evaluation.metrics["n"] == evaluation.metrics["matched_count"] == 1
    assert evaluation.metrics["mean_predicted_uncertainty_kmh"] == 4.0
    assert evaluation.method == "interval_ols"
    assert evaluation.interval_calibration_profile == "interval_ols"
    assert evaluation.interval_calibration_sha256 == "2" * 64
    assert evaluation.interval_calibration_input_hash == "3" * 64
    assert evaluation.point_calibration_hash is None
    first_block = evaluation.block_metrics["blocks"]["Set02:utfpr:clip:camera:000000-000060"]
    assert first_block["p50_coverage"] == 0.0
    assert first_block["p90_coverage"] == 1.0
    assert evaluation.block_metrics["block_macro"]["mean_interval_width_kmh"] == 4.0
    assert evaluation.stratified_metrics["lane_id"]["1"]["p90_coverage"] == 1.0


def test_evaluation_rejects_method_and_calibration_provenance_mismatch() -> None:
    api = _evaluation_api()
    queue, truths, observations = _cohort("Set04")
    baseline = _baseline_predictions(api)

    with pytest.raises(ValueError, match="baseline_regression forbids interval calibration"):
        api.evaluate_locked_method(
            truths,
            queue,
            observations,
            baseline,
            set_id="Set04",
            run_id="locked-run",
            method="baseline_regression",
            point_calibration_hash="1" * 64,
            interval_calibration=IntervalCalibration(p50_radius=0.25, p90_radius=0.5),
        )
    with pytest.raises(ValueError, match="interval calibration profile must be interval_ols"):
        api.evaluate_locked_method(
            truths,
            queue,
            observations,
            _interval_predictions(api),
            set_id="Set04",
            run_id="locked-run",
            method="interval_ols",
            interval_calibration=IntervalCalibration(p50_radius=0.25, p90_radius=0.5),
            interval_calibration_profile="baseline_regression",
            interval_calibration_sha256="2" * 64,
            interval_calibration_input_hash="3" * 64,
        )
    with pytest.raises(ValueError, match="unknown locked method"):
        replace(baseline[0], method="kalman")


def test_locked_method_evaluation_rejects_tampered_provenance() -> None:
    api = _evaluation_api()
    queue, truths, observations = _cohort("Set04")
    evaluation = api.evaluate_locked_method(
        truths,
        queue,
        observations,
        _baseline_predictions(api),
        set_id="Set04",
        run_id="locked-run",
        method="baseline_regression",
        point_calibration_hash="1" * 64,
    )

    with pytest.raises(ValueError, match="unknown locked method"):
        replace(evaluation, method="kalman")
    with pytest.raises(ValueError, match="prediction provenance differs from evaluation"):
        replace(evaluation, point_calibration_hash="4" * 64)


@pytest.mark.parametrize(
    ("case", "message"),
    (
        ("hash", "measurement_ids_hash"),
        ("waterfall", "waterfall"),
        ("partition", "partition"),
    ),
)
def test_evaluation_rejects_tampered_queue_contract(
    case: str,
    message: str,
) -> None:
    api = _evaluation_api()
    queue, truths, observations = _cohort("Set04")
    if case == "hash":
        queue = replace(queue, measurement_ids_hash="0" * 64)
    elif case == "waterfall":
        queue = replace(queue, eligible_truth_count=2)
    else:
        queue = replace(queue, eligible_truth_count=4, frozen_associated_count=4)

    with pytest.raises(ValueError, match=message):
        api.evaluate_locked_method(
            truths,
            queue,
            observations,
            _baseline_predictions(api),
            set_id="Set04",
            run_id="locked-run",
            method="baseline_regression",
            point_calibration_hash="1" * 64,
        )


def test_evaluation_rejects_incomplete_duplicate_or_relabelled_truth_cohort() -> None:
    api = _evaluation_api()
    queue, truths, observations = _cohort("Set04")
    common = {
        "queue": queue,
        "observations": observations,
        "predictions": _baseline_predictions(api),
        "set_id": "Set04",
        "run_id": "locked-run",
        "method": "baseline_regression",
        "point_calibration_hash": "1" * 64,
    }

    with pytest.raises(ValueError, match="eligible truth count"):
        api.evaluate_locked_method(truths[:-1], **common)
    with pytest.raises(ValueError, match="measurement IDs must be unique"):
        api.evaluate_locked_method(
            (*truths[:-1], replace(truths[-1], measurement_id="m1")),
            **common,
        )
    with pytest.raises(ValueError, match="eligible_group differs from set_id"):
        api.evaluate_locked_method(
            tuple(replace(truth, eligible_group="Set05") for truth in truths),
            **common,
        )


def test_evaluation_rejects_queue_spanning_multiple_observation_streams() -> None:
    api = _evaluation_api()
    queue, truths, observations = _cohort("Set04")
    source_window = queue.eligible_windows[0]
    windows = list(queue.eligible_windows)
    windows[1] = replace(
        windows[1],
        clip="other-clip",
        camera_id="other-camera",
        frame_start=source_window.frame_start,
        frame_end=source_window.frame_end,
        tracker_id=source_window.tracker_id,
        component_id=source_window.component_id,
    )
    truth_rows = list(truths)
    truth_rows[1] = replace(
        truth_rows[1],
        clip="other-clip",
        camera_id="other-camera",
        frame_start=source_window.frame_start,
        frame_end=source_window.frame_end,
    )
    predictions = _baseline_predictions(api)
    predictions[1] = replace(
        predictions[1],
        clip="other-clip",
        camera_id="other-camera",
        frame_start=source_window.frame_start,
        frame_end=source_window.frame_end,
        tracker_id=source_window.tracker_id,
        lane_id=None,
    )

    with pytest.raises(ValueError, match="single dataset/clip/camera stream"):
        api.evaluate_locked_method(
            truth_rows,
            replace(queue, eligible_windows=tuple(windows)),
            observations,
            predictions,
            set_id="Set04",
            run_id="locked-run",
            method="baseline_regression",
            point_calibration_hash="1" * 64,
        )


def test_evaluation_rejects_exclusion_missing_from_eligible_truth_cohort() -> None:
    api = _evaluation_api()
    queue, truths, observations = _cohort("Set04")
    queue = replace(
        queue,
        eligible_truth_count=4,
        frozen_associated_count=4,
        exclusions=(
            StructureExclusion(
                measurement_id="ghost",
                reason="insufficient_samples",
                sample_count=0,
                span_s=0.0,
                frame_coverage=0.0,
                maximum_frame_gap=0,
            ),
        ),
    )

    with pytest.raises(ValueError, match="exclusion measurement IDs"):
        api.evaluate_locked_method(
            (*truths, _truth("m4", 1_860, 1_880, "Set04")),
            queue,
            observations,
            _baseline_predictions(api),
            set_id="Set04",
            run_id="locked-run",
            method="baseline_regression",
            point_calibration_hash="1" * 64,
        )


def test_locked_method_evaluation_deep_freezes_metric_payloads() -> None:
    api = _evaluation_api()
    values = [1]
    metrics: dict[str, object] = {"nested": {"values": values}}
    block_metrics: dict[str, object] = {"blocks": {"block": {"n": 1}}}
    stratified_metrics: dict[str, object] = {"lane_id": {"1": {"n": 1}}}

    evaluation = api.LockedMethodEvaluation(
        method="baseline_regression",
        point_calibration_hash="1" * 64,
        interval_calibration_profile=None,
        interval_calibration_sha256=None,
        interval_calibration_input_hash=None,
        eligible_truth_count=0,
        frozen_associated_count=0,
        structure_eligible_count=0,
        predictions=(),
        matches=(),
        metrics=metrics,
        block_metrics=block_metrics,
        stratified_metrics=stratified_metrics,
    )
    values.append(2)
    metrics["changed"] = True
    block_metrics["changed"] = True

    assert evaluation.metrics["nested"]["values"] == (1,)
    assert "changed" not in evaluation.metrics
    assert "changed" not in evaluation.block_metrics
    with pytest.raises(TypeError):
        evaluation.metrics["changed"] = True
    with pytest.raises(TypeError):
        evaluation.block_metrics["blocks"]["block"]["n"] = 2


def test_locked_prediction_enforces_method_specific_uncertainty() -> None:
    api = _evaluation_api()

    with pytest.raises(ValueError, match="baseline_regression forbids speed uncertainty"):
        replace(_baseline_predictions(api)[0], speed_uncertainty_kmh=1.0)
    with pytest.raises(ValueError, match="interval_ols successful prediction requires"):
        replace(_interval_predictions(api)[0], speed_uncertainty_kmh=None)
    for uncertainty in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="speed_uncertainty_kmh must be"):
            replace(_interval_predictions(api)[0], speed_uncertainty_kmh=uncertainty)
    for status in ("rejected", "failed"):
        with pytest.raises(ValueError, match="unsuccessful prediction"):
            replace(
                _interval_predictions(api)[0],
                status=status,
                reason="method_rejected",
                raw_speed_kmh=None,
                predicted_speed_kmh=None,
                speed_uncertainty_kmh=1.0,
            )


def test_cluster_bootstrap_resamples_whole_blocks_with_repetition_and_is_deterministic() -> None:
    api = _evaluation_api()
    queue, matches = _bootstrap_cohort()

    first = api.cluster_bootstrap_ci(
        matches,
        queue,
        set_id="Set05",
        fps=30.0,
    )
    second = api.cluster_bootstrap_ci(
        matches,
        queue,
        set_id="Set05",
        fps=30.0,
    )

    assert first == second
    assert first["block_ids"] == (
        "Set05:utfpr:clip:camera:000000-000060",
        "Set05:utfpr:clip:camera:000060-000120",
    )
    assert first["speed_mae_kmh_ci95"] == (0.0, 10.0)
    assert first["speed_rmse_kmh_ci95"] == (0.0, 10.0)
    assert first["signed_bias_kmh_ci95"] == (0.0, 10.0)
    assert first["fixed_denominator_coverage_ci95"] == (0.5, 1.0)
    assert first["mae_kmh_ci95"] == first["speed_mae_kmh_ci95"]
    assert first["rmse_kmh_ci95"] == first["speed_rmse_kmh_ci95"]
    assert first["bias_kmh_ci95"] == first["signed_bias_kmh_ci95"]
    assert first["coverage_ci95"] == first["fixed_denominator_coverage_ci95"]
    assert first["cluster_bootstrap_iterations"] == 10_000
    assert first["cluster_bootstrap_seed"] == 0


def test_cluster_bootstrap_keeps_same_minute_physical_streams_separate() -> None:
    api = _evaluation_api()
    windows = (
        replace(_window("stream-a", 0, 20, 1), clip="clip-a", camera_id="camera-a"),
        replace(_window("stream-b", 0, 20, 2), clip="clip-b", camera_id="camera-b"),
    )
    queue = StructureEvaluationQueue(
        eligible_truth_count=2,
        frozen_associated_count=2,
        eligible_windows=windows,
        exclusions=(),
        measurement_ids_hash=canonical_hash([window.measurement_id for window in windows]),
    )
    matches = tuple(
        SpeedGroundTruthMatch(
            run_id="locked-run",
            status=MatchStatus.MATCHED,
            clip=window.clip,
            camera_id=window.camera_id,
            measurement_line="window",
            measurement_id=window.measurement_id,
            tracker_id=window.tracker_id,
            gt_speed_kmh=10.0,
            predicted_speed_kmh=10.0,
            eligible_group="Set05",
        )
        for window in windows
    )

    summary = api.cluster_bootstrap_ci(matches, queue, set_id="Set05", fps=30.0)

    assert summary["block_ids"] == (
        "Set05:utfpr:clip-a:camera-a:000000-000060",
        "Set05:utfpr:clip-b:camera-b:000000-000060",
    )
    assert summary["cluster_count"] == 2


def test_cluster_bootstrap_many_keeps_reused_measurement_ids_isolated_by_set() -> None:
    api = _evaluation_api()
    queue, matches = _bootstrap_cohort()
    set04_queue = replace(
        queue,
        eligible_windows=tuple(
            replace(window, clip="set04-clip", camera_id="set04-camera")
            for window in queue.eligible_windows
        ),
    )
    set04_matches = tuple(
        replace(
            match,
            eligible_group="Set04",
            clip="set04-clip",
            camera_id="set04-camera",
        )
        for match in matches
    )
    cohorts = (
        ("Set05", matches, queue),
        ("Set04", set04_matches, set04_queue),
    )

    first = api.cluster_bootstrap_ci_many(cohorts, fps=30.0)
    second = api.cluster_bootstrap_ci_many(cohorts, fps=30.0)

    assert first == second
    assert first["block_ids"] == (
        "Set04:utfpr:set04-clip:set04-camera:000000-000060",
        "Set04:utfpr:set04-clip:set04-camera:000060-000120",
        "Set05:utfpr:clip:camera:000000-000060",
        "Set05:utfpr:clip:camera:000060-000120",
    )
    assert first["cluster_count"] == 4
    assert first["common_cohort_count"] == 80
    assert first["n"] == 60
    assert api.cluster_bootstrap_ci(
        matches,
        queue,
        set_id="Set05",
        fps=30.0,
    ) == api.cluster_bootstrap_ci_many((("Set05", matches, queue),), fps=30.0)


def test_cluster_bootstrap_rejects_physical_windows_with_different_logical_ids() -> None:
    api = _evaluation_api()
    queue, matches = _bootstrap_cohort()
    first_window = queue.eligible_windows[0]
    same_set_windows = list(queue.eligible_windows)
    same_set_windows[1] = replace(
        same_set_windows[1],
        clip=first_window.clip,
        camera_id=first_window.camera_id,
        frame_start=first_window.frame_start,
        frame_end=first_window.frame_end,
        tracker_id=first_window.tracker_id,
    )
    same_set_matches = list(matches)
    same_set_matches[1] = replace(
        same_set_matches[1],
        clip=matches[0].clip,
        camera_id=matches[0].camera_id,
        tracker_id=matches[0].tracker_id,
    )

    with pytest.raises(ValueError, match="duplicate cluster bootstrap physical window"):
        api.cluster_bootstrap_ci(
            same_set_matches,
            replace(queue, eligible_windows=tuple(same_set_windows)),
            set_id="Set05",
            fps=30.0,
        )

    relabelled_windows = tuple(
        replace(window, measurement_id=f"set04-{window.measurement_id}")
        for window in queue.eligible_windows
    )
    relabelled_queue = replace(
        queue,
        eligible_windows=relabelled_windows,
        measurement_ids_hash=canonical_hash(
            [window.measurement_id for window in relabelled_windows]
        ),
    )
    relabelled_matches = tuple(
        replace(
            match,
            measurement_id=f"set04-{match.measurement_id}",
            eligible_group="Set04",
        )
        for match in matches
    )

    with pytest.raises(ValueError, match="duplicate cluster bootstrap physical window"):
        api.cluster_bootstrap_ci_many(
            (("Set05", matches, queue), ("Set04", relabelled_matches, relabelled_queue)),
            fps=30.0,
        )


def test_cluster_bootstrap_rejects_cross_set_relabel() -> None:
    api = _evaluation_api()
    queue, matches = _bootstrap_cohort()

    with pytest.raises(ValueError, match="eligible_group differs from set_id"):
        api.cluster_bootstrap_ci_many((("Set04", matches, queue),), fps=30.0)


def test_cluster_bootstrap_rejects_same_physical_windows_relabelled_across_sets() -> None:
    api = _evaluation_api()
    queue, matches = _bootstrap_cohort()
    relabelled = tuple(replace(match, eligible_group="Set04") for match in matches)

    with pytest.raises(ValueError, match="duplicate cluster bootstrap physical window"):
        api.cluster_bootstrap_ci_many(
            (("Set05", matches, queue), ("Set04", relabelled, queue)),
            fps=30.0,
        )


@pytest.mark.parametrize(
    "field",
    ("clip", "camera_id", "tracker_id", "truth_frame_index"),
)
def test_cluster_bootstrap_rejects_match_identity_outside_queue_window(
    field: str,
) -> None:
    api = _evaluation_api()
    queue, matches = _bootstrap_cohort()
    if field == "clip":
        first = replace(matches[0], clip="other-clip")
    elif field == "camera_id":
        first = replace(matches[0], camera_id="other-camera")
    elif field == "tracker_id":
        first = replace(matches[0], tracker_id=999)
    else:
        first = replace(matches[0], truth_frame_index=21)
    mismatched = (first, *matches[1:])

    with pytest.raises(ValueError, match="physical identity differs from queue"):
        api.cluster_bootstrap_ci_many((("Set05", mismatched, queue),), fps=30.0)


def _cohort(
    set_id: str,
) -> tuple[
    StructureEvaluationQueue,
    tuple[SpeedGroundTruthEvent, ...],
    tuple[MetricObservationV2, ...],
]:
    windows = (
        _window("m1", 0, 20, 1),
        _window("m2", 1_800, 1_820, 2),
        _window("m3", 1_830, 1_850, 3),
    )
    queue = StructureEvaluationQueue(
        eligible_truth_count=3,
        frozen_associated_count=3,
        eligible_windows=windows,
        exclusions=(),
        measurement_ids_hash=canonical_hash([window.measurement_id for window in windows]),
    )
    truths = tuple(
        SpeedGroundTruthEvent(
            dataset_id="utfpr",
            clip="clip",
            camera_id="camera",
            measurement_id=window.measurement_id,
            measurement_line="window",
            gt_speed_kmh=10.0 * index,
            source="locked-xml",
            lane_id="truth-secret",
            frame_start=window.frame_start,
            frame_end=window.frame_end,
            eligible_group=set_id,
        )
        for index, window in enumerate(windows, start=1)
    )
    observations = tuple(
        _observation(
            frame_index=window.frame_start,
            tracker_id=window.tracker_id,
            lane_id=str(window.tracker_id),
            distance_m=float(window.tracker_id * 5),
        )
        for window in windows
    )
    return queue, truths, observations


def _baseline_predictions(api: ModuleType) -> list[Any]:
    common = {
        "method": "baseline_regression",
        "dataset_id": "utfpr",
        "clip": "clip",
        "camera_id": "camera",
        "point_calibration_hash": "1" * 64,
    }
    return [
        api.LockedPrediction(
            **common,
            measurement_id="m1",
            frame_start=0,
            frame_end=20,
            tracker_id=1,
            status="success",
            reason=None,
            lane_id="1",
            raw_speed_kmh=10.0,
            predicted_speed_kmh=11.0,
            speed_uncertainty_kmh=None,
            sample_count=21,
        ),
        api.LockedPrediction(
            **common,
            measurement_id="m2",
            frame_start=1_800,
            frame_end=1_820,
            tracker_id=2,
            status="rejected",
            reason="mixed_lane",
            lane_id="2",
            raw_speed_kmh=None,
            predicted_speed_kmh=None,
            speed_uncertainty_kmh=None,
            sample_count=21,
        ),
        api.LockedPrediction(
            **common,
            measurement_id="m3",
            frame_start=1_830,
            frame_end=1_850,
            tracker_id=3,
            status="failed",
            reason="fit_failed",
            lane_id="3",
            raw_speed_kmh=None,
            predicted_speed_kmh=None,
            speed_uncertainty_kmh=None,
            sample_count=21,
        ),
    ]


def _interval_predictions(api: ModuleType) -> list[Any]:
    return [
        replace(
            prediction,
            method="interval_ols",
            point_calibration_hash=None,
            interval_calibration_profile="interval_ols",
            interval_calibration_sha256="2" * 64,
            interval_calibration_input_hash="3" * 64,
            speed_uncertainty_kmh=(2.0 if prediction.status == "success" else None),
        )
        for prediction in _baseline_predictions(api)
    ]


def _bootstrap_cohort() -> tuple[
    StructureEvaluationQueue,
    tuple[SpeedGroundTruthMatch, ...],
]:
    windows: list[FrozenAssociationWindow] = []
    matches: list[SpeedGroundTruthMatch] = []
    for index in range(40):
        second_block = index >= 20
        measurement_id = f"b{index:02d}"
        frame_start = 1_800 if second_block else 0
        windows.append(_window(measurement_id, frame_start, frame_start + 20, index + 1))
        success = not second_block or index < 30
        matches.append(
            SpeedGroundTruthMatch(
                run_id="locked-run",
                status=MatchStatus.MATCHED if success else MatchStatus.UNMATCHED_TRUTH,
                clip="clip",
                camera_id="camera",
                measurement_line="window",
                measurement_id=measurement_id,
                tracker_id=index + 1,
                gt_speed_kmh=10.0,
                predicted_speed_kmh=(20.0 if second_block else 10.0) if success else None,
                eligible_group="Set05",
            )
        )
    queue = StructureEvaluationQueue(
        eligible_truth_count=40,
        frozen_associated_count=40,
        eligible_windows=tuple(windows),
        exclusions=(),
        measurement_ids_hash=canonical_hash([window.measurement_id for window in windows]),
    )
    return queue, tuple(matches)


def _truth(
    measurement_id: str,
    frame_start: int,
    frame_end: int,
    set_id: str,
) -> SpeedGroundTruthEvent:
    return SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="clip",
        camera_id="camera",
        measurement_id=measurement_id,
        measurement_line="window",
        gt_speed_kmh=10.0,
        source="locked-xml",
        lane_id="truth-secret",
        frame_start=frame_start,
        frame_end=frame_end,
        eligible_group=set_id,
    )


def _window(
    measurement_id: str,
    frame_start: int,
    frame_end: int,
    tracker_id: int,
) -> FrozenAssociationWindow:
    return FrozenAssociationWindow(
        dataset_id="utfpr",
        clip="clip",
        camera_id="camera",
        measurement_id=measurement_id,
        frame_start=frame_start,
        frame_end=frame_end,
        tracker_id=tracker_id,
        component_id=tracker_id,
    )


def _observation(
    *,
    frame_index: int,
    tracker_id: int,
    lane_id: str,
    distance_m: float,
) -> MetricObservationV2:
    return MetricObservationV2(
        schema_version=2,
        frame_index=frame_index,
        timestamp_s=frame_index / 30.0,
        tracker_id=tracker_id,
        component_id=tracker_id,
        class_id=2,
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        detection_confidence=0.9,
        ground_contact_point_px=(5.0, 10.0),
        ground_contact_source="bbox_bottom_center",
        ground_contact_sigma_px=(1.0, 1.0),
        world_point_m=(0.0, distance_m),
        world_covariance_m2=((1.0, 0.0), (0.0, 1.0)),
        lane_id=lane_id,
        auxiliary_velocity_mps=None,
        auxiliary_velocity_covariance_m2ps2=None,
        auxiliary_velocity_confidence=None,
    )
