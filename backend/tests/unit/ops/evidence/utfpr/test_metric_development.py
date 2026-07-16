from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import replace
from pathlib import Path

import pytest
from domain.speed.evidence import SpeedGroundTruthEvent
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
)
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
    assert "oof_mae_not_better" in by_id["full_q0.05_zero_gap0"]["reasons"]
    assert "nis_p95_above_5_99" in by_id["kalman_q0.05_zero"]["reasons"]
    assert ledger["selection_basis"] == "candidate_specific_purged_oof_only"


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
    assert by_id["interval_ols"] == {
        "candidate_id": "interval_ols",
        "admitted": False,
        "reasons": ["outside_preregistered_search_space"],
        "oof_mae_kmh": 0.5,
        "oof_rmse_kmh": 1.0,
        "coverage": 1.0,
    }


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
    block = {
        "denominator": 18,
        "n": 18,
        "coverage": 1.0,
        "mae_kmh": mae,
        "rmse_kmh": rmse,
        "median_ae_kmh": mae,
        "p95_ae_kmh": rmse,
        "bias_kmh": 0.0,
    }
    return CandidateOOFEvaluation(
        candidate_id=candidate_id,
        oof_predictions=(),
        folds=(),
        pooled_metrics={**block, "denominator": 72, "n": 72},
        block_metrics={
            "blocks": {block_id: dict(block) for block_id in ("D0", "D1", "D2", "D3")},
            "macro": {"mae_kmh": mae, "rmse_kmh": rmse, "coverage": 1.0},
        },
        resubstitution_diagnostic={
            "selection_eligible": False,
            "metrics": {"mae_kmh": resubstitution_mae},
        },
    )


def _passing_nis() -> dict[str, object]:
    return {
        "applicable": True,
        "admission_scale": 1.0,
        "scales": {"1": {"mean": 2.0, "p95": 5.0, "above_9_21_ratio": 0.005}},
    }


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
