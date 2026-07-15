from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.utfpr import geometry_tail_scale_run as runner
from ops.evidence.utfpr.metric_development.runner import DevelopmentPrediction


def test_config_rejects_non_set01_before_reading_inputs(tmp_path: Path) -> None:
    source = (
        Path(__file__).resolve().parents[6] / "data/tests/utfpr_set01_geometry_tail_scale_v1.yaml"
    )
    config = tmp_path / "forbidden.yaml"
    config.write_text(source.read_text().replace("set_id: Set01", "set_id: Set03", 1))

    with pytest.raises(ValueError, match="only utfpr/Set01/dev"):
        runner.load_geometry_tail_scale_config(config, tmp_path)


def test_v1_config_preserves_covariance_unaware_archived_protocol() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = runner.load_geometry_tail_scale_config(
        repo_root / "data/tests/utfpr_set01_geometry_tail_scale_v1.yaml",
        repo_root,
    )

    assert config.protocol_version == 1
    assert config.experiment_id == "kalman_q0.20_zero_geometry_tail_scale_v1"
    assert config.corrective is False
    assert config.covariance_aware_legacy_kalman is False


def test_v2_config_freezes_covariance_aware_corrective_protocol() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = runner.load_geometry_tail_scale_config(
        repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml",
        repo_root,
    )

    assert config.protocol_version == 2
    assert config.experiment_id == "kalman_q0.20_zero_geometry_tail_scale_corrective_v2"
    assert config.corrective is True
    assert config.covariance_aware_legacy_kalman is True
    assert config.output_path == (
        repo_root / "data/outputs/evidence/utfpr/set01_geometry_tail_scale_corrective_v2"
    )


def test_cli_defaults_to_repository_root(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_geometry_tail_scale_v1.yaml"
    captured: dict[str, Path] = {}

    def fake_run(config: Path, root: Path) -> Path:
        captured["config"] = config
        captured["root"] = root
        return root / "output"

    monkeypatch.setattr(runner, "run_set01_geometry_tail_scale", fake_run)
    assert runner.main(["--config", str(config_path)]) == 0
    assert captured == {"config": config_path, "root": repo_root}


def test_file_snapshot_rejects_input_mutation(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_bytes(b"before")
    snapshot = {str(source): hashlib.sha256(source.read_bytes()).hexdigest()}

    runner._verify_file_snapshot(snapshot)
    source.write_bytes(b"after")

    with pytest.raises(ValueError, match="input changed during the experiment"):
        runner._verify_file_snapshot(snapshot)


def test_distance_band_uses_only_inclusive_window_and_less_or_equal_boundaries() -> None:
    prediction = {"frame_start": 10, "frame_end": 12, "tracker_id": 1}
    rows = (
        _observation(frame=9, y=999.0, lane="1"),
        _observation(frame=10, y=1.0, lane="1"),
        _observation(frame=11, y=1.5, lane="2"),
        _observation(frame=12, y=2.0, lane="3"),
        _observation(frame=13, y=-999.0, lane="1"),
    )

    assert runner.distance_band_for_window(rows, prediction, (1.0, 2.0)) == "mid"
    assert (
        runner.distance_band_for_window(
            tuple(replace(row, world_point_m=(0.0, 1.0)) for row in rows[1:4]),
            prediction,
            (1.0, 2.0),
        )
        == "low"
    )
    assert (
        runner.distance_band_for_window(
            tuple(replace(row, world_point_m=(0.0, 2.0)) for row in rows[1:4]),
            prediction,
            (1.0, 2.0),
        )
        == "mid"
    )


def test_scale_observations_changes_entire_target_track_only() -> None:
    observations = (
        _observation(frame=1, y=1.0, tracker_id=1),
        _observation(frame=10, y=1.0, tracker_id=1),
        _observation(frame=20, y=1.0, tracker_id=1),
        _observation(frame=10, y=1.0, tracker_id=2),
    )
    predictions = {
        "m1": {"tracker_id": 1, "frame_start": 10, "frame_end": 10},
    }

    scaled = runner._scale_observations(
        observations,
        ("m1",),
        predictions,
        {"m1": "low"},
        {"low": 2.0},
    )

    for before, after in zip(observations[:3], scaled[:3], strict=True):
        assert after.world_covariance_m2 == ((2.0, 0.0), (0.0, 2.0))
        assert replace(after, world_covariance_m2=before.world_covariance_m2) == before
    assert scaled[3] == observations[3]


def test_replacement_gate_requires_point_and_nis_noninferiority() -> None:
    comparator = {
        "point": {"mae_kmh": 1.0, "rmse_kmh": 1.2, "coverage": 1.0},
        "nis": {"p95": 4.9, "above_9_21_ratio": 0.009},
    }
    passing = runner._replacement_gate(
        {"mae_kmh": 0.9, "rmse_kmh": 1.1, "coverage": 1.0},
        {"p95": 4.8, "above_9_21_ratio": 0.008},
        comparator,
    )
    assert passing["passed"] is True
    failing = runner._replacement_gate(
        {"mae_kmh": 0.9, "rmse_kmh": 1.1, "coverage": 1.0},
        {"p95": 5.0, "above_9_21_ratio": 0.008},
        comparator,
    )
    assert failing["passed"] is False


def test_runner_refuses_existing_output_before_reading_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_geometry_tail_scale_v1.yaml"
    output_path = tmp_path / "existing"
    output_path.mkdir()
    frozen = replace(
        runner.load_geometry_tail_scale_config(config_path, repo_root),
        output_path=output_path,
    )
    monkeypatch.setattr(runner, "load_geometry_tail_scale_config", lambda *_args: frozen)
    monkeypatch.setattr(
        runner,
        "_load_lane_tail_comparator",
        lambda *_args: pytest.fail("runner read an input before rejecting existing output"),
    )

    with pytest.raises(FileExistsError):
        runner.run_set01_geometry_tail_scale(config_path, repo_root)


def test_public_runner_routes_v2_without_entering_v1_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml"
    frozen = replace(
        runner.load_geometry_tail_scale_config(config_path, repo_root),
        output_path=tmp_path / "corrective",
    )
    monkeypatch.setattr(runner, "load_geometry_tail_scale_config", lambda *_args: frozen)
    monkeypatch.setattr(
        runner,
        "_load_lane_tail_comparator",
        lambda *_args: pytest.fail("v2 entered the v1 input path"),
    )
    monkeypatch.setattr(
        runner,
        "_run_set01_geometry_tail_scale_corrective",
        lambda config: config.output_path,
    )

    assert runner.run_set01_geometry_tail_scale(config_path, repo_root) == frozen.output_path


def test_corrective_runner_publishes_invalid_before_reraising_without_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml"
    config = replace(
        runner.load_geometry_tail_scale_config(config_path, repo_root),
        output_path=tmp_path / "corrective",
    )
    engagements = list(_passing_engagements())
    engagements[2] = {**engagements[2], "state_changed_count": 0}
    blind = SimpleNamespace(fold_engagements=tuple(engagements))
    published: list[tuple[object, BaseException]] = []
    monkeypatch.setattr(runner, "_run_corrective_blind_stage", lambda _config: blind)
    monkeypatch.setattr(
        runner,
        "_load_corrective_effect_inputs",
        lambda *_args: pytest.fail("effect inputs loaded before engagement"),
    )
    monkeypatch.setattr(
        runner,
        "_publish_invalid_corrective_run",
        lambda _config, result, error: published.append((result, error)),
    )

    with pytest.raises(runner.TreatmentNotEngagedError) as captured:
        runner._run_set01_geometry_tail_scale_corrective(config)

    assert published == [(blind, captured.value)]


@pytest.mark.parametrize(
    "count_name",
    ("scaled_R_count", "state_changed_count", "raw_prediction_changed_count"),
)
def test_corrective_engagement_rejects_zero_counts(count_name: str) -> None:
    engagements = list(_passing_engagements())
    engagements[1] = {**engagements[1], count_name: 0}

    with pytest.raises(runner.TreatmentNotEngagedError, match=count_name):
        runner._require_treatment_engagement(engagements)


def test_corrective_engagement_rejects_status_reason_mask_change() -> None:
    engagements = list(_passing_engagements())
    engagements[1] = {
        **engagements[1],
        "treatment_status_reason_mask": tuple(
            reversed(engagements[1]["control_status_reason_mask"])
        ),
    }
    runner._require_treatment_engagement(engagements)

    engagements[1] = {
        **engagements[1],
        "treatment_status_reason_mask": (("m1", "rejected", "no_speed"),),
    }

    with pytest.raises(runner.TreatmentNotEngagedError, match="status/reason"):
        runner._require_treatment_engagement(engagements)


def test_corrective_engagement_requires_exact_unique_frozen_folds() -> None:
    engagements = _passing_engagements()
    runner._require_treatment_engagement(engagements)

    with pytest.raises(runner.TreatmentNotEngagedError, match="D0-D3"):
        runner._require_treatment_engagement(engagements[:-1])
    duplicate = (*engagements[:-1], {**engagements[-1], "validation_block": "D2"})
    with pytest.raises(runner.TreatmentNotEngagedError, match="D0-D3"):
        runner._require_treatment_engagement(duplicate)


@pytest.mark.parametrize(
    ("control_hash", "treatment_hash"),
    (
        ("control_covariance_input_hash", "treatment_covariance_input_hash"),
        ("control_state_hash", "treatment_state_hash"),
        ("control_raw_prediction_hash", "treatment_raw_prediction_hash"),
    ),
)
def test_corrective_engagement_rejects_changed_count_with_identical_hashes(
    control_hash: str,
    treatment_hash: str,
) -> None:
    engagements = list(_passing_engagements())
    engagements[1] = {
        **engagements[1],
        treatment_hash: engagements[1][control_hash],
    }

    with pytest.raises(runner.TreatmentNotEngagedError, match="hash"):
        runner._require_treatment_engagement(engagements)


def test_corrective_engagement_rejects_missing_folds() -> None:
    with pytest.raises(runner.TreatmentNotEngagedError, match="fold"):
        runner._require_treatment_engagement(())


def test_corrective_covariance_hash_is_order_stable_and_field_sensitive() -> None:
    observations = (
        _observation(frame=2, y=2.0),
        _observation(frame=1, y=1.0),
    )

    expected = runner._covariance_input_hash(observations, {1})
    assert runner._covariance_input_hash(tuple(reversed(observations)), {1}) == expected
    assert runner._covariance_input_hash(observations, {1, 99}) != expected
    changed = replace(
        observations[0],
        world_covariance_m2=((2.0, 0.0), (0.0, 1.0)),
    )
    assert runner._covariance_input_hash((changed, observations[1]), {1}) != expected
    changed_identity = replace(observations[0], class_id=3)
    assert runner._covariance_input_hash((changed_identity, observations[1]), {1}) != expected


def test_corrective_state_hash_is_order_stable_and_field_sensitive() -> None:
    reports = (
        _state_report(frame=2, velocity_x=2.0),
        _state_report(frame=1, velocity_x=1.0),
    )

    expected = runner._state_hash(reports, {1})
    assert runner._state_hash(tuple(reversed(reports)), {1}) == expected
    assert runner._state_hash(reports, {1, 99}) != expected
    changed = _state_report(frame=2, velocity_x=3.0)
    assert runner._state_hash((changed, reports[1]), {1}) != expected


def test_corrective_raw_prediction_hash_is_order_stable_and_field_sensitive() -> None:
    predictions = (
        _prediction("m2", raw_speed_kmh=20.0),
        _prediction("m1", raw_speed_kmh=10.0),
    )

    expected = runner._raw_prediction_hash(predictions, {"m1", "m2"})
    assert runner._raw_prediction_hash(tuple(reversed(predictions)), {"m1", "m2"}) == expected
    assert runner._raw_prediction_hash(predictions, {"m1", "m2", "missing"}) != expected
    changed = replace(predictions[0], raw_speed_kmh=21.0, calibrated_speed_kmh=21.0)
    assert runner._raw_prediction_hash((changed, predictions[1]), {"m1", "m2"}) != expected


def test_corrective_fold_scale_hash_is_mapping_order_stable_and_field_sensitive() -> None:
    lineage = {
        "validation_block": "block_1",
        "training_measurement_ids_hash": "a" * 64,
        "validation_measurement_ids_hash": "b" * 64,
        "distance_band_scales": {"low": 1.0, "mid": 1.5, "high": 2.0},
    }

    expected = runner._fold_scale_hash(lineage)
    reordered = dict(reversed(tuple(lineage.items())))
    assert runner._fold_scale_hash(reordered) == expected
    changed = {**lineage, "distance_band_scales": {"low": 1.0, "mid": 1.6, "high": 2.0}}
    assert runner._fold_scale_hash(changed) != expected


def test_corrective_identity_projection_ignores_truth_and_speed_derived_fields() -> None:
    expected_ids = ("m1", "m2")
    original = _source_prediction_bytes(derived_value=10.0)
    changed_derived = _source_prediction_bytes(derived_value=999.0)

    projected = runner._project_prediction_identity_windows(original, expected_ids)
    assert runner._project_prediction_identity_windows(changed_derived, expected_ids) == projected
    assert tuple(row.measurement_id for row in projected) == expected_ids
    assert tuple(row.tracker_id for row in projected) == (1, 2)


def test_corrective_identity_projection_requires_one_row_per_measurement() -> None:
    content = _source_prediction_bytes(derived_value=10.0)
    duplicate = json.dumps(
        {
            "candidate_id": "kalman_q0.20_zero",
            "dataset_id": "utfpr",
            "clip": "Set01_video01.h264",
            "camera_id": "utfpr_set01",
            "measurement_id": "m1",
            "frame_start": 1,
            "frame_end": 10,
            "tracker_id": 1,
        },
        sort_keys=True,
    ).encode("utf-8")

    with pytest.raises(ValueError, match="exactly one identity row"):
        runner._project_prediction_identity_windows(content + duplicate + b"\n", ("m1", "m2"))


def test_corrective_folds_are_rebuilt_from_physical_window_midpoints() -> None:
    midpoints_s = (30.0, 90.0, 150.0, 210.0)
    predictions = {
        f"m{index}": {
            "frame_start": round(midpoint * 30.15) - 1,
            "frame_end": round(midpoint * 30.15) + 1,
        }
        for index, midpoint in enumerate(midpoints_s)
    }

    folds = runner._gt_blind_folds(predictions)

    assert tuple(fold.validation_block for fold in folds) == ("D0", "D1", "D2", "D3")
    assert tuple(fold.validation_measurement_ids for fold in folds) == (
        ("m0",),
        ("m1",),
        ("m2",),
        ("m3",),
    )
    assert folds[0].training_measurement_ids == ("m1", "m2", "m3")


def test_corrective_fold_runs_covariance_aware_control_and_treatment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observations = (
        _observation(frame=1, y=1.0, tracker_id=1),
        _observation(frame=2, y=1.0, tracker_id=1),
        _observation(frame=1, y=2.0, tracker_id=2),
        _observation(frame=2, y=2.0, tracker_id=2),
    )
    structural_predictions = {
        "m1": {"tracker_id": 1, "frame_start": 1, "frame_end": 2},
        "m2": {"tracker_id": 2, "frame_start": 1, "frame_end": 2},
    }
    fold = runner.lane.FrozenTailFold(
        validation_block="D0",
        training_measurement_ids=("m2",),
        validation_measurement_ids=("m1",),
    )
    candidate = next(
        item for item in runner.development_candidates() if item.candidate_id == "kalman_q0.20_zero"
    )
    replay_calls: list[tuple[tuple[MetricObservationV2, ...], bool]] = []

    monkeypatch.setattr(
        runner,
        "_fit_fold_scales",
        lambda *_args: (
            {"low": 2.0, "mid": 2.0, "high": 2.0},
            {"low": 1, "mid": 1, "high": 1},
            {"low": 10, "mid": 10, "high": 10},
        ),
    )

    def fake_replay(rows, **kwargs):
        frozen_rows = tuple(rows)
        enabled = kwargs["covariance_aware_legacy_kalman"]
        replay_calls.append((frozen_rows, enabled))
        scaled = frozen_rows[0].world_covariance_m2[0][0] > 1.0
        reports = [
            _state_report(frame=row.frame_index, velocity_x=2.0 if scaled else 1.0)
            for row in frozen_rows
            if row.tracker_id == 1
        ]
        return SimpleNamespace(reports=reports)

    def fake_aggregate(_queue, rows, _reports, **_kwargs):
        frozen_rows = tuple(rows)
        scaled = frozen_rows[0].world_covariance_m2[0][0] > 1.0
        speed = 20.0 if scaled else 10.0
        return (_prediction("m1", raw_speed_kmh=speed), _prediction("m2", raw_speed_kmh=speed))

    monkeypatch.setattr(runner, "replay_metric_observations_v2", fake_replay)
    monkeypatch.setattr(runner, "aggregate_profile_predictions", fake_aggregate)

    result = runner._run_corrective_fold(
        fold=fold,
        observations=observations,
        structural_predictions=structural_predictions,
        observations_by_tracker=runner.lane._observations_by_tracker(observations),
        condition_by_measurement={"m1": "low", "m2": "low"},
        queue=SimpleNamespace(),
        candidate=candidate,
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="c" * 64,
        clip="Set01_video01.h264",
        camera_id="utfpr_set01",
    )

    assert len(replay_calls) == 2
    assert replay_calls[0] == (observations, True)
    assert replay_calls[1][1] is True
    assert all(row.world_covariance_m2 == ((2.0, 0.0), (0.0, 2.0)) for row in replay_calls[1][0])
    assert result.engagement["scaled_R_count"] == 2
    assert result.engagement["state_changed_count"] == 2
    assert result.engagement["raw_prediction_changed_count"] == 1
    assert result.engagement["control_status_reason_mask"] == (("m1", "success", None),)
    assert result.engagement["treatment_status_reason_mask"] == (("m1", "success", None),)


def test_corrective_blind_provenance_excludes_truth_and_effect_inputs() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = runner.load_geometry_tail_scale_config(
        repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml",
        repo_root,
    )

    paths = runner._corrective_blind_dataset_paths(config)

    assert paths == (
        config.config_path,
        config.development_dir / "manifest.json",
        config.development_dir / "structure_queue.json",
        config.development_dir / "predictions.jsonl",
        config.metric_cache_path / "metric_cache_manifest.json",
        config.metric_cache_path / "metric_observations.jsonl",
        config.point_calibration_path,
    )
    forbidden = {
        config.truth_events_path,
        config.lane_tail_audit_path,
        config.development_dir / "candidate_metrics.json",
        config.development_dir / "block_metrics.json",
    }
    assert forbidden.isdisjoint(paths)


def test_corrective_blind_stage_executes_each_frozen_fold_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = runner.load_geometry_tail_scale_config(
        repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml",
        repo_root,
    )
    folds = tuple(runner.lane.FrozenTailFold(block, (), ()) for block in ("D0", "D1", "D2", "D3"))
    context = SimpleNamespace(
        folds=folds,
        observations=(),
        structural_predictions={},
        observations_by_tracker={},
        condition_by_measurement={},
        queue=SimpleNamespace(),
        candidate=SimpleNamespace(),
        lane_affines={},
        point_calibration_hash="c" * 64,
        clip="Set01_video01.h264",
        camera_id="utfpr_set01",
    )
    calls: list[str] = []
    monkeypatch.setattr(runner, "_load_corrective_blind_context", lambda _config: context)

    def fake_fold(**kwargs):
        block = kwargs["fold"].validation_block
        calls.append(block)
        return SimpleNamespace(engagement=_passing_engagement(block))

    monkeypatch.setattr(runner, "_run_corrective_fold", fake_fold)

    result = runner._run_corrective_blind_stage(config)

    assert calls == ["D0", "D1", "D2", "D3"]
    assert result.fold_engagements == tuple(
        _passing_engagement(block) for block in ("D0", "D1", "D2", "D3")
    )


def test_corrective_blind_context_never_calls_truth_or_effect_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    source_config = runner.load_geometry_tail_scale_config(
        repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml",
        repo_root,
    )
    config = replace(
        source_config,
        development_dir=tmp_path / "development",
        metric_cache_path=tmp_path / "cache",
        point_calibration_path=tmp_path / "point_calibration.json",
        output_path=tmp_path / "output",
    )
    measurement_ids, predictions_bytes, observations = _blind_identity_fixture()
    source_bytes = {
        "manifest.json": json.dumps(
            {
                "artifact_kind": "utfpr_set01_metric_development",
                "dataset_id": "utfpr",
                "set_id": "Set01",
                "split": "dev",
            }
        ).encode("utf-8"),
        "structure_queue.json": json.dumps({"measurement_ids": list(measurement_ids)}).encode(
            "utf-8"
        ),
        "predictions.jsonl": predictions_bytes,
    }
    read_paths: list[Path] = []

    def fake_read_verified(path: Path, _expected_sha256: str) -> bytes:
        read_paths.append(path)
        if path.name not in source_bytes:
            pytest.fail(f"blind stage read forbidden source: {path}")
        return source_bytes[path.name]

    monkeypatch.setattr(runner.lane, "_read_verified", fake_read_verified)
    monkeypatch.setattr(runner.lane, "_source_manifest_matches", lambda *_args: None)
    monkeypatch.setattr(runner.lane, "_queue_ids", lambda _payload: measurement_ids)
    monkeypatch.setattr(
        runner,
        "load_metric_observation_cache",
        lambda *_args, **_kwargs: SimpleNamespace(
            manifest={
                "set_id": "Set01",
                "split": "dev",
                "metric_observation_projection_hash": config.metric_observation_projection_hash,
            },
            observations=observations,
        ),
    )
    monkeypatch.setattr(runner, "load_point_calibration_artifact", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(runner, "_validate_point_calibration_source", lambda *_args: None)
    monkeypatch.setattr(
        runner,
        "_artifact_lane_affines",
        lambda _artifact: {"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (1.0, 0.0)},
    )

    def fake_build_queue(frozen, _observations):
        return runner.StructureEvaluationQueue(
            eligible_truth_count=101,
            frozen_associated_count=78,
            eligible_windows=frozen.windows,
            exclusions=(),
            measurement_ids_hash=runner.lane._MEASUREMENT_IDS_HASH,
        )

    monkeypatch.setattr(runner, "build_structure_evaluation_queue", fake_build_queue)

    dataset_paths = runner._corrective_blind_dataset_paths(config)
    hashes = {str(path): "c" * 64 for path in dataset_paths}
    hashes[str(config.config_path)] = config.config_sha256
    hashes[str(config.point_calibration_path)] = config.point_calibration_sha256
    for key in (
        "development_manifest_sha256",
        "structure_queue_sha256",
        "predictions_sha256",
    ):
        hashes[str(config.development_dir / runner.lane._SOURCE_FILES[key])] = config.source_hashes[
            key
        ]
    monkeypatch.setattr(runner, "sha256_file", lambda path: hashes[str(path)])
    monkeypatch.setattr(
        runner,
        "repository_provenance",
        lambda *_args, **_kwargs: pytest.fail("blind stage read Git or dependency lock"),
    )
    forbidden = (
        "_load_lane_tail_comparator",
        "load_truth_events_csv",
        "load_ground_truth_associations_csv",
        "evaluate_oof_candidate",
    )
    for name in forbidden:
        monkeypatch.setattr(
            runner,
            name,
            lambda *_args, _name=name, **_kwargs: pytest.fail(
                f"blind stage called forbidden {_name}"
            ),
        )
    monkeypatch.setattr(
        runner.lane,
        "_verify_static_inputs",
        lambda *_args: pytest.fail("blind stage called bulk effect loader"),
    )
    monkeypatch.setattr(
        runner.lane,
        "_source_folds",
        lambda *_args: pytest.fail("blind stage read block metrics"),
    )

    context = runner._load_corrective_blind_context(config)

    assert tuple(path.name for path in read_paths) == (
        "manifest.json",
        "structure_queue.json",
        "predictions.jsonl",
    )
    assert context.queue.structure_eligible_count == 72
    assert tuple(fold.validation_block for fold in context.folds) == ("D0", "D1", "D2", "D3")
    assert len(context.identity_windows_hash) == 64
    assert context.dataset_snapshot == hashes


def test_invalid_corrective_publication_contains_only_self_hashed_engagement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml"
    config = replace(
        runner.load_geometry_tail_scale_config(config_path, repo_root),
        output_path=tmp_path / "invalid",
    )
    engagements = list(_passing_engagements())
    engagements[0] = {**engagements[0], "scaled_R_count": 0}
    dependency_lock_hash = runner.sha256_file(repo_root / "uv.lock")
    context = SimpleNamespace(
        identity_windows_hash="d" * 64,
        dataset_snapshot={},
    )
    blind = SimpleNamespace(context=context, fold_engagements=tuple(engagements))
    error = runner.TreatmentNotEngagedError("D0: scaled_R_count must be positive")
    monkeypatch.setattr(
        runner,
        "repository_provenance",
        lambda *args, **kwargs: {
            "git_commit": "a" * 40,
            "git_dirty": False,
            "dependency_lock_hash": dependency_lock_hash,
            "dataset_file_hashes": {},
        },
    )

    runner._publish_invalid_corrective_run(config, blind, error)

    assert {path.name for path in config.output_path.iterdir()} == {
        "engagement.json",
        "manifest.json",
    }
    engagement_bytes = (config.output_path / "engagement.json").read_bytes()
    engagement = json.loads(engagement_bytes)
    engagement_hash = engagement.pop("engagement_hash")
    assert engagement_hash == runner.canonical_hash(engagement)
    assert engagement["status"] == "invalid"
    assert engagement["reason"] == "treatment_not_engaged"
    assert engagement["selection_eligible"] is False
    assert engagement["may_trigger_set03"] is False
    manifest = json.loads((config.output_path / "manifest.json").read_bytes())
    assert manifest["engagement_hash"] == engagement_hash
    assert manifest["output_hashes"] == {
        "engagement.json": hashlib.sha256(engagement_bytes).hexdigest()
    }


def test_corrective_effect_loader_rejects_truth_window_identity_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = runner.load_geometry_tail_scale_config(
        repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml",
        repo_root,
    )
    measurement_ids, predictions_bytes, _observations = _blind_identity_fixture()
    projected = runner._project_prediction_identity_windows(predictions_bytes, measurement_ids)
    drifted = (replace(projected[0], tracker_id=999, component_id=999), *projected[1:])
    blind = SimpleNamespace(
        context=SimpleNamespace(
            source_manifest={},
            projected_windows=projected,
            observations=(),
            structural_predictions={},
            folds=(),
        )
    )
    development = SimpleNamespace(
        bundle_manifest_path=tmp_path / "bundle_manifest.json",
        bundle_manifest_sha256="bundle-hash",
        associations_path=tmp_path / "associations.csv",
        association_artifact_hash="association-hash",
    )
    monkeypatch.setattr(
        runner.lane,
        "_verify_static_inputs",
        lambda _config: ({}, {}, {}, {}),
    )
    monkeypatch.setattr(
        runner.lane,
        "_development_source_config",
        lambda *_args: development,
    )
    monkeypatch.setattr(
        runner,
        "sha256_file",
        lambda path: (
            config.truth_events_sha256 if path == config.truth_events_path else "bundle-hash"
        ),
    )
    monkeypatch.setattr(
        runner,
        "association_artifact_hash",
        lambda _path: "association-hash",
    )
    truths = tuple(SimpleNamespace(dataset_id="utfpr", eligible_group="Set01") for _ in range(101))
    monkeypatch.setattr(runner, "load_truth_events_csv", lambda _path: truths)
    monkeypatch.setattr(runner, "load_ground_truth_associations_csv", lambda _path: ())
    monkeypatch.setattr(
        runner,
        "freeze_association_windows",
        lambda *_args: runner.FrozenAssociationWindows(101, 78, tuple(drifted)),
    )
    monkeypatch.setattr(
        runner,
        "build_structure_evaluation_queue",
        lambda *_args: runner.StructureEvaluationQueue(
            eligible_truth_count=101,
            frozen_associated_count=78,
            eligible_windows=tuple(drifted),
            exclusions=(),
            measurement_ids_hash=runner.lane._MEASUREMENT_IDS_HASH,
        ),
    )
    monkeypatch.setattr(
        runner.lane,
        "_source_folds",
        lambda *_args: pytest.fail("effect loader audited folds before window identity"),
    )
    monkeypatch.setattr(
        runner,
        "_load_lane_tail_comparator",
        lambda *_args: pytest.fail("effect loader read comparator before window identity"),
    )

    with pytest.raises(ValueError, match="window identity differs"):
        runner._load_corrective_effect_inputs(config, blind)


def test_corrective_effect_loader_rechecks_truth_hash_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = runner.load_geometry_tail_scale_config(
        repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml",
        repo_root,
    )
    blind = SimpleNamespace(context=SimpleNamespace(source_manifest={}))
    development = SimpleNamespace(
        bundle_manifest_path=tmp_path / "bundle_manifest.json",
        bundle_manifest_sha256="bundle-hash",
        associations_path=tmp_path / "associations.csv",
        association_artifact_hash="association-hash",
    )
    monkeypatch.setattr(
        runner.lane,
        "_verify_static_inputs",
        lambda _config: ({}, {}, {}, {}),
    )
    monkeypatch.setattr(
        runner.lane,
        "_development_source_config",
        lambda *_args: development,
    )

    def fake_sha256(path: Path) -> str:
        if path == development.bundle_manifest_path:
            return development.bundle_manifest_sha256
        if path == config.truth_events_path:
            return "tampered-truth"
        raise AssertionError(path)

    monkeypatch.setattr(runner, "sha256_file", fake_sha256)
    monkeypatch.setattr(
        runner,
        "association_artifact_hash",
        lambda _path: development.association_artifact_hash,
    )
    monkeypatch.setattr(
        runner,
        "load_truth_events_csv",
        lambda _path: pytest.fail("tampered truth was parsed"),
    )

    with pytest.raises(ValueError, match="truth events SHA256 mismatch"):
        runner._load_corrective_effect_inputs(config, blind)


def test_corrective_effect_loader_rechecks_truth_hash_after_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = runner.load_geometry_tail_scale_config(
        repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml",
        repo_root,
    )
    blind = SimpleNamespace(context=SimpleNamespace(source_manifest={}))
    development = SimpleNamespace(
        bundle_manifest_path=tmp_path / "bundle_manifest.json",
        bundle_manifest_sha256="bundle-hash",
        associations_path=tmp_path / "associations.csv",
        association_artifact_hash="association-hash",
    )
    monkeypatch.setattr(
        runner.lane,
        "_verify_static_inputs",
        lambda _config: ({}, {}, {}, {}),
    )
    monkeypatch.setattr(
        runner.lane,
        "_development_source_config",
        lambda *_args: development,
    )
    truth_hash_calls = 0

    def fake_sha256(path: Path) -> str:
        nonlocal truth_hash_calls
        if path == development.bundle_manifest_path:
            return development.bundle_manifest_sha256
        if path == config.truth_events_path:
            truth_hash_calls += 1
            if truth_hash_calls == 1:
                return config.truth_events_sha256
            return "tampered-after-parse"
        raise AssertionError(path)

    monkeypatch.setattr(runner, "sha256_file", fake_sha256)
    monkeypatch.setattr(
        runner,
        "association_artifact_hash",
        lambda _path: development.association_artifact_hash,
    )
    monkeypatch.setattr(runner, "load_truth_events_csv", lambda _path: ())
    monkeypatch.setattr(
        runner,
        "load_ground_truth_associations_csv",
        lambda _path: pytest.fail("associations loaded after truth changed"),
    )

    with pytest.raises(ValueError, match="truth events SHA256 mismatch"):
        runner._load_corrective_effect_inputs(config, blind)

    assert truth_hash_calls == 2


def test_corrective_effect_loader_rejects_frozen_provenance_hash_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = runner.load_geometry_tail_scale_config(
        repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml",
        repo_root,
    )
    measurement_ids, predictions_bytes, _observations = _blind_identity_fixture()
    projected = runner._project_prediction_identity_windows(predictions_bytes, measurement_ids)
    blind = SimpleNamespace(
        context=SimpleNamespace(
            source_manifest={},
            projected_windows=projected,
            observations=(),
            structural_predictions={},
            folds=(),
        )
    )
    development = SimpleNamespace(
        bundle_manifest_path=tmp_path / "bundle_manifest.json",
        bundle_manifest_sha256="bundle-hash",
        associations_path=tmp_path / "associations.csv",
        association_artifact_hash="association-hash",
    )
    monkeypatch.setattr(
        runner.lane,
        "_verify_static_inputs",
        lambda _config: ({}, {}, {}, {}),
    )
    monkeypatch.setattr(
        runner.lane,
        "_development_source_config",
        lambda *_args: development,
    )
    monkeypatch.setattr(
        runner,
        "sha256_file",
        lambda path: (
            config.truth_events_sha256 if path == config.truth_events_path else "bundle-hash"
        ),
    )
    monkeypatch.setattr(
        runner,
        "association_artifact_hash",
        lambda _path: development.association_artifact_hash,
    )
    truths = tuple(SimpleNamespace(dataset_id="utfpr", eligible_group="Set01") for _ in range(101))
    monkeypatch.setattr(runner, "load_truth_events_csv", lambda _path: truths)
    monkeypatch.setattr(runner, "load_ground_truth_associations_csv", lambda _path: ())
    monkeypatch.setattr(
        runner,
        "freeze_association_windows",
        lambda *_args: runner.FrozenAssociationWindows(101, 78, projected),
    )
    monkeypatch.setattr(
        runner,
        "build_structure_evaluation_queue",
        lambda *_args: runner.StructureEvaluationQueue(
            eligible_truth_count=101,
            frozen_associated_count=78,
            eligible_windows=projected,
            exclusions=(),
            measurement_ids_hash=runner.lane._MEASUREMENT_IDS_HASH,
        ),
    )
    monkeypatch.setattr(runner.lane, "_source_folds", lambda *_args: ())
    monkeypatch.setattr(runner, "_load_lane_tail_comparator", lambda *_args: {})
    dataset_paths = (
        config.config_path,
        *(config.development_dir / filename for filename in runner.lane._SOURCE_FILES.values()),
        development.bundle_manifest_path,
        config.truth_events_path,
        development.associations_path,
        config.metric_cache_path / "metric_cache_manifest.json",
        config.metric_cache_path / "metric_observations.jsonl",
        config.point_calibration_path,
        config.lane_tail_audit_path,
    )
    dataset_snapshot = {str(path): "unconstrained-hash" for path in dataset_paths}
    dataset_snapshot.update(
        {
            str(config.config_path): "0" * 64,
            **{
                str(config.development_dir / filename): config.source_hashes[key]
                for key, filename in runner.lane._SOURCE_FILES.items()
            },
            str(development.bundle_manifest_path): development.bundle_manifest_sha256,
            str(config.truth_events_path): config.truth_events_sha256,
            str(config.point_calibration_path): config.point_calibration_sha256,
            str(config.lane_tail_audit_path): config.lane_tail_audit_sha256,
        }
    )
    monkeypatch.setattr(
        runner,
        "repository_provenance",
        lambda *_args, **_kwargs: {
            "dependency_lock_hash": "d" * 64,
            "dataset_file_hashes": dataset_snapshot,
        },
    )

    with pytest.raises(ValueError, match="snapshot differs from a frozen input hash"):
        runner._load_corrective_effect_inputs(config, blind)


def test_corrective_effect_evaluates_control_and_treatment_on_same_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = runner.load_geometry_tail_scale_config(
        repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml",
        repo_root,
    )
    fold_runs = tuple(
        SimpleNamespace(
            fold=runner.lane.FrozenTailFold(block, (), (f"m{index}",)),
            control_predictions=(_prediction(f"m{index}", raw_speed_kmh=10.0),),
            treatment_predictions=(_prediction(f"m{index}", raw_speed_kmh=20.0),),
            control_observations=(f"control-{block}",),
            treatment_observations=(f"treatment-{block}",),
        )
        for index, block in enumerate(("D0", "D1", "D2", "D3"))
    )
    blind = SimpleNamespace(
        context=SimpleNamespace(queue="fixed-queue"),
        fold_runs=fold_runs,
    )
    effect = SimpleNamespace(truths=("truths",))
    calls: list[tuple[str, str, tuple[object, ...]]] = []

    def fake_evaluate(queue, predictions, observations, truths):
        assert queue == "fixed-queue"
        assert truths == ("truths",)
        rows = tuple(predictions)
        calls.append((rows[0].candidate_id, rows[0].measurement_id, tuple(observations)))
        return SimpleNamespace(candidate_id=rows[0].candidate_id)

    combined: list[tuple[tuple[str, ...], tuple[str, ...], str]] = []

    def fake_combine(_queue, evaluations, validation_blocks, *, diagnostic_kind):
        candidate_ids = tuple(row.candidate_id for row in evaluations)
        blocks = tuple(validation_blocks)
        combined.append((candidate_ids, blocks, diagnostic_kind))
        return SimpleNamespace(candidate_id=candidate_ids[0])

    monkeypatch.setattr(runner, "evaluate_oof_candidate", fake_evaluate)
    monkeypatch.setattr(runner.lane, "_combine_fold_evaluations", fake_combine)

    control, treatment = runner._evaluate_corrective_arms(config, blind, effect)

    assert len(calls) == 8
    assert all(call[0] == f"{config.experiment_id}_control" for call in calls[::2])
    assert all(call[0] == config.experiment_id for call in calls[1::2])
    assert tuple(call[2][0] for call in calls[::2]) == (
        "control-D0",
        "control-D1",
        "control-D2",
        "control-D3",
    )
    assert tuple(call[2][0] for call in calls[1::2]) == (
        "treatment-D0",
        "treatment-D1",
        "treatment-D2",
        "treatment-D3",
    )
    assert tuple(row[1] for row in combined) == (
        ("D0", "D1", "D2", "D3"),
        ("D0", "D1", "D2", "D3"),
    )
    assert control.candidate_id == f"{config.experiment_id}_control"
    assert treatment.candidate_id == config.experiment_id


def test_corrective_success_uses_covariance_aware_control_as_primary_comparator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = replace(
        runner.load_geometry_tail_scale_config(
            repo_root / "data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml",
            repo_root,
        ),
        output_path=tmp_path / "success",
    )
    context = SimpleNamespace(
        identity_windows_hash="b" * 64,
        dataset_snapshot={},
        queue="queue",
        observations=(),
    )
    blind = SimpleNamespace(
        context=context,
        fold_engagements=_passing_engagements(),
        fold_runs=(),
    )
    effect = SimpleNamespace(
        provenance={
            "git_commit": "a" * 40,
            "git_dirty": False,
            "dependency_lock_hash": runner.sha256_file(repo_root / "uv.lock"),
        },
        dataset_snapshot={},
        dependency_lock_hash=runner.sha256_file(repo_root / "uv.lock"),
        development="development",
        candidate_metrics={},
        block_metrics={},
        comparator={
            "point": {"mae_kmh": 9.0, "rmse_kmh": 9.0, "coverage": 1.0},
            "nis": {"p95": 5.0, "above_9_21_ratio": 0.01},
        },
    )
    control = SimpleNamespace(
        candidate_id=f"{config.experiment_id}_control",
        pooled_metrics={
            "mae_kmh": 2.0,
            "rmse_kmh": 3.0,
            "coverage": 1.0,
            "denominator": 72,
        },
        block_metrics={
            "blocks": {
                block: {"mae_kmh": 2.0, "rmse_kmh": 3.0} for block in ("D0", "D1", "D2", "D3")
            },
            "macro": {},
        },
    )
    treatment = SimpleNamespace(
        candidate_id=config.experiment_id,
        pooled_metrics={
            "mae_kmh": 1.0,
            "rmse_kmh": 2.0,
            "coverage": 1.0,
            "denominator": 72,
        },
        block_metrics={
            "blocks": {
                block: {"mae_kmh": 1.0, "rmse_kmh": 2.0} for block in ("D0", "D1", "D2", "D3")
            },
            "macro": {},
        },
    )
    monkeypatch.setattr(
        runner,
        "_evaluate_corrective_arms",
        lambda *_args: (control, treatment),
    )
    monkeypatch.setattr(
        runner,
        "_corrective_nis_audit_and_gates",
        lambda _blind: (
            {"control": {"overall": {}}, "treatment": {"overall": {}}},
            {"passed": True},
            {"passed": True},
        ),
        raising=False,
    )
    monkeypatch.setattr(
        runner.lane,
        "_baseline_metrics",
        lambda *_args: (
            {"mae_kmh": 8.0, "rmse_kmh": 8.0, "coverage": 1.0},
            {"blocks": {}, "macro": {}},
        ),
    )
    monkeypatch.setattr(runner, "_replacement_gate", lambda *_args: {"passed": True})
    monkeypatch.setattr(runner, "_stratified_payload", lambda *_args: {"rows": []})
    monkeypatch.setattr(
        runner.lane,
        "_oof_predictions_payload",
        lambda evaluation: f"{evaluation.candidate_id}\n".encode(),
    )

    output = runner._run_corrective_effect_stage(config, blind, effect)

    assert output == config.output_path
    assert {path.name for path in output.iterdir()} == {
        "engagement.json",
        "audit.json",
        "control_predictions.jsonl",
        "treatment_predictions.jsonl",
        "stratified_metrics.json",
        "manifest.json",
    }
    engagement = json.loads((output / "engagement.json").read_bytes())
    audit = json.loads((output / "audit.json").read_bytes())
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert audit["engagement_hash"] == engagement["engagement_hash"]
    assert manifest["engagement_hash"] == engagement["engagement_hash"]
    assert audit["primary_comparison"] == ("covariance_aware_treatment_vs_covariance_aware_control")
    assert audit["gates"]["primary_control"]["passed"] is True
    assert audit["selection_eligible"] is False
    assert manifest["may_trigger_set03"] is False


def _observation(
    *,
    frame: int,
    y: float,
    tracker_id: int = 1,
    lane: str = "1",
) -> MetricObservationV2:
    return MetricObservationV2(
        schema_version=2,
        frame_index=frame,
        timestamp_s=frame / 30.15,
        tracker_id=tracker_id,
        component_id=tracker_id,
        class_id=2,
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        detection_confidence=0.9,
        ground_contact_point_px=(5.0, 10.0),
        ground_contact_source="bbox_bottom",
        ground_contact_sigma_px=(0.0, 0.0),
        world_point_m=(0.0, y),
        world_covariance_m2=((1.0, 0.0), (0.0, 1.0)),
        lane_id=lane,
        auxiliary_velocity_mps=None,
        auxiliary_velocity_covariance_m2ps2=None,
        auxiliary_velocity_confidence=None,
    )


def _passing_engagement(validation_block: str) -> dict[str, object]:
    mask = (("m1", "success", None), ("m2", "success", None))
    scale_lineage = {
        "validation_block": validation_block,
        "training_measurement_ids_hash": "1" * 64,
        "validation_measurement_ids_hash": "2" * 64,
        "distance_band_scales": {"high": 1.0, "low": 1.0, "mid": 1.0},
    }
    return {
        "validation_block": validation_block,
        "scaled_R_count": 1,
        "state_changed_count": 1,
        "raw_prediction_changed_count": 1,
        "control_status_reason_mask": mask,
        "treatment_status_reason_mask": mask,
        "control_status_reason_mask_hash": runner.canonical_hash(mask),
        "treatment_status_reason_mask_hash": runner.canonical_hash(mask),
        "control_covariance_input_hash": "b" * 64,
        "treatment_covariance_input_hash": "c" * 64,
        "control_state_hash": "d" * 64,
        "treatment_state_hash": "e" * 64,
        "control_raw_prediction_hash": "f" * 64,
        "treatment_raw_prediction_hash": "0" * 64,
        "scale_lineage": scale_lineage,
        "fold_scale_hash": runner._fold_scale_hash(scale_lineage),
    }


def _passing_engagements() -> tuple[dict[str, object], ...]:
    return tuple(_passing_engagement(block) for block in ("D0", "D1", "D2", "D3"))


def _state_report(*, frame: int, velocity_x: float) -> dict[str, object]:
    return {
        "frame_index": frame,
        "timestamp_sec": frame / 30.15,
        "active_tracks": [
            {
                "frame_index": frame,
                "tracker_id": 1,
                "velocity_x_mps": velocity_x,
                "velocity_y_mps": 0.5,
            }
        ],
    }


def _prediction(measurement_id: str, *, raw_speed_kmh: float) -> DevelopmentPrediction:
    return DevelopmentPrediction(
        candidate_id="kalman_q0.20_zero",
        dataset_id="utfpr",
        clip="Set01_video01.h264",
        camera_id="utfpr_set01",
        measurement_id=measurement_id,
        frame_start=1,
        frame_end=10,
        tracker_id=1,
        status="success",
        reason=None,
        lane_id="1",
        raw_speed_kmh=raw_speed_kmh,
        calibrated_speed_kmh=raw_speed_kmh,
        point_calibration_hash="c" * 64,
        sample_count=10,
    )


def _source_prediction_bytes(*, derived_value: float) -> bytes:
    rows = []
    for index, measurement_id in enumerate(("m1", "m2"), start=1):
        rows.append(
            {
                "candidate_id": "kalman_q0.20_zero",
                "dataset_id": "utfpr",
                "clip": "Set01_video01.h264",
                "camera_id": "utfpr_set01",
                "measurement_id": measurement_id,
                "frame_start": index,
                "frame_end": index + 9,
                "tracker_id": index,
                "raw_speed_kmh": derived_value,
                "calibrated_speed_kmh": derived_value + 1.0,
                "lane_id": str(index),
                "status": "success" if derived_value < 100.0 else "rejected",
                "reason": None if derived_value < 100.0 else "changed",
                "gt_speed_kmh": derived_value + 2.0,
                "truth_lane_id": f"truth-{index}",
            }
        )
    rows.append(
        {
            **rows[0],
            "candidate_id": "adaptive_fusion_q0.05_two_point",
        }
    )
    return b"".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        for row in rows
    )


def _blind_identity_fixture() -> tuple[tuple[str, ...], bytes, tuple[MetricObservationV2, ...]]:
    measurement_ids: list[str] = []
    prediction_rows: list[dict[str, object]] = []
    observations: list[MetricObservationV2] = []
    for index in range(72):
        measurement_id = f"m{index:03d}"
        block = index % 4
        midpoint_s = 30.0 + 60.0 * block + 0.25 * (index // 4)
        frame = round(midpoint_s * 30.15)
        tracker_id = index + 1
        lane_id = str(index % 3 + 1)
        measurement_ids.append(measurement_id)
        prediction_rows.append(
            {
                "candidate_id": "kalman_q0.20_zero",
                "dataset_id": "utfpr",
                "clip": "Set01_video01.h264",
                "camera_id": "utfpr_set01",
                "measurement_id": measurement_id,
                "frame_start": frame,
                "frame_end": frame,
                "tracker_id": tracker_id,
                "raw_speed_kmh": 999.0,
                "calibrated_speed_kmh": 999.0,
                "lane_id": "truth-derived-and-ignored",
            }
        )
        observations.append(
            _observation(
                frame=frame,
                y=float(index % 3 + 1),
                tracker_id=tracker_id,
                lane=lane_id,
            )
        )
    content = b"".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        for row in prediction_rows
    )
    return tuple(measurement_ids), content, tuple(observations)
