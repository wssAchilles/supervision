from __future__ import annotations

import hashlib
import json
import platform
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ops.evidence.utfpr.interval_validation.__main__ as interval_main
import ops.evidence.utfpr.interval_validation.inputs as interval_inputs
import ops.evidence.utfpr.interval_validation.preflight as interval_preflight
import ops.evidence.utfpr.interval_validation.runner as interval_runner
import pytest
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    MatchStatus,
    SpeedGroundTruthEvent,
)
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.core import canonical_hash, sha256_file, write_truth_events_csv
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
)
from ops.evidence.utfpr.interval_validation.runner import (
    compare_set03_point_metrics,
    create_attempt_marker,
    evaluate_set03_inputs,
    execute_controlled_attempt,
    fit_set03_interval_calibration,
    load_interval_validation_config,
    nominate_set01_candidate,
    predict_interval_ols,
    publish_set03_result,
    recompute_set01_calibration,
    run_frozen_set03_interval_validation,
    run_set01_preflight,
)
from ops.evidence.utfpr.tuning_run.artifact_io import json_bytes, load_json_mapping

_REPO_ROOT = Path(__file__).resolve().parents[6]
_CONFIG_PATH = _REPO_ROOT / "data/tests/utfpr_set03_interval_ols_candidate_v1.yaml"


def _candidate_metrics() -> dict[str, Any]:
    def candidate(mae: float, rmse: float, resub_mae: float) -> dict[str, Any]:
        return {
            "pooled_oof": {
                "denominator": 72,
                "n": 72,
                "success_count": 72,
                "rejected_count": 0,
                "failed_count": 0,
                "coverage": 1.0,
                "mae_kmh": mae,
                "rmse_kmh": rmse,
            },
            "resubstitution_diagnostic": {"metrics": {"mae_kmh": resub_mae, "rmse_kmh": resub_mae}},
        }

    return {
        "denominator": 72,
        "candidates": {
            "interval_ols": candidate(0.68, 0.93, 99.0),
            "interval_huber": candidate(0.69, 0.92, 0.01),
        },
    }


def test_set01_nomination_uses_pooled_oof_mae_then_rmse_not_resubstitution() -> None:
    assert nominate_set01_candidate(_candidate_metrics()) == "interval_ols"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n", 71),
        ("success_count", 71),
        ("rejected_count", 1),
        ("failed_count", 1),
        ("coverage", 0.99),
    ],
)
def test_set01_nomination_rejects_incomplete_exploratory_candidate(
    field: str,
    value: int | float,
) -> None:
    metrics = deepcopy(_candidate_metrics())
    metrics["candidates"]["interval_huber"]["pooled_oof"][field] = value

    with pytest.raises(ValueError, match="72 successful pooled OOF rows"):
        nominate_set01_candidate(metrics)


def _set01_calibration_fixture() -> tuple[list[dict[str, Any]], list[SpeedGroundTruthEvent]]:
    affines = {
        "1": (0.9, 2.0),
        "2": (1.1, 1.0),
        "3": (1.05, 0.5),
    }
    rows: list[dict[str, Any]] = []
    truths: list[SpeedGroundTruthEvent] = []
    for index in range(72):
        lane_id = "1" if index < 18 else "2" if index < 42 else "3"
        measurement_id = f"Set01:fixture:{index:03d}"
        raw_speed = 20.0 + index
        slope, offset = affines[lane_id]
        rows.append(
            {
                "candidate_id": "interval_ols",
                "measurement_id": measurement_id,
                "lane_id": lane_id,
                "raw_speed_kmh": raw_speed,
                "status": "success",
                "reason": None,
            }
        )
        truths.append(
            SpeedGroundTruthEvent(
                dataset_id="utfpr",
                clip="fixture.mp4",
                camera_id="fixture",
                measurement_id=measurement_id,
                measurement_line="line",
                gt_speed_kmh=slope * raw_speed + offset,
                source="unit_fixture",
                frame_start=index * 10,
                frame_end=index * 10 + 9,
                eligible_group="Set01",
            )
        )
    return rows, truths


def test_set01_calibration_recomputes_from_72_rows_with_canonical_order() -> None:
    rows, truths = _set01_calibration_fixture()
    evidence = recompute_set01_calibration(rows, truths)
    reordered = recompute_set01_calibration(reversed(rows), reversed(truths))
    ordered_rows = sorted(rows, key=lambda row: row["measurement_id"])
    truth_by_id = {truth.measurement_id: truth for truth in truths}

    assert evidence == reordered
    assert evidence.measurement_ids_hash == canonical_hash(
        [row["measurement_id"] for row in ordered_rows]
    )
    assert evidence.raw_payload_hash == canonical_hash(
        [
            {
                key: row[key]
                for key in ("lane_id", "measurement_id", "raw_speed_kmh", "reason", "status")
            }
            for row in ordered_rows
        ]
    )
    assert evidence.calibration_input_hash == canonical_hash(
        [
            {
                "measurement_id": row["measurement_id"],
                "lane_id": row["lane_id"],
                "raw_speed_kmh": row["raw_speed_kmh"],
                "gt_speed_kmh": truth_by_id[row["measurement_id"]].gt_speed_kmh,
            }
            for row in ordered_rows
        ]
    )
    assert evidence.calibration.lane_affine_fallbacks == ()
    assert dict(evidence.calibration.lane_sample_counts) == {"1": 18, "2": 24, "3": 30}
    affines = dict(evidence.calibration.lane_affines)
    assert affines["1"] == pytest.approx((0.9, 2.0))
    assert affines["2"] == pytest.approx((1.1, 1.0))
    assert affines["3"] == pytest.approx((1.05, 0.5))


@pytest.mark.parametrize("failure", ["missing", "failed", "nonpositive", "fallback"])
def test_set01_calibration_rejects_incomplete_or_invalid_rows(failure: str) -> None:
    rows, truths = _set01_calibration_fixture()
    if failure == "missing":
        rows.pop()
    elif failure == "failed":
        rows[0].update(status="failed", reason="fixture_failure", raw_speed_kmh=None)
    elif failure == "nonpositive":
        rows[0]["raw_speed_kmh"] = 0.0
    else:
        for row in rows[:18]:
            row["raw_speed_kmh"] = 20.0

    with pytest.raises(ValueError):
        recompute_set01_calibration(rows, truths)


def test_controlled_attempt_preflight_failure_does_not_create_marker(tmp_path: Any) -> None:
    marker = tmp_path / "result.attempt.json"
    set03_calls: list[str] = []

    def fail_preflight() -> None:
        raise ValueError("fixture preflight failure")

    with pytest.raises(ValueError, match="fixture preflight failure"):
        execute_controlled_attempt(
            marker,
            run_id="fixture-run",
            candidate_config_hash="a" * 64,
            git_commit="b" * 40,
            dependency_lock_hash="c" * 64,
            started_at="2026-07-15T00:00:00+00:00",
            preflight=fail_preflight,
            run_set03=lambda: set03_calls.append("called"),
        )

    assert not marker.exists()
    assert set03_calls == []


def test_controlled_attempt_existing_marker_never_calls_set03(tmp_path: Any) -> None:
    marker = tmp_path / "result.attempt.json"
    marker.write_text("already consumed", encoding="utf-8")
    set03_calls: list[str] = []

    with pytest.raises(FileExistsError):
        execute_controlled_attempt(
            marker,
            run_id="fixture-run",
            candidate_config_hash="a" * 64,
            git_commit="b" * 40,
            dependency_lock_hash="c" * 64,
            started_at="2026-07-15T00:00:00+00:00",
            preflight=lambda: None,
            run_set03=lambda: set03_calls.append("called"),
        )

    assert set03_calls == []
    assert marker.read_text(encoding="utf-8") == "already consumed"


def test_controlled_attempt_records_failed_marker_when_set03_fails(tmp_path: Any) -> None:
    marker = tmp_path / "result.attempt.json"

    def fail_set03() -> None:
        raise RuntimeError("fixture Set03 hash failure")

    with pytest.raises(RuntimeError, match="fixture Set03 hash failure"):
        execute_controlled_attempt(
            marker,
            run_id="fixture-run",
            candidate_config_hash="a" * 64,
            git_commit="b" * 40,
            dependency_lock_hash="c" * 64,
            started_at="2026-07-15T00:00:00+00:00",
            preflight=lambda: None,
            run_set03=fail_set03,
        )

    failed = load_json_mapping(marker.read_bytes(), "attempt marker")
    assert failed["status"] == "failed"
    assert failed["failure_type"] == "RuntimeError"
    assert failed["failure_message"] == "fixture Set03 hash failure"
    assert failed["phase"] == "set03_validation"
    assert isinstance(failed["failed_at"], str)
    assert failed["candidate_config_hash"] == "a" * 64
    assert failed["git_commit"] == "b" * 40
    assert failed["dependency_lock_hash"] == "c" * 64
    assert failed["run_id"] == "fixture-run"
    assert failed["started_at"] == "2026-07-15T00:00:00+00:00"


def test_frozen_set03_failure_is_recorded_and_cannot_be_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen = load_interval_validation_config(_CONFIG_PATH, _REPO_ROOT)
    config = replace(
        frozen,
        repo_root=tmp_path,
        output_path=tmp_path / "result",
        attempt_marker_path=tmp_path / "result.attempt.json",
    )
    monkeypatch.setattr(
        interval_runner,
        "run_set01_preflight",
        lambda _: SimpleNamespace(
            git_commit="b" * 40,
            provenance={"dependency_lock_hash": "c" * 64},
        ),
    )
    monkeypatch.setattr(
        interval_runner,
        "load_set03_inputs",
        lambda _: (_ for _ in ()).throw(ValueError("fixture Set03 input drift")),
    )

    with pytest.raises(ValueError, match="fixture Set03 input drift"):
        run_frozen_set03_interval_validation(
            config,
            started_at="2026-07-15T00:00:00+00:00",
        )

    failed = load_json_mapping(config.attempt_marker_path.read_bytes(), "attempt marker")
    assert failed["status"] == "failed"
    assert failed["failure_type"] == "ValueError"
    assert failed["failure_message"] == "fixture Set03 input drift"
    with pytest.raises(FileExistsError):
        run_frozen_set03_interval_validation(
            config,
            started_at="2026-07-15T00:01:00+00:00",
        )


def _window(measurement_id: str, tracker_id: int, frame_start: int) -> FrozenAssociationWindow:
    return FrozenAssociationWindow(
        dataset_id="utfpr",
        clip="fixture.mp4",
        camera_id="fixture",
        measurement_id=measurement_id,
        frame_start=frame_start,
        frame_end=frame_start + 7,
        tracker_id=tracker_id,
        component_id=tracker_id,
    )


def _queue(*windows: FrozenAssociationWindow) -> StructureEvaluationQueue:
    measurement_ids = [window.measurement_id for window in windows]
    return StructureEvaluationQueue(
        eligible_truth_count=len(windows),
        frozen_associated_count=len(windows),
        eligible_windows=windows,
        exclusions=(),
        measurement_ids_hash=canonical_hash(measurement_ids),
    )


def _observation(
    window: FrozenAssociationWindow,
    offset: int,
    *,
    lane_id: str | None,
    noise: float = 0.0,
) -> MetricObservationV2:
    frame_index = window.frame_start + offset
    timestamp = frame_index / 10.0
    return MetricObservationV2(
        schema_version=2,
        frame_index=frame_index,
        timestamp_s=timestamp,
        tracker_id=window.tracker_id,
        component_id=window.component_id,
        class_id=2,
        bbox_xyxy=(10.0, 20.0, 30.0, 40.0),
        detection_confidence=0.9,
        ground_contact_point_px=(20.0, 40.0),
        ground_contact_source="unit_fixture",
        ground_contact_sigma_px=(1.0, 2.0),
        world_point_m=(3.0, 10.0 * timestamp + noise),
        world_covariance_m2=((0.04, 0.0), (0.0, 0.09)),
        lane_id=lane_id,
        auxiliary_velocity_mps=None,
        auxiliary_velocity_covariance_m2ps2=None,
        auxiliary_velocity_confidence=None,
    )


def test_interval_prediction_applies_affine_and_abs_slope_uncertainty_once() -> None:
    window = _window("m1", 1, 0)
    observations = [
        _observation(window, offset, lane_id="1", noise=0.02 * (offset % 3)) for offset in range(8)
    ]

    prediction = predict_interval_ols(
        _queue(window),
        observations,
        lane_affines={"1": (-2.0, 100.0)},
    )[0]

    assert prediction.status == "success"
    assert prediction.raw_speed_kmh is not None
    assert prediction.raw_speed_uncertainty_kmh is not None
    assert prediction.predicted_speed_kmh == pytest.approx(-2.0 * prediction.raw_speed_kmh + 100.0)
    assert prediction.speed_uncertainty_kmh == pytest.approx(
        2.0 * prediction.raw_speed_uncertainty_kmh
    )


def test_interval_prediction_emits_one_status_per_id_and_rejects_nonunique_lane() -> None:
    valid = _window("valid", 1, 0)
    mixed = _window("mixed", 2, 10)
    unknown = _window("unknown", 3, 20)
    observations = [
        *[_observation(valid, offset, lane_id="1") for offset in range(8)],
        *[_observation(mixed, offset, lane_id="1" if offset % 2 else "2") for offset in range(8)],
        *[_observation(unknown, offset, lane_id=None) for offset in range(8)],
    ]

    predictions = predict_interval_ols(
        _queue(valid, mixed, unknown),
        observations,
        lane_affines={"1": (1.0, 0.0), "2": (1.0, 0.0)},
    )

    assert [row.measurement_id for row in predictions] == ["mixed", "unknown", "valid"]
    assert len({row.measurement_id for row in predictions}) == 3
    assert {row.status for row in predictions} <= {"success", "rejected", "failed"}
    assert {row.measurement_id: row.reason for row in predictions} == {
        "mixed": "mixed_lane",
        "unknown": "unknown_lane",
        "valid": None,
    }


def test_versioned_interval_validation_config_is_frozen_and_upstream_bound() -> None:
    config = load_interval_validation_config(_CONFIG_PATH, _REPO_ROOT)

    assert (
        config.config_sha256 == "ca7ed584468299cec45bab451119a3fa5a04ac5f2395168d3e25fd63f8769256"
    )
    assert config.run_id == "utfpr-set03-interval-ols-prospective-v1"
    assert config.candidate_id == "interval_ols"
    assert config.fixed_upstream_observations == {
        "detector_model": "yolo11n.pt",
        "detector_model_hash": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
        "detector_confidence_threshold": 0.25,
        "allowed_class_ids": [2, 3, 5, 7],
        "tracker": "ByteTrack",
        "fps": 30.15,
    }
    assert config.attempt_marker_path == config.output_path.with_name(
        config.output_path.name + ".attempt.json"
    )


def test_interval_validation_config_rejects_whitespace_only_hash_drift(tmp_path: Path) -> None:
    config_path = tmp_path / "candidate.yaml"
    config_path.write_bytes(_CONFIG_PATH.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="frozen SHA256"):
        load_interval_validation_config(config_path, _REPO_ROOT)


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        (("protocol_version: 1", "protocol_version: 1\nprotocol_version: 1"), "duplicate"),
        (("fps: 30.15", "fps: .nan"), "finite"),
        (
            (
                "exploratory_candidates: [interval_ols, interval_huber]",
                "exploratory_candidates: [interval_ols]",
            ),
            "exploratory candidates",
        ),
        (("tracker: ByteTrack", "tracker: OtherTracker"), "upstream"),
    ],
)
def test_interval_validation_config_rejects_strict_boundary_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: tuple[str, str],
    message: str,
) -> None:
    source = _CONFIG_PATH.read_text(encoding="utf-8").replace(*replacement, 1).encode()
    config_path = tmp_path / "candidate.yaml"
    config_path.write_bytes(source)
    monkeypatch.setattr(
        interval_preflight,
        "_FROZEN_CONFIG_SHA256",
        hashlib.sha256(source).hexdigest(),
    )

    with pytest.raises(ValueError, match=message):
        load_interval_validation_config(config_path, _REPO_ROOT)


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        (("protocol_version: 1", "protocol_version: 1\nunexpected: true"), "config fields"),
        (("method: interval_ols", "method: interval_huber"), "estimator"),
        (("denominator: 72", "denominator: 71"), "Set01"),
        (("fallback_allowed: false", "fallback_allowed: true"), "Set01 per-lane affine"),
        (("eligible_truth_count: 409", "eligible_truth_count: 408"), "Set03"),
        (("denominator: 239", "denominator: 238"), "historical baseline"),
        (("block_seconds: 60", "block_seconds: 61"), "stratification"),
        (
            ("cluster_bootstrap_iterations: 10000", "cluster_bootstrap_iterations: 9999"),
            "interval calibration",
        ),
        (
            (
                "interval_coverage_used_for_advance: false",
                "interval_coverage_used_for_advance: true",
            ),
            "advancement",
        ),
        (
            (
                "set03_interval_ols_prospective_v1.attempt.json",
                "wrong.attempt.json",
            ),
            "attempt marker",
        ),
    ],
)
def test_interval_validation_config_rejects_frozen_section_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: tuple[str, str],
    message: str,
) -> None:
    source = _CONFIG_PATH.read_text(encoding="utf-8").replace(*replacement, 1).encode()
    config_path = tmp_path / "candidate.yaml"
    config_path.write_bytes(source)
    monkeypatch.setattr(
        interval_preflight,
        "_FROZEN_CONFIG_SHA256",
        hashlib.sha256(source).hexdigest(),
    )

    with pytest.raises(ValueError, match=message):
        load_interval_validation_config(config_path, _REPO_ROOT)


def _set01_preflight_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> interval_runner.IntervalValidationConfig:
    root = tmp_path / "repo"
    root.mkdir()
    config_path = root / "candidate.yaml"
    config_path.write_bytes(_CONFIG_PATH.read_bytes())
    config = load_interval_validation_config(config_path, root)
    development_dir = root / "set01_development"
    development_dir.mkdir()
    manifest_path = development_dir / "manifest.json"
    predictions_path = development_dir / "predictions.jsonl"
    metrics_path = development_dir / "candidate_metrics.json"
    truth_path = root / "set01_truth.csv"
    rows, truths = _set01_calibration_fixture()
    manifest_path.write_bytes(json_bytes({"artifact_kind": "unit_fixture"}))
    predictions_path.write_bytes(
        b"".join(
            (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode() for row in rows
        )
    )
    metrics_path.write_bytes(json_bytes(_candidate_metrics()))
    write_truth_events_csv(truth_path, truths)
    evidence = recompute_set01_calibration(rows, truths)
    lanes = {
        lane_id: {
            "slope": affine[0],
            "offset": affine[1],
            "n": dict(evidence.calibration.lane_sample_counts)[lane_id],
        }
        for lane_id, affine in evidence.calibration.lane_affines
    }
    set01 = {
        **config.set01,
        "development_dir": development_dir.relative_to(root).as_posix(),
        "development_manifest_sha256": sha256_file(manifest_path),
        "predictions_sha256": sha256_file(predictions_path),
        "candidate_metrics_sha256": sha256_file(metrics_path),
        "truth_events_path": truth_path.relative_to(root).as_posix(),
        "truth_events_sha256": sha256_file(truth_path),
        "measurement_ids_hash": evidence.measurement_ids_hash,
        "raw_payload_hash": evidence.raw_payload_hash,
        "calibration_input_hash": evidence.calibration_input_hash,
        "calibration_artifact_hash": evidence.calibration_artifact_hash,
        "calibration": {
            "mode": "per_lane_affine",
            "shrinkage_strength": 0.0,
            "fallback_allowed": False,
            "lanes": lanes,
        },
    }
    monkeypatch.setattr(
        interval_preflight,
        "repository_provenance",
        lambda *args, **kwargs: {
            "git_commit": "b" * 40,
            "git_dirty": False,
            "dependency_lock_hash": "c" * 64,
            "configuration_hash": "d" * 64,
            "dataset_file_hashes": {"fixture": "e" * 64},
            "model_name": None,
            "model_weights_hash": None,
            "observation_cache_hash": None,
            "command": "fixture command",
            "random_seed": 0,
        },
    )
    return replace(config, set01=set01)


def test_set01_preflight_strictly_reloads_nomination_and_calibration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _set01_preflight_fixture(tmp_path, monkeypatch)

    result = run_set01_preflight(config)

    assert result.nomination == "interval_ols"
    assert result.git_commit == "b" * 40
    assert result.calibration.measurement_ids_hash == config.set01["measurement_ids_hash"]
    assert result.lane_affines == dict(result.calibration.calibration.lane_affines)
    assert result.provenance["python_version"].startswith("3.11.")
    assert result.provenance["dependency_lock_hash"] == "c" * 64
    assert result.provenance["model_name"] == "yolo11n.pt"
    assert (
        result.provenance["model_weights_hash"]
        == config.fixed_upstream_observations["detector_model_hash"]
    )
    assert result.set01_asset_hashes == {
        "candidate_metrics_sha256": config.set01["candidate_metrics_sha256"],
        "development_manifest_sha256": config.set01["development_manifest_sha256"],
        "predictions_sha256": config.set01["predictions_sha256"],
        "truth_events_sha256": config.set01["truth_events_sha256"],
    }


def test_set01_preflight_rejects_non_python_311(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _set01_preflight_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(platform, "python_version_tuple", lambda: ("3", "12", "1"))

    with pytest.raises(RuntimeError, match="Python 3.11"):
        run_set01_preflight(config)


def test_final_lineage_check_rejects_lock_or_set03_snapshot_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "candidate.yaml"
    config_path.write_bytes(b"frozen candidate\n")
    lock_path = tmp_path / "uv.lock"
    lock_path.write_bytes(b"frozen lock\n")
    set01_asset = tmp_path / "set01.json"
    set01_asset.write_bytes(b"set01 evidence\n")
    config = SimpleNamespace(
        repo_root=tmp_path,
        config_path=config_path,
        config_sha256=sha256_file(config_path),
    )
    preflight = SimpleNamespace(
        git_commit="b" * 40,
        provenance={"dependency_lock_hash": sha256_file(lock_path)},
        set01_asset_paths={"development_manifest_sha256": set01_asset},
        set01_asset_hashes={"development_manifest_sha256": sha256_file(set01_asset)},
    )
    inputs = SimpleNamespace(input_hashes={"metric_cache_hash": "c" * 64})
    reloaded = [inputs]
    monkeypatch.setattr(
        interval_runner,
        "repository_provenance",
        lambda *args, **kwargs: {"git_commit": "b" * 40, "git_dirty": False},
        raising=False,
    )
    monkeypatch.setattr(
        interval_runner,
        "load_set03_inputs",
        lambda _: reloaded[0],
    )

    interval_runner.verify_repository_unchanged(config, preflight, inputs)

    lock_path.write_bytes(b"drifted lock\n")
    with pytest.raises(RuntimeError, match="dependency lock changed"):
        interval_runner.verify_repository_unchanged(config, preflight, inputs)
    lock_path.write_bytes(b"frozen lock\n")
    reloaded[0] = SimpleNamespace(input_hashes={"metric_cache_hash": "d" * 64})
    with pytest.raises(RuntimeError, match="Set03 input snapshot changed"):
        interval_runner.verify_repository_unchanged(config, preflight, inputs)


def test_set01_preflight_hash_drift_never_calls_set03(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _set01_preflight_fixture(tmp_path, monkeypatch)
    (config.repo_root / str(config.set01["development_dir"]) / "manifest.json").write_text(
        "drift",
        encoding="utf-8",
    )
    set03_calls: list[str] = []

    with pytest.raises(ValueError, match="Set01 development manifest SHA256 mismatch"):
        execute_controlled_attempt(
            config.attempt_marker_path,
            run_id=config.run_id,
            candidate_config_hash=config.config_sha256,
            git_commit="b" * 40,
            dependency_lock_hash="c" * 64,
            started_at="2026-07-15T00:00:00+00:00",
            preflight=lambda: run_set01_preflight(config),
            run_set03=lambda: set03_calls.append("called"),
        )

    assert set03_calls == []
    assert not config.attempt_marker_path.exists()


def _set03_point_fixture(
    *,
    frame_starts: tuple[int, int, int] = (0, 10, 20),
    noisy: bool = False,
) -> tuple[
    list[SpeedGroundTruthEvent],
    list[GroundTruthAssociation],
    list[MetricObservationV2],
]:
    truths: list[SpeedGroundTruthEvent] = []
    associations: list[GroundTruthAssociation] = []
    observations: list[MetricObservationV2] = []
    for index, frame_start in enumerate(frame_starts):
        window = _window(f"Set03:fixture:{index}", index + 1, frame_start)
        truths.append(
            SpeedGroundTruthEvent(
                dataset_id=window.dataset_id,
                clip=window.clip,
                camera_id=window.camera_id,
                measurement_id=window.measurement_id,
                measurement_line="line",
                gt_speed_kmh=36.0,
                source="unit_fixture",
                frame_start=window.frame_start,
                frame_end=window.frame_end,
                eligible_group="Set03",
            )
        )
        associations.append(
            GroundTruthAssociation(
                dataset_id=window.dataset_id,
                clip=window.clip,
                camera_id=window.camera_id,
                measurement_id=window.measurement_id,
                status=AssociationStatus.ASSOCIATED,
                tracker_id=window.tracker_id,
                spatial_compatible=True,
                temporal_overlap_frames=8,
            )
        )
        observations.extend(
            _observation(
                window,
                offset,
                lane_id=str(index + 1),
                noise=0.02 * (offset % 3) if noisy else 0.0,
            )
            for offset in range(8)
        )
        if index == 1:
            observations.append(_observation(window, -2, lane_id="2"))
        elif index == 2:
            observations.append(_observation(window, -10, lane_id="3"))
    return truths, associations, observations


def test_set03_point_evaluation_builds_fixed_queue_matches_and_pooled_metrics() -> None:
    truths, associations, observations = _set03_point_fixture()
    measurement_ids = sorted(truth.measurement_id for truth in truths)

    result = evaluate_set03_inputs(
        truths,
        associations,
        observations,
        lane_affines={"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (1.0, 0.0)},
        run_id="fixture-run",
        expected_eligible_truth_count=3,
        expected_associated_count=3,
        expected_structure_count=3,
        expected_measurement_ids_hash=canonical_hash(measurement_ids),
    )

    assert result.queue.structure_eligible_count == 3
    assert [row.measurement_id for row in result.predictions] == measurement_ids
    assert [row.measurement_id for row in result.matches] == measurement_ids
    assert all(row.status is MatchStatus.MATCHED for row in result.matches)
    assert result.metrics["common_cohort_count"] == 3
    assert result.metrics["prediction_success_count"] == 3
    assert result.metrics["prediction_rejected_count"] == 0
    assert result.metrics["prediction_failed_count"] == 0
    assert result.metrics["fixed_denominator_coverage"] == 1.0
    assert result.metrics["speed_mae_kmh"] == pytest.approx(0.0, abs=1e-12)

    with pytest.raises(ValueError, match="frozen cohort"):
        evaluate_set03_inputs(
            truths,
            associations,
            observations,
            lane_affines={"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (1.0, 0.0)},
            run_id="fixture-run",
            expected_eligible_truth_count=3,
            expected_associated_count=3,
            expected_structure_count=3,
            expected_measurement_ids_hash="0" * 64,
        )


def test_set03_point_evaluation_reports_fixed_block_and_strata_denominators() -> None:
    truths, associations, observations = _set03_point_fixture()
    measurement_ids = sorted(truth.measurement_id for truth in truths)

    result = evaluate_set03_inputs(
        truths,
        associations,
        observations,
        lane_affines={"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (1.0, 0.0)},
        run_id="fixture-run",
        expected_eligible_truth_count=3,
        expected_associated_count=3,
        expected_structure_count=3,
        expected_measurement_ids_hash=canonical_hash(measurement_ids),
        fps=10.0,
        distance_thresholds_m=(8.0, 18.0),
        track_age_thresholds_source_frames=(0.0, 4.0),
    )

    block = result.block_metrics["blocks"]["Set03:000000-000060"]
    assert result.block_metrics["block_count"] == 1
    assert block["common_cohort_count"] == 3
    assert block["prediction_success_count"] == 3
    assert set(result.stratified_metrics["lane_id"]) == {"1", "2", "3"}
    assert set(result.stratified_metrics["distance"]) == {"high_y", "low_y", "mid_y"}
    assert set(result.stratified_metrics["track_age"]) == {
        "established",
        "mature",
        "new",
    }
    for groups in result.stratified_metrics.values():
        assert sum(row["common_cohort_count"] for row in groups.values()) == 3
        assert all("prediction_rejected_count" in row for row in groups.values())
        assert all("prediction_failed_count" in row for row in groups.values())


def test_set03_interval_calibration_is_same_split_diagnostic_only() -> None:
    truths, associations, observations = _set03_point_fixture(
        frame_starts=(0, 610, 1220),
        noisy=True,
    )
    measurement_ids = sorted(truth.measurement_id for truth in truths)

    result = evaluate_set03_inputs(
        truths,
        associations,
        observations,
        lane_affines={"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (1.0, 0.0)},
        run_id="fixture-run",
        expected_eligible_truth_count=3,
        expected_associated_count=3,
        expected_structure_count=3,
        expected_measurement_ids_hash=canonical_hash(measurement_ids),
        fps=10.0,
    )

    calibration = fit_set03_interval_calibration(
        result,
        fps=10.0,
        cluster_bootstrap_iterations=10_000,
        cluster_bootstrap_seed=0,
    )
    assert calibration["profile"] == "interval_ols"
    assert calibration["sample_count"] == 3
    assert calibration["cluster_bootstrap_iterations"] == 10_000
    assert calibration["cluster_bootstrap_seed"] == 0
    assert calibration["calibration"]["p50_radius"] <= calibration["calibration"]["p90_radius"]
    assert calibration["same_split_calibration"] is True
    assert calibration["diagnostic_only"] is True
    assert calibration["for_locked_test_application"] is True
    assert len(calibration["calibration_input_hash"]) == 64


def test_set03_point_comparison_advances_and_rejects_denominator_drift() -> None:
    measurement_ids_hash = canonical_hash(["m1", "m2", "m3"])
    candidate = {
        "common_cohort_count": 3,
        "speed_mae_kmh": 1.0,
        "speed_rmse_kmh": 2.0,
        "fixed_denominator_coverage": 0.9,
    }
    baseline = {
        "common_cohort_count": 3,
        "speed_mae_kmh": 1.5,
        "speed_rmse_kmh": 2.5,
        "fixed_denominator_coverage": 0.9,
    }

    comparison = compare_set03_point_metrics(
        candidate,
        baseline,
        candidate_measurement_ids_hash=measurement_ids_hash,
        baseline_measurement_ids_hash=measurement_ids_hash,
    )

    assert comparison["deltas"] == {
        "speed_mae_kmh": -0.5,
        "speed_rmse_kmh": -0.5,
        "fixed_denominator_coverage": 0.0,
    }
    assert comparison["advanced"] is True

    with pytest.raises(ValueError, match="denominator"):
        compare_set03_point_metrics(
            candidate,
            {**baseline, "common_cohort_count": 2},
            candidate_measurement_ids_hash=measurement_ids_hash,
            baseline_measurement_ids_hash=measurement_ids_hash,
        )


def test_set03_publish_is_atomic_hash_bound_and_completes_marker(tmp_path: Path) -> None:
    truths, associations, observations = _set03_point_fixture()
    measurement_ids = sorted(truth.measurement_id for truth in truths)
    evaluation = evaluate_set03_inputs(
        truths,
        associations,
        observations,
        lane_affines={"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (1.0, 0.0)},
        run_id="fixture-run",
        expected_eligible_truth_count=3,
        expected_associated_count=3,
        expected_structure_count=3,
        expected_measurement_ids_hash=canonical_hash(measurement_ids),
    )
    output_path = tmp_path / "result"
    marker_path = tmp_path / "result.attempt.json"
    create_attempt_marker(
        marker_path,
        run_id="fixture-run",
        candidate_config_hash="a" * 64,
        git_commit="b" * 40,
        dependency_lock_hash="c" * 64,
        started_at="2026-07-15T00:00:00+00:00",
    )
    manifest_base = {
        "run_id": "fixture-run",
        "candidate_id": "interval_ols",
        "candidate_config_sha256": "a" * 64,
        "git_commit": "b" * 40,
        "dependency_lock_hash": "c" * 64,
    }
    comparison = {"advanced": True, "deltas": {"speed_mae_kmh": -0.5}}

    published = publish_set03_result(
        output_path,
        marker_path,
        manifest_base=manifest_base,
        evaluation=evaluation,
        interval_calibration={"profile": "interval_ols", "diagnostic_only": True},
        comparison=comparison,
    )

    assert published == output_path
    expected_outputs = {
        "block_metrics.json",
        "comparison.json",
        "interval_calibration.json",
        "match_results.jsonl",
        "metrics.json",
        "predictions.jsonl",
        "stratified_metrics.json",
        "structure_queue.json",
    }
    assert {path.name for path in output_path.iterdir()} == expected_outputs | {"manifest.json"}
    manifest = load_json_mapping((output_path / "manifest.json").read_bytes(), "manifest")
    assert manifest["output_file_hashes"] == {
        name: sha256_file(output_path / name) for name in sorted(expected_outputs)
    }
    assert (
        load_json_mapping(
            (output_path / "comparison.json").read_bytes(),
            "comparison",
        )
        == comparison
    )
    completed = load_json_mapping(marker_path.read_bytes(), "attempt marker")
    assert completed["status"] == "completed"
    assert completed["manifest_sha256"] == sha256_file(output_path / "manifest.json")

    mismatched_output = tmp_path / "mismatched"
    mismatched_marker = tmp_path / "mismatched.attempt.json"
    create_attempt_marker(
        mismatched_marker,
        run_id="different-run",
        candidate_config_hash="a" * 64,
        git_commit="b" * 40,
        dependency_lock_hash="c" * 64,
        started_at="2026-07-15T00:00:30+00:00",
    )
    with pytest.raises(ValueError, match="attempt marker identity"):
        publish_set03_result(
            mismatched_output,
            mismatched_marker,
            manifest_base=manifest_base,
            evaluation=evaluation,
            interval_calibration={"profile": "interval_ols"},
            comparison=comparison,
        )
    assert not mismatched_output.exists()

    competing_marker = tmp_path / "competing.attempt.json"
    create_attempt_marker(
        competing_marker,
        run_id="fixture-run",
        candidate_config_hash="a" * 64,
        git_commit="b" * 40,
        dependency_lock_hash="c" * 64,
        started_at="2026-07-15T00:01:00+00:00",
    )
    original_comparison = (output_path / "comparison.json").read_bytes()
    with pytest.raises(FileExistsError):
        publish_set03_result(
            output_path,
            competing_marker,
            manifest_base=manifest_base,
            evaluation=evaluation,
            interval_calibration={"profile": "interval_ols"},
            comparison={"advanced": False},
        )
    assert (output_path / "comparison.json").read_bytes() == original_comparison
    assert load_json_mapping(competing_marker.read_bytes(), "attempt marker")["status"] == "started"


def test_frozen_set03_orchestrator_preserves_phase_order_and_publishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    truths, associations, observations = _set03_point_fixture(
        frame_starts=(0, 1810, 3620),
        noisy=True,
    )
    measurement_ids = sorted(truth.measurement_id for truth in truths)
    measurement_ids_hash = canonical_hash(measurement_ids)
    frozen = load_interval_validation_config(_CONFIG_PATH, _REPO_ROOT)
    config = replace(
        frozen,
        repo_root=tmp_path,
        output_path=tmp_path / "result",
        attempt_marker_path=tmp_path / "result.attempt.json",
        set03={
            **frozen.set03,
            "eligible_truth_count": 3,
            "frozen_associated_count": 3,
            "structure_eligible_count": 3,
            "structure_measurement_ids_hash": measurement_ids_hash,
        },
    )
    events: list[str] = []
    preflight = SimpleNamespace(
        lane_affines={"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (1.0, 0.0)},
        nomination="interval_ols",
        calibration=SimpleNamespace(
            measurement_ids_hash="1" * 64,
            raw_payload_hash="2" * 64,
            calibration_input_hash="3" * 64,
            calibration_artifact_hash="4" * 64,
        ),
        git_commit="b" * 40,
        provenance={
            "git_commit": "b" * 40,
            "git_dirty": False,
            "python_version": "3.11.13",
            "dependency_lock_hash": "5" * 64,
            "configuration_hash": "6" * 64,
            "dataset_file_hashes": {"set01": "7" * 64},
            "model_name": "yolo11n.pt",
            "model_weights_hash": (
                "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
            ),
            "observation_cache_hash": None,
            "command": "PYTHONPATH=backend uv run --locked python -m fixture",
            "random_seed": 0,
        },
        set01_asset_hashes={
            "development_manifest_sha256": "8" * 64,
            "predictions_sha256": "9" * 64,
            "candidate_metrics_sha256": "a" * 64,
            "truth_events_sha256": "b" * 64,
        },
    )
    inputs = SimpleNamespace(
        truth_events=truths,
        associations=associations,
        observations=observations,
        input_hashes={
            "truth": "c" * 64,
            "associations": "d" * 64,
            "source_manifest": "e" * 64,
            "metric_manifest": "f" * 64,
            "source_observation_cache_hash": "0" * 64,
            "association_artifact_hash": "1" * 64,
            "metric_cache_hash": "2" * 64,
            "metric_observation_projection_hash": "3" * 64,
        },
    )
    baseline = SimpleNamespace(
        metrics={
            "common_cohort_count": 3,
            "speed_mae_kmh": 5.0,
            "speed_rmse_kmh": 6.0,
            "fixed_denominator_coverage": 1.0,
        },
        measurement_ids_hash=measurement_ids_hash,
        artifact_hashes={"manifest_sha256": "d" * 64},
    )

    monkeypatch.setattr(
        interval_runner,
        "run_set01_preflight",
        lambda _: events.append("preflight") or preflight,
    )
    original_marker = interval_runner.create_attempt_marker
    monkeypatch.setattr(
        interval_runner,
        "create_attempt_marker",
        lambda *args, **kwargs: (
            events.append("marker"),
            original_marker(*args, **kwargs),
        )[-1],
    )
    monkeypatch.setattr(
        interval_runner,
        "load_set03_inputs",
        lambda _: events.append("set03_load") or inputs,
        raising=False,
    )
    original_point = interval_runner.evaluate_set03_inputs
    monkeypatch.setattr(
        interval_runner,
        "evaluate_set03_inputs",
        lambda *args, **kwargs: (
            events.append("point"),
            original_point(*args, **kwargs),
        )[-1],
    )
    original_calibration = interval_runner.fit_set03_interval_calibration
    monkeypatch.setattr(
        interval_runner,
        "fit_set03_interval_calibration",
        lambda *args, **kwargs: (
            events.append("calibration"),
            original_calibration(*args, **kwargs),
        )[-1],
    )

    def load_baseline(_: object) -> object:
        assert "point" in events
        events.append("baseline")
        return baseline

    monkeypatch.setattr(
        interval_runner,
        "load_historical_baseline",
        load_baseline,
        raising=False,
    )
    monkeypatch.setattr(
        interval_runner,
        "verify_repository_unchanged",
        lambda *_args, **_kwargs: events.append("repo_recheck"),
        raising=False,
    )
    original_publish = interval_runner.publish_set03_result
    monkeypatch.setattr(
        interval_runner,
        "publish_set03_result",
        lambda *args, **kwargs: (
            events.append("publish"),
            original_publish(*args, **kwargs),
        )[-1],
    )

    output = run_frozen_set03_interval_validation(
        config,
        started_at="2026-07-15T00:00:00+00:00",
    )

    assert output == config.output_path
    assert events == [
        "preflight",
        "marker",
        "set03_load",
        "point",
        "calibration",
        "baseline",
        "repo_recheck",
        "publish",
    ]
    assert len(list(output.iterdir())) == 9
    assert load_json_mapping(config.attempt_marker_path.read_bytes(), "attempt")["status"] == (
        "completed"
    )
    manifest = load_json_mapping((output / "manifest.json").read_bytes(), "manifest")
    assert manifest["created_at"] == "2026-07-15T00:00:00+00:00"
    assert manifest["python_version"] == "3.11.13"
    assert manifest["dependency_lock_hash"] == "5" * 64
    assert manifest["model_name"] == "yolo11n.pt"
    assert manifest["model_weights_hash"] == (
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
    )
    assert manifest["observation_cache_hash"] == "0" * 64
    assert manifest["association_artifact_hash"] == "1" * 64
    assert manifest["metric_cache_hash"] == "2" * 64
    assert manifest["metric_observation_projection_hash"] == "3" * 64
    assert manifest["set01_nomination"] == "interval_ols"
    assert manifest["set01_asset_hashes"] == preflight.set01_asset_hashes
    assert manifest["set01_calibration"] == {
        "calibration_artifact_hash": "4" * 64,
        "calibration_input_hash": "3" * 64,
        "lane_affines": {"1": [1.0, 0.0], "2": [1.0, 0.0], "3": [1.0, 0.0]},
        "measurement_ids_hash": "1" * 64,
        "raw_payload_hash": "2" * 64,
    }


def test_set03_loader_verifies_frozen_hashes_and_source_bindings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    truths, associations, observations = _set03_point_fixture()
    root = tmp_path / "repo"
    truth_path = root / "inputs/truth.csv"
    association_path = root / "inputs/associations.csv"
    source_manifest_path = root / "inputs/source_manifest.json"
    metric_cache_path = root / "inputs/metric_cache"
    metric_manifest_path = metric_cache_path / "metric_cache_manifest.json"
    metric_cache_path.mkdir(parents=True)
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    truth_path.write_bytes(b"truth fixture\n")
    association_path.write_bytes(b"association fixture\n")
    source_manifest = {
        "observation_cache_hash": "c" * 64,
        "model_hash": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
        "detector_config": {
            "model_name": "yolo11n.pt",
            "confidence_threshold": 0.25,
            "allowed_class_ids": [2, 3, 5, 7],
        },
        "tracker_config": {"type": "ByteTrack", "frame_rate": 30.15},
    }
    source_manifest_path.write_bytes(json_bytes(source_manifest))
    metric_manifest_path.write_bytes(json_bytes({"artifact_kind": "fixture"}))
    metric_manifest = {
        "metric_cache_hash": "d" * 64,
        "metric_observation_projection_hash": "e" * 64,
        "source_observation_manifest_sha256": sha256_file(source_manifest_path),
        "source_observation_cache_hash": "c" * 64,
        "observation_schema_version": 2,
        "speed_calibration_applied": False,
    }
    frozen = load_interval_validation_config(_CONFIG_PATH, _REPO_ROOT)
    config = replace(
        frozen,
        repo_root=root,
        set03={
            **frozen.set03,
            "truth_events_path": "inputs/truth.csv",
            "truth_events_sha256": sha256_file(truth_path),
            "associations_path": "inputs/associations.csv",
            "association_csv_sha256": sha256_file(association_path),
            "association_artifact_hash": "f" * 64,
            "source_observation_manifest_path": "inputs/source_manifest.json",
            "source_observation_manifest_sha256": sha256_file(source_manifest_path),
            "metric_cache_path": "inputs/metric_cache",
            "metric_cache_manifest_sha256": sha256_file(metric_manifest_path),
            "metric_cache_hash": "d" * 64,
            "metric_observation_projection_hash": "e" * 64,
        },
    )
    monkeypatch.setattr(
        interval_inputs,
        "load_truth_events_csv",
        lambda _: truths,
        raising=False,
    )
    monkeypatch.setattr(
        interval_inputs,
        "load_ground_truth_associations_csv",
        lambda _: associations,
        raising=False,
    )
    monkeypatch.setattr(
        interval_inputs,
        "association_artifact_hash",
        lambda _: "f" * 64,
        raising=False,
    )
    monkeypatch.setattr(
        interval_inputs,
        "load_ground_truth_association_manifest",
        lambda _: {"observation_cache_hash": "c" * 64},
        raising=False,
    )
    monkeypatch.setattr(
        interval_inputs,
        "load_metric_observation_cache",
        lambda *_args, **_kwargs: SimpleNamespace(
            observations=tuple(observations),
            manifest=metric_manifest,
        ),
        raising=False,
    )

    loaded = interval_runner.load_set03_inputs(config)

    assert loaded.truth_events == tuple(truths)
    assert loaded.associations == tuple(associations)
    assert loaded.observations == tuple(observations)
    truth_path.write_bytes(b"truth drift\n")
    with pytest.raises(ValueError, match="truth.*SHA256"):
        interval_runner.load_set03_inputs(config)


def test_historical_baseline_loader_is_strict_hash_bound_and_fixed_denominator(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    baseline_path = root / "baseline"
    baseline_path.mkdir(parents=True)
    measurement_ids = ["m1", "m2", "m3"]
    measurement_ids_hash = canonical_hash(measurement_ids)
    structure_path = baseline_path / "structure_queue.json"
    metrics_path = baseline_path / "metrics.json"
    matches_path = baseline_path / "match_results.jsonl"
    manifest_path = baseline_path / "manifest.json"
    structure_path.write_bytes(
        json_bytes(
            {
                "structure_eligible_count": 3,
                "measurement_ids_hash": measurement_ids_hash,
            }
        )
    )
    metrics_bytes = json_bytes(
        {
            "common_cohort_count": 3,
            "speed_mae_kmh": 2.0,
            "speed_rmse_kmh": 3.0,
            "fixed_denominator_coverage": 1.0,
        }
    )
    metrics_path.write_bytes(metrics_bytes)
    matches_path.write_bytes(
        b"".join(
            (json.dumps({"measurement_id": measurement_id}, sort_keys=True) + "\n").encode()
            for measurement_id in measurement_ids
        )
    )
    manifest_path.write_bytes(
        json_bytes(
            {
                "run_id": "historical-fixture",
                "output_file_hashes": {
                    "match_results.jsonl": sha256_file(matches_path),
                    "metrics.json": sha256_file(metrics_path),
                    "structure_queue.json": sha256_file(structure_path),
                },
            }
        )
    )
    frozen = load_interval_validation_config(_CONFIG_PATH, _REPO_ROOT)
    config = replace(
        frozen,
        repo_root=root,
        set03={
            **frozen.set03,
            "structure_anchor_path": "baseline/structure_queue.json",
            "structure_anchor_sha256": sha256_file(structure_path),
        },
        historical_baseline={
            "path": "baseline",
            "manifest_sha256": sha256_file(manifest_path),
            "metrics_sha256": sha256_file(metrics_path),
            "matches_sha256": sha256_file(matches_path),
            "denominator": 3,
            "measurement_ids_hash": measurement_ids_hash,
        },
    )

    loaded = interval_runner.load_historical_baseline(config)

    assert loaded.metrics["speed_mae_kmh"] == 2.0
    assert loaded.measurement_ids_hash == measurement_ids_hash
    metrics_path.write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="baseline metrics SHA256"):
        interval_runner.load_historical_baseline(config)
    metrics_path.write_bytes(metrics_bytes)
    denominator_drift = replace(
        config,
        historical_baseline={**config.historical_baseline, "denominator": 2},
    )
    with pytest.raises(ValueError, match="denominator"):
        interval_runner.load_historical_baseline(denominator_drift)


def test_interval_validation_cli_loads_config_and_runs_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "candidate.yaml"
    config_path.write_text("fixture", encoding="utf-8")
    config = SimpleNamespace(run_id="fixture-run")
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        interval_main,
        "load_interval_validation_config",
        lambda path, root: calls.append(("load", path, root)) or config,
        raising=False,
    )
    monkeypatch.setattr(
        interval_main,
        "run_frozen_set03_interval_validation",
        lambda value, *, started_at: calls.append(("run", value, started_at)) or tmp_path,
        raising=False,
    )
    monkeypatch.setattr(
        interval_main,
        "_started_at",
        lambda: "2026-07-15T00:00:00+00:00",
        raising=False,
    )

    exit_code = interval_main.main(["--repo-root", str(tmp_path), "--config", str(config_path)])

    assert exit_code == 0
    assert calls == [
        ("load", config_path.resolve(), tmp_path.resolve()),
        ("run", config, "2026-07-15T00:00:00+00:00"),
    ]
