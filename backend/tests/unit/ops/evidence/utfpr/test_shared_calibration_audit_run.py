from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from domain.speed.lane_scale_calibration import LaneScaleCalibrationMode, LaneSpeedCalibration
from ops.evidence.utfpr import shared_calibration_audit_run as audit_runner
from ops.evidence.utfpr.geometry_interval import GeometryIntervalEvent
from ops.evidence.utfpr.shared_calibration_audit_run import (
    evaluate_shared_calibration_attribution,
    load_shared_calibration_audit_config,
    run_set01_shared_calibration_audit,
)


def test_shared_calibration_is_paired_and_validation_truth_cannot_change_fits() -> None:
    baseline, treatment = _events()

    before = evaluate_shared_calibration_attribution(baseline, treatment)
    changed_ids = {f"D1-{index:02d}" for index in range(18)}
    changed_baseline = tuple(
        replace(row, gt_speed_kmh=row.gt_speed_kmh + 50.0)
        if row.measurement_id in changed_ids
        else row
        for row in baseline
    )
    changed_treatment = tuple(
        replace(row, gt_speed_kmh=row.gt_speed_kmh + 50.0)
        if row.measurement_id in changed_ids
        else row
        for row in treatment
    )
    after = evaluate_shared_calibration_attribution(changed_baseline, changed_treatment)

    d1_before = before["folds"]["D1"]
    d1_after = after["folds"]["D1"]
    assert d1_before["calibrations"] == d1_after["calibrations"]
    assert not changed_ids.intersection(d1_before["training_measurement_ids"])
    assert "D0-17" not in d1_before["training_measurement_ids"]
    assert all(
        calibration["lane_affine_fallbacks"] == {}
        for calibration in d1_before["calibrations"].values()
    )

    for scenario in before["scenarios"]:
        for candidate in ("baseline", "treatment"):
            before_rows = before["scenarios"][scenario]["candidates"][candidate]["records"]
            after_rows = after["scenarios"][scenario]["candidates"][candidate]["records"]
            assert {
                row["measurement_id"]: row["predicted_speed_kmh"]
                for row in before_rows
                if row["block_id"] == "D1"
            } == {
                row["measurement_id"]: row["predicted_speed_kmh"]
                for row in after_rows
                if row["block_id"] == "D1"
            }
            metrics = before["scenarios"][scenario]["candidates"][candidate]["metrics"]
            assert metrics["denominator"] == 72
            assert metrics["success_count"] == 72
        assert before["scenarios"][scenario]["paired"]["success_mask_identical"] is True

    assert (
        before["scenarios"]["pooled_shared_equal_candidate_weight"]["candidates"]["baseline"][
            "metrics"
        ]["mae_kmh"]
        != after["scenarios"]["pooled_shared_equal_candidate_weight"]["candidates"]["baseline"][
            "metrics"
        ]["mae_kmh"]
    )


def test_config_rejects_forbidden_set_before_reading_inputs(tmp_path: Path) -> None:
    source = (
        Path(__file__).resolve().parents[6]
        / "data/tests/utfpr_set01_shared_calibration_audit_v1.yaml"
    ).read_text()
    config_path = tmp_path / "forbidden.yaml"
    config_path.write_text(source.replace("set_id: Set01", "set_id: Set03", 1))

    try:
        load_shared_calibration_audit_config(config_path, tmp_path)
    except ValueError as exc:
        assert "only utfpr/Set01/dev" in str(exc)
    else:
        raise AssertionError("forbidden Set03 config was accepted")


def test_shared_gate_rejects_matching_missing_predictions() -> None:
    baseline, treatment = _events()
    missing = {
        "status": "failed",
        "reason": "synthetic_missing_prediction",
        "raw_speed_kmh": None,
    }
    baseline = (replace(baseline[0], **missing), *baseline[1:])
    treatment = (replace(treatment[0], **missing), *treatment[1:])

    result = evaluate_shared_calibration_attribution(baseline, treatment)

    assert result["gate"]["passed"] is False
    assert any("common_success_count_not_72" in reason for reason in result["gate"]["reasons"])


def test_shared_audit_retains_an_entire_missing_block() -> None:
    baseline, treatment = _events()

    def missing_d0(row: GeometryIntervalEvent) -> GeometryIntervalEvent:
        if row.block_id != "D0":
            return row
        return replace(
            row,
            status="failed",
            reason="synthetic_missing_block",
            raw_speed_kmh=None,
        )

    result = evaluate_shared_calibration_attribution(
        tuple(missing_d0(row) for row in baseline),
        tuple(missing_d0(row) for row in treatment),
    )

    assert result["gate"]["passed"] is False
    assert result["calibration_interaction"]["by_block"]["D0"]["mae_kmh"] is None
    assert any(
        "D0_success_count_below_denominator" in reason for reason in result["gate"]["reasons"]
    )


def test_nonfinite_calibrated_speed_is_retained_as_failed_record() -> None:
    event = _events()[0][0]
    extreme = LaneSpeedCalibration(
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
        global_scale=1.0,
        lane_scales=(),
        lane_sample_counts=(("1", 2),),
        sample_count=2,
        shrinkage_strength=0.0,
        lane_affines=(("1", (1.0e308, 0.0)),),
        lane_affine_fallbacks=(),
    )

    record = audit_runner._prediction_record(event, extreme)

    assert record["status"] == "failed"
    assert record["reason"] == "nonfinite_or_negative_calibrated_speed"
    assert record["predicted_speed_kmh"] is None


def test_runner_replays_frozen_set01_and_publishes_hashed_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_shared_calibration_audit_v1.yaml"
    frozen = replace(
        load_shared_calibration_audit_config(config_path, repo_root),
        output_path=tmp_path / "shared_calibration_audit",
    )
    monkeypatch.setattr(
        audit_runner,
        "load_shared_calibration_audit_config",
        lambda *_args: frozen,
    )

    output = run_set01_shared_calibration_audit(config_path, repo_root)

    audit_path = output / "audit.json"
    manifest_path = output / "manifest.json"
    audit = json.loads(audit_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    assert output == frozen.output_path
    assert {path.name for path in output.iterdir()} == {"audit.json", "manifest.json"}
    assert audit["fixed_denominator"] == 72
    assert manifest["artifact_kind"] == "utfpr_set01_shared_calibration_audit"
    assert manifest["fixed_denominator"] == 72
    assert manifest["selection_eligible"] is False
    assert manifest["may_trigger_set03"] is False
    assert (
        manifest["output_hashes"]["audit.json"]
        == hashlib.sha256(audit_path.read_bytes()).hexdigest()
    )
    assert manifest["source_hashes"]["metric_cache_hash"] == frozen.metric_cache_hash
    assert "git_commit" in manifest


def _events() -> tuple[tuple[GeometryIntervalEvent, ...], tuple[GeometryIntervalEvent, ...]]:
    baseline: list[GeometryIntervalEvent] = []
    treatment: list[GeometryIntervalEvent] = []
    for block_index, (block_id, start_s) in enumerate(
        (("D0", 5.0), ("D1", 65.0), ("D2", 125.0), ("D3", 185.0))
    ):
        for index in range(18):
            timestamp_s = 57.0 if block_id == "D0" and index == 17 else start_s + 2 * index
            lane_id = str(index % 3 + 1)
            raw = 20.0 + 3.0 * block_index + 0.7 * index
            truth = 1.08 * raw + 0.4 * int(lane_id)
            fields = {
                "measurement_id": f"{block_id}-{index:02d}",
                "timestamp_s": timestamp_s,
                "block_id": block_id,
                "lane_id": lane_id,
                "distance_m": 15.0 + index,
                "status": "success",
                "reason": None,
                "gt_speed_kmh": truth,
            }
            baseline.append(GeometryIntervalEvent(raw_speed_kmh=raw, **fields))
            treatment.append(
                GeometryIntervalEvent(raw_speed_kmh=0.93 * raw + 0.2 * int(lane_id), **fields)
            )
    return tuple(baseline), tuple(treatment)
