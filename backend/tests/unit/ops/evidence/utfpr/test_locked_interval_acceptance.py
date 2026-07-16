from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from domain.speed.evidence import MatchStatus, SpeedGroundTruthMatch
from ops.evidence.utfpr.locked_test.acceptance import validate_locked_acceptance
from ops.evidence.utfpr.locked_test.evaluation import (
    LockedMethodEvaluation,
    LockedPrediction,
)
from ops.evidence.utfpr.locked_test.execution_contract import (
    LockedIntervalExecutionContract,
)


def test_acceptance_recomputes_per_set_and_total_matched_counts() -> None:
    contract = replace(
        _contract(),
        minimum_matched_per_set=1,
        minimum_total_matched=3,
    )
    evaluations = {
        set_id: {
            "interval_ols": _evaluation(set_id, "interval_ols", "success"),
            "baseline_regression": _evaluation(
                set_id,
                "baseline_regression",
                "success",
            ),
        }
        for set_id in ("Set02", "Set04", "Set05")
    }

    result = validate_locked_acceptance(contract, evaluations)

    assert result["accepted"] is True
    assert result["primary_matched_total"] == 3
    assert result["primary_matched_per_set"] == {"Set02": 1, "Set04": 1, "Set05": 1}


def test_acceptance_ignores_tampered_metrics_and_rejects_missing_prediction() -> None:
    contract = replace(
        _contract(),
        minimum_matched_per_set=1,
        minimum_total_matched=3,
    )
    evaluations = {
        set_id: {
            "interval_ols": _evaluation(
                set_id,
                "interval_ols",
                "failed" if set_id == "Set04" else "success",
                metrics={"n": 999, "fixed_denominator_coverage": 1.0},
            ),
            "baseline_regression": _evaluation(
                set_id,
                "baseline_regression",
                "success",
            ),
        }
        for set_id in ("Set02", "Set04", "Set05")
    }

    with pytest.raises(ValueError, match="Set04 matched count below 1"):
        validate_locked_acceptance(contract, evaluations)


def test_acceptance_rejects_primary_coverage_below_comparator() -> None:
    contract = replace(
        _contract(),
        minimum_matched_per_set=1,
        minimum_total_matched=3,
    )
    evaluations = {
        set_id: {
            "interval_ols": _evaluation(
                set_id,
                "interval_ols",
                "failed" if set_id == "Set04" else "success",
            ),
            "baseline_regression": _evaluation(
                set_id,
                "baseline_regression",
                "success",
            ),
        }
        for set_id in ("Set02", "Set04", "Set05")
    }
    contract = replace(contract, minimum_matched_per_set=0, minimum_total_matched=1)

    with pytest.raises(ValueError, match="primary coverage is below comparator"):
        validate_locked_acceptance(contract, evaluations)


def test_acceptance_rejects_method_cohort_identity_drift() -> None:
    contract = replace(
        _contract(),
        minimum_matched_per_set=1,
        minimum_total_matched=3,
    )
    evaluations = {
        set_id: {
            "interval_ols": _evaluation(set_id, "interval_ols", "success"),
            "baseline_regression": _evaluation(
                set_id,
                "baseline_regression",
                "success",
                measurement_suffix="other",
            ),
        }
        for set_id in ("Set02", "Set04", "Set05")
    }

    with pytest.raises(ValueError, match="fixed cohort differs"):
        validate_locked_acceptance(contract, evaluations)


def _evaluation(
    set_id: str,
    method: str,
    status: str,
    *,
    metrics: dict[str, object] | None = None,
    measurement_suffix: str = "event",
) -> LockedMethodEvaluation:
    measurement_id = f"{set_id}:{measurement_suffix}"
    success = status == "success"
    point_hash = "b" * 64 if method == "baseline_regression" else None
    interval_profile = "interval_ols" if method == "interval_ols" else None
    interval_sha = "c" * 64 if method == "interval_ols" else None
    interval_input = "d" * 64 if method == "interval_ols" else None
    prediction = LockedPrediction(
        method=method,
        dataset_id="utfpr",
        clip=f"{set_id}.h264",
        camera_id=set_id.lower(),
        measurement_id=measurement_id,
        frame_start=10,
        frame_end=20,
        tracker_id=1,
        status=status,
        reason=None if success else "missing_prediction",
        lane_id="1" if success else None,
        raw_speed_kmh=40.0 if success else None,
        predicted_speed_kmh=41.0 if success else None,
        speed_uncertainty_kmh=1.0 if success and method == "interval_ols" else None,
        sample_count=10 if success else 0,
        point_calibration_hash=point_hash,
        interval_calibration_profile=interval_profile,
        interval_calibration_sha256=interval_sha,
        interval_calibration_input_hash=interval_input,
    )
    match = SpeedGroundTruthMatch(
        run_id="run",
        status=MatchStatus.MATCHED if success else MatchStatus.UNMATCHED_TRUTH,
        clip=prediction.clip,
        camera_id=prediction.camera_id,
        measurement_line="loop",
        measurement_id=measurement_id,
        tracker_id=1,
        gt_speed_kmh=40.0,
        predicted_speed_kmh=41.0 if success else None,
        lane_id="1",
        speed_uncertainty_kmh=prediction.speed_uncertainty_kmh,
        exclusion_reason=prediction.reason,
        eligible_group=set_id,
    )
    return LockedMethodEvaluation(
        method=method,
        point_calibration_hash=point_hash,
        interval_calibration_profile=interval_profile,
        interval_calibration_sha256=interval_sha,
        interval_calibration_input_hash=interval_input,
        eligible_truth_count=2,
        frozen_associated_count=1,
        structure_eligible_count=1,
        predictions=(prediction,),
        matches=(match,),
        metrics=metrics or {},
        block_metrics={},
        stratified_metrics={},
    )


def _contract() -> LockedIntervalExecutionContract:
    repo_root = Path(__file__).resolve().parents[6]
    return LockedIntervalExecutionContract.from_yaml(
        repo_root / "data/tests/utfpr_locked_interval_execution_v1.yaml"
    )
