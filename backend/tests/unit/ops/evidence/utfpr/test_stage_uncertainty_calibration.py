from __future__ import annotations

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.metric_development.uncertainty_calibration import (
    StageUncertaintySample,
    build_set01_stage_uncertainty_calibration,
)


def test_set01_stage_uncertainty_uses_block_oof_then_full_fit() -> None:
    samples = tuple(
        StageUncertaintySample(
            candidate_id="baseline_regression",
            profile="baseline_regression",
            measurement_id=f"m{index}",
            timestamp_s=timestamp_s,
            gt_speed_kmh=20.0,
            predicted_speed_kmh=20.0 + residual,
            speed_uncertainty_kmh=1.0,
        )
        for index, (timestamp_s, residual) in enumerate(
            ((10.0, 1.0), (70.0, 2.0), (130.0, 3.0), (190.0, 4.0)),
            start=1,
        )
    )

    artifact = build_set01_stage_uncertainty_calibration(
        samples,
        candidate_profiles={"baseline_regression": "baseline_regression"},
        fixed_denominator=6,
        point_success_counts={"baseline_regression": 5},
        uncertainty_failure_counts={"baseline_regression": 1},
    )

    candidate = artifact["candidates"]["baseline_regression"]
    assert candidate["point_success_count"] == 5
    assert candidate["uncertainty_success_count"] == 4
    assert candidate["uncertainty_failure_count"] == 1
    assert candidate["fixed_denominator"] == 6
    assert candidate["full_fit"]["calibration"] == {
        "p50_radius": 2.5,
        "p90_radius": 3.7,
    }
    assert candidate["full_fit"]["validation_block_ids"] == [
        "Set01:000000-000060",
        "Set01:000060-000120",
        "Set01:000120-000180",
        "Set01:000180-000240",
    ]
    folds = candidate["block_oof"]["folds"]
    assert len(folds) == 4
    assert all(fold["validation_block_id"] not in fold["training_block_ids"] for fold in folds)
    assert candidate["block_oof"]["sample_count"] == 4
    assert candidate["block_oof"]["selection_eligible"] is False
    assert artifact["cluster_bootstrap"] == {
        "iterations": 10_000,
        "seed": 0,
        "unit": "60_second_time_block",
    }
    assert artifact["artifact_hash"] == canonical_hash(
        {key: value for key, value in artifact.items() if key != "artifact_hash"}
    )


def test_set01_stage_uncertainty_rejects_silent_sample_loss() -> None:
    sample = StageUncertaintySample(
        candidate_id="baseline_regression",
        profile="baseline_regression",
        measurement_id="m1",
        timestamp_s=10.0,
        gt_speed_kmh=20.0,
        predicted_speed_kmh=21.0,
        speed_uncertainty_kmh=1.0,
    )

    try:
        build_set01_stage_uncertainty_calibration(
            (sample,),
            candidate_profiles={"baseline_regression": "baseline_regression"},
            fixed_denominator=3,
            point_success_counts={"baseline_regression": 3},
            uncertainty_failure_counts={"baseline_regression": 1},
        )
    except ValueError as exc:
        assert "uncertainty counts" in str(exc)
    else:
        raise AssertionError("silent uncertainty sample loss was accepted")
