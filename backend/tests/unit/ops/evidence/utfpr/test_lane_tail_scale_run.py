from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from ops.evidence.utfpr import lane_tail_scale_run as runner


def test_config_rejects_non_set01_before_reading_inputs(tmp_path: Path) -> None:
    source_path = (
        Path(__file__).resolve().parents[6] / "data/tests/utfpr_set01_lane_tail_scale_v1.yaml"
    )
    config_path = tmp_path / "forbidden.yaml"
    config_path.write_text(source_path.read_text().replace("set_id: Set01", "set_id: Set03", 1))

    with pytest.raises(ValueError, match="only utfpr/Set01/dev"):
        runner.load_lane_tail_scale_config(config_path, tmp_path)


def test_finite_sample_rank_and_scale_are_clipped() -> None:
    assert runner.finite_sample_tail_rank(100) == 99
    assert runner.finite_sample_tail_rank(9) == 9
    assert runner.lane_tail_scale([1.0] * 100) == 0.5
    assert runner.lane_tail_scale([100.0] * 100) == 2.0


def test_training_validation_tracker_sets_are_disjoint() -> None:
    with pytest.raises(ValueError, match="training and validation trackers overlap"):
        runner.validate_fold_tracker_isolation({1: "D0"}, {1: "D1"})


def test_missing_predictions_fail_gates_without_dropping_denominator() -> None:
    baseline = {"mae_kmh": 1.0, "rmse_kmh": 1.0, "coverage": 1.0}
    baseline_blocks = {
        block: {"mae_kmh": 1.0, "rmse_kmh": 1.0} for block in ("D0", "D1", "D2", "D3")
    }
    treatment = {"denominator": 72, "coverage": 0.0, "mae_kmh": None, "rmse_kmh": None}
    result = runner._metric_gate(
        treatment,
        {"blocks": {}},
        baseline,
        baseline_blocks,
    )
    assert result["passed"] is False
    checks = cast(dict[str, object], result["checks"])
    assert checks["fixed_denominator_72"] is True
    assert runner._nis_gate(runner._nis_summary([]))["passed"] is False


def test_runner_does_not_overwrite_and_publishes_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_lane_tail_scale_v1.yaml"
    frozen = replace(
        runner.load_lane_tail_scale_config(config_path, repo_root), output_path=tmp_path / "out"
    )
    monkeypatch.setattr(runner, "load_lane_tail_scale_config", lambda *_args: frozen)
    output = runner.run_set01_lane_tail_scale(config_path, repo_root)
    manifest = json.loads((output / "manifest.json").read_text())
    audit = json.loads((output / "audit.json").read_text())
    assert output == frozen.output_path
    assert manifest["selection_eligible"] is False
    assert manifest["may_trigger_set03"] is False
    assert (
        manifest["output_hashes"]["audit.json"]
        == hashlib.sha256((output / "audit.json").read_bytes()).hexdigest()
    )
    assert set(manifest["output_hashes"]) == {
        "audit.json",
        "predictions.jsonl",
        "stratified_metrics.json",
    }
    dataset_hashes = manifest["dataset_file_hashes"]
    assert str(frozen.metric_cache_path / "metric_cache_manifest.json") in dataset_hashes
    assert str(frozen.metric_cache_path / "metric_observations.jsonl") in dataset_hashes
    assert audit["fixed_denominator"] == 72
    with pytest.raises(FileExistsError):
        runner.run_set01_lane_tail_scale(config_path, repo_root)

    repeated = replace(frozen, output_path=tmp_path / "repeated")
    monkeypatch.setattr(runner, "load_lane_tail_scale_config", lambda *_args: repeated)
    repeated_output = runner.run_set01_lane_tail_scale(config_path, repo_root)
    for filename in (
        "audit.json",
        "manifest.json",
        "predictions.jsonl",
        "stratified_metrics.json",
    ):
        assert (repeated_output / filename).read_bytes() == (output / filename).read_bytes()
