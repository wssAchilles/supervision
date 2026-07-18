from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from ops.evidence.utfpr.h6_positive_scale_calibration import runner
from ops.evidence.utfpr.h6_positive_scale_calibration.contracts import (
    H5_BLOCK_METRICS_SHA256,
    H5_CANDIDATE_METRICS_SHA256,
    H5_MANIFEST_SHA256,
    H5_PREDICTIONS_SHA256,
    H5_STRATIFIED_METRICS_SHA256,
    REQUIRED_OUTPUT_FILES,
    load_h6_positive_scale_config,
)
from ops.evidence.utfpr.h6_positive_scale_calibration.evaluation import (
    feasibility_negative_adjudication,
)
from ops.evidence.utfpr.h6_positive_scale_calibration.runner import (
    _feasibility_negative_payloads,
    _publish_outputs,
)

_CONFIG = Path("data/tests/utfpr_set01_h6_physical_positive_scale_oof_v1.yaml")


@dataclass(frozen=True)
class _RawRow:
    measurement_id: str
    speed_source_counts: dict[str, int]

    def to_mapping(self) -> dict[str, object]:
        return {
            "candidate_id": "h6_physical_positive_scale_oof_v1",
            "measurement_id": self.measurement_id,
            "status": "success",
            "reason": None,
            "final_speed_kmh": None,
            "speed_source_counts": self.speed_source_counts,
        }


def _payloads() -> dict[str, object]:
    lineage = {
        "research_artifact_hashes": {
            "literature_review": "4" * 64,
            "idea_to_code_matrix": "5" * 64,
            "preregistration": "6" * 64,
        },
        "research_artifact_hashes_complete": True,
        "raw_prediction_projection_sha256": (
            "5cd613644be1747d8ae89dc864ba43363d5d09eb73820fff666f6b66e9cc9bff"
        ),
        "truth_window_hash": "c451c1afb00d333bfcc8fb856fd70b0e5322608aaa5eb890d7056d126427d2a9",
        "frozen_inputs": {
            "association_hash": (
                "30b86d13f900c8c8c5c40c8a499263d417523877dc6071dc8a3357c3253fc0eb"
            ),
            "observation_cache_hash": (
                "052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a"
            ),
            "point_calibration_hash": (
                "dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576"
            ),
        },
        "structural_conditions": {
            "min_samples": 8,
            "min_span_s": 0.4,
            "min_frame_coverage": 0.5,
            "max_source_frame_gap": 20,
            "fps": 30.15,
            "longitudinal_axis": [0.0, 1.0],
        },
        "positive_scale_contract_hash": "1" * 64,
        "fold_protocol_hash": "2" * 64,
        "uncertainty_contract_hash": "3" * 64,
        "truth_used_for_oof_training": True,
        "speed_source_policy": "interval_regression_ols",
        "speed_source_counts": {"interval_regression_ols": 576},
        "speed_lineage_schema_version": 1,
        "stage_boundary_contract_hash": "b" * 64,
        "source_completeness": {"raw_prediction_rows": 72},
        "set_access": {
            "set01_accessed": True,
            "set03_accessed": False,
            "set02_set04_set05_accessed": False,
            "tumtraf_accessed": False,
            "infra_3drc_accessed": False,
        },
    }
    return {
        "structure_queue.json": {
            "eligible_truth_count": 101,
            "frozen_associated_count": 78,
            "common_cohort_count": 72,
            "measurement_ids_hash": (
                "fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214"
            ),
            "windows": [],
            "exclusions": [],
            "fixed_conditions": {},
        },
        "predictions.jsonl": b"{}\n",
        "point_metrics.json": {"point": {"success_count": 72}},
        "block_metrics.json": {},
        "stratified_metrics.json": {},
        "interval_diagnostics.json": {
            "uncertainty_failure_count": 0,
            "calibration_failure_count": 0,
        },
        "fold_calibrations.json": {"folds": []},
        "lineage_audit.json": lineage,
    }


def test_h6_publish_writes_exact_required_files_and_manifest_flags(tmp_path: Path) -> None:
    output = tmp_path / "set01_h6"
    adjudication = {
        "promotion_status": "not_admitted",
        "retained_winner_candidate_id": "interval_ols_stage_isolated",
        "stop_reason": "set01_gate_failed",
    }

    hashes = _publish_outputs(
        output,
        _payloads(),
        adjudication,
        "unit-test",
        repo_root=Path.cwd(),
        configuration_hash="a" * 64,
    )

    assert tuple(sorted(path.name for path in output.iterdir())) == tuple(
        sorted(REQUIRED_OUTPUT_FILES)
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["configuration_hash"] == "a" * 64
    assert manifest["research_artifact_hashes_complete"] is True
    assert manifest["structural_conditions"]["fps"] == 30.15
    assert manifest["association_hash"].startswith("30b86d")
    assert manifest["set_access"]["set03_accessed"] is False
    assert manifest["frozen_point_calibration_parameters_applied"] is False
    assert manifest["lane_scale_contract_hash"] == "1" * 64
    assert manifest["oof_fold_contract_hash"] == "2" * 64
    assert manifest["uncertainty_formula_hash"] == "3" * 64
    assert manifest["repository_provenance"]["observation_cache_hash"].startswith("052a7d")
    assert {
        "association_hash",
        "observation_cache_hash",
        "truth_window_hash",
        "queue_hash",
        "point_calibration_hash",
        "source_completeness",
        "set_access",
    }.issubset(manifest)
    assert set(hashes) == set(REQUIRED_OUTPUT_FILES) - {"manifest.json"}

    with pytest.raises(FileExistsError):
        _publish_outputs(
            output,
            _payloads(),
            adjudication,
            "unit-test",
            repo_root=Path.cwd(),
            configuration_hash="a" * 64,
        )


def test_h6_research_hash_mismatch_fails_before_source_or_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_h6_positive_scale_config(_CONFIG, Path.cwd())
    literature_path = tmp_path / str(config.research_gate["literature_review_path"])
    literature_path.parent.mkdir(parents=True)
    literature_path.write_text("hash drift", encoding="utf-8")
    source_accessed = False

    def fail_if_sources_are_accessed(_config: object) -> dict[str, Path]:
        nonlocal source_accessed
        source_accessed = True
        raise AssertionError("source preflight ran after research hash mismatch")

    monkeypatch.setattr(runner, "_preflight_sources", fail_if_sources_are_accessed)

    with pytest.raises(ValueError, match="research artifact SHA256 mismatch: literature_review"):
        runner.run_set01_h6(_CONFIG, repo_root=tmp_path)
    assert source_accessed is False


def test_h6_feasibility_negative_publishes_the_frozen_ten_file_result(
    tmp_path: Path,
) -> None:
    config = replace(
        load_h6_positive_scale_config(_CONFIG, Path.cwd()),
        output_path=tmp_path / "set01_h6_negative",
    )
    queue = SimpleNamespace(
        eligible_truth_count=101,
        frozen_associated_count=78,
        structure_eligible_count=72,
        measurement_ids_hash="f" * 64,
        eligible_windows=(),
        exclusions=(),
        fixed_conditions=config.structural_conditions,
    )
    rows = tuple(
        _RawRow(f"measurement-{index:03d}", {"interval_regression_ols": 8}) for index in range(72)
    )
    research_hashes = {
        name: str(config.research_gate[f"{name}_sha256"])
        for name in ("literature_review", "idea_to_code_matrix", "preregistration")
    }
    reason = "H6 training fold is missing a frozen lane"
    payloads = _feasibility_negative_payloads(
        config,
        queue,
        rows,
        {
            "speed_lineage_schema_version": 1,
            "stage_boundary_contract_hash": "b" * 64,
        },
        "5cd613644be1747d8ae89dc864ba43363d5d09eb73820fff666f6b66e9cc9bff",
        "c451c1afb00d333bfcc8fb856fd70b0e5322608aaa5eb890d7056d126427d2a9",
        research_hashes,
        reason,
    )
    adjudication = feasibility_negative_adjudication(reason)

    _publish_outputs(
        config.output_path,
        payloads,
        adjudication,
        "unit-test",
        repo_root=Path.cwd(),
        configuration_hash=config.config_sha256,
    )

    assert tuple(sorted(path.name for path in config.output_path.iterdir())) == tuple(
        sorted(REQUIRED_OUTPUT_FILES)
    )
    manifest = json.loads((config.output_path / "manifest.json").read_text(encoding="utf-8"))
    ledger = json.loads((config.output_path / "ledger.json").read_text(encoding="utf-8"))
    predictions = tuple(
        json.loads(line)
        for line in (config.output_path / "predictions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert manifest["stop_reason"] == "feasibility_negative_not_run"
    assert manifest["promotion_status"] == "not_admitted"
    assert manifest["truth_used_for_oof_training"] is False
    assert manifest["research_artifact_hashes_complete"] is True
    assert ledger["stop_reason"] == "feasibility_negative_not_run"
    assert ledger["feasibility_reason"] == reason
    assert len(predictions) == 72
    assert all(row["status"] == "success" and "oof_status" not in row for row in predictions)


def test_h6_runner_binds_the_verified_h5_source_hash_constants() -> None:
    assert (
        len(
            {
                H5_MANIFEST_SHA256,
                H5_PREDICTIONS_SHA256,
                H5_CANDIDATE_METRICS_SHA256,
                H5_BLOCK_METRICS_SHA256,
                H5_STRATIFIED_METRICS_SHA256,
            }
        )
        == 5
    )
