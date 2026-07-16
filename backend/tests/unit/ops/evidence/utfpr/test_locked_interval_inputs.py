from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.locked_test.execution_contract import (
    LockedIntervalExecutionContract,
)
from ops.evidence.utfpr.locked_test.inputs import load_locked_algorithm_inputs


def test_load_locked_algorithm_inputs_binds_affines_and_interval_calibration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    development_dir = tmp_path / "development"
    validation_dir = tmp_path / "validation"
    development_dir.mkdir()
    validation_dir.mkdir()
    candidate_metrics = {
        "candidates": {
            "baseline_regression": {
                "candidate": {
                    "candidate_id": "baseline_regression",
                    "kind": "baseline_regression",
                },
                "resubstitution_diagnostic": {
                    "calibration": {
                        "mode": "per_lane_affine",
                        "lane_affines": {
                            "1": {"slope": 0.9, "offset": 1.0},
                            "2": {"slope": 1.0, "offset": 2.0},
                            "3": {"slope": 1.1, "offset": 3.0},
                        },
                    }
                },
            }
        }
    }
    candidate_metrics_path = development_dir / "candidate_metrics.json"
    candidate_metrics_path.write_text(
        json.dumps(candidate_metrics, sort_keys=True),
        encoding="ascii",
    )
    interval_payload = {
        "profile": "interval_ols",
        "calibration": {"p50_radius": 4.0, "p90_radius": 15.0},
        "calibration_input_hash": "a" * 64,
        "sample_count": 239,
        "validation_block_ids": ["Set03:000000-000060"],
    }
    interval_path = validation_dir / "interval_calibration.json"
    interval_path.write_text(json.dumps(interval_payload, sort_keys=True), encoding="ascii")
    candidate_config = {
        "estimator": {"method": "interval_ols", "fps": 30.15},
        "set01": {
            "development_dir": str(development_dir.relative_to(tmp_path)),
            "calibration": {
                "mode": "per_lane_affine",
                "lanes": {
                    "1": {"slope": 0.97, "offset": 4.9, "n": 18},
                    "2": {"slope": 0.95, "offset": 4.0, "n": 24},
                    "3": {"slope": 0.99, "offset": 0.8, "n": 30},
                },
            },
        },
        "output": {"path": str(validation_dir.relative_to(tmp_path))},
        "interval_calibration": {"for_locked_test_application": True},
    }
    candidate_path = tmp_path / "candidate.yaml"
    candidate_path.write_text(
        yaml.safe_dump(candidate_config, sort_keys=False),
        encoding="utf-8",
    )
    contract = replace(
        _versioned_contract(),
        candidate_config_path=Path("candidate.yaml"),
        candidate_config_sha256=_sha256(candidate_path),
        set01_candidate_metrics_sha256=_sha256(candidate_metrics_path),
        set03_interval_calibration_sha256=_sha256(interval_path),
    )
    monkeypatch.setattr(
        "ops.evidence.utfpr.locked_test.inputs.validate_locked_execution_contract",
        lambda value: value,
    )

    inputs = load_locked_algorithm_inputs(contract, repo_root=tmp_path)

    assert inputs.primary_lane_affines == {
        "1": (0.97, 4.9),
        "2": (0.95, 4.0),
        "3": (0.99, 0.8),
    }
    assert inputs.baseline_lane_affines == {
        "1": (0.9, 1.0),
        "2": (1.0, 2.0),
        "3": (1.1, 3.0),
    }
    assert inputs.baseline_point_calibration_hash == canonical_hash(
        candidate_metrics["candidates"]["baseline_regression"]["resubstitution_diagnostic"][
            "calibration"
        ]
    )
    assert inputs.interval_calibration.p50_radius == 4.0
    assert inputs.interval_calibration.p90_radius == 15.0
    assert inputs.interval_calibration_input_hash == "a" * 64
    assert inputs.interval_calibration_sample_count == 239


def test_load_locked_algorithm_inputs_rejects_changed_candidate_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate_path = tmp_path / "candidate.yaml"
    candidate_path.write_text(
        yaml.safe_dump(
            {
                "estimator": {"method": "interval_ols", "fps": 30.15},
                "set01": {
                    "development_dir": "development",
                    "calibration": {
                        "mode": "per_lane_affine",
                        "lanes": {
                            "1": {"slope": 1.0, "offset": 0.0},
                            "2": {"slope": 1.0, "offset": 0.0},
                            "3": {"slope": 1.0, "offset": 0.0},
                        },
                    },
                },
                "output": {"path": "validation"},
                "interval_calibration": {"for_locked_test_application": True},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "development").mkdir()
    metrics_path = tmp_path / "development/candidate_metrics.json"
    metrics_path.write_text("{}", encoding="ascii")
    contract = replace(
        _versioned_contract(),
        candidate_config_path=Path("candidate.yaml"),
        candidate_config_sha256=_sha256(candidate_path),
        set01_candidate_metrics_sha256="0" * 64,
    )
    monkeypatch.setattr(
        "ops.evidence.utfpr.locked_test.inputs.validate_locked_execution_contract",
        lambda value: value,
    )

    try:
        load_locked_algorithm_inputs(contract, repo_root=tmp_path)
    except ValueError as exc:
        assert str(exc) == "Set01 candidate metrics hash mismatch"
    else:
        raise AssertionError("changed candidate metrics were accepted")


def test_load_locked_algorithm_inputs_rejects_symlinked_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "candidate-target.yaml"
    target.write_text("estimator: {}\n", encoding="ascii")
    candidate = tmp_path / "candidate.yaml"
    candidate.symlink_to(target)
    contract = replace(
        _versioned_contract(),
        candidate_config_path=Path("candidate.yaml"),
        candidate_config_sha256=_sha256(target),
    )
    monkeypatch.setattr(
        "ops.evidence.utfpr.locked_test.inputs.validate_locked_execution_contract",
        lambda value: value,
    )

    with pytest.raises(ValueError, match="invalid locked candidate config"):
        load_locked_algorithm_inputs(contract, repo_root=tmp_path)


def test_load_locked_algorithm_inputs_rejects_resealed_contract_before_inputs(
    tmp_path: Path,
) -> None:
    contract = _versioned_contract()
    forged = replace(contract, model_sha256="f" * 64)

    with pytest.raises(ValueError, match="execution contract provenance"):
        load_locked_algorithm_inputs(forged, repo_root=tmp_path)


def _versioned_contract() -> LockedIntervalExecutionContract:
    repo_root = Path(__file__).resolve().parents[6]
    return LockedIntervalExecutionContract.from_yaml(
        repo_root / "data/tests/utfpr_locked_interval_execution_v1.yaml"
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
