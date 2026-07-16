from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from domain.speed.interval_calibration import IntervalCalibration
from ops.evidence.utfpr.locked_test.execution_contract import (
    LockedIntervalExecutionContract,
)
from ops.evidence.utfpr.locked_test.inputs import LockedAlgorithmInputs


def _contract() -> LockedIntervalExecutionContract:
    root = Path(__file__).resolve().parents[6]
    return LockedIntervalExecutionContract.from_yaml(
        root / "data/tests/utfpr_locked_interval_execution_v1.yaml"
    )


def _install_contract_loader(monkeypatch: pytest.MonkeyPatch, contract: Any) -> None:
    from ops.evidence.utfpr.locked_test import preflight

    def load(
        cls: type[LockedIntervalExecutionContract],
        path: Path,
        *,
        expected_source_hash: str | None = None,
    ) -> LockedIntervalExecutionContract:
        assert expected_source_hash == contract.source_hash
        return contract

    monkeypatch.setattr(
        preflight.LockedIntervalExecutionContract,
        "from_yaml",
        classmethod(load),
    )


def _candidate_config() -> SimpleNamespace:
    return SimpleNamespace(
        config_sha256="c" * 64,
        output_path=Path("set03-result"),
        attempt_marker_path=Path("set03-result.attempt.json"),
    )


def _inputs(contract: LockedIntervalExecutionContract) -> LockedAlgorithmInputs:
    return LockedAlgorithmInputs(
        primary_lane_affines={"1": (1.0, 0.0)},
        baseline_lane_affines={"1": (1.0, 0.0)},
        baseline_point_calibration_hash="d" * 64,
        interval_calibration=IntervalCalibration(p50_radius=1.0, p90_radius=2.0),
        candidate_config_sha256=contract.candidate_config_sha256,
        candidate_metrics_sha256=contract.set01_candidate_metrics_sha256,
        interval_calibration_sha256=contract.set03_interval_calibration_sha256,
        interval_calibration_input_hash="a" * 64,
        interval_calibration_sample_count=10,
        interval_calibration_block_ids=("block-0",),
        candidate_config_path=Path("candidate.yaml"),
        candidate_metrics_path=Path("candidate_metrics.json"),
        interval_calibration_path=Path("interval_calibration.json"),
    )


def _state(contract: LockedIntervalExecutionContract) -> dict[str, object]:
    return {
        "git_commit": "a" * 40,
        "git_dirty": False,
        "dependency_lock_hash": "b" * 64,
        "model_name": contract.model_name,
        "model_weights_hash": contract.model_sha256,
    }


def _readiness(inputs: LockedAlgorithmInputs) -> dict[str, object]:
    return {
        "ready_for_first_access": True,
        "test_data_accessed": False,
        "interval_calibration_sha256": inputs.interval_calibration_sha256,
        "interval_calibration_input_hash": inputs.interval_calibration_input_hash,
    }


def _write_readiness_inputs(
    root: Path,
    contract: LockedIntervalExecutionContract,
    readiness: dict[str, object],
    *,
    stored_report: dict[str, object] | None = None,
) -> None:
    report_path = root / contract.pre_access_readiness_report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(readiness if stored_report is None else stored_report),
        encoding="ascii",
    )
    receipt_path = root / contract.pre_access_receipt_path
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text("synthetic receipt\n", encoding="ascii")


def test_preflight_rejects_existing_marker_before_any_readiness_or_fetch_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import preflight

    contract = replace(
        _contract(),
        output_path=Path("formal-output"),
        candidate_config_sha256="c" * 64,
    )
    _install_contract_loader(monkeypatch, contract)
    marker = tmp_path / "formal-output.attempt.json"
    marker.write_text("started\n", encoding="ascii")
    calls: list[str] = []

    def forbidden(**_: object) -> dict[str, object]:
        calls.append("readiness")
        raise AssertionError("readiness must not run after an existing marker")

    with pytest.raises(ValueError, match="attempt marker already exists"):
        preflight.strict_preflight(
            tmp_path / "contract.yaml",
            expected_source_hash=contract.source_hash,
            repo_root=tmp_path,
            model_path=tmp_path / contract.model_name,
            readiness_evaluator=forbidden,
        )

    assert calls == []


@pytest.mark.parametrize("existing", ["output", "staging"])
def test_preflight_rejects_existing_publish_paths_before_callbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing: str,
) -> None:
    from ops.evidence.utfpr.locked_test import preflight

    contract = replace(_contract(), output_path=Path("formal-output"))
    _install_contract_loader(monkeypatch, contract)
    blocked_path = tmp_path / ("formal-output" if existing == "output" else "formal-output.staging")
    blocked_path.mkdir()
    calls: list[str] = []

    def forbidden(*_: object, **__: object) -> dict[str, object]:
        calls.append("callback")
        raise AssertionError("callbacks must not run after an existing publish path")

    with pytest.raises(ValueError, match="already exists"):
        preflight.strict_preflight(
            tmp_path / "contract.yaml",
            expected_source_hash=contract.source_hash,
            repo_root=tmp_path,
            model_path=tmp_path / contract.model_name,
            provenance_loader=forbidden,
        )
    assert calls == []


def test_preflight_rejects_contract_source_hash_before_callbacks(tmp_path: Path) -> None:
    from ops.evidence.utfpr.locked_test import preflight

    contract = _contract()
    with pytest.raises(ValueError, match="source hash mismatch"):
        preflight.strict_preflight(
            contract.source_path,
            expected_source_hash="f" * 64,
            repo_root=tmp_path,
            model_path=tmp_path / contract.model_name,
        )


def test_preflight_rechecks_clean_provenance_and_returns_frozen_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import preflight

    contract = replace(
        _contract(),
        output_path=Path("formal-output"),
        candidate_config_sha256="c" * 64,
    )
    _install_contract_loader(monkeypatch, contract)
    candidate = _candidate_config()
    candidate.config_sha256 = contract.candidate_config_sha256
    inputs = _inputs(contract)
    state = _state(contract)
    readiness = {
        "ready_for_first_access": True,
        "test_data_accessed": False,
        "contract": "frozen",
        "comparators": ["baseline_regression"],
        "nested": {"state": "frozen"},
        "interval_calibration_sha256": inputs.interval_calibration_sha256,
        "interval_calibration_input_hash": inputs.interval_calibration_input_hash,
    }
    calls: list[str] = []

    def provenance(*_: object, **__: object) -> dict[str, object]:
        calls.append("provenance")
        return dict(state)

    def candidate_loader(*_: object, **__: object) -> SimpleNamespace:
        calls.append("candidate")
        return candidate

    def readiness_evaluator(**kwargs: object) -> dict[str, object]:
        calls.append("readiness")
        assert kwargs["repository_state"] == state
        return readiness

    def input_loader(*_: object, **__: object) -> LockedAlgorithmInputs:
        calls.append("inputs")
        return inputs

    report_path = tmp_path / contract.pre_access_readiness_report_path
    report_path.parent.mkdir(parents=True)
    receipt_path = tmp_path / contract.pre_access_receipt_path
    receipt_path.write_text("synthetic receipt\n", encoding="ascii")
    report_path.write_text(json.dumps(readiness), encoding="ascii")
    result = preflight.strict_preflight(
        tmp_path / "contract.yaml",
        expected_source_hash=contract.source_hash,
        repo_root=tmp_path,
        model_path=tmp_path / contract.model_name,
        provenance_loader=provenance,
        candidate_loader=candidate_loader,
        readiness_evaluator=readiness_evaluator,
        input_loader=input_loader,
    )

    assert result.output_path == tmp_path / "formal-output"
    assert result.marker_path == tmp_path / "formal-output.attempt.json"
    assert result.staging_path == tmp_path / "formal-output.staging"
    assert result.readiness["contract"] == "frozen"
    assert result.readiness["comparators"] == ("baseline_regression",)
    nested = result.readiness["nested"]
    with pytest.raises(TypeError):
        nested["state"] = "changed"  # type: ignore[index]
    assert calls.count("provenance") == 2
    assert calls.count("inputs") == 2


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("interval_calibration_sha256", None, "calibration hash mismatch"),
        ("interval_calibration_input_hash", None, "calibration provenance mismatch"),
        ("interval_calibration_sha256", "f" * 64, "calibration hash mismatch"),
        ("interval_calibration_input_hash", "f" * 64, "calibration provenance mismatch"),
    ],
)
def test_preflight_requires_readiness_calibration_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
    message: str,
) -> None:
    from ops.evidence.utfpr.locked_test import preflight

    contract = replace(
        _contract(),
        output_path=Path("formal-output"),
        candidate_config_sha256="c" * 64,
    )
    _install_contract_loader(monkeypatch, contract)
    candidate = _candidate_config()
    inputs = _inputs(contract)
    readiness = _readiness(inputs)
    readiness[field] = value
    _write_readiness_inputs(tmp_path, contract, readiness)

    with pytest.raises(ValueError, match=message):
        preflight.strict_preflight(
            tmp_path / "contract.yaml",
            expected_source_hash=contract.source_hash,
            repo_root=tmp_path,
            model_path=tmp_path / contract.model_name,
            provenance_loader=lambda *_args, **_kwargs: _state(contract),
            candidate_loader=lambda *_args, **_kwargs: candidate,
            readiness_evaluator=lambda **_kwargs: readiness,
            input_loader=lambda *_args, **_kwargs: inputs,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model_weights_hash", "f" * 64, "model hash differs"),
        ("dependency_lock_hash", "missing", "dependency lock hash"),
    ],
)
def test_preflight_rejects_model_or_lock_provenance_before_readiness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
    message: str,
) -> None:
    from ops.evidence.utfpr.locked_test import preflight

    contract = replace(_contract(), output_path=Path("formal-output"))
    _install_contract_loader(monkeypatch, contract)
    state = _state(contract)
    state[field] = value
    calls: list[str] = []

    def readiness(**_: object) -> dict[str, object]:
        calls.append("readiness")
        return {}

    with pytest.raises(ValueError, match=message):
        preflight.strict_preflight(
            tmp_path / "contract.yaml",
            expected_source_hash=contract.source_hash,
            repo_root=tmp_path,
            model_path=tmp_path / contract.model_name,
            provenance_loader=lambda *_args, **_kwargs: state,
            readiness_evaluator=readiness,
        )
    assert calls == []


@pytest.mark.parametrize(
    ("readiness_update", "stored_report", "message"),
    [
        ({"ready_for_first_access": False}, None, "not ready_for_first_access"),
        ({"test_data_accessed": True}, None, "test_data_accessed=false"),
        ({}, {"different": True}, "differs from recomputed readiness"),
    ],
)
def test_preflight_rejects_readiness_or_stored_report_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    readiness_update: dict[str, object],
    stored_report: dict[str, object] | None,
    message: str,
) -> None:
    from ops.evidence.utfpr.locked_test import preflight

    contract = replace(
        _contract(),
        output_path=Path("formal-output"),
        candidate_config_sha256="c" * 64,
    )
    _install_contract_loader(monkeypatch, contract)
    candidate = _candidate_config()
    inputs = _inputs(contract)
    readiness = _readiness(inputs)
    readiness.update(readiness_update)
    _write_readiness_inputs(
        tmp_path,
        contract,
        readiness,
        stored_report=stored_report,
    )

    with pytest.raises(ValueError, match=message):
        preflight.strict_preflight(
            tmp_path / "contract.yaml",
            expected_source_hash=contract.source_hash,
            repo_root=tmp_path,
            model_path=tmp_path / contract.model_name,
            provenance_loader=lambda *_args, **_kwargs: _state(contract),
            candidate_loader=lambda *_args, **_kwargs: candidate,
            readiness_evaluator=lambda **_kwargs: readiness,
            input_loader=lambda *_args, **_kwargs: inputs,
        )


@pytest.mark.parametrize("drift", ["repository", "inputs"])
def test_preflight_rejects_terminal_snapshot_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
) -> None:
    from ops.evidence.utfpr.locked_test import preflight

    contract = replace(
        _contract(),
        output_path=Path("formal-output"),
        candidate_config_sha256="c" * 64,
    )
    _install_contract_loader(monkeypatch, contract)
    candidate = _candidate_config()
    inputs = _inputs(contract)
    readiness = _readiness(inputs)
    _write_readiness_inputs(tmp_path, contract, readiness)
    provenance_calls = 0
    input_calls = 0

    def provenance(*_: object, **__: object) -> dict[str, object]:
        nonlocal provenance_calls
        provenance_calls += 1
        state = _state(contract)
        if drift == "repository" and provenance_calls == 2:
            state["git_commit"] = "f" * 40
        return state

    def input_loader(*_: object, **__: object) -> LockedAlgorithmInputs:
        nonlocal input_calls
        input_calls += 1
        if drift == "inputs" and input_calls == 2:
            return replace(inputs, interval_calibration_input_hash="f" * 64)
        return inputs

    message = "repository provenance changed" if drift == "repository" else "inputs changed"
    with pytest.raises(ValueError, match=message):
        preflight.strict_preflight(
            tmp_path / "contract.yaml",
            expected_source_hash=contract.source_hash,
            repo_root=tmp_path,
            model_path=tmp_path / contract.model_name,
            provenance_loader=provenance,
            candidate_loader=lambda *_args, **_kwargs: candidate,
            readiness_evaluator=lambda **_kwargs: readiness,
            input_loader=input_loader,
        )


def test_preflight_rejects_dirty_provenance_before_readiness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import preflight

    contract = replace(_contract(), output_path=Path("formal-output"))
    _install_contract_loader(monkeypatch, contract)
    calls: list[str] = []

    def provenance(*_: object, **__: object) -> dict[str, object]:
        return {
            "git_commit": "a" * 40,
            "git_dirty": True,
            "dependency_lock_hash": "b" * 64,
            "model_name": contract.model_name,
            "model_weights_hash": contract.model_sha256,
        }

    def readiness(**_: object) -> dict[str, object]:
        calls.append("readiness")
        return {}

    with pytest.raises(ValueError, match="git_dirty=false"):
        preflight.strict_preflight(
            tmp_path / "contract.yaml",
            expected_source_hash=contract.source_hash,
            repo_root=tmp_path,
            model_path=tmp_path / contract.model_name,
            provenance_loader=provenance,
            readiness_evaluator=readiness,
        )
    assert calls == []
