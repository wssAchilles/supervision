from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from ops.evidence.utfpr.locked_test.publisher import DirectoryPublishDurabilityError

_SETS = ("Set02", "Set04", "Set05")
_METHODS = ("interval_ols", "baseline_regression")


@dataclass(frozen=True)
class _Row:
    set_id: str
    method: str
    measurement_id: str


def _preflight(tmp_path: Path) -> SimpleNamespace:
    output = tmp_path / "locked-result"
    contract = SimpleNamespace(
        run_id="utfpr-locked-interval-test-v1",
        candidate_config_sha256="1" * 64,
        primary_method="interval_ols",
        comparator="baseline_regression",
        source_path=tmp_path / "contract.yaml",
        source_hash="2" * 64,
        contract_sha256="3" * 64,
        model_name="yolo11n.pt",
        model_sha256="4" * 64,
    )
    inputs = SimpleNamespace(
        candidate_config_path=tmp_path / "candidate.yaml",
        candidate_config_sha256="1" * 64,
        candidate_metrics_path=tmp_path / "candidate_metrics.json",
        candidate_metrics_sha256="5" * 64,
        interval_calibration_path=tmp_path / "interval_calibration.json",
        interval_calibration_sha256="6" * 64,
        interval_calibration_input_hash="7" * 64,
        baseline_point_calibration_hash="8" * 64,
    )
    return SimpleNamespace(
        contract=contract,
        inputs=inputs,
        provenance={
            "git_commit": "a" * 40,
            "git_dirty": False,
            "dependency_lock_hash": "9" * 64,
            "model_weights_hash": "4" * 64,
        },
        readiness={"ready_for_first_access": True, "test_data_accessed": False},
        output_path=output,
        marker_path=output.with_name(output.name + ".attempt.json"),
        staging_path=output.with_name(output.name + ".staging"),
    )


def _artifact(tmp_path: Path, set_id: str) -> SimpleNamespace:
    token = set_id[-2:]
    partitions = ("Set02a", "Set02b") if set_id == "Set02" else (set_id,)
    return SimpleNamespace(
        set_id=set_id,
        clip=f"{set_id}_video01.h264",
        camera_id=f"utfpr_{set_id.lower()}",
        evaluation_queue=f"queue:{set_id}",
        contract_source_path=tmp_path / "contract.yaml",
        contract_source_raw_sha256="2" * 64,
        contract_sha256="3" * 64,
        metric_projection_source_path=tmp_path / "projection.yaml",
        metric_projection_source_raw_sha256="a" * 64,
        root_path=tmp_path / set_id,
        video_path=tmp_path / f"{set_id}_video01.h264",
        xml_path=tmp_path / f"{set_id}_video01.xml",
        config_source_paths={"utfpr_evidence_sha256": tmp_path / "utfpr.yaml"},
        config_source_sha256={"utfpr_evidence_sha256": token * 32},
        asset_sha256={f"{set_id}_video01.h264": (token.lower() * 32)},
        geometry_partition=f"{set_id}a" if set_id == "Set02" else set_id,
        geometry_paths={
            "lanes": tmp_path / set_id / "lanes.xml",
            "matrix": tmp_path / set_id / "matrix.txt",
        },
        verified_geometry_paths={
            partition: {
                "lanes": tmp_path / partition / "lanes.xml",
                "matrix": tmp_path / partition / "matrix.txt",
            }
            for partition in partitions
        },
        verified_geometry_hashes={
            partition: {"lanes_sha256": "b" * 64, "matrix_sha256": "c" * 64}
            for partition in partitions
        },
        geometry_hashes={"lanes_sha256": "b" * 64, "matrix_sha256": "c" * 64},
        v1_cache_hash="d" * 64,
        v1_manifest_sha256="e" * 64,
        v1_rows_sha256="f" * 64,
        v1_rows_hash="0" * 64,
        source_observation_cache_hash="d" * 64,
        source_observation_manifest_sha256="e" * 64,
        truth_events_sha256="1" * 64,
        association_csv_sha256="2" * 64,
        association_manifest_sha256="3" * 64,
        association_completion_sha256="4" * 64,
        association_hash="5" * 64,
        v2_cache_hash="6" * 64,
        v2_manifest_sha256="7" * 64,
        v2_rows_sha256="8" * 64,
        v2_rows_hash="9" * 64,
        projection_contract_hash="a" * 64,
        metric_observation_projection_hash="b" * 64,
    )


def _evaluations(set_id: str) -> dict[str, SimpleNamespace]:
    return {
        method: SimpleNamespace(
            method=method,
            metrics={"n": 1, "set_id": set_id},
            block_metrics={"block": {"n": 1}},
            stratified_metrics={"lane": {"1": {"n": 1}}},
            predictions=(_Row(set_id, method, f"{set_id}-m1"),),
            matches=(_Row(set_id, method, f"{set_id}-m1"),),
        )
        for method in _METHODS
    }


def _install_success_stubs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[Any, SimpleNamespace, list[str], list[tuple[str, tuple[Any, ...], dict[str, Any]]]]:
    import ops.evidence.utfpr.locked_test.runner as runner

    preflight = _preflight(tmp_path)
    order: list[str] = []
    bootstrap_calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def preflight_loader(*args: Any, **kwargs: Any) -> SimpleNamespace:
        assert not preflight.marker_path.exists()
        order.append("preflight")
        return preflight

    def prepare(*args: Any, **kwargs: Any) -> SimpleNamespace:
        set_id = args[1]
        marker = json.loads(preflight.marker_path.read_text(encoding="utf-8"))
        assert marker["status"] == "started"
        order.append(f"prepare:{set_id}")
        return _artifact(tmp_path, set_id)

    def evaluate(*args: Any, **kwargs: Any) -> dict[str, SimpleNamespace]:
        artifact = args[1]
        order.append(f"evaluate:{artifact.set_id}")
        return _evaluations(artifact.set_id)

    def bootstrap(cohorts: Any, **kwargs: Any) -> dict[str, object]:
        rows = tuple(cohorts)
        method = rows[0][1][0].method
        bootstrap_calls.append((method, rows, dict(kwargs)))
        order.append(f"bootstrap:{method}")
        return {"method": method, "n": 3}

    def accept(contract: Any, evaluations: Any) -> dict[str, object]:
        assert tuple(evaluations) == _SETS
        assert all(tuple(evaluations[set_id]) == _METHODS for set_id in _SETS)
        order.append("acceptance")
        return {"accepted": True, "primary_matched_total": 3}

    def publish(staging: Path, output: Path) -> Path:
        order.append("publish")
        staging.rename(output)
        return output

    monkeypatch.setattr(runner, "strict_preflight", preflight_loader)
    monkeypatch.setattr(runner, "prepare_locked_set_artifacts", prepare)
    monkeypatch.setattr(runner, "evaluate_locked_methods", evaluate)
    monkeypatch.setattr(runner, "cluster_bootstrap_ci_many", bootstrap)
    monkeypatch.setattr(runner, "validate_locked_acceptance", accept)
    monkeypatch.setattr(runner, "publish_directory_noreplace", publish)
    return runner, preflight, order, bootstrap_calls


def test_runner_executes_fixed_chain_and_publishes_traceable_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, preflight, order, bootstrap_calls = _install_success_stubs(monkeypatch, tmp_path)

    output = runner.run_locked_interval_test(
        tmp_path / "contract.yaml",
        expected_source_hash="2" * 64,
        repo_root=tmp_path,
        model_path=tmp_path / "yolo11n.pt",
        started_at="2026-07-16T00:00:00+00:00",
    )

    assert output == preflight.output_path
    assert order == [
        "preflight",
        "prepare:Set02",
        "evaluate:Set02",
        "prepare:Set04",
        "evaluate:Set04",
        "prepare:Set05",
        "evaluate:Set05",
        "bootstrap:interval_ols",
        "bootstrap:baseline_regression",
        "acceptance",
        "publish",
    ]
    actual_bootstrap = [
        (method, [row[0] for row in cohorts], kwargs) for method, cohorts, kwargs in bootstrap_calls
    ]
    assert actual_bootstrap == [
        ("interval_ols", list(_SETS), {"fps": 30.15, "iterations": 10_000, "seed": 0}),
        (
            "baseline_regression",
            list(_SETS),
            {"fps": 30.15, "iterations": 10_000, "seed": 0},
        ),
    ]

    marker = json.loads(preflight.marker_path.read_text(encoding="utf-8"))
    manifest_path = output / "manifest.json"
    assert marker["status"] == "completed"
    assert marker["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert not preflight.staging_path.exists()
    assert json.loads((output / "bootstrap.json").read_text(encoding="utf-8")) == {
        "baseline_regression": {"method": "baseline_regression", "n": 3},
        "interval_ols": {"method": "interval_ols", "n": 3},
    }
    assert json.loads((output / "acceptance.json").read_text(encoding="utf-8"))["accepted"]
    for set_id in _SETS:
        for method in _METHODS:
            method_dir = output / set_id / method
            for name in (
                "metrics.json",
                "block_metrics.json",
                "stratified_metrics.json",
                "predictions.jsonl",
                "matches.jsonl",
            ):
                payload = (method_dir / name).read_text(encoding="utf-8")
                if name.endswith(".jsonl"):
                    assert all(json.loads(line) for line in payload.splitlines())
                else:
                    assert json.loads(payload)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["contract"]["contract_sha256"] == "3" * 64
    assert manifest["contract"]["model_sha256"] == "4" * 64
    assert manifest["inputs"]["candidate_metrics_sha256"] == "5" * 64
    assert manifest["sets"]["Set04"]["v2_cache_hash"] == "6" * 64
    assert manifest["sets"]["Set05"]["association_hash"] == "5" * 64
    assert manifest["sets"]["Set02"]["metric_observation_projection_hash"] == "b" * 64
    assert manifest["sets"]["Set02"]["clip"] == "Set02_video01.h264"
    assert manifest["sets"]["Set02"]["camera_id"] == "utfpr_set02"
    assert manifest["sets"]["Set02"]["geometry_partition"] == "Set02a"
    assert manifest["sets"]["Set02"]["verified_geometry_hashes"]["Set02a"] == {
        "lanes_sha256": "b" * 64,
        "matrix_sha256": "c" * 64,
    }
    assert manifest["sets"]["Set02"]["metric_projection_source_raw_sha256"] == "a" * 64
    assert set(manifest["output_file_hashes"]) == {
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    assert all(
        hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
        for name, digest in manifest["output_file_hashes"].items()
    )


def test_runner_preflight_failure_creates_no_marker_or_prepare_side_effect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ops.evidence.utfpr.locked_test.runner as runner

    marker = tmp_path / "locked-result.attempt.json"
    prepared: list[str] = []
    monkeypatch.setattr(
        runner,
        "strict_preflight",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("not ready")),
    )
    monkeypatch.setattr(
        runner,
        "prepare_locked_set_artifacts",
        lambda *args, **kwargs: prepared.append("prepare"),
    )

    with pytest.raises(ValueError, match="not ready"):
        runner.run_locked_interval_test(
            tmp_path / "contract.yaml",
            expected_source_hash="2" * 64,
            repo_root=tmp_path,
            model_path=tmp_path / "yolo11n.pt",
        )

    assert not marker.exists()
    assert prepared == []


def test_runner_set04_failure_stops_before_set05_and_records_failed_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, preflight, order, _ = _install_success_stubs(monkeypatch, tmp_path)
    original_prepare = runner.prepare_locked_set_artifacts

    def prepare(*args: Any, **kwargs: Any) -> Any:
        if args[1] == "Set04":
            order.append("prepare:Set04")
            raise RuntimeError("Set04 synthetic failure")
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(runner, "prepare_locked_set_artifacts", prepare)

    with pytest.raises(RuntimeError, match="Set04 synthetic failure"):
        runner.run_locked_interval_test(
            tmp_path / "contract.yaml",
            expected_source_hash="2" * 64,
            repo_root=tmp_path,
            model_path=tmp_path / "yolo11n.pt",
        )

    assert order == ["preflight", "prepare:Set02", "evaluate:Set02", "prepare:Set04"]
    assert "Set05" not in " ".join(order)
    marker = json.loads(preflight.marker_path.read_text(encoding="utf-8"))
    assert marker["status"] == "failed"
    assert marker["failure_type"] == "RuntimeError"
    assert not preflight.output_path.exists()


def test_runner_records_committed_uncertain_publish_and_preserves_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, preflight, order, _ = _install_success_stubs(monkeypatch, tmp_path)

    def uncertain_publish(staging: Path, output: Path) -> Path:
        order.append("publish")
        staging.rename(output)
        raise DirectoryPublishDurabilityError(output, OSError("parent fsync failed"))

    monkeypatch.setattr(runner, "publish_directory_noreplace", uncertain_publish)

    with pytest.raises(DirectoryPublishDurabilityError):
        runner.run_locked_interval_test(
            tmp_path / "contract.yaml",
            expected_source_hash="2" * 64,
            repo_root=tmp_path,
            model_path=tmp_path / "yolo11n.pt",
        )

    marker = json.loads(preflight.marker_path.read_text(encoding="utf-8"))
    assert marker["status"] == "failed"
    assert marker["failure_type"] == "DirectoryPublishDurabilityError"
    assert marker["commit_state"] == "committed_uncertain"
    assert marker["output_path"] == str(preflight.output_path)
    assert (
        marker["manifest_sha256"]
        == hashlib.sha256((preflight.output_path / "manifest.json").read_bytes()).hexdigest()
    )
    assert preflight.output_path.is_dir()
    assert (preflight.output_path / "manifest.json").is_file()
    assert not preflight.staging_path.exists()


def test_runner_cli_routes_only_frozen_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ops.evidence.utfpr.locked_test.runner as runner

    observed: dict[str, object] = {}

    def run(contract_path: Path, **kwargs: object) -> Path:
        observed.update({"contract_path": contract_path, **kwargs})
        return tmp_path / "result"

    monkeypatch.setattr(runner, "run_locked_interval_test", run)

    assert (
        runner.main(
            [
                "--contract",
                str(tmp_path / "contract.yaml"),
                "--contract-source-hash",
                "2" * 64,
                "--repo-root",
                str(tmp_path),
                "--model",
                str(tmp_path / "yolo11n.pt"),
            ]
        )
        == 0
    )
    assert observed == {
        "contract_path": tmp_path / "contract.yaml",
        "expected_source_hash": "2" * 64,
        "repo_root": tmp_path,
        "model_path": tmp_path / "yolo11n.pt",
    }
