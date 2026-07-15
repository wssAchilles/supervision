from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from ops.evidence import run_dataset_benchmark
from ops.evidence.core import canonical_hash


def test_locked_interval_protocol_loads_preaccess_contract(tmp_path: Path) -> None:
    from ops.evidence.utfpr.locked_test.contracts import LockedTestReadinessProtocol

    contract = _readiness_contract()
    path = _write_contract(tmp_path, contract)

    protocol = LockedTestReadinessProtocol.from_yaml(path)

    assert protocol.schema_version == 2
    assert protocol.protocol_id == "utfpr_locked_interval_v2"
    assert protocol.access_state == "pre_access_ready"
    assert protocol.primary_method == "interval_ols"
    assert protocol.comparators == ("baseline_regression",)
    assert protocol.evaluation_plan_hash == canonical_hash(contract["evaluation"])
    assert tuple(protocol.geometry_bindings) == ("Set02", "Set04", "Set05")
    assert tuple(protocol.geometry_bindings["Set02"]) == ("Set02a", "Set02b")
    assert protocol.contract_sha256 == canonical_hash(contract)
    assert protocol.source_hash == hashlib.sha256(path.read_bytes()).hexdigest()


def test_repository_readiness_contract_binds_versioned_public_evidence() -> None:
    from ops.evidence.utfpr.locked_test.contracts import LockedTestReadinessProtocol

    repo_root = Path(__file__).resolve().parents[6]
    protocol = LockedTestReadinessProtocol.from_yaml(
        repo_root / "data/tests/utfpr_locked_interval_readiness_v2.yaml"
    )

    assert protocol.evaluation["candidate_config_sha256"] == _file_hash(
        repo_root / "data/tests/utfpr_set03_interval_ols_candidate_v1.yaml"
    )
    assert protocol.association_rules_sha256 == _file_hash(
        repo_root / "data/tests/utfpr_locked_interval_association_v1.yaml"
    )
    assert protocol.statistical_protocol_sha256 == _file_hash(
        repo_root / "data/tests/utfpr_locked_interval_statistics_v1.yaml"
    )
    assert protocol.geometry_manifest_sha256 == _file_hash(
        repo_root / "data/tests/utfpr_public_assets.yaml"
    )


def test_preaccess_freeze_receipt_binds_evaluation_and_public_anchors(tmp_path: Path) -> None:
    from ops.evidence.utfpr.locked_test.contracts import (
        LockedTestReadinessProtocol,
        LockedTestReadinessReceipt,
    )

    protocol = LockedTestReadinessProtocol.from_yaml(
        _write_contract(tmp_path, _readiness_contract())
    )
    freeze = _freeze_payload(protocol)
    payload = {
        "schema_version": 2,
        "pre_access_freeze": freeze,
        "pre_access_freeze_sha256": canonical_hash(freeze),
    }
    path = tmp_path / "pre_access_freeze.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    receipt = LockedTestReadinessReceipt.from_yaml(path)

    assert receipt.schema_version == 2
    assert receipt.pre_access_freeze.protocol_contract_sha256 == protocol.contract_sha256
    assert receipt.pre_access_freeze.evaluation_plan_hash == protocol.evaluation_plan_hash
    assert receipt.pre_access_freeze.association_rules_sha256 == (protocol.association_rules_sha256)
    assert receipt.pre_access_freeze.statistical_protocol_sha256 == (
        protocol.statistical_protocol_sha256
    )
    assert receipt.pre_access_freeze.git_commit == "f" * 40
    assert receipt.pre_access_freeze_sha256 == canonical_hash(freeze)
    assert receipt.source_hash == hashlib.sha256(path.read_bytes()).hexdigest()


def test_receipt_writer_freezes_clean_repository_and_geometry(tmp_path: Path) -> None:
    from ops.evidence.utfpr.locked_test.contracts import (
        LockedTestReadinessProtocol,
        LockedTestReadinessReceipt,
        write_locked_test_readiness_receipt,
    )

    protocol = LockedTestReadinessProtocol.from_yaml(
        _write_contract(tmp_path, _readiness_contract())
    )
    output = tmp_path / "generated-freeze.yaml"

    receipt = write_locked_test_readiness_receipt(
        protocol,
        repository_state={
            "git_dirty": False,
            "git_commit": "f" * 40,
            "dependency_lock_hash": "1" * 64,
            "model_weights_hash": "2" * 64,
        },
        geometry_bindings={
            set_id: dict(partitions) for set_id, partitions in protocol.geometry_bindings.items()
        },
        output_path=output,
    )

    loaded = LockedTestReadinessReceipt.from_yaml(output)
    assert loaded == receipt
    assert loaded.pre_access_freeze.evaluation_plan_hash == protocol.evaluation_plan_hash
    assert loaded.pre_access_freeze.geometry_hash == _freeze_payload(protocol)["geometry_hash"]


def test_receipt_writer_rejects_protocol_changed_after_loading(tmp_path: Path) -> None:
    from ops.evidence.utfpr.locked_test.contracts import (
        LockedTestReadinessProtocol,
        write_locked_test_readiness_receipt,
    )

    protocol_path = _write_contract(tmp_path, _readiness_contract())
    protocol = LockedTestReadinessProtocol.from_yaml(protocol_path)
    protocol_path.write_bytes(protocol_path.read_bytes() + b"\n")
    output = tmp_path / "must-not-exist.yaml"

    with pytest.raises(ValueError, match="source changed after loading"):
        write_locked_test_readiness_receipt(
            protocol,
            repository_state={
                "git_dirty": False,
                "git_commit": "f" * 40,
                "dependency_lock_hash": "1" * 64,
                "model_weights_hash": "2" * 64,
            },
            geometry_bindings={
                set_id: dict(partitions)
                for set_id, partitions in protocol.geometry_bindings.items()
            },
            output_path=output,
        )
    assert not output.exists()


def test_preaccess_readiness_accepts_only_public_frozen_state(tmp_path: Path) -> None:
    from ops.evidence.utfpr.locked_test.contracts import (
        LockedTestReadinessProtocol,
        LockedTestReadinessReceipt,
    )
    from ops.evidence.utfpr.locked_test.readiness import validate_locked_test_readiness

    protocol = LockedTestReadinessProtocol.from_yaml(
        _write_contract(tmp_path, _readiness_contract())
    )
    receipt_path = _write_receipt(tmp_path, _freeze_payload(protocol))
    receipt = LockedTestReadinessReceipt.from_yaml(receipt_path)

    assert (
        validate_locked_test_readiness(
            protocol,
            receipt,
            _readiness_state(receipt.pre_access_freeze),
        )
        == []
    )


def test_preaccess_readiness_rechecks_protocol_and_receipt_sources(tmp_path: Path) -> None:
    from ops.evidence.utfpr.locked_test.contracts import (
        LockedTestReadinessProtocol,
        LockedTestReadinessReceipt,
    )
    from ops.evidence.utfpr.locked_test.readiness import validate_locked_test_readiness

    protocol_path = _write_contract(tmp_path, _readiness_contract())
    protocol = LockedTestReadinessProtocol.from_yaml(protocol_path)
    receipt_path = _write_receipt(tmp_path, _freeze_payload(protocol))
    receipt = LockedTestReadinessReceipt.from_yaml(receipt_path)
    protocol_path.write_bytes(protocol_path.read_bytes() + b"\n")
    receipt_path.write_bytes(receipt_path.read_bytes() + b"\n")

    errors = validate_locked_test_readiness(
        protocol,
        receipt,
        _readiness_state(receipt.pre_access_freeze),
    )

    assert "locked-test readiness protocol source changed after loading" in errors
    assert "locked-test readiness receipt source changed after loading" in errors


def test_legacy_dataset_runner_rejects_interval_v2_before_test_config_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol_path = _write_contract(tmp_path, _readiness_contract())
    source_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()

    def forbidden_test_config(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("test config must remain unopened")

    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        forbidden_test_config,
    )

    with pytest.raises(ValueError, match="dedicated locked interval runner"):
        run_dataset_benchmark.run_dataset_benchmark(
            [
                "--config",
                str(tmp_path / "forbidden-test-config.yaml"),
                "--bundle-root",
                str(tmp_path / "forbidden-bundles"),
                "--split",
                "test",
                "--model",
                str(tmp_path / "model.pt"),
                "--output-root",
                str(tmp_path / "outputs"),
                "--formal-protocol",
                str(tmp_path / "formal.yaml"),
                "--frozen-run-index",
                str(tmp_path / "historical-index.yaml"),
                "--locked-test-protocol",
                str(protocol_path),
                "--locked-test-protocol-source-hash",
                source_hash,
                "--algorithm-freeze-receipt",
                str(tmp_path / "legacy-receipt.yaml"),
                "--algorithm-freeze-receipt-source-hash",
                "f" * 64,
            ]
        )


def test_interval_evidence_verifier_rehashes_completed_result(tmp_path: Path) -> None:
    from ops.evidence.utfpr.locked_test.contracts import LockedTestReadinessProtocol
    from ops.evidence.utfpr.locked_test.readiness import (
        verify_interval_validation_evidence,
    )

    result_dir, marker_path, evidence = _write_interval_result(tmp_path)
    contract = _readiness_contract()
    contract["evaluation"].update(evidence)
    protocol = LockedTestReadinessProtocol.from_yaml(_write_contract(tmp_path, contract))

    verified = verify_interval_validation_evidence(protocol, result_dir, marker_path)

    assert verified.manifest_sha256 == evidence["set03_validation_manifest_sha256"]
    assert verified.result_contract_hash == evidence["set03_result_contract_hash"]
    assert verified.interval_calibration_sha256 == evidence["interval_calibration_sha256"]
    assert verified.interval_calibration_input_hash == evidence["interval_calibration_input_hash"]
    assert verified.sample_count == 239


def test_interval_evidence_hash_and_semantics_use_same_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import readiness as readiness_module
    from ops.evidence.utfpr.locked_test.contracts import LockedTestReadinessProtocol

    result_dir, marker_path, evidence = _write_interval_result(
        tmp_path,
        comparison_advanced=False,
    )
    contract = _readiness_contract()
    contract["evaluation"].update(evidence)
    protocol = LockedTestReadinessProtocol.from_yaml(_write_contract(tmp_path, contract))
    comparison_path = result_dir / "comparison.json"
    replacement = tmp_path / "replacement-comparison.json"
    replacement.write_text('{"advanced": true}\n', encoding="utf-8")
    original_file_sha256 = readiness_module._file_sha256

    def replace_after_hash(path: Path) -> str:
        digest = original_file_sha256(path)
        if Path(path) == comparison_path:
            replacement.replace(comparison_path)
        return digest

    monkeypatch.setattr(readiness_module, "_file_sha256", replace_after_hash)

    with pytest.raises(ValueError, match="interval candidate was not advanced"):
        readiness_module.verify_interval_validation_evidence(
            protocol,
            result_dir,
            marker_path,
        )


def test_geometry_metadata_gate_requests_only_official_geometry_assets() -> None:
    from ops.evidence.fetch_drive_asset import DriveAsset, load_manifest
    from ops.evidence.utfpr.locked_test.readiness import verify_locked_geometry_metadata

    repo_root = Path(__file__).resolve().parents[6]
    manifest_path = repo_root / "data/tests/utfpr_public_assets.yaml"
    manifest = load_manifest(manifest_path)
    calls: list[tuple[str, str]] = []

    def verify_metadata(
        *,
        config_path: Path,
        dataset_id: str,
        asset_id: str,
    ) -> DriveAsset:
        assert config_path == manifest_path
        calls.append((dataset_id, asset_id))
        return manifest.asset(dataset_id, asset_id)

    bindings = verify_locked_geometry_metadata(
        manifest_path,
        metadata_verifier=verify_metadata,
    )

    assert calls == [
        ("utfpr_official_set02a_geometry", "Set02a_lanes.xml"),
        ("utfpr_official_set02a_geometry", "Set02a_matrix.txt"),
        ("utfpr_official_set02b_geometry", "Set02b_lanes.xml"),
        ("utfpr_official_set02b_geometry", "Set02b_matrix.txt"),
        ("utfpr_official_set04_geometry", "Set04_lanes.xml"),
        ("utfpr_official_set04_geometry", "Set04_matrix.txt"),
        ("utfpr_official_set05_geometry", "Set05_lanes.xml"),
        ("utfpr_official_set05_geometry", "Set05_matrix.txt"),
    ]
    assert tuple(bindings) == ("Set02", "Set04", "Set05")
    assert tuple(bindings["Set02"]) == ("Set02a", "Set02b")
    assert all(len(digest) == 64 for rows in bindings.values() for digest in rows.values())


def test_readiness_orchestrator_completes_without_test_config_or_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.fetch_drive_asset import DriveAsset, load_manifest
    from ops.evidence.utfpr.locked_test import readiness as readiness_module
    from ops.evidence.utfpr.locked_test.contracts import LockedTestReadinessProtocol
    from ops.evidence.utfpr.locked_test.readiness import (
        evaluate_locked_test_readiness,
        verify_locked_geometry_metadata,
    )

    repo_root = Path(__file__).resolve().parents[6]
    geometry_manifest = repo_root / "data/tests/utfpr_public_assets.yaml"
    manifest = load_manifest(geometry_manifest)

    def verify_metadata(
        *,
        config_path: Path,
        dataset_id: str,
        asset_id: str,
    ) -> DriveAsset:
        assert config_path == geometry_manifest
        return manifest.asset(dataset_id, asset_id)

    geometry_bindings = verify_locked_geometry_metadata(
        geometry_manifest,
        metadata_verifier=verify_metadata,
    )
    candidate_config = _write_text(tmp_path / "candidate.yaml", "candidate: frozen\n")
    result_dir, marker_path, evidence = _write_interval_result(
        tmp_path,
        candidate_config_hash=_file_hash(candidate_config),
    )
    association_rules = _write_text(tmp_path / "association.yaml", "rules: frozen\n")
    statistical_protocol = _write_text(tmp_path / "statistics.yaml", "metrics: frozen\n")
    contract = _readiness_contract()
    contract["evaluation"].update(evidence)
    contract["evaluation"]["candidate_config_sha256"] = _file_hash(candidate_config)
    contract["association_rules_sha256"] = _file_hash(association_rules)
    contract["statistical_protocol_sha256"] = _file_hash(statistical_protocol)
    contract["geometry"] = {
        "manifest_sha256": _file_hash(geometry_manifest),
        "bindings": geometry_bindings,
    }
    protocol_path = _write_contract(tmp_path, contract)
    protocol = LockedTestReadinessProtocol.from_yaml(protocol_path)
    receipt_path = _write_receipt(tmp_path, _freeze_payload(protocol))

    arguments = dict(
        protocol_path=protocol_path,
        protocol_source_hash=_file_hash(protocol_path),
        receipt_path=receipt_path,
        receipt_source_hash=_file_hash(receipt_path),
        candidate_config_path=candidate_config,
        result_dir=result_dir,
        marker_path=marker_path,
        association_rules_path=association_rules,
        statistical_protocol_path=statistical_protocol,
        geometry_manifest_path=geometry_manifest,
        repository_state={
            "git_dirty": False,
            "git_commit": protocol and "f" * 40,
            "dependency_lock_hash": "1" * 64,
            "model_weights_hash": "2" * 64,
        },
        metadata_verifier=verify_metadata,
    )
    report = evaluate_locked_test_readiness(**arguments)

    assert report["ready_for_first_access"] is True
    assert report["test_data_accessed"] is False
    assert report["primary_method"] == "interval_ols"
    assert report["comparators"] == ["baseline_regression"]
    assert report["geometry_hash"] == _freeze_payload(protocol)["geometry_hash"]

    original_validate = readiness_module.validate_locked_test_readiness

    def mutate_after_validation(*args: object, **kwargs: object) -> list[str]:
        errors = original_validate(*args, **kwargs)
        receipt_path.write_bytes(receipt_path.read_bytes() + b"\n")
        return errors

    monkeypatch.setattr(
        readiness_module,
        "validate_locked_test_readiness",
        mutate_after_validation,
    )
    with pytest.raises(ValueError, match="receipt source changed during readiness"):
        evaluate_locked_test_readiness(**arguments)


def test_readiness_cli_writes_report_without_bundle_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import __main__ as readiness_cli

    paths = {
        name: _write_text(tmp_path / name, "fixture\n")
        for name in (
            "protocol.yaml",
            "receipt.yaml",
            "candidate.yaml",
            "marker.json",
            "association.yaml",
            "statistics.yaml",
            "geometry.yaml",
            "model.pt",
        )
    }
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    output = tmp_path / "readiness.json"
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        readiness_cli,
        "repository_provenance",
        lambda *_args, **_kwargs: {
            "git_dirty": False,
            "git_commit": "f" * 40,
            "dependency_lock_hash": "1" * 64,
            "model_weights_hash": "2" * 64,
        },
    )

    def evaluate(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"ready_for_first_access": True, "test_data_accessed": False}

    monkeypatch.setattr(readiness_cli, "evaluate_locked_test_readiness", evaluate)

    result = readiness_cli.main(
        [
            "--protocol",
            str(paths["protocol.yaml"]),
            "--protocol-source-hash",
            "a" * 64,
            "--receipt",
            str(paths["receipt.yaml"]),
            "--receipt-source-hash",
            "b" * 64,
            "--candidate-config",
            str(paths["candidate.yaml"]),
            "--result-dir",
            str(result_dir),
            "--attempt-marker",
            str(paths["marker.json"]),
            "--association-rules",
            str(paths["association.yaml"]),
            "--statistical-protocol",
            str(paths["statistics.yaml"]),
            "--geometry-manifest",
            str(paths["geometry.yaml"]),
            "--model",
            str(paths["model.pt"]),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(output),
        ]
    )

    assert result == output
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "ready_for_first_access": True,
        "test_data_accessed": False,
    }
    assert "bundle_root" not in captured
    assert "test_config" not in captured


def test_readiness_cli_rechecks_repository_before_report_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import __main__ as readiness_cli

    paths = {
        name: _write_text(tmp_path / name, "fixture\n")
        for name in (
            "protocol.yaml",
            "receipt.yaml",
            "candidate.yaml",
            "marker.json",
            "association.yaml",
            "statistics.yaml",
            "geometry.yaml",
            "model.pt",
        )
    }
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    output = tmp_path / "must-not-exist.json"
    states = iter(
        [
            {
                "git_dirty": False,
                "git_commit": "f" * 40,
                "dependency_lock_hash": "1" * 64,
                "model_weights_hash": "2" * 64,
            },
            {
                "git_dirty": True,
                "git_commit": "f" * 40,
                "dependency_lock_hash": "1" * 64,
                "model_weights_hash": "2" * 64,
            },
        ]
    )
    monkeypatch.setattr(
        readiness_cli,
        "repository_provenance",
        lambda *_args, **_kwargs: next(states),
    )
    monkeypatch.setattr(
        readiness_cli,
        "evaluate_locked_test_readiness",
        lambda **_kwargs: {"ready_for_first_access": True},
    )

    with pytest.raises(ValueError, match="repository changed during readiness"):
        readiness_cli.main(
            [
                "--protocol",
                str(paths["protocol.yaml"]),
                "--protocol-source-hash",
                "a" * 64,
                "--receipt",
                str(paths["receipt.yaml"]),
                "--receipt-source-hash",
                "b" * 64,
                "--candidate-config",
                str(paths["candidate.yaml"]),
                "--result-dir",
                str(result_dir),
                "--attempt-marker",
                str(paths["marker.json"]),
                "--association-rules",
                str(paths["association.yaml"]),
                "--statistical-protocol",
                str(paths["statistics.yaml"]),
                "--geometry-manifest",
                str(paths["geometry.yaml"]),
                "--model",
                str(paths["model.pt"]),
                "--repo-root",
                str(tmp_path),
                "--output",
                str(output),
            ]
        )
    assert not output.exists()


def test_freeze_cli_creates_external_receipt_without_test_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import freeze as freeze_cli
    from ops.evidence.utfpr.locked_test.contracts import (
        LockedTestReadinessProtocol,
        LockedTestReadinessReceipt,
    )

    model = _write_text(tmp_path / "model.pt", "model\n")
    geometry_manifest = _write_text(tmp_path / "geometry.yaml", "geometry\n")
    contract = _readiness_contract()
    contract["geometry"]["manifest_sha256"] = _file_hash(geometry_manifest)
    protocol_path = _write_contract(tmp_path, contract)
    protocol = LockedTestReadinessProtocol.from_yaml(protocol_path)
    output = tmp_path / "freeze.yaml"
    monkeypatch.setattr(
        freeze_cli,
        "repository_provenance",
        lambda *_args, **_kwargs: {
            "git_dirty": False,
            "git_commit": "f" * 40,
            "dependency_lock_hash": "1" * 64,
            "model_weights_hash": "2" * 64,
        },
    )
    monkeypatch.setattr(
        freeze_cli,
        "verify_locked_geometry_metadata",
        lambda _path: {
            set_id: dict(partitions) for set_id, partitions in protocol.geometry_bindings.items()
        },
    )

    result = freeze_cli.main(
        [
            "--protocol",
            str(protocol_path),
            "--protocol-source-hash",
            _file_hash(protocol_path),
            "--geometry-manifest",
            str(geometry_manifest),
            "--model",
            str(model),
            "--repo-root",
            str(tmp_path),
            "--output",
            str(output),
        ]
    )

    assert result == output
    assert LockedTestReadinessReceipt.from_yaml(output).pre_access_freeze.git_commit == ("f" * 40)


def test_freeze_cli_rechecks_geometry_manifest_before_receipt_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import freeze as freeze_cli
    from ops.evidence.utfpr.locked_test.contracts import LockedTestReadinessProtocol

    model = _write_text(tmp_path / "model.pt", "model\n")
    geometry_manifest = _write_text(tmp_path / "geometry.yaml", "geometry\n")
    contract = _readiness_contract()
    contract["geometry"]["manifest_sha256"] = _file_hash(geometry_manifest)
    protocol_path = _write_contract(tmp_path, contract)
    protocol = LockedTestReadinessProtocol.from_yaml(protocol_path)
    output = tmp_path / "must-not-exist.yaml"
    monkeypatch.setattr(
        freeze_cli,
        "repository_provenance",
        lambda *_args, **_kwargs: {
            "git_dirty": False,
            "git_commit": "f" * 40,
            "dependency_lock_hash": "1" * 64,
            "model_weights_hash": "2" * 64,
        },
    )

    def mutate_manifest(_path: Path) -> dict[str, dict[str, str]]:
        geometry_manifest.write_text("changed\n", encoding="utf-8")
        return {
            set_id: dict(partitions) for set_id, partitions in protocol.geometry_bindings.items()
        }

    monkeypatch.setattr(
        freeze_cli,
        "verify_locked_geometry_metadata",
        mutate_manifest,
    )

    with pytest.raises(ValueError, match="changed during freeze"):
        freeze_cli.main(
            [
                "--protocol",
                str(protocol_path),
                "--protocol-source-hash",
                _file_hash(protocol_path),
                "--geometry-manifest",
                str(geometry_manifest),
                "--model",
                str(model),
                "--repo-root",
                str(tmp_path),
                "--output",
                str(output),
            ]
        )
    assert not output.exists()


@pytest.mark.parametrize(
    ("drift", "value"),
    [
        ("geometry", None),
        ("git_dirty", True),
        ("git_commit", "e" * 40),
        ("dependency_lock_hash", "3" * 64),
        ("model_weights_hash", "4" * 64),
    ],
)
def test_freeze_cli_rejects_terminal_geometry_or_repository_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
    value: object,
) -> None:
    from ops.evidence.utfpr.locked_test import freeze as freeze_cli
    from ops.evidence.utfpr.locked_test.contracts import LockedTestReadinessProtocol

    model = _write_text(tmp_path / "model.pt", "model\n")
    geometry_manifest = _write_text(tmp_path / "geometry.yaml", "geometry\n")
    contract = _readiness_contract()
    contract["geometry"]["manifest_sha256"] = _file_hash(geometry_manifest)
    protocol_path = _write_contract(tmp_path, contract)
    protocol = LockedTestReadinessProtocol.from_yaml(protocol_path)
    output = tmp_path / "must-not-exist.yaml"
    repository_state = {
        "git_dirty": False,
        "git_commit": "f" * 40,
        "dependency_lock_hash": "1" * 64,
        "model_weights_hash": "2" * 64,
    }
    calls = 0

    def provenance(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal calls
        calls += 1
        if calls == 1:
            if drift == "geometry":
                replacement = _write_text(tmp_path / "geometry-replacement.yaml", "changed\n")
                replacement.replace(geometry_manifest)
            return dict(repository_state)
        terminal_state = dict(repository_state)
        if drift != "geometry":
            terminal_state[drift] = value
        return terminal_state

    monkeypatch.setattr(freeze_cli, "repository_provenance", provenance)
    monkeypatch.setattr(
        freeze_cli,
        "verify_locked_geometry_metadata",
        lambda _path: {
            set_id: dict(partitions) for set_id, partitions in protocol.geometry_bindings.items()
        },
    )

    with pytest.raises(ValueError, match="changed during freeze"):
        freeze_cli.main(
            [
                "--protocol",
                str(protocol_path),
                "--protocol-source-hash",
                _file_hash(protocol_path),
                "--geometry-manifest",
                str(geometry_manifest),
                "--model",
                str(model),
                "--repo-root",
                str(tmp_path),
                "--output",
                str(output),
            ]
        )
    assert not output.exists()


def _write_contract(tmp_path: Path, contract: dict[str, object]) -> Path:
    path = tmp_path / "utfpr_locked_interval_v2.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "locked_test_readiness": contract,
                "contract_sha256": canonical_hash(contract),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _write_receipt(tmp_path: Path, freeze: dict[str, str]) -> Path:
    path = tmp_path / "pre_access_freeze.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "pre_access_freeze": freeze,
                "pre_access_freeze_sha256": canonical_hash(freeze),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _readiness_contract() -> dict[str, object]:
    return {
        "schema_version": 2,
        "protocol_id": "utfpr_locked_interval_v2",
        "dataset_id": "utfpr",
        "access_state": "pre_access_ready",
        "evaluation": {
            "primary_method": "interval_ols",
            "comparators": ["baseline_regression"],
            "selection": {
                "classification": "post_hoc",
                "nomination_split": "Set01",
                "promotion_split": "Set03",
                "validation_claim": "controlled_validation_not_independent",
            },
            "candidate_config_sha256": "1" * 64,
            "set01_calibration_artifact_hash": "2" * 64,
            "set03_validation_manifest_sha256": "3" * 64,
            "set03_result_contract_hash": "4" * 64,
            "interval_calibration_sha256": "5" * 64,
            "interval_calibration_input_hash": "6" * 64,
            "interval_calibration_sample_count": 239,
            "interval_calibration_disclosure": (
                "same_split_diagnostic_for_locked_test_application"
            ),
            "historical_baseline_manifest_sha256": "7" * 64,
        },
        "association_rules_sha256": "8" * 64,
        "statistical_protocol_sha256": "9" * 64,
        "geometry": {
            "manifest_sha256": "a" * 64,
            "bindings": {
                "Set02": {"Set02a": "b" * 64, "Set02b": "c" * 64},
                "Set04": {"Set04": "d" * 64},
                "Set05": {"Set05": "e" * 64},
            },
        },
        "acceptance": {
            "minimum_matched_per_set": 50,
            "minimum_total_matched": 300,
        },
    }


def _freeze_payload(protocol: object) -> dict[str, str]:
    return {
        "protocol_contract_sha256": protocol.contract_sha256,
        "evaluation_plan_hash": protocol.evaluation_plan_hash,
        "association_rules_sha256": protocol.association_rules_sha256,
        "statistical_protocol_sha256": protocol.statistical_protocol_sha256,
        "git_commit": "f" * 40,
        "dependency_lock_hash": "1" * 64,
        "model_weights_hash": "2" * 64,
        "geometry_hash": canonical_hash(
            {set_id: dict(partitions) for set_id, partitions in protocol.geometry_bindings.items()}
        ),
    }


def _readiness_state(freeze: object) -> dict[str, object]:
    return {
        "git_dirty": False,
        "test_data_accessed": False,
        "remote_geometry_verified": True,
        "git_commit": freeze.git_commit,
        "dependency_lock_hash": freeze.dependency_lock_hash,
        "model_weights_hash": freeze.model_weights_hash,
        "geometry_hash": freeze.geometry_hash,
    }


def _write_interval_result(
    tmp_path: Path,
    *,
    candidate_config_hash: str = "1" * 64,
    comparison_advanced: bool = True,
) -> tuple[Path, Path, dict[str, object]]:
    result_dir = tmp_path / "interval-result"
    result_dir.mkdir()
    calibration_input_hash = "6" * 64
    structure_queue = {
        "eligible_truth_count": 409,
        "frozen_associated_count": 256,
        "structure_eligible_count": 239,
        "measurement_ids_hash": "0" * 64,
    }
    payloads: dict[str, object] = {
        "block_metrics.json": {"blocks": []},
        "comparison.json": {"advanced": comparison_advanced},
        "interval_calibration.json": {
            "profile": "interval_ols",
            "calibration_input_hash": calibration_input_hash,
            "sample_count": 239,
            "same_split_calibration": True,
            "diagnostic_only": True,
            "for_locked_test_application": True,
        },
        "match_results.jsonl": {},
        "metrics.json": {"common_cohort_count": 239},
        "predictions.jsonl": {},
        "stratified_metrics.json": {"groups": []},
        "structure_queue.json": structure_queue,
    }
    for name, payload in payloads.items():
        (result_dir / name).write_text(
            json.dumps(payload, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    output_hashes = {
        name: hashlib.sha256((result_dir / name).read_bytes()).hexdigest()
        for name in sorted(payloads)
    }
    structure_queue_hash = canonical_hash(structure_queue)
    result_contract_hash = canonical_hash(
        {
            "run_id": "fixture-interval-run",
            "candidate_config_sha256": candidate_config_hash,
            "measurement_ids_hash": structure_queue["measurement_ids_hash"],
            "structure_queue_hash": structure_queue_hash,
            "output_file_hashes": output_hashes,
        }
    )
    manifest = {
        "run_id": "fixture-interval-run",
        "candidate_config_sha256": candidate_config_hash,
        "structure_queue_hash": structure_queue_hash,
        "output_file_hashes": output_hashes,
        "result_contract_hash": result_contract_hash,
    }
    manifest_path = result_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    marker_path = tmp_path / "interval-result.attempt.json"
    marker_path.write_text(
        json.dumps(
            {
                "run_id": "fixture-interval-run",
                "candidate_config_hash": candidate_config_hash,
                "status": "completed",
                "manifest_sha256": manifest_sha256,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return (
        result_dir,
        marker_path,
        {
            "candidate_config_sha256": candidate_config_hash,
            "set03_validation_manifest_sha256": manifest_sha256,
            "set03_result_contract_hash": result_contract_hash,
            "interval_calibration_sha256": output_hashes["interval_calibration.json"],
            "interval_calibration_input_hash": calibration_input_hash,
        },
    )


def _write_text(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
