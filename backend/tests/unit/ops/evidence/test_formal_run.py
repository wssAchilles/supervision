from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from domain.speed.evidence import AssociationStatus, GroundTruthAssociation, SpeedGroundTruthEvent
from ops.evidence import core as core_module
from ops.evidence import formal as formal_module
from ops.evidence import run_speed_benchmark
from ops.evidence import verify_run as verify_run_command
from ops.evidence.core import (
    EvidenceAcceptancePolicy,
    association_artifact_hash,
    canonical_hash,
    ground_truth_association_completion_path,
    ground_truth_association_manifest_path,
    repository_provenance,
    sha256_file,
    verify_run,
    write_ground_truth_associations_csv,
    write_truth_events_csv,
)
from ops.evidence.formal import (
    FormalRunProtocol,
    finalize_evidence_run,
    validate_formal_observation_cache_manifest,
    validate_formal_provenance,
)

_ASSOCIATION_HASH = hashlib.sha256(b"association").hexdigest()
_CACHE_HASH = "b" * 64
_CONFIGURATION_HASH = "c" * 64
_LOCK_HASH = "d" * 64
_MODEL_HASH = "e" * 64
_STATISTICS_HASH = hashlib.sha256(b"statistics").hexdigest()
_TRUTH_HASH = "1" * 64
_ADMISSION_HASH = "a" * 64
_SCHEMA_VERSION = 1
_FORMAL_CACHE_FIELDS: dict[str, object] = {
    "model_hash": _MODEL_HASH,
    "detector_config": {"model_name": "yolo11n.pt"},
    "pilot_only": False,
    "metric_speed_admitted": True,
    "calibration_trusted": True,
    "calibration_mode": "metric_homography",
    "calibration_source": "video_manual_preset",
}


def _policy() -> EvidenceAcceptancePolicy:
    return EvidenceAcceptancePolicy(
        policy_id="utfpr_locked_test_v1",
        minimum_matches=300,
        minimum_matches_per_group={"eligible_group": 50},
        required_group_values={"eligible_group": ("Set02", "Set04", "Set05")},
        expected_eligible_truth_by_group={"Set02": 192, "Set04": 313, "Set05": 734},
    )


def _protocol(**changes: object) -> FormalRunProtocol:
    values: dict[str, object] = {
        "schema_version": _SCHEMA_VERSION,
        "protocol_id": "utfpr_test_v1",
        "dataset_split": "test",
        "configuration_hash": _CONFIGURATION_HASH,
        "association_hash": _ASSOCIATION_HASH,
        "statistical_protocol_hash": _STATISTICS_HASH,
        "parameters_frozen": True,
        "test_access_authorized": True,
        "acceptance_policy": _policy(),
    }
    values.update(changes)
    return FormalRunProtocol(**values)


def _provenance(**changes: object) -> dict[str, object]:
    values: dict[str, object] = {
        "git_commit": "abc123",
        "git_dirty": False,
        "dependency_lock_hash": _LOCK_HASH,
        "model_name": "yolo11n.pt",
        "model_weights_hash": _MODEL_HASH,
        "dataset_file_hashes": {"truth.csv": _TRUTH_HASH},
        "dataset_split": "test",
        "configuration_hash": _CONFIGURATION_HASH,
        "random_seed": 0,
        "observation_cache_hash": _CACHE_HASH,
        "command": "python -m ops.evidence.run_speed_benchmark --formal",
        "formal": True,
        "formal_protocol_id": "utfpr_test_v1",
        "formal_protocol_hash": "0" * 64,
        "association_hash": _ASSOCIATION_HASH,
        "statistical_protocol_hash": _STATISTICS_HASH,
        "parameters_frozen": True,
        "test_access_authorized": True,
        "acceptance_policy_hash": canonical_hash(_policy().to_manifest()),
    }
    values.update(changes)
    return values


def test_formal_protocol_loads_yaml_and_anchors_acceptance_policy(tmp_path: Path) -> None:
    path = tmp_path / "protocol.yaml"
    path.write_text(
        f"""
schema_version: {_SCHEMA_VERSION}
protocol_id: utfpr_test_v1
dataset_split: test
configuration_hash: {_CONFIGURATION_HASH}
association_hash: {_ASSOCIATION_HASH}
statistical_protocol_hash: {_STATISTICS_HASH}
parameters_frozen: true
test_access_authorized: true
acceptance_policy:
  policy_id: utfpr_locked_test_v1
  minimum_matches: 300
  minimum_groups: {{}}
  minimum_matches_per_group:
    eligible_group: 50
  required_group_values:
    eligible_group: [Set02, Set04, Set05]
  expected_eligible_truth_by_group:
    Set02: 192
    Set04: 313
    Set05: 734
  require_clean: true
  reject_proxy_ground_truth: true
""".strip(),
        encoding="utf-8",
    )

    protocol = FormalRunProtocol.from_yaml(path)
    fields = protocol.provenance_fields(path)

    assert protocol == _protocol()
    assert fields["formal"] is True
    assert fields["dataset_split"] == "test"
    assert fields["formal_protocol_hash"]
    assert protocol.source_hash == fields["formal_protocol_hash"]
    assert fields["acceptance_policy_hash"]


def test_formal_protocol_reads_and_hashes_the_same_bytes_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    protocol_path = paths["protocol_path"]
    expected_bytes = protocol_path.read_bytes()
    original_read_bytes = Path.read_bytes
    calls: Counter[str] = Counter()

    def read_bytes(path: Path) -> bytes:
        if path == protocol_path:
            calls["read_bytes"] += 1
        return original_read_bytes(path)

    def unexpected_sha256_file(path: Path) -> str:
        calls["sha256_file"] += 1
        raise AssertionError(f"unexpected sha256_file call: {path}")

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(formal_module, "sha256_file", unexpected_sha256_file)

    protocol = FormalRunProtocol.from_yaml(protocol_path)

    assert calls == Counter({"read_bytes": 1})
    assert protocol.source_hash == hashlib.sha256(expected_bytes).hexdigest()


def test_formal_protocol_rejects_unsupported_schema_and_unknown_fields(tmp_path: Path) -> None:
    paths = _formal_cli_fixture(tmp_path)
    protocol_path = paths["protocol_path"]
    source = protocol_path.read_text(encoding="utf-8")

    protocol_path.write_text(
        source.replace("schema_version: 1", "schema_version: 3"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported formal protocol schema_version: 3"):
        FormalRunProtocol.from_yaml(protocol_path)

    protocol_path.write_text(
        source.replace("schema_version: 1", "schema_version: 1.0"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported formal protocol schema_version: 1.0"):
        FormalRunProtocol.from_yaml(protocol_path)

    protocol_path.write_text(source + "\nunexpected: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="formal protocol has unexpected fields: unexpected"):
        FormalRunProtocol.from_yaml(protocol_path)


def test_formal_protocol_v2_requires_metric_admission_contract_hash() -> None:
    protocol = _protocol(
        schema_version=2,
        metric_admission_contract_hash=_ADMISSION_HASH,
    )

    assert protocol.metric_admission_contract_hash == _ADMISSION_HASH
    with pytest.raises(ValueError, match="metric_admission_contract_hash"):
        _protocol(schema_version=2)
    with pytest.raises(ValueError, match="schema_version 1"):
        _protocol(metric_admission_contract_hash=_ADMISSION_HASH)


def test_formal_provenance_rejects_metric_admission_contract_mismatch() -> None:
    protocol = _protocol(
        schema_version=2,
        metric_admission_contract_hash=_ADMISSION_HASH,
    )

    assert validate_formal_provenance(
        _provenance(metric_admission_contract_hash=_ADMISSION_HASH),
        protocol,
    ) == []
    errors = validate_formal_provenance(
        _provenance(metric_admission_contract_hash="f" * 64),
        protocol,
    )

    assert "formal metric admission contract differs from frozen protocol" in errors


def test_formal_cache_requires_matching_admission_contract_for_admitted_source() -> None:
    manifest = {
        **_FORMAL_CACHE_FIELDS,
        "calibration_source": "utfpr_official_ipm_60px_per_m_lane_speed_admitted_v1",
        "metric_admission_contract_hash": _ADMISSION_HASH,
    }

    assert validate_formal_observation_cache_manifest(
        manifest,
        expected_metric_admission_contract_hash=_ADMISSION_HASH,
    ) == []
    assert "formal observation cache requires metric admission contract" in (
        validate_formal_observation_cache_manifest(manifest)
    )
    assert "formal observation cache metric admission contract mismatch" in (
        validate_formal_observation_cache_manifest(
            manifest,
            expected_metric_admission_contract_hash="f" * 64,
        )
    )


def test_repository_provenance_records_model_name(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[5]
    model = tmp_path / "yolo11n.pt"
    dataset = tmp_path / "truth.csv"
    model.write_bytes(b"model")
    dataset.write_text("truth", encoding="utf-8")

    provenance = repository_provenance(
        repo_root,
        config={"profile": "full"},
        dataset_paths=[dataset],
        model_path=model,
        observation_cache_hash=_CACHE_HASH,
    )

    assert provenance["model_name"] == "yolo11n.pt"


def test_formal_provenance_rejects_dirty_empty_or_unfrozen_inputs() -> None:
    assert validate_formal_provenance(_provenance(), _protocol()) == []

    errors = validate_formal_provenance(
        _provenance(
            git_dirty=True,
            dependency_lock_hash=None,
            model_weights_hash=None,
            dataset_file_hashes={},
            observation_cache_hash=None,
            parameters_frozen=False,
            test_access_authorized=False,
        ),
        _protocol(),
    )

    assert "formal run requires git_dirty=false" in errors
    assert "formal run requires dependency_lock_hash" in errors
    assert "formal run requires model_weights_hash" in errors
    assert "formal run requires non-empty dataset_file_hashes" in errors
    assert "formal run requires observation_cache_hash" in errors
    assert "formal run requires frozen parameters" in errors
    assert "formal test split is not authorized" in errors


def test_formal_provenance_rejects_protocol_mismatches() -> None:
    protocol = _protocol(source_hash="5" * 64)
    errors = validate_formal_provenance(
        _provenance(
            formal=False,
            formal_protocol_id="changed",
            formal_protocol_hash="6" * 64,
            dataset_split="validation",
            configuration_hash="2" * 64,
            association_hash="3" * 64,
            statistical_protocol_hash="4" * 64,
        ),
        protocol,
    )

    assert "formal run requires formal=true" in errors
    assert "formal protocol_id differs from frozen protocol" in errors
    assert "formal protocol_hash differs from frozen protocol" in errors
    assert "formal dataset_split differs from frozen protocol" in errors
    assert "formal configuration_hash differs from frozen protocol" in errors
    assert "formal association_hash differs from frozen protocol" in errors
    assert "formal statistical_protocol_hash differs from frozen protocol" in errors


def test_formal_test_split_requires_frozen_association_and_statistics_hashes() -> None:
    protocol = _protocol(association_hash=None, statistical_protocol_hash=None)
    errors = validate_formal_provenance(
        _provenance(association_hash=None, statistical_protocol_hash=None),
        protocol,
    )

    assert "formal test split requires association_hash" in errors
    assert "formal test split requires statistical_protocol_hash" in errors


def test_finalize_evidence_run_hashes_nested_exports_and_detects_changes(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "tables").mkdir(parents=True)
    (run_dir / "figures").mkdir()
    (run_dir / "metrics.json").write_text('{"matched_count": 0}', encoding="utf-8")
    (run_dir / "truth_events.csv").write_text(
        "clip,camera_id,measurement_id,measurement_line,timestamp_s,frame_index,"
        "lane_id,class_name,gt_speed_kmh,source,eligible_group\n",
        encoding="utf-8",
    )
    (run_dir / "match_results.csv").write_text(
        "status,clip,camera_id,measurement_id,measurement_line,truth_crossing_time_s,"
        "truth_frame_index,lane_id,class_name,gt_speed_kmh,eligible_group\n",
        encoding="utf-8",
    )
    (run_dir / "tables" / "result.tex").write_text("1.000", encoding="utf-8")
    (run_dir / "figures" / "result.png").write_bytes(b"png")
    (run_dir / "manifest.json").write_text(
        json.dumps({"run_id": "run", "formal": True, "git_dirty": False}),
        encoding="utf-8",
    )

    manifest = finalize_evidence_run(run_dir)

    assert manifest["formal_finalized"] is True
    assert manifest["formal_status"] == "verified"
    assert set(manifest["output_file_hashes"]) == {
        "figures/result.png",
        "match_results.csv",
        "metrics.json",
        "tables/result.tex",
        "truth_events.csv",
    }
    assert "manifest.json" not in manifest["output_file_hashes"]
    assert verify_run(run_dir) == []

    late_output = run_dir / "nested" / "late.txt"
    late_output.parent.mkdir()
    late_output.write_text("late", encoding="utf-8")

    assert verify_run(run_dir) == ["unexpected output: nested/late.txt"]

    late_output.unlink()
    late_output.parent.rmdir()
    (run_dir / "tables" / "result.tex").write_text("2.000", encoding="utf-8")

    assert verify_run(run_dir) == ["hash mismatch: tables/result.tex"]


def test_finalize_rejects_symlinked_run_directory(tmp_path: Path) -> None:
    target = tmp_path / "target-run"
    target.mkdir()
    (target / "manifest.json").write_text(
        json.dumps({"formal": True}),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    run_dir.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="formal run directory must not be a symlink"):
        finalize_evidence_run(run_dir)


def test_manifest_symlink_is_rejected_by_finalize_and_verify(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    external = tmp_path / "external-manifest.json"
    original = json.dumps({"formal": True, "output_file_hashes": {}})
    external.write_text(original, encoding="utf-8")
    (run_dir / "manifest.json").symlink_to(external)

    assert verify_run(run_dir) == ["manifest.json must not be a symlink"]
    with pytest.raises(ValueError, match="manifest.json must not be a symlink"):
        finalize_evidence_run(run_dir)
    assert external.read_text(encoding="utf-8") == original


def test_finalize_rejects_temporary_manifest_symlink_without_touching_target(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps({"formal": True}),
        encoding="utf-8",
    )
    external = tmp_path / "external.txt"
    external.write_text("sentinel", encoding="utf-8")
    temporary = run_dir / ".manifest.json.part"
    temporary.symlink_to(external)

    with pytest.raises(ValueError, match="temporary manifest already exists"):
        finalize_evidence_run(run_dir)

    assert temporary.is_symlink()
    assert external.read_text(encoding="utf-8") == "sentinel"


def test_finalize_rejects_stale_temporary_manifest(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps({"formal": True}),
        encoding="utf-8",
    )
    temporary = run_dir / ".manifest.json.part"
    temporary.write_text("stale", encoding="utf-8")

    with pytest.raises(ValueError, match="temporary manifest already exists"):
        finalize_evidence_run(run_dir)

    assert temporary.read_text(encoding="utf-8") == "stale"


def test_formal_benchmark_finalizes_exports_with_frozen_protocol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    captured_config: dict[str, object] = {}

    def provenance(*args: object, **kwargs: object) -> dict[str, object]:
        captured_config.update(kwargs["config"])
        return _provenance(configuration_hash=paths["configuration_hash"])

    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        provenance,
    )

    assert run_speed_benchmark.main(paths["argv"]) is None
    run_dirs = list(paths["output_root"].iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert captured_config == {
        "profile": "full",
        "max_time_diff_s": 0.5,
        "ambiguity_margin_s": 0.05,
        "input_mode": "predictions",
        "clip": None,
        "camera_id": None,
        "line_id": "exit",
        "measurement_line": None,
        "random_seed": 0,
    }
    assert manifest["formal_finalized"] is True
    assert manifest["formal_status"] == "verified"
    assert "tables/speed_results.tex" in manifest["output_file_hashes"]
    assert "figures/speed_error_summary.png" in manifest["output_file_hashes"]
    assert verify_run_command.main(_formal_verify_argv(paths, run_dir)) is None


@pytest.mark.parametrize(
    ("dataset_split", "explicit_require_final", "expected"),
    [
        ("dev", False, (False, False)),
        ("validation", False, (False, False)),
        ("test", False, (True, True)),
        ("external_test", False, (True, True)),
        ("dev", True, (False, True)),
    ],
)
def test_formal_entrypoints_share_final_acceptance_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset_split: str,
    explicit_require_final: bool,
    expected: tuple[bool, bool],
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    protocol_path = paths["protocol_path"]
    protocol_path.write_text(
        protocol_path.read_text(encoding="utf-8").replace(
            "dataset_split: test",
            f"dataset_split: {dataset_split}",
        ),
        encoding="utf-8",
    )
    require_final_values: list[bool] = []

    def capture_verify_run(
        *args: object,
        require_final: bool = False,
        **kwargs: object,
    ) -> list[str]:
        require_final_values.append(require_final)
        return []

    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(configuration_hash=paths["configuration_hash"]),
    )
    monkeypatch.setattr(run_speed_benchmark, "verify_run", capture_verify_run)

    assert run_speed_benchmark.main(paths["argv"]) is None
    run_dirs = list(paths["output_root"].iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    monkeypatch.setattr(verify_run_command, "verify_run", capture_verify_run)
    assert (
        verify_run_command.main(
            _formal_verify_argv(
                paths,
                run_dir,
                require_final=explicit_require_final,
            )
        )
        is None
    )
    assert tuple(require_final_values) == expected


def test_verify_cli_requires_external_anchors_for_formal_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)

    with pytest.raises(
        SystemExit,
        match=(
            "formal run verification requires --formal-protocol, "
            "--association-file and --statistical-protocol"
        ),
    ):
        verify_run_command.main(["--run-dir", str(run_dir)])


def test_verify_cli_passes_explicit_frozen_profile_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    frozen_profile = object()
    frozen_index = SimpleNamespace(
        contract_sha256=_STATISTICS_HASH,
        source_hash="f" * 64,
        profiles={"full": frozen_profile},
    )
    monkeypatch.setattr(
        verify_run_command,
        "FrozenRunIndex",
        SimpleNamespace(from_yaml=lambda _path: frozen_index),
        raising=False,
    )
    captured: dict[str, object] = {}

    def capture_verify_run(_run_dir: Path, **kwargs: object) -> list[str]:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(verify_run_command, "verify_run", capture_verify_run)
    argv = _formal_verify_argv(paths, run_dir)
    statistics_index = argv.index("--statistical-protocol")
    del argv[statistics_index : statistics_index + 2]
    argv.extend(
        [
            "--frozen-run-index",
            str(tmp_path / "frozen.yaml"),
            "--profile",
            "full",
        ]
    )

    assert verify_run_command.main(argv) is None
    expected = captured["expected_interval_calibration"]
    assert expected.profile == "full"
    assert expected.frozen_contract_sha256 == _STATISTICS_HASH
    assert expected.frozen_source_hash == "f" * 64
    assert expected.frozen_profile is frozen_profile


def test_verify_cli_rejects_frozen_index_outside_formal_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    monkeypatch.setattr(
        verify_run_command,
        "FrozenRunIndex",
        SimpleNamespace(
            from_yaml=lambda _path: SimpleNamespace(
                contract_sha256="0" * 64,
                source_hash="f" * 64,
                profiles={"full": object()},
            )
        ),
        raising=False,
    )
    argv = _formal_verify_argv(paths, run_dir)
    statistics_index = argv.index("--statistical-protocol")
    del argv[statistics_index : statistics_index + 2]
    argv.extend(
        [
            "--frozen-run-index",
            str(tmp_path / "frozen.yaml"),
            "--profile",
            "full",
        ]
    )

    with pytest.raises(
        SystemExit,
        match="frozen run index differs from formal statistical protocol",
    ):
        verify_run_command.main(argv)


@pytest.mark.parametrize("tamper", ["false", "missing"])
def test_verify_rejects_finalized_formal_manifest_downgrade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tamper == "false":
        manifest["formal"] = False
    else:
        manifest.pop("formal")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert "formal run manifest cannot be downgraded" in verify_run(run_dir)
    with pytest.raises(
        SystemExit,
        match=(
            "formal run verification requires --formal-protocol, "
            "--association-file and --statistical-protocol"
        ),
    ):
        verify_run_command.main(["--run-dir", str(run_dir)])


def test_verify_rejects_formal_provenance_after_state_fields_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for field_name in core_module._FORMAL_STATE_FIELDS:
        manifest.pop(field_name)
    assert {"dataset_split", "association_hash", "acceptance_policy_hash"} <= manifest.keys()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert "formal run manifest cannot be downgraded" in verify_run(run_dir)
    with pytest.raises(
        SystemExit,
        match=(
            "formal run verification requires --formal-protocol, "
            "--association-file and --statistical-protocol"
        ),
    ):
        verify_run_command.main(["--run-dir", str(run_dir)])


def test_require_final_rejects_formal_manifest_after_all_markers_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for field_name in (
        *core_module._FORMAL_STATE_FIELDS,
        "dataset_split",
        "association_hash",
        "acceptance_policy",
        "acceptance_policy_hash",
    ):
        manifest.pop(field_name, None)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    errors = verify_run(run_dir, require_final=True, require_formal=True)
    assert "formal verification requires formal=true" in errors
    with pytest.raises(
        SystemExit,
        match=(
            "formal run verification requires --formal-protocol, "
            "--association-file and --statistical-protocol"
        ),
    ):
        verify_run_command.main(["--run-dir", str(run_dir), "--require-formal"])


def test_verify_cli_require_final_preserves_nonformal_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "nonformal-run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps({"output_file_hashes": {}}),
        encoding="utf-8",
    )
    captured: dict[str, bool] = {}

    def capture_verify_run(
        _run_dir: Path,
        *,
        require_final: bool = False,
        require_formal: bool = False,
        **_kwargs: object,
    ) -> list[str]:
        captured["require_final"] = require_final
        captured["require_formal"] = require_formal
        return []

    monkeypatch.setattr(verify_run_command, "verify_run", capture_verify_run)

    assert (
        verify_run_command.main(["--run-dir", str(run_dir), "--require-final"])
        is None
    )
    assert captured == {"require_final": True, "require_formal": False}


@pytest.mark.parametrize(
    ("path_key", "message"),
    [
        ("association_path", "formal association artifact invalid"),
        (
            "statistics_path",
            "formal statistical_protocol_hash differs from frozen protocol",
        ),
    ],
)
def test_verify_cli_rehashes_external_formal_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path_key: str,
    message: str,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    paths[path_key].write_bytes(b"changed")

    with pytest.raises(SystemExit, match=message):
        verify_run_command.main(_formal_verify_argv(paths, run_dir))


def test_verify_cli_anchors_association_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    association_path = paths["association_path"]
    manifest_path = ground_truth_association_manifest_path(association_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)

    assert verify_run_command.main(_formal_verify_argv(paths, run_dir)) is None

    association_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    association_manifest["camera_id"] = "camera-b"
    manifest_path.write_text(json.dumps(association_manifest), encoding="utf-8")
    _reseal_association_artifact(association_path)
    with pytest.raises(SystemExit, match="formal association_hash differs from frozen protocol"):
        verify_run_command.main(_formal_verify_argv(paths, run_dir))


def test_verify_cli_rejects_missing_association_completion_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    ground_truth_association_completion_path(paths["association_path"]).unlink()

    with pytest.raises(SystemExit, match="formal association artifact invalid"):
        verify_run_command.main(_formal_verify_argv(paths, run_dir))


def test_verify_cli_rejects_bare_legacy_association(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    association_path = paths["association_path"]
    ground_truth_association_manifest_path(association_path).unlink()
    ground_truth_association_completion_path(association_path).unlink()
    _reanchor_formal_association(paths, run_dir, sha256_file(association_path))

    with pytest.raises(SystemExit, match="formal association artifact invalid"):
        verify_run_command.main(_formal_verify_argv(paths, run_dir))


def test_association_artifact_hash_rejects_dangling_manifest_symlink(
    tmp_path: Path,
) -> None:
    association_path = tmp_path / "associations.csv"
    association_path.write_text("measurement_id,status\nm1,matched\n", encoding="utf-8")
    manifest_path = ground_truth_association_manifest_path(association_path)
    manifest_path.symlink_to(tmp_path / "missing-manifest.json")

    with pytest.raises(ValueError, match="manifest must not be a symlink"):
        association_artifact_hash(association_path)


@pytest.mark.parametrize(
    ("manifest_changes", "message"),
    [
        ({"formal_finalized": False}, "formal run is not finalized"),
        ({"formal_status": "invalid"}, "formal run status is not verified"),
        (
            {"formal_verification_errors": ["forced failure"]},
            "formal run has verification errors",
        ),
    ],
)
def test_verify_cli_rejects_invalid_or_partial_formal_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest_changes: dict[str, object],
    message: str,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(manifest_changes)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit, match=message):
        verify_run_command.main(_formal_verify_argv(paths, run_dir, require_final=False))


@pytest.mark.parametrize(
    ("configuration_case", "message"),
    [
        ("missing", "formal run requires configuration mapping"),
        ("invalid", "formal run requires configuration mapping"),
        ("hash_mismatch", "formal configuration_hash differs from configuration body"),
    ],
)
def test_verify_cli_requires_valid_configuration_for_formal_point_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configuration_case: str,
    message: str,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if configuration_case == "missing":
        manifest.pop("configuration")
    elif configuration_case == "invalid":
        manifest["configuration"] = []
    else:
        manifest["configuration"]["profile"] = "tampered"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit, match=message):
        verify_run_command.main(_formal_verify_argv(paths, run_dir))


def test_verify_cli_rejects_reanchored_formal_point_speed_without_metrics_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    match_path = run_dir / "match_results.csv"
    with match_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["predicted_speed_kmh"] = "999.0"
    with match_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["output_file_hashes"]["match_results.csv"] = sha256_file(match_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit, match="formal point metrics differ from match_results.csv"):
        verify_run_command.main(_formal_verify_argv(paths, run_dir))


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("duplicate", "duplicate truth reference in match_results.csv"),
        ("missing", "match_results.csv is missing 1 truth references"),
        ("extra", "match_results.csv references unknown truth"),
    ],
)
@pytest.mark.parametrize("dataset_split", ["dev", "validation"])
def test_nonfinal_formal_point_rejects_reanchored_match_set_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
    message: str,
    dataset_split: str,
) -> None:
    paths = _formal_cli_fixture(tmp_path, dataset_split=dataset_split)
    run_dir = _run_formal_fixture(paths, monkeypatch)
    match_path = run_dir / "match_results.csv"
    with match_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fieldnames = list(rows[0])
    if tamper == "duplicate":
        rows.append(dict(rows[0]))
    elif tamper == "missing":
        rows.clear()
    else:
        extra = dict(rows[0])
        extra["measurement_id"] = "unknown-truth"
        rows.append(extra)
    with match_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            core_module.build_match_metrics(core_module.load_match_results_csv(match_path))
        ),
        encoding="utf-8",
    )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["output_file_hashes"]["match_results.csv"] = sha256_file(match_path)
    manifest["output_file_hashes"]["metrics.json"] = sha256_file(metrics_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit, match=message):
        verify_run_command.main(_formal_verify_argv(paths, run_dir, require_final=False))


def test_failed_test_run_is_finalized_as_invalid_and_retained(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    protocol_path = paths["protocol_path"]
    protocol_path.write_text(
        protocol_path.read_text(encoding="utf-8").replace(
            "minimum_matches: 1",
            "minimum_matches: 2",
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(configuration_hash=paths["configuration_hash"]),
    )

    with pytest.raises(SystemExit):
        run_speed_benchmark.main(paths["argv"])

    run_dirs = list(paths["output_root"].iterdir())
    assert len(run_dirs) == 1
    manifest = json.loads((run_dirs[0] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["formal_finalized"] is True
    assert manifest["formal_status"] == "invalid"
    assert manifest["formal_verification_errors"]


@pytest.mark.parametrize(
    ("provenance_changes", "protocol_replacement", "message"),
    [
        ({"git_dirty": True}, None, "formal run requires git_dirty=false"),
        (
            {"configuration_hash": "2" * 64},
            None,
            "formal configuration_hash differs from frozen protocol",
        ),
        (
            {},
            ("parameters_frozen: true", "parameters_frozen: false"),
            "formal run requires frozen parameters",
        ),
        (
            {},
            ("test_access_authorized: true", "test_access_authorized: false"),
            "formal test split is not authorized",
        ),
    ],
)
def test_formal_gate_rejects_before_reading_inputs_or_matching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provenance_changes: dict[str, object],
    protocol_replacement: tuple[str, str] | None,
    message: str,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    if protocol_replacement is not None:
        protocol_path = paths["protocol_path"]
        protocol_path.write_text(
            protocol_path.read_text(encoding="utf-8").replace(*protocol_replacement),
            encoding="utf-8",
        )
    calls: Counter[str] = Counter()

    def counted(name: str, result: object):
        def call(*args: object, **kwargs: object) -> object:
            calls[name] += 1
            return result

        return call

    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(
            **{
                "configuration_hash": paths["configuration_hash"],
                **provenance_changes,
            }
        ),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_observation_cache",
        counted("observation_cache", ([], _CACHE_HASH)),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_prediction_events_csv",
        counted("predictions", []),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_truth_events_csv",
        counted("truth", []),
    )
    monkeypatch.setattr(
        run_speed_benchmark.SpeedGroundTruthMatcher,
        "match",
        counted("match", []),
    )

    with pytest.raises(SystemExit, match=message):
        run_speed_benchmark.main(paths["argv"])

    assert calls == Counter()
    assert not paths["output_root"].exists()


def test_formal_interval_preflight_rejects_before_reading_interval_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    cache_dir = tmp_path / "interval-cache"
    cache_dir.mkdir()
    (cache_dir / "cache_manifest.json").write_text(
        json.dumps({"observation_cache_hash": _CACHE_HASH}),
        encoding="utf-8",
    )
    argv = list(paths["argv"])
    predictions_index = argv.index("--predictions")
    argv[predictions_index : predictions_index + 2] = [
        "--observation-cache",
        str(cache_dir),
    ]
    interval_config = {
        "profile": "full",
        "max_time_diff_s": None,
        "ambiguity_margin_s": None,
        "input_mode": "interval_association",
        "clip": None,
        "camera_id": None,
        "line_id": None,
        "measurement_line": None,
        "random_seed": 0,
        "interval_aggregation": {
            "window": "inclusive_frame_start_frame_end",
            "validity": "physics_valid",
            "per_frame_statistic": "median_speed_kmh",
            "window_statistic": "median_of_frame_medians",
            "tracklet_scope": "tracklet_parent_connected_component",
        },
    }
    configuration_hash = canonical_hash(interval_config)
    protocol_path = paths["protocol_path"]
    protocol_path.write_text(
        protocol_path.read_text(encoding="utf-8").replace(
            str(paths["configuration_hash"]),
            configuration_hash,
        ),
        encoding="utf-8",
    )
    calls: Counter[str] = Counter()

    def counted(name: str, result: object):
        def call(*args: object, **kwargs: object) -> object:
            calls[name] += 1
            return result

        return call

    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(
            configuration_hash=configuration_hash,
            git_dirty=True,
        ),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_truth_events_csv",
        counted("truth", []),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_ground_truth_associations_csv",
        counted("associations", []),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_observation_cache",
        counted("observation_cache", ([], _CACHE_HASH)),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "replay_observations",
        counted("replay", ([], [])),
    )

    with pytest.raises(SystemExit, match="formal run requires git_dirty=false"):
        run_speed_benchmark.main(argv)

    assert calls == Counter()
    assert not paths["output_root"].exists()


@pytest.mark.parametrize("source_mode", ["manifest", "replay"])
@pytest.mark.parametrize(
    ("gate_case", "message"),
    [
        ("dirty", "formal run requires git_dirty=false"),
        ("unauthorized", "formal test split is not authorized"),
        (
            "configuration",
            "formal configuration_hash differs from frozen protocol",
        ),
    ],
)
def test_formal_preflight_rejects_before_manifest_or_asset_hashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_mode: str,
    gate_case: str,
    message: str,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    argv = list(paths["argv"])
    if source_mode == "replay":
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        (cache_dir / "cache_manifest.json").write_text(
            json.dumps({"observation_cache_hash": _CACHE_HASH}),
            encoding="utf-8",
        )
        predictions_index = argv.index("--predictions")
        argv[predictions_index : predictions_index + 2] = [
            "--observation-cache",
            str(cache_dir),
        ]
        manifest_index = argv.index("--observation-cache-manifest")
        del argv[manifest_index : manifest_index + 2]
        argv.extend(
            [
                "--clip",
                "cache.mp4",
                "--camera-id",
                "camera-cache",
                "--measurement-line",
                "1",
                "2",
                "3",
                "4",
            ]
        )
    if gate_case == "unauthorized":
        protocol_path = paths["protocol_path"]
        protocol_path.write_text(
            protocol_path.read_text(encoding="utf-8").replace(
                "test_access_authorized: true",
                "test_access_authorized: false",
            ),
            encoding="utf-8",
        )
    if gate_case == "configuration":
        argv.extend(["--max-time-diff", "0.6"])
    calls: Counter[str] = Counter()

    def counted(name: str, result: object):
        def call(*args: object, **kwargs: object) -> object:
            calls[name] += 1
            return result

        return call

    def git_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        stdout = "abc123\n" if command[1] == "rev-parse" else ""
        if command[1] == "status" and gate_case == "dirty":
            stdout = " M asset\n"
        return SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(core_module.subprocess, "run", git_run)
    monkeypatch.setattr(
        run_speed_benchmark,
        "_load_observation_cache_hash",
        counted("cache_manifest", _CACHE_HASH),
        raising=False,
    )
    monkeypatch.setattr(
        formal_module,
        "sha256_file",
        counted("sha256_file", "0" * 64),
    )
    monkeypatch.setattr(
        core_module,
        "sha256_file",
        counted("sha256_file", "0" * 64),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "sha256_file",
        counted("sha256_file", "0" * 64),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_observation_cache",
        counted("observation_cache", ([], _CACHE_HASH)),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_prediction_events_csv",
        counted("predictions", []),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_truth_events_csv",
        counted("truth", []),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "replay_observations",
        counted("replay", ([], [])),
    )
    monkeypatch.setattr(
        run_speed_benchmark.SpeedGroundTruthMatcher,
        "match",
        counted("match", []),
    )

    with pytest.raises(SystemExit, match=message):
        run_speed_benchmark.main(argv)

    assert calls == Counter()


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("pilot_only", None),
        ("pilot_only", True),
        ("metric_speed_admitted", None),
        ("metric_speed_admitted", False),
        ("calibration_trusted", None),
        ("calibration_trusted", False),
        ("calibration_mode", None),
        ("calibration_mode", ""),
        ("calibration_mode", "utfpr_pixel_proxy"),
        ("calibration_mode", "VISUAL_PROXY"),
        ("calibration_mode", "metric_proxy_v2"),
        ("calibration_mode", "manual_metric"),
        ("calibration_source", None),
        ("calibration_source", ""),
        ("calibration_source", "utfpr_pixel_proxy"),
        ("calibration_source", "pixel_proxy"),
        ("calibration_source", "video_manual_proxy"),
        ("calibration_source", "camera_manual_preset"),
    ],
)
def test_formal_benchmark_requires_explicit_trusted_metric_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    value: object,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    argv = paths["argv"]
    manifest_index = argv.index("--observation-cache-manifest") + 1
    cache_manifest = Path(argv[manifest_index])
    manifest = {"observation_cache_hash": _CACHE_HASH, **_FORMAL_CACHE_FIELDS}
    if value is None:
        manifest.pop(field_name)
    else:
        manifest[field_name] = value
    cache_manifest.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(configuration_hash=paths["configuration_hash"]),
    )

    with pytest.raises(SystemExit, match=field_name):
        run_speed_benchmark.main(argv)

    assert not paths["output_root"].exists()


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("model_hash", "cache model_hash differs from run model_weights_hash"),
        ("model_name", "cache detector model_name differs from run model_name"),
    ],
)
def test_formal_benchmark_binds_observation_cache_to_run_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
    message: str,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    argv = paths["argv"]
    manifest_path = Path(argv[argv.index("--observation-cache-manifest") + 1])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tamper == "model_hash":
        manifest["model_hash"] = "f" * 64
    else:
        manifest["detector_config"]["model_name"] = "other.pt"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(configuration_hash=paths["configuration_hash"]),
    )

    with pytest.raises(SystemExit, match=message):
        run_speed_benchmark.main(argv)

    assert not paths["output_root"].exists()


def test_nonformal_cache_hash_allows_pilot_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "cache_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "observation_cache_hash": _CACHE_HASH,
                "pilot_only": True,
                "calibration_mode": "utfpr_pixel_proxy",
            }
        ),
        encoding="utf-8",
    )

    assert run_speed_benchmark._load_observation_cache_hash(manifest) == _CACHE_HASH


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "observation cache manifest must be a JSON object"),
        ({"observation_cache_hash": "invalid"}, "must be a SHA256 hex digest"),
        ({"observation_cache_hash": 7}, "must be a SHA256 hex digest"),
    ],
)
def test_cache_hash_loader_rejects_invalid_manifest_shape_or_hash(
    tmp_path: Path,
    payload: object,
    message: str,
) -> None:
    manifest = tmp_path / "cache_manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        run_speed_benchmark._load_observation_cache_hash(manifest)


def test_formal_protocol_change_after_preflight_is_rejected_before_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    protocol_path = paths["protocol_path"]
    calls: Counter[str] = Counter()
    original_preflight = run_speed_benchmark.validate_formal_preflight

    def replace_protocol(*args: object, **kwargs: object) -> list[str]:
        errors = original_preflight(*args, **kwargs)
        assert errors == []
        protocol_path.write_text(
            protocol_path.read_text(encoding="utf-8").replace(
                "protocol_id: fixture_test_v1",
                "protocol_id: replaced_test_v1",
            ),
            encoding="utf-8",
        )
        return errors

    def counted(name: str, result: object):
        def call(*args: object, **kwargs: object) -> object:
            calls[name] += 1
            return result

        return call

    monkeypatch.setattr(run_speed_benchmark, "validate_formal_preflight", replace_protocol)
    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(configuration_hash=paths["configuration_hash"]),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "_load_observation_cache_hash",
        counted("cache_manifest", _CACHE_HASH),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_observation_cache",
        counted("observation_cache", ([], _CACHE_HASH)),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_prediction_events_csv",
        counted("predictions", []),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_truth_events_csv",
        counted("truth", []),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "replay_observations",
        counted("replay", ([], [])),
    )
    monkeypatch.setattr(
        run_speed_benchmark.SpeedGroundTruthMatcher,
        "match",
        counted("match", []),
    )

    with pytest.raises(ValueError, match="formal protocol file changed after loading"):
        run_speed_benchmark.main(paths["argv"])

    assert calls == Counter()
    assert not paths["output_root"].exists()


def test_formal_cache_configuration_is_frozen_before_loading_or_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "cache_manifest.json").write_text(
        json.dumps({"observation_cache_hash": _CACHE_HASH}),
        encoding="utf-8",
    )
    argv = list(paths["argv"])
    predictions_index = argv.index("--predictions")
    argv[predictions_index : predictions_index + 2] = [
        "--observation-cache",
        str(cache_dir),
    ]
    manifest_index = argv.index("--observation-cache-manifest")
    del argv[manifest_index : manifest_index + 2]
    argv.extend(
        [
            "--clip",
            "cache.mp4",
            "--camera-id",
            "camera-cache",
            "--line-id",
            "entry",
            "--measurement-line",
            "1",
            "2",
            "3",
            "4",
            "--seed",
            "7",
        ]
    )
    expected_config = {
        "profile": "full",
        "max_time_diff_s": 0.5,
        "ambiguity_margin_s": 0.05,
        "input_mode": "observation_cache",
        "clip": "cache.mp4",
        "camera_id": "camera-cache",
        "line_id": "entry",
        "measurement_line": [1.0, 2.0, 3.0, 4.0],
        "random_seed": 7,
    }
    configuration_hash = canonical_hash(expected_config)
    protocol_path = paths["protocol_path"]
    protocol_path.write_text(
        protocol_path.read_text(encoding="utf-8").replace(
            str(paths["configuration_hash"]),
            configuration_hash,
        ),
        encoding="utf-8",
    )
    captured_config: dict[str, object] = {}
    calls: Counter[str] = Counter()

    def provenance(*args: object, **kwargs: object) -> dict[str, object]:
        captured_config.update(kwargs["config"])
        return _provenance(configuration_hash=configuration_hash, git_dirty=True)

    def counted(name: str, result: object):
        def call(*args: object, **kwargs: object) -> object:
            calls[name] += 1
            return result

        return call

    monkeypatch.setattr(run_speed_benchmark, "repository_provenance", provenance)
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_observation_cache",
        counted("observation_cache", ([], _CACHE_HASH)),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "replay_observations",
        counted("replay", ([], [])),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_prediction_events_csv",
        counted("predictions", []),
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_truth_events_csv",
        counted("truth", []),
    )
    monkeypatch.setattr(
        run_speed_benchmark.SpeedGroundTruthMatcher,
        "match",
        counted("match", []),
    )

    with pytest.raises(SystemExit, match="formal run requires git_dirty=false"):
        run_speed_benchmark.main(argv)

    assert captured_config == expected_config
    assert calls == Counter()


def test_formal_benchmark_rejects_dirty_provenance_before_writing_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(
            configuration_hash=paths["configuration_hash"],
            git_dirty=True,
        ),
    )

    with pytest.raises(SystemExit, match="formal run requires git_dirty=false"):
        run_speed_benchmark.main(paths["argv"])

    assert not paths["output_root"].exists()


def test_formal_benchmark_rejects_changed_association_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    paths["association_path"].write_bytes(b"changed")
    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(configuration_hash=paths["configuration_hash"]),
    )

    with pytest.raises(
        SystemExit,
        match="formal association artifact invalid",
    ):
        run_speed_benchmark.main(paths["argv"])

    assert not paths["output_root"].exists()


def test_formal_benchmark_rejects_missing_association_completion_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    ground_truth_association_completion_path(paths["association_path"]).unlink()
    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(configuration_hash=paths["configuration_hash"]),
    )

    with pytest.raises(SystemExit, match="formal association artifact invalid"):
        run_speed_benchmark.main(paths["argv"])

    assert not paths["output_root"].exists()


def test_formal_benchmark_rejects_bare_legacy_association(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    association_path = paths["association_path"]
    ground_truth_association_manifest_path(association_path).unlink()
    ground_truth_association_completion_path(association_path).unlink()
    _rewrite_formal_protocol_association_hash(paths, sha256_file(association_path))
    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(configuration_hash=paths["configuration_hash"]),
    )

    with pytest.raises(SystemExit, match="formal association artifact invalid"):
        run_speed_benchmark.main(paths["argv"])

    assert not paths["output_root"].exists()


def _formal_cli_fixture(
    tmp_path: Path,
    *,
    dataset_split: str = "test",
) -> dict[str, object]:
    truth_path = tmp_path / "truth.csv"
    predictions_path = tmp_path / "predictions.csv"
    cache_manifest = tmp_path / "cache_manifest.json"
    model_path = tmp_path / "yolo11n.pt"
    protocol_path = tmp_path / "formal.yaml"
    association_path = tmp_path / "associations.csv"
    statistics_path = tmp_path / "statistics.yaml"
    output_root = tmp_path / "outputs"
    write_truth_events_csv(
        truth_path,
        [
            SpeedGroundTruthEvent(
                dataset_id="fixture",
                clip="clip.mp4",
                camera_id="camera-a",
                measurement_id="truth-1",
                measurement_line="exit",
                timestamp_s=1.0,
                class_name="car",
                gt_speed_kmh=50.0,
                source="official_radar",
            )
        ],
    )
    predictions_path.write_text(
        "clip,camera_id,measurement_line,tracker_id,timestamp_s,frame_index,lane_id,"
        "class_name,predicted_speed_kmh,speed_uncertainty_kmh,speed_confidence,"
        "distance_band,occlusion_band\n"
        "clip.mp4,camera-a,exit,7,1.0,30,,car,50.0,1.0,0.9,near,clear\n",
        encoding="utf-8",
    )
    cache_manifest.write_text(
        json.dumps({"observation_cache_hash": _CACHE_HASH, **_FORMAL_CACHE_FIELDS}),
        encoding="utf-8",
    )
    model_path.write_bytes(b"model")
    write_ground_truth_associations_csv(
        association_path,
        [
            GroundTruthAssociation(
                dataset_id="fixture",
                clip="clip.mp4",
                camera_id="camera-a",
                measurement_id="truth-1",
                status=AssociationStatus.ASSOCIATED,
                tracker_id=7,
                spatial_compatible=True,
                temporal_overlap_frames=1,
            )
        ],
        observation_cache_hash=_CACHE_HASH,
    )
    association_hash = association_artifact_hash(association_path)
    statistics_path.write_bytes(b"statistics")
    configuration_hash = canonical_hash(
        {
            "profile": "full",
            "max_time_diff_s": 0.5,
            "ambiguity_margin_s": 0.05,
            "input_mode": "predictions",
            "clip": None,
            "camera_id": None,
            "line_id": "exit",
            "measurement_line": None,
            "random_seed": 0,
        }
    )
    protocol_path.write_text(
        f"""
schema_version: {_SCHEMA_VERSION}
protocol_id: fixture_test_v1
dataset_split: {dataset_split}
configuration_hash: {configuration_hash}
association_hash: {association_hash}
statistical_protocol_hash: {_STATISTICS_HASH}
parameters_frozen: true
test_access_authorized: true
acceptance_policy:
  policy_id: fixture_policy_v1
  minimum_matches: 1
  minimum_groups: {{}}
  minimum_matches_per_group: {{}}
  required_group_values: {{}}
  expected_eligible_truth_by_group: {{}}
  require_clean: true
  reject_proxy_ground_truth: true
""".strip(),
        encoding="utf-8",
    )
    argv = [
        "--truth-events",
        str(truth_path),
        "--predictions",
        str(predictions_path),
        "--profile",
        "full",
        "--output-root",
        str(output_root),
        "--observation-cache-manifest",
        str(cache_manifest),
        "--model",
        str(model_path),
        "--formal",
        "--formal-protocol",
        str(protocol_path),
        "--association-file",
        str(association_path),
        "--statistical-protocol",
        str(statistics_path),
    ]
    return {
        "argv": argv,
        "configuration_hash": configuration_hash,
        "output_root": output_root,
        "protocol_path": protocol_path,
        "association_path": association_path,
        "association_hash": association_hash,
        "statistics_path": statistics_path,
    }


def _reseal_association_artifact(path: Path) -> None:
    completion_path = ground_truth_association_completion_path(path)
    completion_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "association_csv_sha256": sha256_file(path),
                "association_manifest_sha256": sha256_file(
                    ground_truth_association_manifest_path(path)
                ),
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _rewrite_formal_protocol_association_hash(
    paths: dict[str, object],
    association_hash: str,
) -> None:
    protocol_path = paths["protocol_path"]
    protocol_path.write_text(
        protocol_path.read_text(encoding="utf-8").replace(
            f"association_hash: {paths['association_hash']}",
            f"association_hash: {association_hash}",
        ),
        encoding="utf-8",
    )
    paths["association_hash"] = association_hash


def _reanchor_formal_association(
    paths: dict[str, object],
    run_dir: Path,
    association_hash: str,
) -> None:
    _rewrite_formal_protocol_association_hash(paths, association_hash)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["association_hash"] = association_hash
    manifest["formal_protocol_hash"] = sha256_file(paths["protocol_path"])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _run_formal_fixture(
    paths: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(configuration_hash=paths["configuration_hash"]),
    )
    assert run_speed_benchmark.main(paths["argv"]) is None
    run_dirs = list(paths["output_root"].iterdir())
    assert len(run_dirs) == 1
    return run_dirs[0]


def _formal_verify_argv(
    paths: dict[str, object],
    run_dir: Path,
    *,
    require_final: bool = True,
) -> list[str]:
    argv = [
        "--run-dir",
        str(run_dir),
        "--formal-protocol",
        str(paths["protocol_path"]),
        "--association-file",
        str(paths["association_path"]),
        "--statistical-protocol",
        str(paths["statistics_path"]),
    ]
    if require_final:
        argv.append("--require-final")
    return argv
