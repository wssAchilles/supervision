from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from domain.speed.evidence import SpeedGroundTruthEvent
from ops.evidence import run_speed_benchmark
from ops.evidence import verify_run as verify_run_command
from ops.evidence.core import (
    EvidenceAcceptancePolicy,
    canonical_hash,
    repository_provenance,
    verify_run,
    write_truth_events_csv,
)
from ops.evidence.formal import (
    FormalRunProtocol,
    finalize_evidence_run,
    validate_formal_provenance,
)

_ASSOCIATION_HASH = hashlib.sha256(b"association").hexdigest()
_CACHE_HASH = "b" * 64
_CONFIGURATION_HASH = "c" * 64
_LOCK_HASH = "d" * 64
_MODEL_HASH = "e" * 64
_STATISTICS_HASH = hashlib.sha256(b"statistics").hexdigest()
_TRUTH_HASH = "1" * 64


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
    (run_dir / "metrics.json").write_text('{"matched_count": 1}', encoding="utf-8")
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
        "metrics.json",
        "tables/result.tex",
    }
    assert verify_run(run_dir) == []

    (run_dir / "tables" / "result.tex").write_text("2.000", encoding="utf-8")

    assert verify_run(run_dir) == ["hash mismatch: tables/result.tex"]


def test_formal_benchmark_finalizes_exports_with_frozen_protocol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _formal_cli_fixture(tmp_path)
    monkeypatch.setattr(
        run_speed_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: _provenance(configuration_hash=paths["configuration_hash"]),
    )

    run_dir = run_speed_benchmark.main(paths["argv"])

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["formal_finalized"] is True
    assert manifest["formal_status"] == "verified"
    assert "tables/speed_results.tex" in manifest["output_file_hashes"]
    assert "figures/speed_error_summary.png" in manifest["output_file_hashes"]
    assert (
        verify_run_command.main(
            [
                "--run-dir",
                str(run_dir),
                "--require-final",
                "--formal-protocol",
                str(paths["protocol_path"]),
            ]
        )
        == 0
    )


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
        match="formal association_hash differs from frozen protocol",
    ):
        run_speed_benchmark.main(paths["argv"])

    assert not paths["output_root"].exists()


def _formal_cli_fixture(tmp_path: Path) -> dict[str, object]:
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
        json.dumps({"observation_cache_hash": _CACHE_HASH}),
        encoding="utf-8",
    )
    model_path.write_bytes(b"model")
    association_path.write_bytes(b"association")
    statistics_path.write_bytes(b"statistics")
    configuration_hash = canonical_hash(
        {
            "profile": "full",
            "max_time_diff_s": 0.5,
            "ambiguity_margin_s": 0.05,
        }
    )
    protocol_path.write_text(
        f"""
protocol_id: fixture_test_v1
dataset_split: test
configuration_hash: {configuration_hash}
association_hash: {_ASSOCIATION_HASH}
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
    }
