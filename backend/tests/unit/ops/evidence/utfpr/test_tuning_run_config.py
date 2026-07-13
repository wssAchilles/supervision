from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from ops.evidence.utfpr.tuning_run import contracts as tuning_contracts
from ops.evidence.utfpr.tuning_run import load_set01_tuning_run_config


def test_versioned_set01_tuning_run_config_binds_fixed_sources() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_tuning_run.yaml"

    config = load_set01_tuning_run_config(config_path, repo_root=repo_root)

    assert config.source_spec.bundle_dir == (
        repo_root / "data/cache/evidence/utfpr/Set01/pilot_bundle"
    )
    assert config.eligible_truth_count == 107
    assert config.expected_source_hashes.to_mapping() == {
        "bundle_manifest_sha256": (
            "b9b35af1323829b7af2358cbd02920316e891e4707318b0620f1f91f26b9b0d5"
        ),
        "truth_events_sha256": ("adf24685c35f4eb28c3171ef01be976aa7c9b2011b8e383ac87fd29c2a277de7"),
        "association_artifact_hash": (
            "f6657cd82280e36166cd734921b8a2321533f6d0149262637d808a5249de1caa"
        ),
        "observation_cache_hash": (
            "3bd474482eb38da6b19694a23e2a5aa38667dc9d3e7ee12cba89385cccffa80a"
        ),
        "lanes_sha256": ("e7e6703458a154ce4f0d6aa89f9ea981e64ee881432aa71b5a5bdf3048046e0b"),
        "matrix_sha256": ("ed184dc3c3cf13586e1f8bd17cdc2ee7b427f2e466c5d2c69e0f334127728986"),
    }
    assert config.config_sha256 == hashlib.sha256(config_path.read_bytes()).hexdigest()


def test_set01_tuning_run_config_rejects_duplicate_keys(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    source = (repo_root / "data/tests/utfpr_set01_tuning_run.yaml").read_text()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        source.replace(
            "schema_version: 1",
            "schema_version: 1\nschema_version: 1",
        )
    )

    with pytest.raises(ValueError, match="duplicate YAML key"):
        load_set01_tuning_run_config(config_path, repo_root=repo_root)


def test_set01_tuning_run_config_rejects_protocol_hash_drift(tmp_path) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    source = (repo_root / "data/tests/utfpr_set01_tuning_run.yaml").read_text()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        source.replace(
            "b831e9a8bfb8067f0d188927b1c5f402c0c0fcb63186749003585ffcac980cbe",
            "f" * 64,
        )
    )

    with pytest.raises(ValueError, match="protocol SHA256"):
        load_set01_tuning_run_config(config_path, repo_root=repo_root)


def test_tuning_config_read_is_bound_to_single_descriptor(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.yaml"
    replacement_path = tmp_path / "replacement.yaml"
    config_path.write_bytes(b"original\n")
    replacement_path.write_bytes(b"replacement\n")
    original_is_file = Path.is_file

    def swap_after_check(path: Path) -> bool:
        result = original_is_file(path)
        if path == config_path:
            config_path.unlink()
            config_path.symlink_to(replacement_path)
        return result

    monkeypatch.setattr(Path, "is_file", swap_after_check)

    assert tuning_contracts._read_config_file(config_path, "config") == b"original\n"
