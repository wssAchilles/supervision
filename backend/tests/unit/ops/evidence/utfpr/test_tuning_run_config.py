from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from ops.evidence.utfpr.tuning import tuning_protocol_payload
from ops.evidence.utfpr.tuning_run import contracts as tuning_contracts
from ops.evidence.utfpr.tuning_run import load_set01_tuning_run_config


def test_versioned_set01_tuning_run_config_binds_fixed_sources() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_tuning_run.yaml"

    config = load_set01_tuning_run_config(config_path, repo_root=repo_root)

    assert config.source_spec.bundle_dir == (
        repo_root / "data/cache/evidence/utfpr/Set01/pilot_bundle_protocol_v3_dev_v1"
    )
    assert config.eligible_truth_count == 101
    assert config.expected_source_hashes.to_mapping() == {
        "bundle_manifest_sha256": (
            "b4c4246ea37aad142f6bf1edfc377757a32d602217951a98c3464e23247de20f"
        ),
        "truth_events_sha256": ("56923c408f78493d130bf8cc6b2bf48c766b0bdbc1a4e17821378863a78d5ade"),
        "association_artifact_hash": (
            "30b86d13f900c8c8c5c40c8a499263d417523877dc6071dc8a3357c3253fc0eb"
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
            "187afa53eaf939b346cbbca499e792167ac47b358f02a57cc5ef2700bc5abf04",
            "f" * 64,
        )
    )

    with pytest.raises(ValueError, match="protocol SHA256"):
        load_set01_tuning_run_config(config_path, repo_root=repo_root)


def test_set01_tuning_run_config_rejects_numeric_boolean_protocol_drift(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_payload = yaml.safe_load(
        (repo_root / "data/tests/utfpr_set01_tuning_run.yaml").read_text()
    )
    protocol_payload = tuning_protocol_payload()
    protocol_payload["eligible_cohort"]["plate"] = 1
    protocol_path = tmp_path / "protocol.yaml"
    protocol_path.write_text(yaml.safe_dump(protocol_payload, sort_keys=False))
    config_payload["protocol"] = {
        "path": protocol_path.name,
        "sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config_payload, sort_keys=False))

    with pytest.raises(ValueError, match="v3 contract"):
        load_set01_tuning_run_config(config_path, repo_root=tmp_path)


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


def test_tuning_config_read_rejects_fifo_without_blocking(tmp_path) -> None:
    config_path = tmp_path / "config.yaml"
    os.mkfifo(config_path)
    repo_root = Path(__file__).resolve().parents[6]
    source = (
        "import sys\n"
        "from pathlib import Path\n"
        "from ops.evidence.utfpr.tuning_run.contracts import _read_config_file\n"
        "try:\n"
        "    _read_config_file(Path(sys.argv[1]), 'config')\n"
        "except ValueError as exc:\n"
        "    assert str(exc) == 'config must be a regular file'\n"
        "else:\n"
        "    raise AssertionError('FIFO was accepted')\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "backend")

    try:
        completed = subprocess.run(
            [sys.executable, "-c", source, str(config_path)],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("FIFO config read blocked")

    assert completed.returncode == 0, completed.stderr
