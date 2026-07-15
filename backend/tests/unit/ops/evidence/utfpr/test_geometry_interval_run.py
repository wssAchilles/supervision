from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from ops.evidence.utfpr.geometry_interval_run import (
    _read_verified_bytes,
    _reproduction_command,
    load_geometry_interval_run_config,
)


def test_versioned_geometry_interval_config_is_set01_only() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config = load_geometry_interval_run_config(
        repo_root / "data/tests/utfpr_set01_geometry_interval_v1.yaml",
        repo_root,
    )

    assert config.set_id == "Set01"
    assert config.claim_scope == "predictive_interval_only"
    assert config.denominator == 72
    assert config.may_trigger_set03 is False


def test_config_rejects_set03_before_reading_inputs(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    source = repo_root / "data/tests/utfpr_set01_geometry_interval_v1.yaml"
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    payload["dataset_access"]["allowed"] = ["Set01", "Set03"]
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="only Set01 access"):
        load_geometry_interval_run_config(config_path, repo_root)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ops.evidence.utfpr.geometry_interval_run",
            "--config",
            str(config_path),
            "--repo-root",
            str(repo_root),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "only Set01 access" in completed.stderr
    assert "NameError" not in completed.stderr


@pytest.mark.parametrize("forbidden_set", ["Set02", "Set03", "Set04", "Set05"])
def test_config_rejects_locked_set_paths_before_reading_inputs(
    tmp_path: Path,
    forbidden_set: str,
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    source = repo_root / "data/tests/utfpr_set01_geometry_interval_v1.yaml"
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    payload["inputs"]["truth_events_path"] = (
        f"data/cache/evidence/utfpr/{forbidden_set}/truth_events.csv"
    )
    config_path = tmp_path / f"invalid-{forbidden_set}.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="reference Set01 only"):
        load_geometry_interval_run_config(config_path, repo_root)


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("denominator", 71, "must remain 72"),
        ("measurement_ids_hash", "0" * 64, "hash differs"),
    ],
)
def test_config_rejects_fixed_queue_drift(
    tmp_path: Path,
    field_name: str,
    value: object,
    message: str,
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    source = repo_root / "data/tests/utfpr_set01_geometry_interval_v1.yaml"
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    payload["fixed_queue"][field_name] = value
    config_path = tmp_path / f"invalid-{field_name}.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_geometry_interval_run_config(config_path, repo_root)


def test_verified_source_bytes_remain_bound_after_path_changes(tmp_path: Path) -> None:
    path = tmp_path / "source.json"
    original = b'{"value":1}'
    path.write_bytes(original)

    snapshot = _read_verified_bytes(path, hashlib.sha256(original).hexdigest())
    path.write_bytes(b'{"value":2}')

    assert json.loads(snapshot) == {"value": 1}


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("block", "blocked OOF differs"),
        ("wilson", "raw NIS failure must remain frozen"),
        ("nis", "raw NIS failure must remain frozen"),
    ],
)
def test_config_rejects_declared_protocol_drift(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    source = repo_root / "data/tests/utfpr_set01_geometry_interval_v1.yaml"
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if mutation == "block":
        payload["blocked_oof"]["blocks"][0]["end_s"] = 59.0
    elif mutation == "wilson":
        payload["acceptance"]["wilson_confidence_level"] = 0.90
    else:
        payload["acceptance"]["raw_nis"]["p95_max"] = 6.0
    config_path = tmp_path / f"invalid-{mutation}.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_geometry_interval_run_config(config_path, repo_root)


def test_reproduction_command_records_custom_repo_root(tmp_path: Path) -> None:
    source_root = Path(__file__).resolve().parents[6]
    config = load_geometry_interval_run_config(
        source_root / "data/tests/utfpr_set01_geometry_interval_v1.yaml",
        tmp_path,
    )

    assert f"--repo-root {tmp_path.resolve()}" in _reproduction_command(config)
