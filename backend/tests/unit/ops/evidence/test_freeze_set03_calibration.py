from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
from domain.speed.evidence import MatchStatus, SpeedGroundTruthEvent, SpeedGroundTruthMatch
from ops.evidence.core import (
    canonical_hash,
    load_match_results_csv,
    load_truth_events_csv,
    sha256_file,
    write_truth_events_csv,
)

_PROFILES = (
    "baseline_regression",
    "kalman",
    "adaptive_fusion",
    "full",
)
_SHARED_HASHES = {
    "observation_cache_hash": "1" * 64,
    "association_hash": "2" * 64,
    "model_weights_hash": "3" * 64,
}
_STABLE_PROVENANCE = {
    "git_commit": "fixture-commit",
    "dependency_lock_hash": "4" * 64,
    "model_name": "fixture.pt",
    "dataset_file_hashes": {"Set03_video01.h264": "5" * 64},
    "observation_cache_hashes": {"Set03_video01.h264": "1" * 64},
    "association_hashes": {"Set03_video01.h264": "2" * 64},
    "formal_protocol_hash": "6" * 64,
    "statistical_protocol_hash": "7" * 64,
    "metric_admission_contract_hash": "8" * 64,
    "acceptance_policy_hash": "9" * 64,
}


def test_freeze_set03_calibration_builds_strict_index_from_four_profile_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])
    output_path = tmp_path / "frozen_run_index.yaml"

    index = command.freeze_set03_calibration(run_root, output_path)

    assert output_path.is_file()
    assert index.source_path == output_path.resolve()
    assert index.dataset_id == "utfpr"
    assert index.validation_set == "Set03"
    assert index.authorized_test_sets == ("Set02", "Set04", "Set05")
    assert tuple(index.profiles) == _PROFILES
    assert index.profiles["full"].validation_block_ids == (
        "Set03:000000-000060",
        "Set03:000060-000120",
    )
    assert index.profiles["full"].sample_count == 2
    assert index.profiles["full"].calibration.p50_radius == pytest.approx(5.0)
    assert index.profiles["full"].calibration.p90_radius == pytest.approx(5.8)
    assert index.profiles["full"].input_sha256 == _expected_input_hash(run_root, "full")


def test_freeze_set03_calibration_hash_ignores_volatile_run_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(first_root, profile, profile_index=profile_index)
        run_dir = _write_profile_run(second_root, profile, profile_index=profile_index)
        match_path = run_dir / "match_results.csv"
        matches = [
            replace(match, run_id=f"rerun-{profile}")
            for match in load_match_results_csv(match_path)
        ]
        with match_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(matches[0])))
            writer.writeheader()
            writer.writerows(asdict(match) for match in matches)
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["run_id"] = f"rerun-{profile}"
        manifest["created_at"] = "2099-01-01T00:00:00Z"
        manifest["finalized_at"] = "2099-01-01T00:01:00Z"
        manifest["command"] = "python -m rerun --different-output-path"
        manifest["output_file_hashes"]["match_results.csv"] = sha256_file(match_path)
        manifest["output_file_hashes"]["volatile-only.json"] = "f" * 64
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    first = command.freeze_set03_calibration(first_root, tmp_path / "first.yaml")
    second = command.freeze_set03_calibration(second_root, tmp_path / "second.yaml")

    assert second.contract_sha256 == first.contract_sha256
    assert all(
        second.profiles[profile].input_sha256 == first.profiles[profile].input_sha256
        for profile in _PROFILES
    )


@pytest.mark.parametrize(
    "field_name",
    [
        "git_commit",
        "dependency_lock_hash",
        "model_name",
        "model_weights_hash",
        "dataset_file_hashes",
        "observation_cache_hashes",
        "observation_cache_hash",
        "association_hashes",
        "association_hash",
        "configuration_hash",
        "formal_protocol_hash",
        "statistical_protocol_hash",
        "metric_admission_contract_hash",
        "acceptance_policy_hash",
    ],
)
def test_freeze_set03_calibration_hash_binds_stable_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(first_root, profile, profile_index=profile_index)
        run_dir = _write_profile_run(second_root, profile, profile_index=profile_index)
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        value = manifest[field_name]
        if field_name == "configuration_hash":
            manifest["configuration"]["frozen_variant"] = "changed"
            manifest[field_name] = canonical_hash(manifest["configuration"])
        elif isinstance(value, dict):
            first_key = next(iter(value))
            value[first_key] = "f" * 64
        elif field_name in {"git_commit", "model_name"}:
            manifest[field_name] = f"{value}-changed"
        else:
            manifest[field_name] = "f" * 64
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    first = command.freeze_set03_calibration(first_root, tmp_path / "first.yaml")
    second = command.freeze_set03_calibration(second_root, tmp_path / "second.yaml")

    assert all(
        second.profiles[profile].input_sha256 != first.profiles[profile].input_sha256
        for profile in _PROFILES
    )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("predicted_speed_kmh", "99.0"),
        ("speed_uncertainty_kmh", "7.5"),
    ],
)
def test_freeze_set03_calibration_hash_binds_calibration_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    value: str,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(first_root, profile, profile_index=profile_index)
        _write_profile_run(second_root, profile, profile_index=profile_index)
    changed_run = second_root / "kalman"
    _replace_csv_value(changed_run / "match_results.csv", field_name, value)
    _refresh_output_hash(changed_run, "match_results.csv")
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    first = command.freeze_set03_calibration(first_root, tmp_path / "first.yaml")
    second = command.freeze_set03_calibration(second_root, tmp_path / "second.yaml")

    assert (
        second.profiles["kalman"].input_sha256
        != first.profiles["kalman"].input_sha256
    )


def test_freeze_set03_calibration_hash_binds_common_cohort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    for profile_index, profile in enumerate(_PROFILES):
        first_run = _write_profile_run(first_root, profile, profile_index=profile_index)
        second_run = _write_profile_run(second_root, profile, profile_index=profile_index)
        for run_dir in (first_run, second_run):
            _append_measurement(
                run_dir,
                profile,
                measurement_id="measurement-extra",
                frame_index=10,
                predicted_speed_kmh=65.0 + profile_index,
            )
        first_match_path = first_run / "match_results.csv"
        first_matches = [
            match
            for match in load_match_results_csv(first_match_path)
            if match.measurement_id != "measurement-extra"
        ]
        with first_match_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(first_matches[0])))
            writer.writeheader()
            writer.writerows(asdict(match) for match in first_matches)
        _refresh_output_hash(first_run, "match_results.csv")
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])
    assert all(
        sha256_file(first_root / profile / "truth_events.csv")
        == sha256_file(second_root / profile / "truth_events.csv")
        for profile in _PROFILES
    )

    first = command.freeze_set03_calibration(first_root, tmp_path / "first.yaml")
    second = command.freeze_set03_calibration(second_root, tmp_path / "second.yaml")

    assert all(
        second.profiles[profile].input_sha256 != first.profiles[profile].input_sha256
        for profile in _PROFILES
    )


def test_freeze_set03_calibration_rejects_restored_run_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    live_full = run_root / "full"
    malicious_root = tmp_path / "malicious"
    malicious_full = _write_profile_run(malicious_root, "full", profile_index=48)
    backup_full = tmp_path / "full-backup"
    original_copytree = shutil.copytree
    original_load_matches = command.load_match_results_csv
    swapped = False

    def swap_in_malicious() -> None:
        nonlocal swapped
        live_full.rename(backup_full)
        malicious_full.rename(live_full)
        swapped = True

    def restore_original() -> None:
        nonlocal swapped
        live_full.rename(malicious_full)
        backup_full.rename(live_full)
        swapped = False

    def attack_copytree(src: Path, dst: Path, **kwargs: Any) -> Path:
        if Path(src) != live_full:
            return original_copytree(src, dst, **kwargs)
        swap_in_malicious()
        try:
            return original_copytree(src, dst, **kwargs)
        finally:
            restore_original()

    def attack_verify(run_dir: Path, **_kwargs: object) -> list[str]:
        if run_dir == live_full:
            swap_in_malicious()
        return []

    def attack_load_matches(path: Path) -> list[SpeedGroundTruthMatch]:
        try:
            return original_load_matches(path)
        finally:
            if path == live_full / "match_results.csv" and swapped:
                restore_original()

    monkeypatch.setattr(shutil, "copytree", attack_copytree)
    monkeypatch.setattr(command, "verify_run", attack_verify)
    monkeypatch.setattr(command, "load_match_results_csv", attack_load_matches)
    output_path = tmp_path / "frozen_run_index.yaml"

    try:
        index = command.freeze_set03_calibration(run_root, output_path)
    except ValueError as exc:
        assert "changed while snapshotting" in str(exc)
    else:
        assert index.profiles["full"].calibration.p50_radius < 20.0, (
            "A->B->A replacement froze the malicious P50"
        )

    assert live_full.is_dir()
    assert malicious_full.is_dir()


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("frame_start", "10"),
        ("frame_end", "40"),
        ("anchor_bbox_xyxy", "[1.0,2.0,11.0,12.0]"),
        ("source", "changed-source"),
        ("confidence", "0.5"),
    ],
)
def test_freeze_set03_calibration_rejects_truth_window_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    value: str,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    run_dir = run_root / "kalman"
    truth_path = run_dir / "truth_events.csv"
    _replace_csv_value(truth_path, field_name, value)
    _refresh_output_hash(run_dir, "truth_events.csv")
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    with pytest.raises(ValueError, match="truth identity"):
        command.freeze_set03_calibration(run_root, tmp_path / "frozen_run_index.yaml")


def test_freeze_set03_calibration_rejects_synchronized_truth_timestamp_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    run_dir = run_root / "kalman"
    _replace_csv_value(run_dir / "truth_events.csv", "timestamp_s", "0.25")
    _replace_csv_value(run_dir / "match_results.csv", "truth_crossing_time_s", "0.25")
    _refresh_output_hash(run_dir, "truth_events.csv")
    _refresh_output_hash(run_dir, "match_results.csv")
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    with pytest.raises(ValueError, match="truth identity"):
        command.freeze_set03_calibration(run_root, tmp_path / "frozen_run_index.yaml")


def test_freeze_set03_calibration_rejects_nonempty_formal_verification_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    manifest_path = run_root / "kalman" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["formal_verification_errors"] = ["forced failure"]
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    with pytest.raises(ValueError, match="formal_verification_errors"):
        command.freeze_set03_calibration(run_root, tmp_path / "frozen_run_index.yaml")


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("experiment_profile", "full", "experiment_profile"),
        ("observation_cache_hash", "4" * 64, "observation_cache_hash"),
        ("association_hash", "4" * 64, "association_hash"),
        ("model_weights_hash", "4" * 64, "model_weights_hash"),
        ("configuration_hash", "4" * 64, "configuration_hash"),
    ],
)
def test_freeze_set03_calibration_rejects_profile_or_provenance_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    value: str,
    message: str,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    manifest_path = run_root / "kalman" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field_name] = value
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    with pytest.raises(ValueError, match=message):
        command.freeze_set03_calibration(
            run_root,
            tmp_path / "frozen_run_index.yaml",
        )


@pytest.mark.parametrize(
    ("target", "value", "message"),
    [
        (("formal",), False, "formal"),
        (("formal_finalized",), False, "formal_finalized"),
        (("formal_status",), "invalid", "formal_status"),
        (("dataset_split",), "dev", "dataset_split"),
        (("configuration", "dataset_id"), "other", "dataset_id"),
        (("configuration", "dataset_split"), "dev", "dataset_split"),
        (("configuration", "input_mode"), "point", "input_mode"),
    ],
)
def test_freeze_set03_calibration_requires_verified_utfpr_validation_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: tuple[str, ...],
    value: object,
    message: str,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    manifest_path = run_root / "kalman" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(target) == 1:
        manifest[target[0]] = value
    else:
        manifest[target[0]][target[1]] = value
        manifest["configuration_hash"] = canonical_hash(manifest["configuration"])
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    with pytest.raises(ValueError, match=message):
        command.freeze_set03_calibration(
            run_root,
            tmp_path / "frozen_run_index.yaml",
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("observation_cache_hash", None),
        ("association_hash", ""),
        ("model_weights_hash", "A" * 64),
    ],
)
def test_freeze_set03_calibration_rejects_shared_invalid_sha256_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    value: object,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        run_dir = _write_profile_run(run_root, profile, profile_index=profile_index)
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest[field_name] = value
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    with pytest.raises(ValueError, match=field_name):
        command.freeze_set03_calibration(
            run_root,
            tmp_path / "frozen_run_index.yaml",
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("tracker_id", "999"),
        ("truth_frame_index", "1"),
        ("gt_speed_kmh", "99.0"),
        ("lane_id", "other"),
        ("class_name", "truck"),
        ("eligible_group", "Set01"),
    ],
)
def test_freeze_set03_calibration_rejects_common_truth_identity_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    value: str,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    run_dir = run_root / "kalman"
    match_path = run_dir / "match_results.csv"
    with match_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0][field_name] = value
    with match_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["output_file_hashes"]["match_results.csv"] = sha256_file(match_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    with pytest.raises(ValueError, match="truth identity"):
        command.freeze_set03_calibration(
            run_root,
            tmp_path / "frozen_run_index.yaml",
        )


def test_freeze_set03_calibration_rejects_shared_non_set03_truth_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        run_dir = _write_profile_run(run_root, profile, profile_index=profile_index)
        match_path = run_dir / "match_results.csv"
        with match_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row["eligible_group"] = "Set01"
        with match_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["output_file_hashes"]["match_results.csv"] = sha256_file(match_path)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    with pytest.raises(ValueError, match="eligible_group"):
        command.freeze_set03_calibration(
            run_root,
            tmp_path / "frozen_run_index.yaml",
        )


def test_freeze_set03_calibration_cli_records_frozen_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])
    output_path = tmp_path / "frozen_run_index.yaml"

    command.main(["--run-root", str(run_root), "--output", str(output_path)])

    output = capsys.readouterr().out
    assert f"frozen: {output_path}" in output
    assert "contract_sha256:" in output
    assert "source_sha256:" in output


@pytest.mark.parametrize("existing_kind", ["file", "directory", "symlink"])
def test_freeze_set03_calibration_never_replaces_existing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing_kind: str,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])
    output_path = tmp_path / "frozen_run_index.yaml"
    target_path = tmp_path / "symlink-target"
    if existing_kind == "file":
        output_path.write_text("existing-file", encoding="utf-8")
    elif existing_kind == "directory":
        output_path.mkdir()
        (output_path / "sentinel").write_text("existing-directory", encoding="utf-8")
    else:
        target_path.write_text("existing-symlink-target", encoding="utf-8")
        output_path.symlink_to(target_path)

    with pytest.raises(FileExistsError):
        command.freeze_set03_calibration(run_root, output_path)

    if existing_kind == "file":
        assert output_path.read_text(encoding="utf-8") == "existing-file"
    elif existing_kind == "directory":
        assert (output_path / "sentinel").read_text(encoding="utf-8") == "existing-directory"
    else:
        assert output_path.is_symlink()
        assert target_path.read_text(encoding="utf-8") == "existing-symlink-target"
    assert not (tmp_path / ".frozen_run_index.yaml.part").exists()


def test_freeze_set03_calibration_rejects_symlink_output_parent_before_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    real_parent = tmp_path / "real-output"
    real_parent.mkdir()
    symlink_parent = tmp_path / "linked-output"
    symlink_parent.symlink_to(real_parent, target_is_directory=True)
    output_path = symlink_parent / "frozen_run_index.yaml"
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    with pytest.raises(ValueError, match="symbolic link"):
        command.freeze_set03_calibration(run_root, output_path)

    assert not output_path.exists()
    assert not (real_parent / output_path.name).exists()


def test_freeze_set03_calibration_does_not_publish_replaced_staging_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    original_rename = command.rename_directory_noreplace

    def replace_staging(source: Path, destination: Path) -> None:
        source.unlink()
        source.write_text("attacker: true\n", encoding="utf-8")
        original_rename(source, destination)

    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(command, "rename_directory_noreplace", replace_staging)
    output_path = tmp_path / "frozen_run_index.yaml"

    with pytest.raises(ValueError, match="staging file changed"):
        command.freeze_set03_calibration(run_root, output_path)

    assert not output_path.exists()


def test_freeze_set03_calibration_rejects_same_inode_staging_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    original_rename = command.rename_directory_noreplace

    def tamper_staging(source: Path, destination: Path) -> None:
        original_stat = source.stat()
        original = source.read_text(encoding="utf-8")
        payload = command.yaml.safe_load(original)
        contract = payload["frozen_contract"]
        contract["profiles"]["full"]["calibration"]["p50_radius"] = 5.1
        payload["contract_sha256"] = canonical_hash(contract)
        attacker = command.yaml.safe_dump(payload, sort_keys=False)
        assert len(attacker.encode("utf-8")) == len(original.encode("utf-8"))
        source.write_text(attacker, encoding="utf-8")
        os.utime(
            source,
            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
        )
        original_rename(source, destination)

    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(command, "rename_directory_noreplace", tamper_staging)
    output_path = tmp_path / "frozen_run_index.yaml"

    with pytest.raises(ValueError, match="staging file changed"):
        command.freeze_set03_calibration(run_root, output_path)

    assert not output_path.exists()


def test_freeze_set03_calibration_only_cleans_its_own_staging_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    replaced_staging: list[Path] = []

    def competing_writer(source: Path, destination: Path) -> None:
        source.unlink()
        source.write_text("other-writer\n", encoding="utf-8")
        replaced_staging.append(source)
        raise FileExistsError(destination)

    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(command, "rename_directory_noreplace", competing_writer)

    with pytest.raises(FileExistsError):
        command.freeze_set03_calibration(run_root, tmp_path / "frozen_run_index.yaml")

    assert len(replaced_staging) == 1
    assert replaced_staging[0].read_text(encoding="utf-8") == "other-writer\n"


@pytest.mark.parametrize("symlink_kind", ["root", "internal"])
def test_freeze_set03_calibration_rejects_source_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    symlink_kind: str,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    if symlink_kind == "root":
        real_run = tmp_path / "real-full"
        (run_root / "full").rename(real_run)
        (run_root / "full").symlink_to(real_run, target_is_directory=True)
    else:
        external = tmp_path / "external.txt"
        external.write_text("external", encoding="utf-8")
        (run_root / "full" / "escape").symlink_to(external)
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    with pytest.raises(ValueError, match="symlink"):
        command.freeze_set03_calibration(run_root, tmp_path / "frozen_run_index.yaml")


def test_freeze_set03_calibration_cleans_private_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    snapshot_parent = tmp_path / "snapshots"
    snapshot_parent.mkdir()
    created: list[Path] = []
    original_temporary_directory = tempfile.TemporaryDirectory

    def tracked_temporary_directory(
        *args: Any,
        **kwargs: Any,
    ) -> tempfile.TemporaryDirectory[str]:
        kwargs["dir"] = snapshot_parent
        directory = original_temporary_directory(*args, **kwargs)
        created.append(Path(directory.name))
        return directory

    monkeypatch.setattr(tempfile, "TemporaryDirectory", tracked_temporary_directory)
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    command.freeze_set03_calibration(run_root, tmp_path / "frozen_run_index.yaml")

    assert len(created) == len(_PROFILES)
    assert all(not path.exists() for path in created)


def test_freeze_set03_calibration_uses_common_matched_intersection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        run_dir = _write_profile_run(run_root, profile, profile_index=profile_index)
        if profile != "full":
            _append_measurement(
                run_dir,
                profile,
                measurement_id="measurement-missing-full",
                frame_index=3_618,
                predicted_speed_kmh=65.0 + profile_index,
            )
    _append_measurement(
        run_root / "full",
        "full",
        measurement_id="measurement-extra-full",
        frame_index=5_427,
        predicted_speed_kmh=67.0,
    )
    monkeypatch.setattr(command, "verify_run", lambda *_args, **_kwargs: [])

    index = command.freeze_set03_calibration(run_root, tmp_path / "frozen_run_index.yaml")

    assert {profile.sample_count for profile in index.profiles.values()} == {2}


def test_freeze_set03_calibration_rejects_source_run_verification_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import freeze_set03_calibration as command

    run_root = tmp_path / "runs"
    for profile_index, profile in enumerate(_PROFILES):
        _write_profile_run(run_root, profile, profile_index=profile_index)
    calls: list[tuple[Path, bool, bool]] = []

    def reject_source_run(
        run_dir: Path,
        *,
        require_clean: bool,
        require_formal: bool,
    ) -> list[str]:
        calls.append((run_dir, require_clean, require_formal))
        return ["hash mismatch: match_results.csv"]

    monkeypatch.setattr(command, "verify_run", reject_source_run)
    output_path = tmp_path / "frozen_run_index.yaml"

    with pytest.raises(ValueError, match="hash mismatch: match_results.csv"):
        command.freeze_set03_calibration(run_root, output_path)

    assert len(calls) == 1
    snapshot_run, require_clean, require_formal = calls[0]
    assert snapshot_run != run_root / "baseline_regression"
    assert snapshot_run.name == "run"
    assert (require_clean, require_formal) == (True, True)
    assert not snapshot_run.exists()
    assert not output_path.exists()


def _write_profile_run(run_root: Path, profile: str, *, profile_index: int) -> Path:
    run_dir = run_root / profile
    run_dir.mkdir(parents=True)
    matches = [
        _match(
            run_id=f"set03-{profile}",
            measurement_id="measurement-000",
            truth_frame_index=0,
            predicted_speed_kmh=61.0 + profile_index,
        ),
        _match(
            run_id=f"set03-{profile}",
            measurement_id="measurement-060",
            truth_frame_index=1_809,
            predicted_speed_kmh=63.0 + profile_index,
        ),
    ]
    truth_path = run_dir / "truth_events.csv"
    write_truth_events_csv(truth_path, [_truth(match) for match in matches])
    match_path = run_dir / "match_results.csv"
    rows = [asdict(match) for match in matches]
    with match_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    configuration = {
        "dataset_id": "utfpr",
        "dataset_split": "validation",
        "input_mode": "interval_association",
    }
    manifest = {
        "run_id": f"set03-{profile}",
        "dataset_split": "validation",
        "experiment_profile": profile,
        "formal": True,
        "formal_finalized": True,
        "formal_status": "verified",
        "formal_verification_errors": [],
        "configuration": configuration,
        "configuration_hash": canonical_hash(configuration),
        "output_file_hashes": {
            "match_results.csv": sha256_file(match_path),
            "truth_events.csv": sha256_file(truth_path),
        },
        **_STABLE_PROVENANCE,
        **_SHARED_HASHES,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return run_dir


def _match(
    *,
    run_id: str,
    measurement_id: str,
    truth_frame_index: int,
    predicted_speed_kmh: float,
) -> SpeedGroundTruthMatch:
    return SpeedGroundTruthMatch(
        run_id=run_id,
        status=MatchStatus.MATCHED,
        clip="Set03_video01.h264",
        camera_id="utfpr-Set03",
        measurement_line="inductive_loop_window",
        measurement_id=measurement_id,
        tracker_id=truth_frame_index + 1,
        gt_speed_kmh=60.0,
        predicted_speed_kmh=predicted_speed_kmh,
        class_name="car",
        lane_id="1",
        truth_frame_index=truth_frame_index,
        speed_uncertainty_kmh=1.0,
        eligible_group="Set03",
    )


def _truth(match: SpeedGroundTruthMatch) -> SpeedGroundTruthEvent:
    assert match.measurement_id is not None
    assert match.gt_speed_kmh is not None
    assert match.truth_frame_index is not None
    return SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip=match.clip,
        camera_id=match.camera_id,
        measurement_id=match.measurement_id,
        measurement_line=match.measurement_line,
        gt_speed_kmh=match.gt_speed_kmh,
        source="utfpr-test-fixture",
        frame_index=match.truth_frame_index,
        lane_id=match.lane_id,
        class_name=match.class_name or "vehicle",
        frame_start=max(0, match.truth_frame_index - 10),
        frame_end=match.truth_frame_index + 30,
        anchor_bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        eligible_group=match.eligible_group,
    )


def _replace_csv_value(path: Path, field_name: str, value: str) -> None:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0][field_name] = value
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _refresh_output_hash(run_dir: Path, name: str) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["output_file_hashes"][name] = sha256_file(run_dir / name)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _append_measurement(
    run_dir: Path,
    profile: str,
    *,
    measurement_id: str,
    frame_index: int,
    predicted_speed_kmh: float,
) -> None:
    match = _match(
        run_id=f"set03-{profile}",
        measurement_id=measurement_id,
        truth_frame_index=frame_index,
        predicted_speed_kmh=predicted_speed_kmh,
    )
    match_path = run_dir / "match_results.csv"
    matches = load_match_results_csv(match_path)
    rows = [asdict(item) for item in [*matches, match]]
    with match_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    truth_path = run_dir / "truth_events.csv"
    write_truth_events_csv(truth_path, [*load_truth_events_csv(truth_path), _truth(match)])
    _refresh_output_hash(run_dir, "match_results.csv")
    _refresh_output_hash(run_dir, "truth_events.csv")


def _expected_input_hash(run_root: Path, profile: str) -> str:
    run_dir = run_root / profile
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    matches = sorted(
        load_match_results_csv(run_dir / "match_results.csv"),
        key=lambda row: (row.clip, row.camera_id, row.measurement_id or ""),
    )
    return canonical_hash(
        {
            "profile": profile,
            "fps": 30.15,
            "validation_block_seconds": 60,
            "provenance": {
                field: manifest.get(field)
                for field in (
                    "git_commit",
                    "dependency_lock_hash",
                    "model_name",
                    "model_weights_hash",
                    "dataset_file_hashes",
                    "observation_cache_hashes",
                    "observation_cache_hash",
                    "association_hashes",
                    "association_hash",
                    "configuration_hash",
                    "formal_protocol_hash",
                    "statistical_protocol_hash",
                    "metric_admission_contract_hash",
                    "acceptance_policy_hash",
                )
            },
            "truth_events_sha256": sha256_file(run_dir / "truth_events.csv"),
            "samples": [
                {
                    "clip": row.clip,
                    "camera_id": row.camera_id,
                    "measurement_id": row.measurement_id,
                    "truth_frame_index": row.truth_frame_index,
                    "gt_speed_kmh": row.gt_speed_kmh,
                    "predicted_speed_kmh": row.predicted_speed_kmh,
                    "speed_uncertainty_kmh": row.speed_uncertainty_kmh,
                }
                for row in matches
            ],
        }
    )
