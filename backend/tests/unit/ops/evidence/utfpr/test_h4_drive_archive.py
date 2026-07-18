from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
from ops.evidence.utfpr.metric_development import h4_drive_archive
from ops.evidence.utfpr.metric_development.h4_drive_archive import build_archive

_OUTPUT_FILES = (
    "block_metrics.json",
    "candidate_metrics.json",
    "ledger.json",
    "lineage_audit.json",
    "nis_post_gate.json",
    "nis_pre_gate.json",
    "predictions.jsonl",
    "stratified_metrics.json",
    "structure_queue.json",
    "uncertainty_calibration.json",
)


def _write(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _repository(repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> set[str]:
    support_files = {
        "data/tests/utfpr_set01_kalman_constant_acceleration_v1.yaml",
        "data/tests/utfpr_h2_control_signatures_v1.json",
        "docs/superpowers/evidence/2026-07-18-utfpr-kalman-constant-acceleration-preregistration.md",
        "docs/superpowers/evidence/2026-07-18-utfpr-kalman-constant-acceleration-result.md",
        "docs/superpowers/evidence/artifacts/utfpr_h4_root_cause_audit_v1.json",
    }
    support_hashes = {
        relative_path: _write(repo_root / relative_path, relative_path.encode())
        for relative_path in support_files
    }
    output_dir = repo_root / "data/outputs/evidence/utfpr/set01_kalman_constant_acceleration_v1"
    output_hashes = {
        name: _write(output_dir / name, str(index).encode())
        for index, name in enumerate(_OUTPUT_FILES)
    }
    manifest = {
        "git_commit": "b8923d4e2ff776eac2da8e40bfd8db2733bab021",
        "git_dirty": False,
        "output_hashes": output_hashes,
        "config_sha256": support_hashes[
            "data/tests/utfpr_set01_kalman_constant_acceleration_v1.yaml"
        ],
        "h2_control_signatures_sha256": support_hashes[
            "data/tests/utfpr_h2_control_signatures_v1.json"
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_sha256 = _write(manifest_path, json.dumps(manifest).encode())

    lineage_dir = repo_root / "data/outputs/evidence/utfpr/set01_h4_lineage_audit_gate0_v1"
    lineage_records_sha256 = _write(lineage_dir / "lineage_records.jsonl", b"{}\n")
    lineage_manifest = {
        "source_manifest_sha256": manifest_sha256,
        "source_outputs_reproduced": True,
        "lineage_records_sha256": lineage_records_sha256,
    }
    lineage_manifest_sha256 = _write(
        lineage_dir / "manifest.json", json.dumps(lineage_manifest).encode()
    )
    monkeypatch.setattr(h4_drive_archive, "_H4_MANIFEST_SHA256", manifest_sha256)
    monkeypatch.setattr(
        h4_drive_archive,
        "_LINEAGE_MANIFEST_SHA256",
        lineage_manifest_sha256,
    )
    monkeypatch.setattr(
        h4_drive_archive,
        "_FROZEN_SUPPORT_HASHES",
        {
            Path(relative_path): sha256
            for relative_path, sha256 in support_hashes.items()
            if relative_path
            not in {
                "data/tests/utfpr_set01_kalman_constant_acceleration_v1.yaml",
                "data/tests/utfpr_h2_control_signatures_v1.json",
            }
        },
    )

    return {
        *(f"{output_dir.relative_to(repo_root).as_posix()}/{name}" for name in output_hashes),
        f"{output_dir.relative_to(repo_root).as_posix()}/manifest.json",
        "data/outputs/evidence/utfpr/set01_h4_lineage_audit_gate0_v1/manifest.json",
        "data/outputs/evidence/utfpr/set01_h4_lineage_audit_gate0_v1/lineage_records.jsonl",
        *support_files,
    }


def test_h4_archive_is_manifest_driven_deterministic_and_hash_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    expected_members = _repository(repo_root, monkeypatch)

    first = build_archive(repo_root, tmp_path / "first")
    second = build_archive(repo_root, tmp_path / "second")
    first_path = Path(str(first["archive_path"]))
    second_path = Path(str(second["archive_path"]))

    assert first_path.read_bytes() == second_path.read_bytes()
    assert set(first) == {
        "archive_path",
        "archive_sha256",
        "size",
        "content_addressed_name",
        "members",
    }
    assert first_path.name == first["content_addressed_name"]
    assert first_path.name == f"utfpr_h4_drive_archive_v1_{first['archive_sha256']}.zip"
    assert first_path.stat().st_size == first["size"]
    assert {entry["path"] for entry in first["members"]} == expected_members
    assert first["members"] == second["members"]
    with zipfile.ZipFile(first_path) as archive:
        assert set(archive.namelist()) == expected_members

    output = (
        repo_root
        / "data/outputs/evidence/utfpr/set01_kalman_constant_acceleration_v1/block_metrics.json"
    )
    output.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="H4 output hash mismatch"):
        build_archive(repo_root, tmp_path / "tampered")


def test_h4_archive_rejects_output_name_set_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    _repository(repo_root, monkeypatch)
    manifest_path = (
        repo_root
        / "data/outputs/evidence/utfpr/set01_kalman_constant_acceleration_v1/manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    manifest["output_hashes"]["unexpected.json"] = manifest["output_hashes"].pop(
        "block_metrics.json"
    )
    tampered_manifest_sha256 = _write(manifest_path, json.dumps(manifest).encode())
    monkeypatch.setattr(
        h4_drive_archive,
        "_H4_MANIFEST_SHA256",
        tampered_manifest_sha256,
    )

    with pytest.raises(ValueError, match="exact frozen 10-file set"):
        build_archive(repo_root, tmp_path / "archive")


def test_h4_archive_rejects_lineage_record_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    _repository(repo_root, monkeypatch)
    lineage_records = (
        repo_root
        / "data/outputs/evidence/utfpr/set01_h4_lineage_audit_gate0_v1/lineage_records.jsonl"
    )
    lineage_records.write_bytes(b"tampered\n")

    with pytest.raises(ValueError, match="lineage records hash mismatch"):
        build_archive(repo_root, tmp_path / "archive")


def test_h4_archive_rejects_symlink_before_reading_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    _repository(repo_root, monkeypatch)
    manifest_path = (
        repo_root
        / "data/outputs/evidence/utfpr/set01_kalman_constant_acceleration_v1/manifest.json"
    )
    manifest_path.write_text("not json")
    support_path = repo_root / "data/tests/utfpr_h2_control_signatures_v1.json"
    outside = _write(tmp_path / "outside.json", b"private")
    support_path.unlink()
    support_path.symlink_to(tmp_path / "outside.json")
    assert outside

    with pytest.raises(ValueError, match="regular non-symlink file"):
        build_archive(repo_root, tmp_path / "archive")


def test_h4_archive_rejects_support_file_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    _repository(repo_root, monkeypatch)
    result_document = (
        repo_root
        / "docs/superpowers/evidence/2026-07-18-utfpr-kalman-constant-acceleration-result.md"
    )
    result_document.write_bytes(b"tampered")

    with pytest.raises(ValueError, match="archive member hash mismatch"):
        build_archive(repo_root, tmp_path / "archive")
