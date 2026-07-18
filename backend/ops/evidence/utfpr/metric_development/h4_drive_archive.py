from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeGuard

_RUN_COMMIT = "b8923d4e2ff776eac2da8e40bfd8db2733bab021"
_H4_OUTPUT_DIR = Path("data/outputs/evidence/utfpr/set01_kalman_constant_acceleration_v1")
_LINEAGE_AUDIT_DIR = Path("data/outputs/evidence/utfpr/set01_h4_lineage_audit_gate0_v1")
_H4_MANIFEST_SHA256 = "436097721de05f62424e4983583906e2ca8a1781f49b62700e10c036e1578a02"
_LINEAGE_MANIFEST_SHA256 = "26215f17bedbb2f69a86026a20376a2bb4ed7b09bc96f4a8d8a08e58e5ad6945"
_H4_OUTPUT_FILES = frozenset(
    {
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
    }
)
_CONFIG_PATH = Path("data/tests/utfpr_set01_kalman_constant_acceleration_v1.yaml")
_H2_SIGNATURE_PATH = Path("data/tests/utfpr_h2_control_signatures_v1.json")
_FROZEN_SUPPORT_HASHES = {
    Path(
        "docs/superpowers/evidence/2026-07-18-utfpr-kalman-constant-acceleration-preregistration.md"
    ): "4ead3475184081b3c37f9c19a4920c3ee48726d8d739f9d8ae04c0a7ed01c03e",
    Path(
        "docs/superpowers/evidence/2026-07-18-utfpr-kalman-constant-acceleration-result.md"
    ): "e78b3fd568198b3bd71806be11d6418b872675fa20965c3e13551ede3d43d78f",
    Path(
        "docs/superpowers/evidence/artifacts/utfpr_h4_root_cause_audit_v1.json"
    ): "ddd17c445b3ba5265a1796c8d25c52dd8389cd4d58a1683a5004088d81a0e3c6",
}
_SUPPORT_FILES = (_CONFIG_PATH, _H2_SIGNATURE_PATH, *_FROZEN_SUPPORT_HASHES)


def build_archive(repo_root: Path, output_dir: Path) -> dict[str, object]:
    repo_root = repo_root.resolve(strict=True)
    manifest_path = repo_root / _H4_OUTPUT_DIR / "manifest.json"
    lineage_manifest_path = repo_root / _LINEAGE_AUDIT_DIR / "manifest.json"
    lineage_records_path = repo_root / _LINEAGE_AUDIT_DIR / "lineage_records.jsonl"
    member_paths = {
        manifest_path,
        lineage_manifest_path,
        lineage_records_path,
        *(repo_root / _H4_OUTPUT_DIR / name for name in _H4_OUTPUT_FILES),
        *(repo_root / path for path in _SUPPORT_FILES),
    }
    safe_paths = {path: _safe_regular_file(repo_root, path) for path in member_paths}

    manifest_sha256 = _sha256_file(safe_paths[manifest_path])
    if manifest_sha256 != _H4_MANIFEST_SHA256:
        raise ValueError("H4 manifest hash differs from the frozen run")
    manifest = _load_object(safe_paths[manifest_path], "H4 manifest")
    if manifest.get("git_commit") != _RUN_COMMIT or manifest.get("git_dirty") is not False:
        raise ValueError("H4 manifest provenance differs from the frozen run")
    output_hashes = manifest.get("output_hashes")
    if not isinstance(output_hashes, Mapping) or set(output_hashes) != _H4_OUTPUT_FILES:
        raise ValueError("H4 manifest must bind the exact frozen 10-file set")
    config_sha256 = manifest.get("config_sha256")
    h2_signature_sha256 = manifest.get("h2_control_signatures_sha256")
    if not _is_sha256(config_sha256) or not _is_sha256(h2_signature_sha256):
        raise ValueError("H4 manifest lacks frozen config or H2 signature hashes")

    expected_hashes = {safe_paths[manifest_path]: _H4_MANIFEST_SHA256}
    for name, expected_sha256 in output_hashes.items():
        if not isinstance(name, str) or not _is_sha256(expected_sha256):
            raise ValueError("H4 manifest contains an invalid output hash entry")
        expected_hashes[safe_paths[repo_root / _H4_OUTPUT_DIR / name]] = expected_sha256

    actual_lineage_manifest_sha256 = _sha256_file(safe_paths[lineage_manifest_path])
    if actual_lineage_manifest_sha256 != _LINEAGE_MANIFEST_SHA256:
        raise ValueError("H4 lineage audit manifest hash differs from the frozen audit")
    lineage_manifest = _load_object(
        safe_paths[lineage_manifest_path],
        "H4 lineage audit manifest",
    )
    if (
        lineage_manifest.get("source_manifest_sha256") != manifest_sha256
        or lineage_manifest.get("source_outputs_reproduced") is not True
    ):
        raise ValueError("H4 lineage audit does not reproduce the frozen run")
    lineage_records_sha256 = lineage_manifest.get("lineage_records_sha256")
    if not _is_sha256(lineage_records_sha256):
        raise ValueError("H4 lineage audit manifest lacks a valid lineage records hash")
    if _sha256_file(safe_paths[lineage_records_path]) != lineage_records_sha256:
        raise ValueError("H4 lineage records hash mismatch")
    expected_hashes[safe_paths[lineage_manifest_path]] = _LINEAGE_MANIFEST_SHA256
    expected_hashes[safe_paths[lineage_records_path]] = lineage_records_sha256
    expected_hashes[safe_paths[repo_root / _CONFIG_PATH]] = config_sha256
    expected_hashes[safe_paths[repo_root / _H2_SIGNATURE_PATH]] = h2_signature_sha256
    expected_hashes.update(
        (safe_paths[repo_root / path], sha256) for path, sha256 in _FROZEN_SUPPORT_HASHES.items()
    )

    entries = [
        _file_record(repo_root, path, expected_sha256)
        for path, expected_sha256 in expected_hashes.items()
    ]
    entries.sort(key=lambda entry: str(entry["path"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = output_dir.resolve(strict=True)
    with tempfile.NamedTemporaryFile(
        prefix=".utfpr-h4-",
        suffix=".zip",
        dir=output_dir,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        _write_archive(repo_root, temporary_path, entries)
        archive_sha256 = _sha256_file(temporary_path)
        content_addressed_name = f"utfpr_h4_drive_archive_v1_{archive_sha256}.zip"
        archive_path = output_dir / content_addressed_name
        try:
            os.link(temporary_path, archive_path)
        except FileExistsError:
            existing = _safe_regular_file(output_dir, archive_path)
            if _sha256_file(existing) != archive_sha256:
                raise ValueError(
                    "existing content-addressed H4 archive has the wrong hash"
                ) from None
        size = archive_path.stat().st_size
    finally:
        temporary_path.unlink(missing_ok=True)
    return {
        "archive_path": str(archive_path),
        "archive_sha256": archive_sha256,
        "size": size,
        "content_addressed_name": content_addressed_name,
        "members": entries,
    }


def _write_archive(
    repo_root: Path,
    destination: Path,
    entries: list[dict[str, object]],
) -> None:
    with zipfile.ZipFile(
        destination,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for entry in entries:
            relative_path = str(entry["path"])
            content = (repo_root / relative_path).read_bytes()
            if hashlib.sha256(content).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"archive member changed while packing: {relative_path}")
            info = zipfile.ZipInfo(relative_path, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(
                info,
                content,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )


def _file_record(
    repo_root: Path,
    path: Path,
    expected_sha256: str,
) -> dict[str, object]:
    relative_path = path.relative_to(repo_root)
    sha256 = _sha256_file(path)
    if sha256 != expected_sha256:
        if path.name == "lineage_records.jsonl":
            raise ValueError("H4 lineage records hash mismatch")
        if path.parent == repo_root / _H4_OUTPUT_DIR:
            raise ValueError(f"H4 output hash mismatch: {relative_path.as_posix()}")
        raise ValueError(f"H4 archive member hash mismatch: {relative_path.as_posix()}")
    return {
        "path": relative_path.as_posix(),
        "sha256": sha256,
        "size": path.stat().st_size,
    }


def _safe_regular_file(root: Path, path: Path) -> Path:
    try:
        relative_path = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"H4 archive member is outside the trusted root: {path}") from exc
    current = root
    try:
        for part in relative_path.parts:
            current = current / part
            mode = current.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ValueError(f"H4 archive member must be a regular non-symlink file: {path}")
    except FileNotFoundError as exc:
        raise ValueError(f"H4 archive member is missing: {path}") from exc
    if not stat.S_ISREG(mode):
        raise ValueError(f"H4 archive member must be a regular non-symlink file: {path}")
    return path


def _load_object(path: Path, label: str) -> Mapping[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is unreadable") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the frozen UTFPR H4 Drive archive")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build_archive(args.repo_root, args.output_dir)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
