from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import zlib
from pathlib import Path
from types import MappingProxyType

import pytest
from ops.evidence.tumtraf_external_validation import axial_heading_provenance_preflight as preflight
from ops.evidence.tumtraf_external_validation.axial_heading_static_audit import (
    GeometryInventory,
    LookupInventoryRow,
    LookupRowId,
    OccupiedCellInventoryRow,
    OccupiedCellRowId,
    RawInventoryRow,
    RawRowId,
    TriangleInventoryRow,
    TriangleRowId,
)


def _object(git_dir: Path, kind: str, payload: bytes) -> str:
    raw = f"{kind} {len(payload)}\0".encode() + payload
    oid = hashlib.sha1(raw, usedforsecurity=False).hexdigest()
    path = git_dir / "objects" / oid[:2] / oid[2:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zlib.compress(raw))
    return oid


def _tree(git_dir: Path, entries: dict[str, tuple[str, str]]) -> str:
    payload = b"".join(
        mode.encode() + b" " + name.encode() + b"\0" + bytes.fromhex(oid)
        for name, (mode, oid) in sorted(entries.items())
    )
    return _object(git_dir, "tree", payload)


def _commit(git_dir: Path, files: dict[str, bytes]) -> str:
    nodes: dict[str, object] = {}
    for relative, source in files.items():
        current = nodes
        parts = relative.split("/")
        for part in parts[:-1]:
            current = current.setdefault(part, {})  # type: ignore[assignment]
        current[parts[-1]] = _object(git_dir, "blob", source)

    def write_tree(values: dict[str, object]) -> str:
        entries: dict[str, tuple[str, str]] = {}
        for name, value in values.items():
            entries[name] = (
                ("40000", write_tree(value)) if isinstance(value, dict) else ("100644", str(value))
            )
        return _tree(git_dir, entries)

    tree = write_tree(nodes)
    return _object(git_dir, "commit", f"tree {tree}\n\nfixture\n".encode())


def _sha(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def _access_audit(reviewed_commit: str, profile: bytes, log: bytes) -> dict[str, object]:
    return {
        "argv": [["/bin/cat", str(index)] for index in range(4)],
        "collector_argv": ["/usr/bin/log", "stream"],
        "collector_producer_scope": ["kernel", "sandboxd"],
        "collector_exit_code": 0,
        "collector_probe_argv": ["/bin/cat", "/etc/hosts"],
        "collector_probe_pid": 11,
        "collector_probe_exit_code": 1,
        "collector_probe_deny_observed": True,
        "collector_probe_excluded_from_formal_count": True,
        "capture_started_at_utc": "2026-07-22T00:00:00Z",
        "formal_window_started_at_utc": "2026-07-22T00:00:01Z",
        "formal_window_ended_at_utc": "2026-07-22T00:00:02Z",
        "capture_ended_at_utc": "2026-07-22T00:00:03Z",
        "formal_subject_pids": [12, 13, 14, 15],
        "raw_event_count": 1,
        "formal_attributed_deny_event_count": 0,
        "prior_inadmissible_attempts_disclosed": True,
        "prior_inadmissible_attempts_used_as_evidence": False,
        "cwd": "/synthetic/worktree",
        "reviewed_commit": reviewed_commit,
        "sandbox_profile_path": preflight._ACCESS_PROFILE_PATH,
        "sandbox_profile_size_bytes": len(profile),
        "sandbox_profile_sha256": _sha(profile),
        "allowed_roots": ["/", "/synthetic"],
        "denied_subpaths": ["/forbidden", "/private/tmp"],
        "subprocess_coverage": "file_and_path_operations_plus_all_child_processes",
        "combined_log_path": preflight._ACCESS_LOG_PATH,
        "combined_log_size_bytes": len(log),
        "combined_log_sha256": _sha(log),
        "forbidden_attempt_count": 0,
    }


def _gate_fixture(tmp_path: Path) -> tuple[Path, preflight.FrozenGateContract]:
    repo = tmp_path / "repo"
    git_dir = repo / ".git"
    git_dir.mkdir(parents=True)
    profile, log = b"profile", b'{"event":"allowed"}\n'
    invalidation = json.dumps(preflight._expected_v3_invalidation(), sort_keys=True).encode()
    artifacts = tuple(
        preflight.BlobSpec(path, len(source), _sha(source))
        for path, source in {
            "contract.yaml": b"contract",
            "literature.md": b"literature",
            "matrix.md": b"matrix",
            "preregistration.yaml": b"preregistration",
        }.items()
    )
    reviewed = _commit(
        git_dir,
        {
            item.path: source
            for item, source in zip(
                artifacts, (b"contract", b"literature", b"matrix", b"preregistration"), strict=True
            )
        },
    )
    access = _commit(
        git_dir,
        {preflight._ACCESS_PROFILE_PATH: profile, preflight._ACCESS_LOG_PATH: log},
    )
    contract = preflight.FrozenGateContract(
        gate_commit="",
        reviewed_commit=reviewed,
        access_audit_commit=access,
        invalidation=preflight.BlobSpec(
            preflight._V3_INVALIDATION_PATH, len(invalidation), _sha(invalidation)
        ),
        artifacts=artifacts,
        receipt=preflight.BlobSpec(preflight._RESEARCH_RECEIPT_PATH, 0, ""),
    )
    receipt = preflight._expected_research_receipt(contract, _access_audit(reviewed, profile, log))
    receipt_source = json.dumps(receipt, sort_keys=True).encode()
    gate = _commit(
        git_dir,
        {
            preflight._V3_INVALIDATION_PATH: invalidation,
            preflight._RESEARCH_RECEIPT_PATH: receipt_source,
        },
    )
    contract = preflight.FrozenGateContract(
        gate_commit=gate,
        reviewed_commit=reviewed,
        access_audit_commit=access,
        invalidation=contract.invalidation,
        artifacts=artifacts,
        receipt=preflight.BlobSpec(
            preflight._RESEARCH_RECEIPT_PATH, len(receipt_source), _sha(receipt_source)
        ),
    )
    return repo, contract


def test_loose_git_reader_validates_type_size_hash_and_rejects_missing(tmp_path: Path) -> None:
    repo, contract = _gate_fixture(tmp_path)
    objects = preflight._LooseGitObjects(repo)
    assert objects.blob_at(contract.gate_commit, preflight._V3_INVALIDATION_PATH).startswith(b"{")
    object_path = objects.objects_dir / contract.gate_commit[:2] / contract.gate_commit[2:]
    object_path.write_bytes(zlib.compress(b"commit 99\0short"))
    with pytest.raises(ValueError, match="hash"):
        objects.blob_at(contract.gate_commit, preflight._V3_INVALIDATION_PATH)
    bad_size = b"commit 99\0short"
    bad_size_oid = hashlib.sha1(bad_size, usedforsecurity=False).hexdigest()
    bad_size_path = objects.objects_dir / bad_size_oid[:2] / bad_size_oid[2:]
    bad_size_path.parent.mkdir(parents=True, exist_ok=True)
    bad_size_path.write_bytes(zlib.compress(bad_size))
    with pytest.raises(ValueError, match="size"):
        objects._read(bad_size_oid, "commit")
    object_path.unlink()
    with pytest.raises(ValueError, match="loose Git object"):
        objects.blob_at(contract.gate_commit, preflight._V3_INVALIDATION_PATH)


def test_loose_git_reader_rejects_alternates_and_symlink_tree_modes(tmp_path: Path) -> None:
    repo, _ = _gate_fixture(tmp_path)
    alternates = repo / ".git/objects/info/alternates"
    alternates.parent.mkdir(parents=True)
    alternates.write_text("/untrusted/objects\n")
    with pytest.raises(ValueError, match="alternates"):
        preflight._LooseGitObjects(repo)
    alternates.unlink()

    git_dir = repo / ".git"
    target = _object(git_dir, "blob", b"target")
    tree = _tree(git_dir, {"link": ("120000", target)})
    commit = _object(git_dir, "commit", f"tree {tree}\n\nfixture\n".encode())
    with pytest.raises(ValueError, match="symlink"):
        preflight._LooseGitObjects(repo).blob_at(commit, "link")


def test_gate_order_and_phase_one_success(tmp_path: Path) -> None:
    repo, contract = _gate_fixture(tmp_path)
    events: list[str] = []
    gate = preflight._load_v4_gate(repo, contract=contract, phase_event=events.append)
    assert events == list(preflight._PHASE_1_ORDER)
    assert gate.provenance_preflight_authorized is True
    assert gate.static_candidate_run_authorized is False


@pytest.mark.parametrize("operation", preflight.GUARDED_OPERATIONS)
def test_phase_one_drift_never_reaches_any_external_operation_or_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    repo, contract = _gate_fixture(tmp_path)
    contract = preflight.FrozenGateContract(
        **{
            **contract.__dict__,
            "invalidation": preflight.BlobSpec(
                contract.invalidation.path, contract.invalidation.size_bytes, "0" * 64
            ),
        }
    )
    calls: list[str] = []
    monkeypatch.setattr(preflight, "_verify_v4_dev_kit", lambda *_: calls.append(operation))
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: calls.append("subprocess"))
    with pytest.raises(ValueError, match="invalidation"):
        preflight._run_provenance_preflight(repo, tmp_path / "external", contract=contract)
    assert calls == []


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("review_status", "failed", "review"),
        ("authorization", {}, "authorization"),
        ("access_audit", {}, "access audit"),
        ("schema_version", True, "exact schema"),
    ],
)
def test_review_authorization_and_access_audit_drift_fail_closed(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    repo, contract = _gate_fixture(tmp_path)
    objects = preflight._LooseGitObjects(repo)
    source = objects.blob_at(contract.gate_commit, preflight._RESEARCH_RECEIPT_PATH)
    receipt = json.loads(source)
    receipt[field] = value
    mutated = json.dumps(receipt, sort_keys=True).encode()
    gate = _commit(
        repo / ".git",
        {
            preflight._V3_INVALIDATION_PATH: objects.blob_at(
                contract.gate_commit, preflight._V3_INVALIDATION_PATH
            ),
            preflight._RESEARCH_RECEIPT_PATH: mutated,
        },
    )
    changed = preflight.FrozenGateContract(
        **{
            **contract.__dict__,
            "gate_commit": gate,
            "receipt": preflight.BlobSpec(
                preflight._RESEARCH_RECEIPT_PATH, len(mutated), _sha(mutated)
            ),
        }
    )
    with pytest.raises(ValueError, match=message):
        preflight._load_v4_gate(repo, contract=changed)


def test_dev_kit_starts_after_gate_and_sources_are_rechecked_after_parser_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, contract = _gate_fixture(tmp_path)
    events: list[str] = []
    verified = object()

    def verify(_root: Path) -> object:
        events.append("verify")
        return verified

    def parse(value: object) -> object:
        assert value is verified
        events.append("parse")
        raise ValueError("parser failure")

    monkeypatch.setattr(preflight, "_verify_v4_dev_kit", verify)
    monkeypatch.setattr(preflight, "_load_v4_scene", parse)
    with pytest.raises(ValueError, match="parser failure"):
        preflight._run_provenance_preflight(repo, tmp_path / "dev-kit", contract=contract)
    assert events == ["verify", "parse", "verify"]


def _geometry() -> tuple[
    GeometryInventory, dict[TriangleRowId, tuple[preflight.AxisAttachment, ...]]
]:
    first_id = TriangleRowId("south1", 7, 0.0, 0, 0)
    second_id = TriangleRowId("south1", 8, 0.0, 0, 0)
    first_raw = RawRowId(first_id, 0, 0)
    second_raw = RawRowId(second_id, 0, 0)
    stencil = ((0, 0), (1, 1))
    geometry = GeometryInventory(
        triangle_rows=(
            TriangleInventoryRow(first_id, "rendered"),
            TriangleInventoryRow(second_id, "rendered"),
        ),
        raw_rows=(
            RawInventoryRow(first_raw, (0.0, 0.0), "defined", (0.2, 0.3, 0.5)),
            RawInventoryRow(second_raw, (0.0, 0.0), "defined", (0.2, 0.3, 0.5)),
        ),
        occupied_cell_rows=(
            OccupiedCellInventoryRow(OccupiedCellRowId("south1", 7, 0, 0)),
            OccupiedCellInventoryRow(OccupiedCellRowId("south1", 8, 0, 0)),
        ),
        lookup_rows=(
            LookupInventoryRow(LookupRowId("south1", 7, 0, 0), stencil),
            LookupInventoryRow(LookupRowId("south1", 8, 0, 0), stencil),
        ),
        identity_hashes=MappingProxyType({}),
        per_camera_counts=MappingProxyType({}),
        per_camera_hashes=MappingProxyType({}),
    )
    attachments = {
        row_id: tuple(
            preflight.axis_attachment(
                row_id.road_id, row_id.lane_section_s, slot, 1, ((0.0, 0.0), (1.0, 0.0))
            )
            for slot in range(3)
        )
        for row_id in (first_id, second_id)
    }
    return geometry, attachments


def test_v4_lookup_excludes_road_and_all_six_hash_groups_are_deterministic() -> None:
    geometry, attachments = _geometry()
    first = preflight.inventory_from_geometry(geometry, attachments)
    second = preflight.inventory_from_geometry(geometry, attachments)
    assert first == second
    assert first.pooled["lookup_geometry"].count == 1
    assert set(first.pooled) == set(preflight.INVENTORY_KINDS)
    assert set(first.per_camera["south1"]) == set(preflight.INVENTORY_KINDS)
    assert all(len(value.sha256) == 64 for value in first.pooled.values())
    assert first.pairable_raw_count == 2
    assert first.raw_row_weight_pairing_count == 6


def test_lane_section_signed_zero_and_binary64_weight_identity_are_exact() -> None:
    plus = preflight.axis_attachment(7, 0.0, 0, 1, ((0.0, 0.0), (1.0, 0.0)))
    minus = preflight.axis_attachment(7, -0.0, 0, 1, ((0.0, 0.0), (1.0, 0.0)))
    assert plus.lane_section_s_big_endian_hex != minus.lane_section_s_big_endian_hex
    assert preflight._binary64_bits(-0.0) == struct.pack(">d", 0.0).hex()


def test_receipt_writer_is_canonical_atomic_and_no_replace(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    preflight._write_receipt(path, {"z": -0.0, "a": 1})
    source = path.read_bytes()
    assert source == b'{"a":1,"z":0.0}\n'
    with pytest.raises(FileExistsError):
        preflight._write_receipt(path, {"a": 2})
    assert path.read_bytes() == source


def test_receipt_writer_interruption_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "receipt.json"
    monkeypatch.setattr(
        preflight.os,
        "link",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("interrupted")),
    )
    with pytest.raises(OSError, match="interrupted"):
        preflight._write_receipt(path, {"value": 1})
    assert not path.exists()
    assert not tuple(tmp_path.glob("*.part"))


def test_dev_kit_root_is_nofollow_and_cleanliness_is_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ops.evidence.tumtraf_external_validation import axial_heading_static_audit

    target = tmp_path / "target"
    target.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(
        axial_heading_static_audit,
        "_git_head",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("git must not run")),
    )
    with pytest.raises(ValueError, match="no-symlink"):
        preflight._verify_v4_dev_kit(linked)

    calls: list[bool] = []

    def stop_after_cleanliness(_root: Path, *, require_clean: bool) -> str:
        calls.append(require_clean)
        raise ValueError("stop after cleanliness")

    monkeypatch.setattr(axial_heading_static_audit, "_git_head", stop_after_cleanliness)
    with pytest.raises(ValueError, match="stop after cleanliness"):
        preflight._verify_v4_dev_kit(target)
    assert calls == [True]


def test_cli_routes_cwd_and_required_dev_kit_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, Path]] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        preflight, "run_provenance_preflight", lambda repo, dev: calls.append((repo, dev))
    )
    assert preflight.main(["--dev-kit-root", "/synthetic/dev-kit"]) == 0
    assert calls == [(tmp_path, Path("/synthetic/dev-kit"))]


def test_parser_module_has_no_subprocess_in_phase_one() -> None:
    assert "subprocess.run" not in preflight.load_v4_gate.__code__.co_names
    assert set(preflight.GUARDED_OPERATIONS) == {
        "stat",
        "lstat",
        "open",
        "hash",
        "resolve",
        "readlink",
        "scandir",
        "listdir",
        "glob",
        "walk",
        "extract",
        "parse",
        "subprocess",
    }
