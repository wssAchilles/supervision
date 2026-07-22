from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import stat
import struct
import subprocess
import sys
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import cast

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
    return _raw_object(git_dir, raw)


def _raw_object(git_dir: Path, raw: bytes, *, trailing: bytes = b"") -> str:
    oid = hashlib.sha1(raw, usedforsecurity=False).hexdigest()
    path = _object_path(git_dir, oid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zlib.compress(raw) + trailing)
    return oid


def _object_path(git_dir: Path, oid: str) -> Path:
    return git_dir / "objects" / oid[:2] / oid[2:]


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


def _run_git(cwd: Path, *arguments: object) -> bytes:
    result = subprocess.run(
        ["git", *map(os.fspath, arguments)],
        cwd=cwd,
        check=True,
        capture_output=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Synthetic Fixture",
            "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
            "GIT_COMMITTER_NAME": "Synthetic Fixture",
            "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
        },
    )
    return result.stdout


def _linked_worktree_fixture(tmp_path: Path) -> tuple[Path, str]:
    main = tmp_path / "main"
    linked = tmp_path / "linked"
    _run_git(tmp_path, "init", "-q", main)
    nested = main / "nested"
    nested.mkdir()
    (nested / "payload.txt").write_bytes(b"linked-worktree-payload")
    _run_git(main, "add", "nested/payload.txt")
    _run_git(main, "commit", "-q", "-m", "synthetic fixture")
    commit = _run_git(main, "rev-parse", "HEAD").decode("ascii").strip()
    _run_git(main, "worktree", "add", "-q", "--detach", linked, commit)
    return linked, commit


def test_loose_git_reader_accepts_real_linked_worktree_and_validates_backlink(
    tmp_path: Path,
) -> None:
    linked, commit = _linked_worktree_fixture(tmp_path)
    with preflight._LooseGitObjects(linked) as objects:
        assert objects.blob_at(commit, "nested/payload.txt") == b"linked-worktree-payload"

    gitfile = (linked / ".git").read_text(encoding="utf-8").strip()
    admin = Path(gitfile.removeprefix("gitdir: "))
    (admin / "gitdir").write_text("/wrong/worktree/.git\n", encoding="utf-8")
    with pytest.raises(ValueError, match="backlink"):
        preflight._LooseGitObjects(linked)


def test_loose_git_reader_rejects_malicious_commondir(tmp_path: Path) -> None:
    linked, _ = _linked_worktree_fixture(tmp_path)
    gitfile = (linked / ".git").read_text(encoding="utf-8").strip()
    admin = Path(gitfile.removeprefix("gitdir: "))
    outside = tmp_path / "outside"
    (outside / "objects").mkdir(parents=True)
    (admin / "commondir").write_text(
        os.path.relpath(outside, admin) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="common-directory relationship"):
        preflight._LooseGitObjects(linked)


@pytest.mark.parametrize("node", ["objects", "fanout", "object"])
def test_loose_git_reader_rejects_object_path_symlinks(tmp_path: Path, node: str) -> None:
    repo, contract = _gate_fixture(tmp_path)
    git_dir = repo / ".git"
    object_path = _object_path(git_dir, contract.gate_commit)
    if node == "objects":
        source = git_dir / "objects"
    elif node == "fanout":
        source = object_path.parent
    else:
        source = object_path
    target = tmp_path / f"outside-{node}"
    source.rename(target)
    source.symlink_to(target, target_is_directory=node != "object")

    with pytest.raises(ValueError, match="symbolic link|no-follow|loose Git"):
        with preflight._LooseGitObjects(repo) as objects:
            objects.blob_at(contract.gate_commit, preflight._V3_INVALIDATION_PATH)


def test_loose_git_reader_enforces_bounded_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _ = _gate_fixture(tmp_path)
    git_dir = repo / ".git"
    oversized = _object(git_dir, "blob", b"123456789")
    monkeypatch.setattr(preflight, "_MAX_GIT_COMPRESSED_BYTES", 1024, raising=False)
    monkeypatch.setattr(preflight, "_MAX_GIT_DECOMPRESSED_BYTES", 8, raising=False)
    with pytest.raises(ValueError, match="decompressed.*limit"):
        preflight._LooseGitObjects(repo)._read(oversized, "blob")

    monkeypatch.setattr(preflight, "_MAX_GIT_COMPRESSED_BYTES", 1, raising=False)
    monkeypatch.setattr(preflight, "_MAX_GIT_DECOMPRESSED_BYTES", 1024, raising=False)
    with pytest.raises(ValueError, match="compressed.*limit"):
        preflight._LooseGitObjects(repo)._read(oversized, "blob")


def test_loose_git_reader_rejects_trailing_zlib_and_noncanonical_object_header(
    tmp_path: Path,
) -> None:
    repo, _ = _gate_fixture(tmp_path)
    git_dir = repo / ".git"
    trailing = _raw_object(git_dir, b"blob 1\0x", trailing=zlib.compress(b"trailing"))
    leading_zero = _raw_object(git_dir, b"blob 01\0x")
    objects = preflight._LooseGitObjects(repo)
    with pytest.raises(ValueError, match="stream"):
        objects._read(trailing, "blob")
    with pytest.raises(ValueError, match="canonical.*header"):
        objects._read(leading_zero, "blob")


def test_loose_git_reader_rejects_noncanonical_commit_and_tree(tmp_path: Path) -> None:
    repo, _ = _gate_fixture(tmp_path)
    git_dir = repo / ".git"
    first = _object(git_dir, "blob", b"first")
    second = _object(git_dir, "blob", b"second")
    tree_payload = b"100644 b\0" + bytes.fromhex(second) + b"100644 a\0" + bytes.fromhex(first)
    unsorted_tree = _raw_object(git_dir, f"tree {len(tree_payload)}\0".encode() + tree_payload)
    unsorted_commit = _object(git_dir, "commit", f"tree {unsorted_tree}\n\nfixture\n".encode())
    duplicate_tree_commit = _object(
        git_dir,
        "commit",
        f"tree {unsorted_tree}\ntree {unsorted_tree}\n\nfixture\n".encode(),
    )
    objects = preflight._LooseGitObjects(repo)
    with pytest.raises(ValueError, match="canonical Git tree order"):
        objects.blob_at(unsorted_commit, "a")
    with pytest.raises(ValueError, match="unique canonical tree header"):
        objects.blob_at(duplicate_tree_commit, "a")
    with pytest.raises(ValueError, match="normalized"):
        objects.blob_at(unsorted_commit, "a//b")


def test_loose_git_reader_validates_type_size_hash_and_rejects_missing(tmp_path: Path) -> None:
    repo, contract = _gate_fixture(tmp_path)
    objects = preflight._LooseGitObjects(repo)
    assert objects.blob_at(contract.gate_commit, preflight._V3_INVALIDATION_PATH).startswith(b"{")
    object_path = _object_path(repo / ".git", contract.gate_commit)
    object_path.write_bytes(zlib.compress(b"commit 99\0short"))
    with pytest.raises(ValueError, match="hash"):
        objects.blob_at(contract.gate_commit, preflight._V3_INVALIDATION_PATH)
    bad_size = b"commit 99\0short"
    bad_size_oid = hashlib.sha1(bad_size, usedforsecurity=False).hexdigest()
    bad_size_path = _object_path(repo / ".git", bad_size_oid)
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


class _ExternalOperation(RuntimeError):
    pass


def _touches_prefix(prefix: str, value: object) -> bool:
    if isinstance(value, dict):
        return any(_touches_prefix(prefix, item) for pair in value.items() for item in pair)
    if isinstance(value, (list, tuple, set)):
        return any(_touches_prefix(prefix, item) for item in value)
    if not isinstance(value, (str, os.PathLike)):
        return False
    candidate = os.path.abspath(os.fspath(value))
    try:
        return os.path.commonpath((prefix, candidate)) == prefix
    except ValueError:
        return False


def _install_external_operation_guards(
    monkeypatch: pytest.MonkeyPatch,
    external: Path,
) -> tuple[dict[str, Callable[[], object]], list[str]]:
    prefix = os.path.abspath(os.fspath(external))
    events: list[str] = []

    def guarded(name: str, function: Callable[..., object]) -> Callable[..., object]:
        def call(*args: object, **kwargs: object) -> object:
            if _touches_prefix(prefix, args) or _touches_prefix(prefix, kwargs):
                events.append(name)
                raise _ExternalOperation(name)
            return function(*args, **kwargs)

        return call

    real_open_directory = preflight._open_directory_nofollow
    real_parse = preflight._load_v4_scene

    monkeypatch.setattr(os, "stat", guarded("stat", os.stat))
    monkeypatch.setattr(os, "lstat", guarded("lstat", os.lstat))
    monkeypatch.setattr(os, "open", guarded("open", os.open))
    monkeypatch.setattr(builtins, "open", guarded("open", builtins.open))
    monkeypatch.setattr(io, "open", guarded("open", io.open))
    monkeypatch.setattr(
        preflight,
        "_open_directory_nofollow",
        guarded("open", real_open_directory),
    )
    monkeypatch.setattr(hashlib, "sha1", guarded("hash", hashlib.sha1))
    monkeypatch.setattr(hashlib, "sha256", guarded("hash", hashlib.sha256))
    monkeypatch.setattr(Path, "resolve", guarded("resolve", Path.resolve))
    monkeypatch.setattr(os, "readlink", guarded("readlink", os.readlink))
    monkeypatch.setattr(os, "scandir", guarded("scandir", os.scandir))
    monkeypatch.setattr(os, "listdir", guarded("listdir", os.listdir))
    monkeypatch.setattr(Path, "glob", guarded("glob", Path.glob))
    monkeypatch.setattr(os, "walk", guarded("walk", os.walk))
    monkeypatch.setattr(zipfile.ZipFile, "extract", guarded("extract", zipfile.ZipFile.extract))
    monkeypatch.setattr(
        zipfile.ZipFile,
        "extractall",
        guarded("extract", zipfile.ZipFile.extractall),
    )

    def parse(inputs: object) -> object:
        root = getattr(inputs, "root", None)
        if _touches_prefix(prefix, root):
            events.append("parse")
            raise _ExternalOperation("parse")
        return real_parse(cast(object, inputs))

    monkeypatch.setattr(preflight, "_load_v4_scene", parse)
    monkeypatch.setattr(subprocess, "run", guarded("subprocess", subprocess.run))

    triggers: dict[str, Callable[[], object]] = {
        "stat": lambda: os.stat(external),
        "lstat": lambda: os.lstat(external),
        "open": lambda: builtins.open(external, "rb"),
        "hash": lambda: hashlib.sha256(cast(bytes, external)),
        "resolve": lambda: external.resolve(),
        "readlink": lambda: os.readlink(external),
        "scandir": lambda: os.scandir(external),
        "listdir": lambda: os.listdir(external),
        "glob": lambda: external.glob("*"),
        "walk": lambda: os.walk(external),
        "extract": lambda: zipfile.ZipFile.extract(
            cast(zipfile.ZipFile, object()), "member", external
        ),
        "parse": lambda: preflight._load_v4_scene(SimpleNamespace(root=external)),
        "subprocess": lambda: subprocess.run([external]),
    }
    return triggers, events


@pytest.mark.parametrize("operation", preflight.GUARDED_OPERATIONS)
def test_prefix_aware_external_operation_sentinels_actually_intercept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    triggers, events = _install_external_operation_guards(
        monkeypatch, tmp_path / "external-dev-kit"
    )
    with pytest.raises(_ExternalOperation, match=operation):
        triggers[operation]()
    assert events == [operation]


def _phase_one_drift(
    repo: Path,
    contract: preflight.FrozenGateContract,
    checkpoint: int,
) -> tuple[preflight.FrozenGateContract, str]:
    if checkpoint == 0:
        return (
            replace(
                contract,
                invalidation=replace(contract.invalidation, sha256="0" * 64),
            ),
            "invalidation",
        )
    if checkpoint == 1:
        return (
            replace(
                contract,
                artifacts=(
                    replace(contract.artifacts[0], sha256="0" * 64),
                    *contract.artifacts[1:],
                ),
            ),
            "reviewed artifact",
        )
    if checkpoint == 2:
        return replace(contract, receipt=replace(contract.receipt, sha256="0" * 64)), "receipt"
    profile_raw = b"blob 7\0profile"
    profile_oid = hashlib.sha1(profile_raw, usedforsecurity=False).hexdigest()
    profile_path = _object_path(repo / ".git", profile_oid)
    assert profile_path.is_file()
    profile_path.write_bytes(zlib.compress(b"blob 7\0changed"))
    return contract, "hash"


@pytest.mark.parametrize("checkpoint", range(4))
def test_phase_one_checkpoint_drift_never_reaches_external_operations_or_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: int,
) -> None:
    repo, contract = _gate_fixture(tmp_path)
    contract, message = _phase_one_drift(repo, contract, checkpoint)
    _, external_events = _install_external_operation_guards(
        monkeypatch, tmp_path / "external-dev-kit"
    )
    phase_events: list[str] = []
    writer_calls: list[object] = []
    monkeypatch.setattr(preflight, "_write_receipt", lambda *_args: writer_calls.append(object()))

    with pytest.raises(ValueError, match=message):
        preflight._run_provenance_preflight(
            repo,
            tmp_path / "external-dev-kit",
            contract=contract,
            phase_event=phase_events.append,
        )
    assert phase_events == list(preflight._PHASE_1_ORDER[:checkpoint])
    assert external_events == []
    assert writer_calls == []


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


def _verified_input_fixture(tmp_path: Path) -> preflight._VerifiedStaticInputs:
    root = tmp_path / "dev-kit"
    module_bytes = {
        "src.utils.detection": b"DETECTION_SENTINEL = 'verified'\n",
        "src.utils.perspective": (
            b"def read_calibration(path):\n"
            b"    with open(path, 'rb') as source:\n"
            b"        return source.read()\n"
        ),
        "src.map.hd_map": (
            b"from zipfile import ZipFile\n"
            b"def read_map(path):\n"
            b"    with ZipFile(path) as archive:\n"
            b"        return archive.read('lane_samples.json')\n"
        ),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("lane_samples.json", b"verified-map-bytes")
    paths = {
        "map_archive": root / "src/map/map.zip",
        "south1_calibration": root / "calib/south1.json",
        "south2_calibration": root / "calib/south2.json",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"swapped-after-verification")
    for relative in (
        "src/utils/detection.py",
        "src/utils/perspective.py",
        "src/map/hd_map.py",
    ):
        path = root.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"raise AssertionError('parser reread source path')\n")
    return preflight._VerifiedStaticInputs(
        root=root,
        paths=MappingProxyType(paths),
        module_bytes=MappingProxyType(module_bytes),
        map_zip_bytes=buffer.getvalue(),
        calibration_bytes=MappingProxyType(
            {"south1": b"verified-south1", "south2": b"verified-south2"}
        ),
    )


def test_parser_consumes_verified_bytes_and_restores_module_namespace(tmp_path: Path) -> None:
    inputs = _verified_input_fixture(tmp_path)
    assert not any(name == "src" or name.startswith("src.") for name in sys.modules)

    with pytest.raises(RuntimeError, match="stop inside parser"):
        with preflight._verified_dev_kit_modules(inputs) as (hd_map, perspective):
            assert hd_map.read_map(inputs.paths["map_archive"]) == b"verified-map-bytes"
            assert (
                perspective.read_calibration(inputs.paths["south1_calibration"])
                == b"verified-south1"
            )
            with pytest.raises(ValueError, match="frozen map archive"):
                hd_map.read_map(tmp_path / "other.zip")
            with pytest.raises(ValueError, match="frozen calibration"):
                perspective.read_calibration(tmp_path / "other.json")
            raise RuntimeError("stop inside parser")

    assert not any(name == "src" or name.startswith("src.") for name in sys.modules)


def test_v4_scene_loader_never_calls_v3_path_rereaders() -> None:
    names = set(preflight._load_v4_scene.__code__.co_names)
    assert "_load_official_scene" not in names
    assert "_pinned_dev_kit_modules" not in names


def _geometry() -> tuple[
    GeometryInventory,
    dict[tuple[str, int, str, int, int], tuple[preflight.AxisAttachment, ...]],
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
        preflight._triangle_identity(row_id): tuple(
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


def test_signed_zero_triangle_population_keeps_two_distinct_rows() -> None:
    plus_id = TriangleRowId("south1", 7, 0.0, 0, 0)
    minus_id = TriangleRowId("south1", 7, -0.0, 0, 0)
    geometry = GeometryInventory(
        triangle_rows=(
            TriangleInventoryRow(plus_id, "rendered"),
            TriangleInventoryRow(minus_id, "rendered"),
        ),
        raw_rows=(),
        occupied_cell_rows=(),
        lookup_rows=(),
        identity_hashes=MappingProxyType({}),
        per_camera_counts=MappingProxyType({}),
        per_camera_hashes=MappingProxyType({}),
    )
    attachments = {
        preflight._triangle_identity(row_id): tuple(
            preflight.axis_attachment(
                row_id.road_id,
                row_id.lane_section_s,
                slot,
                1,
                ((0.0, 0.0), (1.0, 0.0)),
            )
            for slot in range(3)
        )
        for row_id in (plus_id, minus_id)
    }

    result = preflight.inventory_from_geometry(geometry, attachments)

    assert len(attachments) == 2
    assert result.pooled["triangle_geometry"].count == 2
    assert result.pooled["axis_attachment"].count == 6


def _receipt_inventory() -> preflight.InventoryResult:
    return preflight.InventoryResult(
        per_camera=MappingProxyType(
            {
                "south1": MappingProxyType(
                    {
                        "triangle_geometry": preflight.CountHash(2, "01" * 32),
                        "raw_geometry": preflight.CountHash(3, "02" * 32),
                        "occupied_cell_geometry": preflight.CountHash(1, "03" * 32),
                        "lookup_geometry": preflight.CountHash(1, "04" * 32),
                        "axis_attachment": preflight.CountHash(6, "05" * 32),
                        "raw_row_weight_pairing": preflight.CountHash(6, "06" * 32),
                    }
                ),
                "south2": MappingProxyType(
                    {
                        "triangle_geometry": preflight.CountHash(1, "11" * 32),
                        "raw_geometry": preflight.CountHash(2, "12" * 32),
                        "occupied_cell_geometry": preflight.CountHash(1, "13" * 32),
                        "lookup_geometry": preflight.CountHash(1, "14" * 32),
                        "axis_attachment": preflight.CountHash(3, "15" * 32),
                        "raw_row_weight_pairing": preflight.CountHash(3, "16" * 32),
                    }
                ),
            }
        ),
        pooled=MappingProxyType(
            {
                "triangle_geometry": preflight.CountHash(3, "21" * 32),
                "raw_geometry": preflight.CountHash(5, "22" * 32),
                "occupied_cell_geometry": preflight.CountHash(2, "23" * 32),
                "lookup_geometry": preflight.CountHash(2, "24" * 32),
                "axis_attachment": preflight.CountHash(9, "25" * 32),
                "raw_row_weight_pairing": preflight.CountHash(9, "26" * 32),
            }
        ),
        pairable_raw_count=3,
        unpairable_raw_count=2,
        raw_row_weight_pairing_count=9,
        unpairable_reason_counts=MappingProxyType({"degenerate_triangle": 1, "nonfinite": 1}),
    )


def _receipt_inputs() -> tuple[preflight.GateReceipt, preflight._V4Scene]:
    gate = preflight.GateReceipt(
        reviewed_commit=preflight._REVIEWED_COMMIT,
        access_audit_commit=preflight._ACCESS_AUDIT_COMMIT,
        invalidation_sha256=preflight._FROZEN_GATE.invalidation.sha256,
        research_receipt_sha256=preflight._FROZEN_GATE.receipt.sha256,
        artifact_sha256=MappingProxyType(
            {item.path: item.sha256 for item in preflight._FROZEN_GATE.artifacts}
        ),
        access_profile_sha256="a" * 64,
        access_log_sha256="b" * 64,
    )
    scene = preflight._V4Scene(
        geometry=SimpleNamespace(loaded_section_count=1806, structural_strip_count=10954),
        triangle_attachments=MappingProxyType({}),
        sample_segment_count=186_929,
    )
    return gate, scene


def test_receipt_payload_exact_golden_schema_and_semantics() -> None:
    gate, scene = _receipt_inputs()
    payload = preflight._receipt_payload(gate, scene, _receipt_inventory())

    assert payload == {
        "schema_version": 1,
        "artifact_kind": "tumtraf_axial_interpolation_provenance_preflight_receipt",
        "stage_id": preflight._STAGE_ID,
        "candidate_id": preflight._STAGE_ID,
        "gate": {
            "reviewed_commit": preflight._REVIEWED_COMMIT,
            "access_audit_commit": preflight._ACCESS_AUDIT_COMMIT,
            "v3_invalidation_sha256": preflight._FROZEN_GATE.invalidation.sha256,
            "research_gate_receipt_sha256": preflight._FROZEN_GATE.receipt.sha256,
            "reviewed_artifact_sha256": {
                item.path: item.sha256 for item in preflight._FROZEN_GATE.artifacts
            },
            "access_profile_sha256": "a" * 64,
            "access_log_sha256": "b" * 64,
        },
        "official_static_inputs": {
            "dev_kit_commit": preflight._PINNED_DEV_KIT_COMMIT,
            "sha256": {
                "LICENSE": "77283d276e69261d43b7d9620088cdc0f04623ec9eee30c782a956f3af27144c",
                "src/map/hd_map.py": (
                    "41030479d4199de3487fee15b7235098e561a8e20be3500e53cbf47a4225e7cc"
                ),
                "src/utils/detection.py": (
                    "7863060917c4aabe3214436ccb66d52f35113948ad9154c676b670ed20cf6ed0"
                ),
                "src/utils/perspective.py": (
                    "63fb7c72f2087690e681abd9ef86be661167d0c486f6be81809d987ce8a81e32"
                ),
                "src/map/map.zip": (
                    "08a90aee654aadcdca6b60e3876aaa55b1130d0502d92c1517ccec6b1497db91"
                ),
                "src/map/map.zip!lane_samples.json": (
                    "c0bcee6c52a5e8256d89ac27fe30a03c8680c9e05752d7dd1e25a6995cce3ecd"
                ),
                "calib/s110_camera_basler_south1_8mm.json": (
                    "39aff2b1716e9bd22bbc6fcac94aadfd45144243e5860b47eb68aebb78dc8f1a"
                ),
                "calib/s110_camera_basler_south2_8mm.json": (
                    "2de9d5f7a859e71448a05693a1666275206a04bdfe81eb6cc81dc3f3ddb0bab5"
                ),
            },
            "source_identities_reverified_before_parse": True,
            "source_identities_reverified_after_parse": True,
            "dynamic_or_reference_access": False,
        },
        "fixed_counts": {
            "valid_sections": 1806,
            "adjacent_lane_strips": 10954,
            "sample_segments": 186_929,
        },
        "inventory": {
            "per_camera": {
                "south1": {
                    "triangle_geometry": {"count": 2, "sha256": "01" * 32},
                    "raw_geometry": {"count": 3, "sha256": "02" * 32},
                    "occupied_cell_geometry": {"count": 1, "sha256": "03" * 32},
                    "lookup_geometry": {"count": 1, "sha256": "04" * 32},
                    "axis_attachment": {"count": 6, "sha256": "05" * 32},
                    "raw_row_weight_pairing": {"count": 6, "sha256": "06" * 32},
                },
                "south2": {
                    "triangle_geometry": {"count": 1, "sha256": "11" * 32},
                    "raw_geometry": {"count": 2, "sha256": "12" * 32},
                    "occupied_cell_geometry": {"count": 1, "sha256": "13" * 32},
                    "lookup_geometry": {"count": 1, "sha256": "14" * 32},
                    "axis_attachment": {"count": 3, "sha256": "15" * 32},
                    "raw_row_weight_pairing": {"count": 3, "sha256": "16" * 32},
                },
            },
            "pooled": {
                "triangle_geometry": {"count": 3, "sha256": "21" * 32},
                "raw_geometry": {"count": 5, "sha256": "22" * 32},
                "occupied_cell_geometry": {"count": 2, "sha256": "23" * 32},
                "lookup_geometry": {"count": 2, "sha256": "24" * 32},
                "axis_attachment": {"count": 9, "sha256": "25" * 32},
                "raw_row_weight_pairing": {"count": 9, "sha256": "26" * 32},
            },
            "pairable_raw_count": 3,
            "unpairable_raw_count": 2,
            "raw_row_weight_pairing_count": 9,
            "unpairable_reason_counts": {"degenerate_triangle": 1, "nonfinite": 1},
        },
        "authorization": {
            "provenance_preflight_completed": True,
            "static_candidate_run_authorized": False,
            "phase_a_authorized": False,
            "phase_b_authorized": False,
            "dynamic_reference_access_authorized": False,
            "speed_validation_authorized": False,
            "utfpr_change_authorized": False,
        },
    }
    authorization = cast(dict[str, bool], payload["authorization"])
    assert all(value is False for key, value in authorization.items() if key.endswith("authorized"))


def test_receipt_payload_rejects_inventory_contract_mutations() -> None:
    gate, scene = _receipt_inputs()
    inventory = _receipt_inventory()
    bad_pooled_keys = dict(inventory.pooled)
    bad_pooled_keys.pop("lookup_geometry")
    negative_pooled_count = dict(inventory.pooled)
    negative_pooled_count["lookup_geometry"] = preflight.CountHash(-1, "24" * 32)
    mutations = (
        (replace(inventory, pairable_raw_count=4), "raw geometry partition"),
        (replace(inventory, raw_row_weight_pairing_count=8), "weight pairing"),
        (
            replace(
                inventory,
                unpairable_reason_counts=MappingProxyType({"degenerate_triangle": 1}),
            ),
            "unpairable reason",
        ),
        (replace(inventory, pooled=MappingProxyType(bad_pooled_keys)), "inventory keys"),
        (replace(inventory, pooled=MappingProxyType(negative_pooled_count)), "inventory count"),
    )
    for mutated, message in mutations:
        with pytest.raises(ValueError, match=message):
            preflight._receipt_payload(gate, scene, mutated)


def test_receipt_payload_unpairable_reasons_match_the_raw_producer_contract() -> None:
    gate, scene = _receipt_inputs()
    invalid = replace(
        _receipt_inventory(),
        unpairable_reason_counts=MappingProxyType({"outside_triangle": 2}),
    )
    with pytest.raises(ValueError, match="producer contract"):
        preflight._receipt_payload(gate, scene, invalid)

    assert preflight._ALLOWED_UNPAIRABLE_REASONS == frozenset({"degenerate_triangle", "nonfinite"})
    allowed = replace(
        _receipt_inventory(),
        unpairable_reason_counts=MappingProxyType({"degenerate_triangle": 1, "nonfinite": 1}),
    )
    payload = preflight._receipt_payload(gate, scene, allowed)
    assert cast(dict[str, object], payload["inventory"])["unpairable_reason_counts"] == {
        "degenerate_triangle": 1,
        "nonfinite": 1,
    }


def test_receipt_payload_rejects_zero_unpairable_reason_count() -> None:
    gate, scene = _receipt_inputs()
    invalid = replace(
        _receipt_inventory(),
        unpairable_reason_counts=MappingProxyType({"degenerate_triangle": 0, "nonfinite": 2}),
    )

    with pytest.raises(ValueError, match="reason key or count"):
        preflight._receipt_payload(gate, scene, invalid)


def test_sqlite_scratch_is_unlinked_while_connection_remains_usable(tmp_path: Path) -> None:
    rows = preflight._Rows(tmp_path)
    try:
        database_path = Path(
            cast(
                str,
                rows.connection.execute("PRAGMA database_list").fetchone()[2],
            )
        )
        assert rows.connection.execute("PRAGMA journal_mode").fetchone() == ("off",)
        assert rows.connection.execute("PRAGMA temp_store").fetchone() == (2,)
        assert not database_path.exists()
        assert tuple(tmp_path.iterdir()) == ()
        rows.add("lookup_geometry", "south1", ("south1", 0, 0, []))
        result = rows.result(("south1",), 0, 0, {})
        assert result.pooled["lookup_geometry"].count == 1
        assert tuple(tmp_path.iterdir()) == ()
    finally:
        rows.close()
    assert tuple(tmp_path.iterdir()) == ()


def test_receipt_writer_is_canonical_atomic_and_no_replace(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    preflight._write_receipt(path, {"z": -0.0, "a": 1})
    source = path.read_bytes()
    assert source == b'{"a":1,"z":0.0}\n'
    with pytest.raises(FileExistsError):
        preflight._write_receipt(path, {"a": 2})
    assert path.read_bytes() == source


def test_receipt_writer_entropy_failure_does_not_open_directory_or_create_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "receipt.json"
    primary = RuntimeError("entropy unavailable")
    directories: list[int] = []
    real_open_directory = preflight._open_directory_nofollow

    def open_directory(directory: Path) -> int:
        descriptor = real_open_directory(directory)
        directories.append(descriptor)
        return descriptor

    monkeypatch.setattr(preflight, "_open_directory_nofollow", open_directory)
    monkeypatch.setattr(
        preflight.secrets,
        "token_hex",
        lambda _length: (_ for _ in ()).throw(primary),
    )

    try:
        with pytest.raises(RuntimeError, match="entropy unavailable") as caught:
            preflight._write_receipt(path, {"value": 1})

        assert caught.value is primary
        assert directories == []
        assert tuple(tmp_path.iterdir()) == ()
    finally:
        for descriptor in directories:
            os.close(descriptor)


def test_receipt_writer_links_unlinks_temporary_then_fsyncs_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    real_fsync = preflight.os.fsync
    real_link = preflight.os.link
    real_unlink = preflight.os.unlink

    def fsync(descriptor: int) -> None:
        mode = os.fstat(descriptor).st_mode
        events.append("fsync_directory" if stat.S_ISDIR(mode) else "fsync_file")
        real_fsync(descriptor)

    def link(*args: object, **kwargs: object) -> None:
        events.append("link")
        real_link(*args, **kwargs)

    def unlink(*args: object, **kwargs: object) -> None:
        events.append("unlink")
        real_unlink(*args, **kwargs)

    monkeypatch.setattr(preflight.os, "fsync", fsync)
    monkeypatch.setattr(preflight.os, "link", link)
    monkeypatch.setattr(preflight.os, "unlink", unlink)

    preflight._write_receipt(tmp_path / "receipt.json", {"value": 1})

    assert events == ["fsync_file", "link", "unlink", "fsync_directory"]


def test_receipt_writer_first_post_link_unlink_failure_cleans_part_and_closes_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "receipt.json"
    primary = OSError("first part unlink failure")
    part_attempts = 0
    directories: list[int] = []
    real_open_directory = preflight._open_directory_nofollow
    real_unlink = preflight.os.unlink

    def open_directory(directory: Path) -> int:
        descriptor = real_open_directory(directory)
        directories.append(descriptor)
        return descriptor

    def unlink(name: object, *args: object, **kwargs: object) -> None:
        nonlocal part_attempts
        if os.fspath(name).endswith(".part"):
            part_attempts += 1
            if part_attempts == 1:
                raise primary
        real_unlink(name, *args, **kwargs)

    monkeypatch.setattr(preflight, "_open_directory_nofollow", open_directory)
    monkeypatch.setattr(preflight.os, "unlink", unlink)

    with pytest.raises(OSError, match="first part unlink failure") as caught:
        preflight._write_receipt(path, {"value": 1})

    assert caught.value is primary
    assert path.is_file()
    assert tuple(tmp_path.glob("*.part")) == ()
    assert part_attempts == 2
    assert len(directories) == 1
    with pytest.raises(OSError):
        os.fstat(directories[0])


def test_receipt_writer_persistent_part_unlink_failure_removes_final_and_closes_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "receipt.json"
    primary = OSError("persistent part unlink failure")
    part_attempts = 0
    directories: list[int] = []
    real_open_directory = preflight._open_directory_nofollow
    real_unlink = preflight.os.unlink

    def open_directory(directory: Path) -> int:
        descriptor = real_open_directory(directory)
        directories.append(descriptor)
        return descriptor

    def unlink(name: object, *args: object, **kwargs: object) -> None:
        nonlocal part_attempts
        if os.fspath(name).endswith(".part"):
            part_attempts += 1
            raise primary if part_attempts == 1 else OSError("cleanup part unlink failure")
        real_unlink(name, *args, **kwargs)

    monkeypatch.setattr(preflight, "_open_directory_nofollow", open_directory)
    monkeypatch.setattr(preflight.os, "unlink", unlink)

    with pytest.raises(OSError, match="persistent part unlink failure") as caught:
        preflight._write_receipt(path, {"value": 1})

    parts = tuple(tmp_path.glob("*.part"))
    assert caught.value is primary
    assert not path.exists()
    assert len(parts) == 1
    assert part_attempts == 2
    assert len(directories) == 1
    with pytest.raises(OSError):
        os.fstat(directories[0])
    real_unlink(parts[0])


def test_receipt_writer_retries_final_rollback_after_its_first_unlink_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "receipt.json"
    primary = OSError("first post-link part unlink failure")
    part_attempts = 0
    final_attempts = 0
    directories: list[int] = []
    real_open_directory = preflight._open_directory_nofollow
    real_unlink = preflight.os.unlink

    def open_directory(directory: Path) -> int:
        descriptor = real_open_directory(directory)
        directories.append(descriptor)
        return descriptor

    def unlink(name: object, *args: object, **kwargs: object) -> None:
        nonlocal final_attempts, part_attempts
        value = os.fspath(name)
        if value.endswith(".part"):
            part_attempts += 1
            raise primary if part_attempts == 1 else OSError("second part unlink failure")
        if value == path.name:
            final_attempts += 1
            if final_attempts == 1:
                raise OSError("first final rollback failure")
        real_unlink(name, *args, **kwargs)

    monkeypatch.setattr(preflight, "_open_directory_nofollow", open_directory)
    monkeypatch.setattr(preflight.os, "unlink", unlink)

    with pytest.raises(OSError, match="first post-link part unlink failure") as caught:
        preflight._write_receipt(path, {"value": 1})

    parts = tuple(tmp_path.glob("*.part"))
    assert caught.value is primary
    assert not (path.exists() and parts)
    assert not path.exists()
    assert len(parts) == 1
    assert part_attempts == 2
    assert final_attempts == 2
    assert len(directories) == 1
    with pytest.raises(OSError):
        os.fstat(directories[0])
    real_unlink(parts[0])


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
