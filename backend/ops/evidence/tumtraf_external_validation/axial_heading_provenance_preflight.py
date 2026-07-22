"""Provenance-only preflight for the frozen TUMTraf axial-heading v4 stage."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import secrets
import sqlite3
import stat
import struct
import sys
import tempfile
import zipfile
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from ops.evidence.tumtraf_external_validation.axial_heading_static_audit import (
        GeometryInventory,
        RawInventoryRow,
        TriangleRowId,
        _OfficialScene,
    )

_STAGE_ID = "tumtraf_r2_official_hd_map_axial_interpolation_v4"
_GATE_COMMIT = "e6722a1ea03bbed7da6bec417a8a43299f21185f"
_REVIEWED_COMMIT = "376b02f95f92c4e4153dacf230cbf46c15c05aa2"
_ACCESS_AUDIT_COMMIT = "3f68ad742439ce3b6cccd346ce924de688610089"
_PINNED_DEV_KIT_COMMIT = "efa1963dd64277ac9de9251e449bdc1f47e765b1"
_V3_INVALIDATION_PATH = (
    "data/tests/tumtraf_r2_official_hd_map_axial_interpolation_research_gate_invalidation_v3.json"
)
_RESEARCH_RECEIPT_PATH = (
    "data/tests/tumtraf_r2_official_hd_map_axial_interpolation_research_gate_receipt_v4.json"
)
_ACCESS_PROFILE_PATH = (
    "data/tests/tumtraf_r2_official_hd_map_axial_interpolation_access_audit_profile_v4.sb"
)
_ACCESS_LOG_PATH = (
    "data/tests/tumtraf_r2_official_hd_map_axial_interpolation_access_audit_log_v4.jsonl"
)
_PREFLIGHT_RECEIPT_PATH = PurePosixPath(
    "data/tests/tumtraf_r2_official_hd_map_axial_interpolation_provenance_preflight_v4.json"
)
_PHASE_1_ORDER = (
    "verify_v3_invalidation_receipt_blob_and_sha256",
    "verify_four_v4_artifact_blobs_hashes_and_reviewed_commit",
    "verify_research_gate_receipt_exact_schema_reviews_access_audit_and_authorization",
    "verify_receipt_bound_access_audit_profile_and_combined_log_Git_blobs_path_size_sha256",
)
GUARDED_OPERATIONS = (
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
)
INVENTORY_KINDS = (
    "triangle_geometry",
    "raw_geometry",
    "occupied_cell_geometry",
    "lookup_geometry",
    "axis_attachment",
    "raw_row_weight_pairing",
)
_ALLOWED_UNPAIRABLE_REASONS = frozenset({"degenerate_triangle", "nonfinite"})
_TriangleKey = tuple[str, int, str, int, int]


@dataclass(frozen=True)
class BlobSpec:
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class FrozenGateContract:
    gate_commit: str
    reviewed_commit: str
    access_audit_commit: str
    invalidation: BlobSpec
    artifacts: tuple[BlobSpec, ...]
    receipt: BlobSpec


_FROZEN_GATE = FrozenGateContract(
    gate_commit=_GATE_COMMIT,
    reviewed_commit=_REVIEWED_COMMIT,
    access_audit_commit=_ACCESS_AUDIT_COMMIT,
    invalidation=BlobSpec(
        _V3_INVALIDATION_PATH,
        6395,
        "040d1591f85668bdc94f0a2507deac506c557d73f165235ba8f509b95d7af9c0",
    ),
    artifacts=(
        BlobSpec(
            "data/tests/tumtraf_r2_official_hd_map_axial_interpolation_v4.yaml",
            21954,
            "e77fe8e5ed1c05ff6d09b66e62367a033fa78b1cf526278f72a257e04dcd938f",
        ),
        BlobSpec(
            "docs/superpowers/evidence/tumtraf_r2_official_hd_map_axial_interpolation_v4/literature_review.md",
            16155,
            "6fe5924dab50ce909e0a45959d3cbb71ec3343ac9a12abcd90c95b27ab3a2c02",
        ),
        BlobSpec(
            "docs/superpowers/evidence/tumtraf_r2_official_hd_map_axial_interpolation_v4/idea_to_code_matrix.md",
            12880,
            "3491c886a99c2e6c5ccddd282a7707030455851965b0ec4f86876fe6e90e49ea",
        ),
        BlobSpec(
            "docs/superpowers/evidence/tumtraf_r2_official_hd_map_axial_interpolation_v4/preregistration.yaml",
            24180,
            "815a1fee3876dce8673c98dd1c1fc2402e43310d134aa494a23711500fe16286",
        ),
    ),
    receipt=BlobSpec(
        _RESEARCH_RECEIPT_PATH,
        17462,
        "47abc60c442a492fdee2cd382dc9ebaea4262d8ec22c6cdcebc33e88c32e1211",
    ),
)


@dataclass(frozen=True)
class GateReceipt:
    reviewed_commit: str
    access_audit_commit: str
    invalidation_sha256: str
    research_receipt_sha256: str
    artifact_sha256: Mapping[str, str]
    access_profile_sha256: str
    access_log_sha256: str
    provenance_preflight_authorized: bool = True
    static_candidate_run_authorized: bool = False


_MAX_GIT_POINTER_BYTES = 4096
_MAX_GIT_COMPRESSED_BYTES = 16 * 1024 * 1024
_MAX_GIT_DECOMPRESSED_BYTES = 64 * 1024 * 1024
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


def _read_bounded_descriptor(descriptor: int, limit: int, label: str) -> bytes:
    metadata = os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"{label} must be a regular file")
    if metadata.st_size > limit:
        raise ValueError(f"{label} exceeds its byte limit")
    chunks: list[bytes] = []
    consumed = 0
    while chunk := os.read(descriptor, min(1024 * 1024, limit + 1 - consumed)):
        chunks.append(chunk)
        consumed += len(chunk)
        if consumed > limit:
            raise ValueError(f"{label} exceeds its byte limit")
    return b"".join(chunks)


def _pointer_text(source: bytes, prefix: bytes, label: str) -> str:
    if (
        not source.endswith(b"\n")
        or source.count(b"\n") != 1
        or b"\r" in source
        or b"\0" in source
        or not source.startswith(prefix)
        or len(source) == len(prefix) + 1
    ):
        raise ValueError(f"invalid canonical {label}")
    return os.fsdecode(source[len(prefix) : -1])


def _lexical_absolute(base: Path, value: str) -> Path:
    candidate = value if os.path.isabs(value) else os.path.join(os.fspath(base), value)
    return Path(os.path.abspath(candidate))


def _same_inode(left: int, right: int) -> bool:
    left_stat = os.fstat(left)
    right_stat = os.fstat(right)
    return (left_stat.st_dev, left_stat.st_ino) == (right_stat.st_dev, right_stat.st_ino)


class _LooseGitObjects:
    """Read ordinary loose commit/tree/blob objects without invoking Git."""

    def __init__(self, repo_root: Path) -> None:
        self._objects_descriptor = -1
        root = Path(os.path.abspath(os.fspath(repo_root)))
        descriptors: list[int] = []
        try:
            repository = _open_directory_nofollow(root)
            descriptors.append(repository)
            try:
                dot_git = os.open(".git", _FILE_FLAGS, dir_fd=repository)
            except OSError as exc:
                raise ValueError("repository Git metadata must be a no-follow node") from exc
            descriptors.append(dot_git)
            dot_git_stat = os.fstat(dot_git)

            if stat.S_ISDIR(dot_git_stat.st_mode):
                git_directory = os.dup(dot_git)
                descriptors.append(git_directory)
                common_directory = os.dup(dot_git)
                descriptors.append(common_directory)
                try:
                    unexpected = os.open("commondir", _FILE_FLAGS, dir_fd=git_directory)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise ValueError("Git commondir must not be a symbolic link") from exc
                else:
                    os.close(unexpected)
                    raise ValueError("ordinary repositories must not redirect commondir")
            elif stat.S_ISREG(dot_git_stat.st_mode):
                gitfile = _read_bounded_descriptor(
                    dot_git, _MAX_GIT_POINTER_BYTES, "Git worktree pointer"
                )
                git_target = _pointer_text(gitfile, b"gitdir: ", "Git worktree pointer")
                git_path = _lexical_absolute(root, git_target)
                if git_path.parent.name != "worktrees" or git_path.name in {"", ".", ".."}:
                    raise ValueError("Git worktree pointer is not a linked-worktree admin path")
                try:
                    git_directory = _open_directory_nofollow(git_path)
                except OSError as exc:
                    raise ValueError("Git worktree admin path must be no-follow") from exc
                descriptors.append(git_directory)

                try:
                    common_file = os.open("commondir", _FILE_FLAGS, dir_fd=git_directory)
                except OSError as exc:
                    raise ValueError("linked worktree requires a no-follow commondir file") from exc
                descriptors.append(common_file)
                common_source = _read_bounded_descriptor(
                    common_file, _MAX_GIT_POINTER_BYTES, "Git common-directory pointer"
                )
                common_target = _pointer_text(common_source, b"", "Git common-directory pointer")
                common_path = _lexical_absolute(git_path, common_target)
                expected_common = git_path.parent.parent
                if common_target != "../.." or common_path != expected_common:
                    raise ValueError("invalid Git common-directory relationship")
                try:
                    common_directory = _open_directory_nofollow(common_path)
                except OSError as exc:
                    raise ValueError("Git common directory must be no-follow") from exc
                descriptors.append(common_directory)

                try:
                    worktrees = os.open("worktrees", _DIRECTORY_FLAGS, dir_fd=common_directory)
                    descriptors.append(worktrees)
                    contained = os.open(git_path.name, _DIRECTORY_FLAGS, dir_fd=worktrees)
                    descriptors.append(contained)
                except OSError as exc:
                    raise ValueError("invalid Git common-directory containment") from exc
                if not _same_inode(git_directory, contained):
                    raise ValueError("invalid Git common-directory containment")

                try:
                    backlink_file = os.open("gitdir", _FILE_FLAGS, dir_fd=git_directory)
                except OSError as exc:
                    raise ValueError(
                        "linked worktree requires a no-follow gitdir backlink"
                    ) from exc
                descriptors.append(backlink_file)
                backlink_source = _read_bounded_descriptor(
                    backlink_file, _MAX_GIT_POINTER_BYTES, "Git worktree backlink"
                )
                backlink = _pointer_text(backlink_source, b"", "Git worktree backlink")
                if _lexical_absolute(git_path, backlink) != root / ".git":
                    raise ValueError("Git worktree backlink differs from repository .git")
            else:
                raise ValueError("repository .git must be a directory or regular gitfile")

            try:
                objects = os.open("objects", _DIRECTORY_FLAGS, dir_fd=common_directory)
            except OSError as exc:
                raise ValueError("repository has no no-follow loose Git object directory") from exc
            descriptors.append(objects)
            self._reject_alternates(objects)
            self._objects_descriptor = objects
            descriptors.remove(objects)
        except OSError as exc:
            raise ValueError("Git metadata path contains a symbolic link or invalid node") from exc
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    @staticmethod
    def _reject_alternates(objects: int) -> None:
        try:
            info = os.open("info", _DIRECTORY_FLAGS, dir_fd=objects)
        except FileNotFoundError:
            return
        except OSError as exc:
            raise ValueError("Git objects/info must be a no-follow directory") from exc
        try:
            try:
                alternate = os.open("alternates", _FILE_FLAGS, dir_fd=info)
            except FileNotFoundError:
                return
            except OSError as exc:
                raise ValueError("Git object alternates or symlinks are not supported") from exc
            else:
                os.close(alternate)
                raise ValueError("Git object alternates are not supported")
        finally:
            os.close(info)

    def close(self) -> None:
        if self._objects_descriptor >= 0:
            os.close(self._objects_descriptor)
            self._objects_descriptor = -1

    def __enter__(self) -> _LooseGitObjects:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _read(self, oid: str, expected_type: str) -> bytes:
        if len(oid) != 40 or any(character not in "0123456789abcdef" for character in oid):
            raise ValueError("Git object identity must be a full lowercase SHA1")
        # ponytail: loose non-delta objects only; use a mature Git object library if repository GC
        # becomes a supported runtime condition.
        if self._objects_descriptor < 0:
            raise ValueError("loose Git object reader is closed")
        try:
            fanout = os.open(oid[:2], _DIRECTORY_FLAGS, dir_fd=self._objects_descriptor)
        except OSError as exc:
            raise ValueError(
                f"required loose Git fanout is missing or a symbolic link: {oid}"
            ) from exc
        try:
            try:
                descriptor = os.open(oid[2:], _FILE_FLAGS, dir_fd=fanout)
            except OSError as exc:
                raise ValueError(
                    f"required loose Git object is missing, packed, or a symbolic link: {oid}"
                ) from exc
            try:
                compressed = _read_bounded_descriptor(
                    descriptor, _MAX_GIT_COMPRESSED_BYTES, "compressed loose Git object"
                )
            finally:
                os.close(descriptor)
        finally:
            os.close(fanout)
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(compressed, _MAX_GIT_DECOMPRESSED_BYTES + 1)
            if len(raw) > _MAX_GIT_DECOMPRESSED_BYTES or decoder.unconsumed_tail:
                raise ValueError("decompressed loose Git object exceeds its byte limit")
            raw += decoder.flush(_MAX_GIT_DECOMPRESSED_BYTES + 1 - len(raw))
        except zlib.error as exc:
            raise ValueError("invalid loose Git object compression") from exc
        if len(raw) > _MAX_GIT_DECOMPRESSED_BYTES:
            raise ValueError("decompressed loose Git object exceeds its byte limit")
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("invalid loose Git object stream")
        if hashlib.sha1(raw, usedforsecurity=False).hexdigest() != oid:
            raise ValueError("loose Git object hash differs from its identity")
        header, separator, payload = raw.partition(b"\0")
        if not separator or len(header) > 128:
            raise ValueError("loose Git object canonical header is missing")
        expected_kind = expected_type.encode("ascii")
        parts = header.split(b" ")
        if len(parts) != 2 or parts[0] != expected_kind:
            raise ValueError("invalid loose Git object canonical header or type")
        size_text = parts[1]
        if not size_text or (
            size_text != b"0" and (size_text[:1] not in b"123456789" or not size_text.isdigit())
        ):
            raise ValueError("invalid loose Git object canonical header size")
        if header != expected_kind + b" " + str(len(payload)).encode("ascii"):
            raise ValueError("loose Git object size differs from its header")
        return payload

    def blob_at(self, commit_oid: str, relative: str) -> bytes:
        parts = PurePosixPath(relative).parts
        if (
            not parts
            or PurePosixPath(relative).is_absolute()
            or any(part in {"", ".", ".."} for part in parts)
            or "/".join(parts) != relative
        ):
            raise ValueError("Git blob path must be normalized and repository-relative")
        commit = self._read(commit_oid, "commit")
        headers, separator, _message = commit.partition(b"\n\n")
        lines = headers.split(b"\n") if separator else []
        tree_lines = [
            line
            for line in lines
            if line == b"tree" or line.startswith(b"tree ") or line.startswith(b"tree\t")
        ]
        if len(tree_lines) != 1 or not lines or tree_lines[0] != lines[0]:
            raise ValueError("Git commit requires a unique canonical tree header")
        tree_header = tree_lines[0]
        tree_oid_bytes = tree_header.removeprefix(b"tree ")
        if (
            len(tree_oid_bytes) != 40
            or any(byte not in b"0123456789abcdef" for byte in tree_oid_bytes)
            or tree_header != b"tree " + tree_oid_bytes
        ):
            raise ValueError("Git commit requires a unique canonical tree header")
        tree_oid = tree_oid_bytes.decode("ascii")
        for index, part in enumerate(parts):
            entries = self._tree_entries(tree_oid)
            name = part.encode("utf-8")
            if name not in entries:
                raise ValueError(f"Git path is missing at commit: {relative}")
            mode, tree_oid = entries[name]
            if index < len(parts) - 1 and mode != "40000":
                raise ValueError(f"Git path component is not a tree: {relative}")
            if index == len(parts) - 1 and mode not in {"100644", "100755"}:
                raise ValueError(f"Git path is not an ordinary blob: {relative}")
        return self._read(tree_oid, "blob")

    def _tree_entries(self, oid: str) -> dict[bytes, tuple[str, str]]:
        payload = self._read(oid, "tree")
        entries: dict[bytes, tuple[str, str]] = {}
        offset = 0
        previous_key: bytes | None = None
        while offset < len(payload):
            space = payload.find(b" ", offset)
            if space < 0:
                raise ValueError("invalid loose Git tree object")
            nul = payload.find(b"\0", space + 1)
            if nul < 0 or nul + 21 > len(payload):
                raise ValueError("invalid loose Git tree object boundary")
            mode_bytes = payload[offset:space]
            name = payload[space + 1 : nul]
            if mode_bytes not in {b"40000", b"100644", b"100755"}:
                raise ValueError("Git tree contains a symlink, submodule, or unsupported mode")
            if not name or b"/" in name or name in {b".", b".."} or name in entries:
                raise ValueError("invalid or duplicate Git tree entry")
            sort_key = name + (b"/" if mode_bytes == b"40000" else b"\0")
            if previous_key is not None and sort_key <= previous_key:
                raise ValueError("Git tree entries differ from canonical Git tree order")
            previous_key = sort_key
            entries[name] = (
                mode_bytes.decode("ascii"),
                payload[nul + 1 : nul + 21].hex(),
            )
            offset = nul + 21
        return entries


def _sha256(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def _strict_json_mapping(source: bytes, label: str) -> dict[str, object]:
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        value: dict[str, object] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key in {label}: {key}")
            value[key] = item
        return value

    try:
        value = json.loads(source.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid {label} JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON mapping")
    return value


def _typed_equal(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        if not isinstance(right, dict):
            return False
        return set(left) == set(right) and all(_typed_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        if not isinstance(right, list):
            return False
        return len(left) == len(right) and all(
            _typed_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def _canonical_value(value: object) -> object:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical JSON does not allow non-finite values")
        return 0.0 if value == 0.0 else value
    if isinstance(value, dict):
        return {str(key): _canonical_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    return value


def canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            _canonical_value(value),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _require_blob(source: bytes, spec: BlobSpec, label: str) -> None:
    if len(source) != spec.size_bytes or _sha256(source) != spec.sha256:
        raise ValueError(f"{label} size or SHA256 differs from the frozen contract")


def _require_fields(value: object, fields: set[str], label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"{label} fields differ from the frozen schema")
    return value


def _expected_v3_invalidation() -> dict[str, object]:
    return {
        "schema_version": 1,
        "artifact_kind": "tumtraf_algorithm_stage_research_gate_invalidation",
        "receipt_id": (
            "tumtraf_r2_official_hd_map_axial_interpolation_v3_research_gate_invalidation_v3"
        ),
        "stage_id": "tumtraf_r2_official_hd_map_axial_interpolation_v3",
        "adjudicated_at": "2026-07-22",
        "source_commit": "8f3df6eccb076d3247e2489ed13002f8c33514e6",
        "review_status": "failed_after_static_execution_contract_rereview",
        "stage_status": "invalidated_before_static_candidate_run",
        "authorization_override": {
            "supersedes": (
                "data/tests/tumtraf_r2_official_hd_map_axial_interpolation_"
                "research_gate_receipt_v3.json"
            ),
            "revokes_prior_implementation_authorization": True,
            "revokes_geometry_preflight_authorization": True,
            "effective_authorization": "all_v3_implementation_static_and_dynamic_permissions_false",
        },
        "prior_receipts": {},
        "research_artifacts": [],
        "implementation_artifacts": [],
        "trigger": {},
        "research_gate_basis": {},
        "contract_inconsistency": {},
        "additional_blocking_findings": [],
        "disposition": {
            "implementation_authorized": False,
            "geometry_receipt_authorized": False,
            "axis_attachment_preflight_authorized": False,
            "static_candidate_run_authorized": False,
            "phase_a_authorized": False,
            "phase_b_authorized": False,
            "dynamic_reference_access_authorized": False,
            "same_namespace_rerun_authorized": False,
            "retained_winner": "interval_ols_stage_isolated",
            "required_next_step": "new_v4_stage",
        },
        "data_boundary": {},
    }


def _validate_v3_invalidation(source: bytes) -> None:
    value = _strict_json_mapping(source, "v3 invalidation receipt")
    expected = _expected_v3_invalidation()
    _require_fields(value, set(expected), "v3 invalidation receipt")
    for key in (
        "schema_version",
        "artifact_kind",
        "receipt_id",
        "stage_id",
        "review_status",
        "stage_status",
        "authorization_override",
    ):
        if not _typed_equal(value.get(key), expected[key]):
            raise ValueError("v3 invalidation receipt does not revoke the predecessor")
    expected_disposition = cast(dict[str, object], expected["disposition"])
    disposition = _require_fields(
        value.get("disposition"), set(expected_disposition), "v3 invalidation disposition"
    )
    revoked = tuple(key for key in disposition if key.endswith("authorized"))
    if (
        any(disposition[key] is not False for key in revoked)
        or disposition.get("retained_winner") != "interval_ols_stage_isolated"
    ):
        raise ValueError("v3 invalidation receipt does not revoke all permissions")


_AUTHORIZATION = {
    "implementation_authorized": True,
    "provenance_preflight_authorized": True,
    "static_candidate_run_authorized": False,
    "phase_a_authorized": False,
    "phase_b_authorized": False,
    "dynamic_reference_access_authorized": False,
    "speed_validation_authorized": False,
    "utfpr_change_authorized": False,
}
_REVIEWS = [
    {
        "review_kind": "specification_and_contract",
        "result": "passed_after_targeted_rereview",
        "critical_findings": 0,
        "important_findings": 0,
        "minor_findings": 0,
    },
    {
        "review_kind": "statistical_and_mathematical",
        "result": "passed_after_targeted_rereview",
        "critical_findings": 0,
        "important_findings": 0,
        "minor_findings": 0,
    },
    {
        "review_kind": "source_and_license",
        "result": "passed",
        "critical_findings": 0,
        "important_findings": 0,
        "minor_findings": 0,
    },
    {
        "review_kind": "data_boundary_and_provenance",
        "result": "passed_with_non_blocking_minor_findings",
        "critical_findings": 0,
        "important_findings": 0,
        "minor_findings": 2,
    },
]
_MINOR_FINDINGS = [
    {
        "finding_id": "raw_collector_ndjson_not_versioned",
        "disposition": "recorded_deferred",
        "impact": (
            "raw collector bytes are bound by size and SHA256 but only normalized deny "
            "events are versioned"
        ),
        "authorization_blocking": False,
    },
    {
        "finding_id": "allowed_roots_is_lossy_profile_summary",
        "disposition": "recorded_deferred",
        "impact": (
            "receipt proves the fixed four-cat audit only and is not a general sandbox "
            "isolation guarantee"
        ),
        "authorization_blocking": False,
    },
]


def _expected_research_receipt(
    contract: FrozenGateContract, access_audit: Mapping[str, object]
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "artifact_kind": "tumtraf_algorithm_stage_research_gate_receipt",
        "receipt_id": "tumtraf_r2_official_hd_map_axial_interpolation_research_gate_receipt_v4",
        "stage_id": _STAGE_ID,
        "adjudicated_at": "2026-07-22",
        "reviewed_artifact_commit": contract.reviewed_commit,
        "access_audit_artifact_commit": contract.access_audit_commit,
        "implementation_base_commit": contract.access_audit_commit,
        "official_dev_kit_commit": _PINNED_DEV_KIT_COMMIT,
        "review_status": "approved_after_targeted_rereview_with_non_blocking_minor_findings",
        "reviewed_artifacts": [
            {"path": item.path, "size_bytes": item.size_bytes, "sha256": item.sha256}
            for item in contract.artifacts
        ],
        "predecessor_invalidation": {
            "path": contract.invalidation.path,
            "sha256": contract.invalidation.sha256,
            "stage_id": "tumtraf_r2_official_hd_map_axial_interpolation_v3",
            "stage_status": "invalidated_before_static_candidate_run",
            "candidate_run": False,
            "all_v3_permissions_false": True,
        },
        "independent_reviews": _REVIEWS,
        "non_blocking_minor_findings": _MINOR_FINDINGS,
        "access_audit": dict(access_audit),
        "authorization": _AUTHORIZATION,
        "next_gate": {
            "required_receipt_path": str(_PREFLIGHT_RECEIPT_PATH),
            "provenance_preflight_authorized": True,
            "static_candidate_run_authorized": False,
            "dynamic_reference_access_authorized": False,
        },
        "data_boundary": {
            "research_gate_access_only_reviewed_repository_artifacts": True,
            "dynamic_or_reference_access": False,
            "forbidden_dataset_access": [
                "TUMTraf image/video/OpenLABEL/LiDAR/reference/association/result bytes",
                "UTFPR Set03/Set02/Set04/Set05 files, caches or results",
                "INFRA-3DRC assets or results",
            ],
            "original_assets_modified": False,
            "drive_existing_objects_modified": False,
        },
        "retained_winner": {
            "candidate_id": "interval_ols_stage_isolated",
            "selection_scope": "frozen_utfpr_set01_ledger",
            "external_feedback_into_utfpr": False,
        },
    }


_ACCESS_AUDIT_FIELDS = {
    "argv",
    "collector_argv",
    "collector_producer_scope",
    "collector_exit_code",
    "collector_probe_argv",
    "collector_probe_pid",
    "collector_probe_exit_code",
    "collector_probe_deny_observed",
    "collector_probe_excluded_from_formal_count",
    "capture_started_at_utc",
    "formal_window_started_at_utc",
    "formal_window_ended_at_utc",
    "capture_ended_at_utc",
    "formal_subject_pids",
    "raw_event_count",
    "formal_attributed_deny_event_count",
    "prior_inadmissible_attempts_disclosed",
    "prior_inadmissible_attempts_used_as_evidence",
    "cwd",
    "reviewed_commit",
    "sandbox_profile_path",
    "sandbox_profile_size_bytes",
    "sandbox_profile_sha256",
    "allowed_roots",
    "denied_subpaths",
    "subprocess_coverage",
    "combined_log_path",
    "combined_log_size_bytes",
    "combined_log_sha256",
    "forbidden_attempt_count",
}


def _utc(value: object) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("access audit timestamps must be strict UTC values")
    try:
        return datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError("access audit timestamps must be strict UTC values") from exc


def _validate_access_audit(value: object, reviewed_commit: str) -> Mapping[str, object]:
    audit = _require_fields(value, _ACCESS_AUDIT_FIELDS, "access audit")
    timestamps = tuple(
        _utc(audit[key])
        for key in (
            "capture_started_at_utc",
            "formal_window_started_at_utc",
            "formal_window_ended_at_utc",
            "capture_ended_at_utc",
        )
    )
    allowed = audit.get("allowed_roots")
    denied = audit.get("denied_subpaths")
    subjects = audit.get("formal_subject_pids")
    argv = audit.get("argv")
    raw_event_count = audit.get("raw_event_count")
    if (
        not isinstance(argv, list)
        or len(argv) != 4
        or audit.get("collector_producer_scope") != ["kernel", "sandboxd"]
        or type(audit.get("collector_exit_code")) is not int
        or audit.get("collector_exit_code") != 0
        or type(audit.get("collector_probe_exit_code")) is not int
        or audit.get("collector_probe_exit_code") == 0
        or audit.get("collector_probe_deny_observed") is not True
        or audit.get("collector_probe_excluded_from_formal_count") is not True
        or not timestamps[0] < timestamps[1] < timestamps[2] < timestamps[3]
        or not isinstance(subjects, list)
        or len(subjects) != 4
        or any(isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 for pid in subjects)
        or type(raw_event_count) is not int
        or cast(int, raw_event_count) <= 0
        or audit.get("formal_attributed_deny_event_count") != 0
        or audit.get("prior_inadmissible_attempts_disclosed") is not True
        or audit.get("prior_inadmissible_attempts_used_as_evidence") is not False
        or not isinstance(audit.get("cwd"), str)
        or not str(audit["cwd"]).startswith("/")
        or audit.get("reviewed_commit") != reviewed_commit
        or audit.get("sandbox_profile_path") != _ACCESS_PROFILE_PATH
        or audit.get("combined_log_path") != _ACCESS_LOG_PATH
        or audit.get("subprocess_coverage") != "file_and_path_operations_plus_all_child_processes"
        or audit.get("forbidden_attempt_count") != 0
        or not isinstance(allowed, list)
        or allowed != sorted(allowed)
        or not isinstance(denied, list)
        or denied != sorted(denied)
        or any(
            not isinstance(path, str) or not path.startswith("/") for path in [*allowed, *denied]
        )
    ):
        raise ValueError("access audit values differ from the frozen contract")
    for prefix in ("sandbox_profile", "combined_log"):
        size, digest = audit.get(f"{prefix}_size_bytes"), audit.get(f"{prefix}_sha256")
        if (
            type(size) is not int
            or cast(int, size) <= 0
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("access audit artifact identity is invalid")
    return audit


def _load_v4_gate(
    repo_root: Path,
    *,
    contract: FrozenGateContract,
    phase_event: Callable[[str], None] | None = None,
) -> GateReceipt:
    """Verify the v4 research gate entirely from loose repository Git objects."""

    with _LooseGitObjects(repo_root) as objects:
        return _load_v4_gate_from_objects(objects, contract, phase_event)


def _load_v4_gate_from_objects(
    objects: _LooseGitObjects,
    contract: FrozenGateContract,
    phase_event: Callable[[str], None] | None,
) -> GateReceipt:
    frozen = contract
    invalidation = objects.blob_at(frozen.gate_commit, frozen.invalidation.path)
    _require_blob(invalidation, frozen.invalidation, "v3 invalidation receipt")
    _validate_v3_invalidation(invalidation)
    if phase_event:
        phase_event(_PHASE_1_ORDER[0])

    artifact_hashes: dict[str, str] = {}
    for spec in frozen.artifacts:
        source = objects.blob_at(frozen.reviewed_commit, spec.path)
        _require_blob(source, spec, f"reviewed artifact {spec.path}")
        artifact_hashes[spec.path] = spec.sha256
    if phase_event:
        phase_event(_PHASE_1_ORDER[1])

    receipt_source = objects.blob_at(frozen.gate_commit, frozen.receipt.path)
    _require_blob(receipt_source, frozen.receipt, "research gate receipt")
    receipt = _strict_json_mapping(receipt_source, "v4 research gate receipt")
    audit = _validate_access_audit(receipt.get("access_audit"), frozen.reviewed_commit)
    if not _typed_equal(receipt, _expected_research_receipt(frozen, audit)):
        if not _typed_equal(receipt.get("authorization"), _AUTHORIZATION):
            raise ValueError("research gate authorization differs from the frozen contract")
        if receipt.get("independent_reviews") != _REVIEWS or receipt.get("review_status") != (
            "approved_after_targeted_rereview_with_non_blocking_minor_findings"
        ):
            raise ValueError("research gate review differs from the frozen contract")
        raise ValueError("research gate receipt differs from the frozen exact schema")
    if phase_event:
        phase_event(_PHASE_1_ORDER[2])

    profile = objects.blob_at(frozen.access_audit_commit, _ACCESS_PROFILE_PATH)
    log = objects.blob_at(frozen.access_audit_commit, _ACCESS_LOG_PATH)
    if (
        len(profile) != audit["sandbox_profile_size_bytes"]
        or _sha256(profile) != audit["sandbox_profile_sha256"]
        or len(log) != audit["combined_log_size_bytes"]
        or _sha256(log) != audit["combined_log_sha256"]
    ):
        raise ValueError("receipt-bound access audit blob differs from the frozen contract")
    if phase_event:
        phase_event(_PHASE_1_ORDER[3])
    return GateReceipt(
        reviewed_commit=frozen.reviewed_commit,
        access_audit_commit=frozen.access_audit_commit,
        invalidation_sha256=frozen.invalidation.sha256,
        research_receipt_sha256=frozen.receipt.sha256,
        artifact_sha256=artifact_hashes,
        access_profile_sha256=str(audit["sandbox_profile_sha256"]),
        access_log_sha256=str(audit["combined_log_sha256"]),
    )


def load_v4_gate(repo_root: Path) -> GateReceipt:
    """Load only the globally frozen v4 gate."""

    return _load_v4_gate(repo_root, contract=_FROZEN_GATE)


@dataclass(frozen=True)
class AxisAttachment:
    road_id: int
    lane_section_s_big_endian_hex: str
    lane_index: int
    sample_index: int
    source_start_index: int | None
    source_end_index: int | None
    resolved_segment_start_index: int | None
    resolved_segment_end_index: int | None
    status: str
    doubled_axis_x_binary64_bits: str | None
    doubled_axis_y_binary64_bits: str | None

    @property
    def identity(self) -> tuple[object, ...]:
        return tuple(self.__dict__.values())


def _lane_section_hex(value: float) -> str:
    return struct.pack(">d", float(value)).hex()


def _binary64_bits(value: float) -> str:
    return struct.pack(">d", 0.0 if value == 0.0 else float(value)).hex()


def axis_attachment(
    road_id: int,
    lane_section_s: float,
    lane_index: int,
    sample_index: int,
    lane_points: Sequence[Sequence[float]],
) -> AxisAttachment:
    from ops.evidence.tumtraf_external_validation.axial_heading import (
        AxialHeadingError,
        doubled_axis,
        normalize_segment_axis,
    )

    if sample_index < 0 or sample_index >= len(lane_points):
        raise ValueError("axis attachment sample index is outside its lane")
    candidate = (sample_index - 1, sample_index) if sample_index else None
    if candidate is None:
        candidates = tuple((index - 1, index) for index in range(1, len(lane_points)))
    else:
        candidates = (candidate,)
    resolved: tuple[int, int] | None = None
    q: tuple[float, float] | None = None
    for start_index, end_index in candidates:
        try:
            q = doubled_axis(
                normalize_segment_axis(lane_points[start_index][:2], lane_points[end_index][:2])
            )
        except (AxialHeadingError, IndexError, TypeError):
            continue
        resolved = (start_index, end_index)
        break
    if resolved is None or q is None:
        return AxisAttachment(
            road_id,
            _lane_section_hex(lane_section_s),
            lane_index,
            sample_index,
            None,
            None,
            None,
            None,
            "missing_finite_nonzero_segment",
            None,
            None,
        )
    source = resolved if sample_index == 0 else candidate
    assert source is not None
    return AxisAttachment(
        road_id,
        _lane_section_hex(lane_section_s),
        lane_index,
        sample_index,
        source[0],
        source[1],
        resolved[0],
        resolved[1],
        "defined",
        _binary64_bits(q[0]),
        _binary64_bits(q[1]),
    )


@dataclass(frozen=True)
class CountHash:
    count: int
    sha256: str


@dataclass(frozen=True)
class InventoryResult:
    per_camera: Mapping[str, Mapping[str, CountHash]]
    pooled: Mapping[str, CountHash]
    pairable_raw_count: int
    unpairable_raw_count: int
    raw_row_weight_pairing_count: int
    unpairable_reason_counts: Mapping[str, int]


class _Rows:
    def __init__(self, scratch_directory: Path | None = None) -> None:
        descriptor, database_path = tempfile.mkstemp(
            prefix="tumtraf-v4-preflight-",
            suffix=".sqlite3",
            dir=scratch_directory,
        )
        os.close(descriptor)
        connection: sqlite3.Connection | None = None
        linked = True
        try:
            connection = sqlite3.connect(database_path)
            if connection.execute("PRAGMA journal_mode=OFF").fetchone() != ("off",):
                raise ValueError("SQLite scratch journal mode did not freeze to OFF")
            connection.execute("PRAGMA temp_store=MEMORY")
            os.unlink(database_path)
            linked = False
            connection.execute(
                "CREATE TABLE rows (kind TEXT, camera TEXT, row BLOB, "
                "PRIMARY KEY (kind, camera, row)) WITHOUT ROWID"
            )
        except BaseException:
            if connection is not None:
                connection.close()
            if linked:
                try:
                    os.unlink(database_path)
                except FileNotFoundError:
                    pass
            raise
        self.connection = connection

    def close(self) -> None:
        self.connection.close()

    def add(self, kind: str, camera: str, row: Sequence[object]) -> None:
        if kind not in INVENTORY_KINDS:
            raise ValueError("unknown v4 inventory kind")
        self.connection.execute(
            "INSERT OR IGNORE INTO rows VALUES (?, ?, ?)",
            (kind, camera, canonical_json_bytes(list(row))),
        )

    def result(
        self,
        cameras: Sequence[str],
        pairable: int,
        unpairable: int,
        reasons: Mapping[str, int],
    ) -> InventoryResult:
        self.connection.commit()

        def count_hash(kind: str, camera: str | None) -> CountHash:
            if camera is None:
                query = "SELECT DISTINCT row FROM rows WHERE kind=? ORDER BY row"
                parameters: tuple[object, ...] = (kind,)
            else:
                query = "SELECT row FROM rows WHERE kind=? AND camera=? ORDER BY row"
                parameters = (kind, camera)
            digest = hashlib.sha256()
            count = 0
            for (row,) in self.connection.execute(query, parameters):
                digest.update(row)
                count += 1
            return CountHash(count, digest.hexdigest())

        return InventoryResult(
            per_camera={
                camera: {kind: count_hash(kind, camera) for kind in INVENTORY_KINDS}
                for camera in sorted(cameras)
            },
            pooled={kind: count_hash(kind, None) for kind in INVENTORY_KINDS},
            pairable_raw_count=pairable,
            unpairable_raw_count=unpairable,
            raw_row_weight_pairing_count=3 * pairable,
            unpairable_reason_counts=dict(sorted(reasons.items())),
        )


def _triangle_identity(row_id: TriangleRowId) -> _TriangleKey:
    return (
        row_id.camera_id,
        row_id.road_id,
        _lane_section_hex(row_id.lane_section_s),
        row_id.strip_index,
        row_id.triangle_index,
    )


def _raw_identity(raw: RawInventoryRow) -> tuple[object, ...]:
    return (*_triangle_identity(raw.row_id.triangle), raw.row_id.grid_x, raw.row_id.grid_y)


def _add_raw(
    rows: _Rows,
    raw: RawInventoryRow,
    attachments: Sequence[AxisAttachment],
) -> tuple[bool, str | None]:
    camera = raw.row_id.triangle.camera_id
    identity = _raw_identity(raw)
    weights = (
        None
        if raw.barycentric_weights is None
        else tuple(_binary64_bits(value) for value in raw.barycentric_weights)
    )
    rows.add(
        "raw_geometry",
        camera,
        (*identity, [_binary64_bits(value) for value in raw.point_m], raw.state, weights),
    )
    if raw.barycentric_weights is None:
        return False, raw.state
    if len(attachments) != 3:
        raise ValueError("every finite raw row requires three ordered axis attachments")
    for slot, (attachment, weight) in enumerate(
        zip(attachments, raw.barycentric_weights, strict=True)
    ):
        rows.add(
            "raw_row_weight_pairing",
            camera,
            (*identity, slot, list(attachment.identity), _binary64_bits(weight)),
        )
    return True, None


def inventory_from_geometry(
    geometry: GeometryInventory,
    triangle_attachments: Mapping[_TriangleKey, Sequence[AxisAttachment]],
) -> InventoryResult:
    rows = _Rows()
    pairable = 0
    reasons: dict[str, int] = {}
    try:
        cameras = sorted(
            {row.row_id.camera_id for row in geometry.triangle_rows}
            | {row.row_id.triangle.camera_id for row in geometry.raw_rows}
        )
        for triangle in geometry.triangle_rows:
            identity = _triangle_identity(triangle.row_id)
            rows.add("triangle_geometry", triangle.row_id.camera_id, (*identity, triangle.state))
            attachments = triangle_attachments.get(identity)
            if attachments is None or len(attachments) != 3:
                raise ValueError("triangle attachment mapping is incomplete")
            for attachment in attachments:
                rows.add("axis_attachment", triangle.row_id.camera_id, attachment.identity)
        for raw in geometry.raw_rows:
            matched, reason = _add_raw(
                rows, raw, triangle_attachments[_triangle_identity(raw.row_id.triangle)]
            )
            if matched:
                pairable += 1
            else:
                assert reason is not None
                reasons[reason] = reasons.get(reason, 0) + 1
        for occupied in geometry.occupied_cell_rows:
            occupied_id = occupied.row_id
            rows.add(
                "occupied_cell_geometry",
                occupied_id.camera_id,
                (
                    occupied_id.camera_id,
                    occupied_id.road_id,
                    occupied_id.grid_x,
                    occupied_id.grid_y,
                ),
            )
        for lookup in geometry.lookup_rows:
            lookup_id = lookup.row_id
            rows.add(
                "lookup_geometry",
                lookup_id.camera_id,
                (
                    lookup_id.camera_id,
                    lookup_id.center_grid_x,
                    lookup_id.center_grid_y,
                    [list(cell) for cell in lookup.stencil_cells],
                ),
            )
        return rows.result(cameras, pairable, len(geometry.raw_rows) - pairable, reasons)
    finally:
        rows.close()


@dataclass(frozen=True)
class _VerifiedStaticInputs:
    root: Path
    paths: Mapping[str, Path]
    module_bytes: Mapping[str, bytes]
    map_zip_bytes: bytes
    calibration_bytes: Mapping[str, bytes]


_MODULE_PATHS = MappingProxyType(
    {
        "src.utils.detection": PurePosixPath("src/utils/detection.py"),
        "src.utils.perspective": PurePosixPath("src/utils/perspective.py"),
        "src.map.hd_map": PurePosixPath("src/map/hd_map.py"),
    }
)


@dataclass(frozen=True)
class _V4Scene:
    geometry: _OfficialScene
    triangle_attachments: Mapping[_TriangleKey, tuple[AxisAttachment, ...]]
    sample_segment_count: int


def _slot_attachments(
    road_id: int,
    lane_section_s: float,
    lanes: Sequence[Sequence[Sequence[float]]],
    strip_index: int,
    sample_index: int,
    half_index: int,
) -> tuple[AxisAttachment, ...]:
    slots = (
        (
            (strip_index + 1, sample_index - 1),
            (strip_index + 1, sample_index),
            (strip_index, sample_index - 1),
        )
        if half_index == 0
        else (
            (strip_index, sample_index - 1),
            (strip_index + 1, sample_index),
            (strip_index, sample_index),
        )
    )
    return tuple(
        axis_attachment(road_id, lane_section_s, lane_index, point_index, lanes[lane_index])
        for lane_index, point_index in slots
    )


def _frozen_path(value: object, expected: Path) -> bool:
    if not isinstance(value, (str, bytes, os.PathLike)):
        return False
    return os.path.abspath(os.fsdecode(os.fspath(value))) == os.path.abspath(os.fspath(expected))


@contextmanager
def _verified_dev_kit_modules(
    inputs: _VerifiedStaticInputs,
) -> Iterator[tuple[ModuleType, ModuleType]]:
    if any(name == "src" or name.startswith("src.") for name in sys.modules):
        raise ValueError("official dev-kit src modules were imported before static verification")
    if set(inputs.module_bytes) != set(_MODULE_PATHS):
        raise ValueError("verified parser module population differs from the frozen contract")

    packages = {
        "src": ModuleType("src"),
        "src.utils": ModuleType("src.utils"),
        "src.map": ModuleType("src.map"),
    }
    for name, package in packages.items():
        package.__package__ = name
        package.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = package

    def load(name: str) -> ModuleType:
        relative = _MODULE_PATHS[name]
        path = inputs.root.joinpath(*relative.parts)
        module = ModuleType(name)
        module.__file__ = os.fspath(path)
        module.__package__ = name.rpartition(".")[0]
        sys.modules[name] = module
        exec(
            compile(inputs.module_bytes[name], os.fspath(path), "exec", dont_inherit=True),
            module.__dict__,
        )
        return module

    try:
        load("src.utils.detection")
        perspective = load("src.utils.perspective")
        hd_map = load("src.map.hd_map")

        def verified_zip_file(file: object, *args: Any, **kwargs: Any) -> zipfile.ZipFile:
            if not _frozen_path(file, inputs.paths["map_archive"]):
                raise ValueError("official parser requested a path outside the frozen map archive")
            mode = kwargs.get("mode", args[0] if args else "r")
            if mode != "r":
                raise ValueError("official parser may only read the frozen map archive")
            return zipfile.ZipFile(io.BytesIO(inputs.map_zip_bytes), *args, **kwargs)

        def verified_open(
            file: object,
            mode: str = "r",
            *args: object,
            **kwargs: object,
        ) -> io.BytesIO | io.TextIOWrapper:
            camera = next(
                (
                    name
                    for name in ("south1", "south2")
                    if _frozen_path(file, inputs.paths[f"{name}_calibration"])
                ),
                None,
            )
            if camera is None:
                raise ValueError(
                    "official parser requested a path outside frozen calibration files"
                )
            if mode not in {"r", "rt", "rb"} or args:
                raise ValueError("official parser may only read a frozen calibration file")
            source = io.BytesIO(inputs.calibration_bytes[camera])
            if mode == "rb":
                if kwargs:
                    raise ValueError("binary calibration reads do not accept text options")
                return source
            allowed = {"encoding", "errors", "newline"}
            if set(kwargs) - allowed:
                raise ValueError("unsupported frozen calibration text option")
            return io.TextIOWrapper(
                source,
                encoding=cast(str | None, kwargs.get("encoding")) or "utf-8",
                errors=cast(str | None, kwargs.get("errors")),
                newline=cast(str | None, kwargs.get("newline")),
            )

        hd_map.__dict__["ZipFile"] = verified_zip_file
        perspective.__dict__["open"] = verified_open
        yield hd_map, perspective
    finally:
        for name in tuple(sys.modules):
            if name == "src" or name.startswith("src."):
                sys.modules.pop(name, None)


def _geometry_from_verified_modules(
    inputs: _VerifiedStaticInputs,
    lanes: Sequence[Any],
    perspective_module: ModuleType,
) -> _OfficialScene:
    import numpy as np

    from ops.evidence.tumtraf_external_validation.axial_heading_static_audit import (
        _EXPECTED_TRIANGLE_COUNTS,
        _GRID_RESOLUTION_M,
        TriangleGeometry,
        _OfficialScene,
        _paired_lane_triangle_indices,
        _snap_to_grid,
        _structural_strip_keys,
        _visible_sections,
    )

    if len(lanes) != 1806:
        raise ValueError("official static loaded section count differs from 1806")
    structural_keys = _structural_strip_keys(lanes)
    if len(structural_keys) != 10954:
        raise ValueError("official structural strip count differs from 10954")
    triangles: list[TriangleGeometry] = []
    bounds: dict[str, tuple[int, int, int, int]] = {}
    origins: dict[str, tuple[float, float]] = {}
    extents: dict[str, tuple[float, float, float, float]] = {}
    for camera in ("south1", "south2"):
        perspective = perspective_module.parse_perspective(
            os.fspath(inputs.paths[f"{camera}_calibration"])
        )
        if perspective is None:
            raise ValueError("official calibration parser returned no perspective")
        visible = _visible_sections(lanes, perspective)
        corners = np.concatenate([section.aabb for section in visible])
        placeholder = np.zeros(2)
        grid_min = _snap_to_grid(
            np.min(corners, axis=0),
            force_inside=False,
            grid_min=placeholder,
            grid_max=placeholder,
        )
        grid_max = _snap_to_grid(
            np.max(corners, axis=0),
            force_inside=False,
            grid_min=placeholder,
            grid_max=placeholder,
        )
        grid_size = np.rint((grid_max - grid_min) / _GRID_RESOLUTION_M).astype(int) + np.ones(
            2, dtype=int
        )
        bounds[camera] = (0, int(grid_size[0] - 1), 0, int(grid_size[1] - 1))
        origins[camera] = (float(grid_min[0]), float(grid_min[1]))
        extents[camera] = (
            float(grid_min[0]),
            float(grid_min[1]),
            float(grid_max[0]),
            float(grid_max[1]),
        )
        for section in visible:
            for strip, sample, triangle_index, half in _paired_lane_triangle_indices(section.lanes):
                previous_lane = section.lanes[strip]
                lane = section.lanes[strip + 1]
                triangle_values = (
                    (lane[sample - 1], lane[sample], previous_lane[sample - 1]),
                    (previous_lane[sample - 1], lane[sample], previous_lane[sample]),
                )
                vertices = triangle_values[half]
                vertex_array = np.asarray(vertices)
                snapped_min = _snap_to_grid(
                    np.min(vertex_array, axis=0),
                    force_inside=True,
                    grid_min=grid_min,
                    grid_max=grid_max,
                )
                snapped_max = _snap_to_grid(
                    np.max(vertex_array, axis=0),
                    force_inside=True,
                    grid_min=grid_min,
                    grid_max=grid_max,
                )
                snapped_size = np.rint((snapped_max - snapped_min) / _GRID_RESOLUTION_M).astype(
                    int
                ) + np.ones(2, dtype=int)
                start = ((snapped_min - grid_min) / _GRID_RESOLUTION_M + 0.5).astype(int)
                triangles.append(
                    TriangleGeometry(
                        camera_id=camera,
                        road_id=int(section.id[0]),
                        lane_section_s=float(section.id[1]),
                        strip_index=strip,
                        triangle_index=triangle_index,
                        vertices_m=tuple(
                            (float(vertex[0]), float(vertex[1])) for vertex in vertices
                        ),
                        grid_extent=(
                            int(start[0]),
                            int(start[0] + snapped_size[0] - 1),
                            int(start[1]),
                            int(start[1] + snapped_size[1] - 1),
                        ),
                    )
                )
        if (
            sum(triangle.camera_id == camera for triangle in triangles)
            != _EXPECTED_TRIANGLE_COUNTS[camera]
        ):
            raise ValueError(f"official visible triangle count differs for {camera}")
    return _OfficialScene(
        triangles=tuple(triangles),
        camera_grid_bounds=MappingProxyType(bounds),
        camera_grid_origin_m=MappingProxyType(origins),
        loaded_section_count=len(lanes),
        structural_strip_count=len(structural_keys),
        grid_extents_m=MappingProxyType(extents),
    )


def _load_v4_scene(inputs: _VerifiedStaticInputs) -> _V4Scene:
    from ops.evidence.tumtraf_external_validation.axial_heading_static_audit import (
        TriangleRowId,
        _paired_lane_triangle_indices,
        _visible_sections,
    )

    attachments: dict[_TriangleKey, tuple[AxisAttachment, ...]] = {}
    with _verified_dev_kit_modules(inputs) as (hd_map, perspective_module):
        lanes = hd_map.load_map_for_local_frame("s110_base", zero_plane=True)
        geometry = _geometry_from_verified_modules(inputs, lanes, perspective_module)
        sample_segments = sum(
            max(0, len(lane) - 1) for section in lanes for lane in section.lanes[1:]
        )
        if sample_segments != 186_929:
            raise ValueError("official sample segment count differs from 186929")
        for camera in ("south1", "south2"):
            perspective = perspective_module.parse_perspective(
                os.fspath(inputs.paths[f"{camera}_calibration"])
            )
            if perspective is None:
                raise ValueError("official calibration parser returned no perspective")
            for section in _visible_sections(lanes, perspective):
                road_id, lane_section_s = int(section.id[0]), float(section.id[1])
                for strip, sample, triangle_index, half in _paired_lane_triangle_indices(
                    section.lanes
                ):
                    row_id = TriangleRowId(camera, road_id, lane_section_s, strip, triangle_index)
                    key = _triangle_identity(row_id)
                    if key in attachments:
                        raise ValueError("duplicate v4 triangle attachment identity")
                    attachments[key] = _slot_attachments(
                        road_id, lane_section_s, section.lanes, strip, sample, half
                    )
    if set(attachments) != {_triangle_identity(triangle.row_id) for triangle in geometry.triangles}:
        raise ValueError("axis attachment population differs from visible triangle geometry")
    return _V4Scene(geometry, attachments, sample_segments)


_SOFTWARE_FILES = {
    "LICENSE": (
        1091,
        "be589228aaeefc03c864cb568f344b94f54e2a6c",
        "77283d276e69261d43b7d9620088cdc0f04623ec9eee30c782a956f3af27144c",
    ),
    "src/map/hd_map.py": (
        16747,
        "6629a994a67efe01b911aa7ea05ccca579d545e3",
        "41030479d4199de3487fee15b7235098e561a8e20be3500e53cbf47a4225e7cc",
    ),
    "src/utils/detection.py": (
        17747,
        "91d5ce04d5278ee68394c437b363d9f838a84c93",
        "7863060917c4aabe3214436ccb66d52f35113948ad9154c676b670ed20cf6ed0",
    ),
    "src/utils/perspective.py": (
        10645,
        "134b6f8619623d8fcb67dc32bce1cd491c55e50f",
        "63fb7c72f2087690e681abd9ef86be661167d0c486f6be81809d987ce8a81e32",
    ),
}
_MAP_ARCHIVE_FILE = (
    "src/map/map.zip",
    6_802_813,
    "ac87c3c67d99b7c24e9194b2d884e6501e401cc7",
    "08a90aee654aadcdca6b60e3876aaa55b1130d0502d92c1517ccec6b1497db91",
)
_LANE_SAMPLES_FILE = (
    "src/map/map.zip!lane_samples.json",
    47_960_649,
    "c0bcee6c52a5e8256d89ac27fe30a03c8680c9e05752d7dd1e25a6995cce3ecd",
)
_CALIBRATION_FILES = MappingProxyType(
    {
        "south1": (
            "calib/s110_camera_basler_south1_8mm.json",
            2455,
            "08fe0ec9e8303c3510f3b232f3b91765a7a143f6",
            "39aff2b1716e9bd22bbc6fcac94aadfd45144243e5860b47eb68aebb78dc8f1a",
        ),
        "south2": (
            "calib/s110_camera_basler_south2_8mm.json",
            2862,
            "0eb86ee1e9d7bc5aaecad7a5f39506046f2051dc",
            "2de9d5f7a859e71448a05693a1666275206a04bdfe81eb6cc81dc3f3ddb0bab5",
        ),
    }
)
_OFFICIAL_STATIC_INPUT_SHA256 = MappingProxyType(
    {
        **{path: values[2] for path, values in _SOFTWARE_FILES.items()},
        _MAP_ARCHIVE_FILE[0]: _MAP_ARCHIVE_FILE[3],
        _LANE_SAMPLES_FILE[0]: _LANE_SAMPLES_FILE[2],
        **{values[0]: values[3] for values in _CALIBRATION_FILES.values()},
    }
)


def _open_directory_nofollow(path: Path) -> int:
    absolute = path.absolute()
    descriptor = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in absolute.parts[1:]:
            next_descriptor = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=descriptor,
            )
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _read_nofollow(root: Path, relative: PurePosixPath) -> bytes:
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError("dev-kit source path must be normalized and relative")
    directory = _open_directory_nofollow(root)
    try:
        for part in relative.parts[:-1]:
            next_directory = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory,
            )
            os.close(directory)
            directory = next_directory
        descriptor = os.open(relative.parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError("dev-kit source must be a regular file")
            chunks: list[bytes] = []
            while chunk := os.read(descriptor, 1024 * 1024):
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            os.close(descriptor)
    finally:
        os.close(directory)


def _verify_v4_dev_kit(dev_kit_root: Path) -> _VerifiedStaticInputs:
    from ops.evidence.tumtraf_external_validation import axial_heading_static_audit

    root = dev_kit_root.absolute()
    try:
        root_descriptor = _open_directory_nofollow(root)
    except OSError as exc:
        raise ValueError("dev-kit root must be a real no-symlink directory path") from exc
    os.close(root_descriptor)
    if (
        axial_heading_static_audit._git_head(root, require_clean=True)
        != axial_heading_static_audit._PINNED_DEV_KIT_COMMIT
    ):
        raise ValueError("static input dev-kit Git HEAD differs from the pinned commit")
    paths: dict[str, Path] = {}
    module_names = {os.fspath(path): name for name, path in _MODULE_PATHS.items()}
    module_bytes: dict[str, bytes] = {}
    for relative, (size, blob, digest) in _SOFTWARE_FILES.items():
        source = _read_nofollow(root, PurePosixPath(relative))
        actual_blob = hashlib.sha1(
            b"blob " + str(len(source)).encode("ascii") + b"\0" + source,
            usedforsecurity=False,
        ).hexdigest()
        if len(source) != size or actual_blob != blob or _sha256(source) != digest:
            raise ValueError(f"official source identity differs for {relative}")
        if relative == "src/map/hd_map.py":
            paths["map_code"] = root.joinpath(*PurePosixPath(relative).parts)
        if relative in module_names:
            module_bytes[module_names[relative]] = source

    archive_relative, archive_size, archive_blob, archive_digest = _MAP_ARCHIVE_FILE
    archive = _read_nofollow(root, PurePosixPath(archive_relative))
    if (
        len(archive) != archive_size
        or hashlib.sha1(
            b"blob " + str(len(archive)).encode("ascii") + b"\0" + archive,
            usedforsecurity=False,
        ).hexdigest()
        != archive_blob
        or _sha256(archive) != archive_digest
    ):
        raise ValueError("official map archive identity differs")
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as container:
            if container.namelist() != ["lane_samples.json"] or container.testzip() is not None:
                raise ValueError("official map archive members differ")
            info = container.getinfo("lane_samples.json")
            lane_samples = container.read(info)
    except zipfile.BadZipFile as exc:
        raise ValueError("official map archive is invalid") from exc
    _lane_path, lane_size, lane_digest = _LANE_SAMPLES_FILE
    if info.file_size != lane_size or _sha256(lane_samples) != lane_digest:
        raise ValueError("official lane sample identity differs")
    paths["map_archive"] = root.joinpath(*PurePosixPath(archive_relative).parts)
    calibration_bytes: dict[str, bytes] = {}
    for camera, (relative, size, blob, digest) in _CALIBRATION_FILES.items():
        source = _read_nofollow(root, PurePosixPath(relative))
        actual_blob = hashlib.sha1(
            b"blob " + str(len(source)).encode("ascii") + b"\0" + source,
            usedforsecurity=False,
        ).hexdigest()
        if len(source) != size or actual_blob != blob or _sha256(source) != digest:
            raise ValueError(f"official calibration identity differs for {camera}")
        paths[f"{camera}_calibration"] = root.joinpath(*PurePosixPath(relative).parts)
        calibration_bytes[camera] = source
    return _VerifiedStaticInputs(
        root=root,
        paths=MappingProxyType(paths),
        module_bytes=MappingProxyType(module_bytes),
        map_zip_bytes=archive,
        calibration_bytes=MappingProxyType(calibration_bytes),
    )


def _stream_scene_inventory(scene: _V4Scene) -> InventoryResult:
    from ops.evidence.tumtraf_external_validation.axial_heading_static_audit import (
        _EXPECTED_TRIANGLE_COUNTS,
        _GRID_RESOLUTION_M,
        _paired_diagonal_stencil,
        _triangle_inventory_records,
    )

    rows = _Rows()
    pairable = 0
    raw_count = 0
    reasons: dict[str, int] = {}
    occupied: set[tuple[str, int, int, int]] = set()
    try:
        for triangle in sorted(
            scene.geometry.triangles,
            key=lambda value: _triangle_identity(value.row_id),
        ):
            camera = triangle.camera_id
            row, raw_rows = _triangle_inventory_records(
                triangle,
                grid_resolution_m=_GRID_RESOLUTION_M,
                bounds=scene.geometry.camera_grid_bounds[camera],
                origin=scene.geometry.camera_grid_origin_m[camera],
            )
            identity = _triangle_identity(row.row_id)
            vertices = [
                [_binary64_bits(value) for value in vertex] for vertex in triangle.vertices_m
            ]
            rows.add("triangle_geometry", camera, (*identity, vertices, row.state))
            attachments = scene.triangle_attachments[_triangle_identity(row.row_id)]
            for attachment in attachments:
                rows.add("axis_attachment", camera, attachment.identity)
            for raw in raw_rows:
                raw_count += 1
                matched, reason = _add_raw(rows, raw, attachments)
                if matched:
                    pairable += 1
                else:
                    assert reason is not None
                    reasons[reason] = reasons.get(reason, 0) + 1
                if raw.state == "defined":
                    occupied.add(
                        (camera, raw.row_id.triangle.road_id, raw.row_id.grid_x, raw.row_id.grid_y)
                    )
        for camera, road, grid_x, grid_y in sorted(occupied):
            rows.add("occupied_cell_geometry", camera, (camera, road, grid_x, grid_y))
            stencil = _paired_diagonal_stencil(
                (grid_x, grid_y), scene.geometry.camera_grid_bounds[camera]
            )
            rows.add(
                "lookup_geometry",
                camera,
                (camera, grid_x, grid_y, [list(cell) for cell in stencil]),
            )
        result = rows.result(
            tuple(scene.geometry.camera_grid_bounds), pairable, raw_count - pairable, reasons
        )
        for camera, expected in _EXPECTED_TRIANGLE_COUNTS.items():
            if result.per_camera[camera]["triangle_geometry"].count != expected:
                raise ValueError(f"visible triangle denominator differs for {camera}")
        return result
    finally:
        rows.close()


def _write_receipt(path: Path, payload: object) -> None:
    source = canonical_json_bytes(payload)
    temporary = f".{path.name}.{secrets.token_hex(12)}.part"
    directory = _open_directory_nofollow(path.parent)
    descriptor = -1
    temporary_present = False
    post_link_cleanup_attempted = False
    try:
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644,
            dir_fd=directory,
        )
        temporary_present = True
        view = memoryview(source)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("receipt write made no progress")
            view = view[written:]
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        os.link(
            temporary,
            path.name,
            src_dir_fd=directory,
            dst_dir_fd=directory,
            follow_symlinks=False,
        )
        try:
            os.unlink(temporary, dir_fd=directory)
        except BaseException:
            post_link_cleanup_attempted = True
            try:
                os.unlink(temporary, dir_fd=directory)
            except BaseException:
                for _attempt in range(2):
                    try:
                        os.unlink(path.name, dir_fd=directory)
                    except BaseException:
                        continue
                    break
            else:
                temporary_present = False
            try:
                os.fsync(directory)
            except OSError:
                pass
            raise
        temporary_present = False
        os.fsync(directory)
    finally:
        try:
            if descriptor >= 0:
                os.close(descriptor)
        finally:
            try:
                if temporary_present and not post_link_cleanup_attempted:
                    try:
                        os.unlink(temporary, dir_fd=directory)
                    except OSError:
                        pass
                    else:
                        try:
                            os.fsync(directory)
                        except OSError:
                            pass
            finally:
                os.close(directory)


def _validate_receipt_inventory(inventory: InventoryResult) -> None:
    expected_kinds = set(INVENTORY_KINDS)
    if (
        set(inventory.pooled) != expected_kinds
        or set(inventory.per_camera)
        != {
            "south1",
            "south2",
        }
        or any(set(kinds) != expected_kinds for kinds in inventory.per_camera.values())
    ):
        raise ValueError("receipt inventory keys differ from the frozen contract")

    count_hashes = [
        *inventory.pooled.values(),
        *(value for kinds in inventory.per_camera.values() for value in kinds.values()),
    ]
    if any(
        type(value.count) is not int
        or value.count < 0
        or not isinstance(value.sha256, str)
        or len(value.sha256) != 64
        or any(character not in "0123456789abcdef" for character in value.sha256)
        for value in count_hashes
    ):
        raise ValueError("receipt inventory count or SHA256 is invalid")
    summary_counts = (
        inventory.pairable_raw_count,
        inventory.unpairable_raw_count,
        inventory.raw_row_weight_pairing_count,
    )
    if any(type(value) is not int or value < 0 for value in summary_counts):
        raise ValueError("receipt inventory count is invalid")
    reasons = inventory.unpairable_reason_counts
    if not set(reasons).issubset(_ALLOWED_UNPAIRABLE_REASONS):
        raise ValueError("receipt unpairable reason differs from the raw producer contract")
    if (
        list(reasons) != sorted(reasons)
        or any(not isinstance(key, str) or not key for key in reasons)
        or any(type(value) is not int or value <= 0 for value in reasons.values())
    ):
        raise ValueError("receipt unpairable reason key or count is invalid")

    if (
        inventory.pairable_raw_count + inventory.unpairable_raw_count
        != inventory.pooled["raw_geometry"].count
    ):
        raise ValueError("receipt raw geometry partition does not match the pooled denominator")
    expected_pairings = 3 * inventory.pairable_raw_count
    if (
        inventory.raw_row_weight_pairing_count != expected_pairings
        or inventory.pooled["raw_row_weight_pairing"].count != expected_pairings
    ):
        raise ValueError("receipt weight pairing count differs from the frozen contract")
    if sum(reasons.values()) != inventory.unpairable_raw_count:
        raise ValueError("receipt unpairable reason counts do not exhaust the partition")


def _receipt_payload(
    gate: GateReceipt, scene: _V4Scene, inventory: InventoryResult
) -> dict[str, object]:
    _validate_receipt_inventory(inventory)
    return {
        "schema_version": 1,
        "artifact_kind": "tumtraf_axial_interpolation_provenance_preflight_receipt",
        "stage_id": _STAGE_ID,
        "candidate_id": _STAGE_ID,
        "gate": {
            "reviewed_commit": gate.reviewed_commit,
            "access_audit_commit": gate.access_audit_commit,
            "v3_invalidation_sha256": gate.invalidation_sha256,
            "research_gate_receipt_sha256": gate.research_receipt_sha256,
            "reviewed_artifact_sha256": dict(gate.artifact_sha256),
            "access_profile_sha256": gate.access_profile_sha256,
            "access_log_sha256": gate.access_log_sha256,
        },
        "official_static_inputs": {
            "dev_kit_commit": _PINNED_DEV_KIT_COMMIT,
            "sha256": dict(_OFFICIAL_STATIC_INPUT_SHA256),
            "source_identities_reverified_before_parse": True,
            "source_identities_reverified_after_parse": True,
            "dynamic_or_reference_access": False,
        },
        "fixed_counts": {
            "valid_sections": scene.geometry.loaded_section_count,
            "adjacent_lane_strips": scene.geometry.structural_strip_count,
            "sample_segments": scene.sample_segment_count,
        },
        "inventory": {
            "per_camera": {
                camera: {
                    kind: {"count": value.count, "sha256": value.sha256}
                    for kind, value in kinds.items()
                }
                for camera, kinds in inventory.per_camera.items()
            },
            "pooled": {
                kind: {"count": value.count, "sha256": value.sha256}
                for kind, value in inventory.pooled.items()
            },
            "pairable_raw_count": inventory.pairable_raw_count,
            "unpairable_raw_count": inventory.unpairable_raw_count,
            "raw_row_weight_pairing_count": inventory.raw_row_weight_pairing_count,
            "unpairable_reason_counts": dict(inventory.unpairable_reason_counts),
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


def _run_provenance_preflight(
    repo_root: Path,
    dev_kit_root: Path,
    *,
    contract: FrozenGateContract,
    phase_event: Callable[[str], None] | None = None,
) -> Path:
    gate = _load_v4_gate(repo_root, contract=contract, phase_event=phase_event)
    inputs = _verify_v4_dev_kit(dev_kit_root)
    try:
        scene = _load_v4_scene(inputs)
    finally:
        _verify_v4_dev_kit(dev_kit_root)
    inventory = _stream_scene_inventory(scene)
    receipt_path = repo_root.absolute().joinpath(*_PREFLIGHT_RECEIPT_PATH.parts)
    _write_receipt(receipt_path, _receipt_payload(gate, scene, inventory))
    return receipt_path


def run_provenance_preflight(repo_root: Path, dev_kit_root: Path) -> Path:
    """Run only the globally frozen v4 provenance preflight."""

    return _run_provenance_preflight(repo_root, dev_kit_root, contract=_FROZEN_GATE)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze the authorized TUMTraf v4 provenance receipt"
    )
    parser.add_argument("--dev-kit-root", type=Path, required=True)
    arguments = parser.parse_args(argv)
    run_provenance_preflight(Path.cwd(), arguments.dev_kit_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["load_v4_gate", "run_provenance_preflight", "main"]
