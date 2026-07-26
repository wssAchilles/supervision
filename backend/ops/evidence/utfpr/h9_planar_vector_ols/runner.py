from __future__ import annotations

import hashlib
import os
import secrets
import shutil
import stat
import subprocess
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.evaluation_queue import FrozenAssociationWindow
from ops.evidence.utfpr.h9_planar_vector_ols.adapter import adapt_h9_raw_window
from ops.evidence.utfpr.h9_planar_vector_ols.contracts import H9_STRUCTURAL_CONDITIONS
from ops.evidence.utfpr.h9_planar_vector_ols.estimation import estimate_h9_raw
from ops.evidence.utfpr.h9_planar_vector_ols.folds import (
    H9StructureWindow,
    build_h9_fold_records,
    parse_h9_structure_windows,
    verify_h9_fold_records,
)
from ops.evidence.utfpr.h9_planar_vector_ols.raw_artifacts import (
    H9RawArtifacts,
    build_h9_raw_artifacts,
    verify_h9_raw_artifacts,
)
from ops.evidence.utfpr.h9_planar_vector_ols.receipts import (
    build_h9_fold_membership_receipt,
    build_h9_raw_run_receipt,
    build_h9_raw_seal_receipt,
    verify_h9_fold_membership_receipt,
    verify_h9_raw_run_receipt,
    verify_h9_raw_seal_receipt,
    verify_implementation_receipt,
    verify_research_gate_receipt,
)
from ops.evidence.utfpr.locked_test.publisher import publish_directory_noreplace
from ops.evidence.utfpr.metric_observation_cache.io import load_metric_observation_cache
from ops.evidence.utfpr.tuning_run.artifact_io import load_json_mapping

H9_MEASUREMENT_IDS_HASH = "fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214"
H9_STRUCTURE_QUEUE_SHA256 = "d508086fb629e54c9b703a0b28faf671b9858b7765652d7bc1c07677333f99aa"
H9_OBSERVATION_CACHE_HASH = "052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a"

_STRUCTURE_FIELDS = frozenset(
    {
        "eligible_truth_count",
        "frozen_associated_count",
        "common_cohort_count",
        "measurement_ids_hash",
        "windows",
        "exclusions",
        "fixed_conditions",
    }
)
_RUN_FILE_NAMES = frozenset(
    {"raw_predictions.jsonl", "selection_audit.json", "raw_run_receipt.json"}
)
_REQUIRED_IMPLEMENTATION_ARTIFACT_PATHS = frozenset(
    {
        "backend/ops/evidence/utfpr/h9_planar_vector_ols/__init__.py",
        "backend/ops/evidence/utfpr/h9_planar_vector_ols/adapter.py",
        "backend/ops/evidence/utfpr/h9_planar_vector_ols/contracts.py",
        "backend/ops/evidence/utfpr/h9_planar_vector_ols/estimation.py",
        "backend/ops/evidence/utfpr/h9_planar_vector_ols/evaluation.py",
        "backend/ops/evidence/utfpr/h9_planar_vector_ols/folds.py",
        "backend/ops/evidence/utfpr/h9_planar_vector_ols/raw_artifacts.py",
        "backend/ops/evidence/utfpr/h9_planar_vector_ols/receipts.py",
        "backend/ops/evidence/utfpr/h9_planar_vector_ols/runner.py",
    }
)
_FORBIDDEN_PATH_TOKENS = (
    "set02",
    "set03",
    "set04",
    "set05",
    "tumtraf",
    "infra-3drc",
    "infra_3drc",
    "truth",
    "comparator",
    "scope",
    "geometry",
    "openlabel",
    "video",
    "locked",
    "external",
)
_FORBIDDEN_SUFFIXES = frozenset({".avi", ".mov", ".mp4", ".xml", ".zip"})
_READ_ONLY = os.O_RDONLY
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0)


class H9FilePublishDurabilityError(OSError):
    """A complete no-replace file is visible but parent fsync was uncertain."""

    committed = True

    def __init__(self, output_path: Path, cause: OSError) -> None:
        self.output_path = Path(output_path)
        super().__init__(f"file was committed but parent fsync failed: {self.output_path}")
        self.__cause__ = cause


@dataclass(frozen=True, slots=True)
class H9GTBlindRunConfig:
    literature_review_path: Path
    idea_to_code_matrix_path: Path
    preregistration_path: Path
    strict_config_path: Path
    research_gate_receipt_path: Path
    implementation_receipt_path: Path
    structure_queue_path: Path
    metric_cache_path: Path
    fold_membership_receipt_path: Path
    raw_output_root: Path
    raw_seal_receipt_path: Path
    required_code_commit: str
    required_implementation_artifact_hashes: Mapping[str, str]
    required_implementation_test_ids: Mapping[str, Sequence[str]]
    required_implementation_review_ids: Sequence[str]
    created_at: str


@dataclass(frozen=True, slots=True)
class H9GTBlindRunResult:
    state: str
    fold_membership_receipt_path: Path
    run_1_path: Path
    run_2_path: Path
    raw_seal_receipt_path: Path
    raw_predictions_sha256: str
    selection_audit_sha256: str


def run_h9_gt_blind_raw_seal(config: H9GTBlindRunConfig) -> H9GTBlindRunResult:
    if type(config) is not H9GTBlindRunConfig:
        raise TypeError("config must be an exact H9GTBlindRunConfig")
    _reject_forbidden_path_strings(config)
    _reject_output_path_overlaps(config)
    _reject_existing_targets(config)

    research_paths = {
        "literature_review_sha256": config.literature_review_path,
        "idea_to_code_matrix_sha256": config.idea_to_code_matrix_path,
        "preregistration_sha256": config.preregistration_path,
        "strict_config_sha256": config.strict_config_path,
    }
    research_sources = {field: _read_regular_file(path) for field, path in research_paths.items()}
    research_hashes = {field: _sha256(source) for field, source in research_sources.items()}
    research_receipt_source = _read_regular_file(config.research_gate_receipt_path)
    verify_research_gate_receipt(research_receipt_source, research_hashes)
    research_receipt_sha256 = _sha256(research_receipt_source)

    implementation_receipt_source = _read_regular_file(config.implementation_receipt_path)
    verify_implementation_receipt(
        implementation_receipt_source,
        research_receipt_sha256,
        config.required_code_commit,
        dict(config.required_implementation_artifact_hashes),
        {field: tuple(values) for field, values in config.required_implementation_test_ids.items()},
        tuple(config.required_implementation_review_ids),
    )
    implementation_receipt_sha256 = _sha256(implementation_receipt_source)
    _verify_checkout_provenance(
        Path(__file__).absolute().parents[5],
        config.required_code_commit,
        config.required_implementation_artifact_hashes,
    )

    structure_source = _read_regular_file(config.structure_queue_path)
    if _sha256(structure_source) != H9_STRUCTURE_QUEUE_SHA256:
        raise ValueError("H9 structure queue byte SHA256 drifted")
    windows, structure_payload_hash = _parse_structure_queue(structure_source)
    folds = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
        expected_structure_payload_hash=structure_payload_hash,
    )
    verify_h9_fold_records(
        windows,
        folds,
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
        expected_structure_payload_hash=structure_payload_hash,
    )
    fold_receipt_source = build_h9_fold_membership_receipt(
        implementation_receipt_sha256=implementation_receipt_sha256,
        structure_queue_sha256=H9_STRUCTURE_QUEUE_SHA256,
        windows=windows,
        folds=folds,
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
        expected_structure_payload_hash=structure_payload_hash,
        created_at=config.created_at,
    )
    verify_h9_fold_membership_receipt(
        fold_receipt_source,
        expected_implementation_receipt_sha256=implementation_receipt_sha256,
        expected_structure_queue_sha256=H9_STRUCTURE_QUEUE_SHA256,
        windows=windows,
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
        expected_structure_payload_hash=structure_payload_hash,
    )
    _publish_bytes_noreplace(config.fold_membership_receipt_path, fold_receipt_source)
    fold_receipt_sha256 = _sha256(fold_receipt_source)

    cache = load_metric_observation_cache(
        config.metric_cache_path,
        expected_metric_cache_hash=H9_OBSERVATION_CACHE_HASH,
    )
    frozen_ids = tuple(window.measurement_id for window in windows)
    run_1_path, run_1_artifacts, run_1_receipt = _execute_raw_run(
        "run-1",
        config=config,
        windows=windows,
        observations=cache.observations,
        frozen_ids=frozen_ids,
        config_sha256=research_hashes["strict_config_sha256"],
        research_receipt_sha256=research_receipt_sha256,
        implementation_receipt_sha256=implementation_receipt_sha256,
        fold_receipt_sha256=fold_receipt_sha256,
    )
    run_2_path, run_2_artifacts, run_2_receipt = _execute_raw_run(
        "run-2",
        config=config,
        windows=windows,
        observations=cache.observations,
        frozen_ids=frozen_ids,
        config_sha256=research_hashes["strict_config_sha256"],
        research_receipt_sha256=research_receipt_sha256,
        implementation_receipt_sha256=implementation_receipt_sha256,
        fold_receipt_sha256=fold_receipt_sha256,
    )
    if (
        run_1_artifacts.raw_predictions_bytes != run_2_artifacts.raw_predictions_bytes
        or run_1_artifacts.selection_audit_bytes != run_2_artifacts.selection_audit_bytes
    ):
        raise ValueError("H9 raw runs are not byte-identical")

    seal_source = build_h9_raw_seal_receipt(
        expected_code_commit=config.required_code_commit,
        expected_config_sha256=research_hashes["strict_config_sha256"],
        expected_research_gate_receipt_sha256=research_receipt_sha256,
        implementation_receipt_sha256=implementation_receipt_sha256,
        expected_structure_queue_sha256=H9_STRUCTURE_QUEUE_SHA256,
        expected_observation_cache_hash=H9_OBSERVATION_CACHE_HASH,
        fold_membership_receipt_sha256=fold_receipt_sha256,
        run_1_receipt_source=run_1_receipt,
        run_2_receipt_source=run_2_receipt,
        run_1_raw_artifacts=run_1_artifacts,
        run_2_raw_artifacts=run_2_artifacts,
        frozen_measurement_ids=frozen_ids,
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
        created_at=config.created_at,
    )
    verify_h9_raw_seal_receipt(
        seal_source,
        expected_code_commit=config.required_code_commit,
        expected_config_sha256=research_hashes["strict_config_sha256"],
        expected_research_gate_receipt_sha256=research_receipt_sha256,
        expected_implementation_receipt_sha256=implementation_receipt_sha256,
        expected_structure_queue_sha256=H9_STRUCTURE_QUEUE_SHA256,
        expected_observation_cache_hash=H9_OBSERVATION_CACHE_HASH,
        expected_fold_membership_receipt_sha256=fold_receipt_sha256,
        run_1_receipt_source=run_1_receipt,
        run_2_receipt_source=run_2_receipt,
        run_1_raw_artifacts=run_1_artifacts,
        run_2_raw_artifacts=run_2_artifacts,
        frozen_measurement_ids=frozen_ids,
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
    )
    _publish_bytes_noreplace(config.raw_seal_receipt_path, seal_source)
    return H9GTBlindRunResult(
        state="set01_gt_blind_sealed",
        fold_membership_receipt_path=config.fold_membership_receipt_path,
        run_1_path=run_1_path,
        run_2_path=run_2_path,
        raw_seal_receipt_path=config.raw_seal_receipt_path,
        raw_predictions_sha256=run_1_artifacts.raw_predictions_sha256,
        selection_audit_sha256=run_1_artifacts.selection_audit_sha256,
    )


def _execute_raw_run(
    run_id: str,
    *,
    config: H9GTBlindRunConfig,
    windows: Sequence[H9StructureWindow],
    observations: Sequence[MetricObservationV2],
    frozen_ids: Sequence[str],
    config_sha256: str,
    research_receipt_sha256: str,
    implementation_receipt_sha256: str,
    fold_receipt_sha256: str,
) -> tuple[Path, H9RawArtifacts, bytes]:
    predictions = []
    for window in windows:
        frozen_window = FrozenAssociationWindow(
            dataset_id=window.dataset_id,
            clip=window.clip,
            camera_id=window.camera_id,
            measurement_id=window.measurement_id,
            frame_start=window.frame_start,
            frame_end=window.frame_end,
            tracker_id=window.tracker_id,
            component_id=window.component_id,
        )
        raw_window = adapt_h9_raw_window(frozen_window, observations)
        predictions.append(estimate_h9_raw(raw_window))
    artifacts = build_h9_raw_artifacts(
        tuple(predictions),
        frozen_ids,
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
    )
    verify_h9_raw_artifacts(
        artifacts.raw_predictions_bytes,
        artifacts.selection_audit_bytes,
        frozen_ids,
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
    )
    receipt_source = build_h9_raw_run_receipt(
        run_id=run_id,
        code_commit=config.required_code_commit,
        config_sha256=config_sha256,
        research_gate_receipt_sha256=research_receipt_sha256,
        implementation_receipt_sha256=implementation_receipt_sha256,
        structure_queue_sha256=H9_STRUCTURE_QUEUE_SHA256,
        observation_cache_hash=H9_OBSERVATION_CACHE_HASH,
        fold_membership_receipt_sha256=fold_receipt_sha256,
        raw_artifacts=artifacts,
        frozen_measurement_ids=frozen_ids,
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
        created_at=config.created_at,
    )
    verify_h9_raw_run_receipt(
        receipt_source,
        expected_run_id=run_id,
        expected_code_commit=config.required_code_commit,
        expected_config_sha256=config_sha256,
        expected_research_gate_receipt_sha256=research_receipt_sha256,
        expected_implementation_receipt_sha256=implementation_receipt_sha256,
        expected_structure_queue_sha256=H9_STRUCTURE_QUEUE_SHA256,
        expected_observation_cache_hash=H9_OBSERVATION_CACHE_HASH,
        expected_fold_membership_receipt_sha256=fold_receipt_sha256,
        raw_artifacts=artifacts,
        frozen_measurement_ids=frozen_ids,
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
    )
    output_path = config.raw_output_root / run_id
    staging_path, persisted_files = _stage_run_checkpoint(
        output_path,
        {
            "raw_predictions.jsonl": artifacts.raw_predictions_bytes,
            "selection_audit.json": artifacts.selection_audit_bytes,
            "raw_run_receipt.json": receipt_source,
        },
    )
    try:
        persisted_artifacts = H9RawArtifacts(
            raw_predictions_bytes=persisted_files["raw_predictions.jsonl"],
            selection_audit_bytes=persisted_files["selection_audit.json"],
            raw_predictions_sha256=_sha256(persisted_files["raw_predictions.jsonl"]),
            selection_audit_sha256=_sha256(persisted_files["selection_audit.json"]),
        )
        verify_h9_raw_artifacts(
            persisted_artifacts.raw_predictions_bytes,
            persisted_artifacts.selection_audit_bytes,
            frozen_ids,
            expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
        )
        persisted_receipt_source = persisted_files["raw_run_receipt.json"]
        verify_h9_raw_run_receipt(
            persisted_receipt_source,
            expected_run_id=run_id,
            expected_code_commit=config.required_code_commit,
            expected_config_sha256=config_sha256,
            expected_research_gate_receipt_sha256=research_receipt_sha256,
            expected_implementation_receipt_sha256=implementation_receipt_sha256,
            expected_structure_queue_sha256=H9_STRUCTURE_QUEUE_SHA256,
            expected_observation_cache_hash=H9_OBSERVATION_CACHE_HASH,
            expected_fold_membership_receipt_sha256=fold_receipt_sha256,
            raw_artifacts=persisted_artifacts,
            frozen_measurement_ids=frozen_ids,
            expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
        )
        published = publish_directory_noreplace(staging_path, output_path)
        return published, persisted_artifacts, persisted_receipt_source
    finally:
        if staging_path.exists():
            shutil.rmtree(staging_path)


def _parse_structure_queue(source: bytes) -> tuple[tuple[H9StructureWindow, ...], str]:
    try:
        payload = load_json_mapping(source, "H9 structure queue")
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    if set(payload) != _STRUCTURE_FIELDS:
        raise ValueError("H9 structure queue has missing or extra top-level fields")
    _require_exact_int(payload["eligible_truth_count"], 101, "eligible_truth_count")
    _require_exact_int(payload["frozen_associated_count"], 78, "frozen_associated_count")
    _require_exact_int(payload["common_cohort_count"], 72, "common_cohort_count")
    if payload["measurement_ids_hash"] != H9_MEASUREMENT_IDS_HASH:
        raise ValueError("H9 structure queue measurement_ids_hash drifted")
    exclusions = payload["exclusions"]
    if type(exclusions) is not list or len(exclusions) != 6:
        raise ValueError("H9 structure queue exclusions must contain exactly six rows")
    fixed_conditions = payload["fixed_conditions"]
    if not isinstance(fixed_conditions, Mapping) or dict(fixed_conditions) != dict(
        H9_STRUCTURAL_CONDITIONS
    ):
        raise ValueError("H9 structure queue fixed conditions drifted")
    rows = payload["windows"]
    if type(rows) is not list:
        raise ValueError("H9 structure queue windows must be an exact list")
    structure_payload_hash = canonical_hash(rows)
    windows = parse_h9_structure_windows(
        cast(list[Mapping[str, object]], rows),
        expected_measurement_ids_hash=H9_MEASUREMENT_IDS_HASH,
        expected_structure_payload_hash=structure_payload_hash,
    )
    return windows, structure_payload_hash


def _stage_run_checkpoint(
    output_path: Path,
    files: Mapping[str, bytes],
) -> tuple[Path, dict[str, bytes]]:
    """Durably stage one immutable run checkpoint before its no-replace publish."""

    if set(files) != _RUN_FILE_NAMES:
        raise ValueError("H9 raw run filename set drifted")
    parent_descriptor = _open_directory_chain(output_path.parent, create=True)
    os.close(parent_descriptor)
    staging_path = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.", dir=output_path.parent))
    try:
        for name in sorted(files):
            _publish_bytes_noreplace(staging_path / name, files[name])
        if {path.name for path in staging_path.iterdir()} != _RUN_FILE_NAMES:
            raise ValueError("H9 raw run staging filename set drifted")
        persisted_files = {
            name: _read_regular_file(staging_path / name) for name in sorted(_RUN_FILE_NAMES)
        }
        return staging_path, persisted_files
    except Exception:
        if staging_path.exists():
            shutil.rmtree(staging_path)
        raise


def _reject_forbidden_path_strings(config: H9GTBlindRunConfig) -> None:
    paths: list[Path | str] = [
        config.literature_review_path,
        config.idea_to_code_matrix_path,
        config.preregistration_path,
        config.strict_config_path,
        config.research_gate_receipt_path,
        config.implementation_receipt_path,
        config.structure_queue_path,
        config.metric_cache_path,
        config.fold_membership_receipt_path,
        config.raw_output_root,
        config.raw_seal_receipt_path,
        *config.required_implementation_artifact_hashes.keys(),
    ]
    for value in paths:
        raw = os.fspath(value)
        normalized = raw.casefold().replace("\\", "/")
        if any(token in normalized for token in _FORBIDDEN_PATH_TOKENS):
            raise ValueError(f"forbidden H9 runner path: {raw}")
        if Path(normalized).suffix in _FORBIDDEN_SUFFIXES:
            raise ValueError(f"forbidden H9 runner asset suffix: {raw}")


def _reject_output_path_overlaps(config: H9GTBlindRunConfig) -> None:
    targets = {
        "fold_membership_receipt": _normalized_output_path(config.fold_membership_receipt_path),
        "run-1": _normalized_output_path(config.raw_output_root / "run-1"),
        "run-2": _normalized_output_path(config.raw_output_root / "run-2"),
        "raw_seal_receipt": _normalized_output_path(config.raw_seal_receipt_path),
    }
    ordered = tuple(targets.items())
    for index, (left_label, left_path) in enumerate(ordered):
        for right_label, right_path in ordered[index + 1 :]:
            if (
                left_path == right_path
                or left_path in right_path.parents
                or right_path in left_path.parents
            ):
                raise ValueError(f"H9 output targets overlap: {left_label} and {right_label}")


def _normalized_output_path(path: Path) -> Path:
    absolute = os.path.abspath(path)
    return Path(unicodedata.normalize("NFD", absolute).casefold())


def _reject_existing_targets(config: H9GTBlindRunConfig) -> None:
    for path in (
        config.fold_membership_receipt_path,
        config.raw_output_root / "run-1",
        config.raw_output_root / "run-2",
        config.raw_seal_receipt_path,
    ):
        if _target_exists_nofollow(path):
            raise FileExistsError(f"H9 no-replace target already exists: {path}")


def _read_regular_file(path: Path) -> bytes:
    path = Path(path)
    try:
        parent_descriptor = _open_directory_chain(path.parent, create=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"H9 input must be a regular file: {path}") from exc
    try:
        status = os.stat(path.name, dir_fd=parent_descriptor, follow_symlinks=False)
        if stat.S_ISLNK(status.st_mode) or not stat.S_ISREG(status.st_mode):
            raise ValueError(f"H9 input must be a regular non-symlink file: {path}")
        descriptor = os.open(
            path.name,
            _READ_ONLY | _NO_FOLLOW,
            dir_fd=parent_descriptor,
        )
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError(f"H9 input must be a regular file: {path}")
            return handle.read()
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(f"H9 input must be a regular file: {path}") from exc
    finally:
        os.close(parent_descriptor)


def _publish_bytes_noreplace(path: Path, payload: bytes) -> None:
    if type(payload) is not bytes:
        raise TypeError("published H9 payload must be exact bytes")
    parent_descriptor = _open_directory_chain(path.parent, create=True)
    temporary_name = f".{path.name}.{secrets.token_hex(8)}"
    linked = False
    try:
        descriptor = os.open(
            temporary_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NO_FOLLOW,
            0o600,
            dir_fd=parent_descriptor,
        )
        try:
            with os.fdopen(descriptor, "wb", closefd=False) as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            os.close(descriptor)
        os.link(
            temporary_name,
            path.name,
            src_dir_fd=parent_descriptor,
            dst_dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        linked = True
        try:
            os.unlink(temporary_name, dir_fd=parent_descriptor)
            os.fsync(parent_descriptor)
        except OSError as exc:
            raise H9FilePublishDurabilityError(path, exc) from exc
    finally:
        if not linked:
            try:
                os.unlink(temporary_name, dir_fd=parent_descriptor)
            except FileNotFoundError:
                pass
        os.close(parent_descriptor)


def _open_directory_chain(path: Path, *, create: bool) -> int:
    absolute = Path(os.path.abspath(path))
    descriptor = os.open(absolute.anchor, _READ_ONLY | _DIRECTORY)
    try:
        for component in absolute.parts[1:]:
            try:
                status = os.stat(component, dir_fd=descriptor, follow_symlinks=False)
            except FileNotFoundError:
                if not create:
                    raise FileNotFoundError(f"H9 directory does not exist: {path}") from None
                os.mkdir(component, 0o700, dir_fd=descriptor)
                os.fsync(descriptor)
                status = os.stat(component, dir_fd=descriptor, follow_symlinks=False)
            if stat.S_ISLNK(status.st_mode):
                raise ValueError(f"H9 path contains a symlink: {path}")
            if not stat.S_ISDIR(status.st_mode):
                raise ValueError(f"H9 path component is not a directory: {path}")
            next_descriptor = os.open(
                component,
                _READ_ONLY | _DIRECTORY | _NO_FOLLOW,
                dir_fd=descriptor,
            )
            os.close(descriptor)
            descriptor = next_descriptor
        return descriptor
    except Exception:
        os.close(descriptor)
        raise


def _target_exists_nofollow(path: Path) -> bool:
    try:
        parent_descriptor = _open_directory_chain(path.parent, create=False)
    except FileNotFoundError:
        return False
    try:
        try:
            os.stat(path.name, dir_fd=parent_descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return True
    finally:
        os.close(parent_descriptor)


def _require_exact_int(value: object, expected: int, label: str) -> None:
    if type(value) is not int or value != expected:
        raise ValueError(f"H9 structure queue {label} must equal {expected}")


def _verify_checkout_provenance(
    repo_root: Path,
    required_code_commit: str,
    artifact_hashes: Mapping[str, str],
) -> None:
    if set(artifact_hashes) != _REQUIRED_IMPLEMENTATION_ARTIFACT_PATHS:
        raise ValueError("H9 implementation artifact path set drifted")
    root = Path(os.path.abspath(repo_root))
    descriptor = _open_directory_chain(root, create=False)
    os.close(descriptor)

    top_level = _git(root, "rev-parse", "--show-toplevel")
    if top_level.returncode != 0 or Path(top_level.stdout.strip()) != root:
        raise ValueError("H9 checkout repository root drifted")
    commit = _git(root, "rev-parse", "--verify", f"{required_code_commit}^{{commit}}")
    if commit.returncode != 0 or commit.stdout.strip() != required_code_commit:
        raise ValueError("H9 required code commit is unavailable")
    ancestor = _git(root, "merge-base", "--is-ancestor", required_code_commit, "HEAD")
    if ancestor.returncode != 0:
        raise ValueError("H9 required code commit is not an ancestor of HEAD")
    diff = _git(root, "diff", "--quiet", required_code_commit, "--", "backend")
    if diff.returncode != 0:
        raise ValueError("H9 checkout backend drifted from the required code commit")
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "--", "backend")
    if untracked.returncode != 0 or untracked.stdout.strip():
        raise ValueError("H9 checkout contains untracked backend code")

    for relative_text in sorted(artifact_hashes):
        relative = PurePosixPath(relative_text)
        if (
            relative.is_absolute()
            or not relative.parts
            or relative.parts[0] != "backend"
            or any(part in {"", ".", ".."} for part in relative.parts)
            or "\\" in relative_text
        ):
            raise ValueError(f"invalid H9 implementation artifact path: {relative_text}")
        source = _read_regular_file(root.joinpath(*relative.parts))
        if _sha256(source) != artifact_hashes[relative_text]:
            raise ValueError(f"H9 implementation artifact hash drifted: {relative_text}")


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    try:
        return subprocess.run(
            ["git", *args],
            cwd=repo_root,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise ValueError("H9 Git provenance command failed") from exc


def _sha256(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()
