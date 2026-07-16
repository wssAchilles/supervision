from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import yaml
from domain.speed.interval_calibration import IntervalCalibration

from ops.evidence.core import canonical_hash
from ops.evidence.frozen_run_index import _read_regular_file_without_symlinks
from ops.evidence.locked_test_protocol import _UniqueKeyLoader
from ops.evidence.utfpr.locked_test.execution_contract import (
    LockedIntervalExecutionContract,
    validate_locked_execution_contract,
)


@dataclass(frozen=True)
class LockedAlgorithmInputs:
    primary_lane_affines: Mapping[str, tuple[float, float]]
    baseline_lane_affines: Mapping[str, tuple[float, float]]
    baseline_point_calibration_hash: str
    interval_calibration: IntervalCalibration
    interval_calibration_input_hash: str
    interval_calibration_sample_count: int
    interval_calibration_block_ids: tuple[str, ...]
    candidate_config_path: Path
    candidate_config_sha256: str
    candidate_metrics_path: Path
    candidate_metrics_sha256: str
    interval_calibration_path: Path
    interval_calibration_sha256: str


def load_locked_algorithm_inputs(
    contract: LockedIntervalExecutionContract,
    *,
    repo_root: Path,
) -> LockedAlgorithmInputs:
    if not isinstance(contract, LockedIntervalExecutionContract):
        raise TypeError("contract must be a LockedIntervalExecutionContract")
    contract = validate_locked_execution_contract(contract)
    root = Path(os.path.abspath(repo_root))
    candidate_path = _repo_path(root, contract.candidate_config_path)
    candidate_path, candidate_source, candidate_sha256 = _read_snapshot(
        candidate_path,
        "locked candidate config",
    )
    if candidate_sha256 != contract.candidate_config_sha256:
        raise ValueError("locked candidate config hash mismatch")
    candidate = _yaml_mapping(candidate_source, candidate_path, "locked candidate config")
    estimator = _mapping(candidate.get("estimator"), "candidate estimator")
    if estimator.get("method") != "interval_ols" or estimator.get("fps") != 30.15:
        raise ValueError("locked candidate estimator differs from interval_ols at 30.15 FPS")
    interval_section = _mapping(
        candidate.get("interval_calibration"),
        "candidate interval calibration",
    )
    if interval_section.get("for_locked_test_application") is not True:
        raise ValueError("interval calibration is not admitted for locked test application")

    set01 = _mapping(candidate.get("set01"), "candidate Set01")
    primary_calibration = _mapping(
        set01.get("calibration"),
        "candidate Set01 calibration",
    )
    if primary_calibration.get("mode") != "per_lane_affine":
        raise ValueError("primary calibration must be per_lane_affine")
    primary_lane_affines = _lane_affines(
        primary_calibration.get("lanes"),
        "primary lane affines",
    )

    development_dir = _repo_path(
        root,
        Path(_text(set01.get("development_dir"), "Set01 development_dir")),
    )
    candidate_metrics_path = development_dir / "candidate_metrics.json"
    candidate_metrics_path, candidate_metrics_source, candidate_metrics_sha256 = _read_snapshot(
        candidate_metrics_path,
        "Set01 candidate metrics",
    )
    if candidate_metrics_sha256 != contract.set01_candidate_metrics_sha256:
        raise ValueError("Set01 candidate metrics hash mismatch")
    candidate_metrics = _json_mapping(
        candidate_metrics_source,
        candidate_metrics_path,
        "Set01 candidate metrics",
    )
    candidates = _mapping(candidate_metrics.get("candidates"), "candidate metrics candidates")
    baseline = _mapping(candidates.get("baseline_regression"), "baseline candidate")
    baseline_identity = _mapping(baseline.get("candidate"), "baseline candidate identity")
    if (
        baseline_identity.get("candidate_id") != "baseline_regression"
        or baseline_identity.get("kind") != "baseline_regression"
    ):
        raise ValueError("baseline candidate identity mismatch")
    diagnostic = _mapping(
        baseline.get("resubstitution_diagnostic"),
        "baseline resubstitution diagnostic",
    )
    baseline_calibration = _mapping(
        diagnostic.get("calibration"),
        "baseline calibration",
    )
    if baseline_calibration.get("mode") != "per_lane_affine":
        raise ValueError("baseline calibration must be per_lane_affine")
    baseline_lane_affines = _lane_affines(
        baseline_calibration.get("lane_affines"),
        "baseline lane affines",
    )

    output = _mapping(candidate.get("output"), "candidate output")
    interval_path = (
        _repo_path(root, Path(_text(output.get("path"), "candidate output path")))
        / "interval_calibration.json"
    )
    interval_path, interval_source, interval_sha256 = _read_snapshot(
        interval_path,
        "Set03 interval calibration",
    )
    if interval_sha256 != contract.set03_interval_calibration_sha256:
        raise ValueError("Set03 interval calibration hash mismatch")
    interval_payload = _json_mapping(
        interval_source,
        interval_path,
        "Set03 interval calibration",
    )
    if interval_payload.get("profile") != "interval_ols":
        raise ValueError("interval calibration profile must be interval_ols")
    calibration = _mapping(interval_payload.get("calibration"), "interval calibration radii")
    input_hash = _sha256(
        interval_payload.get("calibration_input_hash"),
        "interval calibration input hash",
    )
    sample_count = interval_payload.get("sample_count")
    if type(sample_count) is not int or sample_count <= 0:
        raise ValueError("interval calibration sample_count must be positive")
    block_ids_value = interval_payload.get("validation_block_ids")
    if not isinstance(block_ids_value, list) or not block_ids_value:
        raise ValueError("interval calibration validation_block_ids must be non-empty")
    block_ids = tuple(_text(value, "validation block ID") for value in block_ids_value)
    if len(set(block_ids)) != len(block_ids):
        raise ValueError("interval calibration validation_block_ids must be unique")

    return LockedAlgorithmInputs(
        primary_lane_affines=MappingProxyType(primary_lane_affines),
        baseline_lane_affines=MappingProxyType(baseline_lane_affines),
        baseline_point_calibration_hash=canonical_hash(baseline_calibration),
        interval_calibration=IntervalCalibration(
            p50_radius=_finite(calibration.get("p50_radius"), "p50_radius"),
            p90_radius=_finite(calibration.get("p90_radius"), "p90_radius"),
        ),
        interval_calibration_input_hash=input_hash,
        interval_calibration_sample_count=sample_count,
        interval_calibration_block_ids=block_ids,
        candidate_config_path=candidate_path,
        candidate_config_sha256=contract.candidate_config_sha256,
        candidate_metrics_path=candidate_metrics_path,
        candidate_metrics_sha256=contract.set01_candidate_metrics_sha256,
        interval_calibration_path=interval_path,
        interval_calibration_sha256=contract.set03_interval_calibration_sha256,
    )


def _repo_path(root: Path, relative_path: Path) -> Path:
    if relative_path.is_absolute():
        raise ValueError("locked input paths must be repository-relative")
    absolute = Path(os.path.abspath(root / relative_path))
    if not absolute.is_relative_to(root):
        raise ValueError("locked input path escapes repository root")
    return absolute


def _read_snapshot(path: Path, label: str) -> tuple[Path, bytes, str]:
    try:
        source_path, content = _read_regular_file_without_symlinks(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid {label}: {path}") from exc
    return source_path, content, hashlib.sha256(content).hexdigest()


def _yaml_mapping(content: bytes, path: Path, label: str) -> dict[str, object]:
    try:
        value = yaml.load(content.decode("utf-8"), Loader=_UniqueKeyLoader)
    except (UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid {label}: {path}") from exc
    return dict(_mapping(value, label))


def _json_mapping(content: bytes, path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(content)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid {label}: {path}") from exc
    return dict(_mapping(value, label))


def _lane_affines(value: object, label: str) -> dict[str, tuple[float, float]]:
    lanes = _mapping(value, label)
    if set(lanes) != {"1", "2", "3"}:
        raise ValueError(f"{label} must contain exactly lanes 1, 2, and 3")
    result: dict[str, tuple[float, float]] = {}
    for lane_id, affine_value in lanes.items():
        affine = _mapping(affine_value, f"{label} lane {lane_id}")
        slope = _finite(affine.get("slope"), f"{label} lane {lane_id} slope")
        offset = _finite(affine.get("offset"), f"{label} lane {lane_id} offset")
        if slope <= 0.0:
            raise ValueError(f"{label} lane {lane_id} slope must be positive")
        result[lane_id] = (slope, offset)
    return result


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a string-key mapping")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _sha256(value: object, label: str) -> str:
    text = _text(value, label)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return text
