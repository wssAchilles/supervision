from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from domain.speed.evidence import MatchStatus, SpeedGroundTruthEvent, SpeedGroundTruthMatch
from domain.speed.interval_calibration import (
    IntervalCalibrationFit,
    IntervalCalibrationSample,
    build_set03_calibration_blocks,
    fit_interval_calibrations_by_profile,
)

from ops.evidence.core import (
    canonical_hash,
    load_match_results_csv,
    load_truth_events_csv,
    sha256_file,
    verify_run,
)
from ops.evidence.frozen_run_index import FrozenRunIndex
from ops.evidence.publish import rename_directory_noreplace

_PROFILES = (
    "baseline_regression",
    "kalman",
    "adaptive_fusion",
    "full",
)
_UTFPR_FPS = 30.15
_SHARED_PROVENANCE_FIELDS = (
    "observation_cache_hash",
    "association_hash",
    "model_weights_hash",
    "configuration_hash",
)
_INPUT_PROVENANCE_FIELDS = (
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


@dataclass(frozen=True)
class _ProfileInput:
    profile: str
    manifest: dict[str, Any]
    matches: dict[tuple[str, str, str], SpeedGroundTruthMatch]
    truths: dict[tuple[str, str, str], SpeedGroundTruthEvent]
    truth_events_sha256: str


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Freeze UTFPR Set03 interval calibration")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    index = freeze_set03_calibration(args.run_root, args.output)
    print(f"frozen: {args.output}")
    print(f"contract_sha256: {index.contract_sha256}")
    print(f"source_sha256: {index.source_hash}")


def freeze_set03_calibration(run_root: Path, output_path: Path) -> FrozenRunIndex:
    inputs = tuple(_snapshot_profile_input(run_root / profile, profile) for profile in _PROFILES)
    _require_shared_provenance(inputs)
    common_keys = set.intersection(*(set(item.matches) for item in inputs))
    if not common_keys:
        raise ValueError("Set03 calibration requires a common matched cohort")
    _require_common_truth_identity(inputs, common_keys)

    samples_by_profile: dict[str, list[IntervalCalibrationSample]] = {}
    input_hashes: dict[str, str] = {}
    for item in inputs:
        rows = [item.matches[key] for key in sorted(common_keys)]
        samples_by_profile[item.profile] = [_calibration_sample(item.profile, row) for row in rows]
        input_hashes[item.profile] = canonical_hash(
            {
                "profile": item.profile,
                "fps": _UTFPR_FPS,
                "validation_block_seconds": 60,
                "provenance": {
                    field: item.manifest.get(field) for field in _INPUT_PROVENANCE_FIELDS
                },
                "truth_events_sha256": item.truth_events_sha256,
                "samples": [_sample_hash_row(row) for row in rows],
            }
        )

    fits = fit_interval_calibrations_by_profile(
        build_set03_calibration_blocks(
            sample for profile in _PROFILES for sample in samples_by_profile[profile]
        )
    )
    contract = _frozen_contract(fits, input_hashes)
    payload: dict[str, object] = {
        "frozen_contract": contract,
        "contract_sha256": canonical_hash(contract),
    }
    return _write_yaml_noreplace(output_path, payload)


def _snapshot_profile_input(run_dir: Path, profile: str) -> _ProfileInput:
    before = _tree_identity(run_dir, profile)
    with tempfile.TemporaryDirectory(prefix=f"set03-{profile}-") as temporary:
        snapshot = Path(temporary) / "run"
        try:
            shutil.copytree(run_dir, snapshot, symlinks=True)
        except FileNotFoundError as exc:
            raise ValueError(f"Set03 {profile} source run changed while snapshotting") from exc
        snapshot_identity = _tree_identity(snapshot, profile)
        after = _tree_identity(run_dir, profile)
        if before != snapshot_identity or snapshot_identity != after:
            raise ValueError(f"Set03 {profile} source run changed while snapshotting")
        _reject_snapshot_symlinks(snapshot, profile)
        return _load_profile_input(snapshot, profile)


def _tree_identity(run_dir: Path, profile: str) -> str:
    if run_dir.is_symlink():
        raise ValueError(f"Set03 {profile} source run must not be a symlink")
    if not run_dir.is_dir():
        raise ValueError(f"Set03 {profile} source run is missing")
    entries: list[dict[str, str]] = []
    for path in sorted(run_dir.rglob("*"), key=lambda item: item.relative_to(run_dir).as_posix()):
        entry = {"path": path.relative_to(run_dir).as_posix()}
        if path.is_symlink():
            entry.update(kind="symlink", target=str(path.readlink()))
        elif path.is_dir():
            entry["kind"] = "directory"
        elif path.is_file():
            entry.update(kind="file", sha256=sha256_file(path))
        else:
            raise ValueError(f"Set03 {profile} source run contains a special file")
        entries.append(entry)
    return canonical_hash(entries)


def _reject_snapshot_symlinks(snapshot: Path, profile: str) -> None:
    if snapshot.is_symlink() or any(path.is_symlink() for path in snapshot.rglob("*")):
        raise ValueError(f"Set03 {profile} snapshot must not contain symlinks")


def _load_profile_input(run_dir: Path, profile: str) -> _ProfileInput:
    errors = verify_run(run_dir, require_clean=True, require_formal=True)
    if errors:
        raise ValueError(f"invalid Set03 {profile} run: {'; '.join(errors)}")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Set03 {profile} manifest must be an object")
    if manifest.get("experiment_profile") != profile:
        raise ValueError(f"Set03 {profile} experiment_profile mismatch")
    if manifest.get("formal") is not True:
        raise ValueError(f"Set03 {profile} requires formal=true")
    if manifest.get("formal_finalized") is not True:
        raise ValueError(f"Set03 {profile} requires formal_finalized=true")
    if manifest.get("formal_status") != "verified":
        raise ValueError(f"Set03 {profile} formal_status must be verified")
    if manifest.get("formal_verification_errors") != []:
        raise ValueError(f"Set03 {profile} formal_verification_errors must be empty")
    if manifest.get("dataset_split") != "validation":
        raise ValueError(f"Set03 {profile} dataset_split must be validation")
    configuration = manifest.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError(f"Set03 {profile} configuration must be an object")
    if configuration.get("dataset_id") != "utfpr":
        raise ValueError(f"Set03 {profile} configuration dataset_id must be utfpr")
    if configuration.get("dataset_split") != "validation":
        raise ValueError(f"Set03 {profile} configuration dataset_split must be validation")
    if configuration.get("input_mode") != "interval_association":
        raise ValueError(
            f"Set03 {profile} configuration input_mode must be interval_association"
        )
    if manifest.get("configuration_hash") != canonical_hash(configuration):
        raise ValueError(f"Set03 {profile} configuration_hash mismatch")
    truths: dict[tuple[str, str, str], SpeedGroundTruthEvent] = {}
    for truth in load_truth_events_csv(run_dir / "truth_events.csv"):
        key = (truth.clip, truth.camera_id, truth.measurement_id)
        if key in truths:
            raise ValueError(f"Set03 {profile} has duplicate truth measurement_id")
        truths[key] = truth
    rows: dict[tuple[str, str, str], SpeedGroundTruthMatch] = {}
    for match in load_match_results_csv(run_dir / "match_results.csv"):
        if match.status is not MatchStatus.MATCHED:
            continue
        if match.measurement_id is None:
            raise ValueError(f"Set03 {profile} matched row requires measurement_id")
        key = (match.clip, match.camera_id, match.measurement_id)
        if key in rows:
            raise ValueError(f"Set03 {profile} has duplicate matched measurement_id")
        matched_truth = truths.get(key)
        if matched_truth is None:
            raise ValueError(f"Set03 {profile} matched row has no corresponding truth")
        _require_match_truth_correspondence(profile, match, matched_truth)
        rows[key] = match
    return _ProfileInput(
        profile=profile,
        manifest=manifest,
        matches=rows,
        truths=truths,
        truth_events_sha256=sha256_file(run_dir / "truth_events.csv"),
    )


def _require_match_truth_correspondence(
    profile: str,
    match: SpeedGroundTruthMatch,
    truth: SpeedGroundTruthEvent,
) -> None:
    fields = (
        ("measurement_line", match.measurement_line, truth.measurement_line),
        ("gt_speed_kmh", match.gt_speed_kmh, truth.gt_speed_kmh),
        ("class_name", match.class_name, truth.class_name),
        ("lane_id", match.lane_id, truth.lane_id),
        ("truth_crossing_time_s", match.truth_crossing_time_s, truth.timestamp_s),
        ("truth_frame_index", match.truth_frame_index, truth.frame_index),
        ("eligible_group", match.eligible_group, truth.eligible_group),
    )
    for field_name, match_value, truth_value in fields:
        if match_value != truth_value:
            raise ValueError(
                f"Set03 {profile} matched row {field_name} differs from truth identity"
            )


def _require_shared_provenance(inputs: tuple[_ProfileInput, ...]) -> None:
    for field_name in _SHARED_PROVENANCE_FIELDS:
        values = {item.manifest.get(field_name) for item in inputs}
        for value in values:
            _require_sha256(value, field_name)
        if len(values) != 1:
            raise ValueError(f"Set03 profile runs disagree on {field_name}")


def _require_common_truth_identity(
    inputs: tuple[_ProfileInput, ...],
    common_keys: set[tuple[str, str, str]],
) -> None:
    for key in common_keys:
        identities = {
            (item.matches[key].tracker_id, _truth_identity(item.truths[key])) for item in inputs
        }
        if len(identities) != 1:
            raise ValueError(f"Set03 common truth identity mismatch: {key[2]}")


def _truth_identity(truth: SpeedGroundTruthEvent) -> tuple[object, ...]:
    return (
        truth.dataset_id,
        truth.measurement_line,
        truth.gt_speed_kmh,
        truth.class_name,
        truth.lane_id,
        truth.frame_index,
        truth.frame_start,
        truth.frame_end,
        truth.anchor_bbox_xyxy,
        truth.eligible_group,
        truth.timestamp_s,
        truth.source,
        truth.confidence,
    )


def _require_sha256(value: object, field_name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field_name} must be a lowercase SHA256 digest")


def _calibration_sample(profile: str, match: SpeedGroundTruthMatch) -> IntervalCalibrationSample:
    if match.eligible_group != "Set03":
        raise ValueError(f"Set03 {profile} matched row eligible_group must be Set03")
    if match.truth_frame_index is None:
        raise ValueError(f"Set03 {profile} matched row requires truth_frame_index")
    if match.gt_speed_kmh is None or match.predicted_speed_kmh is None:
        raise ValueError(f"Set03 {profile} matched row requires speed values")
    if match.speed_uncertainty_kmh is None:
        raise ValueError(f"Set03 {profile} matched row requires speed uncertainty")
    return IntervalCalibrationSample(
        profile=profile,
        timestamp_s=match.truth_frame_index / _UTFPR_FPS,
        gt_speed_kmh=match.gt_speed_kmh,
        predicted_speed_kmh=match.predicted_speed_kmh,
        speed_uncertainty_kmh=match.speed_uncertainty_kmh,
    )


def _sample_hash_row(match: SpeedGroundTruthMatch) -> dict[str, object]:
    return {
        "clip": match.clip,
        "camera_id": match.camera_id,
        "measurement_id": match.measurement_id,
        "truth_frame_index": match.truth_frame_index,
        "gt_speed_kmh": match.gt_speed_kmh,
        "predicted_speed_kmh": match.predicted_speed_kmh,
        "speed_uncertainty_kmh": match.speed_uncertainty_kmh,
    }


def _frozen_contract(
    fits: dict[str, IntervalCalibrationFit],
    input_hashes: dict[str, str],
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "validation_set": "Set03",
        "validation_block_seconds": 60,
        "authorized_test_sets": ["Set02", "Set04", "Set05"],
        "profiles": {
            profile: {
                "calibration": {
                    "p50_radius": fits[profile].calibration.p50_radius,
                    "p90_radius": fits[profile].calibration.p90_radius,
                },
                "validation_block_ids": list(fits[profile].validation_block_ids),
                "input_sha256": input_hashes[profile],
                "sample_count": fits[profile].sample_count,
                "cluster_bootstrap": {
                    "iterations": fits[profile].cluster_bootstrap_iterations,
                    "seed": fits[profile].cluster_bootstrap_seed,
                },
            }
            for profile in _PROFILES
        },
    }


def _write_yaml_noreplace(
    output_path: Path,
    payload: dict[str, object],
) -> FrozenRunIndex:
    output_path = _output_path_without_symlink_parents(output_path)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".part",
        dir=output_path.parent,
    )
    temporary = Path(temporary_name)
    owned_identity = _file_identity(os.fstat(file_descriptor))
    try:
        with os.fdopen(os.dup(file_descriptor), "w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        expected_snapshot = _file_snapshot(os.fstat(file_descriptor))
        expected_sha256 = _file_sha256(file_descriptor)
        staged_index = FrozenRunIndex.from_yaml(temporary)
        if staged_index.source_hash != expected_sha256 or not _staging_matches(
            file_descriptor,
            temporary,
            expected_snapshot=expected_snapshot,
            expected_sha256=expected_sha256,
        ):
            raise ValueError("frozen run index staging file changed before publication")
        rename_directory_noreplace(temporary, output_path)
        published_snapshot = os.lstat(output_path)
        if not _staging_matches(
            file_descriptor,
            output_path,
            expected_snapshot=expected_snapshot,
            expected_sha256=expected_sha256,
        ):
            _unlink_if_identity(output_path, _file_identity(published_snapshot))
            raise ValueError("frozen run index staging file changed during publication")
        try:
            index = FrozenRunIndex.from_yaml(output_path)
            if index.source_hash != expected_sha256 or not _staging_matches(
                file_descriptor,
                output_path,
                expected_snapshot=expected_snapshot,
                expected_sha256=expected_sha256,
            ):
                raise ValueError("frozen run index staging file changed after publication")
            return index
        except BaseException:
            _unlink_if_identity(output_path, owned_identity)
            raise
    except BaseException:
        _unlink_if_identity(temporary, owned_identity)
        _unlink_if_identity(output_path, owned_identity)
        raise
    finally:
        os.close(file_descriptor)


def _output_path_without_symlink_parents(output_path: Path) -> Path:
    absolute = Path(os.path.abspath(output_path))
    if len(absolute.parts) < 2:
        raise ValueError("frozen run index output path is invalid")
    current = Path(absolute.anchor)
    for component in absolute.parts[1:-1]:
        current /= component
        try:
            path_stat = os.lstat(current)
        except OSError as exc:
            raise ValueError("frozen run index parent directory is invalid") from exc
        if stat.S_ISLNK(path_stat.st_mode):
            raise ValueError("frozen run index path must not contain a symbolic link")
        if not stat.S_ISDIR(path_stat.st_mode):
            raise ValueError("frozen run index parent directory is invalid")
    return absolute


def _file_identity(path_stat: os.stat_result) -> tuple[int, int, int]:
    return (
        path_stat.st_dev,
        path_stat.st_ino,
        stat.S_IFMT(path_stat.st_mode),
    )


def _file_snapshot(path_stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return (*_file_identity(path_stat), path_stat.st_size, path_stat.st_mtime_ns)


def _staging_matches(
    file_descriptor: int,
    path: Path,
    *,
    expected_snapshot: tuple[int, int, int, int, int],
    expected_sha256: str,
) -> bool:
    try:
        path_stat = os.lstat(path)
    except FileNotFoundError:
        return False
    return (
        _file_snapshot(path_stat) == expected_snapshot
        and _file_sha256(file_descriptor) == expected_sha256
    )


def _file_sha256(file_descriptor: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while chunk := os.pread(file_descriptor, 1024 * 1024, offset):
        digest.update(chunk)
        offset += len(chunk)
    return digest.hexdigest()


def _unlink_if_identity(path: Path, expected: tuple[int, int, int]) -> None:
    try:
        current = os.lstat(path)
    except FileNotFoundError:
        return
    if _file_identity(current) == expected:
        path.unlink()


if __name__ == "__main__":
    main()
