from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from domain.speed.evidence import MatchStatus, SpeedGroundTruthMatch
from domain.speed.interval_calibration import (
    IntervalCalibrationFit,
    IntervalCalibrationSample,
    build_set03_calibration_blocks,
    fit_interval_calibrations_by_profile,
)

from ops.evidence.core import (
    canonical_hash,
    load_match_results_csv,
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


@dataclass(frozen=True)
class _ProfileInput:
    profile: str
    manifest: dict[str, Any]
    matches: dict[tuple[str, str, str], SpeedGroundTruthMatch]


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
    inputs = tuple(_load_profile_input(run_root / profile, profile) for profile in _PROFILES)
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
                "manifest_sha256": sha256_file(run_root / item.profile / "manifest.json"),
                "match_results_sha256": sha256_file(
                    run_root / item.profile / "match_results.csv"
                ),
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
    _write_yaml_noreplace(output_path, payload)
    return FrozenRunIndex.from_yaml(output_path)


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
    rows: dict[tuple[str, str, str], SpeedGroundTruthMatch] = {}
    for match in load_match_results_csv(run_dir / "match_results.csv"):
        if match.status is not MatchStatus.MATCHED:
            continue
        if match.measurement_id is None:
            raise ValueError(f"Set03 {profile} matched row requires measurement_id")
        key = (match.clip, match.camera_id, match.measurement_id)
        if key in rows:
            raise ValueError(f"Set03 {profile} has duplicate matched measurement_id")
        rows[key] = match
    return _ProfileInput(profile=profile, manifest=manifest, matches=rows)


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
        identities = {_truth_identity(item.matches[key]) for item in inputs}
        if len(identities) != 1:
            raise ValueError(f"Set03 common truth identity mismatch: {key[2]}")


def _truth_identity(match: SpeedGroundTruthMatch) -> tuple[object, ...]:
    return (
        match.tracker_id,
        match.measurement_line,
        match.gt_speed_kmh,
        match.class_name,
        match.lane_id,
        match.truth_frame_index,
        match.eligible_group,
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


def _write_yaml_noreplace(output_path: Path, payload: dict[str, object]) -> None:
    temporary = output_path.with_name(f".{output_path.name}.part")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(temporary)
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)
        rename_directory_noreplace(temporary, output_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
