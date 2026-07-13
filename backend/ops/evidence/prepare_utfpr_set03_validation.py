from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from infrastructure.benchmarks.utfpr import UTFPRSpeedAdapter, build_utfpr_associations
from infrastructure.benchmarks.utfpr_metric_candidate import (
    UTFPRMetricCandidateParameters,
    load_utfpr_metric_candidate_parameters,
    metric_candidate_calibration_config_payload,
    metric_candidate_v2_metadata,
)

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_observation_cache,
    load_observation_cache_manifest,
    sha256_file,
    write_ground_truth_associations_csv,
    write_truth_events_csv,
)
from ops.evidence.prepare_utfpr import (
    build_association_audit_rows,
    load_utfpr_pilot_config,
)
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.replay import validate_interval_association_coverage

_AUDIT_FIELDS = (
    "audit_rank",
    "selection_hash",
    "dataset_id",
    "clip",
    "camera_id",
    "measurement_id",
    "frame_index",
    "frame_start",
    "frame_end",
    "class_name",
    "lane_id",
    "gt_speed_kmh",
    "anchor_bbox_xyxy",
    "association_status",
    "tracker_id",
    "spatial_compatible",
    "temporal_overlap_frames",
    "exclusion_reason",
)
_WINDOW_EXCLUSION_REASON = "truth_window_outside_decoded_range"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build UTFPR Set03 validation bundle")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        prepare_set03_validation_bundle(
            args.config,
            parameters_path=args.parameters,
            cache_dir=args.cache_dir,
            truth_path=args.truth,
            output_dir=args.output_dir,
        )
    )
    return 0


def prepare_set03_validation_bundle(
    config_path: Path,
    *,
    parameters_path: Path,
    cache_dir: Path,
    truth_path: Path,
    output_dir: Path,
) -> str:
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"output already exists: {output_dir}")
    _require_regular_file(config_path, "UTFPR config")
    _require_regular_file(parameters_path, "UTFPR metric candidate parameters")
    _require_regular_file(truth_path, "UTFPR Set03 truth")
    _require_cache_directory(cache_dir)
    config_hash = sha256_file(config_path)
    parameters_hash = sha256_file(parameters_path)
    parameters = load_utfpr_metric_candidate_parameters(parameters_path)
    if parameters.source_sha256 != parameters_hash:
        raise ValueError("UTFPR metric candidate parameters changed while loading")
    truth_hash = sha256_file(truth_path)
    cache_manifest_hash = sha256_file(cache_dir / "cache_manifest.json")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.",
            suffix=".part",
            dir=output_dir.parent,
        )
    )
    published = False
    try:
        copied_cache = temporary / "observation_cache"
        shutil.copytree(cache_dir, copied_cache)
        _require_cache_directory(copied_cache)
        if (
            sha256_file(copied_cache / "cache_manifest.json")
            != cache_manifest_hash
        ):
            raise ValueError("copied cache manifest SHA256 mismatch")
        observations, cache_hash = load_observation_cache(copied_cache)
        cache_manifest = load_observation_cache_manifest(copied_cache)

        runtime = load_utfpr_pilot_config(config_path, set_id="Set01")
        if runtime.source_hash != config_hash:
            raise ValueError("UTFPR config changed while loading validation settings")
        if runtime.ambiguity_coverage_margin != 0.05:
            raise ValueError("UTFPR Set03 ambiguity_coverage_margin must be 0.05")
        frame_start, frame_end = _validate_candidate_cache_manifest(
            cache_manifest,
            config_hash=config_hash,
            parameters=parameters,
            truth_hash=truth_hash,
        )
        truths = UTFPRSpeedAdapter().load_ground_truth(
            truth_path,
            set_id="Set03",
            clip=str(cache_manifest["clip"]),
        )
        if not truths:
            raise ValueError("UTFPR Set03 validation has no eligible truth events")
        uncovered_ids = _validate_truth_window_coverage(
            truths,
            cache_manifest=cache_manifest,
            frame_start=frame_start,
            frame_end=frame_end,
        )
        covered_truths = [
            truth for truth in truths if truth.measurement_id not in uncovered_ids
        ]
        uncovered_truths = [
            truth for truth in truths if truth.measurement_id in uncovered_ids
        ]
        covered_associations = build_utfpr_associations(
            covered_truths,
            observations,
            min_anchor_coverage=runtime.min_anchor_coverage,
            ambiguity_coverage_margin=runtime.ambiguity_coverage_margin,
        )
        uncovered_associations = _exclude_uncovered_windows(
            build_utfpr_associations(
                uncovered_truths,
                observations,
                min_anchor_coverage=runtime.min_anchor_coverage,
                ambiguity_coverage_margin=runtime.ambiguity_coverage_margin,
            ),
            uncovered_ids,
        )
        associations_by_measurement_id = {
            item.measurement_id: item
            for item in covered_associations + uncovered_associations
        }
        associations = [
            associations_by_measurement_id[truth.measurement_id] for truth in truths
        ]
        validate_interval_association_coverage(truths, associations)

        truth_output = temporary / "truth_events.csv"
        association_output = temporary / "associations.csv"
        audit_output = temporary / "audit" / "association_sample.csv"
        write_truth_events_csv(truth_output, truths)
        write_ground_truth_associations_csv(
            association_output,
            associations,
            observation_cache_hash=cache_hash,
        )
        audit_rows = build_association_audit_rows(
            truths,
            associations,
            sample_size=min(30, len(truths)),
            seed=0,
        )
        _write_audit_csv(audit_output, audit_rows)
        status_counts = Counter(item.status.value for item in associations)
        manifest = {
            "schema_version": 1,
            "dataset_id": "utfpr",
            "set_id": "Set03",
            "split": "validation",
            "clip": cache_manifest["clip"],
            "camera_id": "utfpr_set03",
            "configuration_hash": config_hash,
            "model_hash": cache_manifest["model_hash"],
            "video_hash": cache_manifest["video_hash"],
            "truth_hash": truth_hash,
            "source_cache_manifest_sha256": cache_manifest_hash,
            "observation_cache_path": "observation_cache",
            "observation_cache_hash": cache_hash,
            "truth_events_path": truth_output.name,
            "truth_events_sha256": sha256_file(truth_output),
            "eligible_truth_count": len(truths),
            "association_path": association_output.name,
            "association_artifact_hash": association_artifact_hash(association_output),
            "association_status_counts": dict(sorted(status_counts.items())),
            "association_policy": {
                "min_anchor_coverage": runtime.min_anchor_coverage,
                "ambiguity_coverage_margin": runtime.ambiguity_coverage_margin,
            },
            "audit_sample_path": "audit/association_sample.csv",
            "audit_sample_sha256": sha256_file(audit_output),
            "audit_sample_count": len(audit_rows),
            "audit_sample_target": min(30, len(truths)),
            "audit_sample_seed": 0,
            "frame_range": [frame_start, frame_end],
            "forced_window_exclusion_count": len(uncovered_ids),
            "forced_window_exclusion_reason": _WINDOW_EXCLUSION_REASON,
            "uncovered_truth_window_ids_hash": canonical_hash(
                {"measurement_ids": sorted(uncovered_ids)}
            ),
            "candidate_only": True,
            "pilot_only": False,
            "calibration_source": parameters.calibration_source,
            "calibration_mode": parameters.calibration_source,
            "calibration_trusted": False,
            "metric_speed_admitted": False,
            "metric_units": "meters_candidate_untrusted",
            "formal_runner_admitted": False,
        }
        manifest_path = temporary / "validation_bundle_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        bundle_hash = sha256_file(manifest_path)
        _recheck_sources(
            config_path=config_path,
            config_hash=config_hash,
            truth_path=truth_path,
            truth_hash=truth_hash,
            cache_dir=cache_dir,
            cache_hash=cache_hash,
            cache_manifest_hash=cache_manifest_hash,
        )
        try:
            rename_directory_noreplace(temporary, output_dir)
        except FileExistsError as exc:
            raise ValueError(f"output already exists: {output_dir}") from exc
        published = True
        return bundle_hash
    finally:
        if not published:
            shutil.rmtree(temporary, ignore_errors=True)


def _validate_candidate_cache_manifest(
    manifest: Mapping[str, object],
    *,
    config_hash: str,
    parameters: UTFPRMetricCandidateParameters,
    truth_hash: str,
) -> tuple[int, int]:
    expected = {
        "dataset_id": "utfpr",
        "set_id": "Set03",
        "split": "validation",
        "clip": "Set03_video01.h264",
        "camera_id": "utfpr_set03",
        **metric_candidate_v2_metadata(parameters),
        "full_video_coverage": True,
        "utfpr_config_sha256": config_hash,
        "truth_hash": truth_hash,
    }
    for field_name, expected_value in expected.items():
        if manifest.get(field_name) != expected_value:
            raise ValueError(f"candidate cache {field_name} differs from validation contract")
    frame_range = manifest.get("frame_range")
    if (
        not isinstance(frame_range, list)
        or len(frame_range) != 2
        or any(type(value) is not int for value in frame_range)
        or frame_range[0] != 1
        or frame_range[1] != 24301
    ):
        raise ValueError("candidate cache frame_range is invalid")
    decoded_count = manifest.get("decoded_frame_count")
    expected_count = manifest.get("expected_decoded_frame_count")
    if (
        type(decoded_count) is not int
        or type(expected_count) is not int
        or decoded_count != 24301
        or expected_count != 24301
    ):
        raise ValueError("candidate cache decoded frame contract is invalid")
    hashes = {
        field_name: _require_sha256(manifest.get(field_name), f"candidate cache {field_name}")
        for field_name in (
            "observation_cache_hash",
            "model_hash",
            "video_hash",
            "asset_manifest_sha256",
            "lanes_sha256",
            "matrix_sha256",
            "candidate_parameters_sha256",
            "calibration_config_hash",
            "uncovered_truth_window_ids_hash",
        )
    }
    if hashes["candidate_parameters_sha256"] != parameters.source_sha256:
        raise ValueError(
            "candidate cache candidate_parameters_sha256 differs from supplied parameters"
        )
    expected_calibration_config_hash = canonical_hash(
        metric_candidate_calibration_config_payload(
            parameters,
            utfpr_config_sha256=config_hash,
            asset_manifest_sha256=hashes["asset_manifest_sha256"],
            lanes_sha256=hashes["lanes_sha256"],
            matrix_sha256=hashes["matrix_sha256"],
        )
    )
    if hashes["calibration_config_hash"] != expected_calibration_config_hash:
        raise ValueError("candidate cache calibration_config_hash differs from v2 contract")
    return frame_range[0], frame_range[1]


def _validate_truth_window_coverage(
    truths: Sequence[SpeedGroundTruthEvent],
    *,
    cache_manifest: Mapping[str, object],
    frame_start: int,
    frame_end: int,
) -> set[str]:
    uncovered = {
        truth.measurement_id
        for truth in truths
        if truth.frame_start is None
        or truth.frame_end is None
        or truth.frame_start < frame_start
        or truth.frame_end > frame_end
    }
    expected_hash = canonical_hash({"measurement_ids": sorted(uncovered)})
    if cache_manifest.get("uncovered_truth_window_ids_hash") != expected_hash:
        raise ValueError("candidate cache uncovered truth window hash mismatch")
    if cache_manifest.get("uncovered_truth_window_count") != len(uncovered):
        raise ValueError("candidate cache uncovered truth window count mismatch")
    if cache_manifest.get("truth_window_coverage_complete") is not (not uncovered):
        raise ValueError("candidate cache truth window coverage flag mismatch")
    max_anchor = max(
        int(truth.frame_index) if truth.frame_index is not None else -1 for truth in truths
    )
    max_frame_end = max(
        int(truth.frame_end) if truth.frame_end is not None else -1 for truth in truths
    )
    if cache_manifest.get("max_truth_anchor_frame") != max_anchor:
        raise ValueError("candidate cache max truth anchor mismatch")
    if cache_manifest.get("max_truth_frame_end") != max_frame_end:
        raise ValueError("candidate cache max truth frame_end mismatch")
    return uncovered


def _exclude_uncovered_windows(
    associations: Iterable[GroundTruthAssociation],
    uncovered_ids: set[str],
) -> list[GroundTruthAssociation]:
    return [
        GroundTruthAssociation(
            dataset_id=item.dataset_id,
            clip=item.clip,
            camera_id=item.camera_id,
            measurement_id=item.measurement_id,
            status=AssociationStatus.UNMATCHED,
            spatial_compatible=item.spatial_compatible,
            temporal_overlap_frames=item.temporal_overlap_frames,
            exclusion_reason=_WINDOW_EXCLUSION_REASON,
        )
        if item.measurement_id in uncovered_ids
        else item
        for item in associations
    ]


def _write_audit_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_AUDIT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _recheck_sources(
    *,
    config_path: Path,
    config_hash: str,
    truth_path: Path,
    truth_hash: str,
    cache_dir: Path,
    cache_hash: str,
    cache_manifest_hash: str,
) -> None:
    if sha256_file(config_path) != config_hash:
        raise ValueError("UTFPR config changed during validation bundle preparation")
    if sha256_file(truth_path) != truth_hash:
        raise ValueError("UTFPR Set03 truth changed during validation bundle preparation")
    if sha256_file(cache_dir / "cache_manifest.json") != cache_manifest_hash:
        raise ValueError("candidate cache manifest changed during bundle preparation")
    _, actual_cache_hash = load_observation_cache(cache_dir)
    if actual_cache_hash != cache_hash:
        raise ValueError("candidate cache changed during validation bundle preparation")


def _require_regular_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file: {path}")


def _require_cache_directory(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"candidate cache must be a regular directory: {path}")
    expected_names = {"cache_manifest.json", "observations.jsonl"}
    actual_names = {item.name for item in path.iterdir()}
    if actual_names != expected_names:
        raise ValueError("candidate cache files differ from the frozen cache schema")
    for name in ("cache_manifest.json", "observations.jsonl"):
        _require_regular_file(path / name, f"candidate cache {name}")


def _require_sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256 digest")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
