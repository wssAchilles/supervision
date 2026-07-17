from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_TRACK_FIELDS = (
    "tracker_id lane_id raw_position_speed_kmh filtered_velocity_speed_kmh "
    "reconstructed_position_speed_kmh uncalibrated_speed_kmh final_speed_kmh speed_kmh "
    "metric_speed_source speed_window_frame_start speed_window_frame_end "
    "speed_window_duration_s metric_lineage_valid metric_lineage_rejection_reason "
    "physics_valid reconstructed speed_calibration_applied"
).split()


def build_lineage_records_jsonl(
    reports_by_candidate: Mapping[str, Iterable[Mapping[str, Any]]],
) -> bytes:
    rows: list[dict[str, Any]] = []
    for candidate_id, reports in reports_by_candidate.items():
        for report in reports:
            frame_index = report["frame_index"]
            timestamp_sec = report["timestamp_sec"]
            for track in report.get("active_tracks", ()):
                if not isinstance(track, Mapping):
                    raise ValueError("metric replay active_tracks must contain mappings")
                rows.append(
                    {
                        "candidate_id": candidate_id,
                        "frame_index": frame_index,
                        "timestamp_sec": timestamp_sec,
                        **{field: track.get(field) for field in _TRACK_FIELDS},
                    }
                )
    rows.sort(
        key=lambda row: (
            str(row["candidate_id"]),
            int(row["frame_index"]),
            float(row["timestamp_sec"]),
            int(row["tracker_id"]),
        )
    )
    return b"".join(_json_bytes(row) for row in rows)


def export_set01_lineage_audit(
    config_path: Path,
    repo_root: Path,
    output_path: Path,
) -> Path:
    from ops.evidence.utfpr.metric_development import runner

    if runner._contains_forbidden_set_reference(str(output_path)):
        raise ValueError("lineage audit output references a forbidden UTFPR test set")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    config = runner._load_development_config(config_path, repo_root)
    if config.schema_version != 2:
        raise ValueError("lineage audit requires metric development schema version 2")
    source_manifest_sha256, source_output_hashes = _validate_source_run(config, runner)
    receipt_sha256 = runner._verify_local_asset_receipt(config)
    payloads = runner._build_development_outputs(
        config,
        verified_local_asset_receipt_sha256=receipt_sha256,
        include_lineage_records=True,
    )
    lineage_records = payloads.pop("lineage_records.jsonl", None)
    if (
        not isinstance(lineage_records, bytes)
        or set(payloads) != runner._STAGE_ISOLATED_OUTPUT_FILES
    ):
        raise ValueError("lineage audit build outputs differ from contract")
    reproduced_hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in sorted(payloads.items())
    }
    if reproduced_hashes != source_output_hashes:
        raise ValueError("metric development outputs do not reproduce the frozen Set01 run")
    current_sha256, _ = _validate_source_run(config, runner)
    if current_sha256 != source_manifest_sha256:
        raise ValueError("frozen Set01 source run changed during lineage audit")

    candidates = runner.stage_isolated_candidates()
    candidate_grid_hash = runner.canonical_hash(
        [runner._stage_candidate_mapping(candidate) for candidate in candidates]
    )
    ledger = runner._mapping(json.loads(payloads["ledger.json"]), "reproduced ledger")
    if ledger.get("candidate_grid_hash") != candidate_grid_hash:
        raise ValueError("reproduced candidate grid differs from the frozen protocol")
    candidate_records = _candidate_records(
        lineage_records,
        tuple(candidate.candidate_id for candidate in candidates),
    )
    provenance = runner.repository_provenance(
        config.repo_root,
        config={"config_sha256": config.config_sha256},
        dataset_paths=(config.config_path, config.output_path / "manifest.json"),
        model_path=None,
        observation_cache_hash=config.metric_cache_hash,
        command=(
            "PYTHONPATH=backend uv run --locked python -m "
            "ops.evidence.utfpr.metric_development "
            f"--config {config.config_path} --lineage-audit-output {output_path}"
        ),
        random_seed=0,
    )
    manifest = {
        "schema_version": 1,
        "artifact_kind": "utfpr_set01_metric_lineage_audit",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "source_manifest_sha256": source_manifest_sha256,
        "config_sha256": config.config_sha256,
        "observation_cache_hash": config.metric_cache_hash,
        "point_calibration_hash": config.point_calibration_hash,
        "speed_lineage_schema_version": config.speed_lineage_schema_version,
        "stage_boundary_contract_hash": config.stage_boundary_contract_hash,
        "candidate_grid_hash": candidate_grid_hash,
        "candidate_count": len(candidates),
        "lineage_record_count": len(lineage_records.splitlines()),
        "candidate_records": candidate_records,
        "lineage_records_sha256": hashlib.sha256(lineage_records).hexdigest(),
        "source_output_hashes_canonical_hash": runner.canonical_hash(source_output_hashes),
        "source_outputs_reproduced": True,
        "git_commit": provenance["git_commit"],
        "git_dirty": provenance["git_dirty"],
        "alters_frozen_selection": False,
        "requires_set03_revalidation": False,
    }
    runner._publish_development_outputs(
        output_path,
        {"lineage_records.jsonl": lineage_records, "manifest.json": _json_bytes(manifest)},
    )
    return output_path


def _validate_source_run(config: Any, runner: Any) -> tuple[str, dict[str, str]]:
    source_dir = config.output_path
    manifest_path = source_dir / "manifest.json"
    if source_dir.is_symlink() or not source_dir.is_dir():
        raise ValueError("frozen Set01 source output must be a regular directory")
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("frozen Set01 source manifest must be a regular file")
    raw = manifest_path.read_bytes()
    manifest = runner._mapping(json.loads(raw), "source manifest")
    expected = {
        "schema_version": 2,
        "artifact_kind": "utfpr_set01_metric_development",
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "config_sha256": config.config_sha256,
        "observation_cache_hash": config.metric_cache_hash,
        "point_calibration_hash": config.point_calibration_hash,
        "speed_lineage_schema_version": config.speed_lineage_schema_version,
        "stage_boundary_contract_hash": config.stage_boundary_contract_hash,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(f"source manifest {field} differs from config")
    raw_hashes = runner._mapping(manifest.get("output_hashes"), "source manifest output_hashes")
    if set(raw_hashes) != runner._STAGE_ISOLATED_OUTPUT_FILES:
        raise ValueError("source manifest output hashes differ from contract")
    output_hashes = {name: runner._required_sha(raw_hashes, name) for name in raw_hashes}
    for name, expected_hash in output_hashes.items():
        path = source_dir / name
        if path.is_symlink() or not path.is_file() or runner.sha256_file(path) != expected_hash:
            raise ValueError(f"source manifest output hash mismatch: {name}")
    return hashlib.sha256(raw).hexdigest(), output_hashes


def _candidate_records(
    records: bytes,
    candidate_ids: tuple[str, ...],
) -> dict[str, dict[str, str | int]]:
    grouped = {candidate_id: bytearray() for candidate_id in candidate_ids}
    counts = dict.fromkeys(candidate_ids, 0)
    for line in records.splitlines(keepends=True):
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError("lineage record must be a JSON object")
        candidate_id = record.get("candidate_id")
        if not isinstance(candidate_id, str) or candidate_id not in grouped:
            raise ValueError("lineage record has an unknown candidate_id")
        grouped[candidate_id].extend(line)
        counts[candidate_id] += 1
    return {
        candidate_id: {
            "lineage_record_count": counts[candidate_id],
            "lineage_records_sha256": hashlib.sha256(content).hexdigest(),
        }
        for candidate_id, content in grouped.items()
    }


def _json_bytes(payload: object) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode()
