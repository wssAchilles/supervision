from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

from ops.evidence.core import canonical_hash, sha256_file
from ops.evidence.utfpr.locked_test.acceptance import validate_locked_acceptance
from ops.evidence.utfpr.locked_test.attempt import (
    complete_locked_interval_attempt,
    execute_locked_interval_attempt,
)
from ops.evidence.utfpr.locked_test.evaluation import (
    LockedMethodEvaluation,
    cluster_bootstrap_ci_many,
)
from ops.evidence.utfpr.locked_test.methods import evaluate_locked_methods
from ops.evidence.utfpr.locked_test.pipeline import (
    LockedSetArtifacts,
    prepare_locked_set_artifacts,
)
from ops.evidence.utfpr.locked_test.preflight import LockedPreflight, strict_preflight
from ops.evidence.utfpr.locked_test.publisher import (
    DirectoryPublishDurabilityError,
    publish_directory_noreplace,
)

_TEST_SETS = ("Set02", "Set04", "Set05")
_FPS = 30.15
_BOOTSTRAP_ITERATIONS = 10_000
_BOOTSTRAP_SEED = 0


def run_locked_interval_test(
    contract_path: Path,
    *,
    expected_source_hash: str,
    repo_root: Path,
    model_path: Path,
    started_at: str | None = None,
) -> Path:
    """Run the single frozen UTFPR locked-test sequence."""
    preflight = strict_preflight(
        Path(contract_path),
        expected_source_hash=expected_source_hash,
        repo_root=Path(repo_root),
        model_path=Path(model_path),
    )
    git_commit = _required_text(preflight.provenance.get("git_commit"), "git_commit")
    dependency_lock_hash = _required_text(
        preflight.provenance.get("dependency_lock_hash"),
        "dependency_lock_hash",
    )
    start = started_at or datetime.now(UTC).isoformat()
    return execute_locked_interval_attempt(
        preflight.marker_path,
        run_id=preflight.contract.run_id,
        candidate_config_hash=preflight.contract.candidate_config_sha256,
        git_commit=git_commit,
        dependency_lock_hash=dependency_lock_hash,
        started_at=start,
        run_locked_test=lambda: _run_after_marker(
            preflight,
            repo_root=Path(repo_root).resolve(),
            model_path=Path(model_path),
            started_at=start,
        ),
    )


def _run_after_marker(
    preflight: LockedPreflight,
    *,
    repo_root: Path,
    model_path: Path,
    started_at: str,
) -> Path:
    artifacts: dict[str, LockedSetArtifacts] = {}
    evaluations: dict[str, dict[str, LockedMethodEvaluation]] = {}
    for set_id in _TEST_SETS:
        artifact = prepare_locked_set_artifacts(
            preflight.contract,
            set_id,
            repo_root=repo_root,
            model_path=model_path,
        )
        artifacts[set_id] = artifact
        evaluations[set_id] = evaluate_locked_methods(
            preflight.inputs,
            artifact,
            run_id=preflight.contract.run_id,
        )

    bootstrap = {
        method: cluster_bootstrap_ci_many(
            (
                (set_id, evaluations[set_id][method].matches, artifacts[set_id].evaluation_queue)
                for set_id in _TEST_SETS
            ),
            fps=_FPS,
            iterations=_BOOTSTRAP_ITERATIONS,
            seed=_BOOTSTRAP_SEED,
        )
        for method in (preflight.contract.primary_method, preflight.contract.comparator)
    }
    acceptance = validate_locked_acceptance(preflight.contract, evaluations)
    manifest_sha256 = _write_staging_result(
        preflight,
        artifacts,
        evaluations,
        bootstrap,
        acceptance,
        started_at=started_at,
    )
    try:
        output = publish_directory_noreplace(preflight.staging_path, preflight.output_path)
    except DirectoryPublishDurabilityError as error:
        error.__dict__["manifest_sha256"] = manifest_sha256
        raise
    complete_locked_interval_attempt(
        preflight.marker_path,
        manifest_sha256,
        output_path=preflight.output_path,
    )
    return output


def _write_staging_result(
    preflight: LockedPreflight,
    artifacts: Mapping[str, LockedSetArtifacts],
    evaluations: Mapping[str, Mapping[str, LockedMethodEvaluation]],
    bootstrap: Mapping[str, object],
    acceptance: Mapping[str, object],
    *,
    started_at: str,
) -> str:
    staging = preflight.staging_path
    staging.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    payloads: dict[str, bytes] = {
        "bootstrap.json": _json_bytes(bootstrap),
        "acceptance.json": _json_bytes(acceptance),
    }
    for set_id in _TEST_SETS:
        for method in (preflight.contract.primary_method, preflight.contract.comparator):
            evaluation = evaluations[set_id][method]
            prefix = f"{set_id}/{method}"
            payloads.update(
                {
                    f"{prefix}/metrics.json": _json_bytes(evaluation.metrics),
                    f"{prefix}/block_metrics.json": _json_bytes(evaluation.block_metrics),
                    f"{prefix}/stratified_metrics.json": _json_bytes(evaluation.stratified_metrics),
                    f"{prefix}/predictions.jsonl": _jsonl_bytes(evaluation.predictions),
                    f"{prefix}/matches.jsonl": _jsonl_bytes(evaluation.matches),
                }
            )

    for relative, content in sorted(payloads.items()):
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_durable(destination, content)
    output_hashes = {relative: sha256_file(staging / relative) for relative in sorted(payloads)}
    manifest = _manifest(
        preflight,
        artifacts,
        output_hashes,
        started_at=started_at,
    )
    manifest_bytes = _json_bytes(manifest)
    _write_durable(staging / "manifest.json", manifest_bytes)
    _fsync_tree(staging)
    return hashlib.sha256(manifest_bytes).hexdigest()


def _manifest(
    preflight: LockedPreflight,
    artifacts: Mapping[str, LockedSetArtifacts],
    output_hashes: Mapping[str, str],
    *,
    started_at: str,
) -> dict[str, object]:
    contract = preflight.contract
    inputs = preflight.inputs
    sets = {set_id: _artifact_lineage(artifacts[set_id]) for set_id in _TEST_SETS}
    manifest: dict[str, object] = {
        "run_id": contract.run_id,
        "created_at": started_at,
        "dataset_id": "utfpr",
        "test_sets": list(_TEST_SETS),
        "methods": [contract.primary_method, contract.comparator],
        "contract": {
            "source_path": str(contract.source_path),
            "source_raw_sha256": contract.source_hash,
            "contract_sha256": contract.contract_sha256,
            "model_name": contract.model_name,
            "model_sha256": contract.model_sha256,
        },
        "inputs": {
            "candidate_config_path": str(inputs.candidate_config_path),
            "candidate_config_sha256": inputs.candidate_config_sha256,
            "candidate_metrics_path": str(inputs.candidate_metrics_path),
            "candidate_metrics_sha256": inputs.candidate_metrics_sha256,
            "interval_calibration_path": str(inputs.interval_calibration_path),
            "interval_calibration_sha256": inputs.interval_calibration_sha256,
            "interval_calibration_input_hash": inputs.interval_calibration_input_hash,
            "baseline_point_calibration_hash": inputs.baseline_point_calibration_hash,
        },
        "provenance": dict(preflight.provenance),
        "readiness": dict(preflight.readiness),
        "sets": sets,
        "statistics": {
            "fps": _FPS,
            "cluster_bootstrap_iterations": _BOOTSTRAP_ITERATIONS,
            "cluster_bootstrap_seed": _BOOTSTRAP_SEED,
        },
        "output_file_hashes": dict(output_hashes),
    }
    manifest["result_contract_hash"] = canonical_hash(_jsonable(manifest))
    return manifest


def _artifact_lineage(artifact: LockedSetArtifacts) -> dict[str, object]:
    return {
        "contract_source_path": str(artifact.contract_source_path),
        "contract_source_raw_sha256": artifact.contract_source_raw_sha256,
        "contract_sha256": artifact.contract_sha256,
        "set_id": artifact.set_id,
        "clip": artifact.clip,
        "camera_id": artifact.camera_id,
        "root_path": str(artifact.root_path),
        "video_path": str(artifact.video_path),
        "xml_path": str(artifact.xml_path),
        "config_source_paths": {
            name: str(path) for name, path in artifact.config_source_paths.items()
        },
        "config_source_sha256": dict(artifact.config_source_sha256),
        "asset_sha256": dict(artifact.asset_sha256),
        "geometry_hashes": dict(artifact.geometry_hashes),
        "geometry_partition": artifact.geometry_partition,
        "geometry_paths": {name: str(path) for name, path in artifact.geometry_paths.items()},
        "verified_geometry_paths": {
            partition: {name: str(path) for name, path in paths.items()}
            for partition, paths in artifact.verified_geometry_paths.items()
        },
        "verified_geometry_hashes": {
            partition: dict(hashes)
            for partition, hashes in artifact.verified_geometry_hashes.items()
        },
        "metric_projection_source_path": str(artifact.metric_projection_source_path),
        "metric_projection_source_raw_sha256": artifact.metric_projection_source_raw_sha256,
        "v1_cache_hash": artifact.v1_cache_hash,
        "v1_manifest_sha256": artifact.v1_manifest_sha256,
        "v1_rows_sha256": artifact.v1_rows_sha256,
        "v1_rows_hash": artifact.v1_rows_hash,
        "source_observation_cache_hash": artifact.source_observation_cache_hash,
        "source_observation_manifest_sha256": artifact.source_observation_manifest_sha256,
        "truth_events_sha256": artifact.truth_events_sha256,
        "association_csv_sha256": artifact.association_csv_sha256,
        "association_manifest_sha256": artifact.association_manifest_sha256,
        "association_completion_sha256": artifact.association_completion_sha256,
        "association_hash": artifact.association_hash,
        "v2_cache_hash": artifact.v2_cache_hash,
        "v2_manifest_sha256": artifact.v2_manifest_sha256,
        "v2_rows_sha256": artifact.v2_rows_sha256,
        "v2_rows_hash": artifact.v2_rows_hash,
        "projection_contract_hash": artifact.projection_contract_hash,
        "metric_observation_projection_hash": artifact.metric_observation_projection_hash,
    }


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            _jsonable(value),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")


def _jsonl_bytes(rows: Iterable[object]) -> bytes:
    return b"".join(_json_bytes(row) for row in rows)


def _jsonable(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _jsonable(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_jsonable(item) for item in value]
    to_mapping = getattr(value, "to_mapping", None)
    if callable(to_mapping):
        return _jsonable(to_mapping())
    raise TypeError(f"value is not JSON serializable: {type(value).__name__}")


def _write_durable(path: Path, content: bytes) -> None:
    with path.open("xb") as destination:
        destination.write(content)
        destination.flush()
        os.fsync(destination.fileno())


def _fsync_tree(root: Path) -> None:
    directories = sorted(
        {path.parent for path in root.rglob("*") if path.is_file()} | {root},
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for directory in directories:
        _fsync_directory(directory)
    _fsync_directory(root.parent)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(
        path,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the frozen UTFPR locked interval test")
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--contract-source-hash", required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args(argv)
    output = run_locked_interval_test(
        args.contract,
        expected_source_hash=args.contract_source_hash,
        repo_root=args.repo_root,
        model_path=args.model,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
