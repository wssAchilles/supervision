from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from ops.evidence.core import canonical_hash, repository_provenance
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.utfpr.trial_core import (
    UTFPRBaseTrialArtifact,
    build_set01_base_trial,
    load_base_trial_artifact,
    load_set01_trial_inputs,
    write_base_trial_artifact,
)
from ops.evidence.utfpr.tuning_run.artifact_io import json_bytes as _json_bytes
from ops.evidence.utfpr.tuning_run.contracts import (
    Set01TuningRunConfig,
    load_set01_tuning_run_config,
    stage_one_candidates,
)
from ops.evidence.utfpr.tuning_run.evaluation import (
    build_set01_tuning_ledger,
)
from ops.evidence.utfpr.tuning_run.manifest import (
    build_tuning_manifest,
    load_tuning_manifest,
    tuning_candidate_artifact_hashes,
)
from ops.evidence.utfpr.tuning_run.point_calibration import (
    POINT_CALIBRATION_PATH,
    build_point_calibration_artifact,
    load_point_calibration_artifact,
)


def run_set01_tuning(
    run_config: Set01TuningRunConfig,
    output_dir: Path,
    *,
    repo_root: Path,
    command: str = "",
    repository_state: Mapping[str, object] | None = None,
) -> Path:
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    source_spec = run_config.source_spec
    inputs = load_set01_trial_inputs(source_spec)
    if inputs.source_hashes != run_config.expected_source_hashes:
        raise ValueError("Set01 tuning source hashes differ from run config")
    if len(inputs.truths) != run_config.eligible_truth_count:
        raise ValueError("Set01 tuning eligible truth count differs from run config")
    candidates = stage_one_candidates()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    try:
        candidate_artifacts: dict[str, UTFPRBaseTrialArtifact] = {}
        for candidate in candidates:
            candidate_dir = temporary / "candidates" / candidate.candidate_id
            build = build_set01_base_trial(inputs, candidate.config)
            artifact_hash = write_base_trial_artifact(candidate_dir, build)
            candidate_artifacts[candidate.candidate_id] = load_base_trial_artifact(
                candidate_dir,
                expected_artifact_hash=artifact_hash,
            )

        ledger = build_set01_tuning_ledger(candidate_artifacts, inputs.truths)
        ledger_bytes = _json_bytes(ledger)
        (temporary / "ledger.json").write_bytes(ledger_bytes)
        ledger_sha256 = hashlib.sha256(ledger_bytes).hexdigest()
        ledger_hash = canonical_hash(ledger)
        point_calibration = build_point_calibration_artifact(
            ledger,
            run_config,
            inputs.source_hashes,
            ledger_sha256=ledger_sha256,
            ledger_hash=ledger_hash,
        )
        point_calibration_bytes = _json_bytes(point_calibration)
        (temporary / POINT_CALIBRATION_PATH).write_bytes(point_calibration_bytes)
        point_calibration_sha256 = hashlib.sha256(point_calibration_bytes).hexdigest()
        point_calibration_hash = point_calibration["artifact_hash"]
        assert isinstance(point_calibration_hash, str)
        provenance = repository_provenance(
            repo_root,
            config={
                "calibration_space_hash": ledger["calibration_space_hash"],
                "candidate_space_hash": ledger["candidate_space_hash"],
                "run_config_sha256": run_config.config_sha256,
                "tuning_protocol_file_sha256": run_config.protocol_sha256,
                "tuning_protocol_hash": ledger["tuning_protocol_hash"],
            },
            dataset_paths=(
                source_spec.bundle_dir / "bundle_manifest.json",
                source_spec.lanes_path,
                source_spec.matrix_path,
            ),
            observation_cache_hash=inputs.source_hashes.observation_cache_hash,
            command=command,
            random_seed=0,
            repository_state=repository_state,
        )
        manifest = build_tuning_manifest(
            run_config=run_config,
            source_hashes=inputs.source_hashes,
            ledger=ledger,
            ledger_sha256=ledger_sha256,
            ledger_hash=ledger_hash,
            point_calibration_sha256=point_calibration_sha256,
            point_calibration_hash=point_calibration_hash,
            provenance=provenance,
        )
        (temporary / "manifest.json").write_bytes(_json_bytes(manifest))
        reloaded_manifest = load_tuning_manifest(temporary / "manifest.json")
        if reloaded_manifest != manifest:
            raise ValueError("Set01 tuning manifest changed before publish")
        load_point_calibration_artifact(
            temporary / POINT_CALIBRATION_PATH,
            expected_sha256=str(reloaded_manifest["point_calibration_sha256"]),
            expected_artifact_hash=str(reloaded_manifest["point_calibration_hash"]),
        )
        candidate_artifact_hashes = tuning_candidate_artifact_hashes(reloaded_manifest)
        for candidate in candidates:
            load_base_trial_artifact(
                temporary / "candidates" / candidate.candidate_id,
                expected_artifact_hash=candidate_artifact_hashes[candidate.candidate_id],
            )
        rename_directory_noreplace(temporary, output_dir)
        return output_dir
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UTFPR Set01 nested tuning")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[5]
    command = " ".join(sys.argv if argv is None else [__file__, *argv])
    output = run_set01_tuning(
        load_set01_tuning_run_config(args.config, repo_root=repo_root),
        args.output_dir,
        repo_root=repo_root,
        command=command,
    )
    print(output)
    return 0
