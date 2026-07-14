from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from ops.evidence.core import _read_regular_file_bytes, canonical_hash, repository_provenance
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.utfpr.trial_core import (
    UTFPRBaseTrialArtifact,
    build_set01_base_trial,
    load_base_trial_artifact,
    load_set01_trial_inputs,
    write_base_trial_artifact,
)
from ops.evidence.utfpr.tuning_run.contracts import (
    Set01TuningRunConfig,
    load_set01_tuning_run_config,
    stage_one_candidates,
)
from ops.evidence.utfpr.tuning_run.evaluation import (
    build_set01_tuning_ledger,
    selected_calibration_id,
    selected_structure_id,
)
from ops.evidence.utfpr.tuning_run.point_calibration import (
    POINT_CALIBRATION_PATH,
    build_point_calibration_artifact,
    load_point_calibration_artifact,
)

_SCHEMA_VERSION = 1
_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "set_id",
        "split",
        "run_kind",
        "run_config_sha256",
        "tuning_protocol_file_sha256",
        "source_hashes",
        "candidate_space_hash",
        "calibration_space_hash",
        "tuning_protocol_hash",
        "candidate_artifact_hashes",
        "ledger_sha256",
        "ledger_hash",
        "selected_candidate_id",
        "selected_calibration_id",
        "point_calibration_path",
        "point_calibration_sha256",
        "point_calibration_hash",
        "provenance",
        "artifact_hash",
    }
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
        candidate_artifact_hashes = _candidate_artifact_hashes(ledger)
        manifest_without_hash: dict[str, object] = {
            "schema_version": _SCHEMA_VERSION,
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "split": "dev",
            "run_kind": "set01_nested_tuning",
            "run_config_sha256": run_config.config_sha256,
            "tuning_protocol_file_sha256": run_config.protocol_sha256,
            "source_hashes": inputs.source_hashes.to_mapping(),
            "candidate_space_hash": ledger["candidate_space_hash"],
            "calibration_space_hash": ledger["calibration_space_hash"],
            "tuning_protocol_hash": ledger["tuning_protocol_hash"],
            "candidate_artifact_hashes": candidate_artifact_hashes,
            "ledger_sha256": ledger_sha256,
            "ledger_hash": ledger_hash,
            "selected_candidate_id": selected_structure_id(ledger),
            "selected_calibration_id": selected_calibration_id(ledger),
            "point_calibration_path": POINT_CALIBRATION_PATH,
            "point_calibration_sha256": point_calibration_sha256,
            "point_calibration_hash": point_calibration_hash,
            "provenance": provenance,
        }
        manifest = {
            **manifest_without_hash,
            "artifact_hash": canonical_hash(manifest_without_hash),
        }
        (temporary / "manifest.json").write_bytes(_json_bytes(manifest))
        reloaded_manifest = _load_tuning_manifest(temporary / "manifest.json")
        if reloaded_manifest != manifest:
            raise ValueError("Set01 tuning manifest changed before publish")
        load_point_calibration_artifact(
            temporary / POINT_CALIBRATION_PATH,
            expected_sha256=_sha256_field(
                reloaded_manifest,
                "point_calibration_sha256",
                "Set01 tuning manifest",
            ),
            expected_artifact_hash=_sha256_field(
                reloaded_manifest,
                "point_calibration_hash",
                "Set01 tuning manifest",
            ),
        )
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


def _load_tuning_manifest(path: Path) -> dict[str, object]:
    source = _read_regular_file_bytes(path, "Set01 tuning manifest")
    manifest = _load_json_mapping(source, "Set01 tuning manifest")
    if set(manifest) != _MANIFEST_FIELDS:
        raise ValueError("Set01 tuning manifest fields differ from schema version 1")
    artifact_hash = _sha256_field(manifest, "artifact_hash", "Set01 tuning manifest")
    without_hash = dict(manifest)
    without_hash.pop("artifact_hash")
    if canonical_hash(without_hash) != artifact_hash:
        raise ValueError("Set01 tuning manifest artifact hash drift")
    if manifest.get("point_calibration_path") != POINT_CALIBRATION_PATH:
        raise ValueError("Set01 tuning manifest point calibration path drift")
    return manifest


def _sha256_field(
    payload: Mapping[str, object],
    field_name: str,
    label: str,
) -> str:
    value = payload.get(field_name)
    _require_sha256(value, f"{label} {field_name}")
    assert isinstance(value, str)
    return value


def _require_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256 digest")


def _load_json_mapping(source: bytes, label: str) -> dict[str, object]:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        payload: dict[str, object] = {}
        for key, value in pairs:
            if key in payload:
                raise ValueError(f"duplicate {label} key: {key}")
            payload[key] = value
        return payload

    def reject_constant(value: str) -> object:
        raise ValueError(f"invalid {label} numeric constant: {value}")

    try:
        payload = json.loads(
            source.decode("utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=reject_constant,
        )
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"invalid {label} JSON") from exc
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _candidate_artifact_hashes(ledger: Mapping[str, object]) -> dict[str, str]:
    raw = ledger.get("candidate_artifact_hashes")
    if not isinstance(raw, Mapping):
        raise ValueError("ledger candidate artifact hashes are invalid")
    result: dict[str, str] = {}
    for candidate_id, artifact_hash in raw.items():
        if not isinstance(candidate_id, str) or not isinstance(artifact_hash, str):
            raise ValueError("ledger candidate artifact hashes are invalid")
        result[candidate_id] = artifact_hash
    return dict(sorted(result.items()))


def _json_bytes(payload: Mapping[str, object]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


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
