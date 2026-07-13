from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import math
import os
import platform
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    MatchStatus,
    PredictedCrossingEvent,
    SpeedExperimentProfile,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
    build_match_metrics,
)
from domain.speed.interval_calibration import (
    IntervalCalibration,
    validate_interval_calibration_block_ids,
)

from ops.evidence.publish import rename_directory_noreplace

if TYPE_CHECKING:
    from ops.evidence.frozen_run_index import FrozenProfileCalibration

_OBSERVATION_FIELDS = {
    "frame_index",
    "timestamp_s",
    "tracker_id",
    "class_id",
    "class_name",
    "bbox",
    "detection_confidence",
    "ground_contact_point",
    "world_point",
    "calibration_quality",
}

_PROXY_GROUND_TRUTH_SOURCES = {
    "llm_estimate",
    "manual_estimate",
    "manual_speed_estimate",
    "proxy",
    "proxy_ground_truth",
    "proxy_only",
    "visual_prior",
    "visual_prior_proxy",
}

_FORMAL_STATE_FIELDS = {
    "formal",
    "formal_protocol_id",
    "formal_protocol_hash",
    "statistical_protocol_hash",
    "parameters_frozen",
    "test_access_authorized",
    "formal_finalized",
    "formal_status",
    "formal_verification_errors",
    "finalized_at",
}

_LOCKED_TEST_PROTOCOL_PROVENANCE_FIELDS = frozenset(
    {"protocol_id", "contract_sha256", "source_hash"}
)
_ALGORITHM_FREEZE_PROVENANCE_FIELDS = frozenset(
    {"sha256", "receipt_schema_version", "receipt_source_hash", "actual_anchors"}
)
_ALGORITHM_FREEZE_ACTUAL_ANCHOR_FIELDS = frozenset(
    {
        "git_commit",
        "dependency_lock_hash",
        "model_weights_hash",
        "geometry_hash",
        "point_estimator_hash",
        "association_hash",
        "observation_cache_hash",
    }
)
_TOP_LEVEL_FREEZE_ANCHORS = frozenset(
    {
        "git_commit",
        "dependency_lock_hash",
        "model_weights_hash",
        "association_hash",
        "observation_cache_hash",
    }
)


@dataclass(frozen=True)
class ExpectedIntervalCalibration:
    profile: str
    frozen_contract_sha256: str
    frozen_source_hash: str
    frozen_profile: FrozenProfileCalibration


def manifest_has_formal_state(manifest: Mapping[str, Any]) -> bool:
    return any(field_name in manifest for field_name in _FORMAL_STATE_FIELDS) or {
        "dataset_split",
        "association_hash",
        "acceptance_policy_hash",
    } <= manifest.keys()


@dataclass(frozen=True)
class EvidenceAcceptancePolicy:
    policy_id: str
    minimum_matches: int
    minimum_groups: Mapping[str, int] = field(default_factory=dict)
    minimum_matches_per_group: Mapping[str, int] = field(default_factory=dict)
    required_group_values: Mapping[str, Sequence[str]] = field(default_factory=dict)
    expected_eligible_truth_by_group: Mapping[str, int] = field(default_factory=dict)
    require_clean: bool = True
    reject_proxy_ground_truth: bool = True

    def __post_init__(self) -> None:
        policy_id = str(self.policy_id).strip()
        if not policy_id:
            raise ValueError("policy_id must not be empty")
        object.__setattr__(self, "policy_id", policy_id)
        object.__setattr__(
            self,
            "minimum_matches",
            _policy_count(self.minimum_matches, "minimum_matches", allow_zero=True),
        )
        object.__setattr__(
            self,
            "minimum_groups",
            MappingProxyType(_policy_counts(self.minimum_groups, "minimum_groups")),
        )
        object.__setattr__(
            self,
            "minimum_matches_per_group",
            MappingProxyType(
                _policy_counts(
                    self.minimum_matches_per_group,
                    "minimum_matches_per_group",
                )
            ),
        )
        required_groups: dict[str, tuple[str, ...]] = {}
        for dimension, values in sorted(self.required_group_values.items()):
            key = _policy_dimension(dimension)
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise ValueError(f"required_group_values[{key}] must be a sequence")
            normalized = tuple(sorted({_policy_group_value(value) for value in values}))
            if not normalized:
                raise ValueError(f"required_group_values[{key}] must not be empty")
            required_groups[key] = normalized
        object.__setattr__(
            self,
            "required_group_values",
            MappingProxyType(required_groups),
        )
        object.__setattr__(
            self,
            "expected_eligible_truth_by_group",
            MappingProxyType(
                _policy_counts(
                    self.expected_eligible_truth_by_group,
                    "expected_eligible_truth_by_group",
                    allow_zero=True,
                )
            ),
        )
        if not isinstance(self.require_clean, bool):
            raise ValueError("require_clean must be a boolean")
        if not isinstance(self.reject_proxy_ground_truth, bool):
            raise ValueError("reject_proxy_ground_truth must be a boolean")

    def to_manifest(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "minimum_matches": self.minimum_matches,
            "minimum_groups": dict(self.minimum_groups),
            "minimum_matches_per_group": dict(self.minimum_matches_per_group),
            "required_group_values": {
                key: list(values) for key, values in self.required_group_values.items()
            },
            "expected_eligible_truth_by_group": dict(self.expected_eligible_truth_by_group),
            "require_clean": self.require_clean,
            "reject_proxy_ground_truth": self.reject_proxy_ground_truth,
        }

    @classmethod
    def from_manifest(cls, payload: object) -> EvidenceAcceptancePolicy:
        if not isinstance(payload, dict):
            raise ValueError("acceptance_policy must be an object")
        allowed = {
            "policy_id",
            "minimum_matches",
            "minimum_groups",
            "minimum_matches_per_group",
            "required_group_values",
            "expected_eligible_truth_by_group",
            "require_clean",
            "reject_proxy_ground_truth",
        }
        unexpected = sorted(set(payload) - allowed)
        if unexpected:
            raise ValueError("acceptance_policy has unexpected fields: " + ", ".join(unexpected))
        try:
            return cls(
                policy_id=payload["policy_id"],
                minimum_matches=payload["minimum_matches"],
                minimum_groups=_policy_mapping(payload.get("minimum_groups", {})),
                minimum_matches_per_group=_policy_mapping(
                    payload.get("minimum_matches_per_group", {})
                ),
                required_group_values=_policy_mapping(payload.get("required_group_values", {})),
                expected_eligible_truth_by_group=_policy_mapping(
                    payload.get("expected_eligible_truth_by_group", {})
                ),
                require_clean=payload.get("require_clean", True),
                reject_proxy_ground_truth=payload.get(
                    "reject_proxy_ground_truth",
                    True,
                ),
            )
        except KeyError as exc:
            raise ValueError(f"acceptance_policy is missing {exc.args[0]}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def repository_provenance(
    repo_root: Path,
    *,
    config: Mapping[str, Any],
    dataset_paths: Iterable[Path] = (),
    model_path: Path | None = None,
    observation_cache_hash: str | None = None,
    command: str = "",
    random_seed: int = 0,
    include_asset_hashes: bool = True,
    repository_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if repository_state is None:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        state: dict[str, Any] = {"git_commit": commit, "git_dirty": dirty}
    else:
        state = {
            "git_commit": repository_state.get("git_commit"),
            "git_dirty": repository_state.get("git_dirty"),
        }
    if not include_asset_hashes:
        return state
    lock_path = repo_root / "uv.lock"
    return {
        **state,
        "dependency_lock_hash": sha256_file(lock_path) if lock_path.exists() else None,
        "configuration_hash": canonical_hash(dict(config)),
        "dataset_file_hashes": {
            str(path): sha256_file(path) for path in dataset_paths if path.exists()
        },
        "model_name": model_path.name if model_path is not None else None,
        "model_weights_hash": (
            sha256_file(model_path) if model_path is not None and model_path.exists() else None
        ),
        "observation_cache_hash": observation_cache_hash,
        "command": command,
        "random_seed": random_seed,
    }


def load_truth_events_csv(path: Path) -> list[SpeedGroundTruthEvent]:
    return [
        SpeedGroundTruthEvent(
            dataset_id=row["dataset_id"],
            clip=row["clip"],
            camera_id=row["camera_id"],
            measurement_id=row["measurement_id"],
            measurement_line=row["measurement_line"],
            lane_id=_optional_text(row.get("lane_id")),
            timestamp_s=_optional_float(row.get("timestamp_s")),
            frame_index=_optional_int(row.get("frame_index")),
            class_name=row.get("class_name") or "vehicle",
            gt_speed_kmh=float(row["gt_speed_kmh"]),
            source=row["source"],
            confidence=float(row.get("confidence") or 1.0),
            frame_start=_optional_int(row.get("frame_start")),
            frame_end=_optional_int(row.get("frame_end")),
            anchor_bbox_xyxy=_optional_bbox(row.get("anchor_bbox_xyxy")),
            eligible_group=_optional_text(row.get("eligible_group")),
        )
        for row in _read_csv(path)
    ]


def load_prediction_events_csv(path: Path) -> list[PredictedCrossingEvent]:
    return [
        PredictedCrossingEvent(
            clip=row["clip"],
            camera_id=row["camera_id"],
            measurement_line=row["measurement_line"],
            tracker_id=int(row["tracker_id"]),
            timestamp_s=float(row["timestamp_s"]),
            frame_index=_optional_int(row.get("frame_index")),
            lane_id=_optional_text(row.get("lane_id")),
            class_name=row.get("class_name") or "vehicle",
            predicted_speed_kmh=float(row["predicted_speed_kmh"]),
            speed_uncertainty_kmh=_optional_float(row.get("speed_uncertainty_kmh")),
            speed_confidence=_optional_float(row.get("speed_confidence")),
            distance_band=_optional_text(row.get("distance_band")),
            occlusion_band=_optional_text(row.get("occlusion_band")),
        )
        for row in _read_csv(path)
    ]


def write_truth_events_csv(path: Path, events: Iterable[SpeedGroundTruthEvent]) -> None:
    _write_csv(path, [_truth_event_row(event) for event in events])


def load_ground_truth_associations_csv(path: Path) -> list[GroundTruthAssociation]:
    associations = [
        GroundTruthAssociation(
            dataset_id=row["dataset_id"],
            clip=row["clip"],
            camera_id=row["camera_id"],
            measurement_id=row["measurement_id"],
            status=AssociationStatus(row["status"]),
            tracker_id=_optional_int(row.get("tracker_id")),
            spatial_compatible=_optional_bool(row.get("spatial_compatible")),
            temporal_overlap_frames=_optional_int(row.get("temporal_overlap_frames")),
            exclusion_reason=_optional_text(row.get("exclusion_reason")),
        )
        for row in _read_csv(path)
    ]
    _reject_duplicate_associations(associations)
    return sorted(associations, key=_association_sort_key)


def load_match_results_csv(path: Path) -> list[SpeedGroundTruthMatch]:
    return [
        SpeedGroundTruthMatch(
            run_id=row["run_id"],
            status=MatchStatus(row["status"]),
            clip=row["clip"],
            camera_id=row["camera_id"],
            measurement_line=row["measurement_line"],
            measurement_id=_optional_text(row.get("measurement_id")),
            tracker_id=_verification_optional_int(row.get("tracker_id"), "tracker_id"),
            truth_crossing_time_s=_verification_optional_float(
                row.get("truth_crossing_time_s"), "truth_crossing_time_s"
            ),
            predicted_crossing_time_s=_verification_optional_float(
                row.get("predicted_crossing_time_s"), "predicted_crossing_time_s"
            ),
            time_delta_s=_verification_optional_float(row.get("time_delta_s"), "time_delta_s"),
            gt_speed_kmh=_verification_optional_float(row.get("gt_speed_kmh"), "gt_speed_kmh"),
            predicted_speed_kmh=_verification_optional_float(
                row.get("predicted_speed_kmh"), "predicted_speed_kmh"
            ),
            class_name=_optional_text(row.get("class_name")),
            lane_id=_optional_text(row.get("lane_id")),
            truth_frame_index=_verification_optional_int(
                row.get("truth_frame_index"), "truth_frame_index"
            ),
            predicted_frame_index=_verification_optional_int(
                row.get("predicted_frame_index"), "predicted_frame_index"
            ),
            speed_uncertainty_kmh=_verification_optional_float(
                row.get("speed_uncertainty_kmh"), "speed_uncertainty_kmh"
            ),
            speed_confidence=_verification_optional_float(
                row.get("speed_confidence"), "speed_confidence"
            ),
            distance_band=_optional_text(row.get("distance_band")),
            occlusion_band=_optional_text(row.get("occlusion_band")),
            exclusion_reason=_optional_text(row.get("exclusion_reason")),
            eligible_group=_optional_text(row.get("eligible_group")),
        )
        for row in _read_csv(path)
    ]


def write_ground_truth_associations_csv(
    path: Path,
    associations: Iterable[GroundTruthAssociation],
    *,
    observation_cache_hash: str | None = None,
) -> None:
    rows = list(associations)
    _reject_duplicate_associations(rows)
    manifest_path = ground_truth_association_manifest_path(path)
    completion_path = ground_truth_association_completion_path(path)
    if observation_cache_hash is None:
        if manifest_path.exists() or manifest_path.is_symlink():
            raise ValueError("legacy association CSV path already has a manifest")
        if completion_path.exists() or completion_path.is_symlink():
            raise ValueError("legacy association CSV path already has a completion marker")
        _write_csv(path, [asdict(item) for item in sorted(rows, key=_association_sort_key)])
        return
    identities = {(item.dataset_id, item.clip, item.camera_id) for item in rows}
    if len(identities) != 1:
        raise ValueError("association manifest requires exactly one dataset, clip and camera")
    dataset_id, clip, camera_id = next(iter(identities))
    cache_hash = _sha256_value(observation_cache_hash, "observation_cache_hash")
    temporary_paths: list[Path] = []
    try:
        csv_temporary = _temporary_sibling(path)
        temporary_paths.append(csv_temporary)
        manifest_temporary = _temporary_sibling(manifest_path)
        temporary_paths.append(manifest_temporary)
        completion_temporary = _temporary_sibling(completion_path)
        temporary_paths.append(completion_temporary)
        _write_csv(
            csv_temporary,
            [asdict(item) for item in sorted(rows, key=_association_sort_key)],
        )
        csv_hash = sha256_file(csv_temporary)
        _write_json(
            manifest_temporary,
            {
                "schema_version": 1,
                "dataset_id": dataset_id,
                "clip": clip,
                "camera_id": camera_id,
                "observation_cache_hash": cache_hash,
                "association_csv_sha256": csv_hash,
            },
        )
        _write_json(
            completion_temporary,
            {
                "schema_version": 1,
                "association_csv_sha256": csv_hash,
                "association_manifest_sha256": sha256_file(manifest_temporary),
            },
        )
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            fcntl.flock(directory_descriptor, fcntl.LOCK_EX)
            if completion_path.exists() or completion_path.is_symlink():
                raise ValueError(f"association artifact already exists: {completion_path}")
            _publish_files(
                (
                    (csv_temporary, path),
                    (manifest_temporary, manifest_path),
                    (completion_temporary, completion_path),
                ),
                commit_path=completion_path,
            )
        finally:
            os.close(directory_descriptor)
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)


def ground_truth_association_manifest_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.manifest.json")


def ground_truth_association_completion_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.complete.json")


def load_ground_truth_association_manifest(path: Path) -> dict[str, Any]:
    manifest, _ = _load_ground_truth_association_artifact(path)
    return manifest


def _load_ground_truth_association_artifact(
    path: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    manifest_path = ground_truth_association_manifest_path(path)
    completion_path = ground_truth_association_completion_path(path)
    if not completion_path.exists() and not completion_path.is_symlink():
        raise ValueError("association artifact is incomplete: missing completion marker")
    completion_bytes = _read_regular_file_bytes(
        completion_path,
        "association completion",
    )
    completion = _read_json_object_bytes(completion_bytes, completion_path.name)
    completion_fields = {
        "schema_version",
        "association_csv_sha256",
        "association_manifest_sha256",
    }
    if set(completion) != completion_fields:
        raise ValueError("association completion fields differ from schema version 1")
    if completion.get("schema_version") != 1:
        raise ValueError("unsupported association completion schema_version")
    expected_csv_hash = _sha256_value(
        completion.get("association_csv_sha256"),
        "association completion association_csv_sha256",
    )
    expected_manifest_hash = _sha256_value(
        completion.get("association_manifest_sha256"),
        "association completion association_manifest_sha256",
    )
    csv_bytes = _read_regular_file_bytes(path, "ground truth association CSV")
    manifest_bytes = _read_regular_file_bytes(manifest_path, "association manifest")
    actual_csv_hash = _sha256_bytes(csv_bytes)
    actual_manifest_hash = _sha256_bytes(manifest_bytes)
    if expected_csv_hash != actual_csv_hash:
        raise ValueError("association completion CSV hash mismatch")
    if expected_manifest_hash != actual_manifest_hash:
        raise ValueError("association completion manifest hash mismatch")
    manifest = _read_json_object_bytes(manifest_bytes, manifest_path.name)
    expected_fields = {
        "schema_version",
        "dataset_id",
        "clip",
        "camera_id",
        "observation_cache_hash",
        "association_csv_sha256",
    }
    if set(manifest) != expected_fields:
        raise ValueError("association manifest fields differ from schema version 1")
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported association manifest schema_version")
    for field_name in ("dataset_id", "clip", "camera_id"):
        value = manifest.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"association manifest {field_name} must not be empty")
    manifest["observation_cache_hash"] = _sha256_value(
        manifest.get("observation_cache_hash"),
        "association manifest observation_cache_hash",
    )
    manifest_csv_hash = _sha256_value(
        manifest.get("association_csv_sha256"),
        "association manifest association_csv_sha256",
    )
    if manifest_csv_hash != actual_csv_hash:
        raise ValueError("association manifest CSV hash mismatch")
    manifest["association_csv_sha256"] = manifest_csv_hash
    return manifest, {
        "association_csv_sha256": actual_csv_hash,
        "association_manifest_sha256": actual_manifest_hash,
        "association_completion_sha256": _sha256_bytes(completion_bytes),
    }


def association_artifact_hash(path: Path) -> str:
    manifest_path = ground_truth_association_manifest_path(path)
    completion_path = ground_truth_association_completion_path(path)
    if manifest_path.is_symlink():
        raise ValueError("ground truth association manifest must not be a symlink")
    if completion_path.is_symlink():
        raise ValueError("association completion must be a regular file")
    manifest_exists = manifest_path.exists() or manifest_path.is_symlink()
    completion_exists = completion_path.exists() or completion_path.is_symlink()
    if not manifest_exists and not completion_exists:
        return _sha256_bytes(_read_regular_file_bytes(path, "ground truth association CSV"))
    if not manifest_exists or not completion_exists:
        raise ValueError("association artifact is incomplete")
    _, artifact_hashes = _load_ground_truth_association_artifact(path)
    return canonical_hash(artifact_hashes)


def write_observation_cache(
    cache_dir: Path,
    observations: Iterable[Mapping[str, Any]],
    metadata: Mapping[str, Any],
) -> str:
    for field_name in ("count", "observation_cache_hash"):
        if field_name in metadata:
            raise ValueError(f"reserved observation cache metadata field: {field_name}")
    rows = [dict(row) for row in observations]
    for index, row in enumerate(rows):
        _validate_observation_fields(row, index)
    _sort_and_reject_duplicate_observations(rows)
    cache_hash = canonical_hash({"metadata": dict(metadata), "observations": rows})
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / "observations.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    _write_json(
        cache_dir / "cache_manifest.json",
        {**dict(metadata), "observation_cache_hash": cache_hash, "count": len(rows)},
    )
    return cache_hash


def load_observation_cache(cache_dir: Path) -> tuple[list[dict[str, Any]], str]:
    manifest = load_observation_cache_manifest(cache_dir)
    rows = [
        json.loads(line)
        for line in (cache_dir / "observations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"observation {index} must be a JSON object")
        _validate_observation_fields(row, index)
    _sort_and_reject_duplicate_observations(rows)
    metadata = {
        key: value
        for key, value in manifest.items()
        if key not in {"observation_cache_hash", "count"}
    }
    actual = canonical_hash({"metadata": metadata, "observations": rows})
    expected = str(manifest.get("observation_cache_hash") or "")
    if actual != expected or len(rows) != int(manifest.get("count", -1)):
        raise ValueError("observation cache integrity check failed")
    return rows, actual


def load_observation_cache_manifest(cache_dir: Path) -> dict[str, Any]:
    return _read_json_object(cache_dir / "cache_manifest.json", "cache_manifest.json")


def write_evidence_run(
    run_dir: Path,
    *,
    truth_events: Iterable[SpeedGroundTruthEvent],
    matches: Iterable[SpeedGroundTruthMatch],
    profile: SpeedExperimentProfile,
    provenance: Mapping[str, Any],
    matching_sensitivity: list[dict[str, Any]] | None = None,
    acceptance_policy: EvidenceAcceptancePolicy | None = None,
    interval_calibration: IntervalCalibration | None = None,
) -> dict[str, Any]:
    truths = list(truth_events)
    match_rows = list(matches)
    metrics = build_match_metrics(
        match_rows,
        interval_calibration=interval_calibration,
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    write_truth_events_csv(run_dir / "truth_events.csv", truths)
    _write_csv(run_dir / "match_results.csv", [asdict(item) for item in match_rows])
    _write_json(run_dir / "metrics.json", metrics)
    _write_csv(
        run_dir / "stratified_metrics.csv",
        _stratified_metrics(
            match_rows,
            interval_calibration=interval_calibration,
        ),
    )
    _write_csv(
        run_dir / "exclusions.csv",
        [asdict(item) for item in match_rows if item.status is not MatchStatus.MATCHED],
    )
    _write_json(
        run_dir / "ablation.json",
        {"profile": profile.name, "metrics": metrics},
    )
    output_names = [
        "truth_events.csv",
        "match_results.csv",
        "metrics.json",
        "stratified_metrics.csv",
        "exclusions.csv",
        "ablation.json",
    ]
    if matching_sensitivity is not None:
        _write_json(run_dir / "matching_sensitivity.json", matching_sensitivity)
        output_names.append("matching_sensitivity.json")
    manifest = {
        "run_id": str(provenance.get("run_id") or run_dir.name),
        "created_at": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "experiment_profile": profile.name,
        "output_file_hashes": {name: sha256_file(run_dir / name) for name in output_names},
        **dict(provenance),
    }
    if interval_calibration is not None:
        calibration_payload = {
            "p50_radius": interval_calibration.p50_radius,
            "p90_radius": interval_calibration.p90_radius,
        }
        manifest["interval_calibration"] = calibration_payload
        manifest["interval_calibration_hash"] = canonical_hash(calibration_payload)
    if acceptance_policy is not None:
        policy_payload = acceptance_policy.to_manifest()
        manifest["acceptance_policy"] = policy_payload
        manifest["acceptance_policy_hash"] = canonical_hash(policy_payload)
    _write_json(run_dir / "manifest.json", manifest)
    return manifest


def verify_run(
    run_dir: Path,
    *,
    require_clean: bool = False,
    require_final: bool = False,
    require_formal: bool = False,
    expected_policy: EvidenceAcceptancePolicy | None = None,
    expected_interval_calibration: ExpectedIntervalCalibration | None = None,
    expected_provenance: Mapping[str, object] | None = None,
) -> list[str]:
    manifest_path = run_dir / "manifest.json"
    if run_dir.is_symlink():
        return ["evidence run directory must not be a symlink"]
    if manifest_path.is_symlink():
        return ["manifest.json must not be a symlink"]
    if not manifest_path.exists():
        return ["missing manifest.json"]
    try:
        manifest = _read_json_object(manifest_path, "manifest.json")
    except ValueError as exc:
        return [str(exc)]
    errors: list[str] = []
    if expected_provenance is not None:
        for field_name, expected_value in sorted(expected_provenance.items()):
            if manifest.get(field_name) != expected_value:
                errors.append(
                    f"provenance field differs from external anchor: {field_name}"
                )
    manifest_formal_state = manifest_has_formal_state(manifest)
    formal_state = manifest_formal_state or require_formal
    if require_formal and manifest.get("formal") is not True:
        errors.append("formal verification requires formal=true")
    elif manifest_formal_state and manifest.get("formal") is not True:
        errors.append("formal run manifest cannot be downgraded")
    truth_match_validation: tuple[
        list[dict[str, str]],
        list[Mapping[str, str]],
        list[str],
    ] | None = None
    truth_match_load_failed = False
    if formal_state:
        try:
            truth_match_validation = _load_validated_truth_match_rows(run_dir)
        except ValueError as exc:
            errors.append(str(exc))
            truth_match_load_failed = True
    configuration = manifest.get("configuration")
    valid_configuration = False
    formal_utfpr_test_interval = False
    if configuration is None:
        if expected_interval_calibration is not None:
            errors.append("formal run requires configuration mapping")
    else:
        if not isinstance(configuration, dict):
            errors.append("invalid configuration: expected an object")
        elif manifest.get("configuration_hash") != canonical_hash(configuration):
            errors.append("configuration hash mismatch")
        else:
            valid_configuration = True
            interval_run = configuration.get("input_mode") == "interval_association"
            formal_utfpr_test_interval = (
                formal_state
                and interval_run
                and configuration.get("dataset_id") == "utfpr"
                and configuration.get("dataset_split") == "test"
            )
            if formal_utfpr_test_interval:
                errors.extend(_validate_locked_test_provenance(manifest))
                if require_formal and expected_interval_calibration is None:
                    errors.append(
                        "formal UTFPR test interval run requires external calibration context",
                    )
                if (
                    "interval_calibration" not in manifest
                    or "interval_calibration_hash" not in manifest
                ):
                    errors.append(
                        "formal UTFPR test interval run requires interval_calibration",
                    )
                if (
                    "interval_calibration_source" not in manifest
                    or "interval_calibration_source_hash" not in manifest
                ):
                    errors.append(
                        "formal UTFPR test interval run requires interval_calibration_source",
                    )
                elif expected_interval_calibration is None:
                    try:
                        _validate_interval_calibration_source(manifest)
                    except ValueError as exc:
                        errors.append(f"invalid interval_calibration_source: {exc}")
            if expected_interval_calibration is None:
                errors.extend(
                    _verify_match_metrics(
                        run_dir,
                        "formal interval" if interval_run else "formal point",
                        manifest,
                    )
                )
                if interval_run:
                    errors.extend(_verify_interval_run_semantics(run_dir))
    if expected_interval_calibration is not None:
        if valid_configuration and not formal_utfpr_test_interval:
            errors.append(
                "external calibration context requires formal UTFPR test interval configuration"
            )
        try:
            _validate_expected_interval_calibration(
                manifest,
                expected_interval_calibration,
            )
        except ValueError as exc:
            errors.append(str(exc))
        errors.extend(_verify_match_metrics(run_dir, "formal interval", manifest))
        errors.extend(_verify_interval_run_semantics(run_dir))
    policy: EvidenceAcceptancePolicy | None = None
    policy_payload = manifest.get("acceptance_policy")
    if policy_payload is not None:
        try:
            policy = EvidenceAcceptancePolicy.from_manifest(policy_payload)
        except ValueError as exc:
            errors.append(f"invalid acceptance policy: {exc}")
        else:
            expected_policy_hash = manifest.get("acceptance_policy_hash")
            if expected_policy_hash != canonical_hash(policy.to_manifest()):
                errors.append("acceptance policy hash mismatch")
    if expected_policy is not None:
        expected_payload = expected_policy.to_manifest()
        if policy_payload is None:
            errors.append("manifest has no acceptance_policy")
        elif policy_payload != expected_payload:
            errors.append("acceptance policy differs from expected policy")
        if manifest.get("acceptance_policy_hash") != canonical_hash(expected_payload):
            errors.append("acceptance policy hash differs from expected policy")
        policy = expected_policy
    elif require_final and policy_payload is not None:
        errors.append("final run requires an externally anchored acceptance policy")
    elif require_final:
        policy = _legacy_final_acceptance_policy()
    requires_clean_worktree = require_clean or bool(
        require_final and policy is not None and policy.require_clean
    )
    if requires_clean_worktree and manifest.get("git_dirty") is not False:
        errors.append("final run requires git_dirty=false")
    hashes = manifest.get("output_file_hashes")
    if not isinstance(hashes, dict):
        return errors + ["manifest has no output_file_hashes"]
    if manifest.get("formal_finalized") is True:
        actual_paths: dict[str, Path] = {}
        for path in sorted(run_dir.rglob("*")):
            if path == manifest_path:
                continue
            name = path.relative_to(run_dir).as_posix()
            if path.is_symlink():
                errors.append(f"formal run output must not be a symlink: {name}")
            elif path.is_file():
                actual_paths[name] = path
        declared_names = set(hashes)
        if "manifest.json" in declared_names:
            errors.append("output_file_hashes must not include manifest.json")
            declared_names.remove("manifest.json")
        for name in sorted(actual_paths.keys() - declared_names):
            errors.append(f"unexpected output: {name}")
        for name in sorted(declared_names - actual_paths.keys()):
            errors.append(f"missing output: {name}")
        for name in sorted(actual_paths.keys() & declared_names):
            if sha256_file(actual_paths[name]) != hashes[name]:
                errors.append(f"hash mismatch: {name}")
    else:
        for name, expected in sorted(hashes.items()):
            path = run_dir / name
            if not path.exists():
                errors.append(f"missing output: {name}")
            elif sha256_file(path) != expected:
                errors.append(f"hash mismatch: {name}")
    if require_final and policy is not None:
        if not truth_match_load_failed:
            errors.extend(
                _verify_acceptance_policy(
                    run_dir,
                    policy,
                    truth_match_validation=truth_match_validation,
                )
            )
    elif truth_match_validation is not None:
        errors.extend(truth_match_validation[2])
    return errors


def _verify_interval_run_semantics(run_dir: Path) -> list[str]:
    try:
        truths = load_truth_events_csv(run_dir / "truth_events.csv")
        match_rows = _read_csv(run_dir / "match_results.csv")
        exclusion_rows = _read_csv(run_dir / "exclusions.csv")
    except (csv.Error, KeyError, OSError, UnicodeError, ValueError) as exc:
        return [f"formal interval run validation failed: {exc}"]

    errors: list[str] = []
    invalid_truths = [
        truth.measurement_id
        for truth in truths
        if truth.frame_start is None
        or truth.frame_end is None
        or truth.frame_end <= truth.frame_start
        or truth.anchor_bbox_xyxy is None
    ]
    if invalid_truths:
        errors.append(
            "formal interval truth requires a valid window anchor: " + ", ".join(invalid_truths)
        )
    errors.extend(_verify_interval_match_rows(match_rows, "matches"))
    errors.extend(_verify_interval_match_rows(exclusion_rows, "exclusions"))
    if (run_dir / "matching_sensitivity.json").exists():
        errors.append("formal interval run cannot contain matching_sensitivity.json")
    return errors


def _verify_match_metrics(
    run_dir: Path,
    label: str,
    manifest: Mapping[str, Any],
) -> list[str]:
    try:
        matches = load_match_results_csv(run_dir / "match_results.csv")
        metrics = _read_json_object(run_dir / "metrics.json", "metrics.json")
        interval_calibration = _interval_calibration_from_manifest(manifest)
    except (csv.Error, KeyError, OSError, UnicodeError, ValueError) as exc:
        return [f"{label} run validation failed: {exc}"]
    if metrics != build_match_metrics(
        matches,
        interval_calibration=interval_calibration,
    ):
        return [f"{label} metrics differ from match_results.csv"]
    return []


def _interval_calibration_from_manifest(
    manifest: Mapping[str, Any],
) -> IntervalCalibration | None:
    payload = manifest.get("interval_calibration")
    calibration_hash = manifest.get("interval_calibration_hash")
    if payload is None and calibration_hash is None:
        return None
    if not isinstance(payload, Mapping) or set(payload) != {"p50_radius", "p90_radius"}:
        raise ValueError("interval_calibration must contain p50_radius and p90_radius")
    if calibration_hash != canonical_hash(payload):
        raise ValueError("interval_calibration_hash mismatch")
    return IntervalCalibration(
        p50_radius=payload["p50_radius"],
        p90_radius=payload["p90_radius"],
    )


def _validate_expected_interval_calibration(
    manifest: Mapping[str, Any],
    expected: ExpectedIntervalCalibration,
) -> None:
    if manifest.get("experiment_profile") != expected.profile:
        raise ValueError("experiment_profile differs from expected frozen profile")
    calibration = _interval_calibration_from_manifest(manifest)
    if calibration != expected.frozen_profile.calibration:
        raise ValueError("interval_calibration differs from expected frozen profile")
    try:
        _validate_interval_calibration_source(manifest, expected=expected)
    except ValueError as exc:
        raise ValueError(f"invalid interval_calibration_source: {exc}") from exc


def _validate_interval_calibration_source(
    manifest: Mapping[str, Any],
    *,
    expected: ExpectedIntervalCalibration | None = None,
) -> None:
    source = manifest.get("interval_calibration_source")
    expected_fields = {
        "frozen_contract_sha256",
        "frozen_source_hash",
        "input_sha256",
        "validation_block_ids",
        "sample_count",
        "cluster_bootstrap",
    }
    if not isinstance(source, Mapping) or set(source) != expected_fields:
        raise ValueError("fields differ from schema version 1")
    if manifest.get("interval_calibration_source_hash") != canonical_hash(source):
        raise ValueError("hash mismatch")
    for field_name in (
        "frozen_contract_sha256",
        "frozen_source_hash",
        "input_sha256",
    ):
        if not _is_lower_sha256(source[field_name]):
            raise ValueError(f"{field_name} must be a lowercase SHA256")
    if source["frozen_contract_sha256"] != manifest.get("statistical_protocol_hash"):
        raise ValueError("frozen contract differs from statistical protocol")
    block_ids = source["validation_block_ids"]
    if not isinstance(block_ids, list):
        raise ValueError("validation_block_ids must be a list")
    try:
        validate_interval_calibration_block_ids(tuple(block_ids))
    except ValueError as exc:
        raise ValueError(f"invalid validation_block_ids: {exc}") from exc
    sample_count = source["sample_count"]
    if type(sample_count) is not int or sample_count < len(block_ids):
        raise ValueError("sample_count must cover every validation block")
    bootstrap = source["cluster_bootstrap"]
    if not isinstance(bootstrap, Mapping) or set(bootstrap) != {"iterations", "seed"}:
        raise ValueError("cluster_bootstrap must use 10000 iterations and seed 0")
    if (
        type(bootstrap["iterations"]) is not int
        or bootstrap["iterations"] != 10_000
        or type(bootstrap["seed"]) is not int
        or bootstrap["seed"] != 0
    ):
        raise ValueError("cluster_bootstrap must use 10000 iterations and seed 0")
    if expected is None:
        return
    frozen_profile = expected.frozen_profile
    if source["frozen_contract_sha256"] != expected.frozen_contract_sha256:
        raise ValueError("frozen_contract_sha256 differs from expected frozen run index")
    if source["frozen_source_hash"] != expected.frozen_source_hash:
        raise ValueError("frozen_source_hash differs from expected frozen run index")
    if source["input_sha256"] != frozen_profile.input_sha256:
        raise ValueError("input_sha256 differs from expected frozen profile")
    if block_ids != list(frozen_profile.validation_block_ids):
        raise ValueError("validation_block_ids differs from expected frozen profile")
    if sample_count != frozen_profile.sample_count:
        raise ValueError("sample_count differs from expected frozen profile")
    if bootstrap["iterations"] != frozen_profile.cluster_bootstrap_iterations:
        raise ValueError("cluster bootstrap iterations differ from expected frozen profile")
    if bootstrap["seed"] != frozen_profile.cluster_bootstrap_seed:
        raise ValueError("cluster bootstrap seed differs from expected frozen profile")


def _verify_interval_match_rows(
    rows: Sequence[Mapping[str, str]],
    artifact: str,
) -> list[str]:
    errors: list[str] = []
    crossing_fields = (
        "truth_crossing_time_s",
        "predicted_crossing_time_s",
        "time_delta_s",
    )
    if any(
        str(row.get(field_name) or "").strip() for row in rows for field_name in crossing_fields
    ):
        errors.append(f"formal interval {artifact} cannot contain crossing times")
    if any(str(row.get("predicted_frame_index") or "").strip() for row in rows):
        errors.append(f"formal interval {artifact} cannot contain predicted frames")
    if any(row.get("status") == "unmatched_prediction" for row in rows):
        errors.append(f"formal interval {artifact} cannot contain unmatched predictions")
    return errors


def export_thesis_results(run_dir: Path) -> None:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("proxy_only") or not metrics.get("matched_count"):
        raise ValueError("thesis results require matched independent ground truth")
    tables = run_dir / "tables"
    figures = run_dir / "figures"
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    table = (
        "\\begin{tabular}{rrrrr}\n"
        "N & MAE & RMSE & Median AE & P95 AE \\\\\n\n"
        "\\hline\n"
        f"{metrics['matched_count']} & {metrics['speed_mae_kmh']:.3f} & "
        f"{metrics['speed_rmse_kmh']:.3f} & {metrics['speed_median_ae_kmh']:.3f} & "
        f"{metrics['speed_p95_ae_kmh']:.3f} \\\\\n\n"
        "\\end{tabular}\n"
    )
    (tables / "speed_results.tex").write_text(table, encoding="utf-8")

    import matplotlib.pyplot as plt

    labels = ["MAE", "RMSE", "Median AE", "P95 AE"]
    values = [
        metrics["speed_mae_kmh"],
        metrics["speed_rmse_kmh"],
        metrics["speed_median_ae_kmh"],
        metrics["speed_p95_ae_kmh"],
    ]
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    axis.bar(labels, values, color="#315b7d")
    axis.set_ylabel("Speed error (km/h)")
    axis.set_title(f"Speed evidence run {run_dir.name}")
    figure.tight_layout()
    figure.savefig(figures / "speed_error_summary.png", dpi=180)
    plt.close(figure)


def _read_verified_ablation_run(
    run_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix=".evidence-ablation-input.") as temporary:
        snapshot = Path(temporary) / "run"
        try:
            if run_dir.is_symlink():
                snapshot.symlink_to(run_dir, target_is_directory=True)
            else:
                shutil.copytree(run_dir, snapshot, symlinks=True)
        except OSError as exc:
            raise ValueError(f"cannot snapshot evidence run {run_dir}: {exc}") from exc
        if snapshot.is_symlink():
            raise ValueError(f"invalid evidence run {run_dir}: snapshot root is a symlink")
        for path in snapshot.rglob("*"):
            if path.is_symlink():
                name = path.relative_to(snapshot).as_posix()
                raise ValueError(
                    f"invalid evidence run {run_dir}: snapshot contains symlink: {name}"
                )
        errors = verify_run(snapshot)
        if errors:
            raise ValueError(f"invalid evidence run {run_dir}: {'; '.join(errors)}")
        return (
            _read_json_object(snapshot / "manifest.json", "manifest.json"),
            _read_json_object(snapshot / "metrics.json", "metrics.json"),
            _read_json_object(snapshot / "ablation.json", "ablation.json"),
        )


def _is_lower_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_locked_test_provenance(manifest: Mapping[str, object]) -> list[str]:
    errors: list[str] = []
    locked = manifest.get("locked_test_protocol")
    if not isinstance(locked, Mapping):
        errors.append(
            "formal UTFPR test interval run requires locked_test_protocol provenance"
        )
    elif frozenset(locked) != _LOCKED_TEST_PROTOCOL_PROVENANCE_FIELDS:
        errors.append("locked_test_protocol fields differ from schema version 1")
    else:
        protocol_id = locked.get("protocol_id")
        if not isinstance(protocol_id, str) or not protocol_id:
            errors.append("locked_test_protocol protocol_id must be a non-empty string")
        for field_name in ("contract_sha256", "source_hash"):
            if not _is_lower_sha256(locked.get(field_name)):
                errors.append(f"locked_test_protocol {field_name} must be a lowercase SHA256")

    freeze = manifest.get("algorithm_freeze")
    if not isinstance(freeze, Mapping):
        errors.append("formal UTFPR test interval run requires algorithm_freeze provenance")
        return errors
    if frozenset(freeze) != _ALGORITHM_FREEZE_PROVENANCE_FIELDS:
        errors.append("algorithm_freeze fields differ from schema version 1")
        return errors
    if not _is_lower_sha256(freeze.get("sha256")):
        errors.append("algorithm_freeze sha256 must be a lowercase SHA256")
    if freeze.get("receipt_schema_version") != 1:
        errors.append("algorithm_freeze receipt_schema_version must be integer 1")
    if not _is_lower_sha256(freeze.get("receipt_source_hash")):
        errors.append("algorithm_freeze receipt_source_hash must be a lowercase SHA256")

    anchors = freeze.get("actual_anchors")
    if not isinstance(anchors, Mapping) or frozenset(anchors) != (
        _ALGORITHM_FREEZE_ACTUAL_ANCHOR_FIELDS
    ):
        errors.append("algorithm_freeze actual_anchors fields differ from schema version 1")
        return errors
    git_commit = anchors.get("git_commit")
    if (
        not isinstance(git_commit, str)
        or len(git_commit) not in {40, 64}
        or any(character not in "0123456789abcdef" for character in git_commit)
    ):
        errors.append("algorithm_freeze git_commit must be a lowercase Git digest")
    for field_name in sorted(_ALGORITHM_FREEZE_ACTUAL_ANCHOR_FIELDS - {"git_commit"}):
        if not _is_lower_sha256(anchors.get(field_name)):
            errors.append(f"algorithm_freeze {field_name} must be a lowercase SHA256")
    for field_name in sorted(_TOP_LEVEL_FREEZE_ANCHORS):
        if anchors.get(field_name) != manifest.get(field_name):
            errors.append(
                f"algorithm_freeze {field_name} differs from manifest provenance"
            )
    return errors


def aggregate_ablation_runs(run_dirs: Iterable[Path], output_dir: Path) -> None:
    order = {
        name: index
        for index, name in enumerate(("baseline_regression", "kalman", "adaptive_fusion", "full"))
    }
    rows: list[dict[str, Any]] = []
    shared_inputs: dict[str, object] | None = None
    for run_dir in run_dirs:
        manifest, metrics, ablation = _read_verified_ablation_run(run_dir)
        profile = manifest.get("experiment_profile")
        if ablation.get("profile") != profile:
            raise ValueError(f"ablation.json profile differs from manifest: {run_dir}")
        if manifest_has_formal_state(manifest) and (
            manifest.get("formal_finalized") is not True
            or manifest.get("formal_status") != "verified"
            or manifest.get("formal_verification_errors") != []
        ):
            raise ValueError(f"formal evidence run is not finalized and verified: {run_dir}")

        dataset_hashes = manifest.get("dataset_file_hashes")
        if not isinstance(dataset_hashes, Mapping) or not dataset_hashes:
            raise ValueError(f"dataset_file_hashes must be a non-empty mapping: {run_dir}")
        dataset_hashes = dict(dataset_hashes)
        for clip, file_hash in dataset_hashes.items():
            if not _is_lower_sha256(file_hash):
                raise ValueError(
                    f"dataset_file_hashes[{clip}] must be a lowercase SHA256: {run_dir}"
                )
        clip_keys = set(dataset_hashes)
        inputs: dict[str, object] = {"dataset_file_hashes": dataset_hashes}
        for mapping_field, scalar_field in (
            ("observation_cache_hashes", "observation_cache_hash"),
            ("association_hashes", "association_hash"),
        ):
            hashes = manifest.get(mapping_field)
            if not isinstance(hashes, Mapping):
                raise ValueError(f"{mapping_field} must be a mapping: {run_dir}")
            hashes = dict(hashes)
            for clip, file_hash in hashes.items():
                if not _is_lower_sha256(file_hash):
                    raise ValueError(
                        f"{mapping_field}[{clip}] must be a lowercase SHA256: {run_dir}"
                    )
            if set(hashes) != clip_keys:
                raise ValueError(f"{mapping_field} keys differ from dataset_file_hashes: {run_dir}")
            if manifest.get(scalar_field) != canonical_hash(hashes):
                raise ValueError(f"{scalar_field} differs from {mapping_field}: {run_dir}")
            inputs[mapping_field] = hashes
            inputs[scalar_field] = manifest[scalar_field]
        for field_name in ("model_weights_hash", "configuration_hash"):
            field_value = manifest.get(field_name)
            if not _is_lower_sha256(field_value):
                raise ValueError(f"{field_name} must be a lowercase SHA256: {run_dir}")
            inputs[field_name] = field_value
        if shared_inputs is None:
            shared_inputs = inputs
        elif inputs != shared_inputs:
            raise ValueError(
                "ablation runs must share dataset, cache, association, "
                "model, and configuration hashes"
            )
        rows.append({**metrics, "profile": profile})
    if len(rows) != len(order) or {str(row["profile"]) for row in rows} != set(order):
        raise ValueError("ablation export requires all four fixed profiles exactly once")
    assert shared_inputs is not None
    rows.sort(key=lambda row: order.get(str(row["profile"]), 99))
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.",
            suffix=".part",
            dir=output_dir.parent,
        )
    )
    try:
        tables = temporary / "tables"
        figures = temporary / "figures"
        tables.mkdir()
        figures.mkdir()
        _write_json(
            temporary / "ablation.json",
            {
                "observation_cache_hash": shared_inputs["observation_cache_hash"],
                "runs": rows,
            },
        )
        lines = [
            "\\begin{tabular}{lrrr}",
            "Profile & N & MAE & RMSE \\\\",
            "\\hline",
        ]
        lines.extend(
            f"{row['profile']} & {row['matched_count']} & {row['speed_mae_kmh']:.3f} & "
            f"{row['speed_rmse_kmh']:.3f} \\\\"
            for row in rows
        )
        lines.append("\\end{tabular}")
        (tables / "ablation_results.tex").write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(7.2, 3.8))
        try:
            positions = range(len(rows))
            axis.bar(
                [position - 0.2 for position in positions],
                [row["speed_mae_kmh"] for row in rows],
                width=0.4,
                label="MAE",
            )
            axis.bar(
                [position + 0.2 for position in positions],
                [row["speed_rmse_kmh"] for row in rows],
                width=0.4,
                label="RMSE",
            )
            axis.set_xticks(
                list(positions),
                [str(row["profile"]) for row in rows],
                rotation=15,
            )
            axis.set_ylabel("Speed error (km/h)")
            axis.legend()
            figure.tight_layout()
            figure.savefig(figures / "ablation_error.png", dpi=180)
        finally:
            plt.close(figure)
        try:
            rename_directory_noreplace(temporary, output_dir)
        except FileExistsError as exc:
            raise ValueError(f"output already exists: {output_dir}") from exc
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _verify_acceptance_policy(
    run_dir: Path,
    policy: EvidenceAcceptancePolicy,
    *,
    truth_match_validation: tuple[
        list[dict[str, str]],
        list[Mapping[str, str]],
        list[str],
    ]
    | None = None,
) -> list[str]:
    errors: list[str] = []
    truth_path = run_dir / "truth_events.csv"
    matches_path = run_dir / "match_results.csv"
    metrics_path = run_dir / "metrics.json"
    if not truth_path.exists() or not matches_path.exists() or not metrics_path.exists():
        return ["final run requires truth_events.csv, match_results.csv and metrics.json"]

    try:
        if truth_match_validation is None:
            truth_match_validation = _load_validated_truth_match_rows(run_dir)
        truth_rows, validated_match_rows, reference_errors = truth_match_validation
        metrics = _read_json_object(metrics_path, "metrics.json")
        matched_metric = _metric_count(metrics, "matched_count")
    except ValueError as exc:
        return [str(exc)]
    errors.extend(reference_errors)
    matched_rows = [
        row for row in validated_match_rows if row.get("status") == MatchStatus.MATCHED.value
    ]
    matched_count = len(matched_rows)
    if matched_count < policy.minimum_matches:
        errors.append(f"final run requires at least {policy.minimum_matches} matched events")
    if matched_metric != matched_count:
        errors.append("metrics matched_count does not match match_results.csv")

    if policy.reject_proxy_ground_truth and (
        bool(metrics.get("proxy_only"))
        or any(_truth_source_is_proxy(row.get("source", "")) for row in truth_rows)
    ):
        errors.append("final run cannot use proxy ground truth")

    for dimension, minimum in policy.minimum_groups.items():
        values = {
            value
            for row in matched_rows
            if (value := _acceptance_group_value(row, dimension)) is not None
        }
        if len(values) < minimum:
            errors.append(_minimum_group_error(dimension, minimum))

    group_counts: dict[str, dict[str, int]] = {}
    for dimension in set(policy.minimum_matches_per_group) | set(policy.required_group_values):
        counts: dict[str, int] = {}
        for row in matched_rows:
            value = _acceptance_group_value(row, dimension)
            if value is not None:
                counts[value] = counts.get(value, 0) + 1
        group_counts[dimension] = counts

    for dimension, required_values in policy.required_group_values.items():
        missing = [value for value in required_values if not group_counts[dimension].get(value)]
        if missing:
            errors.append(f"final run requires {dimension} groups: " + ", ".join(missing))

    for dimension, minimum in policy.minimum_matches_per_group.items():
        required_values = policy.required_group_values.get(
            dimension,
            tuple(sorted(group_counts[dimension])),
        )
        low_sample = [
            value for value in required_values if group_counts[dimension].get(value, 0) < minimum
        ]
        if low_sample:
            errors.append(_minimum_matches_per_group_error(dimension, minimum, low_sample))

    eligible_truth_counts: dict[str, int] = {}
    for row in truth_rows:
        group = _optional_text(row.get("eligible_group"))
        if group is not None:
            eligible_truth_counts[group] = eligible_truth_counts.get(group, 0) + 1
    for group, expected in policy.expected_eligible_truth_by_group.items():
        actual = eligible_truth_counts.get(group, 0)
        if actual != expected:
            errors.append(
                f"eligible truth denominator mismatch: {group} expected {expected}, found {actual}"
            )
    expected_eligible_total = sum(policy.expected_eligible_truth_by_group.values())
    if policy.expected_eligible_truth_by_group:
        try:
            eligible_truth_metric = _metric_count(metrics, "eligible_truth_count")
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if eligible_truth_metric != expected_eligible_total:
                errors.append("metrics eligible_truth_count does not match frozen denominator")
    return errors


def _load_validated_truth_match_rows(
    run_dir: Path,
) -> tuple[list[dict[str, str]], list[Mapping[str, str]], list[str]]:
    truth_rows = _read_verification_csv(
        run_dir / "truth_events.csv",
        "truth_events.csv",
        {
            "clip",
            "camera_id",
            "measurement_id",
            "measurement_line",
            "timestamp_s",
            "frame_index",
            "lane_id",
            "class_name",
            "gt_speed_kmh",
            "source",
            "eligible_group",
        },
    )
    match_rows = _read_verification_csv(
        run_dir / "match_results.csv",
        "match_results.csv",
        {
            "status",
            "clip",
            "camera_id",
            "measurement_id",
            "measurement_line",
            "truth_crossing_time_s",
            "truth_frame_index",
            "lane_id",
            "class_name",
            "gt_speed_kmh",
            "eligible_group",
        },
    )
    validated_match_rows, errors = _validated_truth_match_rows(truth_rows, match_rows)
    return truth_rows, validated_match_rows, errors


def _validated_truth_match_rows(
    truth_rows: Sequence[Mapping[str, str]],
    match_rows: Sequence[Mapping[str, str]],
) -> tuple[list[Mapping[str, str]], list[str]]:
    errors: list[str] = []
    truths: dict[tuple[str, str, str], Mapping[str, str]] = {}
    for row in truth_rows:
        key = _truth_identity(row)
        if key in truths:
            errors.append(f"duplicate truth identity: {_identity_label(key)}")
            continue
        truths[key] = row

    validated: list[Mapping[str, str]] = []
    seen_truths: set[tuple[str, str, str]] = set()
    truth_statuses = {
        MatchStatus.MATCHED.value,
        MatchStatus.AMBIGUOUS.value,
        MatchStatus.UNMATCHED_TRUTH.value,
    }
    for row in match_rows:
        status = row.get("status")
        if status == MatchStatus.UNMATCHED_PREDICTION.value:
            continue
        if status not in truth_statuses:
            errors.append(f"invalid truth-side match status: {status or 'missing'}")
            continue
        key = _truth_identity(row)
        truth = truths.get(key)
        if truth is None:
            errors.append(f"match_results.csv references unknown truth: {_identity_label(key)}")
            continue
        if key in seen_truths:
            errors.append("duplicate truth reference in match_results.csv: " + _identity_label(key))
            continue
        seen_truths.add(key)
        if _optional_text(row.get("eligible_group")) != _optional_text(truth.get("eligible_group")):
            errors.append(f"match eligible_group differs from truth: {_identity_label(key)}")
            continue
        if row.get("measurement_line") != truth.get("measurement_line"):
            errors.append(f"match measurement_line differs from truth: {_identity_label(key)}")
            continue
        if _verification_optional_float(
            row.get("gt_speed_kmh"),
            "match_results.csv: gt_speed_kmh",
        ) != _verification_optional_float(
            truth.get("gt_speed_kmh"),
            "truth_events.csv: gt_speed_kmh",
        ):
            errors.append(f"match gt_speed_kmh differs from truth: {_identity_label(key)}")
            continue
        if _verification_optional_float(
            row.get("truth_crossing_time_s"),
            "match_results.csv: truth_crossing_time_s",
        ) != _verification_optional_float(
            truth.get("timestamp_s"),
            "truth_events.csv: timestamp_s",
        ):
            errors.append(f"match truth_crossing_time_s differs from truth: {_identity_label(key)}")
            continue
        if _verification_optional_int(
            row.get("truth_frame_index"),
            "match_results.csv: truth_frame_index",
        ) != _verification_optional_int(
            truth.get("frame_index"),
            "truth_events.csv: frame_index",
        ):
            errors.append(f"match truth_frame_index differs from truth: {_identity_label(key)}")
            continue
        if _optional_text(row.get("class_name")) != _optional_text(truth.get("class_name")):
            errors.append(f"match class_name differs from truth: {_identity_label(key)}")
            continue
        if _optional_text(row.get("lane_id")) != _optional_text(truth.get("lane_id")):
            errors.append(f"match lane_id differs from truth: {_identity_label(key)}")
            continue
        validated.append(row)

    missing_truths = sorted(set(truths) - seen_truths)
    if missing_truths:
        errors.append(f"match_results.csv is missing {len(missing_truths)} truth references")
    return validated, errors


def _truth_identity(row: Mapping[str, str]) -> tuple[str, str, str]:
    return (
        str(row.get("clip") or ""),
        str(row.get("camera_id") or ""),
        str(row.get("measurement_id") or ""),
    )


def _identity_label(identity: tuple[str, str, str]) -> str:
    return "/".join(value or "<missing>" for value in identity)


def _acceptance_group_value(row: Mapping[str, str], dimension: str) -> str | None:
    if dimension == "location_id":
        camera_id = _optional_text(row.get("camera_id"))
        return camera_id.rsplit("_", 1)[0] if camera_id is not None else None
    return _optional_text(row.get(dimension))


def _minimum_group_error(dimension: str, minimum: int) -> str:
    if dimension == "location_id":
        return f"final run requires at least {minimum} locations"
    if dimension == "camera_id":
        return f"final run requires at least {minimum} cameras"
    return f"final run requires at least {minimum} {dimension} groups"


def _minimum_matches_per_group_error(
    dimension: str,
    minimum: int,
    values: Sequence[str],
) -> str:
    label = "camera" if dimension == "camera_id" else dimension
    return f"final run requires {minimum} matches per {label}: " + ", ".join(values)


def _truth_source_is_proxy(source: str) -> bool:
    normalized = source.strip().lower().replace("-", "_").replace(" ", "_")
    return normalized in _PROXY_GROUND_TRUTH_SOURCES


def _stratified_metrics(
    matches: list[SpeedGroundTruthMatch],
    *,
    interval_calibration: IntervalCalibration | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dimensions = {
        "location_id": lambda item: item.camera_id.rsplit("_", 1)[0],
        "camera_id": lambda item: item.camera_id,
        "class_name": lambda item: item.class_name or "unknown",
        "speed_band": _speed_band,
        "distance_band": lambda item: item.distance_band or "unknown",
        "occlusion_band": lambda item: item.occlusion_band or "unknown",
        "eligible_group": lambda item: item.eligible_group or "unassigned",
    }
    for dimension, getter in dimensions.items():
        groups: dict[str, list[SpeedGroundTruthMatch]] = {}
        for item in matches:
            groups.setdefault(getter(item), []).append(item)
        for value, group in sorted(groups.items()):
            rows.append(
                {
                    "dimension": dimension,
                    "value": value,
                    **build_match_metrics(
                        group,
                        interval_calibration=interval_calibration,
                    ),
                }
            )
    return rows


def _speed_band(item: SpeedGroundTruthMatch) -> str:
    if item.gt_speed_kmh is None:
        return "unknown"
    if item.gt_speed_kmh < 30.0:
        return "low_lt_30"
    return "medium_30_60" if item.gt_speed_kmh < 60.0 else "high_ge_60"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _temporary_sibling(path: Path) -> Path:
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    return Path(temporary)


def _publish_files(
    files: Sequence[tuple[Path, Path]],
    *,
    commit_path: Path,
) -> None:
    published: list[tuple[Path, Path]] = []
    try:
        for source, destination in files:
            try:
                os.link(source, destination)
            except FileExistsError as exc:
                if destination != commit_path and _files_match(source, destination):
                    continue
                raise ValueError(f"association artifact already exists: {destination}") from exc
            published.append((source, destination))
    except BaseException:
        for source, destination in reversed(published):
            try:
                if destination.samefile(source):
                    destination.unlink()
            except OSError:
                pass
        raise


def _files_match(source: Path, destination: Path) -> bool:
    try:
        destination_bytes = _read_regular_file_bytes(destination, destination.name)
    except ValueError:
        return False
    return sha256_file(source) == _sha256_bytes(destination_bytes)


def _truth_event_row(event: SpeedGroundTruthEvent) -> dict[str, Any]:
    row = asdict(event)
    row["anchor_bbox_xyxy"] = (
        json.dumps(event.anchor_bbox_xyxy, separators=(",", ":"))
        if event.anchor_bbox_xyxy is not None
        else None
    )
    return row


def _association_sort_key(item: GroundTruthAssociation) -> tuple[str, str, str, str]:
    return item.dataset_id, item.clip, item.camera_id, item.measurement_id


def _reject_duplicate_associations(associations: Iterable[GroundTruthAssociation]) -> None:
    seen: set[tuple[str, str, str, str]] = set()
    associated_trackers: set[tuple[str, str, str, int]] = set()
    for association in associations:
        key = _association_sort_key(association)
        if key in seen:
            raise ValueError("duplicate association key: " + "/".join(key))
        seen.add(key)
        tracker_id = association.tracker_id
        if association.status is not AssociationStatus.ASSOCIATED or tracker_id is None:
            continue
        tracker_key = (
            association.dataset_id,
            association.clip,
            association.camera_id,
            tracker_id,
        )
        if tracker_key in associated_trackers:
            raise ValueError(f"duplicate associated tracker_id: {tracker_id}")
        associated_trackers.add(tracker_key)


def _validate_observation_fields(row: Mapping[str, Any], index: int) -> None:
    missing = sorted(_OBSERVATION_FIELDS - row.keys())
    unexpected = sorted(row.keys() - _OBSERVATION_FIELDS)
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if unexpected:
            details.append("unexpected: " + ", ".join(unexpected))
        raise ValueError(f"observation {index} field mismatch: {'; '.join(details)}")

    for field_name in ("frame_index", "tracker_id", "class_id"):
        value = row[field_name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"observation {index} {field_name} must be a non-negative integer")
    timestamp = row["timestamp_s"]
    if (
        isinstance(timestamp, bool)
        or not isinstance(timestamp, (int, float))
        or not math.isfinite(float(timestamp))
        or float(timestamp) < 0.0
    ):
        raise ValueError(f"observation {index} timestamp_s must be a finite non-negative number")
    class_name = row["class_name"]
    if not isinstance(class_name, str) or not class_name.strip():
        raise ValueError(f"observation {index} class_name must be a non-empty string")

    bbox = _finite_list(row["bbox"], length=4, label=f"observation {index} bbox")
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError(f"observation {index} bbox must have positive area")
    _finite_list(
        row["ground_contact_point"],
        length=2,
        label=f"observation {index} ground_contact_point",
    )
    _finite_list(
        row["world_point"],
        length=2,
        label=f"observation {index} world_point",
    )
    for field_name in ("detection_confidence", "calibration_quality"):
        value = row[field_name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"observation {index} {field_name} must be within [0, 1]")


def _finite_list(value: object, *, length: int, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must contain {length} finite numbers")
    if any(
        isinstance(item, bool)
        or not isinstance(item, (int, float))
        or not math.isfinite(float(item))
        for item in value
    ):
        raise ValueError(f"{label} must contain {length} finite numbers")
    return [float(item) for item in value]


def _sort_and_reject_duplicate_observations(rows: list[dict[str, Any]]) -> None:
    rows.sort(key=lambda row: (int(row["frame_index"]), int(row["tracker_id"])))
    previous: tuple[int, int] | None = None
    for row in rows:
        key = int(row["frame_index"]), int(row["tracker_id"])
        if key == previous:
            raise ValueError(
                f"duplicate observation key: frame_index={key[0]}, tracker_id={key[1]}"
            )
        previous = key


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeError) as exc:
        raise ValueError(f"invalid {label}: unreadable JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"invalid {label}: expected a JSON object")
    return payload


_FileStatSnapshot = tuple[int, int, int, int, int, int]


def _read_regular_file_snapshot(
    path: str | Path,
    label: str,
    *,
    dir_fd: int | None = None,
) -> tuple[bytes, _FileStatSnapshot]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags, dir_fd=dir_fd)
        try:
            handle = os.fdopen(descriptor, "rb")
        except BaseException:
            os.close(descriptor)
            raise
        with handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(f"{label} must be a regular file")
            payload = handle.read()
            after = os.fstat(handle.fileno())
            before_snapshot = _stable_file_stat_snapshot(before)
            after_snapshot = _stable_file_stat_snapshot(after)
            if after_snapshot != before_snapshot:
                raise ValueError(f"{label} changed during read")
            return payload, after_snapshot
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(f"{label} must be a regular file") from exc


def _read_regular_file_bytes(path: Path, label: str) -> bytes:
    payload, _ = _read_regular_file_snapshot(path, label)
    return payload


def _stable_file_stat_snapshot(value: os.stat_result) -> _FileStatSnapshot:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _read_json_object_bytes(payload_bytes: bytes, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"invalid {label}: unreadable JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"invalid {label}: expected a JSON object")
    return payload


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _read_verification_csv(
    path: Path,
    label: str,
    required_fields: set[str],
) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or ())
            missing = sorted(required_fields - fields)
            if missing:
                raise ValueError(f"invalid {label}: missing columns: {', '.join(missing)}")
            rows: list[dict[str, str]] = []
            for index, row in enumerate(reader, start=2):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"invalid {label}: malformed row {index}")
                rows.append({str(key): str(value) for key, value in row.items()})
            return rows
    except ValueError:
        raise
    except (csv.Error, OSError, UnicodeError) as exc:
        raise ValueError(f"invalid {label}: unreadable CSV") from exc


def _metric_count(metrics: Mapping[str, Any], field_name: str) -> int:
    value = metrics.get(field_name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"invalid metrics.json: {field_name} must be a non-negative integer")
    return value


def _verification_optional_float(value: str | None, field_name: str) -> float | None:
    if value in {None, "", "None"}:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field_name}: expected a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"invalid {field_name}: expected a finite number")
    return number


def _verification_optional_int(value: str | None, field_name: str) -> int | None:
    if value in {None, "", "None"}:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field_name}: expected an integer") from exc


def _optional_text(value: str | None) -> str | None:
    return value if value not in {None, "", "None"} else None


def _sha256_value(value: Any, field: str) -> str:
    text = str(value or "").lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{field} must be a SHA256 hex digest")
    return text


def _optional_float(value: str | None) -> float | None:
    return float(value) if value not in {None, "", "None"} else None


def _optional_int(value: str | None) -> int | None:
    return int(value) if value not in {None, "", "None"} else None


def _optional_bool(value: str | None) -> bool | None:
    if value in {None, "", "None"}:
        return None
    normalized = value.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean value: {value}")


def _optional_bbox(value: str | None) -> tuple[float, float, float, float] | None:
    if value in {None, "", "None"}:
        return None
    parsed = json.loads(value)
    if not isinstance(parsed, list) or len(parsed) != 4:
        raise ValueError("anchor_bbox_xyxy must be a JSON array with four coordinates")
    return float(parsed[0]), float(parsed[1]), float(parsed[2]), float(parsed[3])


def _policy_mapping(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError("acceptance policy mappings must be objects with string keys")
    return dict(value)


def _policy_counts(
    values: Mapping[str, object],
    field_name: str,
    *,
    allow_zero: bool = False,
) -> dict[str, int]:
    return {
        _policy_dimension(dimension): _policy_count(
            value,
            f"{field_name}[{dimension}]",
            allow_zero=allow_zero,
        )
        for dimension, value in sorted(values.items())
    }


def _policy_count(value: object, field_name: str, *, allow_zero: bool) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        comparator = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field_name} must be {comparator}")
    return value


def _policy_dimension(value: object) -> str:
    dimension = str(value).strip()
    if not dimension:
        raise ValueError("acceptance policy dimension must not be empty")
    return dimension


def _policy_group_value(value: object) -> str:
    group = str(value).strip()
    if not group:
        raise ValueError("acceptance policy group value must not be empty")
    return group


def _legacy_final_acceptance_policy() -> EvidenceAcceptancePolicy:
    return EvidenceAcceptancePolicy(
        policy_id="legacy_brno_final_v1",
        minimum_matches=300,
        minimum_groups={"location_id": 3, "camera_id": 9},
        minimum_matches_per_group={"camera_id": 20},
    )
