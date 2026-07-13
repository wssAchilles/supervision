from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml
from domain.speed.interval_estimation import IntervalSpeedMethod
from domain.speed.lane_scale_calibration import LaneScaleCalibrationMode

from ops.evidence.core import _read_regular_file_bytes
from ops.evidence.utfpr.trial_core import (
    UTFPRBaseTrialConfig,
    UTFPRGroundContactMode,
    UTFPRSet01TrialSourceSpec,
    UTFPRTrialSourceHashes,
)
from ops.evidence.utfpr.tuning import (
    CandidateDefinition,
    TrialSearchSpace,
    tuning_protocol_payload,
)

_BASELINE_SCALAR_CONFIG = {
    "contact_point_mode": UTFPRGroundContactMode.CACHED.value,
    "max_frame_gap": 15,
    "method": IntervalSpeedMethod.OLS.value,
}
_CALIBRATION_SHRINKAGE_STRENGTHS = (0.0, 2.0, 5.0, 10.0, 20.0)
_CALIBRATION_BASELINE_SCALAR_CONFIG = {
    "mode": LaneScaleCalibrationMode.GLOBAL.value,
    "shrinkage_strength": 0.0,
}
_RUN_CONFIG_FIELDS = frozenset(
    {"schema_version", "dataset_id", "set_id", "split", "bundle", "geometry", "protocol"}
)


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> object:
    seen: set[str] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ValueError("Set01 tuning config keys must be strings")
        if key in seen:
            raise ValueError(f"duplicate YAML key: {key}")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class StageOneCandidate:
    candidate_id: str
    config: UTFPRBaseTrialConfig
    definition: CandidateDefinition


@dataclass(frozen=True)
class CalibrationCandidate:
    candidate_id: str
    mode: LaneScaleCalibrationMode
    shrinkage_strength: float
    definition: CandidateDefinition


@dataclass(frozen=True)
class Set01TuningRunConfig:
    source_spec: UTFPRSet01TrialSourceSpec
    expected_source_hashes: UTFPRTrialSourceHashes
    eligible_truth_count: int
    protocol_path: Path
    protocol_sha256: str
    config_sha256: str
    geometry_asset_group: str

    def __post_init__(self) -> None:
        if not isinstance(self.source_spec, UTFPRSet01TrialSourceSpec):
            raise TypeError("source_spec must be a UTFPRSet01TrialSourceSpec")
        if not isinstance(self.expected_source_hashes, UTFPRTrialSourceHashes):
            raise TypeError("expected_source_hashes must be UTFPRTrialSourceHashes")
        if (
            isinstance(self.eligible_truth_count, bool)
            or not isinstance(self.eligible_truth_count, int)
            or self.eligible_truth_count <= 0
        ):
            raise ValueError("eligible_truth_count must be a positive integer")
        if not isinstance(self.protocol_path, Path):
            raise TypeError("protocol_path must be a Path")
        _require_sha256(self.protocol_sha256, "protocol_sha256")
        _require_sha256(self.config_sha256, "config_sha256")
        if self.geometry_asset_group != "utfpr_official_set03_geometry":
            raise ValueError("geometry_asset_group differs from the frozen source")
        expected = self.expected_source_hashes
        source = self.source_spec
        if (
            expected.bundle_manifest_sha256 != source.bundle_manifest_sha256
            or expected.lanes_sha256 != source.lanes_sha256
            or expected.matrix_sha256 != source.matrix_sha256
        ):
            raise ValueError("source specification differs from expected source hashes")


def load_set01_tuning_run_config(
    config_path: Path,
    *,
    repo_root: Path,
) -> Set01TuningRunConfig:
    source = _read_config_file(config_path, "Set01 tuning run config")
    payload = _mapping(
        yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
        "Set01 tuning run config",
    )
    if set(payload) != _RUN_CONFIG_FIELDS:
        raise ValueError("Set01 tuning run config fields differ from schema version 1")
    if payload.get("schema_version") != 1 or isinstance(payload.get("schema_version"), bool):
        raise ValueError("unsupported Set01 tuning run config schema_version")
    for field_name, expected in (
        ("dataset_id", "utfpr"),
        ("set_id", "Set01"),
        ("split", "dev"),
    ):
        if payload.get(field_name) != expected:
            raise ValueError(f"Set01 tuning run {field_name} differs from contract")

    bundle = _mapping(payload.get("bundle"), "Set01 tuning bundle")
    _require_fields(
        bundle,
        {
            "path",
            "manifest_sha256",
            "truth_events_sha256",
            "association_artifact_hash",
            "observation_cache_hash",
            "eligible_truth_count",
        },
        "Set01 tuning bundle",
    )
    geometry = _mapping(payload.get("geometry"), "Set01 tuning geometry")
    _require_fields(
        geometry,
        {
            "asset_group",
            "byte_identity_scope",
            "lanes_path",
            "lanes_sha256",
            "matrix_path",
            "matrix_sha256",
        },
        "Set01 tuning geometry",
    )
    if geometry.get("byte_identity_scope") != "utfpr_official_shared_geometry_bytes":
        raise ValueError("Set01 tuning geometry byte identity scope differs from contract")
    protocol = _mapping(payload.get("protocol"), "Set01 tuning protocol")
    _require_fields(protocol, {"path", "sha256"}, "Set01 tuning protocol")

    protocol_path = _repo_path(repo_root, _text(protocol, "path"))
    protocol_source = _read_config_file(protocol_path, "UTFPR tuning protocol")
    protocol_sha256 = _sha256_bytes(protocol_source)
    expected_protocol_sha256 = _sha256_text(protocol, "sha256")
    if protocol_sha256 != expected_protocol_sha256:
        raise ValueError("UTFPR tuning protocol SHA256 differs from run config")
    protocol_payload = _mapping(
        yaml.load(protocol_source.decode("utf-8"), Loader=_UniqueKeyLoader),
        "UTFPR tuning protocol",
    )
    if protocol_payload != tuning_protocol_payload():
        raise ValueError("UTFPR tuning protocol payload differs from runtime contract")

    eligible_truth_count = bundle.get("eligible_truth_count")
    if isinstance(eligible_truth_count, bool) or not isinstance(eligible_truth_count, int):
        raise ValueError("eligible_truth_count must be a positive integer")
    return Set01TuningRunConfig(
        source_spec=UTFPRSet01TrialSourceSpec(
            bundle_dir=_repo_path(repo_root, _text(bundle, "path")),
            lanes_path=_repo_path(repo_root, _text(geometry, "lanes_path")),
            matrix_path=_repo_path(repo_root, _text(geometry, "matrix_path")),
            bundle_manifest_sha256=_sha256_text(bundle, "manifest_sha256"),
            lanes_sha256=_sha256_text(geometry, "lanes_sha256"),
            matrix_sha256=_sha256_text(geometry, "matrix_sha256"),
        ),
        expected_source_hashes=UTFPRTrialSourceHashes(
            bundle_manifest_sha256=_sha256_text(bundle, "manifest_sha256"),
            truth_events_sha256=_sha256_text(bundle, "truth_events_sha256"),
            association_artifact_hash=_sha256_text(
                bundle,
                "association_artifact_hash",
            ),
            observation_cache_hash=_sha256_text(bundle, "observation_cache_hash"),
            lanes_sha256=_sha256_text(geometry, "lanes_sha256"),
            matrix_sha256=_sha256_text(geometry, "matrix_sha256"),
        ),
        eligible_truth_count=eligible_truth_count,
        protocol_path=protocol_path,
        protocol_sha256=protocol_sha256,
        config_sha256=_sha256_bytes(source),
        geometry_asset_group=_text(geometry, "asset_group"),
    )


def stage_one_candidates() -> tuple[StageOneCandidate, ...]:
    candidates: list[StageOneCandidate] = []
    for contact_mode in (
        UTFPRGroundContactMode.CACHED,
        UTFPRGroundContactMode.BBOX_BOTTOM,
    ):
        for method in (IntervalSpeedMethod.OLS, IntervalSpeedMethod.HUBER):
            for max_frame_gap in (15, 20):
                config = UTFPRBaseTrialConfig(
                    contact_point_mode=contact_mode,
                    method=method,
                    max_frame_gap=max_frame_gap,
                )
                candidate_id = f"{contact_mode.value}-{method.value}-gap{max_frame_gap}"
                candidates.append(
                    StageOneCandidate(
                        candidate_id=candidate_id,
                        config=config,
                        definition=CandidateDefinition(
                            candidate_id,
                            scalar_config=_selection_scalar_config(config),
                            baseline_scalar_config=_BASELINE_SCALAR_CONFIG,
                        ),
                    )
                )
    ordered = tuple(sorted(candidates, key=lambda item: item.candidate_id))
    TrialSearchSpace(candidate.definition for candidate in ordered)
    return ordered


def calibration_candidates() -> tuple[CalibrationCandidate, ...]:
    candidates = [
        CalibrationCandidate(
            candidate_id="global",
            mode=LaneScaleCalibrationMode.GLOBAL,
            shrinkage_strength=0.0,
            definition=CandidateDefinition(
                "global",
                scalar_config=_CALIBRATION_BASELINE_SCALAR_CONFIG,
                baseline_scalar_config=_CALIBRATION_BASELINE_SCALAR_CONFIG,
            ),
        )
    ]
    for shrinkage_strength in _CALIBRATION_SHRINKAGE_STRENGTHS:
        candidate_id = f"per_lane_{shrinkage_strength:g}"
        candidates.append(
            CalibrationCandidate(
                candidate_id=candidate_id,
                mode=LaneScaleCalibrationMode.SHRUNK_PER_LANE,
                shrinkage_strength=shrinkage_strength,
                definition=CandidateDefinition(
                    candidate_id,
                    scalar_config={
                        "mode": LaneScaleCalibrationMode.SHRUNK_PER_LANE.value,
                        "shrinkage_strength": shrinkage_strength,
                    },
                    baseline_scalar_config=_CALIBRATION_BASELINE_SCALAR_CONFIG,
                ),
            )
        )
    candidates.append(
        CalibrationCandidate(
            candidate_id="per_lane_affine",
            mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
            shrinkage_strength=0.0,
            definition=CandidateDefinition(
                "per_lane_affine",
                scalar_config={
                    "mode": LaneScaleCalibrationMode.PER_LANE_AFFINE.value,
                    "shrinkage_strength": 0.0,
                },
                baseline_scalar_config=_CALIBRATION_BASELINE_SCALAR_CONFIG,
            ),
        )
    )
    ordered = tuple(candidates)
    TrialSearchSpace(candidate.definition for candidate in ordered)
    return ordered


def _selection_scalar_config(config: UTFPRBaseTrialConfig) -> dict[str, object]:
    return {
        "contact_point_mode": config.contact_point_mode.value,
        "max_frame_gap": config.max_frame_gap,
        "method": config.method.value,
    }


def _read_config_file(path: Path, label: str) -> bytes:
    return _read_regular_file_bytes(path, label)


def _repo_path(repo_root: Path, value: str) -> Path:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Set01 tuning paths must be repository-relative")
    return repo_root / relative


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping")
    return value


def _require_fields(
    payload: Mapping[str, object],
    expected: set[str],
    label: str,
) -> None:
    if set(payload) != expected:
        raise ValueError(f"{label} fields differ from schema version 1")


def _text(payload: Mapping[str, object], field_name: str) -> str:
    value = payload.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _sha256_text(payload: Mapping[str, object], field_name: str) -> str:
    value = _text(payload, field_name)
    _require_sha256(value, field_name)
    return value


def _require_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256 digest")


def _sha256_bytes(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()
