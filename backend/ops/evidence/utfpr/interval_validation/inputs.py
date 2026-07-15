from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from domain.speed.evidence import GroundTruthAssociation, SpeedGroundTruthEvent
from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_truth_events_csv,
    sha256_file,
)
from ops.evidence.utfpr.interval_validation.preflight import IntervalValidationConfig
from ops.evidence.utfpr.metric_observation_cache.io import load_metric_observation_cache
from ops.evidence.utfpr.tuning_run.artifact_io import load_json_mapping

__all__ = [
    "HistoricalBaselineEvidence",
    "Set03ValidationInputs",
    "load_historical_baseline",
    "load_set03_inputs",
]


@dataclass(frozen=True)
class Set03ValidationInputs:
    truth_events: tuple[SpeedGroundTruthEvent, ...]
    associations: tuple[GroundTruthAssociation, ...]
    observations: tuple[MetricObservationV2, ...]
    input_hashes: dict[str, str]


@dataclass(frozen=True)
class HistoricalBaselineEvidence:
    metrics: dict[str, object]
    measurement_ids_hash: str
    artifact_hashes: dict[str, str]


def load_set03_inputs(config: IntervalValidationConfig) -> Set03ValidationInputs:
    set03 = config.set03
    paths = {
        "truth": _repository_path(
            config.repo_root,
            set03.get("truth_events_path"),
            "Set03 truth path",
        ),
        "associations": _repository_path(
            config.repo_root,
            set03.get("associations_path"),
            "Set03 associations path",
        ),
        "source_manifest": _repository_path(
            config.repo_root,
            set03.get("source_observation_manifest_path"),
            "Set03 source observation manifest path",
        ),
        "metric_cache": _repository_path(
            config.repo_root,
            set03.get("metric_cache_path"),
            "Set03 metric cache path",
        ),
    }
    expected_file_hashes = {
        "truth": _sha256(set03.get("truth_events_sha256"), "Set03 truth SHA256"),
        "associations": _sha256(
            set03.get("association_csv_sha256"),
            "Set03 association CSV SHA256",
        ),
        "source_manifest": _sha256(
            set03.get("source_observation_manifest_sha256"),
            "Set03 source observation manifest SHA256",
        ),
        "metric_manifest": _sha256(
            set03.get("metric_cache_manifest_sha256"),
            "Set03 metric cache manifest SHA256",
        ),
    }
    actual_paths = {
        "truth": paths["truth"],
        "associations": paths["associations"],
        "source_manifest": paths["source_manifest"],
        "metric_manifest": paths["metric_cache"] / "metric_cache_manifest.json",
    }
    for name, path in actual_paths.items():
        if sha256_file(path) != expected_file_hashes[name]:
            label = "truth" if name == "truth" else name.replace("_", " ")
            raise ValueError(f"Set03 {label} SHA256 mismatch")

    source_manifest = load_json_mapping(
        paths["source_manifest"].read_bytes(),
        "Set03 source observation manifest",
    )
    detector = _required_mapping(source_manifest.get("detector_config"), "detector config")
    tracker = _required_mapping(source_manifest.get("tracker_config"), "tracker config")
    upstream = config.fixed_upstream_observations
    if (
        detector.get("model_name") != upstream.get("detector_model")
        or detector.get("confidence_threshold") != upstream.get("detector_confidence_threshold")
        or detector.get("allowed_class_ids") != upstream.get("allowed_class_ids")
        or source_manifest.get("model_hash") != upstream.get("detector_model_hash")
        or tracker.get("type") != upstream.get("tracker")
        or tracker.get("frame_rate") != upstream.get("fps")
    ):
        raise ValueError("Set03 source detector/tracker manifest differs from frozen upstream")
    source_cache_hash = _sha256(
        source_manifest.get("observation_cache_hash"),
        "Set03 source observation cache hash",
    )
    metric_cache_hash = _sha256(
        set03.get("metric_cache_hash"),
        "Set03 metric cache hash",
    )
    metric_artifact = load_metric_observation_cache(
        paths["metric_cache"],
        expected_metric_cache_hash=metric_cache_hash,
    )
    metric_manifest = dict(metric_artifact.manifest)
    expected_metric_bindings = {
        "metric_cache_hash": metric_cache_hash,
        "metric_observation_projection_hash": _sha256(
            set03.get("metric_observation_projection_hash"),
            "Set03 metric observation projection hash",
        ),
        "source_observation_manifest_sha256": expected_file_hashes["source_manifest"],
        "source_observation_cache_hash": source_cache_hash,
        "observation_schema_version": 2,
        "speed_calibration_applied": False,
    }
    if any(metric_manifest.get(key) != value for key, value in expected_metric_bindings.items()):
        raise ValueError("Set03 metric cache bindings differ from the frozen protocol")
    expected_association_hash = _sha256(
        set03.get("association_artifact_hash"),
        "Set03 association artifact hash",
    )
    if association_artifact_hash(paths["associations"]) != expected_association_hash:
        raise ValueError("Set03 association artifact hash mismatch")
    association_manifest = load_ground_truth_association_manifest(paths["associations"])
    if association_manifest.get("observation_cache_hash") != source_cache_hash:
        raise ValueError("Set03 association and metric cache source hashes differ")
    return Set03ValidationInputs(
        truth_events=tuple(load_truth_events_csv(paths["truth"])),
        associations=tuple(load_ground_truth_associations_csv(paths["associations"])),
        observations=tuple(metric_artifact.observations),
        input_hashes={
            **expected_file_hashes,
            "source_observation_cache_hash": source_cache_hash,
            "association_artifact_hash": expected_association_hash,
            "metric_cache_hash": metric_cache_hash,
            "metric_observation_projection_hash": str(
                expected_metric_bindings["metric_observation_projection_hash"]
            ),
        },
    )


def load_historical_baseline(config: IntervalValidationConfig) -> HistoricalBaselineEvidence:
    declaration = config.historical_baseline
    baseline_dir = _repository_path(
        config.repo_root,
        declaration.get("path"),
        "historical baseline path",
    )
    paths = {
        "manifest": baseline_dir / "manifest.json",
        "metrics": baseline_dir / "metrics.json",
        "matches": baseline_dir / "match_results.jsonl",
        "structure": _repository_path(
            config.repo_root,
            config.set03.get("structure_anchor_path"),
            "historical structure anchor path",
        ),
    }
    expected_hashes = {
        "manifest": _sha256(
            declaration.get("manifest_sha256"),
            "historical baseline manifest SHA256",
        ),
        "metrics": _sha256(
            declaration.get("metrics_sha256"),
            "historical baseline metrics SHA256",
        ),
        "matches": _sha256(
            declaration.get("matches_sha256"),
            "historical baseline matches SHA256",
        ),
        "structure": _sha256(
            config.set03.get("structure_anchor_sha256"),
            "historical structure anchor SHA256",
        ),
    }
    for name, path in paths.items():
        if sha256_file(path) != expected_hashes[name]:
            raise ValueError(f"historical baseline {name} SHA256 mismatch")

    manifest = load_json_mapping(paths["manifest"].read_bytes(), "historical manifest")
    output_hashes = _required_mapping(
        manifest.get("output_file_hashes"),
        "historical output hashes",
    )
    for file_name, expected in {
        "metrics.json": expected_hashes["metrics"],
        "match_results.jsonl": expected_hashes["matches"],
        "structure_queue.json": expected_hashes["structure"],
    }.items():
        if output_hashes.get(file_name) != expected:
            raise ValueError(f"historical manifest {file_name} hash mismatch")

    metrics = load_json_mapping(paths["metrics"].read_bytes(), "historical metrics")
    structure = load_json_mapping(paths["structure"].read_bytes(), "historical structure")
    denominator = _positive_integer(
        declaration.get("denominator"),
        "historical baseline denominator",
    )
    expected_ids_hash = _sha256(
        declaration.get("measurement_ids_hash"),
        "historical baseline measurement IDs hash",
    )
    if metrics.get("common_cohort_count") != denominator:
        raise ValueError("historical baseline metrics denominator mismatch")
    if (
        structure.get("structure_eligible_count") != denominator
        or structure.get("measurement_ids_hash") != expected_ids_hash
    ):
        raise ValueError("historical baseline structure denominator or IDs mismatch")
    match_lines = paths["matches"].read_bytes().splitlines()
    if len(match_lines) != denominator or any(not line.strip() for line in match_lines):
        raise ValueError("historical baseline matches denominator mismatch")
    measurement_ids = [
        _text(
            load_json_mapping(line, f"historical match line {index}").get("measurement_id"),
            "historical match measurement_id",
        )
        for index, line in enumerate(match_lines, start=1)
    ]
    if len(set(measurement_ids)) != denominator:
        raise ValueError("historical baseline match measurement IDs must be unique")
    if canonical_hash(sorted(measurement_ids)) != expected_ids_hash:
        raise ValueError("historical baseline match measurement IDs hash mismatch")
    return HistoricalBaselineEvidence(
        metrics=metrics,
        measurement_ids_hash=expected_ids_hash,
        artifact_hashes={f"{name}_sha256": digest for name, digest in expected_hashes.items()},
    )


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value.strip()


def _positive_integer(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _required_mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping")
    return value


def _repository_path(root: Path, value: object, label: str) -> Path:
    relative = Path(_text(value, label))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be repository-relative")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"{label} must stay inside the repository")
    return resolved


def _sha256(value: object, label: str) -> str:
    result = _text(value, label)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return result
