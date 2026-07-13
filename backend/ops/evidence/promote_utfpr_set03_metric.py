from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from ops.evidence.core import (
    association_artifact_hash,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_observation_cache,
    load_observation_cache_manifest,
    sha256_file,
    write_ground_truth_associations_csv,
    write_observation_cache,
)
from ops.evidence.publish import rename_directory_noreplace

_CANDIDATE_SOURCE = "utfpr_official_ipm_60px_per_m_lane_speed_candidate_v2"
_PROMOTION_SOURCE = "utfpr_official_ipm_60px_per_m_lane_speed_admitted_v1"
_OFFICIAL_REFERENCE = {
    "repository": "https://github.com/dluvizon/vehicle-dsm",
    "commit": "7f1ac866d06c6b51dc55c16546d25f0e00c7b037",
    "path": "gst-plugin/src/speed/speed.cpp",
    "function": "metric_calc_velocity_ipm",
    "source_lines": "14-20,136-150",
}
_TOP_FIELDS = {
    "schema_version",
    "contract_id",
    "dataset_id",
    "set_id",
    "candidate",
    "validation",
    "admission_thresholds",
    "parameter_tuning_performed",
    "promotion",
}
_CANDIDATE_FIELDS = {
    "observation_cache_hash",
    "cache_manifest_sha256",
    "candidate_schema_version",
    "candidate_parameters_sha256",
    "calibration_config_hash",
    "calibration_source",
    "lane_speed_corrections",
    "speed_correction_application",
    "official_speed_reference",
    "video_hash",
    "truth_hash",
    "lanes_sha256",
    "matrix_sha256",
    "asset_manifest_sha256",
    "uncovered_truth_window_count",
    "uncovered_truth_window_ids_hash",
}
_VALIDATION_FIELDS = {
    "bundle_manifest_sha256",
    "truth_events_sha256",
    "association_artifact_hash",
    "observation_cache_hash",
    "audit_sample_sha256",
    "audit_sample_count",
    "audit_sample_target",
    "audit_sample_seed",
    "eligible_truth_count",
    "association_status_counts",
    "forced_window_exclusion_count",
    "forced_window_exclusion_reason",
}
_THRESHOLD_FIELDS = {
    "min_anchor_coverage",
    "ambiguity_coverage_margin",
    "require_full_video_coverage",
    "max_uncovered_truth_window_count",
    "expected_eligible_truth_count",
    "audit_sample_target",
}
_PROMOTION_FIELDS = {
    "calibration_mode",
    "calibration_source",
    "calibration_trusted",
    "metric_speed_admitted",
    "metric_units",
    "admitted_calibration_quality",
}


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class MetricAdmissionContract:
    source_path: Path
    source_hash: str
    contract_id: str
    candidate: dict[str, object]
    validation: dict[str, object]
    admission_thresholds: dict[str, object]
    promotion: dict[str, object]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Promote UTFPR Set03 metric evidence")
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--candidate-cache", type=Path, required=True)
    parser.add_argument("--validation-bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        promote_utfpr_set03_metric(
            args.contract,
            candidate_cache=args.candidate_cache,
            validation_bundle=args.validation_bundle,
            output_dir=args.output_dir,
        )
    )
    return 0


def load_metric_admission_contract(path: Path) -> MetricAdmissionContract:
    _require_regular_file(path, "metric admission contract")
    source = path.read_bytes()
    try:
        payload = yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader)
    except (UnicodeError, yaml.YAMLError) as exc:
        raise ValueError("invalid metric admission contract YAML") from exc
    if not isinstance(payload, dict) or any(not isinstance(key, str) for key in payload):
        raise ValueError("metric admission contract must be an object")
    _require_exact_fields(payload, _TOP_FIELDS, "metric admission contract")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("metric admission contract schema_version must be integer 1")
    contract_id = _nonempty(payload["contract_id"], "contract_id")
    if payload["dataset_id"] != "utfpr" or payload["set_id"] != "Set03":
        raise ValueError("metric admission contract must target UTFPR Set03")
    if payload["parameter_tuning_performed"] is not False:
        raise ValueError("parameter_tuning_performed must be false")

    candidate = _mapping(payload["candidate"], "candidate")
    validation = _mapping(payload["validation"], "validation")
    thresholds_raw = _mapping(payload["admission_thresholds"], "admission_thresholds")
    promotion = _mapping(payload["promotion"], "promotion")
    _require_exact_fields(candidate, _CANDIDATE_FIELDS, "candidate")
    _require_exact_fields(validation, _VALIDATION_FIELDS, "validation")
    _require_exact_fields(thresholds_raw, _THRESHOLD_FIELDS, "admission_thresholds")
    _require_exact_fields(promotion, _PROMOTION_FIELDS, "promotion")

    for field_name in (
        "observation_cache_hash",
        "cache_manifest_sha256",
        "candidate_parameters_sha256",
        "calibration_config_hash",
        "video_hash",
        "truth_hash",
        "lanes_sha256",
        "matrix_sha256",
        "asset_manifest_sha256",
        "uncovered_truth_window_ids_hash",
    ):
        _require_sha256(candidate[field_name], f"candidate {field_name}")
    for field_name in (
        "bundle_manifest_sha256",
        "truth_events_sha256",
        "association_artifact_hash",
        "observation_cache_hash",
        "audit_sample_sha256",
    ):
        _require_sha256(validation[field_name], f"validation {field_name}")
    if (
        type(candidate["candidate_schema_version"]) is not int
        or candidate["candidate_schema_version"] != 2
    ):
        raise ValueError("candidate candidate_schema_version must be integer 2")
    if candidate["calibration_source"] != _CANDIDATE_SOURCE:
        raise ValueError("candidate calibration_source differs from v2 contract")
    if candidate["lane_speed_corrections"] != {"1": 0.972, "2": 0.933, "3": 0.901}:
        raise ValueError("candidate lane_speed_corrections differ from v2 contract")
    if candidate["speed_correction_application"] != "isotropic_world_scale":
        raise ValueError("candidate speed_correction_application differs from v2 contract")
    if candidate["official_speed_reference"] != _OFFICIAL_REFERENCE:
        raise ValueError("candidate official_speed_reference differs from v2 contract")
    _nonnegative_int(
        candidate["uncovered_truth_window_count"],
        "candidate uncovered_truth_window_count",
    )

    _nonnegative_int(validation["eligible_truth_count"], "validation eligible_truth_count")
    _nonnegative_int(validation["audit_sample_count"], "validation audit_sample_count")
    _positive_int(validation["audit_sample_target"], "validation audit_sample_target")
    _nonnegative_int(validation["audit_sample_seed"], "validation audit_sample_seed")
    _nonnegative_int(
        validation["forced_window_exclusion_count"],
        "validation forced_window_exclusion_count",
    )
    _nonempty(
        validation["forced_window_exclusion_reason"],
        "validation forced_window_exclusion_reason",
    )
    _status_counts(validation["association_status_counts"])
    thresholds = _admission_thresholds(thresholds_raw)
    admitted_calibration_quality = promotion["admitted_calibration_quality"]
    if (
        isinstance(admitted_calibration_quality, bool)
        or not isinstance(admitted_calibration_quality, (int, float))
        or float(admitted_calibration_quality) != 1.0
    ):
        raise ValueError("admitted_calibration_quality must be 1.0")
    expected_promotion = {
        "calibration_mode": "metric_homography",
        "calibration_source": _PROMOTION_SOURCE,
        "calibration_trusted": True,
        "metric_speed_admitted": True,
        "metric_units": "meters",
        "admitted_calibration_quality": 1.0,
    }
    if promotion != expected_promotion:
        raise ValueError("promotion fields differ from admission contract")
    return MetricAdmissionContract(
        source_path=path,
        source_hash=hashlib.sha256(source).hexdigest(),
        contract_id=contract_id,
        candidate=dict(candidate),
        validation=dict(validation),
        admission_thresholds=thresholds,
        promotion=dict(promotion),
    )


def promote_utfpr_set03_metric(
    contract_path: Path,
    *,
    candidate_cache: Path,
    validation_bundle: Path,
    output_dir: Path,
) -> str:
    _require_source_directory(candidate_cache, "candidate cache")
    _require_source_directory(validation_bundle, "validation bundle")
    _require_output_path(candidate_cache, validation_bundle, output_dir)
    contract = load_metric_admission_contract(contract_path)
    candidate_manifest_path = candidate_cache / "cache_manifest.json"
    candidate_manifest_sha = sha256_file(candidate_manifest_path)
    candidate_manifest = load_observation_cache_manifest(candidate_cache)
    observations, candidate_hash = load_observation_cache(candidate_cache)
    _validate_candidate(contract, candidate_manifest, candidate_manifest_sha, candidate_hash)

    validation_manifest_path = validation_bundle / "validation_bundle_manifest.json"
    validation_manifest, validation_manifest_sha = _load_json_object(
        validation_manifest_path,
        "validation bundle manifest",
    )
    evidence = _validate_validation(
        contract,
        validation_bundle,
        validation_manifest,
        validation_manifest_sha,
        candidate_hash=candidate_hash,
        candidate_manifest_sha=candidate_manifest_sha,
        candidate_manifest=candidate_manifest,
    )
    _validate_thresholds(contract, candidate_manifest, validation_manifest)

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
        cache_metadata = {
            key: value
            for key, value in candidate_manifest.items()
            if key not in {"count", "observation_cache_hash"}
        }
        cache_metadata.update(
            {
                "candidate_only": False,
                "calibration_mode": contract.promotion["calibration_mode"],
                "calibration_source": contract.promotion["calibration_source"],
                "calibration_trusted": True,
                "metric_speed_admitted": True,
                "metric_units": contract.promotion["metric_units"],
                "formal_runner_admitted": True,
                "parameter_tuning_performed": False,
                "admitted_calibration_quality": contract.promotion[
                    "admitted_calibration_quality"
                ],
                "metric_admission_contract_hash": contract.source_hash,
                "source_candidate_observation_cache_hash": candidate_hash,
                "source_candidate_cache_manifest_sha256": candidate_manifest_sha,
                "source_validation_bundle_manifest_sha256": validation_manifest_sha,
            }
        )
        promoted_observations = [
            {
                **row,
                "calibration_quality": contract.promotion[
                    "admitted_calibration_quality"
                ],
            }
            for row in observations
        ]
        promoted_cache_hash = write_observation_cache(
            temporary / "observation_cache",
            promoted_observations,
            cache_metadata,
        )
        truth_output = temporary / "truth_events.csv"
        shutil.copy2(evidence["truth_path"], truth_output)
        association_output = temporary / "associations.csv"
        write_ground_truth_associations_csv(
            association_output,
            load_ground_truth_associations_csv(evidence["association_path"]),
            observation_cache_hash=promoted_cache_hash,
        )
        audit_output = temporary / "audit" / "association_sample.csv"
        audit_output.parent.mkdir()
        shutil.copy2(evidence["audit_path"], audit_output)
        bundle_manifest = {
            "schema_version": 1,
            "dataset_id": "utfpr",
            "set_id": "Set03",
            "split": "validation",
            "clip": validation_manifest["clip"],
            "camera_id": validation_manifest["camera_id"],
            "configuration_hash": validation_manifest["configuration_hash"],
            "model_hash": validation_manifest["model_hash"],
            "video_hash": validation_manifest["video_hash"],
            "truth_hash": validation_manifest["truth_hash"],
            "observation_cache_path": "observation_cache",
            "observation_cache_hash": promoted_cache_hash,
            "truth_events_path": truth_output.name,
            "truth_events_sha256": sha256_file(truth_output),
            "eligible_truth_count": validation_manifest["eligible_truth_count"],
            "association_path": association_output.name,
            "association_artifact_hash": association_artifact_hash(association_output),
            "association_status_counts": validation_manifest["association_status_counts"],
            "audit_sample_path": "audit/association_sample.csv",
            "audit_sample_sha256": sha256_file(audit_output),
            "audit_sample_count": validation_manifest["audit_sample_count"],
            "audit_sample_target": validation_manifest["audit_sample_target"],
            "audit_sample_seed": validation_manifest["audit_sample_seed"],
            "pilot_only": False,
            "calibration_source": contract.promotion["calibration_source"],
            "calibration_mode": contract.promotion["calibration_mode"],
            "metric_speed_admitted": True,
            "metric_units": contract.promotion["metric_units"],
            "metric_admission_contract_hash": contract.source_hash,
        }
        bundle_manifest_path = temporary / "bundle_manifest.json"
        bundle_manifest_path.write_text(
            json.dumps(bundle_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _recheck_sources(
            contract,
            candidate_cache,
            candidate_manifest_sha,
            candidate_hash,
            validation_manifest_path,
            validation_manifest_sha,
            evidence,
        )
        try:
            rename_directory_noreplace(temporary, output_dir)
        except FileExistsError as exc:
            raise ValueError(f"output already exists: {output_dir}") from exc
        published = True
        return sha256_file(output_dir / "bundle_manifest.json")
    finally:
        if not published:
            shutil.rmtree(temporary, ignore_errors=True)


def _validate_candidate(
    contract: MetricAdmissionContract,
    manifest: Mapping[str, object],
    manifest_sha: str,
    cache_hash: str,
) -> None:
    expected = {
        "observation_cache_hash": cache_hash,
        "cache_manifest_sha256": manifest_sha,
        "candidate_schema_version": manifest.get("candidate_schema_version"),
        "candidate_parameters_sha256": manifest.get("candidate_parameters_sha256"),
        "calibration_config_hash": manifest.get("calibration_config_hash"),
        "calibration_source": manifest.get("calibration_source"),
        "lane_speed_corrections": manifest.get("lane_speed_corrections"),
        "speed_correction_application": manifest.get("speed_correction_application"),
        "official_speed_reference": manifest.get("official_speed_reference"),
        "video_hash": manifest.get("video_hash"),
        "truth_hash": manifest.get("truth_hash"),
        "lanes_sha256": manifest.get("lanes_sha256"),
        "matrix_sha256": manifest.get("matrix_sha256"),
        "asset_manifest_sha256": manifest.get("asset_manifest_sha256"),
        "uncovered_truth_window_count": manifest.get("uncovered_truth_window_count"),
        "uncovered_truth_window_ids_hash": manifest.get("uncovered_truth_window_ids_hash"),
    }
    for field_name, actual in expected.items():
        if contract.candidate[field_name] != actual:
            raise ValueError(f"candidate {field_name} differs from admission contract")
    required = {
        "dataset_id": "utfpr",
        "set_id": "Set03",
        "split": "validation",
        "candidate_only": True,
        "calibration_trusted": False,
        "metric_speed_admitted": False,
        "full_video_coverage": True,
    }
    for field_name, value in required.items():
        if manifest.get(field_name) != value:
            raise ValueError(f"candidate {field_name} differs from admission contract")


def _validate_validation(
    contract: MetricAdmissionContract,
    bundle: Path,
    manifest: Mapping[str, object],
    manifest_sha: str,
    *,
    candidate_hash: str,
    candidate_manifest_sha: str,
    candidate_manifest: Mapping[str, object],
) -> dict[str, Path]:
    expected = {
        "bundle_manifest_sha256": manifest_sha,
        "truth_events_sha256": manifest.get("truth_events_sha256"),
        "association_artifact_hash": manifest.get("association_artifact_hash"),
        "observation_cache_hash": manifest.get("observation_cache_hash"),
        "audit_sample_sha256": manifest.get("audit_sample_sha256"),
        "audit_sample_count": manifest.get("audit_sample_count"),
        "audit_sample_target": manifest.get("audit_sample_target"),
        "audit_sample_seed": manifest.get("audit_sample_seed"),
        "eligible_truth_count": manifest.get("eligible_truth_count"),
        "association_status_counts": manifest.get("association_status_counts"),
        "forced_window_exclusion_count": manifest.get("forced_window_exclusion_count"),
        "forced_window_exclusion_reason": manifest.get("forced_window_exclusion_reason"),
    }
    for field_name, actual in expected.items():
        if contract.validation[field_name] != actual:
            raise ValueError(f"validation {field_name} differs from admission contract")
    required = {
        "dataset_id": "utfpr",
        "set_id": "Set03",
        "split": "validation",
        "candidate_only": True,
        "calibration_source": _CANDIDATE_SOURCE,
        "calibration_trusted": False,
        "metric_speed_admitted": False,
        "formal_runner_admitted": False,
        "source_cache_manifest_sha256": candidate_manifest_sha,
        "observation_cache_hash": candidate_hash,
        "configuration_hash": candidate_manifest.get("utfpr_config_sha256"),
        "model_hash": candidate_manifest.get("model_hash"),
        "video_hash": candidate_manifest.get("video_hash"),
        "truth_hash": candidate_manifest.get("truth_hash"),
    }
    for field_name, value in required.items():
        if manifest.get(field_name) != value:
            raise ValueError(f"validation {field_name} differs from candidate evidence")
    copied_cache = _bundle_path(
        bundle,
        manifest.get("observation_cache_path"),
        directory=True,
    )
    _, copied_hash = load_observation_cache(copied_cache)
    if copied_hash != candidate_hash:
        raise ValueError("validation observation cache differs from candidate")
    if sha256_file(copied_cache / "cache_manifest.json") != candidate_manifest_sha:
        raise ValueError("validation cache manifest differs from candidate")
    truth_path = _bundle_path(bundle, manifest.get("truth_events_path"))
    if sha256_file(truth_path) != manifest.get("truth_events_sha256"):
        raise ValueError("validation truth_events_sha256 differs from artifact")
    association_path = _bundle_path(bundle, manifest.get("association_path"))
    if association_artifact_hash(association_path) != manifest.get("association_artifact_hash"):
        raise ValueError("validation association_artifact_hash differs from artifact")
    association_manifest = load_ground_truth_association_manifest(association_path)
    if association_manifest.get("observation_cache_hash") != candidate_hash:
        raise ValueError("validation association cache hash differs from candidate")
    audit_path = _bundle_path(bundle, manifest.get("audit_sample_path"))
    if sha256_file(audit_path) != manifest.get("audit_sample_sha256"):
        raise ValueError("validation audit_sample_sha256 differs from artifact")
    if (
        manifest.get("uncovered_truth_window_ids_hash")
        != contract.candidate["uncovered_truth_window_ids_hash"]
    ):
        raise ValueError("validation uncovered window hash differs from candidate")
    if (
        manifest.get("forced_window_exclusion_count")
        != contract.candidate["uncovered_truth_window_count"]
    ):
        raise ValueError("validation forced exclusion count differs from candidate")
    return {
        "truth_path": truth_path,
        "association_path": association_path,
        "audit_path": audit_path,
    }


def _validate_thresholds(
    contract: MetricAdmissionContract,
    candidate: Mapping[str, object],
    validation: Mapping[str, object],
) -> None:
    thresholds = contract.admission_thresholds
    expected_policy = {
        "min_anchor_coverage": thresholds["min_anchor_coverage"],
        "ambiguity_coverage_margin": thresholds["ambiguity_coverage_margin"],
    }
    if validation.get("association_policy") != expected_policy:
        raise ValueError("admission threshold failed: association_policy")
    uncovered_count = _nonnegative_int(
        candidate.get("uncovered_truth_window_count"),
        "candidate uncovered_truth_window_count",
    )
    max_uncovered_count = _nonnegative_int(
        thresholds["max_uncovered_truth_window_count"],
        "max_uncovered_truth_window_count",
    )
    checks = {
        "require_full_video_coverage": candidate.get("full_video_coverage") is True,
        "max_uncovered_truth_window_count": uncovered_count <= max_uncovered_count,
        "expected_eligible_truth_count": validation.get("eligible_truth_count")
        == thresholds["expected_eligible_truth_count"],
        "audit_sample_target": validation.get("audit_sample_target")
        == thresholds["audit_sample_target"]
        and validation.get("audit_sample_count") == thresholds["audit_sample_target"],
    }
    if thresholds["require_full_video_coverage"] is not True:
        raise ValueError("require_full_video_coverage must be true")
    for field_name, accepted in checks.items():
        if not accepted:
            raise ValueError(f"admission threshold failed: {field_name}")


def _recheck_sources(
    contract: MetricAdmissionContract,
    candidate_cache: Path,
    candidate_manifest_sha: str,
    candidate_hash: str,
    validation_manifest_path: Path,
    validation_manifest_sha: str,
    evidence: Mapping[str, Path],
) -> None:
    if sha256_file(contract.source_path) != contract.source_hash:
        raise ValueError("metric admission contract changed during promotion")
    if sha256_file(candidate_cache / "cache_manifest.json") != candidate_manifest_sha:
        raise ValueError("candidate cache manifest changed during promotion")
    _, actual_candidate_hash = load_observation_cache(candidate_cache)
    if actual_candidate_hash != candidate_hash:
        raise ValueError("candidate observations changed during promotion")
    if sha256_file(validation_manifest_path) != validation_manifest_sha:
        raise ValueError("validation bundle manifest changed during promotion")
    if sha256_file(evidence["truth_path"]) != contract.validation["truth_events_sha256"]:
        raise ValueError("validation truth changed during promotion")
    if (
        association_artifact_hash(evidence["association_path"])
        != contract.validation["association_artifact_hash"]
    ):
        raise ValueError("validation association changed during promotion")
    if sha256_file(evidence["audit_path"]) != contract.validation["audit_sample_sha256"]:
        raise ValueError("validation audit sample changed during promotion")


def _require_output_path(candidate: Path, validation: Path, output: Path) -> None:
    output_absolute = Path(os.path.abspath(output))
    for source in (candidate.resolve(strict=True), validation.resolve(strict=True)):
        if output_absolute == source or output_absolute.is_relative_to(source):
            raise ValueError("output must not alias a source directory")
    _reject_symlink_components(output_absolute.parent, "output parent", require_exists=False)
    if output.exists() or output.is_symlink():
        raise ValueError(f"output already exists: {output}")


def _require_source_directory(path: Path, label: str) -> None:
    _reject_symlink_components(Path(os.path.abspath(path)), label, require_exists=True)
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"{label} must be a regular directory")


def _require_regular_file(path: Path, label: str) -> None:
    _reject_symlink_components(Path(os.path.abspath(path)), label, require_exists=True)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file")


def _bundle_path(bundle: Path, value: object, *, directory: bool = False) -> Path:
    relative = _nonempty(value, "bundle path")
    relative_path = PurePosixPath(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("bundle path must stay inside validation bundle")
    path = bundle.joinpath(*relative_path.parts)
    current = bundle
    for component in relative_path.parts:
        current /= component
        if current.is_symlink():
            raise ValueError("bundle path must not contain a symbolic link")
    try:
        path.resolve(strict=True).relative_to(bundle.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise ValueError("bundle path must stay inside validation bundle") from exc
    if directory:
        if not path.is_dir():
            raise ValueError("validation artifact must be a directory")
    else:
        _require_regular_file(path, "validation artifact")
    return path


def _load_json_object(path: Path, label: str) -> tuple[dict[str, object], str]:
    _require_regular_file(path, label)
    source = path.read_bytes()

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        payload = json.loads(source, object_pairs_hook=unique)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"invalid {label}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be an object")
    return payload, hashlib.sha256(source).hexdigest()


def _require_exact_fields(
    payload: Mapping[str, object],
    expected: set[str],
    label: str,
) -> None:
    missing = sorted(expected - payload.keys())
    unexpected = sorted(payload.keys() - expected)
    if missing:
        raise ValueError(f"{label} missing fields: {', '.join(missing)}")
    if unexpected:
        raise ValueError(f"{label} unexpected fields: {', '.join(unexpected)}")


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object")
    return value


def _status_counts(value: object) -> dict[str, int]:
    mapping = _mapping(value, "association_status_counts")
    expected = {"associated", "unmatched", "ambiguous"}
    if set(mapping) != expected:
        raise ValueError("association_status_counts fields differ from contract")
    return {
        key: _nonnegative_int(count, f"association_status_counts {key}")
        for key, count in mapping.items()
    }


def _admission_thresholds(value: Mapping[str, object]) -> dict[str, object]:
    min_anchor_coverage = _unit_interval(
        value["min_anchor_coverage"],
        "min_anchor_coverage",
    )
    ambiguity_coverage_margin = _unit_interval(
        value["ambiguity_coverage_margin"],
        "ambiguity_coverage_margin",
    )
    if value["require_full_video_coverage"] is not True:
        raise ValueError("require_full_video_coverage must be true")
    return {
        "min_anchor_coverage": min_anchor_coverage,
        "ambiguity_coverage_margin": ambiguity_coverage_margin,
        "require_full_video_coverage": True,
        "max_uncovered_truth_window_count": _nonnegative_int(
            value["max_uncovered_truth_window_count"],
            "max_uncovered_truth_window_count",
        ),
        "expected_eligible_truth_count": _positive_int(
            value["expected_eligible_truth_count"],
            "expected_eligible_truth_count",
        ),
        "audit_sample_target": _positive_int(
            value["audit_sample_target"],
            "audit_sample_target",
        ),
    }


def _reject_symlink_components(path: Path, label: str, *, require_exists: bool) -> None:
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        try:
            os.lstat(current)
        except FileNotFoundError:
            if require_exists:
                raise ValueError(f"{label} path is missing") from None
            continue
        if os.path.islink(current):
            raise ValueError(f"{label} path must not contain a symbolic link")
        if current != path and not os.path.isdir(current):
            raise ValueError(f"{label} parent path is invalid")


def _unit_interval(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{label} must be within [0, 1]")
    return float(value)


def _positive_int(value: object, label: str) -> int:
    result = _nonnegative_int(value, label)
    if result == 0:
        raise ValueError(f"{label} must be positive")
    return result


def _nonnegative_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _nonempty(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _require_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256 digest")


if __name__ == "__main__":
    raise SystemExit(main())
