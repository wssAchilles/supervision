from __future__ import annotations

import math
import platform
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml
from domain.speed.evidence import SpeedGroundTruthEvent
from domain.speed.lane_scale_calibration import (
    LaneScaleCalibrationMode,
    LaneScaleCalibrationSample,
    LaneSpeedCalibration,
    fit_lane_speed_calibration,
)

from ops.evidence.core import (
    canonical_hash,
    load_truth_events_csv,
    repository_provenance,
    sha256_file,
)
from ops.evidence.utfpr.tuning_run.artifact_io import load_json_mapping

_FROZEN_CONFIG_SHA256 = "ca7ed584468299cec45bab451119a3fa5a04ac5f2395168d3e25fd63f8769256"
_FROZEN_SECTION_HASHES = {
    "estimator": (
        "5f5ac36610e89f319b4de116c5003ca1d80eafcfea810196d97c6d081c231a19",
        "estimator",
    ),
    "set01": (
        "786de645822df0ff6faf94ce96ad1519ab5cb6df042d401bcd10aaeeeae2f689",
        "Set01",
    ),
    "set03": (
        "6c6685c65a7cff71d1087a3f6f135fecafd32efa835cc73568b3072c48e76b9d",
        "Set03",
    ),
    "historical_baseline": (
        "0317da673c99b61661a79ab45ff85830093a18fe04bd3127146f9709a3e407a7",
        "historical baseline",
    ),
    "stratification": (
        "430da1f44940daf468a255666fccbec0d838b509499bb87eb855db1fa9f5f4a1",
        "stratification",
    ),
    "interval_calibration": (
        "9c5fcce8359e131f589d64c7ece1176e5f594d7f0ebcb6e64c7c395dd7881a30",
        "interval calibration",
    ),
    "decision": (
        "8ffb628db3d3d58df6a7b09ce2d9e9481122a3ed6d6634eb524fe4938bdadaa8",
        "advancement",
    ),
    "output": (
        "1e210e7392ebfad44994c92e7937923262a3f9c77d8c7802fc46f4b7dc922f6b",
        "output",
    ),
}


@dataclass(frozen=True)
class IntervalValidationConfig:
    config_path: Path
    config_sha256: str
    repo_root: Path
    run_id: str
    candidate_id: str
    estimator: dict[str, object]
    fixed_upstream_observations: dict[str, object]
    set01: dict[str, object]
    set03: dict[str, object]
    historical_baseline: dict[str, object]
    stratification: dict[str, object]
    interval_calibration: dict[str, object]
    output_path: Path
    attempt_marker_path: Path


@dataclass(frozen=True)
class Set01CalibrationEvidence:
    calibration: LaneSpeedCalibration
    measurement_ids_hash: str
    raw_payload_hash: str
    calibration_input_hash: str
    calibration_artifact_hash: str


@dataclass(frozen=True)
class Set01PreflightResult:
    nomination: str
    calibration: Set01CalibrationEvidence
    lane_affines: dict[str, tuple[float, float]]
    git_commit: str
    provenance: dict[str, object]
    set01_asset_hashes: dict[str, str]
    set01_asset_paths: dict[str, Path]


def load_interval_validation_config(
    config_path: Path,
    repo_root: Path,
) -> IntervalValidationConfig:
    config_hash = sha256_file(config_path)
    if config_hash != _FROZEN_CONFIG_SHA256:
        raise ValueError("interval validation YAML differs from its frozen SHA256")
    try:
        payload = yaml.load(config_path.read_bytes(), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError("invalid interval validation YAML") from exc
    _validate_yaml_value(payload)
    config = dict(_mapping(payload, "interval validation config"))
    _exact_fields(
        config,
        {
            "protocol_version",
            "dataset_id",
            "set_id",
            "run_id",
            "scientific_disclosure",
            "estimator",
            "fixed_upstream_observations",
            "set01",
            "set03",
            "historical_baseline",
            "stratification",
            "interval_calibration",
            "decision",
            "output",
        },
        "config",
    )
    disclosure = dict(_mapping(config.get("scientific_disclosure"), "scientific disclosure"))
    if disclosure != {
        "post_hoc": True,
        "historical_set03_baseline_exists": True,
        "selection_split": "Set01",
        "exploratory_candidates": ["interval_ols", "interval_huber"],
        "ranking": ["mae_kmh", "rmse_kmh", "candidate_id"],
        "candidate": "interval_ols",
    }:
        raise ValueError("exploratory candidates or post-hoc nomination protocol drift")
    estimator = dict(_mapping(config.get("estimator"), "estimator"))
    upstream = dict(_mapping(config.get("fixed_upstream_observations"), "upstream"))
    if upstream != {
        "detector_model": "yolo11n.pt",
        "detector_model_hash": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
        "detector_confidence_threshold": 0.25,
        "allowed_class_ids": [2, 3, 5, 7],
        "tracker": "ByteTrack",
        "fps": 30.15,
    }:
        raise ValueError("fixed upstream detector/tracker protocol drift")
    set01 = dict(_mapping(config.get("set01"), "Set01"))
    _validate_calibration_config(_mapping(set01.get("calibration"), "Set01 calibration"))
    set03 = dict(_mapping(config.get("set03"), "Set03"))
    baseline = dict(_mapping(config.get("historical_baseline"), "historical baseline"))
    stratification = dict(_mapping(config.get("stratification"), "stratification"))
    interval_calibration = dict(
        _mapping(config.get("interval_calibration"), "interval calibration")
    )
    decision = dict(_mapping(config.get("decision"), "advancement"))
    root = repo_root.resolve()
    output = dict(_mapping(config.get("output"), "output"))
    output_path = _repo_path(root, output.get("path"), "output path")
    marker_path = _repo_path(root, output.get("attempt_marker_path"), "attempt marker path")
    if marker_path != output_path.with_name(output_path.name + ".attempt.json"):
        raise ValueError("attempt marker must be the fixed adjacent .attempt.json")
    sections = {
        "estimator": estimator,
        "set01": set01,
        "set03": set03,
        "historical_baseline": baseline,
        "stratification": stratification,
        "interval_calibration": interval_calibration,
        "decision": decision,
        "output": output,
    }
    for name, section in sections.items():
        expected_hash, label = _FROZEN_SECTION_HASHES[name]
        if canonical_hash(section) != expected_hash:
            raise ValueError(f"{label} differs from the frozen protocol")
    return IntervalValidationConfig(
        config_path=config_path.resolve(),
        config_sha256=config_hash,
        repo_root=root,
        run_id=_text(config.get("run_id"), "run_id"),
        candidate_id=str(disclosure["candidate"]),
        estimator=estimator,
        fixed_upstream_observations=upstream,
        set01=set01,
        set03=set03,
        historical_baseline=baseline,
        stratification=stratification,
        interval_calibration=interval_calibration,
        output_path=output_path,
        attempt_marker_path=marker_path,
    )


def run_set01_preflight(config: IntervalValidationConfig) -> Set01PreflightResult:
    if platform.python_version_tuple()[:2] != ("3", "11"):
        raise RuntimeError("controlled Set03 validation requires Python 3.11")
    python_version = platform.python_version()
    if (
        config.config_sha256 != _FROZEN_CONFIG_SHA256
        or sha256_file(config.config_path) != _FROZEN_CONFIG_SHA256
    ):
        raise ValueError("interval validation config differs from the frozen SHA256")
    set01 = config.set01
    development_dir = _repo_path(
        config.repo_root,
        set01.get("development_dir"),
        "Set01 development directory",
    )
    paths = {
        "development manifest": development_dir / "manifest.json",
        "predictions": development_dir / "predictions.jsonl",
        "candidate metrics": development_dir / "candidate_metrics.json",
        "truth events": _repo_path(
            config.repo_root,
            set01.get("truth_events_path"),
            "Set01 truth events",
        ),
    }
    expected_hashes = {
        "development manifest": _sha256(
            set01.get("development_manifest_sha256"),
            "Set01 development_manifest_sha256",
        ),
        "predictions": _sha256(set01.get("predictions_sha256"), "Set01 predictions_sha256"),
        "candidate metrics": _sha256(
            set01.get("candidate_metrics_sha256"),
            "Set01 candidate_metrics_sha256",
        ),
        "truth events": _sha256(
            set01.get("truth_events_sha256"),
            "Set01 truth_events_sha256",
        ),
    }
    for label, path in paths.items():
        if sha256_file(path) != expected_hashes[label]:
            raise ValueError(f"Set01 {label} SHA256 mismatch")
    asset_names = {
        "development manifest": "development_manifest_sha256",
        "predictions": "predictions_sha256",
        "candidate metrics": "candidate_metrics_sha256",
        "truth events": "truth_events_sha256",
    }
    set01_asset_paths = {asset_names[label]: path for label, path in paths.items()}
    set01_asset_hashes = {asset_names[label]: expected_hashes[label] for label in paths}
    load_json_mapping(paths["development manifest"].read_bytes(), "Set01 manifest")
    prediction_lines = paths["predictions"].read_bytes().splitlines()
    if not prediction_lines or any(not line.strip() for line in prediction_lines):
        raise ValueError("Set01 predictions JSONL must contain non-empty rows")
    predictions = tuple(
        load_json_mapping(line, f"Set01 prediction line {index}")
        for index, line in enumerate(prediction_lines, start=1)
    )
    candidate_metrics = load_json_mapping(
        paths["candidate metrics"].read_bytes(),
        "Set01 candidate metrics",
    )
    nomination = nominate_set01_candidate(candidate_metrics)
    if nomination != config.candidate_id:
        raise ValueError("Set01 pooled OOF nomination differs from the frozen candidate")
    calibration = recompute_set01_calibration(
        predictions,
        load_truth_events_csv(paths["truth events"]),
    )
    expected_evidence = {
        "measurement_ids_hash": calibration.measurement_ids_hash,
        "raw_payload_hash": calibration.raw_payload_hash,
        "calibration_input_hash": calibration.calibration_input_hash,
        "calibration_artifact_hash": calibration.calibration_artifact_hash,
    }
    for field, actual in expected_evidence.items():
        if actual != _sha256(set01.get(field), f"Set01 {field}"):
            raise ValueError(f"Set01 {field} mismatch")
    declaration = _mapping(set01.get("calibration"), "Set01 calibration")
    if (
        declaration.get("mode") != LaneScaleCalibrationMode.PER_LANE_AFFINE.value
        or declaration.get("shrinkage_strength") != 0.0
        or declaration.get("fallback_allowed") is not False
    ):
        raise ValueError("Set01 calibration declaration mismatch")
    declared_lanes = _mapping(declaration.get("lanes"), "Set01 calibration lanes")
    affines = dict(calibration.calibration.lane_affines)
    counts = dict(calibration.calibration.lane_sample_counts)
    if set(declared_lanes) != set(affines):
        raise ValueError("Set01 calibration lane cohort mismatch")
    for lane_id, affine in affines.items():
        declared = _mapping(declared_lanes[lane_id], f"Set01 lane {lane_id}")
        if declared != {"slope": affine[0], "offset": affine[1], "n": counts[lane_id]}:
            raise ValueError(f"Set01 lane {lane_id} affine mismatch")
    for path, label in (
        (config.output_path, "output"),
        (config.attempt_marker_path, "attempt marker"),
    ):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"controlled Set03 {label} already exists: {path}")
    bootstrap_seed = config.interval_calibration.get("cluster_bootstrap_seed")
    if type(bootstrap_seed) is not int or bootstrap_seed < 0:
        raise ValueError("cluster bootstrap seed must be a non-negative integer")
    provenance: dict[str, object] = repository_provenance(
        config.repo_root,
        config={
            "candidate_config_sha256": config.config_sha256,
            "candidate_id": config.candidate_id,
            "estimator": config.estimator,
            "fixed_upstream_observations": config.fixed_upstream_observations,
        },
        dataset_paths=set01_asset_paths.values(),
        command=(
            "PYTHONPATH=backend uv run --locked python -m ops.evidence.utfpr.interval_validation"
        ),
        random_seed=bootstrap_seed,
    )
    if provenance.get("git_dirty") is not False:
        raise RuntimeError("controlled Set03 validation requires a clean Git worktree")
    git_commit = _git_commit(provenance.get("git_commit"))
    _sha256(provenance.get("dependency_lock_hash"), "dependency_lock_hash")
    upstream = config.fixed_upstream_observations
    tracker_name = _text(upstream.get("tracker"), "tracker")
    provenance.update(
        {
            "python_version": python_version,
            "model_name": _text(upstream.get("detector_model"), "detector model"),
            "model_weights_hash": _sha256(
                upstream.get("detector_model_hash"),
                "detector model hash",
            ),
            "tracker_name": tracker_name,
            "tracker_configuration_hash": canonical_hash(
                {"fps": upstream.get("fps"), "tracker": tracker_name}
            ),
        }
    )
    return Set01PreflightResult(
        nomination=nomination,
        calibration=calibration,
        lane_affines=affines,
        git_commit=git_commit,
        provenance=provenance,
        set01_asset_hashes=set01_asset_hashes,
        set01_asset_paths=set01_asset_paths,
    )


def recompute_set01_calibration(
    prediction_rows: Iterable[Mapping[str, object]],
    truth_events: Iterable[SpeedGroundTruthEvent],
) -> Set01CalibrationEvidence:
    selected = [
        _mapping(row, "Set01 prediction")
        for row in prediction_rows
        if row.get("candidate_id") == "interval_ols"
    ]
    if len(selected) != 72:
        raise ValueError("Set01 calibration requires 72 interval_ols predictions")
    selected.sort(key=lambda row: _text(row.get("measurement_id"), "measurement_id"))
    measurement_ids = [_text(row.get("measurement_id"), "measurement_id") for row in selected]
    if len(set(measurement_ids)) != 72:
        raise ValueError("Set01 interval_ols measurement IDs must be unique")
    truth_rows = tuple(truth_events)
    if any(not isinstance(truth, SpeedGroundTruthEvent) for truth in truth_rows):
        raise TypeError("Set01 truth rows must be SpeedGroundTruthEvent values")
    truth_by_id = {truth.measurement_id: truth for truth in truth_rows}
    if len(truth_by_id) != len(truth_rows) or not set(measurement_ids).issubset(truth_by_id):
        raise ValueError("Set01 truth does not cover the calibration cohort uniquely")
    raw_payload: list[dict[str, object]] = []
    calibration_input: list[dict[str, object]] = []
    samples: list[LaneScaleCalibrationSample] = []
    for row, measurement_id in zip(selected, measurement_ids, strict=True):
        lane_id = _text(row.get("lane_id"), "lane_id")
        raw_speed = _positive_finite(row.get("raw_speed_kmh"), "raw_speed_kmh")
        if (
            row.get("status") != "success"
            or row.get("reason") is not None
            or lane_id not in {"1", "2", "3"}
        ):
            raise ValueError("Set01 calibration requires positive successful frozen-lane rows")
        truth_speed = truth_by_id[measurement_id].gt_speed_kmh
        raw_payload.append(
            {
                "lane_id": lane_id,
                "measurement_id": measurement_id,
                "raw_speed_kmh": raw_speed,
                "reason": None,
                "status": "success",
            }
        )
        calibration_input.append(
            {
                "measurement_id": measurement_id,
                "lane_id": lane_id,
                "raw_speed_kmh": raw_speed,
                "gt_speed_kmh": truth_speed,
            }
        )
        samples.append(
            LaneScaleCalibrationSample(
                measurement_id=measurement_id,
                lane_id=lane_id,
                predicted_speed_kmh=raw_speed,
                gt_speed_kmh=truth_speed,
            )
        )
    calibration = fit_lane_speed_calibration(
        samples,
        mode=LaneScaleCalibrationMode.PER_LANE_AFFINE,
        shrinkage_strength=0.0,
        required_lane_ids=("1", "2", "3"),
    )
    if calibration.lane_sample_counts != (("1", 18), ("2", 24), ("3", 30)):
        raise ValueError("Set01 calibration lane counts differ from the frozen cohort")
    if calibration.lane_affine_fallbacks:
        raise ValueError("Set01 calibration lane affine fallback is forbidden")
    artifact_payload = {
        "mode": calibration.mode.value,
        "lane_sample_counts": dict(calibration.lane_sample_counts),
        "sample_count": calibration.sample_count,
        "lane_affines": {
            lane_id: {"slope": affine[0], "offset": affine[1]}
            for lane_id, affine in calibration.lane_affines
        },
        "lane_affine_fallbacks": dict(calibration.lane_affine_fallbacks),
    }
    return Set01CalibrationEvidence(
        calibration=calibration,
        measurement_ids_hash=canonical_hash(measurement_ids),
        raw_payload_hash=canonical_hash(raw_payload),
        calibration_input_hash=canonical_hash(calibration_input),
        calibration_artifact_hash=canonical_hash(artifact_payload),
    )


def nominate_set01_candidate(candidate_metrics: Mapping[str, object]) -> str:
    if candidate_metrics.get("denominator") != 72:
        raise ValueError("Set01 nomination requires denominator 72")
    candidates = _mapping(candidate_metrics.get("candidates"), "Set01 candidates")
    ranked: list[tuple[float, float, str]] = []
    for candidate_id in ("interval_ols", "interval_huber"):
        candidate = _mapping(candidates.get(candidate_id), candidate_id)
        pooled = _mapping(candidate.get("pooled_oof"), f"{candidate_id} pooled_oof")
        if (
            pooled.get("denominator") != 72
            or pooled.get("n") != 72
            or pooled.get("success_count") != 72
            or pooled.get("rejected_count") != 0
            or pooled.get("failed_count") != 0
            or pooled.get("coverage") != 1.0
        ):
            raise ValueError(f"{candidate_id} must contain 72 successful pooled OOF rows")
        ranked.append(
            (
                _non_negative_finite(pooled.get("mae_kmh"), f"{candidate_id} OOF MAE"),
                _non_negative_finite(pooled.get("rmse_kmh"), f"{candidate_id} OOF RMSE"),
                candidate_id,
            )
        )
    return min(ranked)[2]


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value.strip()


def _sha256(value: object, label: str) -> str:
    result = _text(value, label)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{label} must be a lowercase SHA256")
    return result


def _git_commit(value: object) -> str:
    result = _text(value, "git_commit")
    if len(result) not in {40, 64} or any(
        character not in "0123456789abcdef" for character in result
    ):
        raise ValueError("git_commit must be a full hexadecimal object ID")
    return result


def _repo_path(root: Path, value: object, label: str) -> Path:
    text = _text(value, label)
    relative = Path(text)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{label} must be repository-relative")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} must stay inside the repository")
    return resolved


def _exact_fields(payload: Mapping[str, object], fields: set[str], label: str) -> None:
    if set(payload) != fields:
        raise ValueError(f"{label} fields differ from the frozen protocol")


def _validate_calibration_config(payload: Mapping[str, object]) -> None:
    _exact_fields(
        payload,
        {"mode", "shrinkage_strength", "fallback_allowed", "lanes"},
        "Set01 calibration",
    )
    lanes = dict(_mapping(payload.get("lanes"), "Set01 calibration lanes"))
    if (
        payload.get("mode") != "per_lane_affine"
        or payload.get("shrinkage_strength") != 0.0
        or payload.get("fallback_allowed") is not False
        or lanes
        != {
            "1": {"slope": 0.9764172712496372, "offset": 4.9005493122934, "n": 18},
            "2": {"slope": 0.9517666669930583, "offset": 4.014960675167451, "n": 24},
            "3": {"slope": 0.9960635391599469, "offset": 0.8242331558982343, "n": 30},
        }
    ):
        raise ValueError("Set01 per-lane affine declaration drift")


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[object, object]:
    loader.flatten_mapping(node)
    result: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in result
        except TypeError as exc:
            raise ValueError("YAML mapping keys must be hashable") from exc
        if duplicate:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _validate_yaml_value(value: object) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("YAML numeric values must be finite")
        return
    if isinstance(value, list):
        for item in value:
            _validate_yaml_value(item)
        return
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("YAML mapping keys must be strings")
        for item in value.values():
            _validate_yaml_value(item)
        return
    raise ValueError("YAML values must be JSON-native")


def _positive_finite(value: object, label: str) -> float:
    result = _non_negative_finite(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be positive")
    return result


def _non_negative_finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be finite and non-negative")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return result
