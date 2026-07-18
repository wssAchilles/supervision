from __future__ import annotations

import hashlib
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from .calibration import FROZEN_LANE_UNIVERSE, H6_CANDIDATE_ID
from .estimation import RAW_PROJECTION_FIELDS, RAW_PROJECTION_SHA256

H6_CONFIG_KIND = "utfpr_set01_h6_physical_positive_scale_oof_v1"
H6_OUTPUT_PATH = "data/outputs/evidence/utfpr/set01_h6_physical_positive_scale_oof_v1"
H5_CONFIG_SHA256 = "894a66b5b2b8b8d5448aa196fa1e0e904ab5881f9b35b4dacd1108cbff7008f4"
H5_MANIFEST_SHA256 = "cf3daf71b27c4bfadf30b970eb22290411196450be676e88c83ef767f204831e"
H5_PREDICTIONS_SHA256 = "1826c27e99a949328a8ee209c593f0dc4d1f70127f56a0f772d050502878bf27"
H5_CANDIDATE_METRICS_SHA256 = "e33acc5401fd450235e39695e1e7a636771ec14792b764fa6cf431a475d88d04"
H5_BLOCK_METRICS_SHA256 = "c392f26b73f48913a3f917e728d635906d95e27da50fe45273f913d3464d2647"
H5_STRATIFIED_METRICS_SHA256 = "3daa2efe1434607c78bc3046546689a6a9e37374ea06389ab27608466e64e812"
_LITERATURE_PATH = (
    "docs/superpowers/evidence/utfpr_h6_physical_positive_scale_oof_v1/literature_review.md"
)
_MATRIX_PATH = (
    "docs/superpowers/evidence/utfpr_h6_physical_positive_scale_oof_v1/idea_to_code_matrix.md"
)
_PREREGISTRATION_PATH = (
    "docs/superpowers/evidence/utfpr_h6_physical_positive_scale_oof_v1/preregistration.yaml"
)
_H5_OUTPUT_DIR = "data/outputs/evidence/utfpr/set01_h5_interval_regression_v1"
REQUIRED_OUTPUT_FILES = (
    "manifest.json",
    "structure_queue.json",
    "predictions.jsonl",
    "point_metrics.json",
    "block_metrics.json",
    "stratified_metrics.json",
    "interval_diagnostics.json",
    "fold_calibrations.json",
    "lineage_audit.json",
    "ledger.json",
)

_FORBIDDEN_MARKERS = (
    "set02",
    "set03",
    "set04",
    "set05",
    "tumtraf",
    "infra-3drc",
    "infra_3drc",
    "locked",
    "formal_validation",
)
_TOP_LEVEL_FIELDS = frozenset(
    {
        "schema_version",
        "config_kind",
        "dataset_id",
        "set_id",
        "split",
        "research_gate",
        "sources",
        "fixed_queue",
        "structural_conditions",
        "frozen_inputs",
        "fold_protocol",
        "positive_scale_contract",
        "raw_prediction_invariance",
        "evaluation",
        "interval_diagnostics",
        "admission",
        "stop_rules",
        "outputs",
    }
)
_RESEARCH_GATE = {
    "literature_review_path": _LITERATURE_PATH,
    "literature_review_sha256": "602e5e2c07fa03c9610cd22a99020f1447c655f238e22bedf99a8762d53ed04e",
    "idea_to_code_matrix_path": _MATRIX_PATH,
    "idea_to_code_matrix_sha256": (
        "9c3008c1e3f5cb246b9d349b46e32a690427bc77cdccebeb0fd04cd97aa8289e"
    ),
    "preregistration_path": _PREREGISTRATION_PATH,
    "preregistration_sha256": "bcfd0232b41bf3ccd84334de7b0b028536dd2b2fbd3c7bafe0740fc2e467ac9f",
    "status": "spec_approved_after_important_rereview",
    "implementation_authorized": True,
}
_SOURCES = {
    "h5_config_path": "data/tests/utfpr_set01_h5_interval_regression_v1.yaml",
    "h5_config_sha256": H5_CONFIG_SHA256,
    "h5_manifest_path": f"{_H5_OUTPUT_DIR}/manifest.json",
    "h5_manifest_sha256": H5_MANIFEST_SHA256,
    "h5_predictions_path": f"{_H5_OUTPUT_DIR}/predictions.jsonl",
    "h5_predictions_sha256": H5_PREDICTIONS_SHA256,
    "h5_candidate_metrics_path": f"{_H5_OUTPUT_DIR}/candidate_metrics.json",
    "h5_candidate_metrics_sha256": H5_CANDIDATE_METRICS_SHA256,
    "h5_block_metrics_path": f"{_H5_OUTPUT_DIR}/block_metrics.json",
    "h5_block_metrics_sha256": H5_BLOCK_METRICS_SHA256,
    "h5_stratified_metrics_path": f"{_H5_OUTPUT_DIR}/stratified_metrics.json",
    "h5_stratified_metrics_sha256": H5_STRATIFIED_METRICS_SHA256,
}
_FIXED_QUEUE = {
    "eligible_truth_count": 101,
    "frozen_associated_count": 78,
    "common_queue_count": 72,
    "measurement_ids_hash": "fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214",
}
_STRUCTURAL_CONDITIONS = {
    "min_samples": 8,
    "min_span_s": 0.4,
    "min_frame_coverage": 0.5,
    "max_source_frame_gap": 20,
    "fps": 30.15,
    "longitudinal_axis": [0.0, 1.0],
}
_FROZEN_INPUTS = {
    "association_hash": "30b86d13f900c8c8c5c40c8a499263d417523877dc6071dc8a3357c3253fc0eb",
    "observation_cache_hash": "052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a",
    "truth_window_hash": "c451c1afb00d333bfcc8fb856fd70b0e5322608aaa5eb890d7056d126427d2a9",
    "point_calibration_hash": "dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576",
    "h5_candidate_grid_hash": "d99af01740d9cd127a2175689c9d59b8a4ba33febc06152acbe0614d697b07bf",
    "h5_oof_fold_contract_hash": "4d425213cbd95f968809aa65bf9a61989a8225a2afdbfd6cedfef75d1d91b01a",
    "h5_calibration_hash": "0f0841f1ac3586a0940fcc1f78fd5f7bbed137e51e748fcc476d22327cd036c8",
    "h5_retained_winner_contract_hash": (
        "6fac6d9cf7d076dbc974c458c553693a15d1dc2c0b9f8a1d979b98cab2a83710"
    ),
    "speed_lineage_schema_version": 1,
    "stage_boundary_contract_hash": (
        "bd3255795e48487bc64bbeba23879789c94fff26a56f383afb15f192e1e96722"
    ),
    "speed_source_policy": "interval_regression_ols",
    "h5_manifest_sha256": H5_MANIFEST_SHA256,
}
_FOLD_PROTOCOL = {
    "event_time": "physical_window_midpoint",
    "event_time_formula": "(frame_start + frame_end) / (2 * fps)",
    "purge_seconds": 5.0,
    "blocks": [
        {"block_id": "D0", "start_s": 0.0, "end_s": 60.0, "include_end": False},
        {"block_id": "D1", "start_s": 60.0, "end_s": 120.0, "include_end": False},
        {"block_id": "D2", "start_s": 120.0, "end_s": 180.0, "include_end": False},
        {"block_id": "D3", "start_s": 180.0, "end_s": 229.45, "include_end": True},
    ],
    "outer": "leave_one_frozen_block_out",
    "inner": "leave_one_outer_training_block_out",
    "held_out_policy": "evaluate_only",
    "frozen_lane_universe": list(FROZEN_LANE_UNIVERSE),
    "lane_universe_source": "preregistered_v2_geometry_contract",
    "every_outer_training_fold_must_cover_all_frozen_lanes": True,
    "every_inner_training_fold_must_cover_all_frozen_lanes": True,
    "missing_lane_policy": "fail_closed",
    "global_scale_fallback": "forbidden",
}
_POSITIVE_SCALE_CONTRACT = {
    "unit": "lane_within_oof_training_fold",
    "input_x": "raw_interval_ols_stage_isolated_speed_kmh",
    "input_y": "training_truth_speed_kmh",
    "formula": "sum_x_times_y_divided_by_sum_x_squared",
    "slope_symbol": "a_l",
    "intercept": 0.0,
    "required_training_x": "finite_and_strictly_positive",
    "required_training_y": "finite_and_strictly_positive",
    "denominator_requirement": "finite_and_strictly_positive",
    "fitted_slope_requirement": "finite_and_strictly_positive",
    "invalid_fit_policy": "fail_closed",
    "slope_clipping": "forbidden",
    "shrinkage": 0.0,
    "shrinkage_search": "forbidden",
    "global_or_cross_lane_pooling": "forbidden",
    "offset_search": "forbidden",
    "bounds_search": "forbidden",
    "final_speed_formula": "a_l_times_raw_speed",
    "final_sigma_formula": "a_l_times_raw_classic_ols_sigma",
    "affine_or_scale_application_count": "exactly_once",
}
_RAW_INVARIANCE = {
    "required": True,
    "measurement_count": 72,
    "reference_artifact_sha256": H5_PREDICTIONS_SHA256,
    "reference_candidate_id": "interval_ols_stage_isolated",
    "projection_hash_algorithm": "canonical_json_sha256_v1",
    "projection_sha256": RAW_PROJECTION_SHA256,
    "normalized_excluded_fields": ["candidate_id", "final_speed_kmh"],
    "fields": list(RAW_PROJECTION_FIELDS),
    "comparison": "canonical_projection_byte_identical_to_verified_h5_raw_rows",
    "mismatch_policy": "candidate_invalid_stop",
}
_EVALUATION = {
    "candidate_id": H6_CANDIDATE_ID,
    "fixed_denominator": 72,
    "point_metrics": ["mae_kmh", "rmse_kmh", "median_ae_kmh", "p95_ae_kmh", "signed_bias_kmh"],
    "required_point_scopes": ["pooled", "D0", "D1", "D2", "D3", "lane_1", "mature"],
    "point_comparator": "frozen_interval_ols_stage_isolated_free_affine",
    "point_non_degradation_metrics": ["mae_kmh", "rmse_kmh"],
    "point_non_degradation_tolerance": 1e-9,
    "strict_point_improvement_required": False,
    "point_success_required": 72,
    "rejection_required": 0,
    "failure_required": 0,
    "finite_strictly_positive_final_speed_required": 72,
    "calibration_failure_required": 0,
    "oof_fold_hashes_required": True,
    "calibration_hashes_required": True,
}
_INTERVAL_DIAGNOSTICS = {
    "role": "descriptive_not_h6_selection",
    "raw_sigma_model": "frozen_classic_ols_slope_standard_error",
    "same_fold_scale_application_required": True,
    "quantiles": [0.50, 0.90],
    "order_statistic": "ceil_n_plus_1_times_tau",
    "fixed_denominator": 72,
    "uncertainty_failure_required_for_complete_diagnostic": 0,
    "calibration_failure_required_for_complete_diagnostic": 0,
    "bootstrap_clusters": "frozen_blocks_D0_D1_D2_D3",
    "bootstrap_iterations": 10000,
    "bootstrap_seed": 0,
    "allowed_claim": "block_purged_empirical_interval_diagnostic",
    "interval_model_promotion_claim": "forbidden_in_h6",
}
_ADMISSION = {
    "candidate_id": H6_CANDIDATE_ID,
    "all_conditions_required": True,
    "admitted_status": "admitted_as_retained_point_method",
    "not_admitted_status": "not_admitted",
    "set03_run_authorized_on_h6_admission": False,
    "retained_winner_on_admission": H6_CANDIDATE_ID,
    "retained_winner_on_failure": "interval_ols_stage_isolated",
}
_STOP_RULES = {
    "any_missing_frozen_lane_in_training_fold": "stop_and_freeze_negative_result",
    "any_invalid_or_non_positive_scale": "stop_and_freeze_negative_result",
    "raw_prediction_hash_drift": "stop_candidate_invalid",
    "any_point_scope_degradation": "stop_and_freeze_negative_result",
    "any_uncertainty_or_calibration_failure": "stop_and_freeze_negative_result",
    "failure_follow_up_search": "forbidden",
    "set03_on_failure": "forbidden",
    "set02_set04_set05_access": "forbidden",
}
_OUTPUTS = {
    "path": H6_OUTPUT_PATH,
    "required_files": list(REQUIRED_OUTPUT_FILES),
    "deterministic_rerun_hashes_required": True,
}


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> object:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError("H6 config keys must be unique strings")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class H6PositiveScaleConfig:
    config_path: Path
    config_sha256: str
    repo_root: Path
    research_gate: Mapping[str, object]
    sources: Mapping[str, object]
    fixed_queue: Mapping[str, object]
    structural_conditions: Mapping[str, object]
    frozen_inputs: Mapping[str, object]
    fold_protocol: Mapping[str, object]
    positive_scale_contract: Mapping[str, object]
    raw_prediction_invariance: Mapping[str, object]
    evaluation: Mapping[str, object]
    interval_diagnostics: Mapping[str, object]
    admission: Mapping[str, object]
    stop_rules: Mapping[str, object]
    outputs: Mapping[str, object]
    output_path: Path


def load_h6_positive_scale_config(config_path: Path, repo_root: Path) -> H6PositiveScaleConfig:
    _reject_forbidden_path(str(config_path), "config_path", allow_absolute=True)
    _reject_symbolic_link_components(config_path)
    source = config_path.read_bytes()
    try:
        payload = yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError("invalid H6 config YAML") from exc
    if not isinstance(payload, dict) or set(payload) != _TOP_LEVEL_FIELDS:
        raise ValueError("H6 config fields differs from schema version 1")
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 1
        or payload.get("config_kind") != H6_CONFIG_KIND
        or payload.get("dataset_id") != "utfpr"
        or payload.get("set_id") != "Set01"
        or payload.get("split") != "dev"
    ):
        raise ValueError("H6 accepts only schema 1 utfpr/Set01/dev")
    _reject_section_path_strings(payload)
    sections = {
        "research_gate": _exact_section(payload, "research_gate", _RESEARCH_GATE),
        "sources": _exact_section(payload, "sources", _SOURCES),
        "fixed_queue": _exact_section(payload, "fixed_queue", _FIXED_QUEUE),
        "structural_conditions": _exact_section(
            payload, "structural_conditions", _STRUCTURAL_CONDITIONS
        ),
        "frozen_inputs": _exact_section(payload, "frozen_inputs", _FROZEN_INPUTS),
        "fold_protocol": _exact_section(payload, "fold_protocol", _FOLD_PROTOCOL),
        "positive_scale_contract": _exact_section(
            payload, "positive_scale_contract", _POSITIVE_SCALE_CONTRACT
        ),
        "raw_prediction_invariance": _exact_section(
            payload, "raw_prediction_invariance", _RAW_INVARIANCE
        ),
        "evaluation": _exact_section(payload, "evaluation", _EVALUATION),
        "interval_diagnostics": _exact_section(
            payload, "interval_diagnostics", _INTERVAL_DIAGNOSTICS
        ),
        "admission": _exact_section(payload, "admission", _ADMISSION),
        "stop_rules": _exact_section(payload, "stop_rules", _STOP_RULES),
        "outputs": _exact_section(payload, "outputs", _OUTPUTS),
    }
    for name, section in sections.items():
        for key, value in section.items():
            if key.endswith("_path") or key == "path":
                _reject_forbidden_path(str(value), f"{name}.{key}")
    raw_output = sections["outputs"]["path"]
    assert isinstance(raw_output, str)
    output_path = Path(raw_output)
    return H6PositiveScaleConfig(
        config_path=config_path,
        config_sha256=hashlib.sha256(source).hexdigest(),
        repo_root=repo_root,
        **{name: _freeze_mapping(section) for name, section in sections.items()},
        output_path=output_path if output_path.is_absolute() else repo_root / output_path,
    )


def _exact_section(
    payload: Mapping[str, object],
    name: str,
    expected: Mapping[str, object],
) -> dict[str, object]:
    value = payload.get(name)
    if (
        not isinstance(value, dict)
        or set(value) != set(expected)
        or not _exact_equal(value, expected)
    ):
        raise ValueError(f"{name} differs from the frozen H6 contract")
    return value


def _reject_section_path_strings(payload: Mapping[str, object]) -> None:
    for section_name, value in payload.items():
        if not isinstance(value, dict):
            continue
        for field_name, field_value in value.items():
            if field_name.endswith("_path") or field_name == "path":
                _reject_forbidden_path(str(field_value), f"{section_name}.{field_name}")


def _exact_equal(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        return set(actual) == set(expected) and all(
            _exact_equal(actual[key], expected[key]) for key in expected
        )
    if isinstance(expected, list):
        assert isinstance(actual, list)
        return len(actual) == len(expected) and all(
            _exact_equal(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def _reject_forbidden_path(value: str, label: str, *, allow_absolute: bool = False) -> None:
    folded = value.casefold().replace("\\", "/")
    if any(marker in folded for marker in _FORBIDDEN_MARKERS):
        raise ValueError(f"{label} references a forbidden UTFPR namespace")
    relative = Path(value)
    if (relative.is_absolute() and not allow_absolute) or ".." in relative.parts:
        raise ValueError(f"{label} must be relative and traversal-free")


def _reject_symbolic_link_components(path: Path) -> None:
    if ".." in path.parts:
        raise ValueError("config_path must not contain parent traversal")
    absolute = path if path.is_absolute() else Path.cwd() / path
    for component in (*reversed(absolute.parents), absolute):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode):
            raise ValueError("config_path must not contain a symbolic link")


def _freeze_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({key: _freeze(item) for key, item in value.items()})


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value
