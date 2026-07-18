from __future__ import annotations

import hashlib
import stat
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from ops.evidence.core import canonical_hash

H5_CANDIDATE_NAMESPACE = "utfpr_h5_interval_regression_v1"
H5_CANDIDATE_GRID_HASH = "d99af01740d9cd127a2175689c9d59b8a4ba33febc06152acbe0614d697b07bf"
H5_DISTANCE_THRESHOLDS_M = (8.424386653777736, 8.823666832684635)
H5_TRACK_AGE_THRESHOLDS_SOURCE_FRAMES = (0.0, 4.0)

_TOP_LEVEL_FIELDS = frozenset(
    {
        "schema_version",
        "config_kind",
        "dataset_id",
        "set_id",
        "split",
        "inputs",
        "fixed_queue",
        "structural_conditions",
        "candidate_protocol",
        "stratification_protocol",
        "fold_protocol",
        "residual_protocol",
        "calibration_protocol",
        "promotion_protocol",
        "output_path",
    }
)
_EXPECTED_INPUTS = {
    "bundle_manifest_path": (
        "data/cache/evidence/utfpr/Set01/pilot_bundle_protocol_v3_dev_v1/bundle_manifest.json"
    ),
    "bundle_manifest_sha256": "b4c4246ea37aad142f6bf1edfc377757a32d602217951a98c3464e23247de20f",
    "truth_events_path": (
        "data/cache/evidence/utfpr/Set01/pilot_bundle_protocol_v3_dev_v1/truth_events.csv"
    ),
    "truth_events_sha256": "56923c408f78493d130bf8cc6b2bf48c766b0bdbc1a4e17821378863a78d5ade",
    "associations_path": (
        "data/cache/evidence/utfpr/Set01/pilot_bundle_protocol_v3_dev_v1/associations.csv"
    ),
    "associations_sha256": "7418a31e6cdde69fca448d37cd0a3aa1a49fd490f2b87a84eec30dbc3651809f",
    "association_artifact_hash": (
        "30b86d13f900c8c8c5c40c8a499263d417523877dc6071dc8a3357c3253fc0eb"
    ),
    "metric_cache_path": "data/cache/evidence/utfpr/Set01/metric_observation_v2_v1",
    "metric_cache_manifest_sha256": (
        "2e0ddbb8a88b0effb113db3ca283fcadba005a379b6d970a2467b3fe1072e439"
    ),
    "metric_observation_rows_sha256": (
        "fcbd8005cef95359c2698fd19d890600f06dc7262e90457a6f12ef46b37c163a"
    ),
    "metric_cache_hash": "052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a",
    "metric_observation_projection_hash": (
        "6c01161f5e1006d5d99c1bbb8ee88e3cedb089ae65468a2d12e795263d2a9f75"
    ),
    "point_calibration_path": (
        "data/outputs/evidence/utfpr/set01_point_calibration_replay/point_calibration.json"
    ),
    "point_calibration_sha256": (
        "9e40d2d16076f835ec50bb446449ea069d01c5fa3ea5e4dc24d8139fa8a15280"
    ),
    "point_calibration_hash": ("dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576"),
    "local_asset_receipt_path": (
        "data/cache/evidence/local_sync/main_1a31d7c_set01_only_v1/manifest.json"
    ),
    "local_asset_receipt_sha256": (
        "d99cdf92c139e8f833d24ec87e77e0ab3e2102f3f51bc8b1c654e906899a969e"
    ),
    "local_asset_set_hash": ("7f80b8d15126fe3e887ac6a88494832eb82e753ef78b964de8c46b13e4aeca7e"),
}
_EXPECTED_FIXED_QUEUE = {
    "eligible_truth_count": 101,
    "frozen_associated_count": 78,
    "common_cohort_count": 72,
    "measurement_ids_hash": "fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214",
}
_EXPECTED_STRUCTURAL_CONDITIONS = {
    "min_samples": 8,
    "min_span_s": 0.4,
    "min_frame_coverage": 0.5,
    "max_source_frame_gap": 20,
    "fps": 30.15,
    "longitudinal_axis": [0.0, 1.0],
}
_EXPECTED_STRATIFICATION_PROTOCOL = {
    "source_config_path": "data/tests/utfpr_set01_stage_isolated_v1.yaml",
    "source_config_sha256": "65b154bf56d10f1434e1df5449596ee45ecb982597d4d87e73749e8912d4cc3b",
    "distance_thresholds_m": list(H5_DISTANCE_THRESHOLDS_M),
    "track_age_thresholds_source_frames": list(H5_TRACK_AGE_THRESHOLDS_SOURCE_FRAMES),
    "lane_gate_id": "1",
    "mature_gate_label": "mature",
}
_EXPECTED_FOLD_PROTOCOL = {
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
    "inner_score_policy": "cross_fitted_affine_scores_only",
    "outer_affine_policy": "fit_on_complete_purged_outer_training",
    "held_out_policy": "evaluate_only",
}
_EXPECTED_RESIDUAL_PROTOCOL = {
    "applicable_candidate_id": "h5_covariance_wls_floor0.01",
    "fit_unit": "measurement_event",
    "aggregation": "sum_event_q_and_degrees_of_freedom",
    "pooled_refit_forbidden": True,
    "chi_square_reference": "two_sided_working_model",
    "alpha": 0.01,
    "lower_tail_probability": 0.005,
    "upper_tail_probability": 0.995,
    "bounds_inclusive": True,
    "non_positive_degrees_of_freedom": "fail",
    "effective_n_formula": "square_sum_weights_over_sum_squared_weights",
    "max_weight_share_formula": "max_weight_over_sum_weights",
    "floor_hit_rate_formula": "count_raw_variance_strictly_below_floor_over_n",
}
_EXPECTED_CALIBRATION_PROTOCOL = {
    "split": "set01_four_frozen_blocks_nested_purged_oof",
    "quantiles": [0.5, 0.9],
    "order_statistic": "ceil_n_plus_1_times_tau",
    "quantile_value": "sorted_finite_scores_index_k_minus_1",
    "interval_radius": "quantile_value_times_final_sigma",
    "interval_lower": "final_speed_minus_interval_radius",
    "interval_upper": "final_speed_plus_interval_radius",
    "interval_clipping": "none",
    "interval_width": "interval_upper_minus_interval_lower",
    "mean_width": "arithmetic_mean_over_fixed_denominator_when_all_intervals_available_else_null",
    "fixed_denominator": 72,
    "bootstrap_clusters": "frozen_blocks_D0_D1_D2_D3",
    "bootstrap_iterations": 10000,
    "bootstrap_seed": 0,
}
_EXPECTED_PROMOTION_PROTOCOL = {
    "failure_gate_candidate_id": "h5_covariance_wls_floor0.01",
    "baseline_candidate_id": "baseline_regression",
    "interval_comparator_candidate_id": "interval_ols_stage_isolated",
    "fixed_historical_baseline_mae_kmh": 1.055941,
    "fixed_historical_baseline_rmse_kmh": 1.326043,
    "historical_baseline_scope": "pooled",
    "historical_baseline_rule": "h5_admission_and_ols_retention_must_not_exceed",
    "h5_oof_baseline_rule": "pooled_blocks_lane1_mature_must_not_exceed",
    "required_point_scopes": ["pooled", "D0", "D1", "D2", "D3", "lane_1", "mature"],
    "point_metric_tolerance": 1e-9,
    "point_strict_improvement_tolerance": 1e-9,
    "point_success_required": 72,
    "uncertainty_failure_required": 0,
    "calibration_failure_required": 0,
    "huber_interval_status": "not_applicable",
    "incomplete_ols_interval_pareto_status": "undefined",
    "p50_minimum_count": 35,
    "p90_minimum_count": 64,
    "interval_pareto_tolerance": 1e-9,
    "huber_retained_winner_forbidden": True,
    "output_hashes_required": True,
    "set03_requires_admission": True,
    "h5_set03_is_controlled_non_blind": True,
}
_EXPECTED_OUTPUT_PATH = "data/outputs/evidence/utfpr/set01_h5_interval_regression_v1"
_CANDIDATE_PROTOCOL_FIELDS = frozenset(
    {
        "namespace",
        "candidate_grid_hash_algorithm",
        "candidate_grid_hash",
        "candidates",
        "primary_candidate_id",
        "sensitivity_candidate_id",
        "observation_covariance_assumption",
        "legacy_27_candidate_grid_hash",
        "legacy_19_candidate_grid_hash",
        "stage_boundary_contract_hash",
        "raw_speed_policy",
        "frozen_point_calibration_parameters_applied",
        "point_calibration_role",
    }
)
_EXPECTED_CANDIDATE_METADATA = {
    "namespace": H5_CANDIDATE_NAMESPACE,
    "candidate_grid_hash_algorithm": "canonical_json_sha256_v1",
    "candidate_grid_hash": H5_CANDIDATE_GRID_HASH,
    "primary_candidate_id": "h5_covariance_wls_floor0.01",
    "sensitivity_candidate_id": "interval_huber_delta0.2",
    "observation_covariance_assumption": (
        "independent_working_covariance_with_temporal_dependence_diagnostic"
    ),
    "legacy_27_candidate_grid_hash": (
        "223f40737bcdd986b9b4b17b9943c065b65baa9953da7f5b9c8f05b5530c7eec"
    ),
    "legacy_19_candidate_grid_hash": (
        "72117ad8689d9ba57de24676071eaa90fab4c78bf319f4afcd4727f4dadc2dfd"
    ),
    "stage_boundary_contract_hash": (
        "bd3255795e48487bc64bbeba23879789c94fff26a56f383afb15f192e1e96722"
    ),
    "raw_speed_policy": "all_candidates_unscaled_then_fold_affine_once",
    "frozen_point_calibration_parameters_applied": False,
    "point_calibration_role": "affine_contract_and_historical_comparability_only",
}
_FORBIDDEN_PATH_MARKERS = ("set02", "set03", "set04", "set05", "locked", "formal_validation")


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
        if not isinstance(key, str):
            raise ValueError("H5 config keys must be strings")
        if key in result:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class H5CandidateSpec:
    candidate_id: str
    interval_method: str | None
    raw_estimator: str
    huber_delta: float | None
    covariance_floor_m2: float | None
    raw_sigma_policy: str
    promotion_role: str
    retained_eligible: bool


_H5_CANDIDATES = (
    H5CandidateSpec(
        candidate_id="baseline_regression",
        interval_method=None,
        raw_estimator="stage_isolated_raw_position_window_median",
        huber_delta=None,
        covariance_floor_m2=None,
        raw_sigma_policy="stage_isolated_delta_method",
        promotion_role="baseline",
        retained_eligible=True,
    ),
    H5CandidateSpec(
        candidate_id="interval_ols_stage_isolated",
        interval_method="ols",
        raw_estimator="interval_longitudinal_regression",
        huber_delta=None,
        covariance_floor_m2=None,
        raw_sigma_policy="residual_slope_standard_error",
        promotion_role="comparator",
        retained_eligible=True,
    ),
    H5CandidateSpec(
        candidate_id="interval_huber_delta0.2",
        interval_method="huber",
        raw_estimator="interval_longitudinal_regression",
        huber_delta=0.2,
        covariance_floor_m2=None,
        raw_sigma_policy="unavailable",
        promotion_role="sensitivity_only",
        retained_eligible=False,
    ),
    H5CandidateSpec(
        candidate_id="h5_covariance_wls_floor0.01",
        interval_method="covariance_wls",
        raw_estimator="interval_longitudinal_regression",
        huber_delta=None,
        covariance_floor_m2=0.01,
        raw_sigma_policy="known_covariance_s_tt",
        promotion_role="primary",
        retained_eligible=True,
    ),
)


def h5_candidate_specs() -> tuple[H5CandidateSpec, ...]:
    return _H5_CANDIDATES


@dataclass(frozen=True)
class H5IntervalRegressionConfig:
    config_path: Path
    config_sha256: str
    repo_root: Path
    schema_version: int
    config_kind: str
    dataset_id: str
    set_id: str
    split: str
    inputs: Mapping[str, object]
    fixed_queue: Mapping[str, object]
    structural_conditions: Mapping[str, object]
    candidate_protocol: Mapping[str, object]
    candidates: tuple[H5CandidateSpec, ...]
    stratification_protocol: Mapping[str, object]
    fold_protocol: Mapping[str, object]
    residual_protocol: Mapping[str, object]
    calibration_protocol: Mapping[str, object]
    promotion_protocol: Mapping[str, object]
    output_path: Path


def load_h5_interval_regression_config(
    config_path: Path,
    repo_root: Path,
) -> H5IntervalRegressionConfig:
    _reject_forbidden_namespace(str(config_path), "config_path")
    _reject_symbolic_link_components(config_path)
    source = config_path.read_bytes()
    try:
        payload = _mapping(
            yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader),
            "H5 interval regression config",
        )
    except yaml.YAMLError as exc:
        raise ValueError("invalid H5 interval regression YAML") from exc
    if set(payload) != _TOP_LEVEL_FIELDS:
        raise ValueError("H5 interval regression config fields differ from schema version 1")
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 1
        or payload.get("config_kind") != "utfpr_set01_h5_interval_regression"
        or payload.get("dataset_id") != "utfpr"
        or payload.get("set_id") != "Set01"
        or payload.get("split") != "dev"
    ):
        raise ValueError("H5 interval regression accepts only schema 1 utfpr/Set01/dev")

    inputs = _section(payload, "inputs", _EXPECTED_INPUTS)
    for field_name in (name for name in inputs if name.endswith("_path")):
        _require_set01_path(inputs[field_name], field_name)
    _require_exact(inputs, _EXPECTED_INPUTS, "H5 input")

    raw_output_path = payload.get("output_path")
    _require_set01_path(raw_output_path, "output_path")
    if raw_output_path != _EXPECTED_OUTPUT_PATH:
        raise ValueError("H5 output path differs from the frozen Set01 path")

    fixed_queue = _validated_section(payload, "fixed_queue", _EXPECTED_FIXED_QUEUE)
    structural = _validated_section(
        payload,
        "structural_conditions",
        _EXPECTED_STRUCTURAL_CONDITIONS,
    )
    candidate_protocol = _section(
        payload,
        "candidate_protocol",
        {field_name: None for field_name in _CANDIDATE_PROTOCOL_FIELDS},
    )
    candidate_rows = candidate_protocol.get("candidates")
    expected_candidate_rows = [asdict(candidate) for candidate in h5_candidate_specs()]
    if not _exact_equal(candidate_rows, expected_candidate_rows):
        raise ValueError("H5 candidate order or specification differs from the frozen grid")
    if canonical_hash(candidate_rows) != H5_CANDIDATE_GRID_HASH:
        raise ValueError("H5 candidate grid hash differs from canonical candidates")
    candidate_metadata = {
        field_name: value
        for field_name, value in candidate_protocol.items()
        if field_name != "candidates"
    }
    _require_exact(
        candidate_metadata,
        _EXPECTED_CANDIDATE_METADATA,
        "H5 candidate protocol",
    )
    stratification = _validated_section(
        payload,
        "stratification_protocol",
        _EXPECTED_STRATIFICATION_PROTOCOL,
    )
    _require_set01_path(stratification["source_config_path"], "stratification source")
    fold = _validated_section(payload, "fold_protocol", _EXPECTED_FOLD_PROTOCOL)
    residual = _validated_section(
        payload,
        "residual_protocol",
        _EXPECTED_RESIDUAL_PROTOCOL,
    )
    calibration = _validated_section(
        payload,
        "calibration_protocol",
        _EXPECTED_CALIBRATION_PROTOCOL,
    )
    promotion = _validated_section(
        payload,
        "promotion_protocol",
        _EXPECTED_PROMOTION_PROTOCOL,
    )

    output = Path(raw_output_path)
    return H5IntervalRegressionConfig(
        config_path=config_path,
        config_sha256=hashlib.sha256(source).hexdigest(),
        repo_root=repo_root,
        schema_version=1,
        config_kind="utfpr_set01_h5_interval_regression",
        dataset_id="utfpr",
        set_id="Set01",
        split="dev",
        inputs=_freeze_mapping(inputs),
        fixed_queue=_freeze_mapping(fixed_queue),
        structural_conditions=_freeze_mapping(structural),
        candidate_protocol=_freeze_mapping(candidate_protocol),
        candidates=h5_candidate_specs(),
        stratification_protocol=_freeze_mapping(stratification),
        fold_protocol=_freeze_mapping(fold),
        residual_protocol=_freeze_mapping(residual),
        calibration_protocol=_freeze_mapping(calibration),
        promotion_protocol=_freeze_mapping(promotion),
        output_path=output if output.is_absolute() else repo_root / output,
    )


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping")
    return value


def _section(
    payload: Mapping[str, object],
    name: str,
    expected: Mapping[str, object],
) -> dict[str, object]:
    section = _mapping(payload.get(name), name)
    if set(section) != set(expected):
        raise ValueError(f"{name} fields differ from the frozen contract")
    return section


def _validated_section(
    payload: Mapping[str, object],
    name: str,
    expected: Mapping[str, object],
) -> dict[str, object]:
    section = _section(payload, name, expected)
    _require_exact(section, expected, name)
    return section


def _require_exact(actual: object, expected: object, label: str) -> None:
    if not _exact_equal(actual, expected):
        raise ValueError(f"{label} differs from the frozen contract")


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
            _exact_equal(actual_item, expected_item)
            for actual_item, expected_item in zip(actual, expected, strict=True)
        )
    return actual == expected


def _require_set01_path(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty path")
    _reject_forbidden_namespace(value, label)
    if "set01" not in value.casefold():
        raise ValueError(f"{label} must reference Set01 paths only")


def _reject_forbidden_namespace(value: str, label: str) -> None:
    folded = value.casefold().replace("\\", "/")
    if any(marker in folded for marker in _FORBIDDEN_PATH_MARKERS):
        raise ValueError(f"{label} references a forbidden UTFPR namespace")


def _reject_symbolic_link_components(path: Path) -> None:
    if ".." in path.parts:
        raise ValueError("config_path must not contain parent traversal")
    absolute_path = path if path.is_absolute() else Path.cwd() / path
    for component in (*reversed(absolute_path.parents), absolute_path):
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
