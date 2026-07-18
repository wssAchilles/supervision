from __future__ import annotations

# ruff: noqa: E501
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path
from typing import Any

import pytest
import yaml
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h5_interval_regression.contracts import (
    H5CandidateSpec,
    H5IntervalRegressionConfig,
    h5_candidate_specs,
    load_h5_interval_regression_config,
)
from ops.evidence.utfpr.metric_development import runner as metric_runner

_VALID_YAML = """\
schema_version: 1
config_kind: utfpr_set01_h5_interval_regression
dataset_id: utfpr
set_id: Set01
split: dev
inputs:
  bundle_manifest_path: data/cache/evidence/utfpr/Set01/pilot_bundle_protocol_v3_dev_v1/bundle_manifest.json
  bundle_manifest_sha256: b4c4246ea37aad142f6bf1edfc377757a32d602217951a98c3464e23247de20f
  truth_events_path: data/cache/evidence/utfpr/Set01/pilot_bundle_protocol_v3_dev_v1/truth_events.csv
  truth_events_sha256: 56923c408f78493d130bf8cc6b2bf48c766b0bdbc1a4e17821378863a78d5ade
  associations_path: data/cache/evidence/utfpr/Set01/pilot_bundle_protocol_v3_dev_v1/associations.csv
  associations_sha256: 7418a31e6cdde69fca448d37cd0a3aa1a49fd490f2b87a84eec30dbc3651809f
  association_artifact_hash: 30b86d13f900c8c8c5c40c8a499263d417523877dc6071dc8a3357c3253fc0eb
  metric_cache_path: data/cache/evidence/utfpr/Set01/metric_observation_v2_v1
  metric_cache_manifest_sha256: 2e0ddbb8a88b0effb113db3ca283fcadba005a379b6d970a2467b3fe1072e439
  metric_observation_rows_sha256: fcbd8005cef95359c2698fd19d890600f06dc7262e90457a6f12ef46b37c163a
  metric_cache_hash: 052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a
  metric_observation_projection_hash: 6c01161f5e1006d5d99c1bbb8ee88e3cedb089ae65468a2d12e795263d2a9f75
  point_calibration_path: data/outputs/evidence/utfpr/set01_point_calibration_replay/point_calibration.json
  point_calibration_sha256: 9e40d2d16076f835ec50bb446449ea069d01c5fa3ea5e4dc24d8139fa8a15280
  point_calibration_hash: dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576
  local_asset_receipt_path: data/cache/evidence/local_sync/main_1a31d7c_set01_only_v1/manifest.json
  local_asset_receipt_sha256: d99cdf92c139e8f833d24ec87e77e0ab3e2102f3f51bc8b1c654e906899a969e
  local_asset_set_hash: 7f80b8d15126fe3e887ac6a88494832eb82e753ef78b964de8c46b13e4aeca7e
fixed_queue:
  eligible_truth_count: 101
  frozen_associated_count: 78
  common_cohort_count: 72
  measurement_ids_hash: fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214
structural_conditions:
  min_samples: 8
  min_span_s: 0.4
  min_frame_coverage: 0.5
  max_source_frame_gap: 20
  fps: 30.15
  longitudinal_axis: [0.0, 1.0]
candidate_protocol:
  namespace: utfpr_h5_interval_regression_v1
  candidate_grid_hash_algorithm: canonical_json_sha256_v1
  candidate_grid_hash: d99af01740d9cd127a2175689c9d59b8a4ba33febc06152acbe0614d697b07bf
  candidates:
    - candidate_id: baseline_regression
      interval_method: null
      raw_estimator: stage_isolated_raw_position_window_median
      huber_delta: null
      covariance_floor_m2: null
      raw_sigma_policy: stage_isolated_delta_method
      promotion_role: baseline
      retained_eligible: true
    - candidate_id: interval_ols_stage_isolated
      interval_method: ols
      raw_estimator: interval_longitudinal_regression
      huber_delta: null
      covariance_floor_m2: null
      raw_sigma_policy: residual_slope_standard_error
      promotion_role: comparator
      retained_eligible: true
    - candidate_id: interval_huber_delta0.2
      interval_method: huber
      raw_estimator: interval_longitudinal_regression
      huber_delta: 0.2
      covariance_floor_m2: null
      raw_sigma_policy: unavailable
      promotion_role: sensitivity_only
      retained_eligible: false
    - candidate_id: h5_covariance_wls_floor0.01
      interval_method: covariance_wls
      raw_estimator: interval_longitudinal_regression
      huber_delta: null
      covariance_floor_m2: 0.01
      raw_sigma_policy: known_covariance_s_tt
      promotion_role: primary
      retained_eligible: true
  primary_candidate_id: h5_covariance_wls_floor0.01
  sensitivity_candidate_id: interval_huber_delta0.2
  observation_covariance_assumption: independent_working_covariance_with_temporal_dependence_diagnostic
  legacy_27_candidate_grid_hash: 223f40737bcdd986b9b4b17b9943c065b65baa9953da7f5b9c8f05b5530c7eec
  legacy_19_candidate_grid_hash: 72117ad8689d9ba57de24676071eaa90fab4c78bf319f4afcd4727f4dadc2dfd
  stage_boundary_contract_hash: bd3255795e48487bc64bbeba23879789c94fff26a56f383afb15f192e1e96722
  raw_speed_policy: all_candidates_unscaled_then_fold_affine_once
  frozen_point_calibration_parameters_applied: false
  point_calibration_role: affine_contract_and_historical_comparability_only
stratification_protocol:
  source_config_path: data/tests/utfpr_set01_stage_isolated_v1.yaml
  source_config_sha256: 65b154bf56d10f1434e1df5449596ee45ecb982597d4d87e73749e8912d4cc3b
  distance_thresholds_m: [8.424386653777736, 8.823666832684635]
  track_age_thresholds_source_frames: [0.0, 4.0]
  lane_gate_id: "1"
  mature_gate_label: mature
fold_protocol:
  event_time: physical_window_midpoint
  event_time_formula: (frame_start + frame_end) / (2 * fps)
  purge_seconds: 5.0
  blocks:
    - {block_id: D0, start_s: 0.0, end_s: 60.0, include_end: false}
    - {block_id: D1, start_s: 60.0, end_s: 120.0, include_end: false}
    - {block_id: D2, start_s: 120.0, end_s: 180.0, include_end: false}
    - {block_id: D3, start_s: 180.0, end_s: 229.45, include_end: true}
  outer: leave_one_frozen_block_out
  inner: leave_one_outer_training_block_out
  inner_score_policy: cross_fitted_affine_scores_only
  outer_affine_policy: fit_on_complete_purged_outer_training
  held_out_policy: evaluate_only
residual_protocol:
  applicable_candidate_id: h5_covariance_wls_floor0.01
  fit_unit: measurement_event
  aggregation: sum_event_q_and_degrees_of_freedom
  pooled_refit_forbidden: true
  chi_square_reference: two_sided_working_model
  alpha: 0.01
  lower_tail_probability: 0.005
  upper_tail_probability: 0.995
  bounds_inclusive: true
  non_positive_degrees_of_freedom: fail
  effective_n_formula: square_sum_weights_over_sum_squared_weights
  max_weight_share_formula: max_weight_over_sum_weights
  floor_hit_rate_formula: count_raw_variance_strictly_below_floor_over_n
calibration_protocol:
  split: set01_four_frozen_blocks_nested_purged_oof
  quantiles: [0.50, 0.90]
  order_statistic: ceil_n_plus_1_times_tau
  quantile_value: sorted_finite_scores_index_k_minus_1
  interval_radius: quantile_value_times_final_sigma
  interval_lower: final_speed_minus_interval_radius
  interval_upper: final_speed_plus_interval_radius
  interval_clipping: none
  interval_width: interval_upper_minus_interval_lower
  mean_width: arithmetic_mean_over_fixed_denominator_when_all_intervals_available_else_null
  fixed_denominator: 72
  bootstrap_clusters: frozen_blocks_D0_D1_D2_D3
  bootstrap_iterations: 10000
  bootstrap_seed: 0
promotion_protocol:
  failure_gate_candidate_id: h5_covariance_wls_floor0.01
  baseline_candidate_id: baseline_regression
  interval_comparator_candidate_id: interval_ols_stage_isolated
  fixed_historical_baseline_mae_kmh: 1.055941
  fixed_historical_baseline_rmse_kmh: 1.326043
  historical_baseline_scope: pooled
  historical_baseline_rule: h5_admission_and_ols_retention_must_not_exceed
  h5_oof_baseline_rule: pooled_blocks_lane1_mature_must_not_exceed
  required_point_scopes: [pooled, D0, D1, D2, D3, lane_1, mature]
  point_metric_tolerance: 1.0e-9
  point_strict_improvement_tolerance: 1.0e-9
  point_success_required: 72
  uncertainty_failure_required: 0
  calibration_failure_required: 0
  huber_interval_status: not_applicable
  incomplete_ols_interval_pareto_status: undefined
  p50_minimum_count: 35
  p90_minimum_count: 64
  interval_pareto_tolerance: 1.0e-9
  huber_retained_winner_forbidden: true
  output_hashes_required: true
  set03_requires_admission: true
  h5_set03_is_controlled_non_blind: true
output_path: data/outputs/evidence/utfpr/set01_h5_interval_regression_v1
"""

_SECTION_NAMES = (
    "inputs",
    "fixed_queue",
    "structural_conditions",
    "candidate_protocol",
    "stratification_protocol",
    "fold_protocol",
    "residual_protocol",
    "calibration_protocol",
    "promotion_protocol",
)


def _payload() -> dict[str, Any]:
    result = yaml.safe_load(_VALID_YAML)
    assert isinstance(result, dict)
    return result


def _write_config(tmp_path: Path, payload: dict[str, Any] | None = None) -> Path:
    path = tmp_path / "utfpr_set01_h5_interval_regression_v1.yaml"
    path.write_text(yaml.safe_dump(payload or _payload(), sort_keys=False), encoding="utf-8")
    return path


def test_h5_candidates_are_independent_ordered_and_hash_frozen() -> None:
    candidates = h5_candidate_specs()

    assert [asdict(candidate) for candidate in candidates] == _payload()["candidate_protocol"][
        "candidates"
    ]
    assert canonical_hash([asdict(candidate) for candidate in candidates]) == (
        "d99af01740d9cd127a2175689c9d59b8a4ba33febc06152acbe0614d697b07bf"
    )
    assert all(isinstance(candidate, H5CandidateSpec) for candidate in candidates)
    with pytest.raises(FrozenInstanceError):
        candidates[0].candidate_id = "drift"  # type: ignore[misc]


def test_legacy_candidate_factories_remain_frozen() -> None:
    development = metric_runner.development_candidates()
    stage_isolated = metric_runner.stage_isolated_candidates()

    assert len(development) == 27
    assert (
        metric_runner.canonical_hash(
            [metric_runner._candidate_mapping(candidate) for candidate in development]
        )
        == "223f40737bcdd986b9b4b17b9943c065b65baa9953da7f5b9c8f05b5530c7eec"
    )
    assert len(stage_isolated) == 19
    assert (
        metric_runner.canonical_hash(
            [metric_runner._stage_candidate_mapping(candidate) for candidate in stage_isolated]
        )
        == "72117ad8689d9ba57de24676071eaa90fab4c78bf319f4afcd4727f4dadc2dfd"
    )


def test_loader_accepts_frozen_tmp_yaml_without_reading_input_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_config(tmp_path)
    opened: list[Path] = []
    original_open = Path.open

    def tracked_open(path: Path, *args: object, **kwargs: object) -> Any:
        opened.append(path)
        if path != config_path:
            raise AssertionError(f"input asset was opened: {path}")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)
    config = load_h5_interval_regression_config(config_path, tmp_path)

    assert isinstance(config, H5IntervalRegressionConfig)
    assert config.config_path == config_path
    assert config.repo_root == tmp_path
    assert config.output_path == tmp_path / (
        "data/outputs/evidence/utfpr/set01_h5_interval_regression_v1"
    )
    assert config.candidates == h5_candidate_specs()
    assert config.fixed_queue["common_cohort_count"] == 72
    assert config.structural_conditions["longitudinal_axis"] == (0.0, 1.0)
    assert config.stratification_protocol["lane_gate_id"] == "1"
    assert config.stratification_protocol["track_age_thresholds_source_frames"] == (
        0.0,
        4.0,
    )
    assert opened == [config_path]
    with pytest.raises(TypeError):
        config.inputs["truth_events_path"] = "drift"  # type: ignore[index]


@pytest.mark.parametrize("section", (None, *_SECTION_NAMES))
def test_loader_rejects_missing_fields(tmp_path: Path, section: str | None) -> None:
    payload = _payload()
    target = payload if section is None else payload[section]
    target.pop(next(iter(target)))

    with pytest.raises(ValueError, match="fields differ"):
        load_h5_interval_regression_config(_write_config(tmp_path, payload), tmp_path)


@pytest.mark.parametrize("section", (None, *_SECTION_NAMES))
def test_loader_rejects_unknown_fields(tmp_path: Path, section: str | None) -> None:
    payload = _payload()
    target = payload if section is None else payload[section]
    target["unexpected"] = "closed"

    with pytest.raises(ValueError, match="fields differ"):
        load_h5_interval_regression_config(_write_config(tmp_path, payload), tmp_path)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    (
        (None, "schema_version", 2),
        (None, "config_kind", "utfpr_set01_h5_interval_regression_v2"),
        ("fixed_queue", "eligible_truth_count", 100),
        ("fixed_queue", "frozen_associated_count", 77),
        ("fixed_queue", "common_cohort_count", 71),
        ("structural_conditions", "min_samples", 7),
        ("structural_conditions", "min_span_s", 0.5),
        ("structural_conditions", "min_frame_coverage", 0.4),
        ("structural_conditions", "max_source_frame_gap", 5),
        ("structural_conditions", "fps", 30.0),
        ("structural_conditions", "longitudinal_axis", [1.0, 0.0]),
        ("stratification_protocol", "lane_gate_id", "2"),
        ("stratification_protocol", "track_age_thresholds_source_frames", [1.0, 5.0]),
        ("fold_protocol", "purge_seconds", 4.9),
        ("fold_protocol", "inner_score_policy", "in_sample"),
        ("residual_protocol", "pooled_refit_forbidden", False),
        ("calibration_protocol", "quantiles", [0.5, 0.95]),
        ("calibration_protocol", "fixed_denominator", 71),
        ("promotion_protocol", "point_success_required", 71),
        ("promotion_protocol", "huber_retained_winner_forbidden", False),
        (None, "output_path", "data/outputs/evidence/utfpr/Set03/h5"),
    ),
)
def test_loader_rejects_frozen_value_drift(
    tmp_path: Path,
    section: str | None,
    field: str,
    value: object,
) -> None:
    payload = _payload()
    target = payload if section is None else payload[section]
    target[field] = value

    with pytest.raises(ValueError):
        load_h5_interval_regression_config(_write_config(tmp_path, payload), tmp_path)


@pytest.mark.parametrize(
    "mutation",
    ("reverse", "spec", "extra", "top_level_floor"),
)
def test_loader_rejects_candidate_order_spec_or_floor_drift(
    tmp_path: Path,
    mutation: str,
) -> None:
    payload = _payload()
    candidates = payload["candidate_protocol"]["candidates"]
    if mutation == "reverse":
        candidates.reverse()
    elif mutation == "spec":
        candidates[3]["covariance_floor_m2"] = 0.02
    elif mutation == "extra":
        candidates[3]["unknown"] = True
    else:
        payload["covariance_floor_m2"] = 0.01

    with pytest.raises(ValueError):
        load_h5_interval_regression_config(_write_config(tmp_path, payload), tmp_path)


def test_loader_rejects_duplicate_yaml_floor(tmp_path: Path) -> None:
    duplicate = _VALID_YAML.replace(
        "      covariance_floor_m2: 0.01\n",
        "      covariance_floor_m2: 0.01\n      covariance_floor_m2: 0.01\n",
    )
    path = tmp_path / "utfpr_set01_h5_interval_regression_v1.yaml"
    path.write_text(duplicate, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate YAML key: covariance_floor_m2"):
        load_h5_interval_regression_config(path, tmp_path)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    (
        ("fold_protocol", "blocks", [{"block_id": "D0"}]),
        ("residual_protocol", "applicable_candidate_id", "interval_huber_delta0.2"),
        ("promotion_protocol", "failure_gate_candidate_id", "interval_huber_delta0.2"),
        ("promotion_protocol", "huber_interval_status", "failed"),
        ("promotion_protocol", "incomplete_ols_interval_pareto_status", "failed"),
    ),
)
def test_loader_rejects_illegal_block_or_failure_gate_scope(
    tmp_path: Path,
    section: str,
    field: str,
    value: object,
) -> None:
    payload = _payload()
    payload[section][field] = value

    with pytest.raises(ValueError):
        load_h5_interval_regression_config(_write_config(tmp_path, payload), tmp_path)


@pytest.mark.parametrize(
    "forbidden",
    ("Set02", "Set03", "Set04", "Set05", "locked_interval_test_v1"),
)
def test_forbidden_input_is_rejected_before_target_path_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forbidden: str,
) -> None:
    payload = _payload()
    payload["inputs"]["truth_events_path"] = (
        f"data/cache/evidence/utfpr/{forbidden}/truth_events.csv"
    )
    config_path = _write_config(tmp_path, payload)
    target_accesses: list[str] = []
    original_open = Path.open
    original_resolve = Path.resolve
    original_stat = Path.stat

    def is_target(path: Path) -> bool:
        return forbidden.casefold() in str(path).casefold()

    def tracked_open(path: Path, *args: object, **kwargs: object) -> Any:
        if is_target(path):
            target_accesses.append("open")
        return original_open(path, *args, **kwargs)

    def tracked_resolve(path: Path, *args: object, **kwargs: object) -> Path:
        if is_target(path):
            target_accesses.append("resolve")
        return original_resolve(path, *args, **kwargs)

    def tracked_stat(path: Path, *args: object, **kwargs: object) -> Any:
        if is_target(path):
            target_accesses.append("stat")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)
    monkeypatch.setattr(Path, "resolve", tracked_resolve)
    monkeypatch.setattr(Path, "stat", tracked_stat)

    with pytest.raises(ValueError, match="forbidden UTFPR namespace"):
        load_h5_interval_regression_config(config_path, tmp_path)
    assert target_accesses == []


def test_forbidden_config_path_is_rejected_before_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden_path = tmp_path / "Set03" / "utfpr_h5.yaml"
    forbidden_path.parent.mkdir()
    forbidden_path.write_text(_VALID_YAML, encoding="utf-8")
    opened: list[Path] = []
    original_open = Path.open

    def tracked_open(path: Path, *args: object, **kwargs: object) -> Any:
        opened.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)
    with pytest.raises(ValueError, match="forbidden UTFPR namespace"):
        load_h5_interval_regression_config(forbidden_path, tmp_path)
    assert opened == []


@pytest.mark.parametrize("symlink_kind", ("file", "parent"))
def test_loader_rejects_symlinked_config_path(
    tmp_path: Path,
    symlink_kind: str,
) -> None:
    actual_dir = tmp_path / "actual"
    actual_dir.mkdir()
    actual_path = _write_config(actual_dir)
    if symlink_kind == "file":
        config_path = tmp_path / "alias.yaml"
        config_path.symlink_to(actual_path)
    else:
        alias_dir = tmp_path / "alias"
        alias_dir.symlink_to(actual_dir, target_is_directory=True)
        config_path = alias_dir / actual_path.name

    with pytest.raises(ValueError, match="symbolic link"):
        load_h5_interval_regression_config(config_path, tmp_path)
