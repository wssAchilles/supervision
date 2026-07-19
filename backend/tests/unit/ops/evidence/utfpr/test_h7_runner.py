from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from ops.evidence.utfpr.h7_nonnegative_projection_oof import evaluation, runner
from ops.evidence.utfpr.h7_nonnegative_projection_oof.calibration import (
    SignedAffineSample,
    fit_signed_lane_affine,
)
from ops.evidence.utfpr.h7_nonnegative_projection_oof.contracts import (
    FIXED_DENOMINATOR,
    H7_CANDIDATE_ID,
    REQUIRED_OUTPUT_FILES,
)

_PREDECESSOR_PATHS = {
    "h5_manifest_path": Path(
        "data/outputs/evidence/utfpr/set01_h5_interval_regression_v1/manifest.json"
    ),
    "h6_config_path": Path("data/tests/utfpr_set01_h6_physical_positive_scale_oof_v1.yaml"),
    "h6_manifest_path": Path(
        "data/outputs/evidence/utfpr/set01_h6_physical_positive_scale_oof_v1/manifest.json"
    ),
    "h6_ledger_path": Path(
        "data/outputs/evidence/utfpr/set01_h6_physical_positive_scale_oof_v1/ledger.json"
    ),
    "h6_preregistration_path": Path(
        "docs/superpowers/evidence/utfpr_h6_physical_positive_scale_oof_v1/preregistration.yaml"
    ),
    "h6_result_document_path": Path(
        "docs/superpowers/evidence/2026-07-18-utfpr-h6-positive-scale-result.md"
    ),
    "h6_deterministic_receipt_path": Path(
        "docs/superpowers/evidence/utfpr_h6_physical_positive_scale_oof_v1/"
        "deterministic_rerun_receipt_v1.json"
    ),
}
_PREDECESSOR_HASH_KEYS = {
    "h5_manifest_path": "h5_manifest_hash",
    "h6_config_path": "h6_config_hash",
    "h6_manifest_path": "h6_manifest_hash",
    "h6_ledger_path": "h6_ledger_hash",
    "h6_preregistration_path": "h6_preregistration_hash",
    "h6_result_document_path": "h6_result_document_hash",
    "h6_deterministic_receipt_path": "h6_deterministic_receipt_hash",
}


def _metrics(mae: object, rmse: object, *, successes: int = FIXED_DENOMINATOR) -> dict[str, object]:
    return {
        "denominator": successes,
        "success_count": successes,
        "rejection_count": 0,
        "failure_count": 0,
        "mae_kmh": mae,
        "rmse_kmh": rmse,
    }


def _complete_intervals() -> dict[str, object]:
    return {
        "interval_success_count": FIXED_DENOMINATOR,
        "uncertainty_failure_count": 0,
        "calibration_failure_count": 0,
        "P50": {"coverage_count": 35},
        "P90": {"coverage_count": 64},
    }


def _stratified(lane_1: dict[str, object], mature: dict[str, object]) -> dict[str, object]:
    return {
        "lane_id": {"1": lane_1},
        "track_age": {"mature": mature},
    }


def test_adjudication_uses_real_retained_metrics_for_every_scope() -> None:
    candidate = _metrics(1.0, 1.0)
    candidate_blocks = {block: _metrics(1.0, 1.0, successes=18) for block in runner._BLOCKS}
    candidate_strata = _stratified(
        _metrics(2.0, 2.0, successes=24), _metrics(1.0, 1.0, successes=24)
    )
    retained = _metrics(1.1, 1.1)
    retained_blocks = {block: _metrics(1.1, 1.1, successes=18) for block in runner._BLOCKS}
    retained_strata = _stratified(
        _metrics(1.5, 1.5, successes=24), _metrics(1.1, 1.1, successes=24)
    )

    candidate_scopes = {
        "pooled": candidate,
        **candidate_blocks,
        "lane_1": candidate_strata["lane_id"]["1"],
        "mature": candidate_strata["track_age"]["mature"],
    }
    retained_scopes = {
        "pooled": retained,
        **retained_blocks,
        "lane_1": retained_strata["lane_id"]["1"],
        "mature": retained_strata["track_age"]["mature"],
    }

    result = runner._adjudicate(
        candidate_scopes,
        retained_scopes,
        _complete_intervals(),
    )

    assert result["promotion_status"] == "not_admitted"
    assert result["point_scope_checks"]["lane_1"] is False
    assert runner._not_worse(_metrics(True, 1.0), retained) is False


def test_fixed_queue_and_fold_partition_are_hard_bound_to_72() -> None:
    queue = SimpleNamespace(
        eligible_truth_count=101,
        frozen_associated_count=78,
        eligible_windows=tuple(SimpleNamespace(measurement_id=f"m-{i}") for i in range(71)),
        measurement_ids_hash="queue-hash",
    )
    config = {
        "frozen_inputs": {
            "queue": {
                "eligible_truth_count": 101,
                "frozen_associated_count": 78,
                "common_cohort_count": 71,
                "measurement_ids_hash": "queue-hash",
            }
        }
    }
    with pytest.raises(ValueError, match="72"):
        runner._require_queue(queue, config)

    with pytest.raises(ValueError, match="overlap"):
        runner._validate_fold_partition({"m-1"}, {"m-1"}, label="outer D0")


def test_mixed_or_missing_window_lane_metadata_fails_closed() -> None:
    window = SimpleNamespace(
        measurement_id="m-1",
        tracker_id=1,
        component_id=2,
        frame_start=10,
        frame_end=11,
    )
    queue = SimpleNamespace(eligible_windows=(window,))
    mixed = (
        SimpleNamespace(
            tracker_id=1, component_id=2, frame_index=10, lane_id="1", world_point_m=(0.0, 8.0)
        ),
        SimpleNamespace(
            tracker_id=1, component_id=2, frame_index=11, lane_id="2", world_point_m=(0.0, 8.1)
        ),
    )
    missing = (
        SimpleNamespace(
            tracker_id=1, component_id=2, frame_index=10, lane_id=None, world_point_m=(0.0, 8.0)
        ),
    )

    with pytest.raises(ValueError, match="lane"):
        runner._strata_labels(queue, mixed)
    with pytest.raises(ValueError, match="lane"):
        runner._strata_labels(queue, missing)


def test_forbidden_and_escaping_paths_fail_before_filesystem_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    touched = False

    def forbidden_access(*_args: object, **_kwargs: object) -> object:
        nonlocal touched
        touched = True
        raise AssertionError("filesystem must not be touched")

    monkeypatch.setattr(Path, "lstat", forbidden_access)
    monkeypatch.setattr(Path, "resolve", forbidden_access)
    for value in ("data/cache/UTFPR/Set03/secret", "../outside"):
        with pytest.raises(ValueError):
            runner._safe_repo_path(tmp_path, value, "test path")
    assert touched is False


def test_forbidden_repo_root_fails_before_lstat_or_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    touched = False

    def forbidden_access(*_args: object, **_kwargs: object) -> object:
        nonlocal touched
        touched = True
        raise AssertionError("filesystem must not be touched")

    monkeypatch.setattr(Path, "lstat", forbidden_access)
    monkeypatch.setattr(Path, "resolve", forbidden_access)

    for repo_root in (tmp_path / "Set03" / "repo", tmp_path / ".." / "repo"):
        with pytest.raises(ValueError):
            runner.run_set01_h7(
                Path("preregistration.yaml"),
                repo_root=repo_root,
            )
    assert touched is False


def test_repo_root_symlink_component_fails_closed(tmp_path: Path) -> None:
    target = tmp_path / "target"
    (target / "repo").mkdir(parents=True)
    linked = tmp_path / "linked"
    linked.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="symbolic link"):
        runner.run_set01_h7(Path("preregistration.yaml"), repo_root=linked / "repo")


def test_official_config_path_hash_and_raw_projection_fields_are_bound(tmp_path: Path) -> None:
    relative = runner._OFFICIAL_CONFIG_PATH
    config_path = tmp_path / relative
    config_path.parent.mkdir(parents=True)
    config_path.write_text("stage_id: drifted\n", encoding="utf-8")

    with pytest.raises(ValueError, match="SHA256"):
        runner._load_config(config_path, tmp_path)
    with pytest.raises(ValueError, match="official"):
        runner._load_config(tmp_path / "other.yaml", tmp_path)
    with pytest.raises(ValueError, match="raw projection fields"):
        runner._validate_raw_projection_fields(
            {"frozen_inputs": {"raw_projection_fields": ["measurement_id"]}}
        )


def test_official_config_loads_when_raw_projection_field_set_is_frozen() -> None:
    repo_root = Path(__file__).resolve().parents[6]

    config = runner._load_config(repo_root / runner._OFFICIAL_CONFIG_PATH, repo_root)

    assert set(config["frozen_inputs"]["raw_projection_fields"]) == set(
        runner.RAW_PROJECTION_FIELDS
    )


@pytest.mark.parametrize(
    "raw_fields",
    (
        [*runner.RAW_PROJECTION_FIELDS[:-1], runner.RAW_PROJECTION_FIELDS[0]],
        [*runner.RAW_PROJECTION_FIELDS, "unexpected"],
        [*runner.RAW_PROJECTION_FIELDS[:-1]],
        [*runner.RAW_PROJECTION_FIELDS[:-1], 1],
    ),
)
def test_raw_projection_field_set_rejects_duplicate_extra_missing_or_non_string(
    raw_fields: list[object],
) -> None:
    with pytest.raises(ValueError, match="raw projection fields"):
        runner._validate_raw_projection_fields(
            {"frozen_inputs": {"raw_projection_fields": raw_fields}}
        )


def _input_path_config() -> dict[str, object]:
    return {
        "frozen_inputs": {
            "bundle_manifest_path": "inputs/bundle.json",
            "truth_events_path": "inputs/truth.csv",
            "associations_path": "inputs/associations.csv",
            "metric_cache_path": "inputs/cache",
            "point_calibration_path": "inputs/calibration.json",
            "local_asset_receipt_path": "inputs/receipt.json",
            "h5_raw_projection_path": "inputs/h5_predictions.jsonl",
        }
    }


def _create_non_h5_inputs(tmp_path: Path) -> None:
    for relative in (
        "inputs/bundle.json",
        "inputs/truth.csv",
        "inputs/associations.csv",
        "inputs/calibration.json",
        "inputs/receipt.json",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"input\n")
    (tmp_path / "inputs/cache").mkdir(parents=True)


def _create_predecessor_evidence(
    tmp_path: Path,
) -> tuple[dict[str, object], dict[str, Path]]:
    config = _input_path_config()
    frozen_inputs = config["frozen_inputs"]
    assert isinstance(frozen_inputs, dict)
    frozen_inputs.update(
        {
            "h5_status": "not_admitted",
            "h6_status": "not_admitted",
            "retained_winner": "interval_ols_stage_isolated",
            "h5_candidate_grid_hash": "h5-grid",
            "h5_retained_winner_contract_hash": "h5-winner-contract",
        }
    )
    h6_config = b"schema_version: 1\n"
    h6_config_hash = hashlib.sha256(h6_config).hexdigest()
    payloads: dict[str, bytes] = {
        "h5_manifest_path": json.dumps(
            {
                "promotion_status": "not_admitted",
                "candidate_grid_hash": "h5-grid",
                "retained_winner_contract_hash": "h5-winner-contract",
                "retained_winner_candidate_id": "interval_ols_stage_isolated",
                "may_trigger_set03": False,
            },
            sort_keys=True,
        ).encode(),
        "h6_config_path": h6_config,
        "h6_manifest_path": json.dumps(
            {
                "promotion_status": "not_admitted",
                "configuration_hash": h6_config_hash,
                "retained_winner_candidate_id": "interval_ols_stage_isolated",
                "may_trigger_set03": False,
            },
            sort_keys=True,
        ).encode(),
        "h6_ledger_path": json.dumps(
            {
                "promotion_status": "not_admitted",
                "retained_winner_candidate_id": "interval_ols_stage_isolated",
                "may_trigger_set03": False,
            },
            sort_keys=True,
        ).encode(),
        "h6_preregistration_path": b"stage_id: utfpr_h6_physical_positive_scale_oof_v1\n",
        "h6_result_document_path": b"# Frozen H6 result\n",
        "h6_deterministic_receipt_path": b"{}\n",
    }
    paths: dict[str, Path] = {}
    for path_key, relative in _PREDECESSOR_PATHS.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads[path_key])
        paths[path_key] = path
        frozen_inputs[_PREDECESSOR_HASH_KEYS[path_key]] = hashlib.sha256(
            payloads[path_key]
        ).hexdigest()
    return config, paths


@pytest.mark.parametrize("path_key", tuple(_PREDECESSOR_PATHS))
def test_each_predecessor_artifact_is_safely_preflighted(tmp_path: Path, path_key: str) -> None:
    config, paths = _create_predecessor_evidence(tmp_path)
    _create_non_h5_inputs(tmp_path)
    (tmp_path / "inputs/h5_predictions.jsonl").write_bytes(b"prediction\n")
    paths[path_key].unlink()

    with pytest.raises(ValueError, match="regular file"):
        runner._allowed_paths(tmp_path, config)


@pytest.mark.parametrize("path_key", tuple(_PREDECESSOR_PATHS))
def test_each_predecessor_artifact_sha_is_bound(tmp_path: Path, path_key: str) -> None:
    config, paths = _create_predecessor_evidence(tmp_path)
    frozen_inputs = config["frozen_inputs"]
    assert isinstance(frozen_inputs, dict)
    paths[path_key].write_bytes(paths[path_key].read_bytes() + b"tampered\n")

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        runner._verify_predecessor_evidence(paths, frozen_inputs)


@pytest.mark.parametrize(
    ("path_key", "field", "drifted_value"),
    (
        ("h5_manifest_path", "promotion_status", "admitted"),
        ("h5_manifest_path", "candidate_grid_hash", "drifted"),
        ("h5_manifest_path", "retained_winner_contract_hash", "drifted"),
        ("h5_manifest_path", "retained_winner_candidate_id", "drifted"),
        ("h5_manifest_path", "may_trigger_set03", 0),
        ("h6_manifest_path", "promotion_status", "admitted"),
        ("h6_manifest_path", "configuration_hash", "drifted"),
        ("h6_manifest_path", "retained_winner_candidate_id", "drifted"),
        ("h6_manifest_path", "may_trigger_set03", 0),
        ("h6_ledger_path", "promotion_status", "admitted"),
        ("h6_ledger_path", "retained_winner_candidate_id", "drifted"),
        ("h6_ledger_path", "may_trigger_set03", 0),
    ),
)
def test_predecessor_semantic_drift_fails_after_matching_sha(
    tmp_path: Path,
    path_key: str,
    field: str,
    drifted_value: object,
) -> None:
    config, paths = _create_predecessor_evidence(tmp_path)
    frozen_inputs = config["frozen_inputs"]
    assert isinstance(frozen_inputs, dict)
    path = paths[path_key]
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    payload[field] = drifted_value
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    frozen_inputs[_PREDECESSOR_HASH_KEYS[path_key]] = hashlib.sha256(path.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="semantic mismatch"):
        runner._verify_predecessor_evidence(paths, frozen_inputs)


def test_h5_reference_path_missing_or_replaced_fails_closed(tmp_path: Path) -> None:
    config = _input_path_config()
    _create_non_h5_inputs(tmp_path)

    with pytest.raises(ValueError, match="regular file"):
        runner._allowed_paths(tmp_path, config)

    replacement = tmp_path / "replacement.jsonl"
    replacement.write_bytes(b"replacement\n")
    (tmp_path / "inputs/h5_predictions.jsonl").symlink_to(replacement)
    with pytest.raises(ValueError, match="symbolic link"):
        runner._allowed_paths(tmp_path, config)


def test_h5_reference_prediction_sha_is_verified_first(tmp_path: Path) -> None:
    reference = tmp_path / "h5_predictions.jsonl"
    reference.write_bytes(b"replaced\n")
    config = {
        "frozen_inputs": {
            "h5_reference_predictions_sha256": "0" * 64,
        }
    }

    with pytest.raises(ValueError, match="H5 reference predictions SHA256"):
        runner._verify_inputs(
            tmp_path,
            {"h5_raw_projection_path": reference},
            config,
        )


def test_manifest_source_commit_is_current_clean_implementation(tmp_path: Path) -> None:
    config_path = tmp_path / "preregistration.yaml"
    config_path.write_text("frozen: true\n", encoding="utf-8")
    config = {
        "frozen_inputs": {
            "queue": {"measurement_ids_hash": "queue"},
            "observation_cache_hash": "cache",
            "association_hash": "association",
            "truth_window_hash": "truth",
            "h5_status": "not_admitted",
            "h6_status": "not_admitted",
            "h5_rejudgment_forbidden": True,
            "h6_rejudgment_forbidden": True,
        },
        "candidate": {},
        "interval_protocol": {
            "projection_states": [],
            "interval_failure_categories": [],
        },
        "fold_protocol": {},
        "manifest_contract": {"required_fields": ["source_commit"]},
    }
    payloads = {
        "point_metrics.json": {"candidates": {H7_CANDIDATE_ID: {}}},
        "interval_diagnostics.json": {"metrics": {}},
        "fold_calibrations.json": {},
        "lineage_audit.json": {"raw_point_projection_hash": "raw"},
    }

    manifest = runner._manifest(
        repo_root=tmp_path,
        config=config,
        config_path=config_path,
        gate={"source_commit": "research-commit"},
        payloads=payloads,
        promotion={},
        output_hashes={},
        deterministic_receipt_sha256="receipt",
        provenance={"git_commit": "implementation-commit"},
    )

    assert manifest["source_commit"] == "implementation-commit"
    assert manifest["research_gate_source_commit"] == "research-commit"


def test_nonfinite_json_outputs_fail_closed() -> None:
    with pytest.raises(ValueError, match="Out of range float values"):
        runner._json_bytes({"value": float("nan")})
    with pytest.raises(ValueError, match="Out of range float values"):
        runner._jsonl(({"measurement_id": "m-1", "value": float("inf")},))


def test_uncertainty_failure_preserves_projected_point() -> None:
    samples = tuple(
        SignedAffineSample(f"{lane}-{index}", lane, raw, scale * raw)
        for lane, scale in (("1", 1.2), ("2", 0.8), ("3", 1.5))
        for index, raw in enumerate((10.0, 20.0))
    )
    calibration = fit_signed_lane_affine(samples)
    row = evaluation.OOFRow("m-1", "1", 10.0, None, 12.0)

    point = evaluation.evaluate_point_rows((row,), calibration)[0]

    assert point.projected_speed_kmh == pytest.approx(12.0)
    assert point.projection_count == 1
    with pytest.raises(evaluation.UncertaintyFailure):
        evaluation.evaluate_interval_for_projected_point(
            point,
            calibration,
            {0.5: 1.0, 0.9: 2.0},
        )


def test_nonfinite_interval_preserves_point_and_maps_unique_failure() -> None:
    samples = tuple(
        SignedAffineSample(f"{lane}-{index}", lane, raw, raw)
        for lane in ("1", "2", "3")
        for index, raw in enumerate((10.0, 20.0))
    )
    calibration = fit_signed_lane_affine(samples)
    point = evaluation.evaluate_point_rows(
        (evaluation.OOFRow("m-1", "1", 1e308, 1e308, 1e308),),
        calibration,
    )[0]

    projected = evaluation.evaluate_interval_for_projected_point(
        point,
        calibration,
        {0.5: 2.0, 0.9: 2.0},
    )
    event = runner._event_mapping(
        SimpleNamespace(measurement_id="m-1"),
        projected,
        validation_block="D0",
        interval_calibration_error=None,
    )

    assert projected.projected_speed_kmh == pytest.approx(1e308)
    assert projected.final_sigma_kmh == pytest.approx(1e308)
    assert projected.score == pytest.approx(0.0)
    assert projected.p50_upper_kmh is None
    assert projected.p90_upper_kmh is None
    assert event["point_status"] == "success"
    assert event["interval_status"] == "failed"
    assert event["interval_reason"] == "nonfinite_interval"
    runner._jsonl((event,))


def test_incomplete_point_bootstrap_is_unavailable() -> None:
    rows = tuple(
        {
            "validation_block": runner._BLOCKS[index % len(runner._BLOCKS)],
            "signed_error_kmh": None if index == 0 else 1.0,
        }
        for index in range(FIXED_DENOMINATOR)
    )

    result = runner._bootstrap(rows)

    assert result["status"] == "unavailable"
    assert result["reason"] == "point_incomplete"


def test_deterministic_receipt_and_atomic_required_file_publish(tmp_path: Path) -> None:
    first = {
        name: f"{name}\n".encode() for name in REQUIRED_OUTPUT_FILES if name != "manifest.json"
    }
    second = {name: bytes(payload) for name, payload in reversed(tuple(first.items()))}

    receipt = runner._determinism_receipt(first, second)

    assert receipt["computation_count"] == 2
    assert receipt["byte_identical"] is True
    assert receipt["first_output_hashes"] == receipt["second_output_hashes"]

    published = dict(first)
    published["manifest.json"] = b"{}\n"
    output = tmp_path / "published"
    runner._publish_bytes(output, published)
    assert sorted(path.name for path in output.iterdir()) == sorted(REQUIRED_OUTPUT_FILES)
    with pytest.raises(FileExistsError):
        runner._publish_bytes(output, published)
