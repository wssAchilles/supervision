from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from domain.speed.evidence import AssociationStatus, SpeedGroundTruthEvent
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr import tuning_run
from ops.evidence.utfpr.trial_core import (
    UTFPRBaseTrialArtifact,
    UTFPRBaseTrialRecord,
    UTFPRSet01TrialSourceSpec,
    UTFPRTrialSourceHashes,
)
from ops.evidence.utfpr.tuning import build_nested_folds, tuning_protocol_payload
from ops.evidence.utfpr.tuning_run import evaluation as tuning_evaluation
from ops.evidence.utfpr.tuning_run import runner as tuning_runner
from ops.evidence.utfpr.tuning_run.contracts import (
    Set01TuningRunConfig,
    calibration_candidates,
)
from ops.evidence.utfpr.tuning_run.manifest import load_tuning_manifest

build_stage_one_ledger = tuning_run.build_stage_one_ledger
stage_one_candidates = tuning_run.stage_one_candidates


def test_tuning_run_api_does_not_expose_stage_one_alias() -> None:
    assert not hasattr(tuning_run, "run_set01_stage_one")


def test_stage_one_candidate_space_is_exact_and_bounded() -> None:
    candidates = stage_one_candidates()

    assert [candidate.candidate_id for candidate in candidates] == [
        "bbox_bottom-huber-gap15",
        "bbox_bottom-huber-gap20",
        "bbox_bottom-ols-gap15",
        "bbox_bottom-ols-gap20",
        "cached-huber-gap15",
        "cached-huber-gap20",
        "cached-ols-gap15",
        "cached-ols-gap20",
    ]
    assert {candidate.definition.baseline_scalar_config for candidate in candidates} == {
        (
            ("contact_point_mode", "cached"),
            ("max_frame_gap", 15),
            ("method", "ols"),
        )
    }
    assert max(candidate.definition.complexity for candidate in candidates) == 3


def test_calibration_candidate_space_adds_one_hash_stable_affine_candidate() -> None:
    candidates = calibration_candidates()
    old_hashes = {
        "global": "257b71d15726cff4c10658e1ec8df51fb849dc671b9d87bfef1cdf5d133d5524",
        "per_lane_0": "7ec072528de002061c5ac7a3616da0813082cfef8fa11b873b9c72e4e36f75f4",
        "per_lane_2": "18b1b0d556ff377a7574088a85c5f6c62db18e7df1a4f5bdc02b67dc17be84ce",
        "per_lane_5": "a01da469215240e44d69e88920332f839d820d44fe7f3fc86b1023d2e6af35e8",
        "per_lane_10": "0c173a592e3d52bfcad248ad9339ec94d903b21674ce1e7a3f0d78e957b3b6bb",
        "per_lane_20": "096401a666133d546978ea31ac98d7bdfd5996bd7daef9808d3e091e5842f741",
    }

    assert len(candidates) == 7
    assert len(candidates) <= tuning_protocol_payload()["search_budget"]["max_candidates_per_stage"]
    assert {
        candidate.candidate_id: candidate.definition.config_hash for candidate in candidates[:-1]
    } == old_hashes
    affine = candidates[-1]
    assert affine.candidate_id == "per_lane_affine"
    assert affine.mode.value == "per_lane_affine"
    assert affine.definition.config_hash == (
        "c8a760fd60d9a2fa036c4e88e023d06696bc1e44f2d3d28973d6f8a8d2942ff9"
    )
    json.dumps(
        {
            "candidate_id": affine.candidate_id,
            "mode": affine.mode.value,
            "shrinkage_strength": affine.shrinkage_strength,
            "scalar_config": dict(affine.definition.scalar_config),
            "config_hash": affine.definition.config_hash,
        },
        sort_keys=True,
        allow_nan=False,
    )


def test_stage_one_ledger_separates_selection_knobs_from_effective_config() -> None:
    truths = tuple(_truths())
    records = _candidate_records(truths)

    ledger = build_stage_one_ledger(_candidate_artifacts(records), truths)

    by_id = {row["candidate_id"]: row for row in ledger["candidate_space"]}
    for candidate in stage_one_candidates():
        row = by_id[candidate.candidate_id]
        assert set(row["scalar_config"]) == {
            "contact_point_mode",
            "max_frame_gap",
            "method",
        }
        assert row["effective_config"] == candidate.config.scalar_config
        assert row["effective_configuration_hash"] == candidate.config.configuration_hash


def test_stage_one_ledger_applies_global_admission_before_inner_selection() -> None:
    truths = tuple(_truths())
    records = _candidate_records(truths)

    ledger = build_stage_one_ledger(
        _candidate_artifacts(records),
        truths,
    )

    assert ledger["global_admission"] == {
        "minimum_usable_per_block": 10,
        "admitted_candidate_ids": [
            "bbox_bottom-huber-gap20",
            "bbox_bottom-ols-gap20",
            "cached-huber-gap20",
            "cached-ols-gap20",
        ],
        "ineligible_candidate_ids": [
            "bbox_bottom-huber-gap15",
            "bbox_bottom-ols-gap15",
            "cached-huber-gap15",
            "cached-ols-gap15",
        ],
    }
    assert ledger["final_selection"]["candidate_id"] == "bbox_bottom-ols-gap20"
    assert ledger["final_selection"]["best_candidate_id"] == "bbox_bottom-huber-gap20"
    assert {row["selection"]["candidate_id"] for row in ledger["inner_selections"]} <= {
        "bbox_bottom-huber-gap20",
        "bbox_bottom-ols-gap20",
        "cached-huber-gap20",
        "cached-ols-gap20",
    }
    assert all(row["n_measurements"] >= 10 for row in ledger["nested_outer_results"])


def test_stage_one_ledger_uses_fixed_eligible_and_associated_denominators() -> None:
    truths = tuple(_truths())
    records = _candidate_records(truths)
    for candidate_id, candidate_rows in records.items():
        d0_records = list(candidate_rows)
        d0_records[0] = _record(
            truths[0],
            predicted_speed_kmh=None,
            association_status=AssociationStatus.UNMATCHED,
        )
        d0_records[1] = _record(truths[1], predicted_speed_kmh=None)
        records[candidate_id] = tuple(d0_records)
    ledger = build_stage_one_ledger(
        _candidate_artifacts(records),
        truths,
    )

    d0 = next(
        row
        for row in ledger["outer_results"]
        if row["candidate_id"] == "bbox_bottom-ols-gap20" and row["validation_block"] == "D0"
    )
    assert d0["n_measurements"] == 10
    assert d0["conditional_coverage"] == pytest.approx(10 / 11)
    assert d0["end_to_end_coverage"] == pytest.approx(10 / 12)


def test_stage_one_ledger_is_deterministic_for_mapping_and_record_order() -> None:
    truths = tuple(_truths())
    records = _candidate_records(truths)

    original = build_stage_one_ledger(
        _candidate_artifacts(records),
        truths,
    )
    artifacts = _candidate_artifacts(records)
    repeated = build_stage_one_ledger(
        dict(reversed(tuple(artifacts.items()))),
        tuple(reversed(truths)),
    )

    assert canonical_hash(original) == canonical_hash(repeated)


def test_stage_one_ledger_rejects_candidate_specific_association_drift() -> None:
    truths = tuple(_truths())
    records = _candidate_records(truths)
    candidate_id = "bbox_bottom-ols-gap20"
    changed = list(records[candidate_id])
    changed[0] = _record(
        truths[0],
        predicted_speed_kmh=None,
        association_status=AssociationStatus.UNMATCHED,
    )
    records[candidate_id] = tuple(changed)

    with pytest.raises(ValueError, match="association identity"):
        build_stage_one_ledger(
            _candidate_artifacts(records),
            truths,
        )


def test_set01_tuning_adds_leak_free_lane_calibration_and_final_scale() -> None:
    truths = tuple(_truths())
    records = _candidate_records(truths)
    winner = "bbox_bottom-ols-gap20"
    truth_by_id = {truth.measurement_id: truth for truth in truths}
    for candidate_id, candidate_rows in records.items():
        if candidate_id == winner or not candidate_id.endswith("gap20"):
            continue
        records[candidate_id] = tuple(
            _record(
                truth_by_id[row.measurement_id],
                predicted_speed_kmh=(truth_by_id[row.measurement_id].gt_speed_kmh + 8.0),
            )
            for row in candidate_rows
        )
    calibrated_rows = []
    lane_prediction_scale = {"1": 0.9, "2": 1.0, "3": 1.1}
    for truth in truths:
        assert truth.lane_id is not None
        calibrated_rows.append(
            _record(
                truth,
                predicted_speed_kmh=(truth.gt_speed_kmh * lane_prediction_scale[truth.lane_id]),
            )
        )
    records[winner] = tuple(calibrated_rows)

    ledger = tuning_run.build_set01_tuning_ledger(
        _candidate_artifacts(records),
        truths,
    )

    assert ledger["final_selection"]["candidate_id"] == winner
    nested = ledger["nested_calibration"]
    assert nested["summary"] == pytest.approx(
        {
            "n_measurements": 48,
            "mae_kmh": 0.0,
            "rmse_kmh": 0.0,
            "bias_kmh": 0.0,
        },
        abs=1e-12,
    )
    assert {row["calibration_selection"]["candidate_id"] for row in nested["outer_folds"]} == {
        "per_lane_0"
    }
    for row in nested["outer_folds"]:
        expected_ids = sorted(
            truth.measurement_id
            for truth in truths
            if truth.measurement_id.split(":", 1)[0] in row["training_blocks"]
        )
        assert row["training_measurement_count"] == len(expected_ids)
        assert row["training_measurement_ids_hash"] == canonical_hash(expected_ids)

    final = ledger["final_calibration"]
    assert final["selection"]["candidate_id"] == "per_lane_0"
    assert final["fit"]["global_scale"] == pytest.approx(150 / 151)
    assert final["fit"]["lane_scales"] == pytest.approx({"1": 1 / 0.9, "2": 1.0, "3": 1 / 1.1})
    assert final["fit"]["lane_sample_counts"] == {"1": 16, "2": 16, "3": 16}


def test_set01_nested_selection_can_choose_per_lane_affine_calibration() -> None:
    truths = tuple(_affine_truths())
    records = _candidate_records(truths)
    winner = "bbox_bottom-ols-gap20"
    truth_by_id = {truth.measurement_id: truth for truth in truths}
    for candidate_id, candidate_rows in records.items():
        if candidate_id == winner or not candidate_id.endswith("gap20"):
            continue
        records[candidate_id] = tuple(
            _record(
                truth_by_id[row.measurement_id],
                predicted_speed_kmh=(truth_by_id[row.measurement_id].gt_speed_kmh + 8.0),
            )
            for row in candidate_rows
        )
    lane_affines = {
        "1": (1.12, 2.5),
        "2": (0.88, 4.0),
        "3": (1.05, -1.5),
    }
    records[winner] = tuple(
        _record(
            truth,
            predicted_speed_kmh=(
                (truth.gt_speed_kmh - lane_affines[truth.lane_id][1])
                / lane_affines[truth.lane_id][0]
            ),
        )
        for truth in truths
        if truth.lane_id is not None
    )

    ledger = tuning_run.build_set01_tuning_ledger(
        _candidate_artifacts(records),
        truths,
    )

    assert ledger["final_selection"]["candidate_id"] == winner
    nested = ledger["nested_calibration"]
    assert nested["summary"] == pytest.approx(
        {
            "n_measurements": 48,
            "mae_kmh": 0.0,
            "rmse_kmh": 0.0,
            "bias_kmh": 0.0,
        },
        abs=1e-10,
    )
    assert {row["calibration_selection"]["candidate_id"] for row in nested["outer_folds"]} == {
        "per_lane_affine"
    }
    final = ledger["final_calibration"]
    assert final["selection"]["candidate_id"] == "per_lane_affine"
    assert final["fit"]["mode"] == "per_lane_affine"
    fitted_affines = final["fit"]["lane_affines"]
    assert set(fitted_affines) == set(lane_affines)
    for lane_id, (slope, offset) in lane_affines.items():
        assert fitted_affines[lane_id] == pytest.approx({"slope": slope, "offset": offset})
    assert final["fit"]["lane_affine_fallbacks"] == {}
    json.dumps(ledger["calibration_space"], sort_keys=True, allow_nan=False)


def test_affine_fold_ledger_records_zero_training_lane_fallback() -> None:
    truths = tuple(
        replace(truth, lane_id="4") if truth.measurement_id == "D0:00" else truth
        for truth in _affine_truths()
    )
    records = _candidate_records(truths)["bbox_bottom-ols-gap20"]
    candidate = next(
        candidate
        for candidate in calibration_candidates()
        if candidate.candidate_id == "per_lane_affine"
    )

    fitted, _ = tuning_evaluation._fit_calibration(
        candidate,
        records,
        {truth.measurement_id: truth for truth in truths},
        fold=build_nested_folds()[0],
    )
    fit_mapping = tuning_evaluation._calibration_fit_mapping(fitted)

    assert fit_mapping["lane_sample_counts"]["4"] == 0
    assert fit_mapping["lane_affine_fallbacks"]["4"] == "fewer_than_two_samples"
    assert fit_mapping["lane_affines"]["4"] == pytest.approx(
        {"slope": fitted.global_scale, "offset": 0.0}
    )
    validation_record = next(record for record in records if record.measurement_id == "D0:00")
    assert validation_record.predicted_speed_kmh is not None
    assert fitted.apply(validation_record.predicted_speed_kmh, "4") == pytest.approx(
        validation_record.predicted_speed_kmh * fitted.global_scale
    )


def test_stage_one_ledger_rejects_candidate_source_hash_drift() -> None:
    truths = tuple(_truths())
    sources = _candidate_source_hashes()
    sources["cached-ols-gap20"] = {**sources["cached-ols-gap20"], "matrix_sha256": "b" * 64}

    with pytest.raises(ValueError, match="source hashes"):
        build_stage_one_ledger(
            _candidate_artifacts(
                _candidate_records(truths),
                source_hashes=sources,
            ),
            truths,
        )


def test_stage_one_ledger_rejects_records_not_bound_to_manifest_hash() -> None:
    truths = tuple(_truths())
    artifacts = _candidate_artifacts(_candidate_records(truths))
    candidate_id = "bbox_bottom-ols-gap20"
    artifact = artifacts[candidate_id]
    changed = list(artifact.records)
    assert changed[0].predicted_speed_kmh is not None
    changed[0] = replace(
        changed[0],
        predicted_speed_kmh=changed[0].predicted_speed_kmh + 100.0,
    )
    artifacts[candidate_id] = UTFPRBaseTrialArtifact(
        records=tuple(changed),
        manifest=artifact.manifest,
    )

    with pytest.raises(ValueError, match="records hash"):
        build_stage_one_ledger(artifacts, truths)


def test_stage_one_ledger_rejects_usable_prediction_without_lane() -> None:
    truths = tuple(_truths())
    records = _candidate_records(truths)
    candidate_id = "bbox_bottom-ols-gap20"
    changed = list(records[candidate_id])
    changed[0] = replace(changed[0], observed_lane_id=None)
    records[candidate_id] = tuple(changed)

    with pytest.raises(ValueError, match="require observed lanes"):
        build_stage_one_ledger(_candidate_artifacts(records), truths)


def test_runner_reloads_all_candidate_artifacts_before_evaluation_and_publish(
    tmp_path,
    monkeypatch,
) -> None:
    source_hashes = UTFPRTrialSourceHashes.from_mapping(
        next(iter(_candidate_source_hashes().values()))
    )
    inputs = SimpleNamespace(truths=(object(),), source_hashes=source_hashes)
    loaded: dict[str, UTFPRBaseTrialArtifact] = {}
    reload_calls: list[tuple[str, str]] = []
    ledger_built = False

    monkeypatch.setattr(tuning_runner, "load_set01_trial_inputs", lambda _spec: inputs)
    monkeypatch.setattr(
        tuning_runner,
        "build_set01_base_trial",
        lambda _inputs, config: SimpleNamespace(config=config),
    )

    def fake_write(candidate_dir, _build):
        return hashlib.sha256(candidate_dir.name.encode("ascii")).hexdigest()

    def fake_load(candidate_dir, *, expected_artifact_hash):
        if candidate_dir.name in loaded:
            assert ledger_built
        reload_calls.append((candidate_dir.name, expected_artifact_hash))
        artifact = UTFPRBaseTrialArtifact(
            records=(),
            manifest={"artifact_hash": expected_artifact_hash},
        )
        loaded[candidate_dir.name] = artifact
        return artifact

    def fake_ledger(candidate_artifacts, _truths):
        nonlocal ledger_built
        assert candidate_artifacts == loaded
        ledger_built = True
        artifact_hashes = {
            candidate_id: artifact.manifest["artifact_hash"]
            for candidate_id, artifact in candidate_artifacts.items()
        }
        return {
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "split": "dev",
            "calibration_space_hash": "a" * 64,
            "candidate_space_hash": "b" * 64,
            "tuning_protocol_hash": "c" * 64,
            "source_hashes": source_hashes.to_mapping(),
            "candidate_artifact_hashes": artifact_hashes,
            "candidate_space": [
                {
                    "candidate_id": "bbox_bottom-ols-gap20",
                    "scalar_config": {
                        "contact_point_mode": "bbox_bottom",
                        "max_frame_gap": 20,
                        "method": "ols",
                    },
                    "effective_config": {
                        "contact_point_mode": "bbox_bottom",
                        "max_frame_gap": 20,
                        "method": "ols",
                    },
                    "config_hash": "d" * 64,
                    "effective_configuration_hash": "e" * 64,
                }
            ],
            "calibration_space": [
                {
                    "candidate_id": "per_lane_affine",
                    "scalar_config": {
                        "mode": "per_lane_affine",
                        "shrinkage_strength": 0.0,
                    },
                    "config_hash": "f" * 64,
                }
            ],
            "final_selection": {"candidate_id": "bbox_bottom-ols-gap20"},
            "final_calibration": {
                "selection": {"candidate_id": "per_lane_affine"},
                "training_measurement_count": 48,
                "training_measurement_ids_hash": "9" * 64,
                "fit": {
                    "mode": "per_lane_affine",
                    "global_scale": 1.0,
                    "lane_scales": {},
                    "lane_sample_counts": {"1": 16, "2": 16, "3": 16},
                    "sample_count": 48,
                    "shrinkage_strength": 0.0,
                    "lane_affines": {
                        "1": {"slope": 0.97, "offset": 4.9},
                        "2": {"slope": 0.95, "offset": 3.8},
                        "3": {"slope": 1.01, "offset": -0.4},
                    },
                    "lane_affine_fallbacks": {},
                },
            },
        }

    monkeypatch.setattr(tuning_runner, "write_base_trial_artifact", fake_write)
    monkeypatch.setattr(tuning_runner, "load_base_trial_artifact", fake_load)
    monkeypatch.setattr(tuning_runner, "build_set01_tuning_ledger", fake_ledger)
    monkeypatch.setattr(
        tuning_runner,
        "repository_provenance",
        lambda *_args, **_kwargs: {"git_commit": "d" * 40},
    )
    output_dir = tmp_path / "run"

    tuning_runner.run_set01_tuning(
        _run_config(tmp_path),
        output_dir,
        repo_root=tmp_path,
    )

    expected_ids = [candidate.candidate_id for candidate in stage_one_candidates()]
    assert [candidate_id for candidate_id, _ in reload_calls] == expected_ids * 2
    assert all(
        artifact_hash == hashlib.sha256(candidate_id.encode("ascii")).hexdigest()
        for candidate_id, artifact_hash in reload_calls
    )
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert load_tuning_manifest(output_dir / "manifest.json") == manifest
    assert manifest["selected_candidate_id"] == "bbox_bottom-ols-gap20"
    assert manifest["selected_calibration_id"] == "per_lane_affine"
    point_path = output_dir / manifest["point_calibration_path"]
    point_source = point_path.read_bytes()
    point_calibration = json.loads(point_source)
    assert manifest["point_calibration_sha256"] == hashlib.sha256(point_source).hexdigest()
    assert manifest["point_calibration_hash"] == point_calibration["artifact_hash"]
    assert point_calibration["fit_source"] == {
        "set_id": "Set01",
        "split": "dev",
        "ledger_sha256": manifest["ledger_sha256"],
        "ledger_hash": manifest["ledger_hash"],
        "run_config_sha256": "8" * 64,
        "tuning_protocol_sha256": "7" * 64,
        "tuning_protocol_hash": "c" * 64,
        "observation_cache_hash": "5" * 64,
        "lanes_sha256": "3" * 64,
        "matrix_sha256": "4" * 64,
    }


def test_point_calibration_artifact_is_deterministic_and_set01_only() -> None:
    ledger = _point_calibration_ledger()
    source_hashes = UTFPRTrialSourceHashes.from_mapping(ledger["source_hashes"])
    ledger_bytes = tuning_runner._json_bytes(ledger)

    first = tuning_runner.build_point_calibration_artifact(
        ledger,
        _run_config(Path("/tmp")),
        source_hashes,
        ledger_sha256=hashlib.sha256(ledger_bytes).hexdigest(),
        ledger_hash=canonical_hash(ledger),
    )
    second = tuning_runner.build_point_calibration_artifact(
        dict(reversed(tuple(ledger.items()))),
        _run_config(Path("/tmp")),
        source_hashes,
        ledger_sha256=hashlib.sha256(ledger_bytes).hexdigest(),
        ledger_hash=canonical_hash(ledger),
    )

    assert tuning_runner._json_bytes(first) == tuning_runner._json_bytes(second)
    assert set(first) == {
        "schema_version",
        "artifact_kind",
        "dataset_id",
        "fit_source",
        "selection",
        "fit",
        "application",
        "artifact_hash",
    }
    assert first["schema_version"] == 1
    assert first["artifact_kind"] == "utfpr_point_calibration"
    assert first["dataset_id"] == "utfpr"
    assert first["application"] == {
        "stage": "post_profile_speed_estimation_pre_metrics_and_interval_calibration",
        "scope": "all_speed_experiment_profiles",
        "apply_once": True,
        "contact_point_mode": "bbox_bottom",
        "transform": "per_lane_speed_affine",
    }
    assert first["selection"] == {
        "structure": {
            "candidate_id": "bbox_bottom-ols-gap20",
            "config": {
                "contact_point_mode": "bbox_bottom",
                "max_frame_gap": 20,
                "method": "ols",
            },
            "config_hash": "7" * 64,
            "effective_config": {
                "contact_point_mode": "bbox_bottom",
                "max_frame_gap": 20,
                "method": "ols",
            },
            "effective_configuration_hash": "4" * 64,
        },
        "calibration": {
            "candidate_id": "per_lane_affine",
            "config": {
                "mode": "per_lane_affine",
                "shrinkage_strength": 0.0,
            },
            "config_hash": "5" * 64,
        },
        "training_measurement_count": 48,
        "training_measurement_ids_hash": "6" * 64,
    }
    encoded = json.dumps(first, sort_keys=True)
    assert "Set03" not in encoded
    assert "profile" not in first
    assert "profile" not in first["fit_source"]
    assert "profile" not in first["selection"]
    without_hash = dict(first)
    artifact_hash = without_hash.pop("artifact_hash")
    assert artifact_hash == canonical_hash(without_hash)


def test_point_calibration_artifact_preserves_affine_fit_exactly() -> None:
    ledger = _point_calibration_ledger()
    source_hashes = UTFPRTrialSourceHashes.from_mapping(ledger["source_hashes"])

    artifact = tuning_runner.build_point_calibration_artifact(
        ledger,
        _run_config(Path("/tmp")),
        source_hashes,
        ledger_sha256="a" * 64,
        ledger_hash="b" * 64,
    )

    assert artifact["fit"] == ledger["final_calibration"]["fit"]
    assert artifact["fit"]["lane_affines"] == {
        "1": {"slope": 0.97, "offset": 4.9},
        "2": {"slope": 0.95, "offset": 3.8},
        "3": {"slope": 1.01, "offset": -0.4},
    }


@pytest.mark.parametrize("drift", ["candidate_id", "config_mode", "fit_mode"])
def test_point_calibration_builder_rejects_non_affine_selection(drift: str) -> None:
    ledger = _point_calibration_ledger()
    if drift == "candidate_id":
        ledger["calibration_space"][0]["candidate_id"] = "per_lane_0"
        ledger["final_calibration"]["selection"]["candidate_id"] = "per_lane_0"
    elif drift == "config_mode":
        ledger["calibration_space"][0]["scalar_config"]["mode"] = "shrunk_per_lane"
    else:
        ledger["final_calibration"]["fit"]["mode"] = "shrunk_per_lane"
    source_hashes = UTFPRTrialSourceHashes.from_mapping(ledger["source_hashes"])

    with pytest.raises(ValueError, match="per_lane_affine"):
        tuning_runner.build_point_calibration_artifact(
            ledger,
            _run_config(Path("/tmp")),
            source_hashes,
            ledger_sha256="a" * 64,
            ledger_hash="b" * 64,
        )


def test_point_calibration_loader_rejects_tampering_and_schema_drift(tmp_path) -> None:
    ledger = _point_calibration_ledger()
    source_hashes = UTFPRTrialSourceHashes.from_mapping(ledger["source_hashes"])
    artifact = tuning_runner.build_point_calibration_artifact(
        ledger,
        _run_config(tmp_path),
        source_hashes,
        ledger_sha256="a" * 64,
        ledger_hash="b" * 64,
    )
    path = tmp_path / "point_calibration.json"
    source = tuning_runner._json_bytes(artifact)
    path.write_bytes(source)

    loaded = tuning_runner.load_point_calibration_artifact(
        path,
        expected_sha256=hashlib.sha256(source).hexdigest(),
        expected_artifact_hash=artifact["artifact_hash"],
    )
    assert loaded == artifact

    path.write_bytes(source.replace(b'"Set01"', b'"Set00"'))
    with pytest.raises(ValueError, match="SHA256"):
        tuning_runner.load_point_calibration_artifact(
            path,
            expected_sha256=hashlib.sha256(source).hexdigest(),
            expected_artifact_hash=artifact["artifact_hash"],
        )

    drifted = dict(artifact)
    drifted["profile"] = "full"
    drifted_without_hash = dict(drifted)
    drifted_without_hash.pop("artifact_hash")
    drifted["artifact_hash"] = canonical_hash(drifted_without_hash)
    drifted_source = tuning_runner._json_bytes(drifted)
    path.write_bytes(drifted_source)
    with pytest.raises(ValueError, match="fields differ"):
        tuning_runner.load_point_calibration_artifact(
            path,
            expected_sha256=hashlib.sha256(drifted_source).hexdigest(),
            expected_artifact_hash=drifted["artifact_hash"],
        )


@pytest.mark.parametrize(
    "drift",
    [
        "nan_slope",
        "infinite_offset",
        "missing_offset",
        "wrong_lane",
        "zero_slope",
        "negative_slope",
        "count_mismatch",
        "negative_count",
        "boolean_count",
        "non_affine_candidate",
        "non_affine_config",
        "non_affine_fit",
        "lane_scales_present",
    ],
)
def test_point_calibration_loader_rejects_rehashed_invalid_affine_fit(
    tmp_path,
    drift: str,
) -> None:
    artifact = _point_calibration_artifact(tmp_path)
    _drift_point_calibration(artifact, drift)
    source = _write_rehashed_point_calibration(tmp_path, artifact)

    with pytest.raises(ValueError):
        tuning_runner.load_point_calibration_artifact(
            tmp_path / "point_calibration.json",
            expected_sha256=hashlib.sha256(source).hexdigest(),
            expected_artifact_hash=artifact["artifact_hash"],
        )


@pytest.mark.parametrize(
    "drift",
    [
        "fallback_unknown_lane",
        "fallback_invalid_reason",
        "fallback_count_semantics",
        "fallback_affine_semantics",
        "missing_sparse_fallback",
    ],
)
def test_point_calibration_loader_rejects_rehashed_invalid_fallback(
    tmp_path,
    drift: str,
) -> None:
    artifact = _point_calibration_artifact(tmp_path)
    _drift_point_calibration(artifact, drift)
    source = _write_rehashed_point_calibration(tmp_path, artifact)

    with pytest.raises(ValueError):
        tuning_runner.load_point_calibration_artifact(
            tmp_path / "point_calibration.json",
            expected_sha256=hashlib.sha256(source).hexdigest(),
            expected_artifact_hash=artifact["artifact_hash"],
        )


def test_runner_loader_failure_leaves_no_published_or_staging_output(
    tmp_path,
    monkeypatch,
) -> None:
    source_hashes = UTFPRTrialSourceHashes.from_mapping(
        next(iter(_candidate_source_hashes().values()))
    )
    inputs = SimpleNamespace(truths=(object(),), source_hashes=source_hashes)
    monkeypatch.setattr(tuning_runner, "load_set01_trial_inputs", lambda _spec: inputs)
    monkeypatch.setattr(
        tuning_runner,
        "build_set01_base_trial",
        lambda _inputs, config: SimpleNamespace(config=config),
    )
    monkeypatch.setattr(
        tuning_runner,
        "write_base_trial_artifact",
        lambda *_args: "a" * 64,
    )
    monkeypatch.setattr(
        tuning_runner,
        "load_base_trial_artifact",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("tampered")),
    )
    output_dir = tmp_path / "run"

    with pytest.raises(ValueError, match="tampered"):
        tuning_runner.run_set01_tuning(
            _run_config(tmp_path),
            output_dir,
            repo_root=tmp_path,
        )

    assert not output_dir.exists()
    assert not tuple(tmp_path.glob(".run.*"))


def test_runner_never_overwrites_existing_output(tmp_path, monkeypatch) -> None:
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    monkeypatch.setattr(
        tuning_runner,
        "load_set01_trial_inputs",
        lambda _spec: pytest.fail("input loading must not run"),
    )

    with pytest.raises(FileExistsError):
        tuning_runner.run_set01_tuning(
            _run_config(tmp_path),
            output_dir,
            repo_root=tmp_path,
        )


def _truths() -> Iterable[SpeedGroundTruthEvent]:
    block_seconds = (10.0, 70.0, 130.0, 190.0)
    for block_index, midpoint_s in enumerate(block_seconds):
        frame_index = round(midpoint_s * 30.15)
        for item_index in range(12):
            lane_id = str(item_index % 3 + 1)
            yield SpeedGroundTruthEvent(
                dataset_id="utfpr",
                clip="clip",
                camera_id="utfpr_set01",
                measurement_id=f"D{block_index}:{item_index:02d}",
                measurement_line="utfpr_annotation_window",
                lane_id=lane_id,
                frame_index=frame_index,
                frame_start=frame_index,
                frame_end=frame_index,
                class_name="vehicle",
                gt_speed_kmh=50.0,
                source="utfpr_inductive_loop",
                confidence=1.0,
                eligible_group="Set01",
            )


def _affine_truths() -> Iterable[SpeedGroundTruthEvent]:
    for truth in _truths():
        block_index = int(truth.measurement_id[1])
        item_index = int(truth.measurement_id.split(":", 1)[1])
        yield replace(
            truth,
            gt_speed_kmh=35.0 + 4.0 * block_index + 1.5 * item_index,
        )


def _candidate_records(
    truths: tuple[SpeedGroundTruthEvent, ...],
) -> dict[str, tuple[UTFPRBaseTrialRecord, ...]]:
    result: dict[str, tuple[UTFPRBaseTrialRecord, ...]] = {}
    block_errors = {
        "bbox_bottom-huber-gap20": (1.5, 2.5, 1.5, 2.5),
        "bbox_bottom-ols-gap20": (2.1, 2.1, 2.1, 2.1),
        "cached-huber-gap20": (4.5, 4.5, 4.5, 4.5),
        "cached-ols-gap20": (5.0, 5.0, 5.0, 5.0),
    }
    for candidate in stage_one_candidates():
        errors = block_errors.get(candidate.candidate_id, (2.0, 2.0, 2.0, 2.0))
        rows = []
        for truth in truths:
            block_index = int(truth.measurement_id[1])
            item_index = int(truth.measurement_id.split(":")[1])
            predicted = truth.gt_speed_kmh + errors[block_index]
            if candidate.config.max_frame_gap == 15 and block_index == 3 and item_index >= 6:
                predicted = None
            rows.append(_record(truth, predicted_speed_kmh=predicted))
        result[candidate.candidate_id] = tuple(rows)
    return result


def _record(
    truth: SpeedGroundTruthEvent,
    *,
    predicted_speed_kmh: float | None,
    association_status: AssociationStatus = AssociationStatus.ASSOCIATED,
) -> UTFPRBaseTrialRecord:
    assert truth.frame_start is not None
    assert truth.frame_end is not None
    return UTFPRBaseTrialRecord(
        dataset_id="utfpr",
        clip="clip",
        camera_id="utfpr_set01",
        measurement_id=truth.measurement_id,
        measurement_line="utfpr_annotation_window",
        eligible_group="Set01",
        class_name="vehicle",
        frame_start=truth.frame_start,
        frame_end=truth.frame_end,
        tracker_id=1 if association_status is AssociationStatus.ASSOCIATED else None,
        association_status=association_status,
        association_exclusion_reason=(
            None if association_status is AssociationStatus.ASSOCIATED else "no_spatial_match"
        ),
        observed_lane_id=(
            truth.lane_id if association_status is AssociationStatus.ASSOCIATED else None
        ),
        predicted_speed_kmh=predicted_speed_kmh,
        sample_count=8 if predicted_speed_kmh is not None else 0,
        span_s=0.5 if predicted_speed_kmh is not None else 0.0,
        frame_coverage=1.0 if predicted_speed_kmh is not None else 0.0,
        missing_frame_count=0 if predicted_speed_kmh is not None else 1,
        maximum_frame_gap=0 if predicted_speed_kmh is not None else 1,
        residual_rms_m=0.1 if predicted_speed_kmh is not None else None,
        estimation_exclusion_reason=(
            "insufficient_samples"
            if predicted_speed_kmh is None and association_status is AssociationStatus.ASSOCIATED
            else None
        ),
    )


def _candidate_artifacts(
    records: dict[str, tuple[UTFPRBaseTrialRecord, ...]],
    *,
    source_hashes: dict[str, dict[str, str]] | None = None,
) -> dict[str, UTFPRBaseTrialArtifact]:
    sources = source_hashes or _candidate_source_hashes()
    result: dict[str, UTFPRBaseTrialArtifact] = {}
    for candidate in stage_one_candidates():
        candidate_records = records[candidate.candidate_id]
        manifest_without_hash: dict[str, object] = {
            "schema_version": 1,
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "split": "dev",
            "configuration_hash": candidate.config.configuration_hash,
            "scalar_config": candidate.config.scalar_config,
            "source_hashes": sources[candidate.candidate_id],
            "eligible_truth_count": len(candidate_records),
            "record_count": len(candidate_records),
            "projected_observation_count": len(candidate_records),
            "outside_lane_observation_count": 0,
            "ambiguous_lane_observation_count": 0,
            "records_sha256": "7" * 64,
            "records_hash": canonical_hash([record.to_mapping() for record in candidate_records]),
        }
        result[candidate.candidate_id] = UTFPRBaseTrialArtifact(
            records=candidate_records,
            manifest={
                **manifest_without_hash,
                "artifact_hash": canonical_hash(manifest_without_hash),
            },
        )
    return result


def _candidate_source_hashes() -> dict[str, dict[str, str]]:
    source = {
        "association_artifact_hash": "1" * 64,
        "bundle_manifest_sha256": "2" * 64,
        "lanes_sha256": "3" * 64,
        "matrix_sha256": "4" * 64,
        "observation_cache_hash": "5" * 64,
        "truth_events_sha256": "6" * 64,
    }
    return {candidate.candidate_id: dict(source) for candidate in stage_one_candidates()}


def _run_config(root) -> Set01TuningRunConfig:
    source_hashes = UTFPRTrialSourceHashes.from_mapping(
        next(iter(_candidate_source_hashes().values()))
    )
    return Set01TuningRunConfig(
        source_spec=UTFPRSet01TrialSourceSpec(
            bundle_dir=root / "bundle",
            lanes_path=root / "lanes.xml",
            matrix_path=root / "matrix.txt",
            bundle_manifest_sha256=source_hashes.bundle_manifest_sha256,
            lanes_sha256=source_hashes.lanes_sha256,
            matrix_sha256=source_hashes.matrix_sha256,
        ),
        expected_source_hashes=source_hashes,
        eligible_truth_count=1,
        protocol_path=root / "protocol.yaml",
        protocol_sha256="7" * 64,
        config_sha256="8" * 64,
        geometry_asset_group="utfpr_official_set03_geometry",
    )


def _point_calibration_ledger() -> dict[str, object]:
    fit: dict[str, object] = {
        "mode": "per_lane_affine",
        "global_scale": 1.0,
        "lane_scales": {},
        "lane_sample_counts": {"1": 16, "2": 16, "3": 16},
        "sample_count": 48,
        "shrinkage_strength": 0.0,
        "lane_affines": {
            "1": {"slope": 0.97, "offset": 4.9},
            "2": {"slope": 0.95, "offset": 3.8},
            "3": {"slope": 1.01, "offset": -0.4},
        },
        "lane_affine_fallbacks": {},
    }
    calibration_id = "per_lane_affine"
    calibration_config = {
        "mode": "per_lane_affine",
        "shrinkage_strength": 0.0,
    }
    return {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "candidate_space_hash": "1" * 64,
        "calibration_space_hash": "2" * 64,
        "tuning_protocol_hash": "3" * 64,
        "source_hashes": next(iter(_candidate_source_hashes().values())),
        "candidate_space": [
            {
                "candidate_id": "bbox_bottom-ols-gap20",
                "scalar_config": {
                    "contact_point_mode": "bbox_bottom",
                    "max_frame_gap": 20,
                    "method": "ols",
                },
                "effective_config": {
                    "contact_point_mode": "bbox_bottom",
                    "max_frame_gap": 20,
                    "method": "ols",
                },
                "config_hash": "7" * 64,
                "effective_configuration_hash": "4" * 64,
            }
        ],
        "calibration_space": [
            {
                "candidate_id": calibration_id,
                "scalar_config": calibration_config,
                "config_hash": "5" * 64,
            }
        ],
        "final_selection": {"candidate_id": "bbox_bottom-ols-gap20"},
        "final_calibration": {
            "selection": {"candidate_id": calibration_id},
            "training_measurement_count": 48,
            "training_measurement_ids_hash": "6" * 64,
            "fit": fit,
        },
    }


def _point_calibration_artifact(root: Path) -> dict[str, object]:
    ledger = _point_calibration_ledger()
    source_hashes = UTFPRTrialSourceHashes.from_mapping(ledger["source_hashes"])
    return tuning_runner.build_point_calibration_artifact(
        ledger,
        _run_config(root),
        source_hashes,
        ledger_sha256="a" * 64,
        ledger_hash="b" * 64,
    )


def _write_rehashed_point_calibration(root: Path, artifact: dict[str, object]) -> bytes:
    without_hash = dict(artifact)
    without_hash.pop("artifact_hash")
    artifact["artifact_hash"] = canonical_hash(without_hash)
    source = tuning_runner._json_bytes(artifact)
    (root / "point_calibration.json").write_bytes(source)
    return source


def _drift_point_calibration(artifact: dict[str, object], drift: str) -> None:
    fit = artifact["fit"]
    selection = artifact["selection"]
    assert isinstance(fit, dict)
    assert isinstance(selection, dict)
    calibration = selection["calibration"]
    affines = fit["lane_affines"]
    counts = fit["lane_sample_counts"]
    fallbacks = fit["lane_affine_fallbacks"]
    assert isinstance(calibration, dict)
    assert isinstance(affines, dict)
    assert isinstance(counts, dict)
    assert isinstance(fallbacks, dict)

    if drift == "nan_slope":
        affines["1"]["slope"] = float("nan")
    elif drift == "infinite_offset":
        affines["1"]["offset"] = float("inf")
    elif drift == "missing_offset":
        affines["1"].pop("offset")
    elif drift == "wrong_lane":
        affines["4"] = affines.pop("3")
    elif drift == "zero_slope":
        affines["1"]["slope"] = 0.0
    elif drift == "negative_slope":
        affines["1"]["slope"] = -1.0
    elif drift == "count_mismatch":
        fit["sample_count"] = 47
    elif drift == "negative_count":
        counts["1"] = -1
    elif drift == "boolean_count":
        counts["1"] = True
    elif drift == "non_affine_candidate":
        calibration["candidate_id"] = "per_lane_0"
    elif drift == "non_affine_config":
        calibration["config"]["mode"] = "shrunk_per_lane"
    elif drift == "non_affine_fit":
        fit["mode"] = "shrunk_per_lane"
    elif drift == "lane_scales_present":
        fit["lane_scales"] = {"1": 1.0}
    elif drift == "fallback_unknown_lane":
        fallbacks["4"] = "fewer_than_two_samples"
    elif drift == "fallback_invalid_reason":
        fallbacks["1"] = "unknown"
    elif drift == "fallback_count_semantics":
        fallbacks["1"] = "fewer_than_two_samples"
    elif drift in {"fallback_affine_semantics", "missing_sparse_fallback"}:
        counts["1"] = 1
        fit["sample_count"] = 33
        selection["training_measurement_count"] = 33
        if drift == "fallback_affine_semantics":
            fallbacks["1"] = "fewer_than_two_samples"
    else:
        raise AssertionError(f"unknown drift: {drift}")
