from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml
from ops.evidence.core import canonical_hash

_LANES_SHA256 = "e7e6703458a154ce4f0d6aa89f9ea981e64ee881432aa71b5a5bdf3048046e0b"
_MATRIX_SHA256 = "ed184dc3c3cf13586e1f8bd17cdc2ee7b427f2e466c5d2c69e0f334127728986"


def _hash(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _asset(
    asset_id: str,
    file_id: str,
    size_bytes: int,
    drive_md5: str,
) -> dict[str, object]:
    return {
        "asset_id": asset_id,
        "file_id": file_id,
        "size_bytes": size_bytes,
        "drive_md5": drive_md5,
    }


def _contract_payload() -> dict[str, object]:
    return {
        "schema_version": 1,
        "protocol_id": "utfpr_locked_interval_execution_v1",
        "dataset_id": "utfpr",
        "run_id": "utfpr-locked-interval-test-v1",
        "output_path": "data/outputs/evidence/utfpr/locked_interval_test_v1",
        "output_policy": "atomic_no_replace",
        "readiness": {
            "protocol_contract_sha256": (
                "9ca743002eb1de3ecbd3ca6a2ef99c2616b201ce55bdef22f628c6b48461129c"
            ),
            "protocol_source_sha256": (
                "36e0fa12bb323b90e82cac6441879dc6b03b43e84caef962e41f918741cc81a5"
            ),
        },
        "pre_access_receipt": {
            "path": "data/outputs/evidence/utfpr/locked_test/pre_access_freeze_v2.yaml",
            "policy": "recompute_and_verify_on_current_clean_commit_before_first_access",
        },
        "pre_access_readiness_report": {
            "path": "data/outputs/evidence/utfpr/locked_test/pre_access_readiness_v2.json",
            "policy": "recompute_and_verify_on_current_clean_commit_before_first_access",
        },
        "candidate": {
            "set03_config_path": "data/tests/utfpr_set03_interval_ols_candidate_v1.yaml",
            "set03_config_sha256": (
                "ca7ed584468299cec45bab451119a3fa5a04ac5f2395168d3e25fd63f8769256"
            ),
            "set01_candidate_metrics_sha256": (
                "fcb83f5262ab621a73c127b08ecb845f60eb9a0f25674269ab8472820cb83c40"
            ),
            "set03_interval_calibration_sha256": (
                "5486c9cdeede0c6cc4a53cadbcbf6725d0233c1d44f37f8f8b1caeba6b06417a"
            ),
        },
        "config_hashes": {
            "thesis_datasets_sha256": (
                "beb22b31d0bd8f25382edb98b3fbc7b112c3a011fe416726b26d769723e26031"
            ),
            "utfpr_evidence_sha256": (
                "bce7e28d097fe282bc4831e3b0e2a7c3615ff2a9b152492a39f2132095364bf2"
            ),
            "public_geometry_sha256": (
                "1b37a62eccc3694c9ecb5450969dfc523c3a55a9676bbf0197473eb24a1059f3"
            ),
            "metric_projection_sha256": (
                "3317901c87239b5bdced2516dd749b39c1cf05d42daf7269ab3f675585e84cbc"
            ),
        },
        "metric_projection": {
            "source_path": "data/tests/utfpr_metric_observation_cache_v1.yaml",
            "source_raw_sha256": (
                "3317901c87239b5bdced2516dd749b39c1cf05d42daf7269ab3f675585e84cbc"
            ),
            "parameters": {
                "contact_point_mode": "bbox_inset",
                "vertical_inset_ratio": 0.0,
                "base_sigma_ratio": 0.025,
                "minimum_sigma_px": 1.0,
                "projection_contract_hash": (
                    "2d16860a2ccb7ad50a092f5d00dd0d3c3fd01e0b387eb298f5338eaddf5d32bc"
                ),
                "metric_observation_projection_hashes": {
                    "Set02": ("9991e02822b14f5e3bea0b69242c3d548f0ea2c69695cbfae1bbb53e5f3139ac"),
                    "Set04": ("e85b0f547745f73bd78d6a45678bcf022fc1095048f3f9937fe0eef9852abf7b"),
                    "Set05": ("202766503b9f9e00ba73ec11464e6d65c603ddda976425361ac0512ba2b8a280"),
                },
            },
        },
        "model": {
            "name": "yolo11n.pt",
            "sha256": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
        },
        "test_sets": {
            "Set02": {
                "video": _asset(
                    "Set02_video01.h264",
                    "1VLA-zGKn7RNltJlBCtCMUBJkq5Hy6iaW",
                    953_948_160,
                    "d9f1351a5de33b9ed864aa30f8632f67",
                ),
                "xml": _asset(
                    "Set02_video01.xml",
                    "19h9-A2VXJ0umjpvUoflsR_ilo_shIRoy",
                    46_648,
                    "054caa13af8aa92f9eb07341f1c15306",
                ),
            },
            "Set04": {
                "video": _asset(
                    "Set04_video01.h264",
                    "1_uMleL5CzJjSi8AxfUNit5XaYZQMGB6G",
                    1_563_146_240,
                    "651b4de6807c5dee042abaae1142a926",
                ),
                "xml": _asset(
                    "Set04_video01.xml",
                    "1BoBrY1YqzPxjU_GDia5VjiRAvoJu8xDh",
                    73_890,
                    "eaaf79f0e49f3c5e8830a5ff7852b41e",
                ),
            },
            "Set05": {
                "video": _asset(
                    "Set05_video01.h264",
                    "1A7tl4BpDA35dXPYamEX-wxXCYDpCAE3-",
                    2_568_030_827,
                    "dc68f2cd1905ef1ea4ea49a55d001344",
                ),
                "xml": _asset(
                    "Set05_video01.xml",
                    "1t8fiEiwA0pLayGSYrmjwCoo7SSsjHaAc",
                    184_566,
                    "76ca3c429f0a1f06c13d0bddac048969",
                ),
            },
        },
        "geometry": {
            "Set02": {
                "verified_partitions": ["Set02a", "Set02b"],
                "projection_partition": "Set02a",
                "selection_rule": "byte_identical_assets_lexicographic_first",
                "partitions": {
                    "Set02a": {
                        "lanes_sha256": _LANES_SHA256,
                        "matrix_sha256": _MATRIX_SHA256,
                    },
                    "Set02b": {
                        "lanes_sha256": _LANES_SHA256,
                        "matrix_sha256": _MATRIX_SHA256,
                    },
                },
            },
            "Set04": {
                "verified_partitions": ["Set04"],
                "projection_partition": "Set04",
                "selection_rule": "single_verified_partition",
                "partitions": {
                    "Set04": {
                        "lanes_sha256": _LANES_SHA256,
                        "matrix_sha256": _MATRIX_SHA256,
                    }
                },
            },
            "Set05": {
                "verified_partitions": ["Set05"],
                "projection_partition": "Set05",
                "selection_rule": "single_verified_partition",
                "partitions": {
                    "Set05": {
                        "lanes_sha256": _LANES_SHA256,
                        "matrix_sha256": _MATRIX_SHA256,
                    }
                },
            },
        },
        "evaluation": {
            "primary_method": "interval_ols",
            "comparator": "baseline_regression",
        },
        "acceptance": {
            "minimum_matched_per_set": 50,
            "minimum_total_matched": 300,
            "primary_must_not_reduce_fixed_denominator_coverage": True,
            "test_result_selection_or_retuning": "forbidden",
            "voided_attempts_are_retained": True,
        },
        "structure": {
            "lane_source": "unique_non_null_v2_observation_lane",
            "min_samples": 8,
            "min_span_s": 0.4,
            "min_frame_coverage": 0.5,
            "max_source_frame_gap": 20,
            "fixed_denominator": "all_structure_eligible_events",
            "missing_prediction_policy": "rejection_or_failure_not_denominator_removal",
        },
        "statistics": {
            "point_metrics": [
                "mae_kmh",
                "rmse_kmh",
                "median_absolute_error_kmh",
                "p95_absolute_error_kmh",
                "signed_bias_kmh",
                "within_3_kmh",
                "within_5_kmh",
                "within_10_kmh",
                "fixed_denominator_coverage",
            ],
            "interval_metrics": [
                "p50_coverage",
                "p90_coverage",
                "mean_interval_width_kmh",
                "uncertainty_to_rmse_ratio",
            ],
            "uncertainty_levels": [0.5, 0.9],
            "calibration_split": "Set03",
            "calibration_disclosure": "same_split_diagnostic_for_locked_test_application",
            "block_seconds": 60,
            "block_summary": "macro_average",
            "stratification_dimensions": ["test_set", "lane_id", "distance", "track_age"],
            "cluster_bootstrap_iterations": 10_000,
            "cluster_bootstrap_seed": 0,
            "report_sample_count_for_every_metric": True,
        },
    }


def _write_contract(tmp_path: Path, contract: dict[str, object]) -> Path:
    payload = {
        "locked_interval_execution": contract,
        "contract_sha256": canonical_hash(contract),
    }
    path = tmp_path / "locked-interval-execution.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _load_contract(path: Path) -> object:
    try:
        from ops.evidence.utfpr.locked_test.execution_contract import (
            LockedIntervalExecutionContract,
        )
    except ModuleNotFoundError as exc:
        raise AssertionError("locked interval execution contract is not implemented") from exc
    return LockedIntervalExecutionContract.from_yaml(path)


def test_locked_interval_execution_contract_has_stable_golden_digest() -> None:
    contract = _contract_payload()
    reordered = dict(reversed(tuple(contract.items())))

    assert canonical_hash(contract) == (
        "1a1c212421190d7605af8653ef20c98d23f52cb7f87ee5fe8786e6b7d71550e6"
    )
    assert canonical_hash(reordered) == (
        "1a1c212421190d7605af8653ef20c98d23f52cb7f87ee5fe8786e6b7d71550e6"
    )


def test_locked_interval_execution_contract_loads_complete_frozen_chain(tmp_path: Path) -> None:
    path = _write_contract(tmp_path, _contract_payload())

    contract = _load_contract(path)

    assert contract.run_id == "utfpr-locked-interval-test-v1"
    assert contract.output_path == Path("data/outputs/evidence/utfpr/locked_interval_test_v1")
    assert contract.readiness_protocol_source_sha256.startswith("36e0fa12")
    assert contract.pre_access_receipt_path == Path(
        "data/outputs/evidence/utfpr/locked_test/pre_access_freeze_v2.yaml"
    )
    assert (
        contract.pre_access_policy
        == "recompute_and_verify_on_current_clean_commit_before_first_access"
    )
    assert contract.candidate_config_sha256.startswith("ca7ed584")
    assert contract.set01_candidate_metrics_sha256.startswith("fcb83f52")
    assert contract.set03_interval_calibration_sha256.startswith("5486c9cd")
    assert contract.model_name == "yolo11n.pt"
    assert contract.test_sets["Set02"]["video"].size_bytes == 953_948_160
    assert contract.test_sets["Set02"]["video"].file_id.startswith("1VLA-")
    assert contract.geometry["Set02"].projection_partition == "Set02a"
    assert contract.geometry["Set02"].verified_partitions == ("Set02a", "Set02b")
    assert contract.metric_projection["contact_point_mode"] == "bbox_inset"
    assert contract.primary_method == "interval_ols"
    assert contract.comparator == "baseline_regression"
    assert contract.minimum_matched_per_set == 50
    assert contract.minimum_total_matched == 300
    assert contract.output_policy == "atomic_no_replace"
    assert contract.source_hash == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("evaluation", "primary_method", "interval_huber", "evaluation"),
        ("acceptance", "minimum_total_matched", 299, "acceptance"),
        ("structure", "min_samples", 7, "structure"),
        ("statistics", "block_seconds", 30, "statistics"),
    ],
)
def test_locked_interval_execution_contract_rejects_frozen_value_drift(
    tmp_path: Path,
    section: str,
    field: str,
    value: object,
    message: str,
) -> None:
    contract = _contract_payload()
    nested = contract[section]
    assert isinstance(nested, dict)
    nested[field] = value

    with pytest.raises(ValueError, match=message):
        _load_contract(_write_contract(tmp_path, contract))


def test_locked_interval_execution_contract_rejects_extra_and_duplicate_fields(
    tmp_path: Path,
) -> None:
    contract = _contract_payload()
    contract["unexpected"] = True

    with pytest.raises(ValueError, match="unexpected"):
        _load_contract(_write_contract(tmp_path, contract))

    path = _write_contract(tmp_path, _contract_payload())
    path.write_text(
        path.read_text(encoding="utf-8") + "contract_sha256: duplicate\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate YAML key"):
        _load_contract(path)


def test_locked_interval_execution_contract_rejects_geometry_or_projection_drift(
    tmp_path: Path,
) -> None:
    contract = _contract_payload()
    geometry = contract["geometry"]
    assert isinstance(geometry, dict)
    set02 = geometry["Set02"]
    assert isinstance(set02, dict)
    partitions = set02["partitions"]
    assert isinstance(partitions, dict)
    set02b = partitions["Set02b"]
    assert isinstance(set02b, dict)
    set02b["lanes_sha256"] = _hash("different-lanes")

    with pytest.raises(ValueError, match="Set02.*byte-identical"):
        _load_contract(_write_contract(tmp_path, contract))

    contract = _contract_payload()
    projection = contract["metric_projection"]
    assert isinstance(projection, dict)
    parameters = projection["parameters"]
    assert isinstance(parameters, dict)
    parameters["base_sigma_ratio"] = 0.05

    with pytest.raises(ValueError, match="metric projection"):
        _load_contract(_write_contract(tmp_path, contract))

    contract = _contract_payload()
    projection = contract["metric_projection"]
    assert isinstance(projection, dict)
    parameters = projection["parameters"]
    assert isinstance(parameters, dict)
    projection_hashes = parameters["metric_observation_projection_hashes"]
    assert isinstance(projection_hashes, dict)
    projection_hashes["Set04"] = _hash("other-Set04-projection")

    with pytest.raises(ValueError, match="metric projection"):
        _load_contract(_write_contract(tmp_path, contract))


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("readiness", "protocol_contract_sha256", _hash("other-readiness-contract")),
        ("readiness", "protocol_source_sha256", _hash("other-readiness-source")),
        ("candidate", "set03_config_path", "data/tests/other-candidate.yaml"),
        ("candidate", "set03_config_sha256", _hash("other-candidate")),
        ("candidate", "set01_candidate_metrics_sha256", _hash("other-metrics")),
        ("candidate", "set03_interval_calibration_sha256", _hash("other-calibration")),
        ("config_hashes", "thesis_datasets_sha256", _hash("other-thesis")),
        ("config_hashes", "utfpr_evidence_sha256", _hash("other-utfpr")),
        ("config_hashes", "public_geometry_sha256", _hash("other-public")),
        ("model", "sha256", _hash("other-model")),
    ],
)
def test_locked_interval_execution_contract_rejects_resealed_anchor_drift(
    tmp_path: Path,
    section: str,
    field: str,
    value: object,
) -> None:
    contract = _contract_payload()
    nested = contract[section]
    assert isinstance(nested, dict)
    nested[field] = value

    with pytest.raises(ValueError, match=section.replace("_", " ")):
        _load_contract(_write_contract(tmp_path, contract))


@pytest.mark.parametrize("set_id", ["Set02", "Set04", "Set05"])
@pytest.mark.parametrize("role", ["video", "xml"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("file_id", "other-drive-file"),
        ("size_bytes", 1),
        ("drive_md5", "0" * 32),
    ],
)
def test_locked_interval_execution_contract_rejects_resealed_asset_drift(
    tmp_path: Path,
    set_id: str,
    role: str,
    field: str,
    value: object,
) -> None:
    contract = _contract_payload()
    test_sets = contract["test_sets"]
    assert isinstance(test_sets, dict)
    assets = test_sets[set_id]
    assert isinstance(assets, dict)
    binding = assets[role]
    assert isinstance(binding, dict)
    binding[field] = value

    with pytest.raises(ValueError, match=f"{set_id} {role}"):
        _load_contract(_write_contract(tmp_path, contract))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("output_path", "data/outputs/evidence/utfpr/other"),
        ("output_path", "/tmp/locked-interval-result"),
        ("output_policy", "replace_existing"),
    ],
)
def test_locked_interval_execution_contract_rejects_resealed_output_drift(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    contract = _contract_payload()
    contract[field] = value

    with pytest.raises(ValueError, match=field):
        _load_contract(_write_contract(tmp_path, contract))
