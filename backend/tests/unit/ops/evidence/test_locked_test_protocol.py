from __future__ import annotations

import hashlib
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest
import yaml
from ops.evidence.core import canonical_hash

_PROFILES = (
    "baseline_regression",
    "kalman",
    "adaptive_fusion",
    "full",
)
_TEST_SETS = ("Set02", "Set04", "Set05")


def test_test_access_policy_defaults_blocked_and_requires_every_frozen_binding() -> None:
    from ops.evidence.locked_test_protocol import (
        AlgorithmFreezeContract,
        TestAccessPolicy,
        validate_test_access,
    )

    freeze = AlgorithmFreezeContract(**_algorithm_freeze_payload())

    assert TestAccessPolicy().state == "blocked"
    assert not validate_test_access(TestAccessPolicy(), freeze)
    with pytest.raises(ValueError, match="requires algorithm_freeze"):
        TestAccessPolicy(state="released")

    released = TestAccessPolicy(state="released", algorithm_freeze=freeze)
    assert validate_test_access(released, freeze)
    for binding in fields(freeze):
        replacement = "b" * (40 if binding.name == "git_commit" else 64)
        assert not validate_test_access(
            released,
            replace(freeze, **{binding.name: replacement}),
        )


def test_repository_policy_records_historical_set03_access_without_spending_gates() -> None:
    from ops.evidence.locked_test_protocol import LockedTestProtocol

    repo_root = Path(__file__).resolve().parents[5]
    protocol = LockedTestProtocol.from_yaml(
        repo_root / "data/tests/utfpr_locked_test_protocol_v1.yaml"
    )
    policy = protocol.test_access_policy

    assert policy.state == "blocked"
    assert policy.algorithm_freeze is None
    assert policy.historical_frozen_run_index_status == "historical"
    assert policy.historical_frozen_run_index_superseded_by == protocol.protocol_id
    assert policy.historical_full_dataset_access is True
    assert policy.exploratory_run_classification == "exploratory_pre_registration"
    assert policy.exploratory_run_ids == (
        "20260713T031525Z-59996c1ea606",
        "20260713T032414Z-a55443ab2263",
        "20260713T033229Z-e514e289a3a9",
        "20260712T215434Z-adaptive_fusion",
        "20260712T215435Z-baseline_regression",
        "20260712T215435Z-kalman",
        "20260712T215435Z-full",
    )
    assert (policy.g1, policy.g2, policy.c1) == (0, 0, 0)
    assert policy.metric_read_rule == "each_read_consumes_one"


def test_locked_test_protocol_loads_strict_versioned_contract(tmp_path: Path) -> None:
    from ops.evidence.locked_test_protocol import LockedTestProtocol

    contract = _complete_contract()
    path = _write_protocol(tmp_path, contract)

    protocol = LockedTestProtocol.from_yaml(path)

    assert protocol.schema_version == 1
    assert protocol.protocol_id == "utfpr_locked_test_v1"
    assert protocol.dataset_id == "utfpr"
    assert protocol.profiles == _PROFILES
    assert tuple(protocol.test_sets) == _TEST_SETS
    assert protocol.test_sets["Set02"].split == "test"
    assert protocol.test_sets["Set02"].eligible_truth_count == 120
    assert protocol.minimum_matched_per_set == 50
    assert protocol.minimum_total_matched == 300
    assert protocol.contract_sha256 == canonical_hash(contract)
    assert protocol.source_hash == hashlib.sha256(path.read_bytes()).hexdigest()
    assert protocol.source_path == path.resolve()


def test_blocked_schema_v1_protocol_accepts_legacy_sets_without_geometry_bindings(
    tmp_path: Path,
) -> None:
    from ops.evidence.locked_test_protocol import LockedTestProtocol

    contract = _complete_contract()
    contract["test_access_policy"]["state"] = "blocked"
    contract["test_access_policy"]["algorithm_freeze"] = None
    for set_contract in contract["test_sets"].values():
        set_contract.pop("geometry_bindings")

    protocol = LockedTestProtocol.from_yaml(_write_protocol(tmp_path, contract))

    assert all(item.geometry_bindings is None for item in protocol.test_sets.values())


def test_algorithm_freeze_receipt_loads_strict_external_contract(tmp_path: Path) -> None:
    from ops.evidence.locked_test_protocol import AlgorithmFreezeReceipt

    freeze = _algorithm_freeze_payload()
    payload = {
        "schema_version": 1,
        "algorithm_freeze": freeze,
        "algorithm_freeze_sha256": canonical_hash(freeze),
    }
    path = tmp_path / "algorithm_freeze_receipt.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    receipt = AlgorithmFreezeReceipt.from_yaml(
        path,
        expected_source_hash=source_hash,
    )

    assert asdict(receipt.algorithm_freeze) == freeze
    assert receipt.schema_version == 1
    assert receipt.algorithm_freeze_sha256 == canonical_hash(freeze)
    assert receipt.source_hash == source_hash
    assert receipt.source_path == path.resolve()


def test_algorithm_freeze_receipt_rejects_contract_hash_drift(tmp_path: Path) -> None:
    from ops.evidence.locked_test_protocol import AlgorithmFreezeReceipt

    path = tmp_path / "algorithm_freeze_receipt.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "algorithm_freeze": _algorithm_freeze_payload(),
                "algorithm_freeze_sha256": "f" * 64,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="algorithm_freeze_sha256 mismatch"):
        AlgorithmFreezeReceipt.from_yaml(path)


def test_locked_test_protocol_rejects_symlinked_source(tmp_path: Path) -> None:
    from ops.evidence.locked_test_protocol import LockedTestProtocol

    path = _write_protocol(tmp_path, _complete_contract())
    link = tmp_path / "linked_locked_test_protocol.yaml"
    link.symlink_to(path)

    with pytest.raises(ValueError, match="symbolic link"):
        LockedTestProtocol.from_yaml(
            link,
            expected_source_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
        )


def test_locked_test_preflight_accepts_only_fully_bound_state(tmp_path: Path) -> None:
    from ops.evidence.locked_test_protocol import (
        LockedTestProtocol,
        validate_locked_test_preflight,
    )

    protocol = LockedTestProtocol.from_yaml(_write_protocol(tmp_path, _complete_contract()))

    assert validate_locked_test_preflight(protocol, _matching_state(protocol)) == []


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("git_dirty",), True, "git_dirty=false"),
        (("parameters_frozen",), False, "frozen parameters"),
        (("algorithm_freeze",), None, "test access"),
        (("profiles",), list(reversed(_PROFILES)), "four fixed profiles"),
        (("sets", "Set04", "split"), "validation", "Set04 split"),
        (
            ("sets", "Set04", "eligible_cohort_frozen"),
            False,
            "Set04 eligible cohort is not frozen",
        ),
        (("sets", "Set04", "eligible_truth_count"), 999, "Set04 eligible truth count"),
        (
            ("sets", "Set04", "eligible_cohort_sha256"),
            "f" * 64,
            "Set04 eligible cohort hash",
        ),
        (
            ("sets", "Set04", "metric_admission_contract_hash"),
            "f" * 64,
            "Set04 metric admission contract hash",
        ),
        (
            ("sets", "Set04", "formal_protocol_hash"),
            "f" * 64,
            "Set04 formal protocol hash",
        ),
        (
            ("sets", "Set04", "statistical_protocol_hash"),
            "f" * 64,
            "Set04 statistical protocol hash",
        ),
        (
            ("sets", "Set04", "association_hash"),
            "f" * 64,
            "Set04 association hash",
        ),
        (
            ("sets", "Set04", "configuration_hash"),
            "f" * 64,
            "Set04 configuration hash",
        ),
        (("sets", "Set04", "matched_truth_count"), 49, "Set04 matched truth count"),
        (("contract_sha256",), "f" * 64, "contract hash"),
        (("source_hash",), "f" * 64, "source hash"),
    ],
)
def test_locked_test_preflight_rejects_gate_or_binding_drift(
    tmp_path: Path,
    path: tuple[str, ...],
    value: object,
    message: str,
) -> None:
    from ops.evidence.locked_test_protocol import (
        LockedTestProtocol,
        validate_locked_test_preflight,
    )

    protocol = LockedTestProtocol.from_yaml(_write_protocol(tmp_path, _complete_contract()))
    state = _matching_state(protocol)
    _replace(state, path, value)

    assert any(message in error for error in validate_locked_test_preflight(protocol, state))


def test_locked_test_preflight_requires_three_hundred_total_matches(tmp_path: Path) -> None:
    from ops.evidence.locked_test_protocol import (
        LockedTestProtocol,
        validate_locked_test_preflight,
    )

    protocol = LockedTestProtocol.from_yaml(_write_protocol(tmp_path, _complete_contract()))
    state = _matching_state(protocol)
    state["sets"]["Set05"]["matched_truth_count"] = 99

    assert "locked test requires at least 300 total matched truths" in (
        validate_locked_test_preflight(protocol, state)
    )


def test_locked_test_preflight_rejects_matches_above_frozen_eligible_cohort(
    tmp_path: Path,
) -> None:
    from ops.evidence.locked_test_protocol import (
        LockedTestProtocol,
        validate_locked_test_preflight,
    )

    protocol = LockedTestProtocol.from_yaml(_write_protocol(tmp_path, _complete_contract()))
    state = _matching_state(protocol)
    state["sets"]["Set02"]["matched_truth_count"] = 121

    assert "locked test preflight Set02 matched truth count exceeds eligible truth count" in (
        validate_locked_test_preflight(protocol, state)
    )


def test_locked_test_preflight_blocks_unresolved_contract_values(tmp_path: Path) -> None:
    from ops.evidence.locked_test_protocol import (
        LockedTestProtocol,
        validate_locked_test_preflight,
    )

    contract = _complete_contract()
    set_contract = contract["test_sets"]["Set02"]
    set_contract["eligible_cohort"] = {"truth_count": None, "sha256": None}
    set_contract["bindings"] = {
        "formal_protocol_hash": None,
        "statistical_protocol_hash": None,
        "association_hash": None,
        "configuration_hash": None,
    }
    protocol = LockedTestProtocol.from_yaml(_write_protocol(tmp_path, contract))

    errors = validate_locked_test_preflight(protocol, _matching_state(protocol))

    assert "locked test protocol is missing Set02 eligible truth count" in errors
    assert "locked test protocol is missing Set02 eligible cohort hash" in errors
    assert "locked test protocol is missing Set02 formal protocol hash" in errors
    assert "locked test protocol is missing Set02 statistical protocol hash" in errors
    assert "locked test protocol is missing Set02 association hash" in errors
    assert "locked test protocol is missing Set02 configuration hash" in errors


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("schema_version",), 2, "schema_version"),
        (("dataset_id",), "other", "dataset_id"),
        (("profiles",), list(reversed(_PROFILES)), "four fixed profiles"),
        (("acceptance", "minimum_matched_per_set"), 49, "minimum_matched_per_set"),
        (("acceptance", "minimum_total_matched"), 299, "minimum_total_matched"),
        (("preflight_gates", "require_hash_match"), False, "require_hash_match"),
        (("metric_admission_contract_hash",), "A" * 64, "metric_admission_contract_hash"),
    ],
)
def test_locked_test_protocol_rejects_policy_drift(
    tmp_path: Path,
    path: tuple[str, ...],
    value: object,
    message: str,
) -> None:
    from ops.evidence.locked_test_protocol import LockedTestProtocol

    contract = _complete_contract()
    _replace(contract, path, value)

    with pytest.raises(ValueError, match=message):
        LockedTestProtocol.from_yaml(_write_protocol(tmp_path, contract))


def test_locked_test_protocol_rejects_test_set_drift(tmp_path: Path) -> None:
    from ops.evidence.locked_test_protocol import LockedTestProtocol

    contract = _complete_contract()
    contract["test_sets"].pop("Set05")

    with pytest.raises(ValueError, match="test sets"):
        LockedTestProtocol.from_yaml(_write_protocol(tmp_path, contract))


def test_released_protocol_requires_explicit_set02a_set02b_geometry_mapping(
    tmp_path: Path,
) -> None:
    from ops.evidence.locked_test_protocol import LockedTestProtocol

    contract = _complete_contract()
    contract["test_sets"]["Set02"]["geometry_bindings"] = None

    with pytest.raises(ValueError, match="Set02 geometry bindings must declare Set02a and Set02b"):
        LockedTestProtocol.from_yaml(_write_protocol(tmp_path, contract))


def test_locked_test_protocol_rejects_unknown_fields(tmp_path: Path) -> None:
    from ops.evidence.locked_test_protocol import LockedTestProtocol

    contract = _complete_contract()
    contract["unexpected"] = True

    with pytest.raises(ValueError, match="unexpected fields"):
        LockedTestProtocol.from_yaml(_write_protocol(tmp_path, contract))


def test_locked_test_protocol_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    from ops.evidence.locked_test_protocol import LockedTestProtocol

    path = _write_protocol(tmp_path, _complete_contract())
    path.write_text(
        path.read_text(encoding="utf-8") + "contract_sha256: duplicate\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate YAML key"):
        LockedTestProtocol.from_yaml(path)


def test_repository_locked_test_protocol_blocks_until_inputs_are_frozen() -> None:
    from ops.evidence.locked_test_protocol import (
        LockedTestProtocol,
        validate_locked_test_preflight,
    )

    repo_root = Path(__file__).resolve().parents[5]
    protocol = LockedTestProtocol.from_yaml(
        repo_root / "data/tests/utfpr_locked_test_protocol_v1.yaml"
    )

    errors = validate_locked_test_preflight(protocol, _matching_state(protocol))

    admission_path = repo_root / "data/tests/utfpr_set03_metric_admission.yaml"
    assert (
        protocol.metric_admission_contract_hash
        == hashlib.sha256(admission_path.read_bytes()).hexdigest()
    )
    assert "locked test preflight requires released matching test access policy" in errors
    for set_id in _TEST_SETS:
        assert f"locked test protocol is missing {set_id} eligible truth count" in errors
        assert f"locked test protocol is missing {set_id} eligible cohort hash" in errors
        assert f"locked test protocol is missing {set_id} formal protocol hash" in errors
        assert f"locked test protocol is missing {set_id} statistical protocol hash" in errors
        assert f"locked test protocol is missing {set_id} association hash" in errors
        assert f"locked test protocol is missing {set_id} configuration hash" in errors
        assert f"locked test protocol is missing {set_id} geometry bindings" in errors


def _write_protocol(tmp_path: Path, contract: dict[str, object]) -> Path:
    payload = {
        "locked_test_contract": contract,
        "contract_sha256": canonical_hash(contract),
    }
    path = tmp_path / "utfpr_locked_test_protocol_v1.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _complete_contract() -> dict[str, object]:
    test_sets: dict[str, object] = {}
    for index, set_id in enumerate(_TEST_SETS, start=1):
        geometry_parts = ("Set02a", "Set02b") if set_id == "Set02" else (set_id,)
        test_sets[set_id] = {
            "split": "test",
            "geometry_bindings": {
                part: _hash(f"{part}:geometry") for part in geometry_parts
            },
            "eligible_cohort": {
                "truth_count": 110 + index * 10,
                "sha256": _hash(f"{set_id}:eligible"),
            },
            "bindings": {
                "formal_protocol_hash": _hash(f"{set_id}:formal"),
                "statistical_protocol_hash": _hash(f"{set_id}:statistics"),
                "association_hash": _hash(f"{set_id}:association"),
                "configuration_hash": _hash(f"{set_id}:configuration"),
            },
        }
    return {
        "schema_version": 1,
        "protocol_id": "utfpr_locked_test_v1",
        "dataset_id": "utfpr",
        "profiles": list(_PROFILES),
        "test_sets": test_sets,
        "metric_admission_contract_hash": _hash("metric-admission"),
        "test_access_policy": {
            "state": "released",
            "algorithm_freeze": _algorithm_freeze_payload(),
            "historical_frozen_run_index": {
                "path": "data/tests/frozen_run_index.yaml",
                "status": "historical",
                "superseded_by": "utfpr_locked_test_v1",
            },
            "set03_access_ledger": {
                "historical_full_dataset_access": True,
                "exploratory_run_classification": "exploratory_pre_registration",
                "exploratory_run_ids": [],
                "g1": 0,
                "g2": 0,
                "c1": 0,
                "metric_read_rule": "each_read_consumes_one",
            },
        },
        "acceptance": {
            "minimum_matched_per_set": 50,
            "minimum_total_matched": 300,
        },
        "preflight_gates": {
            "require_clean_repository": True,
            "require_hash_match": True,
            "require_parameters_frozen": True,
            "require_eligible_cohort_frozen": True,
            "require_test_access_authorized": True,
        },
    }


def _matching_state(protocol: object) -> dict[str, object]:
    state_sets: dict[str, object] = {}
    for set_id, set_contract in protocol.test_sets.items():
        state_sets[set_id] = {
            "split": set_contract.split,
            "eligible_truth_count": set_contract.eligible_truth_count or 120,
            "eligible_cohort_sha256": set_contract.eligible_cohort_sha256
            or _hash(f"{set_id}:runtime-eligible"),
            "eligible_cohort_frozen": True,
            "matched_truth_count": 100,
            "metric_admission_contract_hash": protocol.metric_admission_contract_hash,
            "formal_protocol_hash": set_contract.formal_protocol_hash
            or _hash(f"{set_id}:runtime-formal"),
            "statistical_protocol_hash": set_contract.statistical_protocol_hash
            or _hash(f"{set_id}:runtime-statistics"),
            "association_hash": set_contract.association_hash
            or _hash(f"{set_id}:runtime-association"),
            "configuration_hash": set_contract.configuration_hash
            or _hash(f"{set_id}:runtime-configuration"),
            "geometry_bindings": set_contract.geometry_bindings
            or {
                part: _hash(f"{part}:runtime-geometry")
                for part in (("Set02a", "Set02b") if set_id == "Set02" else (set_id,))
            },
        }
    return {
        "git_dirty": False,
        "parameters_frozen": True,
        "test_access_authorized": True,
        "algorithm_freeze": protocol.test_access_policy.algorithm_freeze,
        "contract_sha256": protocol.contract_sha256,
        "source_hash": protocol.source_hash,
        "profiles": list(_PROFILES),
        "sets": state_sets,
    }


def _replace(payload: dict[str, object], path: tuple[str, ...], value: object) -> None:
    container = payload
    for key in path[:-1]:
        container = container[key]
    container[path[-1]] = value


def _hash(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _algorithm_freeze_payload() -> dict[str, str]:
    return {
        "point_estimator_hash": _hash("point-estimator"),
        "interval_calibration_hash": _hash("interval-calibration"),
        "association_hash": _hash("association"),
        "statistical_protocol_hash": _hash("statistics"),
        "git_commit": "a" * 40,
        "dependency_lock_hash": _hash("lock"),
        "model_weights_hash": _hash("model"),
        "geometry_hash": _hash("geometry"),
        "observation_cache_hash": _hash("cache"),
    }
