from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr import tuning
from ops.evidence.utfpr.tuning import (
    SET01_BLOCKS,
    CandidateDefinition,
    InnerFold,
    OuterFold,
    TrialFoldResult,
    TrialSearchSpace,
    assign_set01_block,
    build_nested_folds,
    is_training_event_for_fold,
    measurement_midpoint_s,
    select_candidate,
    select_inner_candidate,
    should_purge_training_event,
    tuning_protocol_payload,
)

_BASELINE_CONFIG = {"contact_inset": 0.04, "huber_delta_m": 1.5, "lane_scale": 1.0}


def _definition(candidate_id: str, *, complexity: int = 1) -> CandidateDefinition:
    config = dict(_BASELINE_CONFIG)
    keys = tuple(config)
    for index, key in enumerate(keys[:complexity]):
        config[key] = f"{candidate_id}-{index}"
    return CandidateDefinition(
        candidate_id,
        scalar_config=config,
        baseline_scalar_config=_BASELINE_CONFIG,
    )


def _measurement_ids(block_id: str, count: int = 20) -> tuple[str, ...]:
    return tuple(f"{block_id}-measurement-{index:03d}" for index in range(count))


def _fold_for(
    block_id: str,
    *,
    outer_validation_block: str | None,
) -> OuterFold | InnerFold:
    outer_folds = build_nested_folds()
    if outer_validation_block is None:
        return next(fold for fold in outer_folds if fold.validation_block == block_id)
    outer_fold = next(
        fold for fold in outer_folds if fold.validation_block == outer_validation_block
    )
    return next(fold for fold in outer_fold.inner_folds if fold.validation_block == block_id)


def _measurement_errors(
    block_id: str,
    *,
    measurement_ids: tuple[str, ...] | None = None,
    mae: float,
    rmse: float,
) -> dict[str, float]:
    ids = measurement_ids or _measurement_ids(block_id)
    variance = max(0.0, rmse * rmse - mae * mae)
    spread = math.sqrt(variance / (len(ids) - 1))
    low = mae - spread
    assert low >= 0.0
    errors = (mae + (len(ids) - 1) * spread, *([low] * (len(ids) - 1)))
    return dict(zip(ids, errors, strict=True))


def _result(
    candidate_id: str,
    block_id: str,
    *,
    complexity: int = 1,
    candidate: CandidateDefinition | None = None,
    mae: float = 5.0,
    rmse: float = 6.0,
    conditional_coverage: float = 0.97,
    end_to_end_coverage: float = 0.90,
    measurement_ids: tuple[str, ...] | None = None,
    measurement_errors_kmh: dict[str, float] | None = None,
    outer_validation_block: str | None = None,
    fold: OuterFold | InnerFold | None = None,
) -> TrialFoldResult:
    return TrialFoldResult(
        candidate=candidate or _definition(candidate_id, complexity=complexity),
        fold=(
            fold
            if fold is not None
            else _fold_for(
                block_id,
                outer_validation_block=outer_validation_block,
            )
        ),
        measurement_errors_kmh=(
            measurement_errors_kmh
            if measurement_errors_kmh is not None
            else _measurement_errors(
                block_id,
                measurement_ids=measurement_ids,
                mae=mae,
                rmse=rmse,
            )
        ),
        conditional_coverage=conditional_coverage,
        end_to_end_coverage=end_to_end_coverage,
    )


def _four_block_results(candidate_id: str, **kwargs: object) -> list[TrialFoldResult]:
    return [_result(candidate_id, block.block_id, **kwargs) for block in SET01_BLOCKS]


def test_measurement_midpoint_and_block_boundaries_are_fixed() -> None:
    assert measurement_midpoint_s(0, 60) == pytest.approx(30 / 30.15)
    assert assign_set01_block(0.0) == "D0"
    assert assign_set01_block(59.999) == "D0"
    assert assign_set01_block(60.0) == "D1"
    assert assign_set01_block(180.0) == "D3"
    assert assign_set01_block(229.45) == "D3"

    with pytest.raises(ValueError, match="outside Set01 tuning interval"):
        assign_set01_block(229.451)


@pytest.mark.parametrize("invalid_frame", [True, -1, 1.5, float("nan"), float("inf")])
def test_measurement_midpoint_rejects_non_integer_frames(invalid_frame: object) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        measurement_midpoint_s(invalid_frame, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        measurement_midpoint_s(0, invalid_frame)  # type: ignore[arg-type]


def test_outer_and_inner_folds_are_deterministic_and_blocked() -> None:
    folds = build_nested_folds()

    assert [fold.validation_block for fold in folds] == ["D0", "D1", "D2", "D3"]
    assert folds[1].training_blocks == ("D0", "D2", "D3")
    assert [inner.validation_block for inner in folds[1].inner_folds] == [
        "D0",
        "D2",
        "D3",
    ]
    assert all(inner.outer_validation_block == "D1" for inner in folds[1].inner_folds)
    assert all("D1" not in inner.training_blocks for inner in folds[1].inner_folds)


def test_fold_contract_rejects_training_block_bypass() -> None:
    with pytest.raises(ValueError, match="outer fold training blocks"):
        OuterFold(
            validation_block="D1",
            training_blocks=("D0", "D1", "D2", "D3"),
            inner_folds=(),
        )
    with pytest.raises(ValueError, match="exclude both validation blocks"):
        InnerFold(
            validation_block="D0",
            outer_validation_block="D1",
            training_blocks=("D1", "D2", "D3"),
        )


def test_composite_fold_filter_excludes_validation_block_and_purge_neighbours() -> None:
    outer_fold = build_nested_folds()[1]

    assert not is_training_event_for_fold(60.0, outer_fold)
    assert not is_training_event_for_fold(119.999, outer_fold)
    assert not is_training_event_for_fold(55.0, outer_fold)
    assert not is_training_event_for_fold(124.999, outer_fold)
    assert is_training_event_for_fold(54.999, outer_fold)
    assert is_training_event_for_fold(125.0, outer_fold)

    inner_fold = outer_fold.inner_folds[0]
    assert not is_training_event_for_fold(0.0, inner_fold)
    assert not is_training_event_for_fold(60.0, inner_fold)
    assert not is_training_event_for_fold(120.0, inner_fold)
    assert not is_training_event_for_fold(124.999, inner_fold)
    assert is_training_event_for_fold(125.0, inner_fold)

    inner_with_left_training = outer_fold.inner_folds[1]
    assert is_training_event_for_fold(54.999, inner_with_left_training)
    assert not is_training_event_for_fold(55.0, inner_with_left_training)


@pytest.mark.parametrize(
    ("event_time_s", "held_out", "expected"),
    [
        (54.999, "D1", False),
        (55.0, "D1", True),
        (59.999, "D1", True),
        (60.0, "D1", False),
        (119.999, "D1", False),
        (120.0, "D1", True),
        (124.999, "D1", True),
        (125.0, "D1", False),
    ],
)
def test_training_events_are_purged_five_seconds_around_held_out_block(
    event_time_s: float,
    held_out: str,
    expected: bool,
) -> None:
    assert should_purge_training_event(event_time_s, held_out) is expected


def test_candidate_selection_fails_closed_for_missing_or_small_blocks() -> None:
    missing = _four_block_results("candidate")[:-1]
    with pytest.raises(ValueError, match="exactly one result for each required block"):
        select_candidate(missing)

    too_small = _four_block_results("candidate")
    too_small[-1] = _result(
        "candidate",
        "D3",
        measurement_ids=_measurement_ids("D3", 9),
    )
    with pytest.raises(ValueError, match="no candidate has at least 10 usable measurements"):
        select_candidate(too_small)


def test_candidate_definition_derives_canonical_metadata_from_real_config() -> None:
    first = CandidateDefinition(
        "candidate",
        scalar_config={"lane_scale": 1.0, "contact_inset": 0.05},
        baseline_scalar_config={"contact_inset": 0.04, "lane_scale": 1.0},
    )
    second = CandidateDefinition(
        "candidate",
        scalar_config={"contact_inset": 0.05, "lane_scale": 1.0},
        baseline_scalar_config={"lane_scale": 1.0, "contact_inset": 0.04},
    )

    assert first == second
    assert first.complexity == 1
    assert first.tuned_scalar_keys == ("contact_inset",)
    assert first.config_hash == second.config_hash
    with pytest.raises(AttributeError):
        first.candidate_id = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("config", "baseline", "message"),
    [
        ({"a": {"nested": 1}}, {"a": 0}, "flat JSON scalar"),
        ({"a": float("nan")}, {"a": 0.0}, "finite"),
        ({"a": 1}, {"b": 1}, "same keys"),
        ({"a": 1, "b": 1, "c": 1, "d": 1}, {"a": 0, "b": 0, "c": 0, "d": 0}, "at most 3"),
    ],
)
def test_candidate_definition_rejects_unverifiable_config(
    config: dict[str, object],
    baseline: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        CandidateDefinition(
            "candidate",
            scalar_config=config,
            baseline_scalar_config=baseline,
        )


def test_trial_fold_result_normalizes_measurement_errors() -> None:
    first = _result(
        "candidate",
        "D0",
        measurement_errors_kmh={" measurement-b ": 1.0, "measurement-a": 2.0},
    )
    second = _result(
        "candidate",
        "D0",
        measurement_errors_kmh={"measurement-a": 2.0, "measurement-b": 1.0},
    )

    assert first == second
    assert first.measurement_ids == ("measurement-a", "measurement-b")
    assert first.n_measurements == 2


def test_search_space_rejects_duplicate_hash_independent_of_input_order() -> None:
    config = {**_BASELINE_CONFIG, "contact_inset": 0.05}
    first_definition = CandidateDefinition(
        "first",
        scalar_config=config,
        baseline_scalar_config=_BASELINE_CONFIG,
    )
    second_definition = CandidateDefinition(
        "second",
        scalar_config=config,
        baseline_scalar_config=_BASELINE_CONFIG,
    )
    first = _four_block_results("first", candidate=first_definition)
    second = _four_block_results("second", candidate=second_definition)

    for results in (first + second, second + first):
        with pytest.raises(ValueError, match="maps to multiple candidate IDs"):
            select_candidate(results)


def test_candidate_scalar_metadata_must_match_across_folds() -> None:
    results = _four_block_results("candidate")
    results[-1] = _result(
        "candidate",
        "D3",
        candidate=CandidateDefinition(
            "candidate",
            scalar_config={**_BASELINE_CONFIG, "lane_scale": 0.9},
            baseline_scalar_config=_BASELINE_CONFIG,
        ),
    )

    with pytest.raises(ValueError, match="definition differs across folds"):
        select_candidate(results)


def test_search_space_requires_one_shared_baseline() -> None:
    first = _definition("first")
    different_baseline = {**_BASELINE_CONFIG, "contact_inset": 0.03}
    second = CandidateDefinition(
        "second",
        scalar_config={**different_baseline, "contact_inset": 0.05},
        baseline_scalar_config=different_baseline,
    )

    with pytest.raises(ValueError, match="same baseline"):
        TrialSearchSpace((first, second))


def test_search_space_enforces_candidate_and_scalar_budgets() -> None:
    with pytest.raises(ValueError, match="at most 8 candidates"):
        TrialSearchSpace(
            tuple(_definition(f"candidate-{index}") for index in range(9)),
        )

    four_key_baseline = {"a": 0, "b": 0, "c": 0, "d": 0}
    four_scalar_candidates = tuple(
        CandidateDefinition(
            f"candidate-{key}",
            scalar_config={**four_key_baseline, key: 1},
            baseline_scalar_config=four_key_baseline,
        )
        for key in four_key_baseline
    )
    with pytest.raises(ValueError, match="at most 3 tuned scalar keys"):
        TrialSearchSpace(four_scalar_candidates)

    nine_candidates = [
        result for index in range(9) for result in _four_block_results(f"candidate-{index}")
    ]
    with pytest.raises(ValueError, match="at most 8 candidates"):
        select_candidate(nine_candidates)

    four_scalars = [
        result
        for candidate in four_scalar_candidates
        for result in _four_block_results(candidate.candidate_id, candidate=candidate)
    ]
    with pytest.raises(ValueError, match="at most 3 tuned scalar keys"):
        select_candidate(four_scalars)

    search_space = TrialSearchSpace.from_results(_four_block_results("valid"))
    assert search_space.candidate_ids == ("valid",)
    assert search_space.tuned_scalar_keys == ("contact_inset",)


def test_candidate_selection_rejects_small_derived_common_cohort() -> None:
    first = _four_block_results("first")
    second = _four_block_results("second")
    first[0] = _result(
        "first",
        "D0",
        measurement_ids=_measurement_ids("D0", 10),
    )
    second[0] = _result(
        "second",
        "D0",
        measurement_ids=_measurement_ids("D0", 11)[1:],
    )

    with pytest.raises(ValueError, match="at least 10 derived common-cohort samples"):
        select_candidate(first + second)


def test_inner_candidate_selection_uses_three_outer_training_blocks() -> None:
    inner_blocks = ("D0", "D2", "D3")
    complex_results = [
        _result(
            "complex",
            block_id,
            complexity=3,
            mae=mae,
            outer_validation_block="D1",
        )
        for block_id, mae in zip(inner_blocks, (3.0, 4.0, 5.0), strict=True)
    ]
    simple_results = [
        _result(
            "simple",
            block_id,
            complexity=1,
            mae=4.4,
            outer_validation_block="D1",
        )
        for block_id in inner_blocks
    ]

    selected = select_inner_candidate(
        complex_results + simple_results,
        outer_validation_block="D1",
    )

    assert selected.candidate_id == "simple"
    with pytest.raises(ValueError, match="bound to outer validation block D1"):
        select_inner_candidate(
            complex_results + [_result("complex", "D1", complexity=3)],
            outer_validation_block="D1",
        )


def test_one_standard_error_rule_prefers_simpler_candidate() -> None:
    best = [
        _result(
            "complex",
            block.block_id,
            complexity=3,
            mae=mae,
            rmse=5.4,
        )
        for block, mae in zip(SET01_BLOCKS, (3.3, 4.3, 5.3, 6.3), strict=True)
    ]
    simpler = _four_block_results(
        "simple",
        complexity=1,
        mae=5.1,
        rmse=5.7,
    )

    selected = select_candidate(best + simpler)

    assert selected.candidate_id == "simple"
    assert selected.best_candidate_id == "complex"
    assert selected.one_se_threshold_kmh == pytest.approx(5.3)


def test_selection_ties_use_coverage_then_rmse_then_config_hash() -> None:
    lexical_definitions = (_definition("lexical-a"), _definition("lexical-b"))
    lexical_winner = min(lexical_definitions, key=lambda item: item.config_hash)
    results = (
        _four_block_results(
            "low-coverage",
            mae=5.0,
            rmse=5.0,
            end_to_end_coverage=0.88,
        )
        + _four_block_results(
            "high-rmse",
            mae=5.0,
            rmse=6.0,
            end_to_end_coverage=0.90,
        )
        + _four_block_results(
            lexical_definitions[0].candidate_id,
            candidate=lexical_definitions[0],
            mae=5.0,
            rmse=5.5,
            end_to_end_coverage=0.90,
        )
        + _four_block_results(
            lexical_definitions[1].candidate_id,
            candidate=lexical_definitions[1],
            mae=5.0,
            rmse=5.5,
            end_to_end_coverage=0.90,
        )
    )

    assert select_candidate(results).candidate_id == lexical_winner.candidate_id
    assert select_candidate(reversed(results)).candidate_id == lexical_winner.candidate_id


def test_protocol_payload_freezes_leakage_and_search_limits() -> None:
    payload = tuning_protocol_payload()

    assert payload["protocol_version"] == 3
    assert payload["eligible_cohort"] == {
        "plate": True,
        "radar": True,
        "sema": False,
        "loop_speed": {
            "source_schema": "legacy_xml_radar_element_speed_attribute",
            "physical_meaning": "inductive_loop_scalar_speed",
            "validity": "present_numeric_finite_non_negative",
        },
    }
    assert payload["dataset_access"]["development"] == ["Set01"]
    assert payload["dataset_access"]["validation"] == ["Set03"]
    assert payload["dataset_access"]["locked_test"] == ["Set02", "Set04", "Set05"]
    assert payload["nested_cv"]["purge_seconds"] == 5.0
    assert payload["nested_cv"]["purge_scope"] == "all non-training block boundaries"
    assert payload["nested_cv"]["inner_candidate_selection_blocks"] == 3
    assert payload["nested_cv"]["candidate_admission_order"] == [
        "minimum usable measurements per candidate and block",
        "common cohort intersection across eligible candidates",
    ]
    assert payload["selection"]["common_cohort"] == (
        "derived intersection of sorted measurement error IDs"
    )
    assert payload["selection"]["candidate_definition"]["config_hash"] == (
        "canonical baseline and flat scalar config"
    )
    assert payload["search_budget"]["max_candidates_per_stage"] == 8
    assert payload["search_budget"]["max_tuned_scalars_per_stage"] == 3

    protocol_path = Path(__file__).parents[6] / "data/tests/utfpr_tuning_protocol_v3.yaml"
    assert yaml.safe_load(protocol_path.read_text(encoding="utf-8")) == payload


def test_protocol_v2_cannot_masquerade_as_v3() -> None:
    protocol_root = Path(__file__).parents[6] / "data/tests"
    legacy_payload = yaml.safe_load(
        (protocol_root / "utfpr_tuning_protocol_v2.yaml").read_text(encoding="utf-8")
    )
    legacy_payload["protocol_version"] = 3

    with pytest.raises(ValueError, match="v3 contract"):
        tuning.validate_tuning_protocol(legacy_payload)

    assert canonical_hash(legacy_payload) != canonical_hash(tuning_protocol_payload())

    version_type_drift = tuning_protocol_payload()
    version_type_drift["protocol_version"] = 3.0
    with pytest.raises(ValueError, match="v3 contract"):
        tuning.validate_tuning_protocol(version_type_drift)


@pytest.mark.parametrize(
    ("field_name", "numeric_value"),
    [("plate", 1), ("radar", 1), ("sema", 0)],
)
def test_protocol_validator_rejects_numeric_boolean_confusion(
    field_name: str,
    numeric_value: int,
) -> None:
    expected = tuning_protocol_payload()
    payload = tuning_protocol_payload()
    eligible_cohort = payload["eligible_cohort"]
    assert isinstance(eligible_cohort, dict)
    eligible_cohort[field_name] = numeric_value

    assert payload == expected
    assert canonical_hash(payload) != canonical_hash(expected)
    with pytest.raises(ValueError, match="v3 contract"):
        tuning.validate_tuning_protocol(payload)


@pytest.mark.parametrize(
    "mutation",
    ["tuple", "dict_subclass", "list_subclass", "str_subclass", "int_subclass", "float_subclass"],
)
def test_protocol_validator_rejects_json_equivalent_non_native_types(
    mutation: str,
) -> None:
    class DictSubclass(dict[str, object]):
        pass

    class ListSubclass(list[object]):
        pass

    class StrSubclass(str):
        pass

    class IntSubclass(int):
        pass

    class FloatSubclass(float):
        pass

    expected = tuning_protocol_payload()
    payload = tuning_protocol_payload()
    dataset_access = payload["dataset_access"]
    measurement_time = payload["measurement_time"]
    assert isinstance(dataset_access, dict)
    assert isinstance(measurement_time, dict)

    if mutation == "tuple":
        dataset_access["development"] = ("Set01",)
    elif mutation == "dict_subclass":
        payload["dataset_access"] = DictSubclass(dataset_access)
    elif mutation == "list_subclass":
        dataset_access["development"] = ListSubclass(["Set01"])
    elif mutation == "str_subclass":
        measurement_time["definition"] = StrSubclass(
            "(frame_start + frame_end) / (2 * fps)"
        )
    elif mutation == "int_subclass":
        payload["protocol_version"] = IntSubclass(3)
    else:
        measurement_time["fps"] = FloatSubclass(30.15)

    assert canonical_hash(payload) == canonical_hash(expected)
    with pytest.raises(ValueError, match="v3 contract"):
        tuning.validate_tuning_protocol(payload)


@pytest.mark.parametrize(
    "mutation",
    ["non_string_key", "set", "nan", "positive_inf", "negative_inf", "cycle"],
)
def test_protocol_validator_rejects_non_json_tree_values(mutation: str) -> None:
    payload = tuning_protocol_payload()
    dataset_access = payload["dataset_access"]
    measurement_time = payload["measurement_time"]
    assert isinstance(dataset_access, dict)
    assert isinstance(measurement_time, dict)

    if mutation == "non_string_key":
        dataset_access[1] = ["Set01"]
    elif mutation == "set":
        dataset_access["development"] = {"Set01"}
    elif mutation == "nan":
        measurement_time["fps"] = float("nan")
    elif mutation == "positive_inf":
        measurement_time["fps"] = float("inf")
    elif mutation == "negative_inf":
        measurement_time["fps"] = float("-inf")
    else:
        cycle: list[object] = []
        cycle.append(cycle)
        dataset_access["development"] = cycle

    with pytest.raises(ValueError, match="v3 contract"):
        tuning.validate_tuning_protocol(payload)


def test_inner_selection_rejects_result_bound_to_another_outer_fold() -> None:
    folds = build_nested_folds()
    candidate = _definition("candidate")
    target_outer = folds[1]
    wrong_d0_fold = next(
        inner for inner in folds[2].inner_folds if inner.validation_block == "D0"
    )
    results = [
        _result(
            "candidate",
            block_id,
            candidate=candidate,
            mae=1.0,
            rmse=1.0,
            outer_validation_block="D1",
            fold=wrong_d0_fold if block_id == "D0" else None,
        )
        for block_id in target_outer.training_blocks
    ]

    with pytest.raises(ValueError, match="bound to outer validation block D1"):
        select_inner_candidate(results, outer_validation_block="D1")


def test_selection_derives_common_cohort_and_metrics_from_measurement_errors() -> None:
    common_d0 = _measurement_ids("D0")[1:]
    first_definition = _definition("first")
    second_definition = _definition("second")
    first_results: list[TrialFoldResult] = []
    second_results: list[TrialFoldResult] = []
    for block in SET01_BLOCKS:
        first_errors = {measurement_id: 1.0 for measurement_id in _measurement_ids(block.block_id)}
        second_errors = {
            measurement_id: 2.0 for measurement_id in _measurement_ids(block.block_id)
        }
        if block.block_id == "D0":
            first_errors[_measurement_ids("D0")[0]] = 100.0
            second_errors.pop(_measurement_ids("D0")[0])
            second_errors["D0-replacement"] = 2.0
        first_results.append(
            _result(
                "first",
                block.block_id,
                candidate=first_definition,
                measurement_errors_kmh=first_errors,
            )
        )
        second_results.append(
            _result(
                "second",
                block.block_id,
                candidate=second_definition,
                measurement_errors_kmh=second_errors,
            )
        )

    selected = select_candidate(first_results + second_results)

    assert selected.candidate_id == "first"
    assert selected.macro_mae_kmh == pytest.approx(1.0)
    assert dict(selected.common_measurement_ids_by_block)["D0"] == common_d0


def test_candidate_admission_precedes_common_cohort_intersection() -> None:
    results: list[TrialFoldResult] = []
    for prefix, counts, mae in (
        ("gap15", (10, 23, 23, 6), 0.5),
        ("gap20", (13, 29, 25, 10), 1.0),
    ):
        for candidate_index in range(4):
            candidate_id = f"{prefix}-{candidate_index}"
            for block, count in zip(SET01_BLOCKS, counts, strict=True):
                results.append(
                    _result(
                        candidate_id,
                        block.block_id,
                        mae=mae + candidate_index,
                        rmse=mae + candidate_index,
                        measurement_ids=_measurement_ids(block.block_id, count),
                    )
                )

    selected = select_candidate(results)

    assert selected.candidate_id == "gap20-0"
    assert selected.ineligible_candidate_ids == tuple(f"gap15-{index}" for index in range(4))
    assert len(dict(selected.common_measurement_ids_by_block)["D3"]) == 10


def test_candidate_definition_normalizes_signed_zero() -> None:
    positive = CandidateDefinition(
        "candidate",
        scalar_config={"scale": 0.0},
        baseline_scalar_config={"scale": 0.0},
    )
    negative = CandidateDefinition(
        "candidate",
        scalar_config={"scale": -0.0},
        baseline_scalar_config={"scale": 0.0},
    )

    assert negative == positive
    assert negative.complexity == 0
    assert negative.tuned_scalar_keys == ()
