from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from ops.evidence.utfpr.tuning import (
    SET01_BLOCKS,
    TrialFoldResult,
    assign_set01_block,
    build_nested_folds,
    measurement_midpoint_s,
    select_candidate,
    should_purge_training_event,
    tuning_protocol_payload,
)


def _result(
    candidate_id: str,
    block_id: str,
    *,
    config_hash: str | None = None,
    complexity: int = 1,
    mae: float = 5.0,
    rmse: float = 6.0,
    conditional_coverage: float = 0.97,
    end_to_end_coverage: float = 0.90,
    n_common: int = 20,
) -> TrialFoldResult:
    return TrialFoldResult(
        candidate_id=candidate_id,
        config_hash=config_hash or f"hash-{candidate_id}",
        complexity=complexity,
        validation_block=block_id,
        n_common=n_common,
        mae_kmh=mae,
        rmse_kmh=rmse,
        bias_kmh=0.0,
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


def test_outer_and_inner_folds_are_deterministic_and_blocked() -> None:
    folds = build_nested_folds()

    assert [fold.validation_block for fold in folds] == ["D0", "D1", "D2", "D3"]
    assert folds[1].training_blocks == ("D0", "D2", "D3")
    assert [inner.validation_block for inner in folds[1].inner_folds] == [
        "D0",
        "D2",
        "D3",
    ]
    assert all("D1" not in inner.training_blocks for inner in folds[1].inner_folds)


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
    with pytest.raises(ValueError, match="exactly one result for every Set01 block"):
        select_candidate(missing)

    too_small = _four_block_results("candidate")
    too_small[-1] = _result("candidate", "D3", n_common=9)
    with pytest.raises(ValueError, match="at least 10 common-cohort samples"):
        select_candidate(too_small)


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
    results = (
        _four_block_results(
            "low-coverage",
            config_hash="000",
            mae=5.0,
            rmse=5.0,
            end_to_end_coverage=0.88,
        )
        + _four_block_results(
            "high-rmse",
            config_hash="111",
            mae=5.0,
            rmse=6.0,
            end_to_end_coverage=0.90,
        )
        + _four_block_results(
            "lexical-winner",
            config_hash="222",
            mae=5.0,
            rmse=5.5,
            end_to_end_coverage=0.90,
        )
        + _four_block_results(
            "lexical-loser",
            config_hash="333",
            mae=5.0,
            rmse=5.5,
            end_to_end_coverage=0.90,
        )
    )

    assert select_candidate(results).candidate_id == "lexical-winner"


def test_protocol_payload_freezes_leakage_and_search_limits() -> None:
    payload = tuning_protocol_payload()

    assert payload["dataset_access"]["development"] == ["Set01"]
    assert payload["dataset_access"]["validation"] == ["Set03"]
    assert payload["dataset_access"]["locked_test"] == ["Set02", "Set04", "Set05"]
    assert payload["nested_cv"]["purge_seconds"] == 5.0
    assert payload["search_budget"]["max_candidates_per_stage"] == 8
    assert payload["search_budget"]["max_tuned_scalars_per_stage"] == 3

    protocol_path = Path(__file__).parents[6] / "data/tests/utfpr_tuning_protocol_v2.yaml"
    assert yaml.safe_load(protocol_path.read_text(encoding="utf-8")) == payload
