from __future__ import annotations

from collections.abc import Mapping

from domain.speed.evidence import MatchStatus

from ops.evidence.utfpr.locked_test.evaluation import LockedMethodEvaluation
from ops.evidence.utfpr.locked_test.execution_contract import (
    LockedIntervalExecutionContract,
)

_TEST_SETS = ("Set02", "Set04", "Set05")


def validate_locked_acceptance(
    contract: LockedIntervalExecutionContract,
    evaluations: Mapping[str, Mapping[str, LockedMethodEvaluation]],
) -> dict[str, object]:
    if not isinstance(contract, LockedIntervalExecutionContract):
        raise TypeError("contract must be a LockedIntervalExecutionContract")
    if set(evaluations) != set(_TEST_SETS):
        raise ValueError("locked acceptance requires exactly Set02, Set04, and Set05")

    matched_per_set: dict[str, int] = {}
    primary_success_total = 0
    comparator_success_total = 0
    denominator_total = 0
    waterfalls: dict[str, dict[str, int]] = {}
    for set_id in _TEST_SETS:
        methods = evaluations[set_id]
        if set(methods) != {contract.primary_method, contract.comparator}:
            raise ValueError(f"{set_id} evaluation methods differ from execution contract")
        primary = _validated_evaluation(methods[contract.primary_method], contract.primary_method)
        comparator = _validated_evaluation(methods[contract.comparator], contract.comparator)
        _validate_shared_cohort(set_id, primary, comparator)

        primary_success = _successful_predictions(primary)
        comparator_success = _successful_predictions(comparator)
        denominator = primary.structure_eligible_count
        if primary_success < contract.minimum_matched_per_set:
            raise ValueError(f"{set_id} matched count below {contract.minimum_matched_per_set}")
        if bool(contract.acceptance["primary_must_not_reduce_fixed_denominator_coverage"]):
            primary_coverage = primary_success / denominator if denominator else 0.0
            comparator_coverage = comparator_success / denominator if denominator else 0.0
            if primary_coverage < comparator_coverage:
                raise ValueError(f"{set_id} primary coverage is below comparator")

        matched_per_set[set_id] = primary_success
        primary_success_total += primary_success
        comparator_success_total += comparator_success
        denominator_total += denominator
        waterfalls[set_id] = {
            "eligible_truth_count": primary.eligible_truth_count,
            "frozen_associated_count": primary.frozen_associated_count,
            "structure_eligible_count": denominator,
            "primary_matched_count": primary_success,
            "comparator_matched_count": comparator_success,
        }

    if primary_success_total < contract.minimum_total_matched:
        raise ValueError(f"total matched count below {contract.minimum_total_matched}")
    if bool(contract.acceptance["primary_must_not_reduce_fixed_denominator_coverage"]):
        if primary_success_total < comparator_success_total:
            raise ValueError("primary coverage is below comparator")
    return {
        "accepted": True,
        "primary_method": contract.primary_method,
        "comparator": contract.comparator,
        "primary_matched_per_set": matched_per_set,
        "primary_matched_total": primary_success_total,
        "comparator_matched_total": comparator_success_total,
        "structure_eligible_total": denominator_total,
        "waterfalls": waterfalls,
    }


def _validated_evaluation(
    value: LockedMethodEvaluation,
    method: str,
) -> LockedMethodEvaluation:
    if not isinstance(value, LockedMethodEvaluation):
        raise TypeError("evaluations must contain LockedMethodEvaluation values")
    if value.method != method:
        raise ValueError("evaluation method differs from mapping key")
    if (
        value.eligible_truth_count < value.frozen_associated_count
        or value.frozen_associated_count < value.structure_eligible_count
        or value.structure_eligible_count != len(value.predictions)
        or value.structure_eligible_count != len(value.matches)
    ):
        raise ValueError("evaluation waterfall or fixed denominator is inconsistent")
    prediction_by_id = {row.measurement_id: row for row in value.predictions}
    match_by_id = {row.measurement_id: row for row in value.matches}
    if (
        len(prediction_by_id) != len(value.predictions)
        or len(match_by_id) != len(value.matches)
        or set(prediction_by_id) != set(match_by_id)
    ):
        raise ValueError("evaluation prediction and match identities differ")
    for measurement_id, prediction in prediction_by_id.items():
        match = match_by_id[measurement_id]
        if (
            match.clip,
            match.camera_id,
            match.tracker_id,
        ) != (
            prediction.clip,
            prediction.camera_id,
            prediction.tracker_id,
        ):
            raise ValueError("evaluation prediction and match physical identities differ")
        if (prediction.status == "success") != (match.status is MatchStatus.MATCHED):
            raise ValueError("evaluation prediction and match statuses differ")
    return value


def _validate_shared_cohort(
    set_id: str,
    primary: LockedMethodEvaluation,
    comparator: LockedMethodEvaluation,
) -> None:
    if (
        primary.eligible_truth_count,
        primary.frozen_associated_count,
        primary.structure_eligible_count,
    ) != (
        comparator.eligible_truth_count,
        comparator.frozen_associated_count,
        comparator.structure_eligible_count,
    ):
        raise ValueError(f"{set_id} evaluation waterfall differs between methods")
    primary_ids = {
        (
            row.dataset_id,
            row.clip,
            row.camera_id,
            row.measurement_id,
            row.frame_start,
            row.frame_end,
            row.tracker_id,
        )
        for row in primary.predictions
    }
    comparator_ids = {
        (
            row.dataset_id,
            row.clip,
            row.camera_id,
            row.measurement_id,
            row.frame_start,
            row.frame_end,
            row.tracker_id,
        )
        for row in comparator.predictions
    }
    if primary_ids != comparator_ids:
        raise ValueError(f"{set_id} fixed cohort differs between methods")


def _successful_predictions(evaluation: LockedMethodEvaluation) -> int:
    return sum(row.status == "success" for row in evaluation.predictions)
