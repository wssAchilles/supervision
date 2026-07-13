from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass

UTFPR_FPS = 30.15
PURGE_SECONDS = 5.0
MIN_COMMON_COHORT_PER_BLOCK = 10
MAX_ONE_SE_MARGIN_KMH = 0.5


@dataclass(frozen=True)
class Set01Block:
    block_id: str
    start_s: float
    end_s: float
    include_end: bool = False

    def contains(self, timestamp_s: float) -> bool:
        if self.include_end:
            return self.start_s <= timestamp_s <= self.end_s
        return self.start_s <= timestamp_s < self.end_s


SET01_BLOCKS = (
    Set01Block("D0", 0.0, 60.0),
    Set01Block("D1", 60.0, 120.0),
    Set01Block("D2", 120.0, 180.0),
    Set01Block("D3", 180.0, 229.45, include_end=True),
)
_BLOCK_BY_ID = {block.block_id: block for block in SET01_BLOCKS}


@dataclass(frozen=True)
class InnerFold:
    validation_block: str
    training_blocks: tuple[str, ...]


@dataclass(frozen=True)
class OuterFold:
    validation_block: str
    training_blocks: tuple[str, ...]
    inner_folds: tuple[InnerFold, ...]


@dataclass(frozen=True)
class TrialFoldResult:
    candidate_id: str
    config_hash: str
    complexity: int
    validation_block: str
    n_common: int
    mae_kmh: float
    rmse_kmh: float
    bias_kmh: float
    conditional_coverage: float
    end_to_end_coverage: float

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.config_hash:
            raise ValueError("candidate_id and config_hash are required")
        if self.complexity < 0:
            raise ValueError("complexity must be non-negative")
        if self.validation_block not in _BLOCK_BY_ID:
            raise ValueError(f"unknown Set01 block: {self.validation_block}")
        metrics = (self.mae_kmh, self.rmse_kmh, self.bias_kmh)
        if not all(math.isfinite(value) for value in metrics):
            raise ValueError("error metrics must be finite")
        if self.mae_kmh < 0 or self.rmse_kmh < 0:
            raise ValueError("MAE and RMSE must be non-negative")
        for coverage in (self.conditional_coverage, self.end_to_end_coverage):
            if not math.isfinite(coverage) or not 0.0 <= coverage <= 1.0:
                raise ValueError("coverage must be finite and in [0, 1]")


@dataclass(frozen=True)
class CandidateSelection:
    candidate_id: str
    config_hash: str
    best_candidate_id: str
    macro_mae_kmh: float
    macro_rmse_kmh: float
    macro_conditional_coverage: float
    macro_end_to_end_coverage: float
    one_se_threshold_kmh: float


@dataclass(frozen=True)
class _CandidateScore:
    candidate_id: str
    config_hash: str
    complexity: int
    macro_mae_kmh: float
    macro_rmse_kmh: float
    macro_conditional_coverage: float
    macro_end_to_end_coverage: float
    mae_standard_error_kmh: float


def measurement_midpoint_s(
    frame_start: int,
    frame_end: int,
    *,
    fps: float = UTFPR_FPS,
) -> float:
    if frame_start < 0 or frame_end < frame_start:
        raise ValueError("frame interval must be ordered and non-negative")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    return (frame_start + frame_end) / (2.0 * fps)


def assign_set01_block(timestamp_s: float) -> str:
    if not math.isfinite(timestamp_s):
        raise ValueError("timestamp must be finite")
    for block in SET01_BLOCKS:
        if block.contains(timestamp_s):
            return block.block_id
    raise ValueError(f"timestamp {timestamp_s} is outside Set01 tuning interval")


def should_purge_training_event(
    timestamp_s: float,
    held_out_block: str,
    *,
    purge_seconds: float = PURGE_SECONDS,
) -> bool:
    if not math.isfinite(timestamp_s):
        raise ValueError("timestamp must be finite")
    if not math.isfinite(purge_seconds) or purge_seconds < 0:
        raise ValueError("purge_seconds must be finite and non-negative")
    try:
        block = _BLOCK_BY_ID[held_out_block]
    except KeyError as exc:
        raise ValueError(f"unknown Set01 block: {held_out_block}") from exc
    if block.contains(timestamp_s):
        return False
    before = block.start_s - purge_seconds <= timestamp_s < block.start_s
    after = block.end_s <= timestamp_s < block.end_s + purge_seconds
    return before or after


def build_nested_folds() -> tuple[OuterFold, ...]:
    block_ids = tuple(block.block_id for block in SET01_BLOCKS)
    folds: list[OuterFold] = []
    for outer_validation in block_ids:
        outer_training = tuple(block_id for block_id in block_ids if block_id != outer_validation)
        inner_folds = tuple(
            InnerFold(
                validation_block=inner_validation,
                training_blocks=tuple(
                    block_id for block_id in outer_training if block_id != inner_validation
                ),
            )
            for inner_validation in outer_training
        )
        folds.append(
            OuterFold(
                validation_block=outer_validation,
                training_blocks=outer_training,
                inner_folds=inner_folds,
            )
        )
    return tuple(folds)


def _score_candidates(results: Iterable[TrialFoldResult]) -> list[_CandidateScore]:
    grouped: dict[str, list[TrialFoldResult]] = {}
    for result in results:
        grouped.setdefault(result.candidate_id, []).append(result)
    if not grouped:
        raise ValueError("candidate results cannot be empty")

    required_blocks = {block.block_id for block in SET01_BLOCKS}
    scores: list[_CandidateScore] = []
    for candidate_id, rows in grouped.items():
        observed_blocks = [row.validation_block for row in rows]
        if len(rows) != len(required_blocks) or set(observed_blocks) != required_blocks:
            raise ValueError(
                f"candidate {candidate_id} requires exactly one result for every Set01 block"
            )
        if len(observed_blocks) != len(set(observed_blocks)):
            raise ValueError(
                f"candidate {candidate_id} requires exactly one result for every Set01 block"
            )
        config_hashes = {row.config_hash for row in rows}
        complexities = {row.complexity for row in rows}
        if len(config_hashes) != 1 or len(complexities) != 1:
            raise ValueError(f"candidate {candidate_id} metadata differs across folds")
        if any(row.n_common < MIN_COMMON_COHORT_PER_BLOCK for row in rows):
            raise ValueError(
                f"candidate {candidate_id} requires at least 10 common-cohort samples "
                "in every block"
            )

        maes = [row.mae_kmh for row in rows]
        scores.append(
            _CandidateScore(
                candidate_id=candidate_id,
                config_hash=next(iter(config_hashes)),
                complexity=next(iter(complexities)),
                macro_mae_kmh=statistics.fmean(maes),
                macro_rmse_kmh=statistics.fmean(row.rmse_kmh for row in rows),
                macro_conditional_coverage=statistics.fmean(
                    row.conditional_coverage for row in rows
                ),
                macro_end_to_end_coverage=statistics.fmean(row.end_to_end_coverage for row in rows),
                mae_standard_error_kmh=statistics.stdev(maes) / math.sqrt(len(maes)),
            )
        )
    return scores


def select_candidate(results: Iterable[TrialFoldResult]) -> CandidateSelection:
    scores = _score_candidates(results)
    best = min(
        scores,
        key=lambda score: (
            score.macro_mae_kmh,
            -score.macro_end_to_end_coverage,
            score.macro_rmse_kmh,
            score.config_hash,
        ),
    )
    threshold = best.macro_mae_kmh + min(
        best.mae_standard_error_kmh,
        MAX_ONE_SE_MARGIN_KMH,
    )
    eligible = [score for score in scores if score.macro_mae_kmh <= threshold]
    selected = min(
        eligible,
        key=lambda score: (
            score.complexity,
            -score.macro_end_to_end_coverage,
            score.macro_rmse_kmh,
            score.config_hash,
        ),
    )
    return CandidateSelection(
        candidate_id=selected.candidate_id,
        config_hash=selected.config_hash,
        best_candidate_id=best.candidate_id,
        macro_mae_kmh=selected.macro_mae_kmh,
        macro_rmse_kmh=selected.macro_rmse_kmh,
        macro_conditional_coverage=selected.macro_conditional_coverage,
        macro_end_to_end_coverage=selected.macro_end_to_end_coverage,
        one_se_threshold_kmh=threshold,
    )


def tuning_protocol_payload() -> dict[str, object]:
    return {
        "protocol_version": 2,
        "dataset_access": {
            "development": ["Set01"],
            "validation": ["Set03"],
            "locked_test": ["Set02", "Set04", "Set05"],
        },
        "measurement_time": {
            "definition": "(frame_start + frame_end) / (2 * fps)",
            "fps": UTFPR_FPS,
        },
        "nested_cv": {
            "outer": "four blocked folds",
            "inner": "leave-one-block-out within each outer training fold",
            "blocks": [
                {
                    "id": block.block_id,
                    "start_s": block.start_s,
                    "end_s": block.end_s,
                    "include_end": block.include_end,
                }
                for block in SET01_BLOCKS
            ],
            "purge_seconds": PURGE_SECONDS,
            "minimum_common_cohort_per_outer_block": MIN_COMMON_COHORT_PER_BLOCK,
        },
        "selection": {
            "primary": "block_macro_mae_kmh",
            "one_se_margin_cap_kmh": MAX_ONE_SE_MARGIN_KMH,
            "within_one_se_choose": "lowest_complexity",
            "tie_break": [
                "end_to_end_coverage_desc",
                "block_macro_rmse_asc",
                "config_hash_lexical_asc",
            ],
        },
        "search_budget": {
            "max_candidates_per_stage": 8,
            "max_tuned_scalars_per_stage": 3,
        },
    }
