from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import cast

from ops.evidence.core import canonical_hash

UTFPR_FPS = 30.15
PURGE_SECONDS = 5.0
MIN_COMMON_COHORT_PER_BLOCK = 10
MAX_ONE_SE_MARGIN_KMH = 0.5
MAX_CANDIDATES_PER_STAGE = 8
MAX_TUNED_SCALARS_PER_STAGE = 3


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
    outer_validation_block: str
    training_blocks: tuple[str, ...]

    def __post_init__(self) -> None:
        training_blocks = tuple(self.training_blocks)
        if self.validation_block not in _BLOCK_BY_ID:
            raise ValueError(f"unknown Set01 block: {self.validation_block}")
        if self.outer_validation_block not in _BLOCK_BY_ID:
            raise ValueError(f"unknown Set01 block: {self.outer_validation_block}")
        if self.validation_block == self.outer_validation_block:
            raise ValueError("inner and outer validation blocks must differ")
        expected = tuple(
            block.block_id
            for block in SET01_BLOCKS
            if block.block_id not in {self.validation_block, self.outer_validation_block}
        )
        if training_blocks != expected:
            raise ValueError("inner fold training blocks must exclude both validation blocks")
        object.__setattr__(self, "training_blocks", training_blocks)


@dataclass(frozen=True)
class OuterFold:
    validation_block: str
    training_blocks: tuple[str, ...]
    inner_folds: tuple[InnerFold, ...]

    def __post_init__(self) -> None:
        training_blocks = tuple(self.training_blocks)
        inner_folds = tuple(self.inner_folds)
        if self.validation_block not in _BLOCK_BY_ID:
            raise ValueError(f"unknown Set01 block: {self.validation_block}")
        expected = tuple(
            block.block_id for block in SET01_BLOCKS if block.block_id != self.validation_block
        )
        if training_blocks != expected:
            raise ValueError("outer fold training blocks must exclude its validation block")
        if any(not isinstance(inner, InnerFold) for inner in inner_folds):
            raise ValueError("outer fold inner_folds must contain InnerFold values")
        if tuple(inner.validation_block for inner in inner_folds) != expected or any(
            inner.outer_validation_block != self.validation_block for inner in inner_folds
        ):
            raise ValueError("outer fold must contain one bound inner fold per training block")
        object.__setattr__(self, "training_blocks", training_blocks)
        object.__setattr__(self, "inner_folds", inner_folds)


@dataclass(frozen=True)
class CandidateDefinition:
    candidate_id: str
    scalar_config: tuple[tuple[str, object], ...]
    baseline_scalar_config: tuple[tuple[str, object], ...]
    config_hash: str
    complexity: int
    tuned_scalar_keys: tuple[str, ...]

    def __init__(
        self,
        candidate_id: str,
        *,
        scalar_config: Mapping[str, object],
        baseline_scalar_config: Mapping[str, object],
    ) -> None:
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id is required")
        actual = _normalize_flat_scalar_config(scalar_config, "scalar_config")
        baseline = _normalize_flat_scalar_config(
            baseline_scalar_config,
            "baseline_scalar_config",
        )
        if tuple(key for key, _ in actual) != tuple(key for key, _ in baseline):
            raise ValueError("scalar_config and baseline_scalar_config must have the same keys")
        tuned_keys = tuple(
            key
            for (key, value), (_, baseline_value) in zip(actual, baseline, strict=True)
            if type(value) is not type(baseline_value) or value != baseline_value
        )
        if len(tuned_keys) > MAX_TUNED_SCALARS_PER_STAGE:
            raise ValueError(
                "candidate definition allows at most "
                f"{MAX_TUNED_SCALARS_PER_STAGE} tuned scalar keys"
            )
        object.__setattr__(self, "candidate_id", candidate_id.strip())
        object.__setattr__(self, "scalar_config", actual)
        object.__setattr__(self, "baseline_scalar_config", baseline)
        object.__setattr__(
            self,
            "config_hash",
            canonical_hash(
                {
                    "baseline_scalar_config": dict(baseline),
                    "scalar_config": dict(actual),
                }
            ),
        )
        object.__setattr__(self, "complexity", len(tuned_keys))
        object.__setattr__(self, "tuned_scalar_keys", tuned_keys)


@dataclass(frozen=True, init=False)
class TrialFoldResult:
    candidate: CandidateDefinition
    fold: OuterFold | InnerFold
    measurement_errors_kmh: tuple[tuple[str, float], ...]
    conditional_coverage: float
    end_to_end_coverage: float

    def __init__(
        self,
        *,
        candidate: CandidateDefinition,
        fold: OuterFold | InnerFold,
        measurement_errors_kmh: Mapping[str, float],
        conditional_coverage: float,
        end_to_end_coverage: float,
    ) -> None:
        if not isinstance(candidate, CandidateDefinition):
            raise ValueError("candidate must be a CandidateDefinition")
        if not isinstance(fold, (OuterFold, InnerFold)):
            raise ValueError("fold must be an OuterFold or InnerFold")
        object.__setattr__(self, "candidate", candidate)
        object.__setattr__(self, "fold", fold)
        object.__setattr__(
            self,
            "measurement_errors_kmh",
            _normalize_measurement_errors(measurement_errors_kmh),
        )
        object.__setattr__(
            self,
            "conditional_coverage",
            _unit_interval_float(conditional_coverage, "conditional_coverage"),
        )
        object.__setattr__(
            self,
            "end_to_end_coverage",
            _unit_interval_float(end_to_end_coverage, "end_to_end_coverage"),
        )

    @property
    def candidate_id(self) -> str:
        return self.candidate.candidate_id

    @property
    def validation_block(self) -> str:
        return self.fold.validation_block

    @property
    def config_hash(self) -> str:
        return self.candidate.config_hash

    @property
    def complexity(self) -> int:
        return self.candidate.complexity

    @property
    def tuned_scalar_keys(self) -> tuple[str, ...]:
        return self.candidate.tuned_scalar_keys

    @property
    def measurement_ids(self) -> tuple[str, ...]:
        return tuple(measurement_id for measurement_id, _ in self.measurement_errors_kmh)

    @property
    def n_measurements(self) -> int:
        return len(self.measurement_errors_kmh)


@dataclass(frozen=True, init=False)
class TrialSearchSpace:
    candidate_ids: tuple[str, ...]
    tuned_scalar_keys: tuple[str, ...]

    def __init__(self, candidates: Iterable[CandidateDefinition]) -> None:
        definitions = tuple(candidates)
        if not definitions:
            raise ValueError("trial search space requires at least one candidate")
        if any(not isinstance(value, CandidateDefinition) for value in definitions):
            raise ValueError("trial search space requires candidate definitions")
        by_id: dict[str, CandidateDefinition] = {}
        hash_owners: dict[str, str] = {}
        for definition in definitions:
            existing = by_id.setdefault(definition.candidate_id, definition)
            if existing.config_hash != definition.config_hash:
                raise ValueError(
                    f"candidate {definition.candidate_id} definition differs across folds"
                )
            owner = hash_owners.setdefault(definition.config_hash, definition.candidate_id)
            if owner != definition.candidate_id:
                raise ValueError(
                    f"config_hash {definition.config_hash} maps to multiple candidate IDs"
                )
        if len({definition.baseline_scalar_config for definition in by_id.values()}) != 1:
            raise ValueError("trial search space candidates must share the same baseline")
        candidate_ids = tuple(sorted(by_id))
        if len(candidate_ids) > MAX_CANDIDATES_PER_STAGE:
            raise ValueError(
                f"trial search space allows at most {MAX_CANDIDATES_PER_STAGE} candidates"
            )
        scalar_keys = tuple(
            sorted({key for definition in by_id.values() for key in definition.tuned_scalar_keys})
        )
        if len(scalar_keys) > MAX_TUNED_SCALARS_PER_STAGE:
            raise ValueError(
                f"trial search space allows at most {MAX_TUNED_SCALARS_PER_STAGE} tuned scalar keys"
            )
        object.__setattr__(self, "candidate_ids", candidate_ids)
        object.__setattr__(self, "tuned_scalar_keys", scalar_keys)

    @classmethod
    def from_results(cls, results: Iterable[TrialFoldResult]) -> TrialSearchSpace:
        return cls(row.candidate for row in results)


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
    common_measurement_ids_by_block: tuple[tuple[str, tuple[str, ...]], ...]
    ineligible_candidate_ids: tuple[str, ...]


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
    start = _non_negative_int(frame_start, "frame_start")
    end = _non_negative_int(frame_end, "frame_end")
    if end < start:
        raise ValueError("frame interval must be ordered and non-negative")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    return (start + end) / (2.0 * fps)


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


def is_training_event_for_fold(
    timestamp_s: float,
    fold: OuterFold | InnerFold,
) -> bool:
    """Return whether an event belongs to a fold's purged training cohort."""
    event_block = assign_set01_block(timestamp_s)
    if event_block not in fold.training_blocks:
        return False
    held_out_blocks = (
        block.block_id for block in SET01_BLOCKS if block.block_id not in fold.training_blocks
    )
    return not any(
        should_purge_training_event(timestamp_s, block_id) for block_id in held_out_blocks
    )


def build_nested_folds() -> tuple[OuterFold, ...]:
    block_ids = tuple(block.block_id for block in SET01_BLOCKS)
    folds: list[OuterFold] = []
    for outer_validation in block_ids:
        outer_training = tuple(block_id for block_id in block_ids if block_id != outer_validation)
        inner_folds = tuple(
            InnerFold(
                validation_block=inner_validation,
                outer_validation_block=outer_validation,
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


def _score_candidates(
    results: Iterable[TrialFoldResult],
    *,
    required_blocks: tuple[str, ...],
) -> tuple[
    list[_CandidateScore],
    tuple[tuple[str, tuple[str, ...]], ...],
    tuple[str, ...],
]:
    grouped: dict[str, list[TrialFoldResult]] = {}
    for result in results:
        grouped.setdefault(result.candidate_id, []).append(result)
    if not grouped:
        raise ValueError("candidate results cannot be empty")

    required_block_set = set(required_blocks)
    for candidate_id, rows in grouped.items():
        observed_blocks = [row.validation_block for row in rows]
        if len(rows) != len(required_blocks) or set(observed_blocks) != required_block_set:
            raise ValueError(
                f"candidate {candidate_id} requires exactly one result for each required block"
            )
        if len(observed_blocks) != len(set(observed_blocks)):
            raise ValueError(
                f"candidate {candidate_id} requires exactly one result for each required block"
            )

    ineligible_candidate_ids = tuple(
        sorted(
            candidate_id
            for candidate_id, rows in grouped.items()
            if any(row.n_measurements < MIN_COMMON_COHORT_PER_BLOCK for row in rows)
        )
    )
    eligible_grouped = {
        candidate_id: rows
        for candidate_id, rows in grouped.items()
        if candidate_id not in ineligible_candidate_ids
    }
    if not eligible_grouped:
        raise ValueError(
            "no candidate has at least 10 usable measurements in every required block"
        )

    common_by_block: list[tuple[str, tuple[str, ...]]] = []
    for block_id in required_blocks:
        block_rows = [
            row
            for candidate_rows in eligible_grouped.values()
            for row in candidate_rows
            if row.validation_block == block_id
        ]
        common_ids = set(block_rows[0].measurement_ids)
        for row in block_rows[1:]:
            common_ids.intersection_update(row.measurement_ids)
        normalized_ids = tuple(sorted(common_ids))
        if len(normalized_ids) < MIN_COMMON_COHORT_PER_BLOCK:
            raise ValueError(
                f"validation block {block_id} requires at least 10 derived common-cohort samples"
            )
        common_by_block.append((block_id, normalized_ids))

    common_lookup = dict(common_by_block)
    scores: list[_CandidateScore] = []
    for candidate_id, rows in eligible_grouped.items():
        ordered_rows = sorted(rows, key=lambda row: required_blocks.index(row.validation_block))
        block_maes: list[float] = []
        block_rmses: list[float] = []
        for row in ordered_rows:
            errors_by_id = dict(row.measurement_errors_kmh)
            signed_errors = tuple(
                errors_by_id[measurement_id]
                for measurement_id in common_lookup[row.validation_block]
            )
            block_maes.append(statistics.fmean(abs(error) for error in signed_errors))
            block_rmses.append(math.hypot(*signed_errors) / math.sqrt(len(signed_errors)))

        definition = ordered_rows[0].candidate
        scores.append(
            _CandidateScore(
                candidate_id=candidate_id,
                config_hash=definition.config_hash,
                complexity=definition.complexity,
                macro_mae_kmh=statistics.fmean(block_maes),
                macro_rmse_kmh=statistics.fmean(block_rmses),
                macro_conditional_coverage=statistics.fmean(
                    row.conditional_coverage for row in ordered_rows
                ),
                macro_end_to_end_coverage=statistics.fmean(
                    row.end_to_end_coverage for row in ordered_rows
                ),
                mae_standard_error_kmh=statistics.stdev(block_maes)
                / math.sqrt(len(block_maes)),
            )
        )
    return scores, tuple(common_by_block), ineligible_candidate_ids


def _select_candidate(
    results: Iterable[TrialFoldResult],
    *,
    required_blocks: tuple[str, ...],
) -> CandidateSelection:
    rows = tuple(results)
    TrialSearchSpace.from_results(rows)
    scores, common_by_block, ineligible_candidate_ids = _score_candidates(
        rows,
        required_blocks=required_blocks,
    )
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
        common_measurement_ids_by_block=common_by_block,
        ineligible_candidate_ids=ineligible_candidate_ids,
    )


def select_candidate(results: Iterable[TrialFoldResult]) -> CandidateSelection:
    rows = tuple(results)
    if any(not isinstance(row.fold, OuterFold) for row in rows):
        raise ValueError("four-block candidate selection requires OuterFold results")
    return _select_candidate(
        rows,
        required_blocks=tuple(block.block_id for block in SET01_BLOCKS),
    )


def select_inner_candidate(
    results: Iterable[TrialFoldResult],
    *,
    outer_validation_block: str,
) -> CandidateSelection:
    if outer_validation_block not in _BLOCK_BY_ID:
        raise ValueError(f"unknown Set01 block: {outer_validation_block}")
    rows = tuple(results)
    if any(
        not isinstance(row.fold, InnerFold)
        or row.fold.outer_validation_block != outer_validation_block
        for row in rows
    ):
        raise ValueError(
            "inner candidate results must be bound to outer validation block "
            f"{outer_validation_block}"
        )
    return _select_candidate(
        rows,
        required_blocks=tuple(
            block.block_id for block in SET01_BLOCKS if block.block_id != outer_validation_block
        ),
    )


def tuning_protocol_payload() -> dict[str, object]:
    return {
        "protocol_version": 3,
        "eligible_cohort": {
            "plate": True,
            "radar": True,
            "sema": False,
            "loop_speed": {
                "source_schema": "legacy_xml_radar_element_speed_attribute",
                "physical_meaning": "inductive_loop_scalar_speed",
                "validity": "present_numeric_finite_non_negative",
            },
        },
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
            "purge_scope": "all non-training block boundaries",
            "inner_candidate_selection_blocks": 3,
            "minimum_common_cohort_per_block": MIN_COMMON_COHORT_PER_BLOCK,
            "candidate_admission_order": [
                "minimum usable measurements per candidate and block",
                "common cohort intersection across eligible candidates",
            ],
        },
        "selection": {
            "primary": "block_macro_mae_kmh",
            "common_cohort": "derived intersection of sorted measurement error IDs",
            "candidate_definition": {
                "config": "flat finite JSON scalar mapping",
                "config_hash": "canonical baseline and flat scalar config",
                "complexity": "changed scalar count from baseline",
                "tuned_scalar_keys": "changed keys from baseline",
            },
            "one_se_margin_cap_kmh": MAX_ONE_SE_MARGIN_KMH,
            "within_one_se_choose": "lowest_complexity",
            "tie_break": [
                "end_to_end_coverage_desc",
                "block_macro_rmse_asc",
                "config_hash_lexical_asc",
            ],
        },
        "search_budget": {
            "max_candidates_per_stage": MAX_CANDIDATES_PER_STAGE,
            "max_tuned_scalars_per_stage": MAX_TUNED_SCALARS_PER_STAGE,
        },
    }


def validate_tuning_protocol(payload: Mapping[str, object]) -> None:
    message = "UTFPR tuning protocol payload differs from the v3 contract"
    try:
        _validate_json_native(payload)
        matches = canonical_hash(payload) == canonical_hash(tuning_protocol_payload())
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not matches:
        raise ValueError(message)


def _validate_json_native(value: object, active: set[int] | None = None) -> None:
    value_type = type(value)
    if value is None or value_type in (bool, int, str):
        return
    if value_type is float:
        if not math.isfinite(cast(float, value)):
            raise ValueError("UTFPR tuning protocol floats must be finite")
        return
    if value_type not in (dict, list):
        raise TypeError("UTFPR tuning protocol values must use JSON-native types")

    active = set() if active is None else active
    identity = id(value)
    if identity in active:
        raise ValueError("UTFPR tuning protocol must not contain cycles")
    active.add(identity)
    if value_type is dict:
        for key, item in cast(dict[object, object], value).items():
            if type(key) is not str:
                raise TypeError("UTFPR tuning protocol mapping keys must be strings")
            _validate_json_native(item, active)
    else:
        for item in cast(list[object], value):
            _validate_json_native(item, active)
    active.remove(identity)


def _non_negative_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _normalize_flat_scalar_config(
    config: Mapping[str, object],
    label: str,
) -> tuple[tuple[str, object], ...]:
    if not isinstance(config, Mapping):
        raise ValueError(f"{label} must be a flat JSON scalar mapping")
    normalized: dict[str, object] = {}
    for raw_key, value in config.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError(f"{label} keys must be non-empty strings")
        key = raw_key.strip()
        if key in normalized:
            raise ValueError(f"{label} keys must be unique after normalization")
        if value is not None and type(value) not in {bool, int, float, str}:
            raise ValueError(f"{label} values must be flat JSON scalar values")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{label} float values must be finite")
        if isinstance(value, float) and value == 0.0:
            value = 0.0
        normalized[key] = value
    return tuple(sorted(normalized.items()))


def _normalize_measurement_errors(
    errors: Mapping[str, float],
) -> tuple[tuple[str, float], ...]:
    if not isinstance(errors, Mapping):
        raise ValueError("measurement_errors_kmh must be a mapping")
    normalized: dict[str, float] = {}
    for raw_measurement_id, raw_error in errors.items():
        if not isinstance(raw_measurement_id, str) or not raw_measurement_id.strip():
            raise ValueError("measurement error IDs must be non-empty strings")
        measurement_id = raw_measurement_id.strip()
        if measurement_id in normalized:
            raise ValueError("measurement error IDs must be unique after normalization")
        if type(raw_error) not in {int, float} or not math.isfinite(raw_error):
            raise ValueError("measurement errors must be finite numbers")
        normalized[measurement_id] = float(raw_error)
    return tuple(sorted(normalized.items()))


def _unit_interval_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be finite and in [0, 1]")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite and in [0, 1]")
    normalized = float(value)
    if not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{label} must be finite and in [0, 1]")
    return normalized
