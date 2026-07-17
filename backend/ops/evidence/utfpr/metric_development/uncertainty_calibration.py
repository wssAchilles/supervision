from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from domain.speed.interval_calibration import (
    IntervalCalibrationBlock,
    IntervalCalibrationFit,
    fit_interval_calibration_for_profile,
)

from ops.evidence.core import canonical_hash

_BLOCK_IDS = (
    "Set01:000000-000060",
    "Set01:000060-000120",
    "Set01:000120-000180",
    "Set01:000180-000240",
)
_BOOTSTRAP_ITERATIONS = 10_000
_BOOTSTRAP_SEED = 0
_PROFILES = frozenset({"baseline_regression", "kalman", "adaptive_fusion", "full"})


@dataclass(frozen=True)
class StageUncertaintySample:
    candidate_id: str
    profile: str
    measurement_id: str
    timestamp_s: float
    gt_speed_kmh: float
    predicted_speed_kmh: float
    speed_uncertainty_kmh: float

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id must not be empty")
        if self.profile not in _PROFILES:
            raise ValueError("unknown stage uncertainty profile")
        if not self.measurement_id:
            raise ValueError("measurement_id must not be empty")
        for field_name in (
            "timestamp_s",
            "gt_speed_kmh",
            "predicted_speed_kmh",
            "speed_uncertainty_kmh",
        ):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"{field_name} must be finite and non-negative")
        if not 0.0 <= self.timestamp_s < 240.0:
            raise ValueError("timestamp_s must be inside the four Set01 blocks")
        if self.speed_uncertainty_kmh <= 0.0:
            raise ValueError("speed_uncertainty_kmh must be positive")

    @property
    def block_id(self) -> str:
        return _BLOCK_IDS[min(int(self.timestamp_s // 60.0), 3)]

    @property
    def normalized_absolute_residual(self) -> float:
        return abs(self.predicted_speed_kmh - self.gt_speed_kmh) / self.speed_uncertainty_kmh


def build_set01_stage_uncertainty_calibration(
    samples: Iterable[StageUncertaintySample],
    *,
    candidate_profiles: Mapping[str, str],
    fixed_denominator: int,
    point_success_counts: Mapping[str, int],
    uncertainty_failure_counts: Mapping[str, int],
) -> dict[str, object]:
    if (
        isinstance(fixed_denominator, bool)
        or not isinstance(fixed_denominator, int)
        or fixed_denominator <= 0
    ):
        raise ValueError("fixed_denominator must be positive")
    candidate_ids = tuple(sorted(candidate_profiles))
    if (
        not candidate_ids
        or set(point_success_counts) != set(candidate_ids)
        or set(uncertainty_failure_counts) != set(candidate_ids)
    ):
        raise ValueError("uncertainty candidate count mappings differ")

    grouped: dict[str, list[StageUncertaintySample]] = {
        candidate_id: [] for candidate_id in candidate_ids
    }
    seen: set[tuple[str, str]] = set()
    for sample in samples:
        if not isinstance(sample, StageUncertaintySample):
            raise TypeError("samples must contain StageUncertaintySample rows")
        expected_profile = candidate_profiles.get(sample.candidate_id)
        if expected_profile != sample.profile:
            raise ValueError("uncertainty sample profile differs from candidate")
        identity = (sample.candidate_id, sample.measurement_id)
        if identity in seen:
            raise ValueError("duplicate candidate uncertainty measurement")
        seen.add(identity)
        grouped[sample.candidate_id].append(sample)

    candidates: dict[str, object] = {}
    for candidate_id in candidate_ids:
        profile = candidate_profiles[candidate_id]
        if profile not in _PROFILES:
            raise ValueError("unknown stage uncertainty profile")
        point_success_count = _count(
            point_success_counts[candidate_id],
            "point_success_count",
        )
        uncertainty_failure_count = _count(
            uncertainty_failure_counts[candidate_id],
            "uncertainty_failure_count",
        )
        candidate_samples = sorted(
            grouped[candidate_id],
            key=lambda row: (row.timestamp_s, row.measurement_id),
        )
        calibration_input_hash = canonical_hash(
            [_sample_mapping(sample) for sample in candidate_samples]
        )
        if (
            point_success_count > fixed_denominator
            or len(candidate_samples) + uncertainty_failure_count != point_success_count
        ):
            raise ValueError("uncertainty counts do not preserve point successes")
        base = {
            "profile": profile,
            "fixed_denominator": fixed_denominator,
            "point_success_count": point_success_count,
            "uncertainty_success_count": len(candidate_samples),
            "uncertainty_failure_count": uncertainty_failure_count,
            "measurement_ids_hash": canonical_hash(
                [sample.measurement_id for sample in candidate_samples]
            ),
            "calibration_input_hash": calibration_input_hash,
        }
        by_block = {
            block_id: tuple(sample for sample in candidate_samples if sample.block_id == block_id)
            for block_id in _BLOCK_IDS
        }
        missing_blocks = [block_id for block_id, rows in by_block.items() if not rows]
        if missing_blocks:
            candidates[candidate_id] = {
                **base,
                "calibration_status": "failed",
                "failure_reason": "missing_set01_uncertainty_block",
                "missing_block_ids": missing_blocks,
                "block_oof": None,
                "full_fit": None,
                "calibration_hash": None,
            }
            continue

        blocks = _calibration_blocks(profile, by_block)
        folds: list[dict[str, object]] = []
        oof_rows: list[tuple[float, float, float, float]] = []
        for held_out in _BLOCK_IDS:
            training = [block for block in blocks if block.block_id != held_out]
            fit = fit_interval_calibration_for_profile(training, profile=profile)
            validation = by_block[held_out]
            fold_metrics, fold_rows = _coverage_metrics(validation, fit)
            oof_rows.extend(fold_rows)
            folds.append(
                {
                    "validation_block_id": held_out,
                    "training_block_ids": [block.block_id for block in training],
                    "fit": _fit_mapping(fit),
                    "metrics": fold_metrics,
                }
            )
        final_fit = fit_interval_calibration_for_profile(blocks, profile=profile)
        block_oof = {
            "selection_eligible": False,
            "role": "same_set_block_oof_diagnostic",
            "sample_count": len(oof_rows),
            "metrics": _coverage_rows_mapping(oof_rows),
            "folds": folds,
        }
        final_fit_mapping = {
            **_fit_mapping(final_fit),
            "training_split": "Set01",
            "application_split": "Set03",
            "same_split_application": "forbidden",
        }
        calibration_payload = {
            "candidate_id": candidate_id,
            "measurement_ids_hash": base["measurement_ids_hash"],
            "calibration_input_hash": calibration_input_hash,
            "full_fit": final_fit_mapping,
        }
        candidates[candidate_id] = {
            **base,
            "calibration_status": "success",
            "failure_reason": None,
            "missing_block_ids": [],
            "block_oof": block_oof,
            "full_fit": final_fit_mapping,
            "calibration_hash": canonical_hash(calibration_payload),
        }

    artifact: dict[str, object] = {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "method": "four_60_second_block_leave_one_out_then_full_fit",
        "candidate_selection_eligible": False,
        "cluster_bootstrap": {
            "iterations": _BOOTSTRAP_ITERATIONS,
            "seed": _BOOTSTRAP_SEED,
            "unit": "60_second_time_block",
        },
        "fixed_denominator": fixed_denominator,
        "calibration_input_hash": canonical_hash(
            [
                _sample_mapping(sample)
                for candidate_id in candidate_ids
                for sample in sorted(
                    grouped[candidate_id],
                    key=lambda row: (row.timestamp_s, row.measurement_id),
                )
            ]
        ),
        "candidates": candidates,
    }
    artifact["artifact_hash"] = canonical_hash(artifact)
    return artifact


def _calibration_blocks(
    profile: str,
    samples_by_block: Mapping[str, tuple[StageUncertaintySample, ...]],
) -> list[IntervalCalibrationBlock]:
    return [
        IntervalCalibrationBlock(
            profile=profile,
            block_id=block_id,
            normalized_absolute_residuals=tuple(
                sample.normalized_absolute_residual for sample in samples_by_block[block_id]
            ),
        )
        for block_id in _BLOCK_IDS
    ]


def _coverage_metrics(
    samples: tuple[StageUncertaintySample, ...],
    fit: IntervalCalibrationFit,
) -> tuple[dict[str, object], list[tuple[float, float, float, float]]]:
    p50 = fit.calibration.p50_radius
    p90 = fit.calibration.p90_radius
    rows = [
        (
            float(
                abs(sample.predicted_speed_kmh - sample.gt_speed_kmh)
                <= p50 * sample.speed_uncertainty_kmh
            ),
            float(
                abs(sample.predicted_speed_kmh - sample.gt_speed_kmh)
                <= p90 * sample.speed_uncertainty_kmh
            ),
            2.0 * p50 * sample.speed_uncertainty_kmh,
            2.0 * p90 * sample.speed_uncertainty_kmh,
        )
        for sample in samples
    ]
    return _coverage_rows_mapping(rows), rows


def _coverage_rows_mapping(
    rows: list[tuple[float, float, float, float]],
) -> dict[str, object]:
    if not rows:
        raise ValueError("uncertainty coverage requires samples")
    return {
        "n": len(rows),
        "p50_coverage": statistics.fmean(row[0] for row in rows),
        "p90_coverage": statistics.fmean(row[1] for row in rows),
        "p50_mean_width_kmh": statistics.fmean(row[2] for row in rows),
        "p90_mean_width_kmh": statistics.fmean(row[3] for row in rows),
    }


def _fit_mapping(fit: IntervalCalibrationFit) -> dict[str, object]:
    return {
        "profile": fit.profile,
        "calibration": {
            "p50_radius": fit.calibration.p50_radius,
            "p90_radius": fit.calibration.p90_radius,
        },
        "p50_radius_ci95": list(fit.p50_radius_ci95),
        "p90_radius_ci95": list(fit.p90_radius_ci95),
        "validation_block_ids": list(fit.validation_block_ids),
        "sample_count": fit.sample_count,
        "cluster_bootstrap_iterations": fit.cluster_bootstrap_iterations,
        "cluster_bootstrap_seed": fit.cluster_bootstrap_seed,
    }


def _sample_mapping(sample: StageUncertaintySample) -> dict[str, object]:
    return {
        "candidate_id": sample.candidate_id,
        "profile": sample.profile,
        "measurement_id": sample.measurement_id,
        "block_id": sample.block_id,
        "timestamp_s": sample.timestamp_s,
        "gt_speed_kmh": sample.gt_speed_kmh,
        "predicted_speed_kmh": sample.predicted_speed_kmh,
        "speed_uncertainty_kmh": sample.speed_uncertainty_kmh,
    }


def _count(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value
