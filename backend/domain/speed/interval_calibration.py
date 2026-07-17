from __future__ import annotations

import math
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass

_PROFILE_NAMES = (
    "baseline_regression",
    "kalman",
    "adaptive_fusion",
    "full",
)
_CALIBRATION_PROFILE_NAMES = (*_PROFILE_NAMES, "interval_ols")
_BOOTSTRAP_ITERATIONS = 10_000
_BOOTSTRAP_SEED = 0


@dataclass(frozen=True)
class IntervalCalibrationSample:
    """One eligible Set03 speed sample used for interval calibration."""

    profile: str
    timestamp_s: float
    gt_speed_kmh: float
    predicted_speed_kmh: float
    speed_uncertainty_kmh: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "profile", _validated_profile(self.profile))
        object.__setattr__(self, "timestamp_s", _validated_radius(self.timestamp_s, "timestamp_s"))
        object.__setattr__(
            self,
            "gt_speed_kmh",
            _validated_radius(self.gt_speed_kmh, "gt_speed_kmh"),
        )
        object.__setattr__(
            self,
            "predicted_speed_kmh",
            _validated_radius(self.predicted_speed_kmh, "predicted_speed_kmh"),
        )
        uncertainty = _validated_radius(self.speed_uncertainty_kmh, "speed_uncertainty_kmh")
        if uncertainty == 0.0:
            raise ValueError("speed_uncertainty_kmh must be positive")
        object.__setattr__(self, "speed_uncertainty_kmh", uncertainty)

    @property
    def normalized_absolute_residual(self) -> float:
        return abs(self.predicted_speed_kmh - self.gt_speed_kmh) / self.speed_uncertainty_kmh


@dataclass(frozen=True)
class IntervalCalibrationBlock:
    profile: str
    block_id: str
    normalized_absolute_residuals: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "profile", _validated_profile(self.profile))
        object.__setattr__(self, "block_id", _validated_block_id(self.block_id))
        if not isinstance(self.normalized_absolute_residuals, tuple):
            raise ValueError("normalized_absolute_residuals must be a tuple")
        if not self.normalized_absolute_residuals:
            raise ValueError("calibration block must contain at least one residual")
        object.__setattr__(
            self,
            "normalized_absolute_residuals",
            tuple(
                _validated_radius(value, "normalized_absolute_residual")
                for value in self.normalized_absolute_residuals
            ),
        )


def build_set03_calibration_blocks(
    samples: Iterable[IntervalCalibrationSample],
) -> tuple[IntervalCalibrationBlock, ...]:
    grouped: dict[tuple[str, int], list[float]] = {}
    for sample in samples:
        start_s = math.floor(sample.timestamp_s / 60.0) * 60
        grouped.setdefault((sample.profile, start_s), []).append(
            sample.normalized_absolute_residual
        )
    if not grouped:
        raise ValueError("at least one calibration sample is required")
    return tuple(
        IntervalCalibrationBlock(
            profile=profile,
            block_id=f"Set03:{start_s:06d}-{start_s + 60:06d}",
            normalized_absolute_residuals=tuple(residuals),
        )
        for (profile, start_s), residuals in sorted(grouped.items())
    )


@dataclass(frozen=True)
class IntervalCalibration:
    """P50/P90 radii of absolute normalized speed residuals."""

    p50_radius: float
    p90_radius: float

    def __post_init__(self) -> None:
        p50_radius = _validated_radius(self.p50_radius, "p50_radius")
        p90_radius = _validated_radius(self.p90_radius, "p90_radius")
        if p50_radius > p90_radius:
            raise ValueError("p50_radius must not exceed p90_radius")
        object.__setattr__(self, "p50_radius", p50_radius)
        object.__setattr__(self, "p90_radius", p90_radius)


@dataclass(frozen=True)
class IntervalCalibrationFit:
    profile: str
    calibration: IntervalCalibration
    p50_radius_ci95: tuple[float, float]
    p90_radius_ci95: tuple[float, float]
    validation_block_ids: tuple[str, ...]
    sample_count: int
    cluster_bootstrap_iterations: int
    cluster_bootstrap_seed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "profile", _validated_profile(self.profile))
        if not isinstance(self.calibration, IntervalCalibration):
            raise ValueError("calibration must be IntervalCalibration")
        object.__setattr__(
            self,
            "p50_radius_ci95",
            _validated_ci95(self.p50_radius_ci95, "p50_radius_ci95"),
        )
        object.__setattr__(
            self,
            "p90_radius_ci95",
            _validated_ci95(self.p90_radius_ci95, "p90_radius_ci95"),
        )
        if (
            self.p50_radius_ci95[0] > self.p90_radius_ci95[0]
            or self.p50_radius_ci95[1] > self.p90_radius_ci95[1]
        ):
            raise ValueError("P50/P90 confidence interval endpoints must be ordered")
        object.__setattr__(
            self,
            "validation_block_ids",
            _validated_block_ids(self.validation_block_ids),
        )
        if type(self.sample_count) is not int or self.sample_count <= 0:
            raise ValueError("sample_count must be a positive integer")
        if self.sample_count < len(self.validation_block_ids):
            raise ValueError("sample_count must cover every validation block")
        if (
            type(self.cluster_bootstrap_iterations) is not int
            or self.cluster_bootstrap_iterations != _BOOTSTRAP_ITERATIONS
        ):
            raise ValueError("cluster bootstrap iterations must be 10000")
        if (
            type(self.cluster_bootstrap_seed) is not int
            or self.cluster_bootstrap_seed != _BOOTSTRAP_SEED
        ):
            raise ValueError("cluster bootstrap seed must be 0")


def fit_interval_calibrations_by_profile(
    blocks: Iterable[IntervalCalibrationBlock],
    *,
    cluster_bootstrap_iterations: int = _BOOTSTRAP_ITERATIONS,
    cluster_bootstrap_seed: int = _BOOTSTRAP_SEED,
) -> dict[str, IntervalCalibrationFit]:
    if (
        type(cluster_bootstrap_iterations) is not int
        or cluster_bootstrap_iterations != _BOOTSTRAP_ITERATIONS
    ):
        raise ValueError("cluster bootstrap iterations must be 10000")
    if type(cluster_bootstrap_seed) is not int or cluster_bootstrap_seed != _BOOTSTRAP_SEED:
        raise ValueError("cluster bootstrap seed must be 0")

    rows = list(blocks)
    if not rows:
        raise ValueError("at least one calibration block is required")
    if any(not block.block_id.startswith("Set03:") for block in rows):
        raise ValueError("multi-profile calibration accepts only Set03 blocks")
    grouped: dict[str, list[IntervalCalibrationBlock]] = {}
    for block in rows:
        grouped.setdefault(block.profile, []).append(block)
    if set(grouped) != set(_PROFILE_NAMES):
        raise ValueError("calibration fit requires all four fixed profiles")

    ordered_blocks = {
        profile: sorted(grouped[profile], key=lambda block: block.block_id)
        for profile in _PROFILE_NAMES
    }
    if any(
        len({block.block_id for block in profile_blocks}) != len(profile_blocks)
        for profile_blocks in ordered_blocks.values()
    ):
        raise ValueError("calibration block IDs must be unique per profile")
    block_id_cohorts = {
        tuple(block.block_id for block in profile_blocks)
        for profile_blocks in ordered_blocks.values()
    }
    if len(block_id_cohorts) != 1:
        raise ValueError("all profiles must use the same Set03 block IDs")
    if len(next(iter(block_id_cohorts))) < 2:
        raise ValueError("calibration fit requires at least two common blocks")

    return {
        profile: _fit_profile_calibration(
            profile,
            profile_blocks,
            cluster_bootstrap_iterations=cluster_bootstrap_iterations,
            cluster_bootstrap_seed=cluster_bootstrap_seed,
        )
        for profile, profile_blocks in ordered_blocks.items()
    }


def fit_interval_calibration_for_profile(
    blocks: Iterable[IntervalCalibrationBlock],
    *,
    profile: str,
    cluster_bootstrap_iterations: int = _BOOTSTRAP_ITERATIONS,
    cluster_bootstrap_seed: int = _BOOTSTRAP_SEED,
) -> IntervalCalibrationFit:
    """Fit one profile from blocks belonging to exactly one dataset split."""
    selected_profile = _validated_profile(profile)
    if (
        type(cluster_bootstrap_iterations) is not int
        or cluster_bootstrap_iterations != _BOOTSTRAP_ITERATIONS
    ):
        raise ValueError("cluster bootstrap iterations must be 10000")
    if type(cluster_bootstrap_seed) is not int or cluster_bootstrap_seed != _BOOTSTRAP_SEED:
        raise ValueError("cluster bootstrap seed must be 0")

    rows = list(blocks)
    if not rows:
        raise ValueError("at least one calibration block is required")
    if any(block.profile != selected_profile for block in rows):
        raise ValueError("calibration blocks must contain only the selected profile")
    ordered = sorted(rows, key=lambda block: block.block_id)
    block_ids = [block.block_id for block in ordered]
    if len(set(block_ids)) != len(block_ids):
        raise ValueError("calibration block IDs must be unique")
    if len({block_id.split(":", 1)[0] for block_id in block_ids}) != 1:
        raise ValueError("calibration blocks must use one Set namespace")
    if len(block_ids) < 2:
        raise ValueError("calibration fit requires at least two blocks")
    return _fit_profile_calibration(
        selected_profile,
        ordered,
        cluster_bootstrap_iterations=cluster_bootstrap_iterations,
        cluster_bootstrap_seed=cluster_bootstrap_seed,
    )


def _fit_profile_calibration(
    profile: str,
    blocks: list[IntervalCalibrationBlock],
    *,
    cluster_bootstrap_iterations: int,
    cluster_bootstrap_seed: int,
) -> IntervalCalibrationFit:
    residual_blocks = [block.normalized_absolute_residuals for block in blocks]
    residuals = [residual for block in residual_blocks for residual in block]
    p50_radius, p90_radius = _linear_quantile_pair(residuals, 0.5, 0.9)

    rng = random.Random(cluster_bootstrap_seed)
    bootstrap_p50: list[float] = []
    bootstrap_p90: list[float] = []
    for _ in range(cluster_bootstrap_iterations):
        resampled = [
            residual
            for _ in residual_blocks
            for residual in residual_blocks[rng.randrange(len(residual_blocks))]
        ]
        p50_sample, p90_sample = _linear_quantile_pair(
            resampled,
            0.5,
            0.9,
        )
        bootstrap_p50.append(p50_sample)
        bootstrap_p90.append(p90_sample)

    return IntervalCalibrationFit(
        profile=profile,
        calibration=IntervalCalibration(p50_radius=p50_radius, p90_radius=p90_radius),
        p50_radius_ci95=_linear_quantile_pair(bootstrap_p50, 0.025, 0.975),
        p90_radius_ci95=_linear_quantile_pair(bootstrap_p90, 0.025, 0.975),
        validation_block_ids=tuple(block.block_id for block in blocks),
        sample_count=len(residuals),
        cluster_bootstrap_iterations=cluster_bootstrap_iterations,
        cluster_bootstrap_seed=cluster_bootstrap_seed,
    )


def _linear_quantile_pair(
    values: Iterable[float],
    lower: float,
    upper: float,
) -> tuple[float, float]:
    ordered = sorted(values)
    return (
        _linear_quantile(ordered, lower),
        _linear_quantile(ordered, upper),
    )


def _linear_quantile(ordered: list[float], quantile: float) -> float:
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _validated_profile(value: object) -> str:
    if not isinstance(value, str) or value not in _CALIBRATION_PROFILE_NAMES:
        raise ValueError(f"unknown calibration profile: {value}")
    return value


def _validated_block_id(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("block_id must use Set03 or Set01:start-end with ASCII digits")
    match = re.fullmatch(r"Set(?:01|03):([0-9]{6})-([0-9]{6})", value)
    if match is None:
        raise ValueError("block_id must use Set03 or Set01:start-end with ASCII digits")
    start_s, end_s = (int(part) for part in match.groups())
    if start_s % 60 != 0 or end_s - start_s != 60:
        raise ValueError("block_id must be an aligned 60 second block")
    return value


def _validated_block_ids(value: object) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise ValueError("validation_block_ids must be a tuple")
    if len(value) < 2:
        raise ValueError("validation_block_ids must contain at least two block IDs")
    block_ids = tuple(_validated_block_id(block_id) for block_id in value)
    if len(set(block_ids)) != len(block_ids):
        raise ValueError("validation_block_ids must be unique")
    if block_ids != tuple(sorted(block_ids)):
        raise ValueError("validation_block_ids must be sorted")
    return block_ids


def validate_interval_calibration_block_ids(value: object) -> tuple[str, ...]:
    return _validated_block_ids(value)


def _validated_ci95(value: object, field_name: str) -> tuple[float, float]:
    if not isinstance(value, tuple):
        raise ValueError(f"{field_name} must be a tuple")
    if len(value) != 2:
        raise ValueError(f"{field_name} must contain two values")
    lower = _validated_radius(value[0], f"{field_name}[0]")
    upper = _validated_radius(value[1], f"{field_name}[1]")
    if lower > upper:
        raise ValueError(f"{field_name} must be ordered")
    return (lower, upper)


def _validated_radius(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    try:
        radius = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field_name} must be a finite number") from exc
    if not math.isfinite(radius):
        raise ValueError(f"{field_name} must be a finite number")
    if radius < 0.0:
        raise ValueError(f"{field_name} must be non-negative")
    return radius
