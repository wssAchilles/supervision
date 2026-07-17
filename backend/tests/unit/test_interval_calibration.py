from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from domain.speed.interval_calibration import IntervalCalibrationSample

_PROFILES = ("baseline_regression", "kalman", "adaptive_fusion", "full")


def _calibration_sample(
    profile: str,
    timestamp_s: float,
    normalized_absolute_residual: float,
) -> IntervalCalibrationSample:
    from domain.speed.interval_calibration import IntervalCalibrationSample

    return IntervalCalibrationSample(
        profile=profile,
        timestamp_s=timestamp_s,
        gt_speed_kmh=100.0,
        predicted_speed_kmh=100.0 + normalized_absolute_residual,
        speed_uncertainty_kmh=1.0,
    )


def _shared_profile_samples(
    residuals: tuple[tuple[float, float], ...],
) -> list[IntervalCalibrationSample]:
    return [
        _calibration_sample(profile, timestamp_s, residual)
        for profile in _PROFILES
        for timestamp_s, residual in residuals
    ]


def test_set03_blocks_normalize_residuals_and_split_boundary_seconds() -> None:
    from domain.speed.interval_calibration import (
        IntervalCalibrationSample,
        build_set03_calibration_blocks,
    )

    blocks = build_set03_calibration_blocks(
        [
            IntervalCalibrationSample("full", 0.0, 10.0, 11.0, 2.0),
            IntervalCalibrationSample("full", 59.999, 10.0, 14.0, 2.0),
            IntervalCalibrationSample("full", 60.0, 10.0, 16.0, 2.0),
        ]
    )

    assert [(block.block_id, block.normalized_absolute_residuals) for block in blocks] == [
        ("Set03:000000-000060", (0.5, 2.0)),
        ("Set03:000060-000120", (3.0,)),
    ]


def test_set03_blocks_reject_empty_samples() -> None:
    from domain.speed.interval_calibration import build_set03_calibration_blocks

    with pytest.raises(ValueError, match="at least one calibration sample"):
        build_set03_calibration_blocks([])


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("profile", "other", "unknown calibration profile"),
        ("timestamp_s", -0.1, "timestamp_s must be non-negative"),
        ("timestamp_s", math.inf, "timestamp_s must be a finite number"),
        ("gt_speed_kmh", math.nan, "gt_speed_kmh must be a finite number"),
        ("predicted_speed_kmh", -1.0, "predicted_speed_kmh must be non-negative"),
        ("speed_uncertainty_kmh", 0.0, "speed_uncertainty_kmh must be positive"),
        ("speed_uncertainty_kmh", True, "speed_uncertainty_kmh must be a finite number"),
    ],
)
def test_interval_calibration_sample_rejects_invalid_values(
    field_name: str,
    value: object,
    message: str,
) -> None:
    from domain.speed.interval_calibration import IntervalCalibrationSample

    values: dict[str, object] = {
        "profile": "full",
        "timestamp_s": 0.0,
        "gt_speed_kmh": 10.0,
        "predicted_speed_kmh": 11.0,
        "speed_uncertainty_kmh": 2.0,
    }
    values[field_name] = value

    with pytest.raises(ValueError, match=message):
        IntervalCalibrationSample(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("profile", "block_id", "residuals", "message"),
    [
        ("other", "Set03:000000-000060", (1.0,), "unknown calibration profile"),
        ("full", 1, (1.0,), "block_id must use Set03"),
        ("full", "Set03:000001-000061", (1.0,), "aligned 60 second block"),
        ("full", "Set03:000000-000060", [1.0], "must be a tuple"),
        ("full", "Set03:000000-000060", (), "at least one residual"),
        ("full", "Set03:000000-000060", (math.nan,), "finite number"),
    ],
)
def test_interval_calibration_block_rejects_invalid_values(
    profile: str,
    block_id: object,
    residuals: object,
    message: str,
) -> None:
    from domain.speed.interval_calibration import IntervalCalibrationBlock

    with pytest.raises(ValueError, match=message):
        IntervalCalibrationBlock(profile, block_id, residuals)  # type: ignore[arg-type]


def test_interval_calibration_block_accepts_explicit_set01_namespace() -> None:
    from domain.speed.interval_calibration import IntervalCalibrationBlock

    block = IntervalCalibrationBlock(
        "baseline_regression",
        "Set01:000000-000060",
        (1.0,),
    )

    assert block.block_id == "Set01:000000-000060"


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("profile", "other", "unknown calibration profile"),
        ("calibration", {}, "calibration must be IntervalCalibration"),
        ("p50_radius_ci95", [0.25, 0.75], "p50_radius_ci95 must be a tuple"),
        ("p50_radius_ci95", (0.25,), "p50_radius_ci95 must contain two"),
        ("p50_radius_ci95", (math.nan, 0.75), r"p50_radius_ci95\[0\] must be a finite"),
        ("p50_radius_ci95", (-0.25, 0.75), r"p50_radius_ci95\[0\] must be non-negative"),
        ("p50_radius_ci95", (0.75, 0.25), "p50_radius_ci95 must be ordered"),
        (
            "p50_radius_ci95",
            (1.25, 1.5),
            "P50/P90 confidence interval endpoints must be ordered",
        ),
        (
            "p50_radius_ci95",
            (0.25, 2.5),
            "P50/P90 confidence interval endpoints must be ordered",
        ),
        ("p90_radius_ci95", [1.0, 2.0], "p90_radius_ci95 must be a tuple"),
        ("p90_radius_ci95", (1.0, math.inf), r"p90_radius_ci95\[1\] must be a finite"),
        ("validation_block_ids", [], "validation_block_ids must be a tuple"),
        (
            "validation_block_ids",
            ("Set03:000000-000060",),
            "validation_block_ids must contain at least two",
        ),
        (
            "validation_block_ids",
            ("Set03:000060-000120", "Set03:000000-000060"),
            "validation_block_ids must be sorted",
        ),
        (
            "validation_block_ids",
            ("Set03:000000-000060", "Set03:000000-000060"),
            "validation_block_ids must be unique",
        ),
        (
            "validation_block_ids",
            ("Set03:000000-000060", "Set03:000061-000121"),
            "aligned 60 second block",
        ),
        ("sample_count", True, "sample_count must be a positive integer"),
        ("sample_count", 0, "sample_count must be a positive integer"),
        ("sample_count", 1, "sample_count must cover every validation block"),
        ("cluster_bootstrap_iterations", True, "iterations must be 10000"),
        ("cluster_bootstrap_iterations", 9_999, "iterations must be 10000"),
        ("cluster_bootstrap_seed", False, "seed must be 0"),
        ("cluster_bootstrap_seed", 1, "seed must be 0"),
    ],
)
def test_interval_calibration_fit_rejects_invalid_values(
    field_name: str,
    value: object,
    message: str,
) -> None:
    from domain.speed.interval_calibration import IntervalCalibration, IntervalCalibrationFit

    values: dict[str, object] = {
        "profile": "full",
        "calibration": IntervalCalibration(0.5, 1.5),
        "p50_radius_ci95": (0.25, 0.75),
        "p90_radius_ci95": (1.0, 2.0),
        "validation_block_ids": (
            "Set03:000000-000060",
            "Set03:000060-000120",
        ),
        "sample_count": 2,
        "cluster_bootstrap_iterations": 10_000,
        "cluster_bootstrap_seed": 0,
    }
    values[field_name] = value

    with pytest.raises(ValueError, match=message):
        IntervalCalibrationFit(**values)  # type: ignore[arg-type]


def test_fit_interval_calibrations_uses_linear_quantiles_and_traces_blocks() -> None:
    from domain.speed.interval_calibration import (
        build_set03_calibration_blocks,
        fit_interval_calibrations_by_profile,
    )

    fits = fit_interval_calibrations_by_profile(
        build_set03_calibration_blocks(
            _shared_profile_samples(((0.0, 0.0), (1.0, 1.0), (60.0, 2.0), (61.0, 3.0)))
        )
    )

    full = fits["full"]
    assert tuple(fits) == _PROFILES
    assert full.calibration.p50_radius == pytest.approx(1.5)
    assert full.calibration.p90_radius == pytest.approx(2.7)
    assert full.validation_block_ids == (
        "Set03:000000-000060",
        "Set03:000060-000120",
    )
    assert full.sample_count == 4
    assert full.cluster_bootstrap_iterations == 10_000
    assert full.cluster_bootstrap_seed == 0
    assert 0.0 <= full.p50_radius_ci95[0] <= full.p50_radius_ci95[1]
    assert 0.0 <= full.p90_radius_ci95[0] <= full.p90_radius_ci95[1]


def test_fit_single_frozen_profile_uses_same_block_bootstrap_contract() -> None:
    from domain.speed.interval_calibration import (
        build_set03_calibration_blocks,
        fit_interval_calibration_for_profile,
    )

    fit = fit_interval_calibration_for_profile(
        build_set03_calibration_blocks(
            [
                _calibration_sample("baseline_regression", 0.0, 0.0),
                _calibration_sample("baseline_regression", 1.0, 1.0),
                _calibration_sample("baseline_regression", 60.0, 2.0),
                _calibration_sample("baseline_regression", 61.0, 3.0),
            ]
        ),
        profile="baseline_regression",
    )

    assert fit.profile == "baseline_regression"
    assert fit.calibration.p50_radius == pytest.approx(1.5)
    assert fit.calibration.p90_radius == pytest.approx(2.7)
    assert fit.validation_block_ids == (
        "Set03:000000-000060",
        "Set03:000060-000120",
    )
    assert fit.sample_count == 4
    assert fit.cluster_bootstrap_iterations == 10_000
    assert fit.cluster_bootstrap_seed == 0


def test_fit_single_frozen_profile_rejects_mixed_profiles() -> None:
    from domain.speed.interval_calibration import (
        build_set03_calibration_blocks,
        fit_interval_calibration_for_profile,
    )

    blocks = build_set03_calibration_blocks(
        [
            _calibration_sample("baseline_regression", 0.0, 1.0),
            _calibration_sample("baseline_regression", 60.0, 2.0),
            _calibration_sample("full", 60.0, 3.0),
        ]
    )

    with pytest.raises(ValueError, match="only the selected profile"):
        fit_interval_calibration_for_profile(blocks, profile="baseline_regression")


def test_fit_single_frozen_profile_rejects_mixed_set_namespaces() -> None:
    from domain.speed.interval_calibration import (
        IntervalCalibrationBlock,
        fit_interval_calibration_for_profile,
    )

    blocks = (
        IntervalCalibrationBlock(
            "baseline_regression",
            "Set01:000000-000060",
            (1.0,),
        ),
        IntervalCalibrationBlock(
            "baseline_regression",
            "Set03:000060-000120",
            (2.0,),
        ),
    )

    with pytest.raises(ValueError, match="one Set namespace"):
        fit_interval_calibration_for_profile(blocks, profile="baseline_regression")


def test_multi_profile_fit_rejects_set01_blocks() -> None:
    from domain.speed.interval_calibration import (
        IntervalCalibrationBlock,
        fit_interval_calibrations_by_profile,
    )

    blocks = tuple(
        IntervalCalibrationBlock(profile, f"Set01:{start:06d}-{start + 60:06d}", (1.0,))
        for profile in _PROFILES
        for start in (0, 60)
    )

    with pytest.raises(ValueError, match="only Set03"):
        fit_interval_calibrations_by_profile(blocks)


@pytest.mark.parametrize(
    ("iterations", "seed", "message"),
    [(9_999, 0, "iterations must be 10000"), (10_000, 1, "seed must be 0")],
)
def test_fit_single_frozen_profile_rejects_bootstrap_drift(
    iterations: int,
    seed: int,
    message: str,
) -> None:
    from domain.speed.interval_calibration import (
        build_set03_calibration_blocks,
        fit_interval_calibration_for_profile,
    )

    blocks = build_set03_calibration_blocks(
        [
            _calibration_sample("baseline_regression", 0.0, 1.0),
            _calibration_sample("baseline_regression", 60.0, 2.0),
        ]
    )

    with pytest.raises(ValueError, match=message):
        fit_interval_calibration_for_profile(
            blocks,
            profile="baseline_regression",
            cluster_bootstrap_iterations=iterations,
            cluster_bootstrap_seed=seed,
        )


def test_fit_interval_calibrations_three_block_golden() -> None:
    from domain.speed.interval_calibration import (
        IntervalCalibrationBlock,
        fit_interval_calibrations_by_profile,
    )

    residual_blocks = (
        ("Set03:000000-000060", (10.0,)),
        ("Set03:000060-000120", (5.0, 50.0)),
        ("Set03:000120-000180", (2.0, 5.0, 5.0, 10.0, 100.0)),
    )
    fits = fit_interval_calibrations_by_profile(
        IntervalCalibrationBlock(profile, block_id, residuals)
        for profile in _PROFILES
        for block_id, residuals in residual_blocks
    )

    full = fits["full"]
    assert (full.calibration.p50_radius, full.calibration.p90_radius) == pytest.approx((7.5, 65.0))
    assert full.p50_radius_ci95 == (5.0, 27.5)
    assert full.p90_radius_ci95 == (10.0, 100.0)


def test_fit_interval_calibrations_is_deterministic_and_profile_isolated() -> None:
    from domain.speed.interval_calibration import (
        build_set03_calibration_blocks,
        fit_interval_calibrations_by_profile,
    )

    base_samples = [
        _calibration_sample(profile, timestamp_s, residual + profile_index * 10.0)
        for profile_index, profile in enumerate(_PROFILES)
        for timestamp_s, residual in ((0.0, 1.0), (60.0, 2.0))
    ]
    base_blocks = build_set03_calibration_blocks(base_samples)
    first = fit_interval_calibrations_by_profile(base_blocks)
    repeated = fit_interval_calibrations_by_profile(base_blocks)
    changed_other_profile = fit_interval_calibrations_by_profile(
        build_set03_calibration_blocks(
            [
                _calibration_sample(
                    profile,
                    timestamp_s,
                    residual + (100.0 if profile == "kalman" else profile_index * 10.0),
                )
                for profile_index, profile in enumerate(_PROFILES)
                for timestamp_s, residual in ((0.0, 1.0), (60.0, 2.0))
            ]
        )
    )

    assert first == repeated
    assert first["full"] == changed_other_profile["full"]
    assert first["full"].calibration != first["kalman"].calibration


def test_cluster_bootstrap_resamples_whole_blocks_with_repetition() -> None:
    from domain.speed.interval_calibration import (
        build_set03_calibration_blocks,
        fit_interval_calibrations_by_profile,
    )

    samples = [
        _calibration_sample(profile, float(index % 59), 0.0)
        for profile in _PROFILES
        for index in range(100)
    ]
    samples.extend(_calibration_sample(profile, 60.0, 10.0) for profile in _PROFILES)

    full = fit_interval_calibrations_by_profile(build_set03_calibration_blocks(samples))["full"]

    assert full.calibration.p90_radius == 0.0
    assert full.p90_radius_ci95 == pytest.approx((0.0, 10.0))


@pytest.mark.parametrize(
    ("iterations", "seed", "message"),
    [
        (9_999, 0, "iterations must be 10000"),
        (True, 0, "iterations must be 10000"),
        (10_000, 1, "seed must be 0"),
        (10_000, False, "seed must be 0"),
    ],
)
def test_fit_interval_calibrations_rejects_bootstrap_contract_drift(
    iterations: object,
    seed: object,
    message: str,
) -> None:
    from domain.speed.interval_calibration import (
        build_set03_calibration_blocks,
        fit_interval_calibrations_by_profile,
    )

    blocks = build_set03_calibration_blocks(_shared_profile_samples(((0.0, 1.0),)))

    with pytest.raises(ValueError, match=message):
        fit_interval_calibrations_by_profile(
            blocks,
            cluster_bootstrap_iterations=iterations,  # type: ignore[arg-type]
            cluster_bootstrap_seed=seed,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "case",
    ["empty", "missing_profile", "single_block", "different_blocks", "duplicate_blocks"],
)
def test_fit_interval_calibrations_rejects_invalid_block_cohorts(case: str) -> None:
    from domain.speed.interval_calibration import (
        IntervalCalibrationBlock,
        build_set03_calibration_blocks,
        fit_interval_calibrations_by_profile,
    )

    blocks: tuple[IntervalCalibrationBlock, ...]
    if case == "empty":
        blocks = ()
        message = "at least one calibration block"
    elif case == "missing_profile":
        blocks = build_set03_calibration_blocks(
            [_calibration_sample(profile, 0.0, 1.0) for profile in _PROFILES if profile != "full"]
        )
        message = "four fixed profiles"
    elif case == "single_block":
        blocks = build_set03_calibration_blocks(_shared_profile_samples(((0.0, 1.0),)))
        message = "at least two common blocks"
    elif case == "different_blocks":
        blocks = build_set03_calibration_blocks(
            [_calibration_sample(profile, 0.0, 1.0) for profile in _PROFILES]
            + [_calibration_sample("full", 60.0, 2.0)]
        )
        message = "same Set03 block IDs"
    else:
        valid_blocks = build_set03_calibration_blocks(_shared_profile_samples(((0.0, 1.0),)))
        blocks = (*valid_blocks, *valid_blocks)
        message = "block IDs must be unique"

    with pytest.raises(ValueError, match=message):
        fit_interval_calibrations_by_profile(blocks)


def test_interval_calibration_preserves_ordered_radii() -> None:
    from domain.speed.interval_calibration import IntervalCalibration

    calibration = IntervalCalibration(p50_radius=0.75, p90_radius=1.8)

    assert calibration.p50_radius == 0.75
    assert calibration.p90_radius == 1.8


@pytest.mark.parametrize(
    ("p50_radius", "p90_radius", "message"),
    [
        (True, 1.0, "p50_radius must be a finite number"),
        (0.5, False, "p90_radius must be a finite number"),
        (math.nan, 1.0, "p50_radius must be a finite number"),
        (0.5, math.inf, "p90_radius must be a finite number"),
        (10**1000, 1.0, "p50_radius must be a finite number"),
        (-0.1, 1.0, "p50_radius must be non-negative"),
        (0.5, -0.1, "p90_radius must be non-negative"),
        (1.1, 1.0, "p50_radius must not exceed p90_radius"),
    ],
)
def test_interval_calibration_rejects_invalid_radii(
    p50_radius: object,
    p90_radius: object,
    message: str,
) -> None:
    from domain.speed.interval_calibration import IntervalCalibration

    with pytest.raises(ValueError, match=message):
        IntervalCalibration(p50_radius=p50_radius, p90_radius=p90_radius)  # type: ignore[arg-type]
