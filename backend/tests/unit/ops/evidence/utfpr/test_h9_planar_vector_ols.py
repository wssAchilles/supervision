from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, replace
from typing import Any

import pytest
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.evaluation_queue import _FIXED_CONDITIONS
from ops.evidence.utfpr.h9_planar_vector_ols import (
    H9_STRUCTURAL_CONDITIONS,
    H9_STRUCTURAL_CONDITIONS_HASH,
    H9ContractError,
    H9RawObservation,
    H9RawWindow,
    H9SelectionError,
    estimate_h9_raw,
    estimation,
)


def _observations(
    *,
    x_slope: float = 3.0,
    y_slope: float = 4.0,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
    chart_id: str = "utfpr_v2_chart_1",
) -> list[dict[str, object]]:
    return [
        {
            "tracker_id": 7,
            "component_id": 2,
            "frame_index": frame_index,
            "timestamp_s": timestamp_s,
            "world_x_m": x_offset + x_slope * timestamp_s,
            "world_y_m": y_offset + y_slope * timestamp_s,
            "projection_chart_id": chart_id,
        }
        for frame_index, timestamp_s in enumerate(
            (0.0, 0.03, 0.09, 0.14, 0.21, 0.29, 0.34, 0.39, 0.47)
        )
    ]


def _window(
    observations: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "measurement_id": "measurement-001",
        "tracker_id": 7,
        "component_id": 2,
        "frame_start": 0,
        "frame_end": 8,
        "observations": observations if observations is not None else _observations(),
    }


def _estimate(
    observations: list[dict[str, object]] | None = None,
):
    return estimate_h9_raw(H9RawWindow.from_mapping(_window(observations)))


def test_planar_345_motion_is_18_kmh_and_fits_share_one_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[float, ...]] = []
    real_linear_fit = estimation._linear_fit

    def recording_fit(
        timestamps: list[float],
        positions: list[float],
        weights: list[float] | None = None,
    ) -> tuple[float, float]:
        calls.append(tuple(timestamps))
        return real_linear_fit(timestamps, positions, weights)

    monkeypatch.setattr(estimation, "_linear_fit", recording_fit)

    prediction = _estimate()

    assert prediction.beta_x_mps == pytest.approx(3.0)
    assert prediction.beta_y_mps == pytest.approx(4.0)
    assert prediction.raw_speed_kmh == pytest.approx(18.0)
    assert len(calls) == 2
    assert calls[0] == calls[1] == prediction.selection.selected_timestamps_s
    assert prediction.selection.selected_frame_indices == tuple(range(9))
    assert len(prediction.selection.selected_observations_hash) == 64
    assert len(prediction.selection_hash) == 64


def test_translation_and_orthogonal_rotation_preserve_speed() -> None:
    base = _estimate()
    translated = _estimate(_observations(x_offset=123.0, y_offset=-77.0))
    rotated = _estimate(_observations(x_slope=-4.0, y_slope=3.0))

    assert translated.raw_speed_kmh == pytest.approx(base.raw_speed_kmh)
    assert rotated.raw_speed_kmh == pytest.approx(base.raw_speed_kmh)


def test_exact_dtos_reject_excluded_fields_and_are_immutable() -> None:
    observation = _observations()[0]
    for forbidden in (
        "lane_id",
        "truth_speed",
        "world_covariance_m2",
        "profile",
        "auxiliary_velocity_kmh",
    ):
        with pytest.raises(H9ContractError, match="exact fields"):
            H9RawObservation.from_mapping({**observation, forbidden: object()})

    with pytest.raises(H9ContractError, match="exact fields"):
        H9RawWindow.from_mapping({**_window(), "lane_id": "1"})

    parsed = H9RawObservation.from_mapping(observation)
    with pytest.raises(FrozenInstanceError):
        parsed.frame_index = 99  # type: ignore[misc]


def test_output_is_deterministic_and_contains_no_excluded_fields() -> None:
    first = _estimate()
    second = _estimate()

    assert first.to_mapping() == second.to_mapping()
    assert first.selection_hash == second.selection_hash
    assert set(first.to_mapping()) == {
        "measurement_id",
        "tracker_id",
        "component_id",
        "frame_start",
        "frame_end",
        "beta_x_mps",
        "beta_y_mps",
        "raw_speed_kmh",
        "selection_hash",
        "selection",
    }
    serialized = repr(first.to_mapping())
    for forbidden in (
        "lane_id",
        "truth_speed",
        "covariance",
        "profile",
        "auxiliary_velocity",
    ):
        assert forbidden not in serialized
    parsed_window = H9RawWindow.from_mapping(_window())
    assert first.selection.selected_observations_hash == canonical_hash(
        [observation.to_mapping() for observation in parsed_window.observations]
    )


def test_direct_and_parsed_numeric_inputs_have_identical_canonical_selection() -> None:
    observation_mappings = [
        {
            "tracker_id": 7,
            "component_id": 2,
            "frame_index": index,
            "timestamp_s": index,
            "world_x_m": 3 * index,
            "world_y_m": 4 * index,
            "projection_chart_id": "utfpr_v2_chart_1",
        }
        for index in range(9)
    ]
    direct_observations = tuple(
        H9RawObservation(
            tracker_id=7,
            component_id=2,
            frame_index=index,
            timestamp_s=index,
            world_x_m=3 * index,
            world_y_m=4 * index,
            projection_chart_id="utfpr_v2_chart_1",
        )
        for index in range(9)
    )
    direct = H9RawWindow(
        measurement_id="measurement-001",
        tracker_id=7,
        component_id=2,
        frame_start=0,
        frame_end=8,
        observations=direct_observations,
    )
    parsed = H9RawWindow.from_mapping(_window(observation_mappings))

    direct_prediction = estimate_h9_raw(direct)
    parsed_prediction = estimate_h9_raw(parsed)

    assert direct.to_mapping() == parsed.to_mapping()
    assert direct_prediction.selection.selected_observations_hash == (
        parsed_prediction.selection.selected_observations_hash
    )
    assert direct_prediction.selection_hash == parsed_prediction.selection_hash


def test_zero_speed_is_a_valid_raw_success() -> None:
    prediction = _estimate(_observations(x_slope=0.0, y_slope=0.0))

    assert prediction.raw_speed_kmh == 0.0
    assert prediction.beta_x_mps == 0.0
    assert prediction.beta_y_mps == 0.0

    signed_zero = replace(
        prediction,
        beta_x_mps=-0.0,
        beta_y_mps=-0.0,
        raw_speed_kmh=-0.0,
    )
    assert signed_zero.beta_x_mps == 0.0
    assert signed_zero.beta_y_mps == 0.0
    assert signed_zero.raw_speed_kmh == 0.0
    assert "-0.0" not in repr(signed_zero.to_mapping())


def test_h9_structural_contract_matches_the_frozen_evaluation_queue() -> None:
    assert dict(H9_STRUCTURAL_CONDITIONS) == _FIXED_CONDITIONS
    assert canonical_hash(dict(H9_STRUCTURAL_CONDITIONS)) == (H9_STRUCTURAL_CONDITIONS_HASH)


def test_foreign_identity_rows_are_excluded_from_the_shared_selection() -> None:
    expected = _estimate()
    observations = [
        *_observations(),
        {
            **_observations()[0],
            "tracker_id": 99,
            "component_id": 99,
            "projection_chart_id": "foreign_unregistered_chart",
            "world_x_m": 10000.0,
            "world_y_m": 10000.0,
        },
    ]

    actual = _estimate(observations)

    assert actual.raw_speed_kmh == pytest.approx(expected.raw_speed_kmh)
    assert actual.selection_hash == expected.selection_hash

    only_foreign = [{**row, "tracker_id": 99, "component_id": 99} for row in _observations()]
    with pytest.raises(H9SelectionError, match="raw_failure_no_observations"):
        _estimate(only_foreign)


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (
            lambda rows: rows.__setitem__(0, {**rows[0], "projection_chart_id": ""}),
            "raw_failure_projection_chart",
        ),
        (
            lambda rows: rows.__setitem__(
                -1, {**rows[-1], "projection_chart_id": "utfpr_v2_chart_2"}
            ),
            "raw_failure_projection_chart",
        ),
        (
            lambda rows: rows.__setitem__(
                -1, {**rows[-1], "projection_chart_id": "unregistered_chart"}
            ),
            "raw_failure_projection_chart",
        ),
        (
            lambda rows: rows.__setitem__(0, {**rows[0], "world_x_m": math.inf}),
            "finite number",
        ),
        (
            lambda rows: rows.__setitem__(-1, {**rows[-1], "frame_index": rows[-2]["frame_index"]}),
            "raw_failure_duplicate_frame",
        ),
        (
            lambda rows: rows.__setitem__(-1, {**rows[-1], "timestamp_s": rows[-2]["timestamp_s"]}),
            "raw_failure_duplicate_timestamp",
        ),
        (
            lambda rows: rows.__setitem__(-1, {**rows[-1], "timestamp_s": 0.01}),
            "raw_failure_non_monotonic_timestamps",
        ),
    ],
)
def test_invalid_observations_fail_closed(
    mutate: Any,
    reason: str,
) -> None:
    observations = _observations()
    mutate(observations)

    with pytest.raises((H9ContractError, H9SelectionError), match=reason):
        _estimate(observations)


@pytest.mark.parametrize(
    ("observations", "frame_end", "reason"),
    [
        ([], 8, "raw_failure_no_observations"),
        (_observations()[:7], 8, "raw_failure_insufficient_samples"),
        (_observations()[:8], 8, "raw_failure_insufficient_span"),
        (
            [
                {**row, "frame_index": index}
                for row, index in zip(
                    _observations(),
                    (0, 1, 2, 3, 4, 5, 6, 7, 29),
                    strict=True,
                )
            ],
            29,
            "raw_failure_frame_gap_exceeded",
        ),
        (_observations(), 20, "raw_failure_insufficient_frame_coverage"),
    ],
)
def test_structural_conditions_fail_closed(
    observations: list[dict[str, object]],
    frame_end: int,
    reason: str,
) -> None:
    window = _window(observations)
    window["frame_end"] = frame_end

    with pytest.raises(H9SelectionError, match=reason):
        estimate_h9_raw(H9RawWindow.from_mapping(window))


def test_fit_rank_failure_is_reported_without_partial_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def rank_failure(
        timestamps: list[float],
        positions: list[float],
        weights: list[float] | None = None,
    ) -> tuple[float, float]:
        raise ValueError("timestamps must have positive variance")

    monkeypatch.setattr(estimation, "_linear_fit", rank_failure)

    with pytest.raises(H9SelectionError, match="raw_failure_rank"):
        _estimate()


def test_finite_extreme_values_fail_closed_as_rank_failure() -> None:
    timestamps = (
        -1.0e308,
        -7.5e307,
        -5.0e307,
        -2.5e307,
        0.0,
        2.5e307,
        5.0e307,
        7.5e307,
        1.0e308,
    )
    observations = [
        {
            **row,
            "timestamp_s": timestamp,
            "world_x_m": 0.0,
            "world_y_m": 0.0,
        }
        for row, timestamp in zip(_observations(), timestamps, strict=True)
    ]

    with pytest.raises(H9SelectionError, match="raw_failure_rank"):
        _estimate(observations)


def test_exact_concrete_input_types_reject_subclasses() -> None:
    class ObservationSubclass(H9RawObservation):
        pass

    class WindowSubclass(H9RawWindow):
        pass

    base_observation = H9RawObservation.from_mapping(_observations()[0])
    observation_subclass = ObservationSubclass(
        tracker_id=base_observation.tracker_id,
        component_id=base_observation.component_id,
        frame_index=base_observation.frame_index,
        timestamp_s=base_observation.timestamp_s,
        world_x_m=base_observation.world_x_m,
        world_y_m=base_observation.world_y_m,
        projection_chart_id=base_observation.projection_chart_id,
    )
    with pytest.raises(H9ContractError, match="exact H9RawObservation"):
        H9RawWindow(
            measurement_id="measurement-001",
            tracker_id=7,
            component_id=2,
            frame_start=0,
            frame_end=8,
            observations=(observation_subclass,),
        )

    base_window = H9RawWindow.from_mapping(_window())
    window_subclass = WindowSubclass(
        measurement_id=base_window.measurement_id,
        tracker_id=base_window.tracker_id,
        component_id=base_window.component_id,
        frame_start=base_window.frame_start,
        frame_end=base_window.frame_end,
        observations=base_window.observations,
    )
    with pytest.raises(TypeError, match="exact H9RawWindow"):
        estimate_h9_raw(window_subclass)


def test_selection_metadata_rejects_mutability_order_drift_and_hash_drift() -> None:
    selection = _estimate().selection
    invalid_replacements = (
        {"selected_frame_indices": list(selection.selected_frame_indices)},
        {"selected_timestamps_s": list(selection.selected_timestamps_s)},
        {"selected_frame_indices": (0, 1, 2, 3, 4, 5, 7, 6, 8)},
        {"selected_frame_indices": (0, 1, 2, 3, 4, 5, 6, 7, 7)},
        {"selected_timestamps_s": (*selection.selected_timestamps_s[:-1], math.inf)},
        {
            "selected_timestamps_s": (
                *selection.selected_timestamps_s[:-2],
                selection.selected_timestamps_s[-1],
                selection.selected_timestamps_s[-2],
            )
        },
        {"selected_observation_count": selection.selected_observation_count - 1},
        {"structural_conditions_hash": "0" * 64},
    )
    for changes in invalid_replacements:
        with pytest.raises(H9ContractError):
            replace(selection, **changes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "changes",
    [
        {"measurement_id": "different-measurement"},
        {"tracker_id": 8},
        {"component_id": 3},
        {"frame_start": 1},
        {"frame_end": 9},
        {"raw_speed_kmh": 999.0},
        {"beta_x_mps": 999.0},
    ],
)
def test_prediction_rejects_outer_selection_and_speed_formula_mismatches(
    changes: dict[str, object],
) -> None:
    with pytest.raises(H9ContractError):
        replace(_estimate(), **changes)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_id", [True, -1, 1.5])
def test_observation_and_window_ids_reject_bool_float_and_negative(
    invalid_id: object,
) -> None:
    observation = {**_observations()[0], "tracker_id": invalid_id}
    with pytest.raises(H9ContractError, match="nonnegative integer"):
        H9RawObservation.from_mapping(observation)

    window = {**_window(), "component_id": invalid_id}
    with pytest.raises(H9ContractError, match="nonnegative integer"):
        H9RawWindow.from_mapping(window)


def test_exact_key_error_is_stable_for_mixed_key_types() -> None:
    observation: dict[object, object] = {**_observations()[0], 7: "not-a-string-key"}
    with pytest.raises(H9ContractError, match="keys must be strings"):
        H9RawObservation.from_mapping(observation)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "frame_indices",
    [
        tuple(range(0, 20)),
        tuple(range(20, 40)),
    ],
)
def test_inclusive_window_and_equal_gap_coverage_thresholds_pass(
    frame_indices: tuple[int, ...],
) -> None:
    observations = [
        {
            "tracker_id": 7,
            "component_id": 2,
            "frame_index": frame_index,
            "timestamp_s": offset * 0.03,
            "world_x_m": 3.0 * offset * 0.03,
            "world_y_m": 4.0 * offset * 0.03,
            "projection_chart_id": "utfpr_v2_chart_1",
        }
        for offset, frame_index in enumerate(frame_indices)
    ]
    window = _window(observations)
    window["frame_start"] = 0
    window["frame_end"] = 39

    prediction = estimate_h9_raw(H9RawWindow.from_mapping(window))

    assert prediction.raw_speed_kmh == pytest.approx(18.0)
    assert prediction.selection.maximum_source_frame_gap == 20
    assert prediction.selection.selected_observation_count / 40 == 0.5
