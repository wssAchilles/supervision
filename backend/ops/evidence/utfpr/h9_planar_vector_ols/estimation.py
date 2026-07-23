from __future__ import annotations

import math

from domain.speed.interval_estimation import _linear_fit, _maximum_frame_gap

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h9_planar_vector_ols.contracts import (
    H9_MAX_SOURCE_FRAME_GAP,
    H9_MIN_FRAME_COVERAGE,
    H9_MIN_SAMPLES,
    H9_MIN_SPAN_S,
    H9_PROJECTION_CHART_IDS,
    H9_STRUCTURAL_CONDITIONS_HASH,
    H9RawObservation,
    H9RawPrediction,
    H9RawWindow,
    H9SelectionError,
    H9SelectionMetadataV1,
)


def estimate_h9_raw(window: H9RawWindow) -> H9RawPrediction:
    """Fit the frozen H9 planar-vector OLS from one structural selection."""

    if type(window) is not H9RawWindow:
        raise TypeError("window must be an exact H9RawWindow")
    selected = _select_observations(window)
    timestamps = [observation.timestamp_s for observation in selected]
    try:
        beta_x, _ = _linear_fit(
            timestamps,
            [observation.world_x_m for observation in selected],
        )
        beta_y, _ = _linear_fit(
            timestamps,
            [observation.world_y_m for observation in selected],
        )
    except (ArithmeticError, ValueError) as exc:
        raise H9SelectionError("raw_failure_rank") from exc

    raw_speed_kmh = 3.6 * math.hypot(beta_x, beta_y)
    if not all(math.isfinite(value) for value in (beta_x, beta_y, raw_speed_kmh)):
        raise H9SelectionError("raw_failure_rank")

    selection = _selection_metadata(window, selected)
    selection_hash = canonical_hash(selection.to_mapping())
    return H9RawPrediction(
        measurement_id=window.measurement_id,
        tracker_id=window.tracker_id,
        component_id=window.component_id,
        frame_start=window.frame_start,
        frame_end=window.frame_end,
        beta_x_mps=beta_x,
        beta_y_mps=beta_y,
        raw_speed_kmh=raw_speed_kmh,
        selection_hash=selection_hash,
        selection=selection,
    )


def _select_observations(window: H9RawWindow) -> tuple[H9RawObservation, ...]:
    if not window.observations:
        raise H9SelectionError("raw_failure_no_observations")

    selected = tuple(
        sorted(
            (
                observation
                for observation in window.observations
                if observation.tracker_id == window.tracker_id
                and observation.component_id == window.component_id
                and window.frame_start <= observation.frame_index <= window.frame_end
            ),
            key=lambda observation: (
                observation.frame_index,
                observation.timestamp_s,
                observation.tracker_id,
                observation.component_id,
            ),
        )
    )
    if not selected:
        raise H9SelectionError("raw_failure_no_observations")

    frame_indices = tuple(observation.frame_index for observation in selected)
    timestamps = tuple(observation.timestamp_s for observation in selected)
    if len(set(frame_indices)) != len(frame_indices):
        raise H9SelectionError("raw_failure_duplicate_frame")
    if len(set(timestamps)) != len(timestamps):
        raise H9SelectionError("raw_failure_duplicate_timestamp")
    if any(
        current <= previous for previous, current in zip(timestamps, timestamps[1:], strict=False)
    ):
        raise H9SelectionError("raw_failure_non_monotonic_timestamps")

    charts = {observation.projection_chart_id for observation in selected}
    if len(charts) != 1 or not charts <= H9_PROJECTION_CHART_IDS:
        raise H9SelectionError("raw_failure_projection_chart")
    if len(selected) < H9_MIN_SAMPLES:
        raise H9SelectionError("raw_failure_insufficient_samples")

    selected_span_s = timestamps[-1] - timestamps[0]
    if selected_span_s < H9_MIN_SPAN_S:
        raise H9SelectionError("raw_failure_insufficient_span")

    maximum_source_frame_gap = _maximum_frame_gap(
        list(frame_indices),
        window.frame_start,
        window.frame_end,
    )
    if maximum_source_frame_gap > H9_MAX_SOURCE_FRAME_GAP:
        raise H9SelectionError("raw_failure_frame_gap_exceeded")

    expected_frame_count = window.frame_end - window.frame_start + 1
    frame_coverage = len(frame_indices) / expected_frame_count
    if frame_coverage < H9_MIN_FRAME_COVERAGE:
        raise H9SelectionError("raw_failure_insufficient_frame_coverage")
    return selected


def _selection_metadata(
    window: H9RawWindow,
    selected: tuple[H9RawObservation, ...],
) -> H9SelectionMetadataV1:
    frame_indices = tuple(observation.frame_index for observation in selected)
    timestamps = tuple(observation.timestamp_s for observation in selected)
    return H9SelectionMetadataV1(
        measurement_id=window.measurement_id,
        tracker_id=window.tracker_id,
        component_id=window.component_id,
        frame_start=window.frame_start,
        frame_end=window.frame_end,
        selected_frame_indices=frame_indices,
        selected_timestamps_s=timestamps,
        selected_observation_count=len(selected),
        selected_span_s=timestamps[-1] - timestamps[0],
        maximum_source_frame_gap=_maximum_frame_gap(
            list(frame_indices),
            window.frame_start,
            window.frame_end,
        ),
        projection_chart_id=selected[0].projection_chart_id,
        selected_observations_hash=canonical_hash(
            [observation.to_mapping() for observation in selected]
        ),
        structural_conditions_hash=H9_STRUCTURAL_CONDITIONS_HASH,
    )
