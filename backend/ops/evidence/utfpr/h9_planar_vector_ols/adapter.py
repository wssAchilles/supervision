from __future__ import annotations

from collections.abc import Sequence

from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.utfpr.evaluation_queue import FrozenAssociationWindow
from ops.evidence.utfpr.h9_planar_vector_ols.contracts import (
    H9ContractError,
    H9RawObservation,
    H9RawWindow,
)

_LANE_TO_PROJECTION_CHART = {
    "1": "utfpr_v2_chart_1",
    "2": "utfpr_v2_chart_2",
    "3": "utfpr_v2_chart_3",
}


def adapt_metric_observation_v2(row: MetricObservationV2) -> H9RawObservation:
    """Narrow one exact V2 observation to the fields allowed by H9."""

    if type(row) is not MetricObservationV2:
        raise TypeError("row must be an exact MetricObservationV2")
    return _adapt_selected_observation(
        row,
        tracker_id=row.tracker_id,
        component_id=row.component_id,
        frame_index=row.frame_index,
    )


def adapt_h9_raw_window(
    window: FrozenAssociationWindow,
    observations: Sequence[MetricObservationV2],
) -> H9RawWindow:
    """Filter by frozen identity/window before reading H9's late V2 fields."""

    if type(window) is not FrozenAssociationWindow:
        raise TypeError("window must be an exact FrozenAssociationWindow")
    if not isinstance(observations, Sequence):
        raise TypeError("observations must be a sequence")

    measurement_id = window.measurement_id
    tracker_id = window.tracker_id
    component_id = window.component_id
    frame_start = window.frame_start
    frame_end = window.frame_end
    selected: list[H9RawObservation] = []
    for row in observations:
        if type(row) is not MetricObservationV2:
            raise TypeError("each observation must be an exact MetricObservationV2")
        row_tracker_id = row.tracker_id
        row_component_id = row.component_id
        row_frame_index = row.frame_index
        if (
            row_tracker_id != tracker_id
            or row_component_id != component_id
            or not frame_start <= row_frame_index <= frame_end
        ):
            continue
        selected.append(
            _adapt_selected_observation(
                row,
                tracker_id=row_tracker_id,
                component_id=row_component_id,
                frame_index=row_frame_index,
            )
        )

    selected.sort(
        key=lambda observation: (
            observation.frame_index,
            observation.timestamp_s,
            observation.tracker_id,
            observation.component_id,
        )
    )
    return H9RawWindow(
        measurement_id=measurement_id,
        tracker_id=tracker_id,
        component_id=component_id,
        frame_start=frame_start,
        frame_end=frame_end,
        observations=tuple(selected),
    )


def _adapt_selected_observation(
    row: MetricObservationV2,
    *,
    tracker_id: int,
    component_id: int,
    frame_index: int,
) -> H9RawObservation:
    lane_id = row.lane_id
    projection_chart_id = _LANE_TO_PROJECTION_CHART.get(lane_id or "")
    if projection_chart_id is None:
        raise H9ContractError("raw_failure_projection_chart")
    timestamp_s = row.timestamp_s
    world_point_m = row.world_point_m
    return H9RawObservation(
        tracker_id=tracker_id,
        component_id=component_id,
        frame_index=frame_index,
        timestamp_s=timestamp_s,
        world_x_m=world_point_m[0],
        world_y_m=world_point_m[1],
        projection_chart_id=projection_chart_id,
    )
