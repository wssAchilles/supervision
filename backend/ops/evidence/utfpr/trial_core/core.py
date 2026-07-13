from __future__ import annotations

from collections import defaultdict

from domain.speed.evidence import AssociationStatus, GroundTruthAssociation, SpeedGroundTruthEvent
from domain.speed.interval_estimation import MetricObservationV2, estimate_interval_speed
from infrastructure.benchmarks.utfpr_metric_observations import (
    project_utfpr_metric_observations_v2,
)

from ops.evidence.replay import validate_interval_association_coverage

from .contracts import (
    UTFPRBaseTrialBuild,
    UTFPRBaseTrialConfig,
    UTFPRBaseTrialRecord,
    UTFPRSet01TrialInputs,
    _truth_key,
    _truth_window,
    _validate_input_provenance,
    _validate_set01_truths,
)


def build_set01_base_trial(
    inputs: UTFPRSet01TrialInputs,
    config: UTFPRBaseTrialConfig,
) -> UTFPRBaseTrialBuild:
    if not isinstance(inputs, UTFPRSet01TrialInputs):
        raise TypeError("inputs must be UTFPRSet01TrialInputs")
    if not isinstance(config, UTFPRBaseTrialConfig):
        raise TypeError("config must be UTFPRBaseTrialConfig")
    _validate_input_provenance(inputs)
    truths = tuple(inputs.truths)
    _validate_set01_truths(truths)
    associations = validate_interval_association_coverage(truths, inputs.associations)
    projection = project_utfpr_metric_observations_v2(
        inputs.observation_rows,
        inputs.lanes,
        config.projection_config(),
    )
    by_tracker: dict[int, list[MetricObservationV2]] = defaultdict(list)
    for observation in projection.observations:
        by_tracker[observation.tracker_id].append(observation)

    records: list[UTFPRBaseTrialRecord] = []
    estimation_config = config.estimation_config()
    for truth in truths:
        frame_start, frame_end, eligible_group = _truth_window(truth)
        association = associations[_truth_key(truth)]
        if association.status is not AssociationStatus.ASSOCIATED:
            records.append(_association_excluded_record(truth, association))
            continue
        tracker_id = association.tracker_id
        if tracker_id is None:
            raise ValueError("associated truth is missing tracker_id")
        tracker_observations = by_tracker.get(tracker_id, [])
        window_observations = tuple(
            observation
            for observation in tracker_observations
            if frame_start <= observation.frame_index <= frame_end
        )
        lane_ids = {
            observation.lane_id
            for observation in window_observations
            if observation.lane_id is not None
        }
        observed_lane_id = next(iter(lane_ids)) if len(lane_ids) == 1 else None
        estimate = estimate_interval_speed(
            tracker_observations,
            frame_start=frame_start,
            frame_end=frame_end,
            tracker_ids=(tracker_id,),
            component_id=tracker_id,
            config=estimation_config,
        )
        records.append(
            UTFPRBaseTrialRecord(
                dataset_id=truth.dataset_id,
                clip=truth.clip,
                camera_id=truth.camera_id,
                measurement_id=truth.measurement_id,
                measurement_line=truth.measurement_line,
                eligible_group=eligible_group,
                class_name=truth.class_name,
                frame_start=frame_start,
                frame_end=frame_end,
                tracker_id=tracker_id,
                association_status=association.status,
                association_exclusion_reason=None,
                observed_lane_id=observed_lane_id,
                predicted_speed_kmh=estimate.predicted_speed_kmh,
                sample_count=estimate.sample_count,
                span_s=estimate.span_s,
                frame_coverage=estimate.frame_coverage,
                missing_frame_count=estimate.missing_frame_count,
                maximum_frame_gap=estimate.maximum_frame_gap,
                residual_rms_m=estimate.residual_rms_m,
                estimation_exclusion_reason=(
                    estimate.exclusion_reason.value
                    if estimate.exclusion_reason is not None
                    else None
                ),
            )
        )
    return UTFPRBaseTrialBuild(
        config=config,
        source_hashes=inputs.source_hashes,
        records=tuple(records),
        projected_observation_count=projection.projected_count,
        outside_lane_observation_count=projection.outside_lane_count,
        ambiguous_lane_observation_count=projection.ambiguous_lane_count,
    )


def _association_excluded_record(
    truth: SpeedGroundTruthEvent,
    association: GroundTruthAssociation,
) -> UTFPRBaseTrialRecord:
    frame_start, frame_end, eligible_group = _truth_window(truth)
    expected_frames = frame_end - frame_start + 1
    return UTFPRBaseTrialRecord(
        dataset_id=truth.dataset_id,
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_id=truth.measurement_id,
        measurement_line=truth.measurement_line,
        eligible_group=eligible_group,
        class_name=truth.class_name,
        frame_start=frame_start,
        frame_end=frame_end,
        tracker_id=None,
        association_status=association.status,
        association_exclusion_reason=association.exclusion_reason,
        observed_lane_id=None,
        predicted_speed_kmh=None,
        sample_count=0,
        span_s=0.0,
        frame_coverage=0.0,
        missing_frame_count=expected_frames,
        maximum_frame_gap=expected_frames,
        residual_rms_m=None,
        estimation_exclusion_reason=None,
    )
