from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict

from domain.speed.evidence import AssociationStatus, SpeedGroundTruthEvent
from domain.speed.lane_scale_calibration import (
    LaneScaleCalibrationMode,
    LaneScaleCalibrationSample,
    LaneSpeedCalibration,
    fit_lane_speed_calibration,
)

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.trial_core import (
    UTFPRBaseTrialArtifact,
    UTFPRBaseTrialRecord,
    UTFPRTrialSourceHashes,
)
from ops.evidence.utfpr.tuning import (
    MIN_COMMON_COHORT_PER_BLOCK,
    CandidateDefinition,
    CandidateSelection,
    InnerFold,
    OuterFold,
    TrialFoldResult,
    assign_set01_block,
    build_nested_folds,
    is_training_event_for_fold,
    measurement_midpoint_s,
    select_candidate,
    select_inner_candidate,
    tuning_protocol_payload,
)
from ops.evidence.utfpr.tuning_run.contracts import (
    CalibrationCandidate,
    StageOneCandidate,
    calibration_candidates,
    stage_one_candidates,
)

_SCHEMA_VERSION = 1
_SOURCE_HASH_FIELDS = frozenset(
    {
        "association_artifact_hash",
        "bundle_manifest_sha256",
        "lanes_sha256",
        "matrix_sha256",
        "observation_cache_hash",
        "truth_events_sha256",
    }
)


def build_stage_one_ledger(
    candidate_artifacts: Mapping[str, UTFPRBaseTrialArtifact],
    truths: Iterable[SpeedGroundTruthEvent],
) -> dict[str, object]:
    candidates = stage_one_candidates()
    expected_ids = tuple(candidate.candidate_id for candidate in candidates)
    if tuple(sorted(candidate_artifacts)) != expected_ids:
        raise ValueError("candidate artifacts differ from the stage-one search space")
    candidate_by_id = {candidate.candidate_id: candidate for candidate in candidates}
    candidate_artifact_hashes: dict[str, str] = {}
    candidate_source_hashes: dict[str, dict[str, str]] = {}
    records_by_candidate: dict[str, tuple[UTFPRBaseTrialRecord, ...]] = {}
    for candidate_id in expected_ids:
        artifact_hash, source_hashes = _validate_candidate_artifact(
            candidate_by_id[candidate_id],
            candidate_artifacts[candidate_id],
        )
        candidate_artifact_hashes[candidate_id] = artifact_hash
        candidate_source_hashes[candidate_id] = source_hashes
        records_by_candidate[candidate_id] = tuple(
            sorted(
                candidate_artifacts[candidate_id].records,
                key=lambda row: row.measurement_id,
            )
        )
    source_hashes = _shared_source_hashes(candidate_source_hashes, expected_ids)

    truth_rows = tuple(truths)
    truth_by_id = _truth_by_measurement_id(truth_rows)
    expected_measurement_ids = tuple(sorted(truth_by_id))
    reference_association_identity: tuple[tuple[object, ...], ...] | None = None
    for candidate_id, records in records_by_candidate.items():
        if tuple(record.measurement_id for record in records) != expected_measurement_ids:
            raise ValueError(
                f"candidate {candidate_id} does not preserve the fixed eligible cohort"
            )
        for record in records:
            _validate_record_truth_identity(record, truth_by_id[record.measurement_id])
        association_identity = tuple(_association_identity(record) for record in records)
        if reference_association_identity is None:
            reference_association_identity = association_identity
        elif association_identity != reference_association_identity:
            raise ValueError(
                f"candidate {candidate_id} differs from the frozen association identity"
            )

    folds = build_nested_folds()
    outer_results = tuple(
        _fold_result(
            candidate_by_id[candidate_id].definition,
            fold,
            records_by_candidate[candidate_id],
            truth_by_id,
        )
        for candidate_id in expected_ids
        for fold in folds
    )
    full_selection = select_candidate(outer_results)
    globally_admitted = frozenset(expected_ids) - frozenset(full_selection.ineligible_candidate_ids)

    inner_results = tuple(
        _fold_result(
            candidate_by_id[candidate_id].definition,
            inner_fold,
            records_by_candidate[candidate_id],
            truth_by_id,
        )
        for candidate_id in expected_ids
        for outer_fold in folds
        for inner_fold in outer_fold.inner_folds
    )
    inner_selections: list[tuple[str, CandidateSelection]] = []
    nested_outer_results: list[TrialFoldResult] = []
    for outer_fold in folds:
        selection = select_inner_candidate(
            (
                result
                for result in inner_results
                if result.candidate_id in globally_admitted
                and isinstance(result.fold, InnerFold)
                and result.fold.outer_validation_block == outer_fold.validation_block
            ),
            outer_validation_block=outer_fold.validation_block,
        )
        inner_selections.append((outer_fold.validation_block, selection))
        nested_outer_results.append(
            next(
                result
                for result in outer_results
                if result.validation_block == outer_fold.validation_block
                and result.candidate_id == selection.candidate_id
            )
        )

    if any(result.n_measurements < MIN_COMMON_COHORT_PER_BLOCK for result in nested_outer_results):
        raise ValueError("nested outer result fell below the admitted block minimum")

    candidate_space = [_candidate_mapping(candidate) for candidate in candidates]
    ledger = {
        "schema_version": _SCHEMA_VERSION,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "stage": "stage_one_gt_blind_fixed_candidate_replay",
        "candidate_space": candidate_space,
        "candidate_space_hash": canonical_hash(candidate_space),
        "candidate_artifact_hashes": dict(sorted(candidate_artifact_hashes.items())),
        "source_hashes": source_hashes,
        "source_hashes_hash": canonical_hash(source_hashes),
        "tuning_protocol": tuning_protocol_payload(),
        "tuning_protocol_hash": canonical_hash(tuning_protocol_payload()),
        "eligible_truth_count": len(truth_rows),
        "global_admission": {
            "minimum_usable_per_block": MIN_COMMON_COHORT_PER_BLOCK,
            "admitted_candidate_ids": sorted(globally_admitted),
            "ineligible_candidate_ids": list(full_selection.ineligible_candidate_ids),
        },
        "outer_results": [_fold_result_mapping(result) for result in outer_results],
        "inner_results": [_fold_result_mapping(result) for result in inner_results],
        "inner_selections": [
            {
                "outer_validation_block": block_id,
                "selection": _selection_mapping(selection),
            }
            for block_id, selection in inner_selections
        ],
        "nested_outer_results": [_fold_result_mapping(result) for result in nested_outer_results],
        "nested_summary": _nested_summary(nested_outer_results),
        "final_selection": _selection_mapping(full_selection),
    }
    return ledger


def build_set01_tuning_ledger(
    candidate_artifacts: Mapping[str, UTFPRBaseTrialArtifact],
    truths: Iterable[SpeedGroundTruthEvent],
) -> dict[str, object]:
    truth_rows = tuple(truths)
    stage_one = build_stage_one_ledger(
        candidate_artifacts,
        truth_rows,
    )
    truth_by_id = _truth_by_measurement_id(truth_rows)
    records_by_candidate = {
        candidate_id: tuple(sorted(artifact.records, key=lambda row: row.measurement_id))
        for candidate_id, artifact in candidate_artifacts.items()
    }
    folds = build_nested_folds()
    calibration_space = calibration_candidates()
    calibration_by_id = {candidate.candidate_id: candidate for candidate in calibration_space}
    structure_by_outer = _stage_structure_by_outer(stage_one)

    nested_outer_rows: list[dict[str, object]] = []
    nested_held_out_results: list[TrialFoldResult] = []
    for outer_fold in folds:
        structure_candidate_id = structure_by_outer[outer_fold.validation_block]
        structure_records = records_by_candidate[structure_candidate_id]
        inner_results: list[TrialFoldResult] = []
        inner_result_rows: list[dict[str, object]] = []
        for calibration_candidate in calibration_space:
            for inner_fold in outer_fold.inner_folds:
                calibration, training_ids = _fit_calibration(
                    calibration_candidate,
                    structure_records,
                    truth_by_id,
                    fold=inner_fold,
                )
                result = _calibrated_fold_result(
                    calibration_candidate.definition,
                    inner_fold,
                    structure_records,
                    truth_by_id,
                    calibration,
                )
                inner_results.append(result)
                inner_result_rows.append(
                    _calibration_fold_mapping(result, training_ids, calibration)
                )
        calibration_selection = select_inner_candidate(
            inner_results,
            outer_validation_block=outer_fold.validation_block,
        )
        selected_calibration = calibration_by_id[calibration_selection.candidate_id]
        fitted, training_ids = _fit_calibration(
            selected_calibration,
            structure_records,
            truth_by_id,
            fold=outer_fold,
        )
        held_out = _calibrated_fold_result(
            selected_calibration.definition,
            outer_fold,
            structure_records,
            truth_by_id,
            fitted,
        )
        nested_held_out_results.append(held_out)
        nested_outer_rows.append(
            {
                "outer_validation_block": outer_fold.validation_block,
                "training_blocks": list(outer_fold.training_blocks),
                "structure_candidate_id": structure_candidate_id,
                "calibration_selection": _selection_mapping(calibration_selection),
                "inner_results": inner_result_rows,
                "training_measurement_count": len(training_ids),
                "training_measurement_ids_hash": canonical_hash(list(training_ids)),
                "fitted_calibration": _calibration_fit_mapping(fitted),
                "held_out": _fold_result_mapping(held_out),
            }
        )

    final_structure_id = selected_structure_id(stage_one)
    final_structure_records = records_by_candidate[final_structure_id]
    final_cv_results: list[TrialFoldResult] = []
    final_cv_rows: list[dict[str, object]] = []
    for calibration_candidate in calibration_space:
        for outer_fold in folds:
            fitted, training_ids = _fit_calibration(
                calibration_candidate,
                final_structure_records,
                truth_by_id,
                fold=outer_fold,
            )
            result = _calibrated_fold_result(
                calibration_candidate.definition,
                outer_fold,
                final_structure_records,
                truth_by_id,
                fitted,
            )
            final_cv_results.append(result)
            final_cv_rows.append(_calibration_fold_mapping(result, training_ids, fitted))
    final_calibration_selection = select_candidate(final_cv_results)
    selected_final_calibration = calibration_by_id[final_calibration_selection.candidate_id]
    final_fit, final_training_ids = _fit_calibration(
        selected_final_calibration,
        final_structure_records,
        truth_by_id,
        fold=None,
    )
    final_errors = _calibrated_errors(
        final_structure_records,
        truth_by_id,
        final_fit,
    )

    stage_one["stage"] = "set01_structure_and_lane_calibration"
    stage_one["calibration_space"] = [
        _calibration_candidate_mapping(candidate) for candidate in calibration_space
    ]
    stage_one["calibration_space_hash"] = canonical_hash(stage_one["calibration_space"])
    stage_one["nested_calibration"] = {
        "outer_folds": nested_outer_rows,
        "summary": _pooled_error_summary(nested_held_out_results),
    }
    stage_one["final_calibration"] = {
        "structure_candidate_id": final_structure_id,
        "selection": _selection_mapping(final_calibration_selection),
        "cv_results": final_cv_rows,
        "training_measurement_count": len(final_training_ids),
        "training_measurement_ids_hash": canonical_hash(list(final_training_ids)),
        "fit": _calibration_fit_mapping(final_fit),
        "all_available_summary": _error_summary(tuple(final_errors.values())),
    }
    return stage_one


def _validate_candidate_artifact(
    candidate: StageOneCandidate,
    artifact: UTFPRBaseTrialArtifact,
) -> tuple[str, dict[str, str]]:
    if not isinstance(artifact, UTFPRBaseTrialArtifact):
        raise TypeError(f"candidate {candidate.candidate_id} artifact is invalid")
    measurement_ids = tuple(record.measurement_id for record in artifact.records)
    if measurement_ids != tuple(sorted(measurement_ids)):
        raise ValueError(f"candidate {candidate.candidate_id} artifact records are not canonical")
    if any(
        record.predicted_speed_kmh is not None and record.observed_lane_id is None
        for record in artifact.records
    ):
        raise ValueError(
            f"candidate {candidate.candidate_id} usable predictions require observed lanes"
        )
    manifest = artifact.manifest
    for field_name, expected in (
        ("dataset_id", "utfpr"),
        ("set_id", "Set01"),
        ("split", "dev"),
    ):
        if manifest.get(field_name) != expected:
            raise ValueError(f"candidate {candidate.candidate_id} artifact {field_name} drift")
    artifact_hash = manifest.get("artifact_hash")
    _require_sha256(
        artifact_hash,
        f"candidate {candidate.candidate_id} artifact hash",
    )
    assert isinstance(artifact_hash, str)
    without_hash = dict(manifest)
    without_hash.pop("artifact_hash", None)
    if canonical_hash(_plain_json(without_hash)) != artifact_hash:
        raise ValueError(f"candidate {candidate.candidate_id} artifact hash drift")
    records_hash = manifest.get("records_hash")
    _require_sha256(records_hash, f"candidate {candidate.candidate_id} records hash")
    if canonical_hash([record.to_mapping() for record in artifact.records]) != records_hash:
        raise ValueError(f"candidate {candidate.candidate_id} records hash drift")

    configuration_hash = manifest.get("configuration_hash")
    if configuration_hash != candidate.config.configuration_hash:
        raise ValueError(f"candidate {candidate.candidate_id} artifact configuration drift")
    scalar_config = manifest.get("scalar_config")
    if (
        not isinstance(scalar_config, Mapping)
        or canonical_hash(_plain_json(scalar_config)) != candidate.config.configuration_hash
    ):
        raise ValueError(f"candidate {candidate.candidate_id} effective configuration drift")
    for field_name in ("eligible_truth_count", "record_count"):
        count = manifest.get(field_name)
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError(f"candidate {candidate.candidate_id} artifact {field_name} is invalid")
        if count != len(artifact.records):
            raise ValueError(f"candidate {candidate.candidate_id} artifact {field_name} drift")
    source_hashes = manifest.get("source_hashes")
    if not isinstance(source_hashes, Mapping):
        raise ValueError(f"candidate {candidate.candidate_id} artifact source hashes are invalid")
    normalized = UTFPRTrialSourceHashes.from_mapping(source_hashes).to_mapping()
    return artifact_hash, normalized


def _plain_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return value


def _shared_source_hashes(
    candidate_source_hashes: Mapping[str, Mapping[str, str]],
    candidate_ids: tuple[str, ...],
) -> dict[str, str]:
    shared: dict[str, str] | None = None
    for candidate_id in candidate_ids:
        raw = candidate_source_hashes[candidate_id]
        if not isinstance(raw, Mapping) or set(raw) != _SOURCE_HASH_FIELDS:
            raise ValueError(f"candidate {candidate_id} source hashes differ from schema")
        normalized: dict[str, str] = {}
        for field_name in sorted(_SOURCE_HASH_FIELDS):
            value = raw[field_name]
            _require_sha256(value, f"candidate {candidate_id} source hash {field_name}")
            normalized[field_name] = value
        if shared is None:
            shared = normalized
        elif normalized != shared:
            raise ValueError("candidate source hashes must be identical")
    if shared is None:
        raise ValueError("candidate source hashes cannot be empty")
    return shared


def _validate_record_truth_identity(
    record: UTFPRBaseTrialRecord,
    truth: SpeedGroundTruthEvent,
) -> None:
    identity = (
        record.dataset_id,
        record.clip,
        record.camera_id,
        record.measurement_id,
        record.measurement_line,
        record.eligible_group,
        record.class_name,
        record.frame_start,
        record.frame_end,
    )
    expected = (
        truth.dataset_id,
        truth.clip,
        truth.camera_id,
        truth.measurement_id,
        truth.measurement_line,
        truth.eligible_group,
        truth.class_name,
        truth.frame_start,
        truth.frame_end,
    )
    if identity != expected:
        raise ValueError(f"record {record.measurement_id} differs from the frozen truth identity")


def _association_identity(record: UTFPRBaseTrialRecord) -> tuple[object, ...]:
    return (
        record.dataset_id,
        record.clip,
        record.camera_id,
        record.measurement_id,
        record.frame_start,
        record.frame_end,
        record.tracker_id,
        record.association_status.value,
        record.association_exclusion_reason,
    )


def _stage_structure_by_outer(ledger: Mapping[str, object]) -> dict[str, str]:
    raw_rows = ledger.get("inner_selections")
    if not isinstance(raw_rows, list):
        raise ValueError("stage-one inner selections are invalid")
    result: dict[str, str] = {}
    for raw_row in raw_rows:
        if not isinstance(raw_row, Mapping):
            raise ValueError("stage-one inner selection row is invalid")
        block_id = raw_row.get("outer_validation_block")
        selection = raw_row.get("selection")
        if not isinstance(block_id, str) or not isinstance(selection, Mapping):
            raise ValueError("stage-one inner selection row is invalid")
        candidate_id = selection.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("stage-one inner selection candidate is invalid")
        result[block_id] = candidate_id
    expected = {fold.validation_block for fold in build_nested_folds()}
    if set(result) != expected:
        raise ValueError("stage-one inner selections do not cover all outer folds")
    return result


def _fit_calibration(
    candidate: CalibrationCandidate,
    records: tuple[UTFPRBaseTrialRecord, ...],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
    *,
    fold: OuterFold | InnerFold | None,
) -> tuple[LaneSpeedCalibration, tuple[str, ...]]:
    samples: list[LaneScaleCalibrationSample] = []
    required_lane_ids: set[str] = set()
    for record in records:
        if record.predicted_speed_kmh is None:
            continue
        if record.observed_lane_id is None:
            raise ValueError(f"predicted record {record.measurement_id} requires an observed lane")
        required_lane_ids.add(record.observed_lane_id)
        timestamp_s = measurement_midpoint_s(record.frame_start, record.frame_end)
        if fold is not None and not is_training_event_for_fold(timestamp_s, fold):
            continue
        samples.append(
            LaneScaleCalibrationSample(
                measurement_id=record.measurement_id,
                lane_id=record.observed_lane_id,
                predicted_speed_kmh=record.predicted_speed_kmh,
                gt_speed_kmh=truth_by_id[record.measurement_id].gt_speed_kmh,
            )
        )
    fitted = fit_lane_speed_calibration(
        samples,
        mode=candidate.mode,
        shrinkage_strength=candidate.shrinkage_strength,
        required_lane_ids=required_lane_ids,
    )
    return fitted, tuple(sample.measurement_id for sample in samples)


def _calibrated_fold_result(
    candidate: CandidateDefinition,
    fold: OuterFold | InnerFold,
    records: tuple[UTFPRBaseTrialRecord, ...],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
    calibration: LaneSpeedCalibration,
) -> TrialFoldResult:
    validation_records = _validation_records(records, fold.validation_block)
    associated_count = sum(
        record.association_status is AssociationStatus.ASSOCIATED for record in validation_records
    )
    if associated_count == 0:
        raise ValueError(f"validation block {fold.validation_block} has no associations")
    errors = _calibrated_errors(validation_records, truth_by_id, calibration)
    return TrialFoldResult(
        candidate=candidate,
        fold=fold,
        measurement_errors_kmh=errors,
        conditional_coverage=len(errors) / associated_count,
        end_to_end_coverage=len(errors) / len(validation_records),
    )


def _calibrated_errors(
    records: Iterable[UTFPRBaseTrialRecord],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
    calibration: LaneSpeedCalibration,
) -> dict[str, float]:
    return {
        record.measurement_id: (
            calibration.apply(record.predicted_speed_kmh, record.observed_lane_id)
            - truth_by_id[record.measurement_id].gt_speed_kmh
        )
        for record in records
        if record.predicted_speed_kmh is not None
    }


def _validation_records(
    records: tuple[UTFPRBaseTrialRecord, ...],
    validation_block: str,
) -> tuple[UTFPRBaseTrialRecord, ...]:
    rows = tuple(
        record
        for record in records
        if assign_set01_block(measurement_midpoint_s(record.frame_start, record.frame_end))
        == validation_block
    )
    if not rows:
        raise ValueError(f"validation block {validation_block} has no eligible records")
    return rows


def _fold_result(
    candidate: CandidateDefinition,
    fold: OuterFold | InnerFold,
    records: tuple[UTFPRBaseTrialRecord, ...],
    truth_by_id: Mapping[str, SpeedGroundTruthEvent],
) -> TrialFoldResult:
    validation_records = tuple(
        record
        for record in records
        if assign_set01_block(measurement_midpoint_s(record.frame_start, record.frame_end))
        == fold.validation_block
    )
    if not validation_records:
        raise ValueError(f"validation block {fold.validation_block} has no eligible records")
    associated_count = sum(
        record.association_status is AssociationStatus.ASSOCIATED for record in validation_records
    )
    if associated_count == 0:
        raise ValueError(f"validation block {fold.validation_block} has no associations")
    errors = {
        record.measurement_id: record.predicted_speed_kmh
        - truth_by_id[record.measurement_id].gt_speed_kmh
        for record in validation_records
        if record.predicted_speed_kmh is not None
    }
    return TrialFoldResult(
        candidate=candidate,
        fold=fold,
        measurement_errors_kmh=errors,
        conditional_coverage=len(errors) / associated_count,
        end_to_end_coverage=len(errors) / len(validation_records),
    )


def _truth_by_measurement_id(
    truths: tuple[SpeedGroundTruthEvent, ...],
) -> dict[str, SpeedGroundTruthEvent]:
    if not truths:
        raise ValueError("stage-one tuning requires eligible truth events")
    result: dict[str, SpeedGroundTruthEvent] = {}
    for truth in truths:
        if truth.dataset_id != "utfpr" or truth.eligible_group != "Set01":
            raise ValueError("stage-one tuning accepts only UTFPR Set01 truth events")
        if truth.frame_start is None or truth.frame_end is None:
            raise ValueError("stage-one tuning requires interval truth events")
        if truth.measurement_id in result:
            raise ValueError(f"duplicate measurement_id: {truth.measurement_id}")
        assign_set01_block(measurement_midpoint_s(truth.frame_start, truth.frame_end))
        result[truth.measurement_id] = truth
    return result


def _nested_summary(results: Sequence[TrialFoldResult]) -> dict[str, object]:
    block_rows = []
    maes: list[float] = []
    rmses: list[float] = []
    conditional_coverages: list[float] = []
    end_to_end_coverages: list[float] = []
    for result in results:
        errors = tuple(error for _, error in result.measurement_errors_kmh)
        mae = statistics.fmean(abs(error) for error in errors)
        rmse = math.hypot(*errors) / math.sqrt(len(errors))
        maes.append(mae)
        rmses.append(rmse)
        conditional_coverages.append(result.conditional_coverage)
        end_to_end_coverages.append(result.end_to_end_coverage)
        block_rows.append(
            {
                "validation_block": result.validation_block,
                "candidate_id": result.candidate_id,
                "n_measurements": len(errors),
                "mae_kmh": mae,
                "rmse_kmh": rmse,
                "conditional_coverage": result.conditional_coverage,
                "end_to_end_coverage": result.end_to_end_coverage,
            }
        )
    return {
        "blocks": block_rows,
        "macro_mae_kmh": statistics.fmean(maes),
        "macro_rmse_kmh": statistics.fmean(rmses),
        "macro_conditional_coverage": statistics.fmean(conditional_coverages),
        "macro_end_to_end_coverage": statistics.fmean(end_to_end_coverages),
    }


def _candidate_mapping(candidate: StageOneCandidate) -> dict[str, object]:
    return {
        "candidate_id": candidate.candidate_id,
        "scalar_config": dict(candidate.definition.scalar_config),
        "baseline_scalar_config": dict(candidate.definition.baseline_scalar_config),
        "config_hash": candidate.definition.config_hash,
        "effective_config": candidate.config.scalar_config,
        "effective_configuration_hash": candidate.config.configuration_hash,
        "complexity": candidate.definition.complexity,
        "tuned_scalar_keys": list(candidate.definition.tuned_scalar_keys),
    }


def _calibration_candidate_mapping(
    candidate: CalibrationCandidate,
) -> dict[str, object]:
    return {
        "candidate_id": candidate.candidate_id,
        "mode": candidate.mode.value,
        "shrinkage_strength": candidate.shrinkage_strength,
        "scalar_config": dict(candidate.definition.scalar_config),
        "baseline_scalar_config": dict(candidate.definition.baseline_scalar_config),
        "config_hash": candidate.definition.config_hash,
        "complexity": candidate.definition.complexity,
        "tuned_scalar_keys": list(candidate.definition.tuned_scalar_keys),
    }


def _calibration_fold_mapping(
    result: TrialFoldResult,
    training_ids: tuple[str, ...],
    calibration: LaneSpeedCalibration,
) -> dict[str, object]:
    return {
        "training_measurement_count": len(training_ids),
        "training_measurement_ids_hash": canonical_hash(list(training_ids)),
        "fitted_calibration": _calibration_fit_mapping(calibration),
        "result": _fold_result_mapping(result),
    }


def _calibration_fit_mapping(calibration: LaneSpeedCalibration) -> dict[str, object]:
    result: dict[str, object] = {
        "mode": calibration.mode.value,
        "global_scale": calibration.global_scale,
        "lane_scales": dict(calibration.lane_scales),
        "lane_sample_counts": dict(calibration.lane_sample_counts),
        "sample_count": calibration.sample_count,
        "shrinkage_strength": calibration.shrinkage_strength,
    }
    if calibration.mode is LaneScaleCalibrationMode.PER_LANE_AFFINE:
        result["lane_affines"] = {
            lane_id: {"slope": slope, "offset": offset}
            for lane_id, (slope, offset) in calibration.lane_affines
        }
        result["lane_affine_fallbacks"] = dict(calibration.lane_affine_fallbacks)
    return result


def _fold_result_mapping(result: TrialFoldResult) -> dict[str, object]:
    fold = result.fold
    mapping: dict[str, object] = {
        "fold_type": "outer" if isinstance(fold, OuterFold) else "inner",
        "validation_block": fold.validation_block,
        "training_blocks": list(fold.training_blocks),
        "candidate_id": result.candidate_id,
        "config_hash": result.config_hash,
        "measurement_errors_kmh": [
            {"measurement_id": measurement_id, "signed_error_kmh": error}
            for measurement_id, error in result.measurement_errors_kmh
        ],
        "n_measurements": result.n_measurements,
        "conditional_coverage": result.conditional_coverage,
        "end_to_end_coverage": result.end_to_end_coverage,
    }
    if isinstance(fold, InnerFold):
        mapping["outer_validation_block"] = fold.outer_validation_block
    return mapping


def _selection_mapping(selection: CandidateSelection) -> dict[str, object]:
    return asdict(selection)


def _pooled_error_summary(results: Sequence[TrialFoldResult]) -> dict[str, object]:
    return _error_summary(
        tuple(error for result in results for _, error in result.measurement_errors_kmh)
    )


def _error_summary(errors: tuple[float, ...]) -> dict[str, object]:
    if not errors:
        raise ValueError("error summary requires at least one measurement")
    return {
        "n_measurements": len(errors),
        "mae_kmh": statistics.fmean(abs(error) for error in errors),
        "rmse_kmh": math.hypot(*errors) / math.sqrt(len(errors)),
        "bias_kmh": statistics.fmean(errors),
    }


def selected_structure_id(ledger: Mapping[str, object]) -> str:
    selection = ledger.get("final_selection")
    if not isinstance(selection, Mapping):
        raise ValueError("ledger final_selection is invalid")
    candidate_id = selection.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("ledger selected candidate ID is invalid")
    return candidate_id


def selected_calibration_id(ledger: Mapping[str, object]) -> str:
    final_calibration = ledger.get("final_calibration")
    if not isinstance(final_calibration, Mapping):
        raise ValueError("ledger final_calibration is invalid")
    selection = final_calibration.get("selection")
    if not isinstance(selection, Mapping):
        raise ValueError("ledger final calibration selection is invalid")
    candidate_id = selection.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("ledger selected calibration ID is invalid")
    return candidate_id


def _require_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256 digest")
