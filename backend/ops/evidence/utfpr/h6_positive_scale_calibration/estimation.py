from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

from domain.speed.interval_estimation import MetricObservationV2

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.evaluation_queue import StructureEvaluationQueue
from ops.evidence.utfpr.h5_interval_regression.contracts import h5_candidate_specs
from ops.evidence.utfpr.h5_interval_regression.estimation import (
    H5RawPrediction,
    predict_h5_raw_candidate,
)

from .calibration import H6_CANDIDATE_ID

H5_RETAINED_OLS_CANDIDATE_ID = "interval_ols_stage_isolated"
H5_REFERENCE_PREDICTIONS_SHA256 = "1826c27e99a949328a8ee209c593f0dc4d1f70127f56a0f772d050502878bf27"
RAW_PROJECTION_SHA256 = "5cd613644be1747d8ae89dc864ba43363d5d09eb73820fff666f6b66e9cc9bff"
RAW_PROJECTION_FIELDS = (
    "dataset_id",
    "clip",
    "camera_id",
    "measurement_id",
    "frame_start",
    "frame_end",
    "tracker_id",
    "component_id",
    "status",
    "reason",
    "lane_id",
    "raw_speed_kmh",
    "raw_sigma_kmh",
    "raw_estimator",
    "point_calibration_hash",
    "sample_count",
    "uncertainty_status",
    "uncertainty_reason",
    "covariance_wls_diagnostics",
    "speed_source_counts",
)
RAW_PROJECTION_EXCLUDED_FIELDS = ("candidate_id", "final_speed_kmh")


def predict_h6_raw_candidate(
    queue: StructureEvaluationQueue,
    observations: Iterable[MetricObservationV2],
    *,
    point_calibration_hash: str,
    candidate_id: str = H6_CANDIDATE_ID,
) -> tuple[H5RawPrediction, ...]:
    if candidate_id != H6_CANDIDATE_ID:
        raise ValueError("unknown H6 candidate")
    retained_ols = next(
        candidate
        for candidate in h5_candidate_specs()
        if candidate.candidate_id == H5_RETAINED_OLS_CANDIDATE_ID
    )
    rows = predict_h5_raw_candidate(
        queue,
        observations,
        candidate=retained_ols,
        point_calibration_hash=point_calibration_hash,
    )
    return tuple(replace(row, candidate_id=H6_CANDIDATE_ID) for row in rows)


def raw_projection(row: H5RawPrediction | Mapping[str, object]) -> dict[str, object]:
    payload = row.to_mapping() if isinstance(row, H5RawPrediction) else dict(row)
    missing = set((*RAW_PROJECTION_FIELDS, *RAW_PROJECTION_EXCLUDED_FIELDS)) - set(payload)
    if missing:
        raise ValueError(f"raw prediction is missing frozen fields: {sorted(missing)}")
    return {field: payload[field] for field in RAW_PROJECTION_FIELDS}


def canonical_raw_projection_hash(
    rows: Iterable[H5RawPrediction | Mapping[str, object]],
    *,
    expected_count: int = 72,
) -> str:
    projections = tuple(raw_projection(row) for row in rows)
    if len(projections) != expected_count:
        raise ValueError(f"raw invariance requires exactly {expected_count} rows")
    measurement_ids = tuple(str(row["measurement_id"]) for row in projections)
    if len(set(measurement_ids)) != len(measurement_ids):
        raise ValueError("raw invariance rejects duplicate measurement IDs")
    ordered = sorted(projections, key=lambda row: str(row["measurement_id"]))
    return canonical_hash(ordered)


def assert_raw_prediction_invariance(
    candidate_rows: Iterable[H5RawPrediction | Mapping[str, object]],
    reference_rows: Iterable[H5RawPrediction | Mapping[str, object]],
) -> str:
    candidate = tuple(candidate_rows)
    reference = tuple(reference_rows)
    reference_hash = canonical_raw_projection_hash(reference)
    if reference_hash != RAW_PROJECTION_SHA256:
        raise ValueError("verified H5 retained OLS raw projection hash drifted")
    if canonical_raw_projection_hash(candidate) != reference_hash:
        raise ValueError("H6 raw predictions differ from retained H5 OLS")
    return reference_hash
