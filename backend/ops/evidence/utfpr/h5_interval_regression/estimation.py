from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar

from domain.speed.interval_estimation import (
    CovarianceWLSDiagnostics,
    IntervalSpeedMethod,
    IntervalSpeedMethodConfig,
    MetricObservationV2,
    estimate_interval_speed,
)

from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
)

from .contracts import H5CandidateSpec, h5_candidate_specs


@dataclass(frozen=True)
class H5RawPrediction:
    candidate_id: str
    dataset_id: str
    clip: str
    camera_id: str
    measurement_id: str
    frame_start: int
    frame_end: int
    tracker_id: int
    component_id: int
    status: str
    reason: str | None
    lane_id: str | None
    raw_speed_kmh: float | None
    raw_sigma_kmh: float | None
    final_speed_kmh: None
    raw_estimator: str
    point_calibration_hash: str
    sample_count: int
    uncertainty_status: str
    uncertainty_reason: str | None
    covariance_wls_diagnostics: CovarianceWLSDiagnostics | None = None
    speed_source_counts: Mapping[str, int] = field(default_factory=dict)

    VALID_STATUSES: ClassVar[frozenset[str]] = frozenset({"success", "rejected", "failed"})
    VALID_UNCERTAINTY_STATUSES: ClassVar[frozenset[str]] = frozenset(
        {"success", "failed", "not_applicable"}
    )

    def __post_init__(self) -> None:
        if self.status not in self.VALID_STATUSES:
            raise ValueError("H5 raw prediction status is invalid")
        if self.uncertainty_status not in self.VALID_UNCERTAINTY_STATUSES:
            raise ValueError("H5 uncertainty status is invalid")
        if not self.raw_estimator:
            raise ValueError("raw_estimator must not be empty")
        if (
            not isinstance(self.point_calibration_hash, str)
            or len(self.point_calibration_hash) != 64
            or any(value not in "0123456789abcdef" for value in self.point_calibration_hash)
        ):
            raise ValueError("point_calibration_hash must be a lowercase SHA256")
        if (
            isinstance(self.sample_count, bool)
            or not isinstance(self.sample_count, int)
            or self.sample_count < 0
        ):
            raise ValueError("sample_count must be a non-negative integer")
        if self.final_speed_kmh is not None:
            raise ValueError("raw H5 prediction cannot contain final speed")
        if self.status == "success":
            if self.reason is not None or self.lane_id is None or self.raw_speed_kmh is None:
                raise ValueError("successful H5 prediction has incomplete point fields")
            _finite_non_negative(self.raw_speed_kmh, "raw_speed_kmh")
        elif self.reason is None or any(
            value is not None
            for value in (
                self.raw_speed_kmh,
                self.raw_sigma_kmh,
                self.covariance_wls_diagnostics,
            )
        ):
            raise ValueError("unsuccessful H5 prediction has invalid point fields")
        if self.status != "success" and self.uncertainty_status != "not_applicable":
            raise ValueError("unsuccessful point prediction cannot carry uncertainty status")
        if self.uncertainty_status == "success":
            if self.raw_sigma_kmh is None or self.uncertainty_reason is not None:
                raise ValueError("successful H5 uncertainty has invalid fields")
            if _finite_non_negative(self.raw_sigma_kmh, "raw_sigma_kmh") <= 0.0:
                raise ValueError("successful H5 uncertainty must be positive")
        elif self.uncertainty_status == "failed":
            if self.raw_sigma_kmh is not None or not self.uncertainty_reason:
                raise ValueError("failed H5 uncertainty requires a reason and no sigma")
        elif self.raw_sigma_kmh is not None or self.uncertainty_reason is not None:
            raise ValueError("not-applicable H5 uncertainty cannot carry sigma or reason")
        if self.candidate_id == "h5_covariance_wls_floor0.01" and self.status == "success":
            if self.covariance_wls_diagnostics is None:
                raise ValueError("successful H5 WLS prediction requires diagnostics")
        elif self.covariance_wls_diagnostics is not None:
            raise ValueError("only H5 WLS prediction may carry covariance diagnostics")
        source_counts = dict(sorted(self.speed_source_counts.items()))
        if any(
            not isinstance(source, str)
            or not source
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count <= 0
            for source, count in source_counts.items()
        ):
            raise ValueError("speed_source_counts must contain positive integer counts")
        object.__setattr__(self, "speed_source_counts", MappingProxyType(source_counts))

    def to_mapping(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "dataset_id": self.dataset_id,
            "clip": self.clip,
            "camera_id": self.camera_id,
            "measurement_id": self.measurement_id,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "tracker_id": self.tracker_id,
            "component_id": self.component_id,
            "status": self.status,
            "reason": self.reason,
            "lane_id": self.lane_id,
            "raw_speed_kmh": self.raw_speed_kmh,
            "raw_sigma_kmh": self.raw_sigma_kmh,
            "final_speed_kmh": None,
            "raw_estimator": self.raw_estimator,
            "point_calibration_hash": self.point_calibration_hash,
            "sample_count": self.sample_count,
            "uncertainty_status": self.uncertainty_status,
            "uncertainty_reason": self.uncertainty_reason,
            "covariance_wls_diagnostics": (
                asdict(self.covariance_wls_diagnostics)
                if self.covariance_wls_diagnostics is not None
                else None
            ),
            "speed_source_counts": dict(self.speed_source_counts),
        }


def predict_h5_raw_candidate(
    queue: StructureEvaluationQueue,
    observations: Iterable[MetricObservationV2],
    *,
    candidate: H5CandidateSpec,
    point_calibration_hash: str,
    baseline_reports: Iterable[Mapping[str, Any]] | None = None,
) -> tuple[H5RawPrediction, ...]:
    if candidate not in h5_candidate_specs():
        raise ValueError("candidate is not a frozen H5 candidate")
    rows = _observation_rows(observations)
    if candidate.candidate_id == "baseline_regression":
        if baseline_reports is None:
            raise ValueError("baseline_reports are required for baseline_regression")
        predictions = _baseline_predictions(
            queue,
            rows,
            tuple(baseline_reports),
            candidate=candidate,
            point_calibration_hash=point_calibration_hash,
        )
    else:
        if baseline_reports is not None:
            raise ValueError("baseline_reports are allowed only for baseline_regression")
        predictions = _interval_predictions(
            queue,
            rows,
            candidate=candidate,
            point_calibration_hash=point_calibration_hash,
        )
    return _validate_complete(queue, predictions, candidate.candidate_id)


def _baseline_predictions(
    queue: StructureEvaluationQueue,
    observations: tuple[MetricObservationV2, ...],
    reports: tuple[Mapping[str, Any], ...],
    *,
    candidate: H5CandidateSpec,
    point_calibration_hash: str,
) -> tuple[H5RawPrediction, ...]:
    predictions: list[H5RawPrediction] = []
    for window in sorted(queue.eligible_windows, key=lambda row: row.measurement_id):
        window_rows = _rows_for_window(observations, window)
        lane_id, lane_reason = _observation_lane(window_rows)
        if lane_reason is not None:
            predictions.append(
                _excluded_prediction(
                    candidate,
                    window,
                    status="rejected",
                    reason=lane_reason,
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=len(window_rows),
                )
            )
            continue
        assert lane_id is not None
        frame_values: dict[int, list[float]] = {}
        frame_sigmas: dict[int, list[float]] = {}
        invalid_lineage = False
        uncertainty_failure = False
        for report in reports:
            frame_index = report.get("frame_index")
            if isinstance(frame_index, bool) or not isinstance(frame_index, int):
                raise ValueError("baseline report frame_index must be an integer")
            if not window.frame_start <= frame_index <= window.frame_end:
                continue
            active_tracks = report.get("active_tracks", ())
            if not isinstance(active_tracks, Iterable) or isinstance(active_tracks, (str, bytes)):
                raise ValueError("baseline report active_tracks must be iterable")
            for track in active_tracks:
                if not isinstance(track, Mapping) or track.get("tracker_id") != window.tracker_id:
                    continue
                if track.get("physics_valid") is not True:
                    continue
                if track.get("point_calibration_hash") != point_calibration_hash:
                    raise ValueError("baseline report point calibration hash mismatch")
                try:
                    raw_speed, raw_sigma = _baseline_track_values(
                        track,
                        lane_id=lane_id,
                        report_frame_index=frame_index,
                    )
                except ValueError:
                    invalid_lineage = True
                    break
                frame_values.setdefault(frame_index, []).append(raw_speed)
                if raw_sigma is None:
                    uncertainty_failure = True
                else:
                    frame_sigmas.setdefault(frame_index, []).append(raw_sigma)
            if invalid_lineage:
                break
        if invalid_lineage:
            predictions.append(
                _excluded_prediction(
                    candidate,
                    window,
                    status="failed",
                    reason="invalid_metric_speed_lineage",
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=0,
                )
            )
            continue
        if not frame_values:
            predictions.append(
                _excluded_prediction(
                    candidate,
                    window,
                    status="rejected",
                    reason="no_valid_raw_speed_in_window",
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=0,
                )
            )
            continue
        raw_speed = float(
            statistics.median(statistics.median(values) for values in frame_values.values())
        )
        raw_sigma = (
            None
            if uncertainty_failure or not frame_sigmas
            else float(
                statistics.median(statistics.median(values) for values in frame_sigmas.values())
            )
        )
        raw_sigma, uncertainty_status, uncertainty_reason = _uncertainty_fields(
            candidate,
            raw_sigma,
        )
        predictions.append(
            H5RawPrediction(
                **_window_fields(candidate.candidate_id, window),
                status="success",
                reason=None,
                lane_id=lane_id,
                raw_speed_kmh=raw_speed,
                raw_sigma_kmh=raw_sigma,
                final_speed_kmh=None,
                raw_estimator=candidate.raw_estimator,
                point_calibration_hash=point_calibration_hash,
                sample_count=len(frame_values),
                uncertainty_status=uncertainty_status,
                uncertainty_reason=uncertainty_reason,
                speed_source_counts={"raw_position": sum(map(len, frame_values.values()))},
            )
        )
    return tuple(predictions)


def _baseline_track_values(
    track: Mapping[str, object],
    *,
    lane_id: str,
    report_frame_index: int,
) -> tuple[float, float | None]:
    required = {
        "raw_position_speed_kmh",
        "final_speed_kmh",
        "speed_kmh",
        "metric_speed_source",
        "speed_window_frame_start",
        "speed_window_frame_end",
        "speed_window_duration_s",
        "metric_lineage_valid",
        "metric_lineage_rejection_reason",
        "uncalibrated_speed_kmh",
        "speed_calibration_applied",
        "point_calibration_hash",
    }
    if not required <= set(track):
        raise ValueError("baseline track is missing speed lineage fields")
    if (
        track.get("lane_id") != lane_id
        or track.get("metric_lineage_valid") is not True
        or track.get("metric_lineage_rejection_reason") is not None
        or track.get("metric_speed_source") != "raw_position"
        or track.get("speed_calibration_applied") is not True
    ):
        raise ValueError("baseline track declares invalid speed lineage")
    raw_speed = _optional_finite_non_negative(track.get("uncalibrated_speed_kmh"))
    selected_speed = _optional_finite_non_negative(track.get("raw_position_speed_kmh"))
    final_speed = _optional_finite_non_negative(track.get("final_speed_kmh"))
    compatibility_speed = _optional_finite_non_negative(track.get("speed_kmh"))
    if (
        raw_speed is None
        or selected_speed is None
        or final_speed is None
        or compatibility_speed is None
        or not math.isclose(raw_speed, selected_speed, rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(final_speed, compatibility_speed, rel_tol=0.0, abs_tol=1e-9)
    ):
        raise ValueError("baseline track speed lineage is inconsistent")
    start = track.get("speed_window_frame_start")
    end = track.get("speed_window_frame_end")
    duration = track.get("speed_window_duration_s")
    if (
        isinstance(start, bool)
        or not isinstance(start, int)
        or start < 0
        or isinstance(end, bool)
        or not isinstance(end, int)
        or end != report_frame_index
        or end <= start
        or isinstance(duration, bool)
        or not isinstance(duration, int | float)
        or not math.isfinite(float(duration))
        or float(duration) <= 0.0
    ):
        raise ValueError("baseline track has an invalid speed support window")
    return raw_speed, _optional_finite_positive(track.get("uncalibrated_speed_uncertainty_kmh"))


def _interval_predictions(
    queue: StructureEvaluationQueue,
    observations: tuple[MetricObservationV2, ...],
    *,
    candidate: H5CandidateSpec,
    point_calibration_hash: str,
) -> tuple[H5RawPrediction, ...]:
    if candidate.interval_method is None:
        raise ValueError("interval H5 candidate requires interval_method")
    method = IntervalSpeedMethod(candidate.interval_method)
    conditions = queue.fixed_conditions
    config = IntervalSpeedMethodConfig(
        method=method,
        longitudinal_axis=(0.0, 1.0),
        min_samples=int(conditions["min_samples"]),
        min_span_s=float(conditions["min_span_s"]),
        min_frame_coverage=float(conditions["min_frame_coverage"]),
        max_frame_gap=int(conditions["max_source_frame_gap"]),
        huber_delta_m=candidate.huber_delta or 0.2,
        lane_speed_scales=(),
    )
    predictions: list[H5RawPrediction] = []
    for window in sorted(queue.eligible_windows, key=lambda row: row.measurement_id):
        window_rows = _rows_for_window(observations, window)
        lane_id, lane_reason = _observation_lane(window_rows)
        if lane_reason is not None:
            predictions.append(
                _excluded_prediction(
                    candidate,
                    window,
                    status="rejected",
                    reason=lane_reason,
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=len(window_rows),
                )
            )
            continue
        assert lane_id is not None
        estimate = estimate_interval_speed(
            window_rows,
            frame_start=window.frame_start,
            frame_end=window.frame_end,
            tracker_ids=(window.tracker_id,),
            component_id=window.component_id,
            config=config,
        )
        if estimate.predicted_speed_kmh is None:
            predictions.append(
                _excluded_prediction(
                    candidate,
                    window,
                    status="failed",
                    reason=(
                        estimate.exclusion_reason.value
                        if estimate.exclusion_reason is not None
                        else "interval_estimation_failed"
                    ),
                    lane_id=lane_id,
                    point_calibration_hash=point_calibration_hash,
                    sample_count=estimate.sample_count,
                )
            )
            continue
        raw_sigma, uncertainty_status, uncertainty_reason = _uncertainty_fields(
            candidate,
            estimate.speed_uncertainty_kmh,
        )
        predictions.append(
            H5RawPrediction(
                **_window_fields(candidate.candidate_id, window),
                status="success",
                reason=None,
                lane_id=lane_id,
                raw_speed_kmh=estimate.predicted_speed_kmh,
                raw_sigma_kmh=raw_sigma,
                final_speed_kmh=None,
                raw_estimator=candidate.raw_estimator,
                point_calibration_hash=point_calibration_hash,
                sample_count=estimate.sample_count,
                uncertainty_status=uncertainty_status,
                uncertainty_reason=uncertainty_reason,
                covariance_wls_diagnostics=estimate.covariance_wls_diagnostics,
                speed_source_counts={_interval_speed_source(candidate): estimate.sample_count},
            )
        )
    return tuple(predictions)


def _interval_speed_source(candidate: H5CandidateSpec) -> str:
    sources = {
        "interval_ols_stage_isolated": "interval_regression_ols",
        "interval_huber_delta0.2": "interval_regression_huber",
        "h5_covariance_wls_floor0.01": "interval_regression_covariance_wls",
    }
    try:
        return sources[candidate.candidate_id]
    except KeyError as exc:
        raise ValueError(f"unsupported H5 interval candidate: {candidate.candidate_id}") from exc


def _uncertainty_fields(
    candidate: H5CandidateSpec,
    raw_sigma_kmh: float | None,
) -> tuple[float | None, str, str | None]:
    if candidate.raw_sigma_policy == "unavailable":
        return None, "not_applicable", None
    if raw_sigma_kmh is None or not math.isfinite(raw_sigma_kmh) or raw_sigma_kmh <= 0.0:
        return None, "failed", "missing_or_invalid_raw_sigma"
    return raw_sigma_kmh, "success", None


def _excluded_prediction(
    candidate: H5CandidateSpec,
    window: FrozenAssociationWindow,
    *,
    status: str,
    reason: str,
    lane_id: str | None,
    point_calibration_hash: str,
    sample_count: int,
) -> H5RawPrediction:
    return H5RawPrediction(
        **_window_fields(candidate.candidate_id, window),
        status=status,
        reason=reason,
        lane_id=lane_id,
        raw_speed_kmh=None,
        raw_sigma_kmh=None,
        final_speed_kmh=None,
        raw_estimator=candidate.raw_estimator,
        point_calibration_hash=point_calibration_hash,
        sample_count=sample_count,
        uncertainty_status="not_applicable",
        uncertainty_reason=None,
    )


def _window_fields(candidate_id: str, window: FrozenAssociationWindow) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "dataset_id": window.dataset_id,
        "clip": window.clip,
        "camera_id": window.camera_id,
        "measurement_id": window.measurement_id,
        "frame_start": window.frame_start,
        "frame_end": window.frame_end,
        "tracker_id": window.tracker_id,
        "component_id": window.component_id,
    }


def _observation_rows(
    observations: Iterable[MetricObservationV2],
) -> tuple[MetricObservationV2, ...]:
    rows = tuple(observations)
    if any(not isinstance(row, MetricObservationV2) for row in rows):
        raise TypeError("H5 observations must contain MetricObservationV2 values")
    return tuple(
        sorted(
            rows,
            key=lambda row: (
                row.frame_index,
                row.component_id,
                row.tracker_id,
                row.timestamp_s,
            ),
        )
    )


def _rows_for_window(
    rows: tuple[MetricObservationV2, ...],
    window: FrozenAssociationWindow,
) -> tuple[MetricObservationV2, ...]:
    return tuple(
        row
        for row in rows
        if row.component_id == window.component_id
        and row.tracker_id == window.tracker_id
        and window.frame_start <= row.frame_index <= window.frame_end
    )


def _observation_lane(
    rows: tuple[MetricObservationV2, ...],
) -> tuple[str | None, str | None]:
    if not rows or any(row.lane_id is None for row in rows):
        return None, "unknown_lane"
    lanes = {row.lane_id for row in rows}
    if len(lanes) != 1:
        return None, "mixed_lanes"
    return next(iter(lanes)), None


def _validate_complete(
    queue: StructureEvaluationQueue,
    predictions: tuple[H5RawPrediction, ...],
    candidate_id: str,
) -> tuple[H5RawPrediction, ...]:
    expected = tuple(sorted(window.measurement_id for window in queue.eligible_windows))
    actual = tuple(row.measurement_id for row in predictions)
    if actual != expected:
        raise ValueError("H5 raw predictions require exactly one row per queue measurement")
    if any(row.candidate_id != candidate_id for row in predictions):
        raise ValueError("H5 raw predictions contain mixed candidates")
    return predictions


def _finite_non_negative(value: float, label: str) -> float:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return value


def _optional_finite_non_negative(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0.0 else None


def _optional_finite_positive(value: object) -> float | None:
    result = _optional_finite_non_negative(value)
    return result if result is not None and result > 0.0 else None
