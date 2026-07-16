from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from statistics import mean, median
from typing import Any

from scipy.optimize import linear_sum_assignment

from domain.speed.interval_calibration import IntervalCalibration


class MatchStatus(StrEnum):
    MATCHED = "matched"
    AMBIGUOUS = "ambiguous"
    UNMATCHED_TRUTH = "unmatched_truth"
    UNMATCHED_PREDICTION = "unmatched_prediction"


class AssociationStatus(StrEnum):
    ASSOCIATED = "associated"
    AMBIGUOUS = "ambiguous"
    UNMATCHED = "unmatched"


@dataclass(frozen=True)
class SpeedGroundTruthEvent:
    dataset_id: str
    clip: str
    camera_id: str
    measurement_id: str
    measurement_line: str
    gt_speed_kmh: float
    source: str
    confidence: float = 1.0
    timestamp_s: float | None = None
    frame_index: int | None = None
    lane_id: str | None = None
    class_name: str = "vehicle"
    frame_start: int | None = None
    frame_end: int | None = None
    anchor_bbox_xyxy: tuple[float, float, float, float] | None = None
    eligible_group: str | None = None

    def __post_init__(self) -> None:
        has_interval = self.frame_start is not None or self.frame_end is not None
        if (self.frame_start is None) != (self.frame_end is None):
            raise ValueError("frame_start and frame_end must be provided together")
        if self.frame_start is not None and self.frame_end is not None:
            if (
                isinstance(self.frame_start, bool)
                or isinstance(self.frame_end, bool)
                or not isinstance(self.frame_start, int)
                or not isinstance(self.frame_end, int)
            ):
                raise ValueError("frame_start and frame_end must be integers")
            if self.frame_start < 0 or self.frame_end < self.frame_start:
                raise ValueError("frame_end must be greater than or equal to frame_start")
        if self.timestamp_s is None and self.frame_index is None and not has_interval:
            raise ValueError(
                "ground-truth event requires timestamp_s, frame_index, or a frame interval"
            )
        if self.anchor_bbox_xyxy is not None:
            if self.frame_index is None:
                raise ValueError("anchor_bbox_xyxy requires frame_index")
            if len(self.anchor_bbox_xyxy) != 4:
                raise ValueError("anchor_bbox_xyxy must contain four coordinates")
            coordinates = tuple(float(value) for value in self.anchor_bbox_xyxy)
            if not all(math.isfinite(value) for value in coordinates):
                raise ValueError("anchor_bbox_xyxy coordinates must be finite")
            x1, y1, x2, y2 = coordinates
            if x2 <= x1 or y2 <= y1:
                raise ValueError("anchor_bbox_xyxy must have positive area")
        if self.eligible_group is not None and not self.eligible_group.strip():
            raise ValueError("eligible_group must not be empty")
        if not math.isfinite(self.gt_speed_kmh) or self.gt_speed_kmh < 0:
            raise ValueError("gt_speed_kmh must be a finite non-negative value")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        for field_name in ("dataset_id", "clip", "camera_id", "measurement_id", "source"):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} must not be empty")


@dataclass(frozen=True)
class GroundTruthAssociation:
    dataset_id: str
    clip: str
    camera_id: str
    measurement_id: str
    status: AssociationStatus
    tracker_id: int | None = None
    spatial_compatible: bool | None = None
    temporal_overlap_frames: int | None = None
    exclusion_reason: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("dataset_id", "clip", "camera_id", "measurement_id"):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} must not be empty")
        if not isinstance(self.status, AssociationStatus):
            raise ValueError("status must be an AssociationStatus")
        if self.spatial_compatible is not None and not isinstance(self.spatial_compatible, bool):
            raise ValueError("spatial_compatible must be a boolean")
        if self.temporal_overlap_frames is not None and (
            isinstance(self.temporal_overlap_frames, bool)
            or not isinstance(self.temporal_overlap_frames, int)
            or self.temporal_overlap_frames < 0
        ):
            raise ValueError("temporal_overlap_frames must be a non-negative integer")
        if self.status is AssociationStatus.ASSOCIATED:
            if self.tracker_id is None:
                raise ValueError("associated ground truth requires tracker_id")
            if self.spatial_compatible is not True:
                raise ValueError("associated ground truth requires spatial_compatible=true")
            if not self.temporal_overlap_frames:
                raise ValueError("associated ground truth requires temporal_overlap_frames > 0")
            if self.exclusion_reason:
                raise ValueError("associated ground truth must not set exclusion_reason")
            return
        if self.tracker_id is not None:
            raise ValueError("non-associated ground truth must not set tracker_id")
        if self.exclusion_reason is None or not self.exclusion_reason.strip():
            raise ValueError("non-associated ground truth requires exclusion_reason")


@dataclass(frozen=True)
class PredictedCrossingEvent:
    clip: str
    camera_id: str
    measurement_line: str
    tracker_id: int
    predicted_speed_kmh: float
    timestamp_s: float | None = None
    frame_index: int | None = None
    lane_id: str | None = None
    class_name: str = "vehicle"
    speed_uncertainty_kmh: float | None = None
    speed_confidence: float | None = None
    distance_band: str | None = None
    occlusion_band: str | None = None

    def __post_init__(self) -> None:
        if self.timestamp_s is None:
            raise ValueError("predicted crossing event requires timestamp_s")
        if not math.isfinite(self.predicted_speed_kmh) or self.predicted_speed_kmh < 0:
            raise ValueError("predicted_speed_kmh must be a finite non-negative value")
        if self.speed_uncertainty_kmh is not None and self.speed_uncertainty_kmh < 0:
            raise ValueError("speed_uncertainty_kmh must be non-negative")


@dataclass(frozen=True)
class MeasurementLine:
    line_id: str
    start: tuple[float, float]
    end: tuple[float, float]

    def __post_init__(self) -> None:
        if self.start == self.end:
            raise ValueError("measurement line requires distinct endpoints")


@dataclass(frozen=True)
class SpeedGroundTruthMatch:
    run_id: str
    status: MatchStatus
    clip: str
    camera_id: str
    measurement_line: str
    measurement_id: str | None = None
    tracker_id: int | None = None
    truth_crossing_time_s: float | None = None
    predicted_crossing_time_s: float | None = None
    time_delta_s: float | None = None
    gt_speed_kmh: float | None = None
    predicted_speed_kmh: float | None = None
    class_name: str | None = None
    lane_id: str | None = None
    truth_frame_index: int | None = None
    predicted_frame_index: int | None = None
    speed_uncertainty_kmh: float | None = None
    speed_confidence: float | None = None
    distance_band: str | None = None
    occlusion_band: str | None = None
    exclusion_reason: str | None = None
    eligible_group: str | None = None


class SpeedGroundTruthMatcher:
    def __init__(self, max_time_diff_s: float = 0.5, ambiguity_margin_s: float = 0.05) -> None:
        if max_time_diff_s <= 0 or ambiguity_margin_s < 0:
            raise ValueError("matching thresholds must be positive")
        self.max_time_diff_s = max_time_diff_s
        self.ambiguity_margin_s = ambiguity_margin_s

    def match(
        self,
        truth_events: Iterable[SpeedGroundTruthEvent],
        predictions: Iterable[PredictedCrossingEvent],
        *,
        run_id: str,
    ) -> list[SpeedGroundTruthMatch]:
        truths = sorted(truth_events, key=self._truth_sort_key)
        predicted = sorted(predictions, key=self._prediction_sort_key)
        used_predictions: set[int] = set()
        truth_results: dict[int, SpeedGroundTruthMatch] = {}
        eligible: list[
            tuple[int, SpeedGroundTruthEvent, list[tuple[int, PredictedCrossingEvent, float]]]
        ] = []

        for truth_index, truth in enumerate(truths):
            candidates = [
                (index, item, abs(_event_time(item) - _event_time(truth)))
                for index, item in enumerate(predicted)
                if self._compatible(truth, item)
            ]
            candidates = [
                candidate for candidate in candidates if candidate[2] <= self.max_time_diff_s
            ]
            candidates.sort(key=lambda candidate: (candidate[2], candidate[1].tracker_id))
            if not candidates:
                truth_results[truth_index] = self._truth_only(
                    run_id,
                    truth,
                    MatchStatus.UNMATCHED_TRUTH,
                    "no_candidate",
                )
                continue
            if (
                len(candidates) > 1
                and candidates[1][2] - candidates[0][2] <= self.ambiguity_margin_s
            ):
                truth_results[truth_index] = self._truth_only(
                    run_id,
                    truth,
                    MatchStatus.AMBIGUOUS,
                    "ambiguous_time_match",
                )
                continue
            eligible.append((truth_index, truth, candidates))

        if eligible:
            unmatched_cost = self.max_time_diff_s + 1.0
            blocked_cost = unmatched_cost * 1000.0
            costs = [
                [
                    next(
                        (
                            delta + prediction_index * 1e-12
                            for candidate_index, _, delta in candidates
                            if candidate_index == prediction_index
                        ),
                        blocked_cost,
                    )
                    for prediction_index in range(len(predicted))
                ]
                + [unmatched_cost] * len(eligible)
                for _, _, candidates in eligible
            ]
            row_indices, column_indices = linear_sum_assignment(costs)
            for row_index, column_index in zip(row_indices, column_indices, strict=True):
                truth_index, truth, candidates = eligible[int(row_index)]
                prediction_index = int(column_index)
                candidate_by_index = {
                    index: (prediction, delta) for index, prediction, delta in candidates
                }
                if prediction_index in candidate_by_index:
                    prediction, delta = candidate_by_index[prediction_index]
                    used_predictions.add(prediction_index)
                    truth_results[truth_index] = self._matched(
                        run_id,
                        truth,
                        prediction,
                        delta,
                    )
                else:
                    truth_results[truth_index] = self._truth_only(
                        run_id,
                        truth,
                        MatchStatus.UNMATCHED_TRUTH,
                        "one_to_one_conflict",
                    )

        results = [truth_results[index] for index in range(len(truths))]
        for index, prediction in enumerate(predicted):
            if index not in used_predictions:
                results.append(self._prediction_only(run_id, prediction))
        return results

    @staticmethod
    def _compatible(truth: SpeedGroundTruthEvent, prediction: PredictedCrossingEvent) -> bool:
        if (
            truth.clip != prediction.clip
            or truth.camera_id != prediction.camera_id
            or truth.measurement_line != prediction.measurement_line
        ):
            return False
        if not _lane_compatible(truth.lane_id, prediction.lane_id):
            return False
        return _class_family(truth.class_name) == _class_family(prediction.class_name)

    @staticmethod
    def _truth_sort_key(event: SpeedGroundTruthEvent) -> tuple[str, str, float, str]:
        return (
            event.clip,
            event.measurement_line,
            float(event.timestamp_s or 0.0),
            event.measurement_id,
        )

    @staticmethod
    def _prediction_sort_key(event: PredictedCrossingEvent) -> tuple[str, str, float, int]:
        return (
            event.clip,
            event.measurement_line,
            float(event.timestamp_s or 0.0),
            event.tracker_id,
        )

    @staticmethod
    def _truth_only(
        run_id: str,
        truth: SpeedGroundTruthEvent,
        status: MatchStatus,
        reason: str,
    ) -> SpeedGroundTruthMatch:
        return SpeedGroundTruthMatch(
            run_id=run_id,
            status=status,
            clip=truth.clip,
            camera_id=truth.camera_id,
            measurement_line=truth.measurement_line,
            measurement_id=truth.measurement_id,
            truth_crossing_time_s=truth.timestamp_s,
            gt_speed_kmh=truth.gt_speed_kmh,
            class_name=truth.class_name,
            lane_id=truth.lane_id,
            truth_frame_index=truth.frame_index,
            exclusion_reason=reason,
            eligible_group=truth.eligible_group,
        )

    @staticmethod
    def _prediction_only(run_id: str, prediction: PredictedCrossingEvent) -> SpeedGroundTruthMatch:
        return SpeedGroundTruthMatch(
            run_id=run_id,
            status=MatchStatus.UNMATCHED_PREDICTION,
            clip=prediction.clip,
            camera_id=prediction.camera_id,
            measurement_line=prediction.measurement_line,
            tracker_id=prediction.tracker_id,
            predicted_crossing_time_s=prediction.timestamp_s,
            predicted_speed_kmh=prediction.predicted_speed_kmh,
            class_name=prediction.class_name,
            lane_id=prediction.lane_id,
            predicted_frame_index=prediction.frame_index,
            exclusion_reason="no_truth_match",
        )

    @staticmethod
    def _matched(
        run_id: str,
        truth: SpeedGroundTruthEvent,
        prediction: PredictedCrossingEvent,
        delta: float,
    ) -> SpeedGroundTruthMatch:
        return SpeedGroundTruthMatch(
            run_id=run_id,
            status=MatchStatus.MATCHED,
            clip=truth.clip,
            camera_id=truth.camera_id,
            measurement_line=truth.measurement_line,
            measurement_id=truth.measurement_id,
            tracker_id=prediction.tracker_id,
            truth_crossing_time_s=truth.timestamp_s,
            predicted_crossing_time_s=prediction.timestamp_s,
            time_delta_s=round(delta, 12),
            gt_speed_kmh=truth.gt_speed_kmh,
            predicted_speed_kmh=prediction.predicted_speed_kmh,
            class_name=truth.class_name,
            lane_id=truth.lane_id or prediction.lane_id,
            truth_frame_index=truth.frame_index,
            predicted_frame_index=prediction.frame_index,
            speed_uncertainty_kmh=prediction.speed_uncertainty_kmh,
            speed_confidence=prediction.speed_confidence,
            distance_band=prediction.distance_band,
            occlusion_band=prediction.occlusion_band,
            eligible_group=truth.eligible_group,
        )


@dataclass(frozen=True)
class SpeedExperimentProfile:
    name: str
    use_kalman: bool
    use_adaptive_fusion: bool
    use_trajectory_reconstruction: bool
    fill_short_gaps: bool
    use_imm_smoothing: bool
    use_tracklet_reassociation: bool
    calibrate_confidence: bool

    @classmethod
    def default(cls) -> SpeedExperimentProfile:
        return cls.named("full")

    @classmethod
    def named(cls, name: str) -> SpeedExperimentProfile:
        profiles = {
            "baseline_regression": cls(name, False, False, False, False, False, False, False),
            "kalman": cls(name, True, False, False, False, False, False, False),
            "adaptive_fusion": cls(name, True, True, False, False, False, False, False),
            "full": cls(name, True, True, True, True, True, True, True),
        }
        try:
            return profiles[name]
        except KeyError as exc:
            raise ValueError(f"unknown speed experiment profile: {name}") from exc


def build_match_metrics(
    matches: Iterable[SpeedGroundTruthMatch],
    *,
    interval_calibration: IntervalCalibration | None = None,
) -> dict[str, Any]:
    if interval_calibration is not None and not isinstance(
        interval_calibration,
        IntervalCalibration,
    ):
        raise ValueError("interval_calibration must be IntervalCalibration")
    rows = list(matches)
    matched = [row for row in rows if row.status is MatchStatus.MATCHED]
    truth_count = sum(
        row.status in {MatchStatus.MATCHED, MatchStatus.AMBIGUOUS, MatchStatus.UNMATCHED_TRUTH}
        for row in rows
    )
    unmatched_prediction_count = sum(row.status is MatchStatus.UNMATCHED_PREDICTION for row in rows)
    prediction_count = len(matched) + unmatched_prediction_count
    rejected_truth_count = sum(
        row.status in {MatchStatus.AMBIGUOUS, MatchStatus.UNMATCHED_TRUTH} for row in rows
    )
    eligible_truth_count = sum(
        row.eligible_group is not None
        and row.status in {MatchStatus.MATCHED, MatchStatus.AMBIGUOUS, MatchStatus.UNMATCHED_TRUTH}
        for row in rows
    )
    eligible_matched_count = sum(
        row.eligible_group is not None and row.status is MatchStatus.MATCHED for row in rows
    )
    eligible_truth_coverage = (
        eligible_matched_count / eligible_truth_count if eligible_truth_count else None
    )
    if not matched:
        return {
            "available": truth_count > 0,
            "proxy_only": False,
            "matched_count": 0,
            "truth_count": truth_count,
            "eligible_truth_count": eligible_truth_count,
            "eligible_truth_coverage": eligible_truth_coverage,
            "match_rate": 0.0 if truth_count else None,
            "valid_prediction_coverage": 0.0 if prediction_count else None,
            "rejection_rate": rejected_truth_count / truth_count if truth_count else None,
        }
    signed = [
        row.predicted_speed_kmh - row.gt_speed_kmh
        for row in matched
        if row.predicted_speed_kmh is not None and row.gt_speed_kmh is not None
    ]
    absolute = [abs(value) for value in signed]
    uncertainties = [
        float(row.speed_uncertainty_kmh) for row in matched if row.speed_uncertainty_kmh is not None
    ]
    p50_radius = interval_calibration.p50_radius if interval_calibration is not None else 0.67448975
    p90_radius = interval_calibration.p90_radius if interval_calibration is not None else 1.64485363
    p50_hits = sum(_interval_hit(row, p50_radius) for row in matched)
    p90_hits = sum(_interval_hit(row, p90_radius) for row in matched)
    rmse = math.sqrt(mean(value * value for value in signed))
    mean_uncertainty = mean(uncertainties) if uncertainties else None
    return {
        "available": True,
        "proxy_only": False,
        "matched_count": len(matched),
        "truth_count": truth_count,
        "eligible_truth_count": eligible_truth_count,
        "eligible_truth_coverage": eligible_truth_coverage,
        "unmatched_truth_count": sum(row.status is MatchStatus.UNMATCHED_TRUTH for row in rows),
        "ambiguous_count": sum(row.status is MatchStatus.AMBIGUOUS for row in rows),
        "unmatched_prediction_count": unmatched_prediction_count,
        "match_rate": len(matched) / truth_count if truth_count else None,
        "valid_prediction_coverage": len(matched) / prediction_count if prediction_count else None,
        "rejection_rate": rejected_truth_count / truth_count if truth_count else None,
        "speed_mae_kmh": mean(absolute),
        "speed_rmse_kmh": rmse,
        "speed_median_ae_kmh": median(absolute),
        "speed_p95_ae_kmh": _percentile(absolute, 0.95),
        "signed_bias_kmh": mean(signed),
        "within_3_kmh_ratio": _within_ratio(absolute, 3.0),
        "within_5_kmh_ratio": _within_ratio(absolute, 5.0),
        "within_10_kmh_ratio": _within_ratio(absolute, 10.0),
        "p50_interval_coverage": p50_hits / len(uncertainties) if uncertainties else None,
        "p90_interval_coverage": p90_hits / len(uncertainties) if uncertainties else None,
        "mean_interval_width_kmh": 2 * p90_radius * mean(uncertainties) if uncertainties else None,
        "mean_predicted_uncertainty_kmh": mean_uncertainty,
        "uncertainty_calibration_ratio": (
            rmse / max(mean_uncertainty, 1e-9) if mean_uncertainty is not None else None
        ),
    }


def build_matching_sensitivity(
    truth_events: Iterable[SpeedGroundTruthEvent],
    predictions: Iterable[PredictedCrossingEvent],
    *,
    run_id: str,
    thresholds_s: tuple[float, ...] = (0.25, 0.5, 1.0),
    ambiguity_margin_s: float = 0.05,
) -> list[dict[str, Any]]:
    truths = list(truth_events)
    predicted = list(predictions)
    return [
        {
            "max_time_diff_s": threshold,
            **build_match_metrics(
                SpeedGroundTruthMatcher(
                    max_time_diff_s=threshold,
                    ambiguity_margin_s=ambiguity_margin_s,
                ).match(truths, predicted, run_id=run_id)
            ),
        }
        for threshold in thresholds_s
    ]


def export_legacy_ground_truth_rows(
    matches: Iterable[SpeedGroundTruthMatch],
    *,
    frame_window: int = 5,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in matches:
        if (
            item.status is not MatchStatus.MATCHED
            or item.predicted_frame_index is None
            or item.tracker_id is None
            or item.gt_speed_kmh is None
        ):
            continue
        rows.append(
            {
                "clip": item.clip,
                "tracker_id": item.tracker_id,
                "frame_start": max(0, item.predicted_frame_index - frame_window),
                "frame_end": item.predicted_frame_index + frame_window,
                "class_name": item.class_name or "vehicle",
                "gt_speed_kmh": item.gt_speed_kmh,
                "source": "matched_independent_ground_truth",
                "confidence": 1.0,
            }
        )
    return rows


def predicted_crossing_events_from_frame_reports(
    frame_reports: Iterable[Mapping[str, Any]],
    *,
    clip: str,
    camera_id: str,
    lines: Iterable[MeasurementLine],
) -> list[PredictedCrossingEvent]:
    measurement_lines = list(lines)
    previous: dict[tuple[int, str], tuple[int, float, float, Mapping[str, Any]]] = {}
    emitted: set[tuple[int, str]] = set()
    events: list[PredictedCrossingEvent] = []
    for report in frame_reports:
        frame_index = int(report.get("frame_index", 0))
        timestamp_s = float(report.get("timestamp_sec", 0.0))
        tracks = report.get("active_tracks", [])
        if not isinstance(tracks, list):
            continue
        for track in tracks:
            if not isinstance(track, Mapping) or not bool(track.get("physics_valid")):
                continue
            speed = _optional_number(track.get("speed_kmh"))
            bbox = track.get("xyxy")
            if speed is None or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            tracker_id = int(track["tracker_id"])
            point = ((float(bbox[0]) + float(bbox[2])) / 2.0, float(bbox[3]))
            for line in measurement_lines:
                key = (tracker_id, line.line_id)
                side = _line_side(point, line)
                prior = previous.get(key)
                previous[key] = (frame_index, timestamp_s, side, track)
                if prior is None or key in emitted or prior[2] * side > 0:
                    continue
                prior_frame, prior_time, prior_side, prior_track = prior
                weight = abs(prior_side) + abs(side)
                alpha = abs(prior_side) / weight if weight else 0.5
                prior_speed = _optional_number(prior_track.get("speed_kmh"))
                predicted_speed = (
                    prior_speed + (speed - prior_speed) * alpha
                    if prior_speed is not None
                    else speed
                )
                events.append(
                    PredictedCrossingEvent(
                        clip=clip,
                        camera_id=camera_id,
                        measurement_line=line.line_id,
                        tracker_id=tracker_id,
                        timestamp_s=prior_time + (timestamp_s - prior_time) * alpha,
                        frame_index=round(prior_frame + (frame_index - prior_frame) * alpha),
                        lane_id=_optional_text_value(track.get("lane_id") or track.get("plane_id")),
                        class_name=str(track.get("class_name") or "vehicle"),
                        predicted_speed_kmh=predicted_speed,
                        speed_uncertainty_kmh=_optional_number(track.get("speed_uncertainty_kmh")),
                        speed_confidence=_optional_number(track.get("speed_confidence")),
                        distance_band=_optional_text_value(track.get("distance_band")),
                        occlusion_band=_occlusion_band(track),
                    )
                )
                emitted.add(key)
    return events


def _class_family(class_name: str) -> str:
    normalized = class_name.strip().lower()
    if normalized in {"car", "truck", "bus", "motorcycle", "motorbike", "vehicle"}:
        return "vehicle"
    return normalized


def _lane_compatible(truth_lane: str | None, predicted_lane: str | None) -> bool:
    if not truth_lane or not predicted_lane:
        return True
    return bool(set(truth_lane.split("|")) & set(predicted_lane.split("|")))


def _line_side(point: tuple[float, float], line: MeasurementLine) -> float:
    x1, y1 = line.start
    x2, y2 = line.end
    return (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)


def _optional_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _optional_text_value(value: Any) -> str | None:
    return str(value) if value is not None and value != "" else None


def _occlusion_band(track: Mapping[str, Any]) -> str | None:
    explicit = _optional_text_value(track.get("occlusion_band"))
    if explicit is not None:
        return explicit
    confidence = _optional_number(track.get("occlusion_confidence"))
    if confidence is None:
        return None
    if confidence >= 0.8:
        return "clear"
    return "partial" if confidence >= 0.5 else "heavy"


def _event_time(event: SpeedGroundTruthEvent | PredictedCrossingEvent) -> float:
    if event.timestamp_s is None:
        raise ValueError("time-based matching requires timestamp_s")
    return event.timestamp_s


def _interval_hit(row: SpeedGroundTruthMatch, multiplier: float) -> int:
    if (
        row.speed_uncertainty_kmh is None
        or row.predicted_speed_kmh is None
        or row.gt_speed_kmh is None
    ):
        return 0
    half_width = multiplier * row.speed_uncertainty_kmh
    return int(
        row.predicted_speed_kmh - half_width
        <= row.gt_speed_kmh
        <= row.predicted_speed_kmh + half_width
    )


def _within_ratio(values: list[float], threshold: float) -> float:
    return sum(value <= threshold for value in values) / len(values)


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]
