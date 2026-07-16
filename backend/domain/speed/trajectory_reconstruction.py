from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from domain.motion.router import MotionRouter
from domain.speed.confidence_calibration import SpeedConfidenceCalibrator
from domain.speed.evidence import SpeedExperimentProfile
from domain.speed.imm import LightweightIMMEstimator
from domain.speed.stability import SpeedStabilityMetrics, compute_speed_stability
from domain.tracking.tracklet_reassociation import (
    TrackletReAssociationService,
    TrackletReassociationSummary,
)


@dataclass(frozen=True)
class TrajectoryPoint:
    report_index: int
    timestamp_sec: float
    world_x: float
    world_y: float
    raw_speed_kmh: float | None
    frame_index: int | None = None
    lane_id: str | None = None
    world_covariance_m2: tuple[tuple[float, float], tuple[float, float]] | None = None
    detection_confidence: float | None = None
    measurement_confidence: float | None = None
    speed_confidence: float | None = None
    speed_uncertainty_kmh: float | None = None
    position_rmse_m: float | None = None
    calibration_confidence: float | None = None
    contact_confidence: float | None = None
    tracking_confidence: float | None = None
    occlusion_confidence: float | None = None
    reconstructed: bool = False


class TrajectoryReconstructor:
    def __init__(self, motion_router: MotionRouter | None = None) -> None:
        self.motion_router = motion_router or MotionRouter()
        self.confidence_calibrator = SpeedConfidenceCalibrator()
        self.imm_estimator = LightweightIMMEstimator()
        self.tracklet_reassociation = TrackletReAssociationService()

    def reconstruct_reports(
        self,
        frame_reports: list[dict[str, Any]],
        *,
        experiment_profile: SpeedExperimentProfile | None = None,
    ) -> list[dict[str, Any]]:
        experiment_profile = experiment_profile or SpeedExperimentProfile.default()
        grouped = self._group_points(frame_reports)
        updated_reports = [self._copy_report(report) for report in frame_reports]
        if not experiment_profile.use_trajectory_reconstruction:
            return updated_reports
        for (tracker_id, class_id), points in grouped.items():
            if not points:
                continue
            profile = self.motion_router.route_class(class_id)
            if not profile.should_estimate_speed:
                continue
            track_points = (
                self._fill_short_gaps(frame_reports, points)
                if experiment_profile.fill_short_gaps
                else points
            )
            reconstructed = self.reconstruct_track(track_points, class_id)
            self._apply_track(updated_reports, tracker_id, class_id, reconstructed)
        if experiment_profile.use_imm_smoothing:
            self._apply_imm_modes(updated_reports)
        reassociation_summary = TrackletReassociationSummary(0, 0, 0)
        if experiment_profile.use_tracklet_reassociation:
            updated_reports, reassociation_summary = self.tracklet_reassociation.relink_reports(
                updated_reports
            )
        confidence_summary: dict[str, Any] = {"model_reference": "disabled_by_experiment_profile"}
        if experiment_profile.calibrate_confidence:
            confidence_summary = self._apply_confidence_calibration(updated_reports)
        model_benchmark = self._model_comparison_benchmark(frame_reports, updated_reports)
        diagnostics = self._trajectory_diagnostics(updated_reports)
        for report in updated_reports:
            report["trajectory_diagnostics"] = diagnostics
            report["confidence_calibration_summary"] = confidence_summary
            report["tracklet_reassociation_summary"] = reassociation_summary.to_dict()
            report["model_comparison_benchmark"] = model_benchmark
        return updated_reports

    @staticmethod
    def stage_status(profile: SpeedExperimentProfile) -> dict[str, bool]:
        return {
            "trajectory_reconstruction": profile.use_trajectory_reconstruction,
            "fill_short_gaps": profile.fill_short_gaps,
            "imm_smoothing": profile.use_imm_smoothing,
            "tracklet_reassociation": profile.use_tracklet_reassociation,
            "confidence_calibration": profile.calibrate_confidence,
        }

    def reconstruct_track(
        self,
        points: list[TrajectoryPoint],
        class_id: int,
    ) -> list[dict[str, Any]]:
        if len(points) < 3:
            if class_id == 0 and len(points) == 2:
                return self._short_pedestrian_bootstrap(points)
            return [self._empty_reconstruction(point, "insufficient_samples") for point in points]

        profile = self.motion_router.route_class(class_id)
        timestamps = np.array([point.timestamp_sec for point in points], dtype=np.float64)
        xs = np.array([point.world_x for point in points], dtype=np.float64)
        ys = np.array([point.world_y for point in points], dtype=np.float64)
        xs, ys = self._repair_outliers(
            timestamps,
            xs,
            ys,
            profile.hard_max_speed_kmh or profile.max_speed_kmh,
        )
        xs = self._smooth_series(timestamps, xs, class_id)
        ys = self._smooth_series(timestamps, ys, class_id)
        xs, ys = self._kalman_rts_smooth(timestamps, xs, ys, profile.process_noise)
        velocities = self._velocities(timestamps, xs, ys)
        speeds = np.linalg.norm(velocities, axis=1) * 3.6
        accelerations = self._accelerations(timestamps, speeds)
        metrics = compute_speed_stability(
            timestamps.tolist(),
            [float(speed) for speed in speeds],
            [None if value is None else float(value) for value in accelerations],
        )
        return [
            self._point_result(
                point,
                class_id,
                float(xs[index]),
                float(ys[index]),
                velocities[index],
                float(speeds[index]),
                accelerations[index],
                metrics,
            )
            for index, point in enumerate(points)
        ]

    @staticmethod
    def _group_points(
        frame_reports: list[dict[str, Any]],
    ) -> dict[tuple[int, int], list[TrajectoryPoint]]:
        grouped: dict[tuple[int, int], list[TrajectoryPoint]] = {}
        for report_index, report in enumerate(frame_reports):
            frame_index = int(report.get("frame_index", report_index))
            timestamp = float(report.get("timestamp_sec", 0.0))
            for track in report.get("active_tracks", []):
                if not isinstance(track, dict):
                    continue
                tracker_id = int(track.get("tracker_id", -1))
                class_id = int(track.get("class_id", -1))
                world_x = track.get("ground_x_m")
                world_y = track.get("ground_y_m")
                if world_x is None or world_y is None:
                    continue
                grouped.setdefault((tracker_id, class_id), []).append(
                    TrajectoryPoint(
                        report_index=report_index,
                        frame_index=frame_index,
                        timestamp_sec=timestamp,
                        world_x=float(world_x),
                        world_y=float(world_y),
                        raw_speed_kmh=(
                            float(track["speed_kmh"])
                            if track.get("speed_kmh") is not None
                            else None
                        ),
                        lane_id=(
                            str(track["lane_id"]) if track.get("lane_id") is not None else None
                        ),
                        world_covariance_m2=TrajectoryReconstructor._optional_covariance(track),
                        detection_confidence=TrajectoryReconstructor._optional_track_float(
                            track,
                            "detection_confidence",
                        ),
                        measurement_confidence=TrajectoryReconstructor._optional_track_float(
                            track,
                            "measurement_confidence",
                        ),
                        speed_confidence=(
                            float(track["speed_confidence"])
                            if track.get("speed_confidence") is not None
                            else None
                        ),
                        speed_uncertainty_kmh=(
                            float(track["speed_uncertainty_kmh"])
                            if track.get("speed_uncertainty_kmh") is not None
                            else None
                        ),
                        position_rmse_m=(
                            float(track["position_rmse_m"])
                            if track.get("position_rmse_m") is not None
                            else None
                        ),
                        calibration_confidence=TrajectoryReconstructor._optional_track_float(
                            track,
                            "calibration_confidence",
                        ),
                        contact_confidence=TrajectoryReconstructor._optional_track_float(
                            track,
                            "contact_confidence",
                        ),
                        tracking_confidence=TrajectoryReconstructor._optional_track_float(
                            track,
                            "tracking_confidence",
                        ),
                        occlusion_confidence=TrajectoryReconstructor._optional_track_float(
                            track,
                            "occlusion_confidence",
                        ),
                        reconstructed=bool(track.get("reconstructed", False)),
                    )
                )
        return grouped

    @staticmethod
    def _fill_short_gaps(
        frame_reports: list[dict[str, Any]],
        points: list[TrajectoryPoint],
        max_gap_frames: int = 3,
    ) -> list[TrajectoryPoint]:
        if len(points) < 2:
            return points
        by_index = {point.report_index: point for point in points}
        filled: list[TrajectoryPoint] = []
        sorted_points = sorted(
            points,
            key=lambda point: (
                point.report_index if point.frame_index is None else point.frame_index,
                point.report_index,
            ),
        )
        for left, right in zip(sorted_points, sorted_points[1:], strict=False):
            filled.append(left)
            left_frame_index = left.report_index if left.frame_index is None else left.frame_index
            right_frame_index = (
                right.report_index if right.frame_index is None else right.frame_index
            )
            missing_source_frames = right_frame_index - left_frame_index - 1
            has_v2_lineage = any(
                value is not None
                for value in (
                    left.world_covariance_m2,
                    right.world_covariance_m2,
                    left.detection_confidence,
                    right.detection_confidence,
                    left.measurement_confidence,
                    right.measurement_confidence,
                )
            )
            incomplete_v2_lineage = has_v2_lineage and any(
                value is None
                for value in (
                    left.world_covariance_m2,
                    right.world_covariance_m2,
                    left.detection_confidence,
                    right.detection_confidence,
                    left.measurement_confidence,
                    right.measurement_confidence,
                )
            )
            if (
                missing_source_frames <= 0
                or missing_source_frames > max_gap_frames
                or left.lane_id != right.lane_id
                or incomplete_v2_lineage
            ):
                continue
            for report_index in range(left.report_index + 1, right.report_index):
                if report_index in by_index or report_index >= len(frame_reports):
                    continue
                report = frame_reports[report_index]
                frame_index = int(report.get("frame_index", report_index))
                if not left_frame_index < frame_index < right_frame_index:
                    continue
                ratio = (frame_index - left_frame_index) / (right_frame_index - left_frame_index)
                timestamp = float(report.get("timestamp_sec", left.timestamp_sec))
                filled.append(
                    TrajectoryPoint(
                        report_index=report_index,
                        frame_index=frame_index,
                        timestamp_sec=timestamp,
                        world_x=left.world_x + (right.world_x - left.world_x) * ratio,
                        world_y=left.world_y + (right.world_y - left.world_y) * ratio,
                        raw_speed_kmh=None,
                        lane_id=left.lane_id,
                        world_covariance_m2=TrajectoryReconstructor._interpolate_covariance(
                            left.world_covariance_m2,
                            right.world_covariance_m2,
                            ratio,
                        ),
                        detection_confidence=TrajectoryReconstructor._interpolate_optional(
                            left.detection_confidence,
                            right.detection_confidence,
                            ratio,
                        ),
                        measurement_confidence=TrajectoryReconstructor._interpolate_optional(
                            left.measurement_confidence,
                            right.measurement_confidence,
                            ratio,
                        ),
                        speed_confidence=TrajectoryReconstructor._interpolate_optional(
                            left.speed_confidence,
                            right.speed_confidence,
                            ratio,
                        ),
                        speed_uncertainty_kmh=TrajectoryReconstructor._interpolate_optional(
                            left.speed_uncertainty_kmh,
                            right.speed_uncertainty_kmh,
                            ratio,
                        ),
                        position_rmse_m=TrajectoryReconstructor._interpolate_optional(
                            left.position_rmse_m,
                            right.position_rmse_m,
                            ratio,
                        ),
                        calibration_confidence=TrajectoryReconstructor._interpolate_optional(
                            left.calibration_confidence,
                            right.calibration_confidence,
                            ratio,
                        ),
                        contact_confidence=TrajectoryReconstructor._interpolate_optional(
                            left.contact_confidence,
                            right.contact_confidence,
                            ratio,
                        ),
                        tracking_confidence=TrajectoryReconstructor._interpolate_optional(
                            left.tracking_confidence,
                            right.tracking_confidence,
                            ratio,
                        ),
                        occlusion_confidence=TrajectoryReconstructor._interpolate_optional(
                            left.occlusion_confidence,
                            right.occlusion_confidence,
                            ratio,
                        ),
                        reconstructed=True,
                    )
                )
        filled.append(sorted_points[-1])
        return sorted(filled, key=lambda point: point.report_index)

    @staticmethod
    def _trajectory_diagnostics(frame_reports: list[dict[str, Any]]) -> dict[str, object]:
        total_track_entries = 0
        reconstructed_entries = 0
        low_confidence_entries = 0
        id_switch_risk_entries = 0
        speed_frozen_entries = 0
        bev_rejected_entries = 0
        contact_low_confidence_entries = 0
        calibrated_low_confidence_entries = 0
        tracklet_relinked_entries = 0
        physics_valid_reconstructed_missing_lineage_count = 0
        track_frame_indices: dict[int, list[int]] = {}
        reconstructed_frame_indices: dict[int, list[int]] = {}
        for report_index, report in enumerate(frame_reports):
            frame_index = int(report.get("frame_index", report_index))
            for track in report.get("active_tracks", []):
                if not isinstance(track, dict):
                    continue
                total_track_entries += 1
                if bool(track.get("reconstructed", False)):
                    reconstructed_entries += 1
                    if track.get("physics_valid") is True and any(
                        track.get(key) is None
                        for key in (
                            "lane_id",
                            "world_position_covariance",
                            "detection_confidence",
                            "measurement_confidence",
                        )
                    ):
                        physics_valid_reconstructed_missing_lineage_count += 1
                if track.get("quality_label") == "low_confidence" or not bool(
                    track.get("physics_valid", True),
                ):
                    low_confidence_entries += 1
                if float(track.get("id_switch_risk") or 0.0) >= 0.75:
                    id_switch_risk_entries += 1
                if bool(track.get("speed_frozen", False)):
                    speed_frozen_entries += 1
                if track.get("bev_risk_level") == "rejected":
                    bev_rejected_entries += 1
                contact_fusion_confidence = track.get("contact_fusion_confidence")
                if (
                    float(1.0 if contact_fusion_confidence is None else contact_fusion_confidence)
                    < 0.45
                ):
                    contact_low_confidence_entries += 1
                calibrated_confidence = track.get("speed_confidence_calibrated")
                if float(1.0 if calibrated_confidence is None else calibrated_confidence) < 0.4:
                    calibrated_low_confidence_entries += 1
                if bool(track.get("tracklet_relinked", False)):
                    tracklet_relinked_entries += 1
                tracker_id = int(track.get("tracker_id", -1))
                if tracker_id >= 0:
                    track_frame_indices.setdefault(tracker_id, []).append(frame_index)
                    if bool(track.get("reconstructed", False)):
                        reconstructed_frame_indices.setdefault(tracker_id, []).append(frame_index)
        fragmentation_count = 0
        for indices in track_frame_indices.values():
            ordered = sorted(set(indices))
            fragmentation_count += sum(
                1
                for previous, current in zip(ordered, ordered[1:], strict=False)
                if current - previous > 1
            )
        reconstructed_gap_runs = 0
        for indices in reconstructed_frame_indices.values():
            ordered_reconstructed = sorted(set(indices))
            if ordered_reconstructed:
                reconstructed_gap_runs += 1
                reconstructed_gap_runs += sum(
                    1
                    for previous, current in zip(
                        ordered_reconstructed,
                        ordered_reconstructed[1:],
                        strict=False,
                    )
                    if current - previous > 1
                )
        fragmentation_count = max(fragmentation_count, reconstructed_gap_runs)
        denominator = max(total_track_entries, 1)
        return {
            "track_entry_count": total_track_entries,
            "reconstructed_track_entries": reconstructed_entries,
            "reconstructed_ratio": reconstructed_entries / denominator,
            "low_confidence_ratio": low_confidence_entries / denominator,
            "track_fragmentation_count": fragmentation_count,
            "id_switch_risk_count": id_switch_risk_entries,
            "speed_frozen_ratio": speed_frozen_entries / denominator,
            "bev_rejected_ratio": bev_rejected_entries / denominator,
            "contact_fusion_low_confidence_ratio": (contact_low_confidence_entries / denominator),
            "tracklet_relinked_count": tracklet_relinked_entries,
            "physics_valid_reconstructed_missing_lineage_count": (
                physics_valid_reconstructed_missing_lineage_count
            ),
            "calibrated_low_confidence_ratio": (calibrated_low_confidence_entries / denominator),
            "model_reference": (
                "trajectory_gap_fill + kalman_rts_smoother + imm_diagnostics + "
                "tracklet_reassociation"
            ),
        }

    @staticmethod
    def _class_id_for_track(frame_reports: list[dict[str, Any]], tracker_id: int) -> int | None:
        for report in frame_reports:
            for track in report.get("active_tracks", []):
                if isinstance(track, dict) and int(track.get("tracker_id", -1)) == tracker_id:
                    return int(track.get("class_id", -1))
        return None

    @staticmethod
    def _copy_report(report: dict[str, Any]) -> dict[str, Any]:
        copied = dict(report)
        copied["active_tracks"] = [
            dict(track) if isinstance(track, dict) else track
            for track in report.get("active_tracks", [])
        ]
        return copied

    @staticmethod
    def _repair_outliers(
        timestamps: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
        hard_max_speed_kmh: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(timestamps) < 4:
            return xs, ys
        repaired_x = xs.copy()
        repaired_y = ys.copy()
        delta_t = np.diff(timestamps)
        valid_delta = delta_t > 1e-6
        if not np.any(valid_delta):
            return repaired_x, repaired_y
        step_distances = np.linalg.norm(np.diff(np.column_stack([xs, ys]), axis=0), axis=1)
        step_speeds = np.zeros_like(step_distances)
        step_speeds[valid_delta] = step_distances[valid_delta] / delta_t[valid_delta] * 3.6
        outlier: np.ndarray = np.zeros(len(timestamps), dtype=bool)
        outlier[1:] |= step_speeds > hard_max_speed_kmh
        outlier[:-1] |= step_speeds > hard_max_speed_kmh
        fit = np.polyfit(timestamps, xs, deg=1), np.polyfit(timestamps, ys, deg=1)
        expected_x = np.polyval(fit[0], timestamps)
        expected_y = np.polyval(fit[1], timestamps)
        residual = np.linalg.norm(
            np.column_stack([xs - expected_x, ys - expected_y]),
            axis=1,
        )
        median_residual = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median_residual)))
        residual_gate = max(2.0, median_residual + 4.0 * max(mad, 1e-6))
        outlier |= residual > residual_gate
        if not np.any(outlier) or np.count_nonzero(~outlier) < 3:
            return repaired_x, repaired_y
        valid = ~outlier
        repaired_x[outlier] = np.interp(timestamps[outlier], timestamps[valid], xs[valid])
        repaired_y[outlier] = np.interp(timestamps[outlier], timestamps[valid], ys[valid])
        return repaired_x, repaired_y

    @staticmethod
    def _smooth_series(timestamps: np.ndarray, values: np.ndarray, class_id: int) -> np.ndarray:
        if len(values) < 5:
            return values
        try:
            from scipy.signal import savgol_filter
        except ImportError:
            return values
        median_dt = float(np.median(np.diff(timestamps))) if len(timestamps) > 1 else 1.0 / 30.0
        window_sec = 2.5 if class_id in MotionRouter.VEHICLE_CLASS_IDS else 1.8
        window = max(5, int(round(window_sec / max(median_dt, 1e-3))))
        window = min(window, len(values))
        if window % 2 == 0:
            window -= 1
        if window < 5:
            return values
        return savgol_filter(values, window_length=window, polyorder=2, mode="interp")

    @staticmethod
    def _kalman_rts_smooth(
        timestamps: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
        process_noise: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(xs) < 3:
            return xs, ys
        q = 0.05 if process_noise == "low" else 0.45
        r = 0.18 if process_noise == "low" else 0.30
        count = len(xs)
        observations = np.column_stack([xs, ys]).astype(np.float64)
        states: np.ndarray = np.zeros((count, 4, 1), dtype=np.float64)
        covariances: np.ndarray = np.zeros((count, 4, 4), dtype=np.float64)
        predicted_states = np.zeros_like(states)
        predicted_covariances = np.zeros_like(covariances)
        initial_velocity = TrajectoryReconstructor._initial_velocity(timestamps, xs, ys)
        states[0] = np.array(
            [[xs[0]], [ys[0]], [initial_velocity[0]], [initial_velocity[1]]],
            dtype=np.float64,
        )
        covariances[0] = np.diag([r, r, 10.0, 10.0]).astype(np.float64)
        observation_matrix = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        measurement_covariance = np.eye(2, dtype=np.float64) * r
        identity: np.ndarray = np.eye(4, dtype=np.float64)

        for index in range(1, count):
            delta_t = max(float(timestamps[index] - timestamps[index - 1]), 1e-3)
            transition = TrajectoryReconstructor._transition_matrix(delta_t)
            process_covariance = TrajectoryReconstructor._process_covariance(delta_t, q)
            predicted_states[index] = transition @ states[index - 1]
            predicted_covariances[index] = (
                transition @ covariances[index - 1] @ transition.T + process_covariance
            )
            measurement = observations[index].reshape(2, 1)
            innovation = measurement - observation_matrix @ predicted_states[index]
            innovation_covariance = (
                observation_matrix @ predicted_covariances[index] @ observation_matrix.T
                + measurement_covariance
            )
            gain = (
                predicted_covariances[index]
                @ observation_matrix.T
                @ np.linalg.pinv(innovation_covariance)
            )
            states[index] = predicted_states[index] + gain @ innovation
            covariances[index] = (identity - gain @ observation_matrix) @ predicted_covariances[
                index
            ]

        smoothed_states = states.copy()
        smoothed_covariances = covariances.copy()
        for index in range(count - 2, -1, -1):
            delta_t = max(float(timestamps[index + 1] - timestamps[index]), 1e-3)
            transition = TrajectoryReconstructor._transition_matrix(delta_t)
            predicted_covariance = predicted_covariances[index + 1]
            smoother_gain = covariances[index] @ transition.T @ np.linalg.pinv(predicted_covariance)
            smoothed_states[index] = states[index] + smoother_gain @ (
                smoothed_states[index + 1] - predicted_states[index + 1]
            )
            smoothed_covariances[index] = (
                covariances[index]
                + smoother_gain
                @ (smoothed_covariances[index + 1] - predicted_covariance)
                @ smoother_gain.T
            )

        return smoothed_states[:, 0, 0], smoothed_states[:, 1, 0]

    @staticmethod
    def _ema(values: np.ndarray, alpha: float) -> np.ndarray:
        smoothed = values.copy()
        for index in range(1, len(values)):
            smoothed[index] = alpha * values[index] + (1.0 - alpha) * smoothed[index - 1]
        return smoothed

    @staticmethod
    def _velocities(timestamps: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        velocities: np.ndarray = np.zeros((len(timestamps), 2), dtype=np.float64)
        if len(timestamps) < 2:
            return velocities
        velocities[:, 0] = np.gradient(xs, timestamps, edge_order=1)
        velocities[:, 1] = np.gradient(ys, timestamps, edge_order=1)
        return velocities

    @staticmethod
    def _accelerations(timestamps: np.ndarray, speeds_kmh: np.ndarray) -> list[float | None]:
        if len(timestamps) < 2:
            return [None for _ in speeds_kmh]
        speed_mps = speeds_kmh / 3.6
        acceleration = np.gradient(speed_mps, timestamps, edge_order=1)
        return [float(value) for value in acceleration]

    @staticmethod
    def _apply_track(
        reports: list[dict[str, Any]],
        tracker_id: int,
        class_id: int,
        reconstructed: list[dict[str, Any]],
    ) -> None:
        by_report = {int(item["report_index"]): item for item in reconstructed}
        for report_index, report in enumerate(reports):
            item = by_report.get(report_index)
            if item is None:
                continue
            active_tracks = report.setdefault("active_tracks", [])
            found = False
            for track in active_tracks:
                if (
                    isinstance(track, dict)
                    and int(track.get("tracker_id", -1)) == tracker_id
                    and int(track.get("class_id", -1)) == class_id
                ):
                    track.update(
                        {key: value for key, value in item.items() if key != "report_index"}
                    )
                    found = True
                    break
            if not found and bool(item.get("reconstructed", False)):
                active_tracks.append(
                    {
                        "tracker_id": tracker_id,
                        "class_id": class_id,
                        "class_name": "reconstructed",
                        "confidence": item.get("detection_confidence"),
                        **{key: value for key, value in item.items() if key != "report_index"},
                    }
                )

    def _apply_imm_modes(self, reports: list[dict[str, Any]]) -> None:
        grouped = self._group_points(reports)
        for (tracker_id, class_id), points in grouped.items():
            if len(points) < 3:
                continue
            ordered = sorted(points, key=lambda point: point.report_index)
            states = self.imm_estimator.estimate(
                [point.timestamp_sec for point in ordered],
                [point.world_x for point in ordered],
                [point.world_y for point in ordered],
            )
            for point, state in zip(ordered, states, strict=False):
                for track in reports[point.report_index].get("active_tracks", []):
                    if (
                        isinstance(track, dict)
                        and int(track.get("tracker_id", -1)) == tracker_id
                        and int(track.get("class_id", -1)) == class_id
                    ):
                        track.update(state.to_dict())
                        break

    def _apply_confidence_calibration(
        self,
        reports: list[dict[str, Any]],
    ) -> dict[str, object]:
        for report in reports:
            for track in report.get("active_tracks", []):
                if not isinstance(track, dict) or track.get("speed_kmh") is None:
                    continue
                calibrated = self.confidence_calibrator.calibrate(track)
                track.update(calibrated.to_dict())
        return self.confidence_calibrator.summarize(reports)

    @staticmethod
    def _model_comparison_benchmark(
        baseline_reports: list[dict[str, Any]],
        optimized_reports: list[dict[str, Any]],
    ) -> dict[str, object]:
        baseline = TrajectoryReconstructor._benchmark_metrics(baseline_reports)
        optimized = TrajectoryReconstructor._benchmark_metrics(optimized_reports)
        return {
            "baseline": baseline,
            "optimized": optimized,
            "gates": {
                "speed_jump_p95_not_increased": (
                    TrajectoryReconstructor._not_increased(
                        baseline.get("speed_jump_p95_kmh"),
                        optimized.get("speed_jump_p95_kmh"),
                    )
                ),
                "acceleration_p95_not_increased": (
                    TrajectoryReconstructor._not_increased(
                        baseline.get("acceleration_p95_mps2"),
                        optimized.get("acceleration_p95_mps2"),
                    )
                ),
                "jerk_p95_not_increased": TrajectoryReconstructor._not_increased(
                    baseline.get("jerk_p95_mps3"),
                    optimized.get("jerk_p95_mps3"),
                ),
            },
            "model_reference": "baseline_vs_rts_imm_tracklet_repair",
        }

    @staticmethod
    def _benchmark_metrics(reports: list[dict[str, Any]]) -> dict[str, float | None]:
        speed_jumps: list[float] = []
        accelerations: list[float] = []
        jerks: list[float] = []
        speed_tracks = 0
        active_tracks = 0
        for report in reports:
            for track in report.get("active_tracks", []):
                if not isinstance(track, dict):
                    continue
                active_tracks += 1
                if track.get("speed_kmh") is not None:
                    speed_tracks += 1
                TrajectoryReconstructor._append_numeric(
                    speed_jumps,
                    track.get("speed_jump_p95_kmh"),
                )
                TrajectoryReconstructor._append_numeric(
                    accelerations,
                    track.get("acceleration_p95_mps2"),
                )
                TrajectoryReconstructor._append_numeric(jerks, track.get("jerk_p95_mps3"))
        return {
            "speed_jump_p95_kmh": TrajectoryReconstructor._p95(speed_jumps),
            "acceleration_p95_mps2": TrajectoryReconstructor._p95(accelerations),
            "jerk_p95_mps3": TrajectoryReconstructor._p95(jerks),
            "speed_tracks": float(speed_tracks),
            "active_tracks": float(active_tracks),
            "speed_track_ratio": speed_tracks / max(active_tracks, 1),
        }

    @staticmethod
    def _append_numeric(values: list[float], value: object) -> None:
        if isinstance(value, int | float):
            values.append(float(value))

    @staticmethod
    def _interpolate_optional(
        left: float | None,
        right: float | None,
        ratio: float,
    ) -> float | None:
        if left is None and right is None:
            return None
        if left is None:
            return right
        if right is None:
            return left
        return float(left + (right - left) * ratio)

    @staticmethod
    def _interpolate_covariance(
        left: tuple[tuple[float, float], tuple[float, float]] | None,
        right: tuple[tuple[float, float], tuple[float, float]] | None,
        ratio: float,
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        if left is None:
            return right
        if right is None:
            return left
        return (
            (
                float(left[0][0] + (right[0][0] - left[0][0]) * ratio),
                float(left[0][1] + (right[0][1] - left[0][1]) * ratio),
            ),
            (
                float(left[1][0] + (right[1][0] - left[1][0]) * ratio),
                float(left[1][1] + (right[1][1] - left[1][1]) * ratio),
            ),
        )

    @staticmethod
    def _optional_track_float(track: dict[str, Any], key: str) -> float | None:
        value = track.get(key)
        return float(value) if isinstance(value, int | float) else None

    @staticmethod
    def _optional_covariance(
        track: dict[str, Any],
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        value = track.get("world_position_covariance")
        if value is None:
            value = track.get("position_covariance")
        if value is None:
            return None
        try:
            covariance = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if covariance.shape != (2, 2) or not bool(np.all(np.isfinite(covariance))):
            return None
        return (
            (float(covariance[0, 0]), float(covariance[0, 1])),
            (float(covariance[1, 0]), float(covariance[1, 1])),
        )

    @staticmethod
    def _lineage_mapping(point: TrajectoryPoint) -> dict[str, Any]:
        covariance = (
            None
            if point.world_covariance_m2 is None
            else [list(row) for row in point.world_covariance_m2]
        )
        return {
            "lane_id": point.lane_id,
            "position_covariance": covariance,
            "world_position_covariance": covariance,
            "detection_confidence": point.detection_confidence,
            "measurement_confidence": point.measurement_confidence,
        }

    @staticmethod
    def _p95(values: list[float]) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        index = min(len(ordered) - 1, int(round((len(ordered) - 1) * 0.95)))
        return float(ordered[index])

    @staticmethod
    def _not_increased(
        baseline: float | None,
        optimized: float | None,
    ) -> bool:
        if baseline is None or optimized is None:
            return True
        return optimized <= baseline + 1e-9

    @staticmethod
    def _point_result(
        point: TrajectoryPoint,
        class_id: int,
        world_x: float,
        world_y: float,
        velocity: np.ndarray,
        speed_kmh: float,
        acceleration: float | None,
        metrics: SpeedStabilityMetrics,
    ) -> dict[str, Any]:
        heading = None
        if abs(float(velocity[0])) > 1e-9 or abs(float(velocity[1])) > 1e-9:
            heading = (
                math.degrees(math.atan2(float(velocity[1]), float(velocity[0]))) + 360.0
            ) % 360.0
        initial_quality_label = (
            "stable" if metrics.stability_label != "unstable_observation" else "low_confidence"
        )
        display_speed_kmh = TrajectoryReconstructor._display_speed_kmh(class_id, speed_kmh)
        speed_confidence = TrajectoryReconstructor._reconstructed_speed_confidence(
            point,
            metrics,
            class_id,
            display_speed_kmh,
        )
        speed_uncertainty_kmh = TrajectoryReconstructor._reconstructed_uncertainty(
            point,
            display_speed_kmh,
            metrics,
            class_id,
        )
        speed_interval = [
            float(max(0.0, display_speed_kmh - speed_uncertainty_kmh)),
            float(display_speed_kmh + speed_uncertainty_kmh),
        ]
        calibration_confidence = (
            0.85 if point.calibration_confidence is None else point.calibration_confidence
        )
        contact_confidence = 0.72 if point.contact_confidence is None else point.contact_confidence
        tracking_confidence = (
            0.85 if point.tracking_confidence is None else point.tracking_confidence
        )
        occlusion_confidence = (
            0.9 if point.occlusion_confidence is None else point.occlusion_confidence
        )
        dynamics_confidence = float(max(0.05, metrics.speed_stability_score))
        physics_confidence = max(
            0.0,
            min(
                1.0,
                speed_confidence
                * calibration_confidence
                * contact_confidence
                * tracking_confidence
                * occlusion_confidence
                * max(0.2, dynamics_confidence),
            ),
        )
        physics_valid = TrajectoryReconstructor._reconstructed_physics_valid(
            class_id=class_id,
            quality_label=initial_quality_label,
            speed_confidence=speed_confidence,
            speed_uncertainty_kmh=speed_uncertainty_kmh,
            speed_kmh=display_speed_kmh,
            physics_confidence=physics_confidence,
        )
        quality_label = (
            "variable"
            if physics_valid and initial_quality_label == "low_confidence"
            else initial_quality_label
        )
        rejection_reason = TrajectoryReconstructor._reconstructed_rejection_reason(
            class_id,
            display_speed_kmh,
            physics_valid,
            metrics.stability_label,
        )
        return {
            "report_index": float(point.report_index),
            "raw_speed_kmh": point.raw_speed_kmh,
            "speed_kmh": float(display_speed_kmh),
            "speed_uncertainty_kmh": speed_uncertainty_kmh,
            "speed_confidence": speed_confidence,
            "speed_confidence_interval_kmh": speed_interval,
            "position_rmse_m": point.position_rmse_m,
            **TrajectoryReconstructor._lineage_mapping(point),
            "ground_x_m": float(world_x),
            "ground_y_m": float(world_y),
            "velocity_x_mps": float(velocity[0]),
            "velocity_y_mps": float(velocity[1]),
            "heading_deg": float(heading) if heading is not None else None,
            "acceleration_mps2": acceleration,
            "physics_valid": physics_valid,
            "quality_label": quality_label,
            "rejection_reason": rejection_reason,
            "speed_stability_score": metrics.speed_stability_score,
            "speed_cv": metrics.speed_cv,
            "max_speed_jump_kmh": metrics.max_speed_jump_kmh,
            "speed_jump_p95_kmh": metrics.speed_jump_p95_kmh,
            "acceleration_p95_mps2": metrics.acceleration_p95_mps2,
            "jerk_p95_mps3": metrics.jerk_p95_mps3,
            "stability_label": metrics.stability_label,
            "reconstructed": point.reconstructed,
            "physics_confidence": float(physics_confidence),
            "calibration_confidence": float(calibration_confidence),
            "contact_confidence": float(contact_confidence),
            "tracking_confidence": float(tracking_confidence),
            "occlusion_confidence": float(occlusion_confidence),
            "dynamics_confidence": dynamics_confidence,
            "confidence_rejection_reason": (
                "dynamics_confidence"
                if (not physics_valid and rejection_reason is None and physics_confidence < 0.4)
                else None
            ),
            "speed_source": "fixed_lag_rts_backfill"
            if point.reconstructed or point.raw_speed_kmh is None
            else "fixed_lag_rts_refined",
            "speed_validity_score": TrajectoryReconstructor._speed_validity_score(
                speed_confidence,
                speed_uncertainty_kmh,
                display_speed_kmh,
                physics_confidence,
                physics_valid,
            ),
            "fixed_lag_backfilled": bool(point.reconstructed or point.raw_speed_kmh is None),
        }

    @staticmethod
    def _reconstructed_physics_valid(
        *,
        class_id: int,
        quality_label: str,
        speed_confidence: float,
        speed_uncertainty_kmh: float,
        speed_kmh: float,
        physics_confidence: float,
    ) -> bool:
        profile = MotionRouter().route_class(class_id)
        hard_max_speed = profile.hard_max_speed_kmh or profile.max_speed_kmh
        if not profile.should_estimate_speed:
            return False
        if speed_kmh < 0.0 or speed_kmh > hard_max_speed:
            return False
        if physics_confidence >= 0.2:
            return True
        if class_id != 0:
            return TrajectoryReconstructor._vehicle_reconstructed_physics_valid(
                quality_label=quality_label,
                speed_confidence=speed_confidence,
                speed_uncertainty_kmh=speed_uncertainty_kmh,
                speed_kmh=speed_kmh,
                max_speed_kmh=profile.max_speed_kmh,
            )
        if 0.0 <= speed_kmh <= 18.0:
            return bool(speed_confidence >= 0.18 and speed_uncertainty_kmh <= 24.0)
        relative_uncertainty = speed_uncertainty_kmh / max(abs(speed_kmh), 1.0)
        if quality_label == "stable":
            return bool(
                speed_confidence >= 0.35
                and 0.2 <= speed_kmh <= 18.0
                and (relative_uncertainty <= 0.75 or speed_uncertainty_kmh <= 1.6)
            )
        if quality_label == "low_confidence":
            return bool(
                speed_confidence >= 0.22
                and (relative_uncertainty <= 0.9 or speed_uncertainty_kmh <= 3.6)
                and speed_uncertainty_kmh <= 7.0
                and 0.2 <= speed_kmh <= 18.0
            )
        return False

    @staticmethod
    def _reconstructed_rejection_reason(
        class_id: int,
        speed_kmh: float,
        physics_valid: bool,
        stability_label: str,
    ) -> str | None:
        if physics_valid:
            return None
        profile = MotionRouter().route_class(class_id)
        hard_max_speed = profile.hard_max_speed_kmh or profile.max_speed_kmh
        if speed_kmh > hard_max_speed:
            return "class_speed_limit"
        if stability_label == "unstable_observation":
            return "unstable_observation"
        return None

    @staticmethod
    def _vehicle_reconstructed_physics_valid(
        *,
        quality_label: str,
        speed_confidence: float,
        speed_uncertainty_kmh: float,
        speed_kmh: float,
        max_speed_kmh: float,
    ) -> bool:
        relative_uncertainty = speed_uncertainty_kmh / max(abs(speed_kmh), 1.0)
        uncertainty_cap = max(10.0, max_speed_kmh * 0.35)
        if quality_label == "stable":
            return bool(
                speed_confidence >= 0.24
                and speed_uncertainty_kmh <= uncertainty_cap
                and (relative_uncertainty <= 0.65 or speed_uncertainty_kmh <= 8.0)
            )
        if quality_label == "low_confidence":
            return bool(
                speed_confidence >= 0.20
                and speed_uncertainty_kmh <= min(uncertainty_cap, 18.0)
                and (relative_uncertainty <= 0.85 or speed_uncertainty_kmh <= 10.0)
            )
        return False

    @staticmethod
    def _speed_validity_score(
        speed_confidence: float,
        speed_uncertainty_kmh: float,
        speed_kmh: float,
        physics_confidence: float,
        physics_valid: bool,
    ) -> float:
        uncertainty_penalty = min(
            0.75,
            speed_uncertainty_kmh / max(abs(speed_kmh), 12.0),
        )
        score = max(speed_confidence, physics_confidence) * (1.0 - uncertainty_penalty)
        if not physics_valid:
            score *= 0.35
        return float(max(0.0, min(1.0, score)))

    @staticmethod
    def _display_speed_kmh(class_id: int, speed_kmh: float) -> float:
        if class_id == 0:
            return float(max(0.0, min(18.0, speed_kmh)))
        return float(speed_kmh)

    @staticmethod
    def _short_pedestrian_bootstrap(points: list[TrajectoryPoint]) -> list[dict[str, Any]]:
        ordered = sorted(points, key=lambda point: point.timestamp_sec)
        left, right = ordered
        delta_t = max(float(right.timestamp_sec - left.timestamp_sec), 1e-3)
        velocity_x = float((right.world_x - left.world_x) / delta_t)
        velocity_y = float((right.world_y - left.world_y) / delta_t)
        speed_kmh = float(math.hypot(velocity_x, velocity_y) * 3.6)
        speed_kmh = max(0.0, min(18.0, speed_kmh))
        base_confidence = min(
            value
            for value in (
                0.72 if left.calibration_confidence is None else left.calibration_confidence,
                0.72 if right.calibration_confidence is None else right.calibration_confidence,
                0.55 if left.contact_confidence is None else left.contact_confidence,
                0.55 if right.contact_confidence is None else right.contact_confidence,
                0.85 if left.tracking_confidence is None else left.tracking_confidence,
                0.85 if right.tracking_confidence is None else right.tracking_confidence,
                0.9 if left.occlusion_confidence is None else left.occlusion_confidence,
                0.9 if right.occlusion_confidence is None else right.occlusion_confidence,
            )
        )
        speed_confidence = float(max(0.24, min(0.42, base_confidence * 0.68)))
        speed_uncertainty_kmh = float(max(1.5, speed_kmh * 0.55))
        physics_valid = bool(0.2 <= speed_kmh <= 18.0)
        result: list[dict[str, Any]] = []
        for point in points:
            result.append(
                {
                    "report_index": float(point.report_index),
                    "raw_speed_kmh": point.raw_speed_kmh,
                    **TrajectoryReconstructor._lineage_mapping(point),
                    "speed_kmh": speed_kmh,
                    "speed_uncertainty_kmh": speed_uncertainty_kmh,
                    "speed_confidence": speed_confidence,
                    "speed_confidence_interval_kmh": [
                        float(max(0.0, speed_kmh - speed_uncertainty_kmh)),
                        float(speed_kmh + speed_uncertainty_kmh),
                    ],
                    "velocity_x_mps": velocity_x,
                    "velocity_y_mps": velocity_y,
                    "acceleration_mps2": None,
                    "physics_valid": physics_valid,
                    "quality_label": "variable" if physics_valid else "low_confidence",
                    "rejection_reason": None if physics_valid else "insufficient_samples",
                    "speed_stability_score": speed_confidence,
                    "speed_cv": None,
                    "max_speed_jump_kmh": None,
                    "speed_jump_p95_kmh": None,
                    "acceleration_p95_mps2": None,
                    "jerk_p95_mps3": None,
                    "stability_label": "short_track_bootstrap",
                    "reconstructed": True,
                    "physics_confidence": speed_confidence,
                    "calibration_confidence": float(
                        base_confidence
                        if point.calibration_confidence is None
                        else point.calibration_confidence
                    ),
                    "contact_confidence": float(
                        base_confidence
                        if point.contact_confidence is None
                        else point.contact_confidence
                    ),
                    "tracking_confidence": float(
                        base_confidence
                        if point.tracking_confidence is None
                        else point.tracking_confidence
                    ),
                    "occlusion_confidence": float(
                        base_confidence
                        if point.occlusion_confidence is None
                        else point.occlusion_confidence
                    ),
                    "dynamics_confidence": speed_confidence,
                    "confidence_rejection_reason": None
                    if physics_valid
                    else "insufficient_samples",
                }
            )
        return result

    @staticmethod
    def _reconstructed_speed_confidence(
        point: TrajectoryPoint,
        metrics: SpeedStabilityMetrics,
        class_id: int,
        speed_kmh: float,
    ) -> float:
        base = point.speed_confidence if point.speed_confidence is not None else 0.72
        base = max(0.05, min(1.0, float(base)))
        stability = max(0.05, min(1.0, metrics.speed_stability_score))
        if class_id in MotionRouter.VEHICLE_CLASS_IDS and (
            metrics.stability_label != "unstable_observation"
            or TrajectoryReconstructor._vehicle_low_speed_crawl(
                speed_kmh=speed_kmh,
                metrics=metrics,
            )
        ):
            base = max(base, min(0.72, 0.30 + stability * 0.42))
        confidence = min(base, 0.35 + stability * 0.65)
        if metrics.stability_label == "unstable_observation":
            confidence *= 0.62
        if point.reconstructed:
            confidence *= 0.72
        return float(max(0.05, min(1.0, confidence)))

    @staticmethod
    def _reconstructed_uncertainty(
        point: TrajectoryPoint,
        speed_kmh: float,
        metrics: SpeedStabilityMetrics,
        class_id: int,
    ) -> float:
        cv_term = (metrics.speed_cv or 0.0) * max(abs(speed_kmh), 1.0)
        jump_term = (metrics.max_speed_jump_kmh or 0.0) * 0.25
        if point.speed_uncertainty_kmh is not None:
            base = float(point.speed_uncertainty_kmh)
        else:
            base = max(0.5, cv_term, jump_term)
        if class_id in MotionRouter.VEHICLE_CLASS_IDS and (
            metrics.stability_label != "unstable_observation"
            or TrajectoryReconstructor._vehicle_low_speed_crawl(
                speed_kmh=speed_kmh,
                metrics=metrics,
            )
        ):
            rts_posterior = max(2.0, cv_term, jump_term, abs(speed_kmh) * 0.08)
            base = min(base, rts_posterior)
        if metrics.stability_label == "unstable_observation" and not (
            class_id in MotionRouter.VEHICLE_CLASS_IDS
            and TrajectoryReconstructor._vehicle_low_speed_crawl(
                speed_kmh=speed_kmh,
                metrics=metrics,
            )
        ):
            base *= 1.45
        if point.reconstructed:
            base += 1.0
        return float(max(0.1, base))

    @staticmethod
    def _vehicle_low_speed_crawl(
        *,
        speed_kmh: float | None,
        metrics: SpeedStabilityMetrics,
    ) -> bool:
        speed_gate = speed_kmh is None or speed_kmh <= 12.0
        return bool(
            speed_gate
            and (metrics.max_speed_jump_kmh or 0.0) <= 3.0
            and (metrics.acceleration_p95_mps2 or 0.0) <= 2.5
        )

    @staticmethod
    def _empty_reconstruction(
        point: TrajectoryPoint,
        label: str,
    ) -> dict[str, Any]:
        return {
            "report_index": float(point.report_index),
            "raw_speed_kmh": point.raw_speed_kmh,
            **TrajectoryReconstructor._lineage_mapping(point),
            "speed_stability_score": 0.0,
            "speed_cv": None,
            "max_speed_jump_kmh": None,
            "speed_jump_p95_kmh": None,
            "acceleration_p95_mps2": None,
            "jerk_p95_mps3": None,
            "stability_label": label,
            "reconstructed": point.reconstructed,
        }

    @staticmethod
    def _initial_velocity(
        timestamps: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
    ) -> tuple[float, float]:
        duration = max(float(timestamps[-1] - timestamps[0]), 1e-3)
        return (float((xs[-1] - xs[0]) / duration), float((ys[-1] - ys[0]) / duration))

    @staticmethod
    def _transition_matrix(delta_t: float) -> np.ndarray:
        return np.array(
            [
                [1.0, 0.0, delta_t, 0.0],
                [0.0, 1.0, 0.0, delta_t],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _process_covariance(delta_t: float, q: float) -> np.ndarray:
        dt2 = delta_t**2
        dt3 = delta_t**3
        dt4 = delta_t**4
        return (
            np.array(
                [
                    [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
                    [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
                    [dt3 / 2.0, 0.0, dt2, 0.0],
                    [0.0, dt3 / 2.0, 0.0, dt2],
                ],
                dtype=np.float64,
            )
            * q
        )
