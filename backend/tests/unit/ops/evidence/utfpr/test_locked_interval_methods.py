from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from domain.speed.evidence import SpeedExperimentProfile, SpeedGroundTruthEvent
from domain.speed.interval_calibration import IntervalCalibration
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.utfpr.evaluation_queue import (
    FrozenAssociationWindow,
    StructureEvaluationQueue,
)
from ops.evidence.utfpr.interval_validation.reporting import IntervalPrediction
from ops.evidence.utfpr.metric_development.runner import DevelopmentPrediction
from ops.evidence.utfpr.metric_replay import MetricReplayResult


@dataclass
class _Inputs:
    primary_lane_affines: Mapping[str, tuple[float, float]]
    baseline_lane_affines: Mapping[str, tuple[float, float]]
    baseline_point_calibration_hash: str
    interval_calibration: IntervalCalibration
    interval_calibration_sha256: str
    interval_calibration_input_hash: str


@dataclass
class _Prepared:
    set_id: str
    clip: str
    camera_id: str
    truth_events: Iterable[SpeedGroundTruthEvent]
    metric_observations: Iterable[MetricObservationV2]
    evaluation_queue: StructureEvaluationQueue


def _window() -> FrozenAssociationWindow:
    return FrozenAssociationWindow(
        dataset_id="utfpr",
        clip="clip",
        camera_id="camera",
        measurement_id="m1",
        frame_start=0,
        frame_end=20,
        tracker_id=7,
        component_id=7,
    )


def _queue() -> StructureEvaluationQueue:
    window = _window()
    return StructureEvaluationQueue(
        eligible_truth_count=1,
        frozen_associated_count=1,
        eligible_windows=(window,),
        exclusions=(),
        measurement_ids_hash="unused",
    )


def _observation() -> MetricObservationV2:
    return MetricObservationV2(
        schema_version=2,
        frame_index=0,
        timestamp_s=0.0,
        tracker_id=7,
        component_id=7,
        class_id=2,
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        detection_confidence=0.9,
        ground_contact_point_px=(5.0, 10.0),
        ground_contact_source="bbox_bottom_center",
        ground_contact_sigma_px=(1.0, 1.0),
        world_point_m=(0.0, 0.0),
        world_covariance_m2=((1.0, 0.0), (0.0, 1.0)),
        lane_id="1",
        auxiliary_velocity_mps=None,
        auxiliary_velocity_covariance_m2ps2=None,
        auxiliary_velocity_confidence=None,
    )


def _inputs() -> _Inputs:
    return _Inputs(
        primary_lane_affines={"1": (2.0, 10.0)},
        baseline_lane_affines={"1": (3.0, 20.0)},
        baseline_point_calibration_hash="b" * 64,
        interval_calibration=IntervalCalibration(p50_radius=1.0, p90_radius=2.0),
        interval_calibration_sha256="c" * 64,
        interval_calibration_input_hash="d" * 64,
    )


def _prepared(truth_events: Iterable[SpeedGroundTruthEvent] = ()) -> _Prepared:
    return _Prepared(
        set_id="Set03",
        clip="clip",
        camera_id="camera",
        truth_events=truth_events,
        metric_observations=(_observation(),),
        evaluation_queue=_queue(),
    )


def _interval_prediction(*, status: str = "success") -> IntervalPrediction:
    window = _window()
    return IntervalPrediction(
        candidate_id="interval_ols",
        dataset_id=window.dataset_id,
        clip=window.clip,
        camera_id=window.camera_id,
        measurement_id=window.measurement_id,
        frame_start=window.frame_start,
        frame_end=window.frame_end,
        tracker_id=window.tracker_id,
        component_id=window.component_id,
        status=status,
        reason=None if status == "success" else "interval_failed",
        lane_id="1" if status == "success" else None,
        raw_speed_kmh=5.0 if status == "success" else None,
        predicted_speed_kmh=20.0 if status == "success" else None,
        raw_speed_uncertainty_kmh=1.0 if status == "success" else None,
        speed_uncertainty_kmh=2.0 if status == "success" else None,
        sample_count=8 if status == "success" else 0,
    )


def _baseline_prediction(*, status: str = "success") -> DevelopmentPrediction:
    window = _window()
    return DevelopmentPrediction(
        candidate_id="baseline_regression",
        dataset_id=window.dataset_id,
        clip=window.clip,
        camera_id=window.camera_id,
        measurement_id=window.measurement_id,
        frame_start=window.frame_start,
        frame_end=window.frame_end,
        tracker_id=window.tracker_id,
        status=status,
        reason=None if status == "success" else "baseline_failed",
        lane_id="1" if status == "success" else None,
        raw_speed_kmh=7.0 if status == "success" else None,
        calibrated_speed_kmh=41.0 if status == "success" else None,
        point_calibration_hash="b" * 64,
        sample_count=8 if status == "success" else 0,
    )


def test_methods_use_fixed_profiles_and_mutually_exclusive_provenance(monkeypatch: Any) -> None:
    import ops.evidence.utfpr.locked_test.methods as methods

    calls: list[tuple[str, Any]] = []

    def predict(
        queue: Any, observations: Any, *, lane_affines: Any
    ) -> tuple[IntervalPrediction, ...]:
        calls.append(("primary_predict", (queue, observations, lane_affines)))
        return (_interval_prediction(),)

    def replay(
        observations: Any,
        *,
        profile: Any,
        lane_affines: Any,
        point_calibration_hash: str,
        clip: str,
        camera_id: str,
        tuning: Any,
    ) -> MetricReplayResult:
        calls.append(
            (
                "baseline_replay",
                (
                    observations,
                    profile,
                    lane_affines,
                    point_calibration_hash,
                    clip,
                    camera_id,
                    tuning,
                ),
            )
        )
        return MetricReplayResult(events=[], reports=[], rejected_trackers={})

    def aggregate(
        queue: Any,
        observations: Any,
        reports: Any,
        *,
        candidate: Any,
        lane_affines: Any,
        point_calibration_hash: str,
    ) -> tuple[DevelopmentPrediction, ...]:
        calls.append(
            (
                "baseline_aggregate",
                (queue, observations, reports, candidate, lane_affines, point_calibration_hash),
            )
        )
        return (_baseline_prediction(),)

    def evaluate(truth: Any, queue: Any, observations: Any, predictions: Any, **kwargs: Any) -> Any:
        calls.append(("evaluate", (truth, queue, observations, predictions, kwargs)))
        return SimpleNamespace(
            method=kwargs["method"], predictions=tuple(predictions), kwargs=kwargs
        )

    monkeypatch.setattr(methods, "predict_interval_ols", predict)
    monkeypatch.setattr(methods, "replay_metric_observations_v2", replay)
    monkeypatch.setattr(methods, "aggregate_profile_predictions", aggregate)
    monkeypatch.setattr(methods, "evaluate_locked_method", evaluate)

    inputs = _inputs()
    prepared = _prepared()
    result = methods.evaluate_locked_methods(inputs, prepared, run_id="run")

    assert tuple(result) == ("interval_ols", "baseline_regression")
    assert [call[0] for call in calls] == [
        "primary_predict",
        "baseline_replay",
        "baseline_aggregate",
        "evaluate",
        "evaluate",
    ]
    primary_kwargs = calls[3][1][4]
    baseline_kwargs = calls[4][1][4]
    assert primary_kwargs["method"] == "interval_ols"
    assert primary_kwargs["point_calibration_hash"] is None
    assert primary_kwargs["interval_calibration_profile"] == "interval_ols"
    assert primary_kwargs["interval_calibration_sha256"] == "c" * 64
    assert primary_kwargs["interval_calibration_input_hash"] == "d" * 64
    assert baseline_kwargs["method"] == "baseline_regression"
    assert baseline_kwargs["point_calibration_hash"] == "b" * 64
    assert all(
        baseline_kwargs[field] is None
        for field in (
            "interval_calibration",
            "interval_calibration_profile",
            "interval_calibration_sha256",
            "interval_calibration_input_hash",
        )
    )


def test_methods_keep_rejected_and_failed_rows_and_do_not_read_truth_until_after_predictions(
    monkeypatch: Any,
) -> None:
    import ops.evidence.utfpr.locked_test.methods as methods

    order: list[str] = []

    class TruthEvents:
        def __iter__(self) -> Iterator[SpeedGroundTruthEvent]:
            order.append("truth_iterated")
            return iter(())

    def predict(*args: Any, **kwargs: Any) -> tuple[IntervalPrediction, ...]:
        order.append("primary_predict")
        return (_interval_prediction(status="failed"),)

    def replay(*args: Any, **kwargs: Any) -> MetricReplayResult:
        order.append("baseline_replay")
        return MetricReplayResult(events=[], reports=[], rejected_trackers={})

    def aggregate(*args: Any, **kwargs: Any) -> tuple[DevelopmentPrediction, ...]:
        order.append("baseline_aggregate")
        return (_baseline_prediction(status="rejected"),)

    def evaluate(truth: Any, queue: Any, observations: Any, predictions: Any, **kwargs: Any) -> Any:
        order.append("evaluate")
        assert order.index("truth_iterated") > order.index("baseline_aggregate")
        return SimpleNamespace(method=kwargs["method"], predictions=tuple(predictions))

    monkeypatch.setattr(methods, "predict_interval_ols", predict)
    monkeypatch.setattr(methods, "replay_metric_observations_v2", replay)
    monkeypatch.setattr(methods, "aggregate_profile_predictions", aggregate)
    monkeypatch.setattr(methods, "evaluate_locked_method", evaluate)

    result = methods.evaluate_locked_methods(_inputs(), _prepared(TruthEvents()), run_id="run")

    assert order == [
        "primary_predict",
        "baseline_replay",
        "baseline_aggregate",
        "truth_iterated",
        "evaluate",
        "evaluate",
    ]
    assert result["interval_ols"].predictions[0].status == "failed"
    assert result["baseline_regression"].predictions[0].status == "rejected"


def test_methods_pass_same_observation_object_and_frozen_baseline_tuning(monkeypatch: Any) -> None:
    import ops.evidence.utfpr.locked_test.methods as methods

    prepared = _prepared()
    observed: dict[str, Any] = {}

    def predict(
        queue: Any, observations: Any, *, lane_affines: Any
    ) -> tuple[IntervalPrediction, ...]:
        observed["primary"] = (queue, observations, lane_affines)
        return (_interval_prediction(),)

    def replay(observations: Any, **kwargs: Any) -> MetricReplayResult:
        observed["replay"] = (observations, kwargs)
        return MetricReplayResult(events=[], reports=[], rejected_trackers={})

    def aggregate(
        queue: Any, observations: Any, reports: Any, **kwargs: Any
    ) -> tuple[DevelopmentPrediction, ...]:
        observed["aggregate"] = (queue, observations, reports, kwargs)
        return (_baseline_prediction(),)

    def evaluate(*args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(method=kwargs["method"], predictions=tuple(args[3]))

    monkeypatch.setattr(methods, "predict_interval_ols", predict)
    monkeypatch.setattr(methods, "replay_metric_observations_v2", replay)
    monkeypatch.setattr(methods, "aggregate_profile_predictions", aggregate)
    monkeypatch.setattr(methods, "evaluate_locked_method", evaluate)

    methods.evaluate_locked_methods(_inputs(), prepared, run_id="run")

    assert observed["primary"][0] is prepared.evaluation_queue
    assert observed["primary"][1] is observed["replay"][0]
    assert observed["aggregate"][1] is observed["replay"][0]
    profile = observed["replay"][1]["profile"]
    tuning = observed["replay"][1]["tuning"]
    assert profile == SpeedExperimentProfile.named("baseline_regression")
    assert tuning.q_low == 0.05
    assert tuning.velocity_initialization == "zero"
    assert tuning.full_gap_fill_source_frames == 0
    assert observed["aggregate"][3]["candidate"].candidate_id == "baseline_regression"
