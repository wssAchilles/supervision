from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from domain.motion.router import MotionRouter
from domain.speed.interval_estimation import MetricObservationV2
from domain.speed.kalman import (
    LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M,
    MetricGroundSpeedFilter,
    floor_measurement_covariance,
    kalman_config_for_motion_profile,
)

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.metric_observation_cache.io import (
    load_metric_observation_cache,
)

_SCHEMA_VERSION = 1
_MODEL_ID = "utfpr_h4_root_cause_audit_v1"
_CANDIDATE_ID = "kalman_filtered_velocity_q0.20_zero"
_Q_LOW = 0.20
_VELOCITY_INITIALIZATION = "zero"
_H2_MULTIPLIER = 1.0
_H3_MULTIPLIER = 4.0
_NIS_THRESHOLD = 9.21
_CURVATURE_HALF_WINDOW_SOURCE_FRAMES = 5
_MATURE_THRESHOLD_SOURCE_FRAMES = 4
_EXPECTED_EVENT_COUNT = 72
_EXPECTED_SAMPLE_COUNT = 2161
_METRIC_CACHE_HASH = "052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a"

_INPUT_FILES = {
    "h2_config_sha256": (
        "data/tests/utfpr_set01_kalman_covariance_floor_v1.yaml",
        "6a44a1418c45dc6a4bf53670f6eb67e5ad2eaa1af6b6122e028125968cba5e05",
    ),
    "h3_config_sha256": (
        "data/tests/utfpr_set01_kalman_directional_process_noise_v2.yaml",
        "f971b3a786b228f134a6108168df7cd877550aa6d923d2eb2a8fa9bec15b7cc0",
    ),
    "metric_cache_manifest_sha256": (
        "data/cache/evidence/utfpr/Set01/metric_observation_v2_v1/metric_cache_manifest.json",
        "2e0ddbb8a88b0effb113db3ca283fcadba005a379b6d970a2467b3fe1072e439",
    ),
    "metric_observations_sha256": (
        "data/cache/evidence/utfpr/Set01/metric_observation_v2_v1/metric_observations.jsonl",
        "fcbd8005cef95359c2698fd19d890600f06dc7262e90457a6f12ef46b37c163a",
    ),
    "h2_predictions_sha256": (
        "data/outputs/evidence/utfpr/set01_kalman_covariance_floor_v1/predictions.jsonl",
        "6be936a0b45a2c6c07b8aac30d25c4e56fd73b08c23c13007f539071e0a8b9c8",
    ),
    "h2_nis_sha256": (
        "data/outputs/evidence/utfpr/set01_kalman_covariance_floor_v1/nis_pre_gate.json",
        "96ad2823013ce799773e1e7d8a94d61344f7fe4f370875366eb8920f264a8343",
    ),
    "h3_predictions_sha256": (
        "data/outputs/evidence/utfpr/set01_kalman_directional_process_noise_v2/predictions.jsonl",
        "0a4b0b262c9504dc861841ff38883ff61cab2c9322eb4be89bb052a188a3947e",
    ),
    "h3_nis_sha256": (
        "data/outputs/evidence/utfpr/set01_kalman_directional_process_noise_v2/nis_pre_gate.json",
        "21eebefaab2e11867170e1c064ab5f4f852ffcf0258fa0f18fb8e91edc1e3e92",
    ),
}
_INPUT_HASH_KEYS = frozenset({*_INPUT_FILES, "metric_cache_hash"})
_FORBIDDEN_SETS = ("set02", "set03", "set04", "set05")


def require_set01_input_path(path: Path) -> None:
    value = str(path).casefold()
    if any(set_id in value for set_id in _FORBIDDEN_SETS) or "set01" not in value:
        raise ValueError("only Set01 inputs are allowed")


def audit_bytes(payload: Mapping[str, object]) -> bytes:
    return (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def verify_frozen_nis_parity(
    replayed: Mapping[str, object],
    frozen: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    if set(replayed) != {"h2", "h3"} or set(frozen) != {"h2", "h3"}:
        raise ValueError("NIS parity requires exactly H2 and H3 summaries")
    comparisons: dict[str, object] = {}
    for key, label in (("h2", "H2"), ("h3", "H3")):
        replayed_value = replayed[key]
        if not isinstance(replayed_value, Mapping):
            raise ValueError(f"replayed {label} scale=1 NIS summary is invalid")
        replayed_summary = _validated_nis_summary(replayed_value, f"replayed {label}")
        frozen_summary = _validated_nis_summary(frozen[key], f"frozen {label}")
        if not _nis_summaries_match(replayed_summary, frozen_summary):
            raise ValueError(f"frozen {label} scale=1 NIS summary differs from replay")
        comparisons[key] = {
            "match": True,
            "replayed": replayed_summary,
            "frozen": frozen_summary,
        }
    return {
        "all_match": True,
        "relative_tolerance": 1e-12,
        "absolute_tolerance": 1e-12,
        "comparisons": comparisons,
    }


def build_h4_root_cause_audit(
    observation_rows: Iterable[Mapping[str, object]],
    h2_prediction_rows: Iterable[Mapping[str, object]],
    h3_prediction_rows: Iterable[Mapping[str, object]],
    *,
    input_hashes: Mapping[str, str],
    expected_event_count: int,
    expected_sample_count: int,
    frozen_nis_summaries: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    hashes = _validated_input_hashes(input_hashes)
    observations = _validated_observations(observation_rows)
    h2_predictions = _primary_predictions(h2_prediction_rows)
    h3_predictions = _primary_predictions(h3_prediction_rows)
    windows = _validated_windows(h2_predictions, h3_predictions, expected_event_count)
    results = _analyze(observations, h2_predictions, h3_predictions, windows)
    if results["fixed_sample_count"] != expected_sample_count:
        raise ValueError("fixed NIS sample count differs from protocol")
    if frozen_nis_summaries is not None:
        replayed = results.get("replayed_nis_scale1")
        if not isinstance(replayed, Mapping):
            raise RuntimeError("replayed NIS summaries are missing")
        results["frozen_nis_parity"] = verify_frozen_nis_parity(
            replayed,
            frozen_nis_summaries,
        )

    schema_hash = canonical_hash(
        {
            "schema_version": _SCHEMA_VERSION,
            "required_fields": [
                "schema_hash",
                "model_hash",
                "input_hash",
                "input_hashes",
                "results",
                "result_hash",
            ],
        }
    )
    model = {
        "candidate_id": _CANDIDATE_ID,
        "q_low": _Q_LOW,
        "velocity_initialization": _VELOCITY_INITIALIZATION,
        "h2_parallel_process_noise_multiplier": _H2_MULTIPLIER,
        "h3_parallel_process_noise_multiplier": _H3_MULTIPLIER,
        "nis_threshold": _NIS_THRESHOLD,
        "curvature_half_window_source_frames": _CURVATURE_HALF_WINDOW_SOURCE_FRAMES,
        "mature_threshold_source_frames": _MATURE_THRESHOLD_SOURCE_FRAMES,
        "measurement_covariance_floor_variance_m2": (LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M**2),
        "ground_truth_fields_allowed": False,
    }
    body: dict[str, object] = {
        "schema_version": _SCHEMA_VERSION,
        "schema_hash": schema_hash,
        "model_id": _MODEL_ID,
        "model_hash": canonical_hash(model),
        "model": model,
        "input_hash": canonical_hash(hashes),
        "input_hashes": hashes,
        "results": results,
    }
    return {**body, "result_hash": canonical_hash(body)}


def run_repository_audit(repo_root: Path, output_path: Path) -> dict[str, object]:
    paths: dict[str, Path] = {}
    input_hashes: dict[str, str] = {"metric_cache_hash": _METRIC_CACHE_HASH}
    for label, (relative_path, expected_sha256) in _INPUT_FILES.items():
        relative = Path(relative_path)
        require_set01_input_path(relative)
        path = repo_root / relative
        require_set01_input_path(path)
        _require_file_sha256(path, expected_sha256)
        paths[label] = path
        input_hashes[label] = expected_sha256

    cache_dir = paths["metric_cache_manifest_sha256"].parent
    artifact = load_metric_observation_cache(
        cache_dir,
        expected_metric_cache_hash=_METRIC_CACHE_HASH,
    )
    frozen_nis_summaries = {
        "h2": _frozen_scale1_summary(
            _load_json_object(paths["h2_nis_sha256"]),
            "H2",
        ),
        "h3": _frozen_scale1_summary(
            _load_json_object(paths["h3_nis_sha256"]),
            "H3",
        ),
    }
    payload = build_h4_root_cause_audit(
        (row.to_mapping() for row in artifact.observations),
        _load_jsonl(paths["h2_predictions_sha256"]),
        _load_jsonl(paths["h3_predictions_sha256"]),
        input_hashes=input_hashes,
        expected_event_count=_EXPECTED_EVENT_COUNT,
        expected_sample_count=_EXPECTED_SAMPLE_COUNT,
        frozen_nis_summaries=frozen_nis_summaries,
    )
    output_folded = str(output_path).casefold()
    if any(set_id in output_folded for set_id in _FORBIDDEN_SETS):
        raise ValueError("audit output path references a forbidden set")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(audit_bytes(payload))
    return payload


def _analyze(
    observations: Sequence[MetricObservationV2],
    h2_predictions: Mapping[str, Mapping[str, object]],
    h3_predictions: Mapping[str, Mapping[str, object]],
    windows: Mapping[int, tuple[int, int, str]],
) -> dict[str, object]:
    selected = sorted(
        (row for row in observations if row.tracker_id in windows),
        key=lambda row: (row.tracker_id, row.frame_index, row.timestamp_s),
    )
    by_tracker: dict[int, list[MetricObservationV2]] = defaultdict(list)
    for row in selected:
        by_tracker[row.tracker_id].append(row)
    if set(by_tracker) != set(windows):
        raise ValueError("prediction windows and observation trackers differ")

    records: list[dict[str, object]] = []
    h2_tail: set[tuple[int, int]] = set()
    h3_tail: set[tuple[int, int]] = set()
    router = MotionRouter()
    for tracker_id in sorted(by_tracker):
        rows = by_tracker[tracker_id]
        profile = router.route_class(rows[0].class_id)
        h2_filter = MetricGroundSpeedFilter(
            kalman_config_for_motion_profile(
                profile.process_noise,
                low_process_noise=_Q_LOW,
                velocity_initialization=_VELOCITY_INITIALIZATION,
                parallel_process_noise_multiplier=_H2_MULTIPLIER,
            )
        )
        h3_filter = MetricGroundSpeedFilter(
            kalman_config_for_motion_profile(
                profile.process_noise,
                low_process_noise=_Q_LOW,
                velocity_initialization=_VELOCITY_INITIALIZATION,
                parallel_process_noise_multiplier=_H3_MULTIPLIER,
            )
        )
        frame_start, frame_end, measurement_id = windows[tracker_id]
        for index, row in enumerate(rows):
            covariance = floor_measurement_covariance(
                row.world_covariance_m2,
                LEGACY_KALMAN_DEFAULT_POSITION_RMSE_M**2,
            )
            noise = covariance.tolist()
            if index == 0:
                h2_filter.update(row.world_point_m, row.timestamp_s, measurement_noise=noise)
                h3_filter.update(row.world_point_m, row.timestamp_s, measurement_noise=noise)
                continue

            h2_state = h2_filter.state
            if h2_state is None:
                raise RuntimeError("H2 filter has no state")
            h2_prediction = h2_filter.predict_measurement(
                row.world_point_m,
                row.timestamp_s,
                measurement_noise=noise,
            )
            h3_prediction = h3_filter.predict_measurement(
                row.world_point_m,
                row.timestamp_s,
                measurement_noise=noise,
            )
            if frame_start <= row.frame_index <= frame_end:
                direction = _motion_direction(h2_state.velocity_mps, rows[index - 1], row)
                perpendicular = np.asarray([-direction[1], direction[0]], dtype=np.float64)
                innovation = np.asarray(h2_prediction.innovation, dtype=np.float64).reshape(2)
                h2_s = np.asarray(h2_prediction.innovation_covariance, dtype=np.float64)
                h3_s = np.asarray(h3_prediction.innovation_covariance, dtype=np.float64)
                key = (tracker_id, row.frame_index)
                if h2_prediction.mahalanobis_d2 > _NIS_THRESHOLD:
                    h2_tail.add(key)
                if h3_prediction.mahalanobis_d2 > _NIS_THRESHOLD:
                    h3_tail.add(key)
                acceleration = _curvature_proxy(rows, index, direction)
                records.append(
                    {
                        "measurement_id": measurement_id,
                        "tracker_id": tracker_id,
                        "frame_index": row.frame_index,
                        "source_gap": row.frame_index - rows[index - 1].frame_index,
                        "h2_nis": float(h2_prediction.mahalanobis_d2),
                        "h3_nis": float(h3_prediction.mahalanobis_d2),
                        "innovation_y": float(innovation[1]),
                        "parallel_innovation": float(innovation @ direction),
                        "perpendicular_innovation": float(innovation @ perpendicular),
                        "parallel_s_h2": float(direction @ h2_s @ direction),
                        "parallel_s_h3": float(direction @ h3_s @ direction),
                        "parallel_r": float(direction @ covariance @ direction),
                        "curvature_proxy_mps2": acceleration,
                    }
                )
            h2_filter.update(row.world_point_m, row.timestamp_s, measurement_noise=noise)
            h3_filter.update(row.world_point_m, row.timestamp_s, measurement_noise=noise)

    tails = [row for row in records if _record_float(row, "h2_nis") > _NIS_THRESHOLD]
    all_curvature = [
        abs(_record_float(row, "curvature_proxy_mps2"))
        for row in records
        if row["curvature_proxy_mps2"] is not None
    ]
    tail_curvature = [
        abs(_record_float(row, "curvature_proxy_mps2"))
        for row in tails
        if row["curvature_proxy_mps2"] is not None
    ]
    curvature_p75 = _percentile(all_curvature, 0.75)
    signs = [
        _record_float(row, "parallel_innovation") * _record_float(row, "curvature_proxy_mps2")
        for row in tails
        if row["curvature_proxy_mps2"] is not None
    ]

    event_rows = _event_dynamics(
        by_tracker,
        windows,
        h2_predictions,
        h3_predictions,
        records,
    )
    replayed_nis = {
        "h2": _nis_summary([_record_float(row, "h2_nis") for row in records]),
        "h3": _nis_summary([_record_float(row, "h3_nis") for row in records]),
    }
    return {
        "fixed_event_count": len(windows),
        "fixed_sample_count": len(records),
        "replayed_nis_scale1": replayed_nis,
        "tail_identity": {
            "h2_count": len(h2_tail),
            "h3_count": len(h3_tail),
            "intersection_count": len(h2_tail & h3_tail),
            "h2_only_count": len(h2_tail - h3_tail),
            "h3_only_count": len(h3_tail - h2_tail),
            "same_set": h2_tail == h3_tail,
        },
        "tail_dynamics": {
            "distinct_tracker_count": len({_record_int(row, "tracker_id") for row in tails}),
            "clustered_after_previous_frame_count": sum(
                (
                    _record_int(row, "tracker_id"),
                    _record_int(row, "frame_index") - 1,
                )
                in h2_tail
                for row in tails
            ),
            "source_gap_one_count": sum(_record_int(row, "source_gap") == 1 for row in tails),
            "world_y_negative_count": sum(
                _record_float(row, "innovation_y") < 0.0 for row in tails
            ),
            "world_y_positive_count": sum(
                _record_float(row, "innovation_y") > 0.0 for row in tails
            ),
            "parallel_dominant_count": sum(
                abs(_record_float(row, "parallel_innovation"))
                > abs(_record_float(row, "perpendicular_innovation"))
                for row in tails
            ),
            "parallel_positive_count": sum(
                _record_float(row, "parallel_innovation") > 0.0 for row in tails
            ),
            "h3_minus_h2_nis": _summary(
                [_record_float(row, "h3_nis") - _record_float(row, "h2_nis") for row in tails]
            ),
            "h3_to_h2_parallel_s_ratio": _summary(
                [
                    _record_float(row, "parallel_s_h3") / _record_float(row, "parallel_s_h2")
                    for row in tails
                ]
            ),
            "measurement_r_to_s_ratio_tail": _summary(
                [
                    _record_float(row, "parallel_r") / _record_float(row, "parallel_s_h2")
                    for row in tails
                ]
            ),
            "measurement_r_to_s_ratio_all": _summary(
                [
                    _record_float(row, "parallel_r") / _record_float(row, "parallel_s_h2")
                    for row in records
                ]
            ),
            "absolute_curvature_proxy_all": _summary(all_curvature),
            "absolute_curvature_proxy_tail": _summary(tail_curvature),
            "tail_curvature_above_all_p75_count": (
                None
                if curvature_p75 is None
                else sum(value > curvature_p75 for value in tail_curvature)
            ),
            "innovation_curvature_sign_aligned_count": sum(value > 0.0 for value in signs),
            "innovation_curvature_sign_opposed_count": sum(value < 0.0 for value in signs),
        },
        "event_dynamics": {
            "mature": _event_group(event_rows, True),
            "non_mature": _event_group(event_rows, False),
        },
    }


def _event_dynamics(
    by_tracker: Mapping[int, Sequence[MetricObservationV2]],
    windows: Mapping[int, tuple[int, int, str]],
    h2_predictions: Mapping[str, Mapping[str, object]],
    h3_predictions: Mapping[str, Mapping[str, object]],
    records: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for tracker_id in sorted(windows):
        frame_start, _, measurement_id = windows[tracker_id]
        first_frame = by_tracker[tracker_id][0].frame_index
        event_records = [row for row in records if row["measurement_id"] == measurement_id]
        h2_speed = _finite_float(h2_predictions[measurement_id].get("calibrated_speed_kmh"))
        h3_speed = _finite_float(h3_predictions[measurement_id].get("calibrated_speed_kmh"))
        result.append(
            {
                "mature": frame_start - first_frame > _MATURE_THRESHOLD_SOURCE_FRAMES,
                "speed_delta_kmh": h3_speed - h2_speed,
                "h2_tail_count": sum(
                    _record_float(row, "h2_nis") > _NIS_THRESHOLD for row in event_records
                ),
                "h3_tail_count": sum(
                    _record_float(row, "h3_nis") > _NIS_THRESHOLD for row in event_records
                ),
            }
        )
    return result


def _event_group(rows: Sequence[Mapping[str, object]], mature: bool) -> dict[str, object]:
    selected = [row for row in rows if row["mature"] is mature]
    deltas = [_record_float(row, "speed_delta_kmh") for row in selected]
    return {
        "event_count": len(selected),
        "events_with_h2_tail_count": sum(_record_int(row, "h2_tail_count") > 0 for row in selected),
        "h2_tail_observation_count": sum(_record_int(row, "h2_tail_count") for row in selected),
        "h3_tail_observation_count": sum(_record_int(row, "h3_tail_count") for row in selected),
        "signed_speed_delta_kmh": _summary(deltas),
        "absolute_speed_delta_kmh": _summary([abs(value) for value in deltas]),
    }


def _curvature_proxy(
    rows: Sequence[MetricObservationV2],
    index: int,
    direction: np.ndarray[Any, np.dtype[np.float64]],
) -> float | None:
    k = _CURVATURE_HALF_WINDOW_SOURCE_FRAMES
    if index < k or index + k >= len(rows):
        return None
    left = rows[index - k]
    center = rows[index]
    right = rows[index + k]
    dt_before = center.timestamp_s - left.timestamp_s
    dt_after = right.timestamp_s - center.timestamp_s
    if dt_before <= 0.0 or dt_after <= 0.0:
        return None
    velocity_before = (
        np.asarray(center.world_point_m, dtype=np.float64)
        - np.asarray(left.world_point_m, dtype=np.float64)
    ) / dt_before
    velocity_after = (
        np.asarray(right.world_point_m, dtype=np.float64)
        - np.asarray(center.world_point_m, dtype=np.float64)
    ) / dt_after
    return float((velocity_after - velocity_before) @ direction / (0.5 * (dt_before + dt_after)))


def _motion_direction(
    velocity_mps: tuple[float, float],
    previous: MetricObservationV2,
    current: MetricObservationV2,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    direction = np.asarray(velocity_mps, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        direction = np.asarray(current.world_point_m) - np.asarray(previous.world_point_m)
        norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        return np.asarray([0.0, 1.0], dtype=np.float64)
    return (direction / norm).astype(np.float64)


def _validated_observations(
    rows: Iterable[Mapping[str, object]],
) -> tuple[MetricObservationV2, ...]:
    observations: list[MetricObservationV2] = []
    for row in rows:
        _reject_ground_truth_fields(row)
        observations.append(MetricObservationV2.from_mapping(row))
    return tuple(observations)


def _primary_predictions(
    rows: Iterable[Mapping[str, object]],
) -> dict[str, Mapping[str, object]]:
    selected: dict[str, Mapping[str, object]] = {}
    for row in rows:
        _reject_ground_truth_fields(row)
        if row.get("candidate_id") != _CANDIDATE_ID:
            continue
        measurement_id = row.get("measurement_id")
        if not isinstance(measurement_id, str) or not measurement_id.startswith("Set01:"):
            raise ValueError("primary prediction measurement_id must belong to Set01")
        if measurement_id in selected:
            raise ValueError("primary prediction measurement IDs must be unique")
        if row.get("status", "success") != "success":
            raise ValueError("primary prediction must be successful")
        selected[measurement_id] = dict(row)
    return selected


def _validated_windows(
    h2: Mapping[str, Mapping[str, object]],
    h3: Mapping[str, Mapping[str, object]],
    expected_event_count: int,
) -> dict[int, tuple[int, int, str]]:
    if set(h2) != set(h3) or len(h2) != expected_event_count:
        raise ValueError("H2 and H3 primary prediction cohorts differ")
    windows: dict[int, tuple[int, int, str]] = {}
    for measurement_id in sorted(h3):
        h2_row = h2[measurement_id]
        h3_row = h3[measurement_id]
        tracker_id = _non_negative_int(h3_row.get("tracker_id"))
        frame_start = _non_negative_int(h3_row.get("frame_start"))
        frame_end = _non_negative_int(h3_row.get("frame_end"))
        if frame_end < frame_start:
            raise ValueError("prediction frame window is reversed")
        identity = (tracker_id, frame_start, frame_end)
        if identity != (
            _non_negative_int(h2_row.get("tracker_id")),
            _non_negative_int(h2_row.get("frame_start")),
            _non_negative_int(h2_row.get("frame_end")),
        ):
            raise ValueError("H2 and H3 prediction windows differ")
        if tracker_id in windows:
            raise ValueError("audit requires one fixed window per tracker")
        windows[tracker_id] = (frame_start, frame_end, measurement_id)
    return windows


def _validated_input_hashes(input_hashes: Mapping[str, str]) -> dict[str, str]:
    if set(input_hashes) != _INPUT_HASH_KEYS:
        raise ValueError("audit input hash fields differ from contract")
    result: dict[str, str] = {}
    for key in sorted(input_hashes):
        value = input_hashes[key]
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"{key} must be a lowercase SHA256")
        result[key] = value
    return result


def _reject_ground_truth_fields(value: object) -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if isinstance(key, str) and key.casefold().startswith(("gt_", "truth_")):
                raise ValueError("ground-truth fields are forbidden")
            _reject_ground_truth_fields(nested)
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        for nested in value:
            _reject_ground_truth_fields(nested)


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
            raise ValueError("prediction JSONL rows must be string-keyed objects")
        rows.append(value)
    return rows


def _load_json_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("NIS artifact must be a string-keyed object")
    return value


def _frozen_scale1_summary(payload: Mapping[str, object], label: str) -> dict[str, object]:
    candidate = payload.get(_CANDIDATE_ID)
    if not isinstance(candidate, Mapping):
        raise ValueError(f"{label} NIS artifact is missing the primary candidate")
    scales = candidate.get("scales")
    if not isinstance(scales, Mapping):
        raise ValueError(f"{label} NIS artifact is missing scales")
    scale_one = scales.get("1")
    if not isinstance(scale_one, Mapping):
        raise ValueError(f"{label} NIS artifact is missing scale=1")
    return _validated_nis_summary(scale_one, f"frozen {label}")


def _require_file_sha256(path: Path, expected: str) -> None:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"input SHA256 mismatch: {path}")


def _non_negative_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("prediction integer field must be non-negative")
    return value


def _record_int(row: Mapping[str, object], key: str) -> int:
    return _non_negative_int(row.get(key))


def _finite_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("prediction speed must be finite")
    return float(value)


def _record_float(row: Mapping[str, object], key: str) -> float:
    return _finite_float(row.get(key))


def _nis_summary(values: Sequence[float]) -> dict[str, object]:
    if not values or any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("replayed NIS values must be finite and non-negative")
    return {
        "sample_count": len(values),
        "invalid_count": 0,
        "mean": float(mean(values)),
        "p95": _linear_percentile(values, 0.95),
        "above_9_21_ratio": sum(value > _NIS_THRESHOLD for value in values) / len(values),
    }


def _validated_nis_summary(
    value: Mapping[str, object],
    label: str,
) -> dict[str, object]:
    fields = {"sample_count", "invalid_count", "mean", "p95", "above_9_21_ratio"}
    if set(value) != fields:
        raise ValueError(f"{label} scale=1 NIS fields differ from contract")
    sample_count = _non_negative_int(value.get("sample_count"))
    invalid_count = _non_negative_int(value.get("invalid_count"))
    mean_value = _finite_float(value.get("mean"))
    p95 = _finite_float(value.get("p95"))
    tail_ratio = _finite_float(value.get("above_9_21_ratio"))
    if mean_value < 0.0 or p95 < 0.0 or not 0.0 <= tail_ratio <= 1.0:
        raise ValueError(f"{label} scale=1 NIS values are outside their domains")
    return {
        "sample_count": sample_count,
        "invalid_count": invalid_count,
        "mean": mean_value,
        "p95": p95,
        "above_9_21_ratio": tail_ratio,
    }


def _nis_summaries_match(
    replayed: Mapping[str, object],
    frozen: Mapping[str, object],
) -> bool:
    if (
        replayed["sample_count"] != frozen["sample_count"]
        or replayed["invalid_count"] != frozen["invalid_count"]
    ):
        return False
    return all(
        math.isclose(
            _finite_float(replayed[field]),
            _finite_float(frozen[field]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        for field in ("mean", "p95", "above_9_21_ratio")
    )


def _linear_percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    ratio = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * ratio)


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), quantile))


def _summary(values: Sequence[float]) -> dict[str, float | int | None]:
    return {
        "n": len(values),
        "mean": None if not values else float(np.mean(values)),
        "median": _percentile(values, 0.5),
        "p75": _percentile(values, 0.75),
        "p95": _percentile(values, 0.95),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the Set01-only H4 root-cause audit")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/superpowers/evidence/artifacts/utfpr_h4_root_cause_audit_v1.json"),
    )
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else args.repo_root / args.output
    run_repository_audit(args.repo_root, output)


if __name__ == "__main__":
    main()
