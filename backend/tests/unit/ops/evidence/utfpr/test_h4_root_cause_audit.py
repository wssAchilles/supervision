from __future__ import annotations

import json
from pathlib import Path

import pytest
from ops.evidence.utfpr.metric_development.h4_root_cause_audit import (
    audit_bytes,
    build_h4_root_cause_audit,
    require_set01_input_path,
    verify_frozen_nis_parity,
)


def _observation(frame_index: int) -> dict[str, object]:
    return {
        "schema_version": 2,
        "frame_index": frame_index,
        "timestamp_s": frame_index / 10.0,
        "tracker_id": 7,
        "component_id": 1,
        "class_id": 2,
        "bbox_xyxy": [0.0, 0.0, 10.0, 10.0],
        "detection_confidence": 0.9,
        "ground_contact_point_px": [5.0, 10.0],
        "ground_contact_source": "bbox_bottom_center",
        "ground_contact_sigma_px": [1.0, 1.0],
        "world_point_m": [0.01 * frame_index**2, -0.5 * frame_index],
        "world_covariance_m2": [[0.25, 0.0], [0.0, 0.25]],
        "lane_id": "1",
        "auxiliary_velocity_mps": None,
        "auxiliary_velocity_covariance_m2ps2": None,
        "auxiliary_velocity_confidence": None,
    }


def _prediction(speed_kmh: float) -> dict[str, object]:
    return {
        "candidate_id": "kalman_filtered_velocity_q0.20_zero",
        "measurement_id": "Set01:synthetic:000001",
        "tracker_id": 7,
        "frame_start": 2,
        "frame_end": 10,
        "calibrated_speed_kmh": speed_kmh,
    }


def test_h4_root_cause_audit_is_deterministic_and_gt_blind() -> None:
    observations = [_observation(frame_index) for frame_index in range(13)]
    input_hashes = {
        "h2_config_sha256": "1" * 64,
        "h3_config_sha256": "2" * 64,
        "metric_cache_hash": "3" * 64,
        "metric_cache_manifest_sha256": "4" * 64,
        "metric_observations_sha256": "5" * 64,
        "h2_predictions_sha256": "6" * 64,
        "h2_nis_sha256": "7" * 64,
        "h3_predictions_sha256": "8" * 64,
        "h3_nis_sha256": "9" * 64,
    }
    first = build_h4_root_cause_audit(
        observations,
        [_prediction(50.0)],
        [_prediction(50.1)],
        input_hashes=input_hashes,
        expected_event_count=1,
        expected_sample_count=9,
    )
    second = build_h4_root_cause_audit(
        list(reversed(observations)),
        [_prediction(50.0)],
        [_prediction(50.1)],
        input_hashes=dict(reversed(input_hashes.items())),
        expected_event_count=1,
        expected_sample_count=9,
    )

    assert first == second
    assert audit_bytes(first) == audit_bytes(second)
    parsed = json.loads(audit_bytes(first))
    assert parsed["result_hash"] == first["result_hash"]
    assert parsed["results"]["fixed_sample_count"] == 9

    contaminated_observation = _observation(0)
    contaminated_observation["truth_lane"] = "secret"
    with pytest.raises(ValueError, match="ground-truth fields are forbidden"):
        build_h4_root_cause_audit(
            [contaminated_observation, *observations[1:]],
            [_prediction(50.0)],
            [_prediction(50.1)],
            input_hashes=input_hashes,
            expected_event_count=1,
            expected_sample_count=9,
        )

    contaminated_prediction = _prediction(50.0)
    contaminated_prediction["gt_speed_kmh"] = 50.0
    with pytest.raises(ValueError, match="ground-truth fields are forbidden"):
        build_h4_root_cause_audit(
            observations,
            [contaminated_prediction],
            [_prediction(50.1)],
            input_hashes=input_hashes,
            expected_event_count=1,
            expected_sample_count=9,
        )


@pytest.mark.parametrize("set_id", ["Set02", "Set03", "Set04", "Set05"])
def test_h4_root_cause_audit_rejects_non_set01_inputs(set_id: str) -> None:
    with pytest.raises(ValueError, match="only Set01 inputs are allowed"):
        require_set01_input_path(Path(f"data/cache/evidence/utfpr/{set_id}/asset.json"))


def test_h4_root_cause_audit_rejects_frozen_nis_summary_drift() -> None:
    summary = {
        "sample_count": 9,
        "invalid_count": 0,
        "mean": 1.25,
        "p95": 4.5,
        "above_9_21_ratio": 0.0,
    }
    replayed = {"h2": summary, "h3": summary}
    frozen = {"h2": dict(summary), "h3": {**summary, "p95": 4.6}}

    with pytest.raises(ValueError, match="frozen H3 scale=1 NIS summary differs"):
        verify_frozen_nis_parity(replayed, frozen)
