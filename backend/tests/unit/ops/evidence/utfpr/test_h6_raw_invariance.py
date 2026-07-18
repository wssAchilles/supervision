from __future__ import annotations

from copy import deepcopy

import pytest
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h6_positive_scale_calibration.estimation import (
    RAW_PROJECTION_FIELDS,
    RAW_PROJECTION_SHA256,
    assert_raw_prediction_invariance,
    canonical_raw_projection_hash,
)


def _raw_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(72):
        row = {
            "candidate_id": "interval_ols_stage_isolated",
            "dataset_id": "utfpr",
            "clip": "Set01",
            "camera_id": "set01_camera",
            "measurement_id": f"m-{index:03d}",
            "frame_start": index * 10,
            "frame_end": index * 10 + 7,
            "tracker_id": index + 1,
            "component_id": index + 101,
            "status": "success",
            "reason": None,
            "lane_id": str(index % 3 + 1),
            "raw_speed_kmh": 10.0 + index,
            "raw_sigma_kmh": 0.5 + index / 100.0,
            "final_speed_kmh": None,
            "raw_estimator": "interval_longitudinal_regression",
            "point_calibration_hash": "a" * 64,
            "sample_count": 8,
            "uncertainty_status": "success",
            "uncertainty_reason": None,
            "covariance_wls_diagnostics": None,
            "speed_source_counts": {"interval_regression_ols": 8},
        }
        rows.append(row)
    return rows


def test_raw_projection_uses_only_the_frozen_20_h5_fields() -> None:
    rows = _raw_rows()
    expected = canonical_hash(
        [{field: row[field] for field in RAW_PROJECTION_FIELDS} for row in rows]
    )

    assert len(RAW_PROJECTION_FIELDS) == 20
    assert canonical_raw_projection_hash(rows) == expected

    normalized = deepcopy(rows)
    for row in normalized:
        row["candidate_id"] = "h6_physical_positive_scale_oof_v1"
        row["final_speed_kmh"] = 99.0
    assert canonical_raw_projection_hash(normalized) == expected


def test_raw_projection_fails_closed_on_count_duplicate_or_field_drift() -> None:
    rows = _raw_rows()
    with pytest.raises(ValueError, match="exactly 72"):
        canonical_raw_projection_hash(rows[:-1])

    duplicate = deepcopy(rows)
    duplicate[-1]["measurement_id"] = duplicate[0]["measurement_id"]
    with pytest.raises(ValueError, match="duplicate"):
        canonical_raw_projection_hash(duplicate)

    missing = deepcopy(rows)
    missing[0].pop("raw_sigma_kmh")
    with pytest.raises(ValueError, match="missing frozen fields"):
        canonical_raw_projection_hash(missing)

    drifted = deepcopy(rows)
    drifted[0]["raw_speed_kmh"] = 999.0
    assert canonical_raw_projection_hash(drifted) != canonical_raw_projection_hash(rows)


def test_raw_invariance_requires_the_verified_reference_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _raw_rows()
    synthetic_hash = canonical_raw_projection_hash(rows)
    monkeypatch.setattr(
        "ops.evidence.utfpr.h6_positive_scale_calibration.estimation.RAW_PROJECTION_SHA256",
        synthetic_hash,
    )

    candidate = deepcopy(rows)
    for row in candidate:
        row["candidate_id"] = "h6_physical_positive_scale_oof_v1"
    assert assert_raw_prediction_invariance(candidate, rows) == synthetic_hash

    candidate[0]["raw_sigma_kmh"] = 100.0
    with pytest.raises(ValueError, match="differ"):
        assert_raw_prediction_invariance(candidate, rows)

    assert RAW_PROJECTION_SHA256 == (
        "5cd613644be1747d8ae89dc864ba43363d5d09eb73820fff666f6b66e9cc9bff"
    )
