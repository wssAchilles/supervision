from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace

import pytest
from ops.evidence.tumtraf_external_validation.local_heading import (
    ApprovedLocalHeadingToken,
    HeadingCandidate,
    LocalHeadingObservation,
    LocalHeadingStaticContract,
    authorize_local_heading,
    build_cumulative_coordinate,
    estimate_local_heading_speed,
)


def _contract() -> LocalHeadingStaticContract:
    return LocalHeadingStaticContract(
        stage_id="tumtraf_r2_official_hd_map_local_heading_v1",
        legacy_feasibility_sha256="a" * 64,
        map_code_sha256="b" * 64,
        map_archive_sha256="c" * 64,
        lane_samples_sha256="d" * 64,
        calibration_sha256=("e" * 64, "f" * 64),
        heading_lookup_contract_sha256="1" * 64,
        projection_gate_sha256="2" * 64,
        geometry_receipt_sha256="fbd10a668a2f7ea5f457defcc2183a4a45ba731703bc4c68b24e1013fbaffbaa",
    )


def _receipt(contract: LocalHeadingStaticContract) -> tuple[bytes, dict[str, object]]:
    payload: dict[str, object] = {
        "artifact_kind": "tumtraf_r2_official_hd_map_local_heading_geometry_freeze_receipt",
        "stage_id": contract.stage_id,
        "phase_a_authorized": True,
        "reference_derived": False,
        "legacy_feasibility": {
            "sha256": contract.legacy_feasibility_sha256,
            "status": "blocked_no_unique_official_longitudinal_axis",
            "phase_a_authorized": False,
            "longitudinal_axis": None,
        },
        "map_code_sha256": contract.map_code_sha256,
        "map_archive_sha256": contract.map_archive_sha256,
        "lane_samples_sha256": contract.lane_samples_sha256,
        "calibration_sha256": list(contract.calibration_sha256),
        "heading_lookup_contract_sha256": contract.heading_lookup_contract_sha256,
        "projection_gate_sha256": contract.projection_gate_sha256,
    }
    source = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return source, payload


def _observations(
    *,
    candidates: tuple[tuple[HeadingCandidate, ...], ...] | None = None,
    points: tuple[tuple[float, float, float], ...] | None = None,
    timestamps: tuple[int, ...] | None = None,
) -> tuple[LocalHeadingObservation, ...]:
    values = points or tuple((float(index), 0.0, 0.0) for index in range(8))
    times = timestamps or tuple(index * 100_000_000 for index in range(len(values)))
    default = tuple((HeadingCandidate(7, 0, 0.0),) for _ in values)
    selected = candidates or default
    return tuple(
        LocalHeadingObservation(
            frame_index=index,
            timestamp_ns=times[index],
            point_m=point,
            candidates=selected[index],
        )
        for index, point in enumerate(values)
    )


def test_authorize_local_heading_binds_static_receipt_and_legacy_stop() -> None:
    contract = _contract()
    source, payload = _receipt(contract)
    token = authorize_local_heading(
        receipt_bytes=source,
        receipt=payload,
        expected=contract,
    )
    assert token.contract == contract


def test_authorize_rejects_forged_global_axis_receipt() -> None:
    contract = _contract()
    source, payload = _receipt(contract)
    legacy = payload["legacy_feasibility"]
    assert isinstance(legacy, dict)
    legacy["status"] = "passed"
    with pytest.raises(ValueError, match="legacy feasibility"):
        authorize_local_heading(receipt_bytes=source, receipt=payload, expected=contract)


def test_authorize_rejects_receipt_hash_drift_and_direct_token_construction() -> None:
    contract = _contract()
    source, payload = _receipt(contract)
    payload["map_code_sha256"] = "z" * 64
    with pytest.raises(ValueError, match="map code"):
        authorize_local_heading(receipt_bytes=source, receipt=payload, expected=contract)

    with pytest.raises(TypeError, match="factory"):
        ApprovedLocalHeadingToken(contract)


def test_window_rejects_any_second_road_or_cluster() -> None:
    contract = _contract()
    source, payload = _receipt(contract)
    token = authorize_local_heading(receipt_bytes=source, receipt=payload, expected=contract)
    rows = _observations(
        candidates=(
            (HeadingCandidate(7, 0, 0.0),),
            (HeadingCandidate(8, 0, 0.0),),
            *((HeadingCandidate(7, 0, 0.0),) for _ in range(6)),
        )
    )
    with pytest.raises(ValueError, match="road"):
        build_cumulative_coordinate(token, rows)

    rows = _observations(
        candidates=(
            *((HeadingCandidate(7, 0, 0.0),) for _ in range(4)),
            *((HeadingCandidate(7, 1, 0.0),) for _ in range(4)),
        )
    )
    with pytest.raises(ValueError, match="cluster"):
        build_cumulative_coordinate(token, rows)


def test_cumulative_coordinate_is_deterministic_and_reverse_invariant() -> None:
    contract = _contract()
    source, payload = _receipt(contract)
    token = authorize_local_heading(receipt_bytes=source, receipt=payload, expected=contract)
    rows = _observations(
        points=tuple((float(index), float(index * index) * 0.01, 0.0) for index in range(8)),
        candidates=tuple((HeadingCandidate(7, 0, 0.25 + index * 0.01),) for index in range(8)),
    )
    first = build_cumulative_coordinate(token, rows)
    second = build_cumulative_coordinate(token, rows)
    assert first == second

    reversed_rows = _observations(
        points=tuple(
            (x, y, z) for x, y, z in ((-p[0], -p[1], p[2]) for p in [r.point_m for r in rows])
        ),
        candidates=tuple(
            (HeadingCandidate(7, 0, row.candidates[0].angle_rad + math.pi),) for row in rows
        ),
    )
    reversed_result = build_cumulative_coordinate(token, reversed_rows)
    assert [abs(value) for value in first.coordinate_m] == pytest.approx(
        [abs(value) for value in reversed_result.coordinate_m]
    )


def test_speed_requires_frozen_structure_and_uses_real_timestamps() -> None:
    contract = _contract()
    source, payload = _receipt(contract)
    token = authorize_local_heading(receipt_bytes=source, receipt=payload, expected=contract)
    rows = _observations(
        points=tuple((0.0, index * 0.5, 0.0) for index in range(8)),
        timestamps=tuple(index * 100_000_000 for index in range(8)),
        candidates=tuple((HeadingCandidate(7, 0, math.pi / 2),) for _ in range(8)),
    )
    result = estimate_local_heading_speed(token, rows)
    assert result.speed_kmh == pytest.approx(18.0)
    assert result.frame_coverage == pytest.approx(1.0)
    assert result.max_source_frame_gap == 1

    with pytest.raises(ValueError, match="strictly increasing"):
        estimate_local_heading_speed(
            token, _observations(timestamps=(0, 0, 100, 200, 300, 400, 500, 600))
        )


def test_authorization_rejects_forged_token_and_digest_drift() -> None:
    contract = _contract()
    source, payload = _receipt(contract)
    authorize_local_heading(receipt_bytes=source, receipt=payload, expected=contract)
    forged = object.__new__(ApprovedLocalHeadingToken)
    with pytest.raises(TypeError, match="minted"):
        build_cumulative_coordinate(forged, _observations())

    wrong_digest = replace(contract, geometry_receipt_sha256="0" * 64)
    with pytest.raises(ValueError, match="geometry receipt SHA256"):
        authorize_local_heading(receipt_bytes=source, receipt=payload, expected=wrong_digest)


def test_receipt_rejects_duplicate_keys_and_non_ground_points() -> None:
    contract = _contract()
    source, payload = _receipt(contract)
    duplicate_source = source[:-1] + b',"stage_id":"' + contract.stage_id.encode() + b'"}'
    duplicate_contract = replace(
        contract,
        geometry_receipt_sha256=hashlib.sha256(duplicate_source).hexdigest(),
    )
    with pytest.raises(ValueError, match="duplicate receipt key"):
        authorize_local_heading(
            receipt_bytes=duplicate_source,
            receipt=payload,
            expected=duplicate_contract,
        )

    with pytest.raises(ValueError, match="z=0"):
        LocalHeadingObservation(
            frame_index=0,
            timestamp_ns=0,
            point_m=(0.0, 0.0, 0.1),
            candidates=(HeadingCandidate(7, 0, 0.0),),
        )


def test_receipt_rejects_unrecognized_static_or_legacy_fields() -> None:
    contract = _contract()
    source, payload = _receipt(contract)
    payload["unreviewed_static_field"] = "not part of the frozen schema"
    with pytest.raises(ValueError, match="unrecognized field"):
        authorize_local_heading(receipt_bytes=source, receipt=payload, expected=contract)

    source, payload = _receipt(contract)
    legacy = payload["legacy_feasibility"]
    assert isinstance(legacy, dict)
    legacy["reference_speed"] = 12.0
    with pytest.raises(ValueError, match="unrecognized field"):
        authorize_local_heading(receipt_bytes=source, receipt=payload, expected=contract)
