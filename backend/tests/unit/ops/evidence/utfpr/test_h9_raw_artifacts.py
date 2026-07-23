from __future__ import annotations

import json
import math
from collections.abc import Callable

import pytest
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h9_planar_vector_ols import (
    H9_STRUCTURAL_CONDITIONS_HASH,
    H9RawArtifactError,
    H9RawPrediction,
    H9SelectionMetadataV1,
    build_h9_raw_artifacts,
    verify_h9_raw_artifacts,
)


def _prediction(measurement_id: str, seed: int) -> H9RawPrediction:
    timestamps = tuple(index / 10.0 for index in range(8))
    selection = H9SelectionMetadataV1(
        measurement_id=measurement_id,
        tracker_id=seed,
        component_id=seed,
        frame_start=0,
        frame_end=7,
        selected_frame_indices=tuple(range(8)),
        selected_timestamps_s=timestamps,
        selected_observation_count=8,
        selected_span_s=timestamps[-1] - timestamps[0],
        maximum_source_frame_gap=0,
        projection_chart_id=("utfpr_v2_chart_1", "utfpr_v2_chart_2", "utfpr_v2_chart_3")[seed % 3],
        selected_observations_hash=canonical_hash({"measurement_id": measurement_id, "seed": seed}),
        structural_conditions_hash=H9_STRUCTURAL_CONDITIONS_HASH,
    )
    beta_x = 3.0 + seed / 1000.0
    beta_y = 4.0
    return H9RawPrediction(
        measurement_id=measurement_id,
        tracker_id=seed,
        component_id=seed,
        frame_start=0,
        frame_end=7,
        beta_x_mps=beta_x,
        beta_y_mps=beta_y,
        raw_speed_kmh=3.6 * math.hypot(beta_x, beta_y),
        selection_hash=canonical_hash(selection.to_mapping()),
        selection=selection,
    )


def _queue_ids() -> tuple[str, ...]:
    return tuple(f"measurement-{index:03d}" for index in reversed(range(72)))


def _predictions() -> tuple[H9RawPrediction, ...]:
    return tuple(
        _prediction(measurement_id, index)
        for index, measurement_id in enumerate(reversed(_queue_ids()))
    )


def _queue_hash() -> str:
    return canonical_hash(list(_queue_ids()))


def _canonical_line(mapping: dict[str, object]) -> bytes:
    return (
        json.dumps(
            mapping,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        + b"\n"
    )


def _replace_first_raw_line(
    source: bytes,
    mutate: Callable[[dict[str, object]], object],
) -> bytes:
    lines = source.splitlines(keepends=True)
    payload = json.loads(lines[0])
    mutate(payload)
    lines[0] = _canonical_line(payload)
    return b"".join(lines)


def _replace_audit(
    source: bytes,
    mutate: Callable[[dict[str, object]], object],
) -> bytes:
    payload = json.loads(source)
    mutate(payload)
    return _canonical_line(payload)


def test_raw_artifacts_are_canonical_sorted_and_permutation_invariant() -> None:
    predictions = _predictions()

    forward = build_h9_raw_artifacts(
        predictions,
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )
    reverse = build_h9_raw_artifacts(
        tuple(reversed(predictions)),
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )

    assert forward.raw_predictions_bytes == reverse.raw_predictions_bytes
    assert forward.selection_audit_bytes == reverse.selection_audit_bytes
    assert forward.raw_predictions_sha256 == reverse.raw_predictions_sha256
    assert forward.raw_predictions_bytes.endswith(b"\n")
    assert not forward.raw_predictions_bytes.endswith(b"\n\n")
    parsed = verify_h9_raw_artifacts(
        forward.raw_predictions_bytes,
        forward.selection_audit_bytes,
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )
    assert tuple(row.measurement_id for row in parsed) == tuple(sorted(_queue_ids()))


def test_raw_jsonl_line_and_selection_audit_have_frozen_exact_keys() -> None:
    artifacts = build_h9_raw_artifacts(
        _predictions(),
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )
    first = json.loads(artifacts.raw_predictions_bytes.splitlines()[0])
    audit = json.loads(artifacts.selection_audit_bytes)

    assert set(first) == {
        "measurement_id",
        "tracker_id",
        "component_id",
        "frame_start",
        "frame_end",
        "beta_x_mps",
        "beta_y_mps",
        "raw_speed_kmh",
        "selection_hash",
        "selection",
    }
    assert set(audit) == {
        "schema_version",
        "stage_id",
        "candidate_id",
        "row_count",
        "measurement_ids_hash",
        "raw_predictions_sha256",
        "selection_records",
        "selection_records_hash",
    }
    assert set(audit["selection_records"][0]) == {
        "measurement_id",
        "selection_hash",
        "selected_observations_hash",
        "projection_chart_id",
        "selected_observation_count",
        "selected_span_s",
        "maximum_source_frame_gap",
        "structural_conditions_hash",
    }


def test_raw_artifact_builder_requires_the_complete_frozen_success_cohort() -> None:
    predictions = _predictions()
    with pytest.raises(H9RawArtifactError, match="exactly 72"):
        build_h9_raw_artifacts(
            predictions[:-1],
            _queue_ids(),
            expected_measurement_ids_hash=_queue_hash(),
        )
    with pytest.raises(H9RawArtifactError, match="unique"):
        build_h9_raw_artifacts(
            (predictions[0], predictions[0], *predictions[2:]),
            _queue_ids(),
            expected_measurement_ids_hash=_queue_hash(),
        )
    replacement = _prediction("measurement-extra", 999)
    with pytest.raises(H9RawArtifactError, match="frozen cohort"):
        build_h9_raw_artifacts(
            (replacement, *predictions[1:]),
            _queue_ids(),
            expected_measurement_ids_hash=_queue_hash(),
        )
    with pytest.raises(H9RawArtifactError, match="exact H9RawPrediction"):
        build_h9_raw_artifacts(
            (*predictions[:-1], object()),  # type: ignore[arg-type]
            _queue_ids(),
            expected_measurement_ids_hash=_queue_hash(),
        )


def test_raw_artifact_builder_binds_frozen_queue_order_hash() -> None:
    with pytest.raises(H9RawArtifactError, match="hash drifted"):
        build_h9_raw_artifacts(
            _predictions(),
            tuple(reversed(_queue_ids())),
            expected_measurement_ids_hash=_queue_hash(),
        )
    with pytest.raises(H9RawArtifactError, match="hash drifted"):
        build_h9_raw_artifacts(
            _predictions(),
            _queue_ids(),
            expected_measurement_ids_hash="0" * 64,
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.__setitem__("extra", True),
        lambda payload: payload.__setitem__("selection_hash", "0" * 64),
        lambda payload: payload.__setitem__(
            "raw_speed_kmh",
            payload["raw_speed_kmh"] + 1.0,
        ),
        lambda payload: payload["selection"].__setitem__("selected_span_s", 99.0),
        lambda payload: payload["selection"].__setitem__("lane_id", "1"),
    ],
)
def test_raw_parser_rejects_schema_formula_selection_or_forbidden_drift(
    mutate: Callable[[dict[str, object]], object],
) -> None:
    artifacts = build_h9_raw_artifacts(
        _predictions(),
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )
    tampered = _replace_first_raw_line(artifacts.raw_predictions_bytes, mutate)

    with pytest.raises(H9RawArtifactError):
        verify_h9_raw_artifacts(
            tampered,
            artifacts.selection_audit_bytes,
            _queue_ids(),
            expected_measurement_ids_hash=_queue_hash(),
        )


def test_raw_parser_rejects_duplicate_keys_nonfinite_and_noncanonical_bytes() -> None:
    artifacts = build_h9_raw_artifacts(
        _predictions(),
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )
    lines = artifacts.raw_predictions_bytes.splitlines(keepends=True)
    duplicated = b'{"measurement_id":"duplicate",' + lines[0][1:]
    nonfinite_payload = json.loads(lines[0])
    nonfinite_payload["beta_x_mps"] = float("nan")
    nonfinite = (
        json.dumps(
            nonfinite_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        + b"\n"
        + b"".join(lines[1:])
    )
    noncanonical = lines[0].replace(b":", b": ", 1) + b"".join(lines[1:])

    for tampered in (duplicated + b"".join(lines[1:]), nonfinite, noncanonical):
        with pytest.raises(H9RawArtifactError):
            verify_h9_raw_artifacts(
                tampered,
                artifacts.selection_audit_bytes,
                _queue_ids(),
                expected_measurement_ids_hash=_queue_hash(),
            )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.__setitem__("extra", True),
        lambda payload: payload.__setitem__("raw_predictions_sha256", "0" * 64),
        lambda payload: payload.__setitem__("selection_records_hash", "0" * 64),
        lambda payload: payload["selection_records"][0].__setitem__(
            "selection_hash",
            "0" * 64,
        ),
        lambda payload: payload["selection_records"][0].__setitem__("gt_speed_kmh", 10.0),
    ],
)
def test_selection_audit_parser_rejects_schema_cross_hash_or_forbidden_drift(
    mutate: Callable[[dict[str, object]], object],
) -> None:
    artifacts = build_h9_raw_artifacts(
        _predictions(),
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )
    tampered = _replace_audit(artifacts.selection_audit_bytes, mutate)

    with pytest.raises(H9RawArtifactError):
        verify_h9_raw_artifacts(
            artifacts.raw_predictions_bytes,
            tampered,
            _queue_ids(),
            expected_measurement_ids_hash=_queue_hash(),
        )


def test_selection_audit_rejects_bool_as_integer_even_with_resealed_record_hash() -> None:
    artifacts = build_h9_raw_artifacts(
        _predictions(),
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )
    payload = json.loads(artifacts.selection_audit_bytes)
    payload["selection_records"][0]["maximum_source_frame_gap"] = False
    payload["selection_records_hash"] = canonical_hash(payload["selection_records"])
    tampered = _canonical_line(payload)

    with pytest.raises(H9RawArtifactError, match="records drifted"):
        verify_h9_raw_artifacts(
            artifacts.raw_predictions_bytes,
            tampered,
            _queue_ids(),
            expected_measurement_ids_hash=_queue_hash(),
        )


def test_same_input_rebuilds_identical_artifact_hashes() -> None:
    first = build_h9_raw_artifacts(
        _predictions(),
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )
    second = build_h9_raw_artifacts(
        _predictions(),
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )

    assert first.raw_predictions_sha256 == second.raw_predictions_sha256
    assert first.selection_audit_sha256 == second.selection_audit_sha256


def test_bundle_returns_a_fresh_audit_mapping_without_mutating_bound_bytes() -> None:
    artifacts = build_h9_raw_artifacts(
        _predictions(),
        _queue_ids(),
        expected_measurement_ids_hash=_queue_hash(),
    )
    original_bytes = artifacts.selection_audit_bytes
    mutable_copy = artifacts.selection_audit_mapping
    mutable_copy["row_count"] = 0
    mutable_records = mutable_copy["selection_records"]
    assert isinstance(mutable_records, list)
    mutable_first = mutable_records[0]
    assert isinstance(mutable_first, dict)
    mutable_first["measurement_id"] = "mutated"

    assert artifacts.selection_audit_bytes == original_bytes
    assert artifacts.selection_audit_mapping["row_count"] == 72
    fresh_records = artifacts.selection_audit_mapping["selection_records"]
    assert isinstance(fresh_records, list)
    fresh_first = fresh_records[0]
    assert isinstance(fresh_first, dict)
    assert fresh_first["measurement_id"] != "mutated"
