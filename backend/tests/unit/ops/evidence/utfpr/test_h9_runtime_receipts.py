from __future__ import annotations

import json

import pytest
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h9_planar_vector_ols import (
    H9_STRUCTURAL_CONDITIONS_HASH,
    H9RawPrediction,
    H9ReceiptError,
    H9SelectionMetadataV1,
    build_h9_fold_membership_receipt,
    build_h9_fold_records,
    build_h9_raw_artifacts,
    build_h9_raw_run_receipt,
    build_h9_raw_seal_receipt,
    parse_h9_structure_windows,
    verify_h9_fold_membership_receipt,
    verify_h9_raw_run_receipt,
    verify_h9_raw_seal_receipt,
)


def _inputs():
    seconds = [
        *(10.0 + index * 2.0 for index in range(18)),
        *(70.0 + index * 2.0 for index in range(18)),
        *(130.0 + index * 2.0 for index in range(18)),
        *(190.0 + index * 2.0 for index in range(18)),
    ]
    rows = [
        {
            "dataset_id": "UTFPR",
            "clip": "Set01",
            "camera_id": "camera-1",
            "measurement_id": f"measurement-{index:03d}",
            "frame_start": round(timestamp * 30.15),
            "frame_end": round(timestamp * 30.15),
            "tracker_id": index,
            "component_id": index,
        }
        for index, timestamp in enumerate(seconds)
    ]
    ids_hash = canonical_hash([row["measurement_id"] for row in rows])
    payload_hash = canonical_hash(rows)
    windows = parse_h9_structure_windows(
        rows,
        expected_measurement_ids_hash=ids_hash,
        expected_structure_payload_hash=payload_hash,
    )
    folds = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=ids_hash,
        expected_structure_payload_hash=payload_hash,
    )
    return windows, folds, ids_hash, payload_hash


def _reseal(payload: dict[str, object]) -> bytes:
    unsigned = {key: value for key, value in payload.items() if key != "receipt_sha256"}
    sealed = {**unsigned, "receipt_sha256": canonical_hash(unsigned)}
    return json.dumps(sealed, sort_keys=True, separators=(",", ":")).encode()


def _raw_artifacts(*, speed_offset: float = 0.0):
    predictions = []
    measurement_ids = tuple(f"measurement-{index:03d}" for index in range(72))
    for index, measurement_id in enumerate(measurement_ids):
        timestamps = tuple(frame / 10.0 for frame in range(8))
        selection = H9SelectionMetadataV1(
            measurement_id=measurement_id,
            tracker_id=index,
            component_id=index,
            frame_start=0,
            frame_end=7,
            selected_frame_indices=tuple(range(8)),
            selected_timestamps_s=timestamps,
            selected_observation_count=8,
            selected_span_s=0.7,
            maximum_source_frame_gap=0,
            projection_chart_id=f"utfpr_v2_chart_{index % 3 + 1}",
            selected_observations_hash=canonical_hash(
                {"measurement_id": measurement_id, "index": index}
            ),
            structural_conditions_hash=H9_STRUCTURAL_CONDITIONS_HASH,
        )
        beta_x = 5.0 + index / 100.0 + speed_offset
        predictions.append(
            H9RawPrediction(
                measurement_id=measurement_id,
                tracker_id=index,
                component_id=index,
                frame_start=0,
                frame_end=7,
                beta_x_mps=beta_x,
                beta_y_mps=0.0,
                raw_speed_kmh=3.6 * abs(beta_x),
                selection_hash=canonical_hash(selection.to_mapping()),
                selection=selection,
            )
        )
    return (
        build_h9_raw_artifacts(
            predictions,
            measurement_ids,
            expected_measurement_ids_hash=canonical_hash(list(measurement_ids)),
        ),
        measurement_ids,
    )


def test_fold_membership_receipt_is_deterministic_and_recomputes_partitions() -> None:
    windows, folds, ids_hash, payload_hash = _inputs()
    kwargs = {
        "implementation_receipt_sha256": "a" * 64,
        "structure_queue_sha256": "b" * 64,
        "windows": windows,
        "folds": folds,
        "expected_measurement_ids_hash": ids_hash,
        "expected_structure_payload_hash": payload_hash,
        "created_at": "2026-07-26T12:00:00+08:00",
    }

    source = build_h9_fold_membership_receipt(**kwargs)
    assert source == build_h9_fold_membership_receipt(**kwargs)

    receipt, verified_folds = verify_h9_fold_membership_receipt(
        source,
        expected_implementation_receipt_sha256="a" * 64,
        expected_structure_queue_sha256="b" * 64,
        windows=windows,
        expected_measurement_ids_hash=ids_hash,
        expected_structure_payload_hash=payload_hash,
    )
    assert receipt["receipt_kind"] == "utfpr_h9_fold_membership_receipt_v1"
    assert receipt["all_validation_ids_hash"] == ids_hash
    assert verified_folds == folds


def test_fold_membership_receipt_rejects_chain_schema_and_partition_tampering() -> None:
    windows, folds, ids_hash, payload_hash = _inputs()
    source = build_h9_fold_membership_receipt(
        implementation_receipt_sha256="a" * 64,
        structure_queue_sha256="b" * 64,
        windows=windows,
        folds=folds,
        expected_measurement_ids_hash=ids_hash,
        expected_structure_payload_hash=payload_hash,
        created_at="2026-07-26T12:00:00+08:00",
    )
    base = json.loads(source)

    with pytest.raises(H9ReceiptError, match="implementation"):
        verify_h9_fold_membership_receipt(
            source,
            expected_implementation_receipt_sha256="c" * 64,
            expected_structure_queue_sha256="b" * 64,
            windows=windows,
            expected_measurement_ids_hash=ids_hash,
            expected_structure_payload_hash=payload_hash,
        )

    wrong_fps = {**base, "fps": 30.0}
    with pytest.raises(H9ReceiptError, match="fps"):
        verify_h9_fold_membership_receipt(
            _reseal(wrong_fps),
            expected_implementation_receipt_sha256="a" * 64,
            expected_structure_queue_sha256="b" * 64,
            windows=windows,
            expected_measurement_ids_hash=ids_hash,
            expected_structure_payload_hash=payload_hash,
        )

    contaminated = json.loads(source)
    fold = contaminated["folds"][0]
    fold["training_measurement_ids"].append(fold["validation_measurement_ids"][0])
    fold["training_measurement_ids_hash"] = canonical_hash(fold["training_measurement_ids"])
    with pytest.raises(H9ReceiptError, match="fold partitions"):
        verify_h9_fold_membership_receipt(
            _reseal(contaminated),
            expected_implementation_receipt_sha256="a" * 64,
            expected_structure_queue_sha256="b" * 64,
            windows=windows,
            expected_measurement_ids_hash=ids_hash,
            expected_structure_payload_hash=payload_hash,
        )

    with pytest.raises(H9ReceiptError, match="duplicate"):
        verify_h9_fold_membership_receipt(
            b'{"schema_version":1,"schema_version":1}',
            expected_implementation_receipt_sha256="a" * 64,
            expected_structure_queue_sha256="b" * 64,
            windows=windows,
            expected_measurement_ids_hash=ids_hash,
            expected_structure_payload_hash=payload_hash,
        )


def _raw_run_receipt(run_id: str, artifacts, measurement_ids: tuple[str, ...]) -> bytes:
    return build_h9_raw_run_receipt(
        run_id=run_id,
        code_commit="1" * 40,
        config_sha256="2" * 64,
        research_gate_receipt_sha256="3" * 64,
        implementation_receipt_sha256="4" * 64,
        structure_queue_sha256="5" * 64,
        observation_cache_hash="6" * 64,
        fold_membership_receipt_sha256="7" * 64,
        raw_artifacts=artifacts,
        frozen_measurement_ids=measurement_ids,
        expected_measurement_ids_hash=canonical_hash(list(measurement_ids)),
        created_at="2026-07-26T12:30:00+08:00",
    )


def test_raw_run_receipt_binds_actual_artifact_bytes_and_full_chain() -> None:
    artifacts, measurement_ids = _raw_artifacts()
    source = _raw_run_receipt("run-1", artifacts, measurement_ids)

    receipt = verify_h9_raw_run_receipt(
        source,
        expected_run_id="run-1",
        expected_code_commit="1" * 40,
        expected_config_sha256="2" * 64,
        expected_research_gate_receipt_sha256="3" * 64,
        expected_implementation_receipt_sha256="4" * 64,
        expected_structure_queue_sha256="5" * 64,
        expected_observation_cache_hash="6" * 64,
        expected_fold_membership_receipt_sha256="7" * 64,
        raw_artifacts=artifacts,
        frozen_measurement_ids=measurement_ids,
        expected_measurement_ids_hash=canonical_hash(list(measurement_ids)),
    )
    assert receipt["row_count"] == 72
    assert receipt["raw_predictions_sha256"] == artifacts.raw_predictions_sha256
    assert receipt["selection_audit_sha256"] == artifacts.selection_audit_sha256

    tampered = json.loads(source)
    tampered["raw_predictions_sha256"] = "8" * 64
    with pytest.raises(H9ReceiptError, match="raw prediction"):
        verify_h9_raw_run_receipt(
            _reseal(tampered),
            expected_run_id="run-1",
            expected_code_commit="1" * 40,
            expected_config_sha256="2" * 64,
            expected_research_gate_receipt_sha256="3" * 64,
            expected_implementation_receipt_sha256="4" * 64,
            expected_structure_queue_sha256="5" * 64,
            expected_observation_cache_hash="6" * 64,
            expected_fold_membership_receipt_sha256="7" * 64,
            raw_artifacts=artifacts,
            frozen_measurement_ids=measurement_ids,
            expected_measurement_ids_hash=canonical_hash(list(measurement_ids)),
        )

    object.__setattr__(artifacts, "raw_predictions_sha256", "9" * 64)
    with pytest.raises(H9ReceiptError, match="does not match artifact bytes"):
        _raw_run_receipt("run-1", artifacts, measurement_ids)


def test_raw_seal_requires_two_byte_identical_verified_runs() -> None:
    artifacts, measurement_ids = _raw_artifacts()
    run_1 = _raw_run_receipt("run-1", artifacts, measurement_ids)
    run_2 = _raw_run_receipt("run-2", artifacts, measurement_ids)
    source = build_h9_raw_seal_receipt(
        expected_code_commit="1" * 40,
        expected_config_sha256="2" * 64,
        expected_research_gate_receipt_sha256="3" * 64,
        implementation_receipt_sha256="4" * 64,
        expected_structure_queue_sha256="5" * 64,
        expected_observation_cache_hash="6" * 64,
        fold_membership_receipt_sha256="7" * 64,
        run_1_receipt_source=run_1,
        run_2_receipt_source=run_2,
        run_1_raw_artifacts=artifacts,
        run_2_raw_artifacts=artifacts,
        frozen_measurement_ids=measurement_ids,
        expected_measurement_ids_hash=canonical_hash(list(measurement_ids)),
        created_at="2026-07-26T13:00:00+08:00",
    )

    receipt = verify_h9_raw_seal_receipt(
        source,
        expected_code_commit="1" * 40,
        expected_config_sha256="2" * 64,
        expected_research_gate_receipt_sha256="3" * 64,
        expected_implementation_receipt_sha256="4" * 64,
        expected_structure_queue_sha256="5" * 64,
        expected_observation_cache_hash="6" * 64,
        expected_fold_membership_receipt_sha256="7" * 64,
        run_1_receipt_source=run_1,
        run_2_receipt_source=run_2,
        run_1_raw_artifacts=artifacts,
        run_2_raw_artifacts=artifacts,
        frozen_measurement_ids=measurement_ids,
        expected_measurement_ids_hash=canonical_hash(list(measurement_ids)),
    )
    assert receipt["raw_predictions_byte_identical"] is True
    assert receipt["selection_audit_byte_identical"] is True

    drifted_artifacts, _ = _raw_artifacts(speed_offset=1.0)
    drifted_run = _raw_run_receipt("run-2", drifted_artifacts, measurement_ids)
    with pytest.raises(H9ReceiptError, match="byte-identical"):
        build_h9_raw_seal_receipt(
            expected_code_commit="1" * 40,
            expected_config_sha256="2" * 64,
            expected_research_gate_receipt_sha256="3" * 64,
            implementation_receipt_sha256="4" * 64,
            expected_structure_queue_sha256="5" * 64,
            expected_observation_cache_hash="6" * 64,
            fold_membership_receipt_sha256="7" * 64,
            run_1_receipt_source=run_1,
            run_2_receipt_source=drifted_run,
            run_1_raw_artifacts=artifacts,
            run_2_raw_artifacts=drifted_artifacts,
            frozen_measurement_ids=measurement_ids,
            expected_measurement_ids_hash=canonical_hash(list(measurement_ids)),
            created_at="2026-07-26T13:00:00+08:00",
        )

    drifted_run_1 = json.loads(run_1)
    drifted_run_2 = json.loads(run_2)
    drifted_run_1["research_gate_receipt_sha256"] = "9" * 64
    drifted_run_2["research_gate_receipt_sha256"] = "9" * 64
    with pytest.raises(H9ReceiptError, match="research_gate_receipt_sha256 drifted"):
        build_h9_raw_seal_receipt(
            expected_code_commit="1" * 40,
            expected_config_sha256="2" * 64,
            expected_research_gate_receipt_sha256="3" * 64,
            implementation_receipt_sha256="4" * 64,
            expected_structure_queue_sha256="5" * 64,
            expected_observation_cache_hash="6" * 64,
            fold_membership_receipt_sha256="7" * 64,
            run_1_receipt_source=_reseal(drifted_run_1),
            run_2_receipt_source=_reseal(drifted_run_2),
            run_1_raw_artifacts=artifacts,
            run_2_raw_artifacts=artifacts,
            frozen_measurement_ids=measurement_ids,
            expected_measurement_ids_hash=canonical_hash(list(measurement_ids)),
            created_at="2026-07-26T13:00:00+08:00",
        )
