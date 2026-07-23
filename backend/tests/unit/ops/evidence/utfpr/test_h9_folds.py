from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h9_planar_vector_ols import (
    H9_BLOCK_CONTRACT_HASH,
    H9_COMMON_COHORT_COUNT,
    H9_FOLD_IDS,
    H9_PURGE_CONTRACT_HASH,
    H9FoldContractError,
    H9FoldRecord,
    build_h9_fold_records,
    parse_h9_structure_windows,
    verify_h9_fold_records,
)
from ops.evidence.utfpr.h9_planar_vector_ols import folds as folds_module


def _rows() -> list[dict[str, object]]:
    seconds = [
        *(10.0 + index * 2.0 for index in range(18)),
        *(70.0 + index * 2.0 for index in range(18)),
        *(130.0 + index * 2.0 for index in range(18)),
        *(190.0 + index * 2.0 for index in range(18)),
    ]
    rows: list[dict[str, object]] = []
    for index, timestamp_s in enumerate(seconds):
        frame_index = round(timestamp_s * 30.15)
        rows.append(
            {
                "dataset_id": "UTFPR",
                "clip": "Set01",
                "camera_id": "camera-1",
                "measurement_id": f"measurement-{index:03d}",
                "frame_start": frame_index,
                "frame_end": frame_index,
                "tracker_id": index,
                "component_id": index,
            }
        )
    assert len(rows) == H9_COMMON_COHORT_COUNT
    return rows


def _ids_hash(rows: list[dict[str, object]]) -> str:
    return canonical_hash([row["measurement_id"] for row in rows])


def _payload_hash(rows: list[dict[str, object]]) -> str:
    return canonical_hash(rows)


def test_fold_builder_uses_frozen_order_hashes_and_complete_partitions() -> None:
    rows = _rows()
    expected_hash = _ids_hash(rows)
    expected_payload_hash = _payload_hash(rows)
    windows = parse_h9_structure_windows(
        rows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )

    folds = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )

    assert tuple(record.validation_block for record in folds) == H9_FOLD_IDS
    assert tuple(len(record.validation_measurement_ids) for record in folds) == (
        18,
        18,
        18,
        18,
    )
    assert all(record.train_validation_intersection_count == 0 for record in folds)
    assert all(record.train_purged_intersection_count == 0 for record in folds)
    assert len(H9_BLOCK_CONTRACT_HASH) == 64
    assert len(H9_PURGE_CONTRACT_HASH) == 64
    verify_h9_fold_records(
        windows,
        folds,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )


def test_fold_builder_honors_all_frozen_block_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    boundary_times = (0.0, 59.999, 60.0, 119.999, 120.0, 179.999, 180.0, 229.45)
    timestamps = {
        index: (
            boundary_times[index]
            if index < len(boundary_times)
            else (10.0, 70.0, 130.0, 190.0)[index % 4]
        )
        for index in range(H9_COMMON_COHORT_COUNT)
    }
    for index, row in enumerate(rows):
        row["frame_start"] = index
        row["frame_end"] = index

    def fake_midpoint(frame_start: int, frame_end: int, *, fps: float) -> float:
        assert frame_start == frame_end
        assert fps == 30.15
        return timestamps[frame_start]

    monkeypatch.setattr(folds_module, "measurement_midpoint_s", fake_midpoint)
    expected_hash = _ids_hash(rows)
    expected_payload_hash = _payload_hash(rows)
    windows = parse_h9_structure_windows(
        rows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )
    folds = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )
    validation_by_block = {
        record.validation_block: set(record.validation_measurement_ids) for record in folds
    }

    assert {"measurement-000", "measurement-001"} <= validation_by_block["D0"]
    assert {"measurement-002", "measurement-003"} <= validation_by_block["D1"]
    assert {"measurement-004", "measurement-005"} <= validation_by_block["D2"]
    assert {"measurement-006", "measurement-007"} <= validation_by_block["D3"]


def test_fold_builder_honors_exact_five_second_purge_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _rows()
    times = {index: (10.0, 70.0, 130.0, 190.0)[index % 4] for index in range(72)}
    times.update({0: 54.999, 1: 55.0, 2: 60.0, 3: 119.999, 4: 120.0, 5: 125.0})
    for index, row in enumerate(rows):
        row["frame_start"] = index
        row["frame_end"] = index

    monkeypatch.setattr(
        folds_module,
        "measurement_midpoint_s",
        lambda frame_start, frame_end, *, fps: times[frame_start],
    )
    expected_hash = _ids_hash(rows)
    expected_payload_hash = _payload_hash(rows)
    windows = parse_h9_structure_windows(
        rows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )
    folds = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )
    d1 = next(record for record in folds if record.validation_block == "D1")

    assert "measurement-000" not in d1.purged_measurement_ids
    assert "measurement-001" in d1.purged_measurement_ids
    assert "measurement-002" in d1.validation_measurement_ids
    assert "measurement-003" in d1.validation_measurement_ids
    assert "measurement-004" in d1.purged_measurement_ids
    assert "measurement-005" not in d1.purged_measurement_ids


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: rows[0].pop("camera_id"),
        lambda rows: rows[0].__setitem__("extra", "forbidden"),
        lambda rows: rows[0].__setitem__("frame_start", True),
        lambda rows: rows[0].__setitem__("frame_end", -1),
        lambda rows: rows[0].__setitem__("dataset_id", ""),
        lambda rows: rows[1].__setitem__("measurement_id", rows[0]["measurement_id"]),
    ],
)
def test_structure_parser_rejects_schema_type_or_identity_drift(
    mutate: Callable[[list[dict[str, object]]], object],
) -> None:
    rows = _rows()
    mutate(rows)

    with pytest.raises(H9FoldContractError):
        parse_h9_structure_windows(
            rows,
            expected_measurement_ids_hash=_ids_hash(_rows()),
            expected_structure_payload_hash=_payload_hash(_rows()),
        )


def test_structure_parser_rejects_count_order_and_hash_drift() -> None:
    rows = _rows()
    expected_hash = _ids_hash(rows)
    expected_payload_hash = _payload_hash(rows)
    with pytest.raises(H9FoldContractError, match="exactly 72"):
        parse_h9_structure_windows(
            rows[:-1],
            expected_measurement_ids_hash=expected_hash,
            expected_structure_payload_hash=expected_payload_hash,
        )
    with pytest.raises(H9FoldContractError, match="hash drifted"):
        parse_h9_structure_windows(
            list(reversed(rows)),
            expected_measurement_ids_hash=expected_hash,
            expected_structure_payload_hash=expected_payload_hash,
        )
    with pytest.raises(H9FoldContractError, match="hash drifted"):
        parse_h9_structure_windows(
            rows,
            expected_measurement_ids_hash="0" * 64,
            expected_structure_payload_hash=expected_payload_hash,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("clip", "Set01-mutated"),
        ("frame_start", 1),
        ("tracker_id", 999),
    ],
)
def test_structure_parser_binds_all_eight_fields_when_ids_are_unchanged(
    field: str,
    value: object,
) -> None:
    frozen_rows = _rows()
    rows = [dict(row) for row in frozen_rows]
    rows[0][field] = value

    with pytest.raises(H9FoldContractError, match="payload hash drifted"):
        parse_h9_structure_windows(
            rows,
            expected_measurement_ids_hash=_ids_hash(frozen_rows),
            expected_structure_payload_hash=_payload_hash(frozen_rows),
        )


def test_fold_verifier_rejects_order_membership_and_hash_tampering() -> None:
    rows = _rows()
    expected_hash = _ids_hash(rows)
    expected_payload_hash = _payload_hash(rows)
    windows = parse_h9_structure_windows(
        rows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )
    folds = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )

    with pytest.raises(H9FoldContractError, match="fold order"):
        verify_h9_fold_records(
            windows,
            tuple(reversed(folds)),
            expected_measurement_ids_hash=expected_hash,
            expected_structure_payload_hash=expected_payload_hash,
        )

    first = folds[0]
    reordered_training = tuple(reversed(first.training_measurement_ids))
    reordered = replace(
        first,
        training_measurement_ids=reordered_training,
        training_measurement_ids_hash=canonical_hash(list(reordered_training)),
    )
    with pytest.raises(H9FoldContractError, match="order drifted"):
        verify_h9_fold_records(
            windows,
            (reordered, *folds[1:]),
            expected_measurement_ids_hash=expected_hash,
            expected_structure_payload_hash=expected_payload_hash,
        )

    with pytest.raises(H9FoldContractError, match="does not bind"):
        H9FoldRecord(
            **{
                **first.to_mapping(),
                "training_measurement_ids": first.training_measurement_ids,
                "validation_measurement_ids": first.validation_measurement_ids,
                "purged_measurement_ids": first.purged_measurement_ids,
                "training_measurement_ids_hash": "0" * 64,
            }
        )


def test_fold_verifier_rejects_overlap_even_with_self_consistent_hashes() -> None:
    rows = _rows()
    expected_hash = _ids_hash(rows)
    expected_payload_hash = _payload_hash(rows)
    windows = parse_h9_structure_windows(
        rows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )
    folds = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )
    first = folds[0]
    overlap_id = first.validation_measurement_ids[0]
    training = (*first.training_measurement_ids, overlap_id)
    overlapped = replace(
        first,
        training_measurement_ids=training,
        training_measurement_ids_hash=canonical_hash(list(training)),
        train_validation_intersection_count=1,
    )

    with pytest.raises(H9FoldContractError, match="pairwise disjoint"):
        verify_h9_fold_records(
            windows,
            (overlapped, *folds[1:]),
            expected_measurement_ids_hash=expected_hash,
            expected_structure_payload_hash=expected_payload_hash,
        )


def test_fold_record_mapping_has_frozen_exact_keys() -> None:
    rows = _rows()
    expected_hash = _ids_hash(rows)
    expected_payload_hash = _payload_hash(rows)
    windows = parse_h9_structure_windows(
        rows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )
    record = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=expected_hash,
        expected_structure_payload_hash=expected_payload_hash,
    )[0]

    assert set(record.to_mapping()) == {
        "validation_block",
        "training_measurement_ids",
        "training_measurement_ids_hash",
        "validation_measurement_ids",
        "validation_measurement_ids_hash",
        "purged_measurement_ids",
        "purged_measurement_ids_hash",
        "train_validation_intersection_count",
        "train_purged_intersection_count",
    }
