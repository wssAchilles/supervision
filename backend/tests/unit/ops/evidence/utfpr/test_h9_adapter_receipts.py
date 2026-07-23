from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.evaluation_queue import FrozenAssociationWindow
from ops.evidence.utfpr.h9_planar_vector_ols import (
    H9ContractError,
    H9ReceiptError,
    H9SelectionError,
    adapt_h9_raw_window,
    adapt_metric_observation_v2,
    estimate_h9_raw,
    verify_implementation_receipt,
    verify_research_gate_receipt,
)

_ARTIFACT_HASH_FIELDS = (
    "literature_review_sha256",
    "idea_to_code_matrix_sha256",
    "preregistration_sha256",
    "strict_config_sha256",
)
_TEST_ID_FIELDS = ("red_test_ids", "green_test_ids", "relevant_regression_ids")


def _observation(
    frame_index: int,
    timestamp_s: float,
    *,
    tracker_id: int = 7,
    component_id: int = 2,
    lane_id: str | None = "1",
    x_m: float | None = None,
    y_m: float | None = None,
    excluded_seed: int = 0,
) -> MetricObservationV2:
    x_value = 3.0 * timestamp_s if x_m is None else x_m
    y_value = 4.0 * timestamp_s if y_m is None else y_m
    return MetricObservationV2(
        schema_version=2,
        frame_index=frame_index,
        timestamp_s=timestamp_s,
        tracker_id=tracker_id,
        component_id=component_id,
        class_id=excluded_seed,
        bbox_xyxy=(
            float(excluded_seed),
            float(excluded_seed),
            float(excluded_seed + 10),
            float(excluded_seed + 10),
        ),
        detection_confidence=0.5 + 0.01 * excluded_seed,
        ground_contact_point_px=(100.0 + excluded_seed, 200.0 + excluded_seed),
        ground_contact_source=f"excluded-{excluded_seed}",
        ground_contact_sigma_px=(1.0 + excluded_seed, 2.0 + excluded_seed),
        world_point_m=(x_value, y_value),
        world_covariance_m2=(
            (1.0 + excluded_seed, 0.0),
            (0.0, 1.0 + excluded_seed),
        ),
        lane_id=lane_id,
        auxiliary_velocity_mps=None,
        auxiliary_velocity_covariance_m2ps2=None,
        auxiliary_velocity_confidence=None,
    )


def _window(*, frame_start: int = 0, frame_end: int = 8) -> FrozenAssociationWindow:
    return FrozenAssociationWindow(
        dataset_id="forbidden-dataset",
        clip="forbidden-clip",
        camera_id="forbidden-camera",
        measurement_id="measurement-001",
        frame_start=frame_start,
        frame_end=frame_end,
        tracker_id=7,
        component_id=2,
    )


def _motion_rows(*, lane_id: str = "1") -> list[MetricObservationV2]:
    timestamps = (0.0, 0.03, 0.09, 0.14, 0.21, 0.29, 0.34, 0.39, 0.47)
    return [
        _observation(frame, timestamp, lane_id=lane_id)
        for frame, timestamp in enumerate(timestamps)
    ]


@pytest.mark.parametrize(
    ("lane_id", "chart_id"),
    [
        ("1", "utfpr_v2_chart_1"),
        ("2", "utfpr_v2_chart_2"),
        ("3", "utfpr_v2_chart_3"),
    ],
)
def test_adapter_maps_only_the_frozen_lane_registry(
    lane_id: str,
    chart_id: str,
) -> None:
    adapted = adapt_metric_observation_v2(_observation(0, 0.0, lane_id=lane_id))

    assert adapted.projection_chart_id == chart_id
    assert "lane" not in adapted.to_mapping()


@pytest.mark.parametrize("lane_id", [None, "4", "unknown"])
def test_adapter_rejects_missing_or_unknown_selected_lane(
    lane_id: str | None,
) -> None:
    with pytest.raises(H9ContractError, match="raw_failure_projection_chart"):
        adapt_metric_observation_v2(_observation(0, 0.0, lane_id=lane_id))


def test_window_adapter_is_inclusive_identity_exact_and_permutation_invariant() -> None:
    selected = _motion_rows()
    ignored = [
        _observation(4, 0.2, tracker_id=99),
        _observation(4, 0.2, component_id=99),
        _observation(9, 0.5),
    ]

    forward = adapt_h9_raw_window(_window(), [*selected, *ignored])
    reverse = adapt_h9_raw_window(_window(), [*reversed(ignored), *reversed(selected)])

    assert forward.to_mapping() == reverse.to_mapping()
    assert tuple(row.frame_index for row in forward.observations) == tuple(range(9))
    assert forward.observations[0].frame_index == forward.frame_start
    assert forward.observations[-1].frame_index == forward.frame_end


def test_window_adapter_allows_empty_exact_selection_for_kernel_rejection() -> None:
    adapted = adapt_h9_raw_window(
        _window(),
        [
            _observation(4, 0.2, tracker_id=99),
            _observation(4, 0.2, component_id=99),
            _observation(9, 0.5),
        ],
    )

    assert adapted.observations == ()
    with pytest.raises(H9SelectionError, match="raw_failure_no_observations"):
        estimate_h9_raw(adapted)


def test_adapter_rejects_runtime_subclasses() -> None:
    class ObservationSubclass(MetricObservationV2):
        pass

    class WindowSubclass(FrozenAssociationWindow):
        pass

    source = _observation(0, 0.0)
    observation_subclass = ObservationSubclass.from_mapping(source.to_mapping())
    window_subclass = WindowSubclass(
        dataset_id="dataset",
        clip="clip",
        camera_id="camera",
        measurement_id="measurement-001",
        frame_start=0,
        frame_end=8,
        tracker_id=7,
        component_id=2,
    )

    with pytest.raises(TypeError, match="exact MetricObservationV2"):
        adapt_metric_observation_v2(observation_subclass)
    with pytest.raises(TypeError, match="exact FrozenAssociationWindow"):
        adapt_h9_raw_window(window_subclass, [])
    with pytest.raises(TypeError, match="each observation"):
        adapt_h9_raw_window(_window(), [observation_subclass])


def test_excluded_v2_fields_do_not_change_raw_adapter_bytes() -> None:
    first = _observation(0, 0.0, excluded_seed=0)
    second = _observation(0, 0.0, excluded_seed=10)

    assert adapt_metric_observation_v2(first).to_mapping() == (
        adapt_metric_observation_v2(second).to_mapping()
    )


def test_adapter_reads_only_allowlisted_fields_and_filters_before_late_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = _motion_rows()
    outside = _observation(9, 0.5, lane_id="unknown")
    foreign_tracker = _observation(4, 0.2, tracker_id=99, lane_id="unknown")
    foreign_component = _observation(4, 0.2, component_id=99, lane_id="unknown")
    late_read_forbidden_ids = {id(outside), id(foreign_tracker), id(foreign_component)}
    forbidden_v2_fields = {
        "to_mapping",
        "class_id",
        "bbox_xyxy",
        "detection_confidence",
        "ground_contact_point_px",
        "ground_contact_source",
        "ground_contact_sigma_px",
        "world_covariance_m2",
        "auxiliary_velocity_mps",
        "auxiliary_velocity_covariance_m2ps2",
        "auxiliary_velocity_confidence",
    }
    late_fields = {"timestamp_s", "world_point_m", "lane_id"}
    original_v2_getattribute = MetricObservationV2.__getattribute__

    def guarded_v2_getattribute(self: MetricObservationV2, name: str) -> object:
        if name in forbidden_v2_fields:
            raise AssertionError(f"forbidden V2 read: {name}")
        if id(self) in late_read_forbidden_ids and name in late_fields:
            raise AssertionError(f"late V2 read before filter: {name}")
        return original_v2_getattribute(self, name)

    original_window_getattribute = FrozenAssociationWindow.__getattribute__

    def guarded_window_getattribute(
        self: FrozenAssociationWindow,
        name: str,
    ) -> object:
        if name in {"dataset_id", "clip", "camera_id"}:
            raise AssertionError(f"forbidden window read: {name}")
        return original_window_getattribute(self, name)

    monkeypatch.setattr(MetricObservationV2, "__getattribute__", guarded_v2_getattribute)
    monkeypatch.setattr(
        FrozenAssociationWindow,
        "__getattribute__",
        guarded_window_getattribute,
    )

    adapted = adapt_h9_raw_window(
        _window(),
        [outside, foreign_tracker, *selected, foreign_component],
    )

    assert len(adapted.observations) == 9


def test_adapter_to_kernel_yields_18_kmh_and_mixed_chart_fails() -> None:
    adapted = adapt_h9_raw_window(_window(), _motion_rows())

    assert estimate_h9_raw(adapted).raw_speed_kmh == pytest.approx(18.0)

    mixed = _motion_rows()
    mixed[-1] = _observation(8, 0.47, lane_id="2")
    with pytest.raises(H9SelectionError, match="raw_failure_projection_chart"):
        estimate_h9_raw(adapt_h9_raw_window(_window(), mixed))


def _hashes() -> dict[str, str]:
    return {field: f"{index:x}" * 64 for index, field in enumerate(_ARTIFACT_HASH_FIELDS, start=1)}


def _research_payload() -> tuple[dict[str, Any], dict[str, str]]:
    expected_hashes = _hashes()
    payload: dict[str, Any] = {
        "schema_version": 1,
        "receipt_kind": "utfpr_h9_research_gate_receipt_v1",
        "stage_id": "utfpr_h9_planar_vector_interval_ols_v1",
        "from_state": "research_draft",
        "to_state": "preregistration_frozen",
        "candidate_namespace": "utfpr_h9_planar_vector_interval_ols_v1",
        "primary_hypothesis": "h9_planar_vector_interval_ols_oof_affine_v1",
        "source_commit": "a" * 40,
        **expected_hashes,
        "review_ids": ["science-review", "boundary-review"],
        "review_outcomes": [
            {
                "review_id": "science-review",
                "scope": "scientific_contract",
                "outcome": "passed_zero_critical_zero_important",
            },
            {
                "review_id": "boundary-review",
                "scope": "data_boundary",
                "outcome": "resolved_zero_remaining_critical_or_important",
            },
        ],
        "implementation_and_synthetic_tests_allowed": True,
        "issued_at": "2026-07-23T22:23:42+08:00",
    }
    return payload, expected_hashes


def _implementation_inputs() -> tuple[
    str,
    dict[str, str],
    dict[str, tuple[str, ...]],
    tuple[str, ...],
]:
    return (
        "b" * 40,
        {
            "backend/a.py": "c" * 64,
            "backend/b.py": "d" * 64,
        },
        {
            "red_test_ids": ("red-adapter", "red-receipt"),
            "green_test_ids": ("green-adapter",),
            "relevant_regression_ids": ("kernel-regression",),
        },
        ("spec-review", "quality-review"),
    )


def _implementation_payload(
    research_receipt_sha256: str,
) -> tuple[
    dict[str, Any],
    str,
    dict[str, str],
    dict[str, tuple[str, ...]],
    tuple[str, ...],
]:
    code_commit, artifact_hashes, test_ids, review_ids = _implementation_inputs()
    payload: dict[str, Any] = {
        "schema_version": 1,
        "receipt_kind": "utfpr_h9_implementation_receipt_v1",
        "stage_id": "utfpr_h9_planar_vector_interval_ols_v1",
        "from_state": "preregistration_frozen",
        "to_state": "implementation_verified",
        "research_gate_receipt_sha256": research_receipt_sha256,
        "code_commit": code_commit,
        "red_test_ids": list(test_ids["red_test_ids"]),
        "green_test_ids": list(test_ids["green_test_ids"]),
        "relevant_regression_ids": list(test_ids["relevant_regression_ids"]),
        "review_ids": list(review_ids),
        "review_outcomes": [
            {
                "review_id": "spec-review",
                "scope": "specification",
                "outcome": "passed_zero_critical_zero_important",
            },
            {
                "review_id": "quality-review",
                "scope": "code_quality",
                "outcome": "resolved_zero_remaining_critical_or_important",
            },
        ],
        "artifact_hashes": dict(artifact_hashes),
        "set01_gt_blind_execution_allowed": True,
        "issued_at": "2026-07-24T01:02:03Z",
    }
    return payload, code_commit, artifact_hashes, test_ids, review_ids


def _sealed_bytes(payload: dict[str, Any]) -> bytes:
    unsigned = {key: value for key, value in payload.items() if key != "receipt_sha256"}
    sealed = {**unsigned, "receipt_sha256": canonical_hash(unsigned)}
    return json.dumps(
        sealed,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def test_research_receipt_verifies_exact_synthetic_bytes() -> None:
    payload, expected_hashes = _research_payload()

    verified = verify_research_gate_receipt(_sealed_bytes(payload), expected_hashes)

    assert verified["receipt_sha256"] == canonical_hash(payload)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.pop("source_commit"),
        lambda payload: payload.__setitem__("extra", True),
        lambda payload: payload.__setitem__("schema_version", True),
        lambda payload: payload.__setitem__("implementation_and_synthetic_tests_allowed", False),
        lambda payload: payload.__setitem__("issued_at", "2026-07-23T22:23:42"),
        lambda payload: payload.__setitem__("review_ids", []),
        lambda payload: payload.__setitem__("review_ids", ["science-review", "science-review"]),
        lambda payload: payload.__setitem__("review_outcomes", []),
        lambda payload: payload["review_outcomes"][0].__setitem__(
            "outcome", "unresolved_important"
        ),
        lambda payload: payload["review_outcomes"][0].__setitem__("extra", True),
        lambda payload: payload.__setitem__("literature_review_sha256", "f" * 64),
    ],
)
def test_research_receipt_rejects_schema_semantic_or_hash_drift(
    mutate: Callable[[dict[str, Any]], object],
) -> None:
    payload, expected_hashes = _research_payload()
    mutate(payload)

    with pytest.raises(H9ReceiptError):
        verify_research_gate_receipt(_sealed_bytes(payload), expected_hashes)


def test_receipt_json_parser_rejects_duplicate_nonfinite_and_self_hash_drift() -> None:
    _, expected_hashes = _research_payload()
    with pytest.raises(H9ReceiptError, match="duplicate"):
        verify_research_gate_receipt(
            b'{"schema_version":1,"schema_version":1}',
            expected_hashes,
        )
    for constant in (b"NaN", b"Infinity", b"-Infinity"):
        with pytest.raises(H9ReceiptError, match="numeric constant"):
            verify_research_gate_receipt(
                b'{"schema_version":' + constant + b"}",
                expected_hashes,
            )

    payload, _ = _research_payload()
    sealed = json.loads(_sealed_bytes(payload))
    sealed["receipt_sha256"] = "0" * 64
    with pytest.raises(H9ReceiptError, match="self hash"):
        verify_research_gate_receipt(
            json.dumps(sealed, separators=(",", ":")).encode(),
            expected_hashes,
        )


def test_implementation_receipt_verifies_exact_synthetic_bytes() -> None:
    research_hash = "e" * 64
    payload, code_commit, artifact_hashes, test_ids, review_ids = _implementation_payload(
        research_hash
    )

    verified = verify_implementation_receipt(
        _sealed_bytes(payload),
        research_hash,
        code_commit,
        artifact_hashes,
        test_ids,
        review_ids,
    )

    assert verified["code_commit"] == "b" * 40


@pytest.mark.parametrize(
    "reorder",
    [
        lambda payload: payload["red_test_ids"].reverse(),
        lambda payload: (
            payload["review_ids"].reverse(),
            payload["review_outcomes"].reverse(),
        ),
    ],
)
def test_implementation_receipt_rejects_test_or_review_id_reordering(
    reorder: Callable[[dict[str, Any]], object],
) -> None:
    research_hash = "e" * 64
    payload, code_commit, artifact_hashes, test_ids, review_ids = _implementation_payload(
        research_hash
    )
    reorder(payload)

    with pytest.raises(H9ReceiptError):
        verify_implementation_receipt(
            _sealed_bytes(payload),
            research_hash,
            code_commit,
            artifact_hashes,
            test_ids,
            review_ids,
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.__setitem__("research_gate_receipt_sha256", "0" * 64),
        lambda payload: payload.__setitem__("code_commit", "a" * 40),
        lambda payload: payload.__setitem__("code_commit", "B" * 40),
        lambda payload: payload["artifact_hashes"].__setitem__("backend/extra.py", "a" * 64),
        lambda payload: payload["artifact_hashes"].__setitem__("backend/a.py", "e" * 64),
        lambda payload: payload["artifact_hashes"].__setitem__("backend/a.py", "bad"),
        lambda payload: payload.__setitem__("artifact_hashes", []),
        lambda payload: payload.__setitem__("red_test_ids", []),
        lambda payload: payload.__setitem__("red_test_ids", ["wrong-red"]),
        lambda payload: payload.__setitem__("green_test_ids", ["green-adapter", "green-adapter"]),
        lambda payload: payload.__setitem__("review_ids", ["spec-review"]),
        lambda payload: payload["review_outcomes"][0].__setitem__("outcome", "unresolved_critical"),
        lambda payload: payload["review_outcomes"][0].__setitem__("extra", True),
        lambda payload: payload.__setitem__("set01_gt_blind_execution_allowed", False),
        lambda payload: payload.__setitem__("issued_at", "not-a-date"),
    ],
)
def test_implementation_receipt_rejects_chain_allowlist_or_review_drift(
    mutate: Callable[[dict[str, Any]], object],
) -> None:
    research_hash = "e" * 64
    payload, code_commit, artifact_hashes, test_ids, review_ids = _implementation_payload(
        research_hash
    )
    mutate(payload)

    with pytest.raises(H9ReceiptError):
        verify_implementation_receipt(
            _sealed_bytes(payload),
            research_hash,
            code_commit,
            artifact_hashes,
            test_ids,
            review_ids,
        )
