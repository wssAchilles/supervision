from __future__ import annotations

import hashlib
import json
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h9_planar_vector_ols.contracts import (
    H9RawPrediction,
    H9SelectionMetadataV1,
)
from ops.evidence.utfpr.h9_planar_vector_ols.folds import H9_COMMON_COHORT_COUNT
from ops.evidence.utfpr.h9_planar_vector_ols.receipts import (
    H9_CANDIDATE_NAMESPACE,
    H9_PRIMARY_HYPOTHESIS,
)
from ops.evidence.utfpr.tuning_run.artifact_io import load_json_mapping

H9_RAW_PREDICTION_FIELDS = frozenset(
    {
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
)
H9_SELECTION_FIELDS = frozenset(
    {
        "measurement_id",
        "tracker_id",
        "component_id",
        "frame_start",
        "frame_end",
        "selected_frame_indices",
        "selected_timestamps_s",
        "selected_observation_count",
        "selected_span_s",
        "maximum_source_frame_gap",
        "projection_chart_id",
        "selected_observations_hash",
        "structural_conditions_hash",
    }
)
H9_SELECTION_AUDIT_FIELDS = frozenset(
    {
        "schema_version",
        "stage_id",
        "candidate_id",
        "row_count",
        "measurement_ids_hash",
        "raw_predictions_sha256",
        "selection_records",
        "selection_records_hash",
    }
)
H9_SELECTION_AUDIT_RECORD_FIELDS = frozenset(
    {
        "measurement_id",
        "selection_hash",
        "selected_observations_hash",
        "projection_chart_id",
        "selected_observation_count",
        "selected_span_s",
        "maximum_source_frame_gap",
        "structural_conditions_hash",
    }
)

_LOWER_HEX = frozenset(string.hexdigits.lower())
_FORBIDDEN_KEYS = frozenset(
    {
        "truth_speed",
        "truth_speed_kmh",
        "gt_speed",
        "gt_speed_kmh",
        "lane_id",
        "world_covariance_m2",
        "covariance",
        "uncertainty",
        "profile",
        "auxiliary_velocity_mps",
        "auxiliary_velocity_kmh",
    }
)


class H9RawArtifactError(ValueError):
    """A successful H9 raw artifact violates its frozen byte contract."""


@dataclass(frozen=True, slots=True)
class H9RawArtifacts:
    raw_predictions_bytes: bytes
    selection_audit_bytes: bytes
    raw_predictions_sha256: str
    selection_audit_sha256: str

    def __post_init__(self) -> None:
        if type(self.raw_predictions_bytes) is not bytes:
            raise H9RawArtifactError("raw_predictions_bytes must be exact bytes")
        if type(self.selection_audit_bytes) is not bytes:
            raise H9RawArtifactError("selection_audit_bytes must be exact bytes")
        raw_hash = _require_sha256(
            self.raw_predictions_sha256,
            "raw_predictions_sha256",
        )
        audit_hash = _require_sha256(
            self.selection_audit_sha256,
            "selection_audit_sha256",
        )
        if _sha256(self.raw_predictions_bytes) != raw_hash:
            raise H9RawArtifactError("raw prediction bytes do not match their SHA256")
        if _sha256(self.selection_audit_bytes) != audit_hash:
            raise H9RawArtifactError("selection audit bytes do not match their SHA256")
        audit = _load_mapping(self.selection_audit_bytes, "H9 selection audit")
        if _canonical_json_bytes(audit) != self.selection_audit_bytes:
            raise H9RawArtifactError("selection audit bytes are not canonical")
        claimed_raw_hash = _require_sha256(
            audit.get("raw_predictions_sha256"),
            "selection_audit.raw_predictions_sha256",
        )
        if claimed_raw_hash != raw_hash:
            raise H9RawArtifactError("selection audit does not bind raw prediction bytes")

    @property
    def selection_audit_mapping(self) -> dict[str, object]:
        """Return a fresh parsed copy; canonical audit bytes remain authoritative."""

        return _load_mapping(self.selection_audit_bytes, "H9 selection audit")


def build_h9_raw_artifacts(
    predictions: Sequence[H9RawPrediction],
    frozen_measurement_ids: Sequence[str],
    *,
    expected_measurement_ids_hash: str,
) -> H9RawArtifacts:
    """Build canonical success-only raw artifacts in measurement-ID order."""

    expected_hash = _validate_frozen_ids(
        frozen_measurement_ids,
        expected_measurement_ids_hash,
    )
    if isinstance(predictions, (str, bytes)) or not isinstance(predictions, Sequence):
        raise H9RawArtifactError("predictions must be a sequence")
    rows = tuple(predictions)
    if len(rows) != H9_COMMON_COHORT_COUNT:
        raise H9RawArtifactError(
            f"raw artifacts require exactly {H9_COMMON_COHORT_COUNT} predictions"
        )
    if any(type(row) is not H9RawPrediction for row in rows):
        raise H9RawArtifactError("predictions must contain exact H9RawPrediction values")
    ids = tuple(row.measurement_id for row in rows)
    if len(ids) != len(set(ids)):
        raise H9RawArtifactError("raw prediction measurement IDs must be unique")
    if set(ids) != set(frozen_measurement_ids):
        raise H9RawArtifactError("raw prediction IDs do not equal the frozen cohort")

    ordered = tuple(sorted(rows, key=lambda row: row.measurement_id))
    raw_bytes = b"".join(_canonical_json_line(row.to_mapping()) for row in ordered)
    raw_hash = _sha256(raw_bytes)
    records = [_selection_audit_record(row) for row in ordered]
    audit: dict[str, object] = {
        "schema_version": 1,
        "stage_id": H9_CANDIDATE_NAMESPACE,
        "candidate_id": H9_PRIMARY_HYPOTHESIS,
        "row_count": H9_COMMON_COHORT_COUNT,
        "measurement_ids_hash": expected_hash,
        "raw_predictions_sha256": raw_hash,
        "selection_records": records,
        "selection_records_hash": canonical_hash(records),
    }
    audit_bytes = _canonical_json_bytes(audit)
    result = H9RawArtifacts(
        raw_predictions_bytes=raw_bytes,
        selection_audit_bytes=audit_bytes,
        raw_predictions_sha256=raw_hash,
        selection_audit_sha256=_sha256(audit_bytes),
    )
    verify_h9_raw_artifacts(
        result.raw_predictions_bytes,
        result.selection_audit_bytes,
        frozen_measurement_ids,
        expected_measurement_ids_hash=expected_hash,
    )
    return result


def verify_h9_raw_artifacts(
    raw_predictions_bytes: bytes,
    selection_audit_bytes: bytes,
    frozen_measurement_ids: Sequence[str],
    *,
    expected_measurement_ids_hash: str,
) -> tuple[H9RawPrediction, ...]:
    """Strictly parse and cross-check both canonical H9 raw artifacts."""

    expected_hash = _validate_frozen_ids(
        frozen_measurement_ids,
        expected_measurement_ids_hash,
    )
    if type(raw_predictions_bytes) is not bytes:
        raise H9RawArtifactError("raw_predictions_bytes must be exact bytes")
    if type(selection_audit_bytes) is not bytes:
        raise H9RawArtifactError("selection_audit_bytes must be exact bytes")
    if not raw_predictions_bytes.endswith(b"\n"):
        raise H9RawArtifactError("raw predictions must end with one newline per row")
    lines = raw_predictions_bytes.splitlines(keepends=True)
    if len(lines) != H9_COMMON_COHORT_COUNT or any(
        not line.endswith(b"\n") or line == b"\n" for line in lines
    ):
        raise H9RawArtifactError(
            f"raw predictions must contain exactly {H9_COMMON_COHORT_COUNT} JSON lines"
        )

    predictions: list[H9RawPrediction] = []
    for index, line in enumerate(lines):
        payload = _load_mapping(line[:-1], f"H9 raw prediction line {index}")
        _reject_forbidden_keys(payload)
        prediction = _parse_prediction(payload)
        if _canonical_json_line(prediction.to_mapping()) != line:
            raise H9RawArtifactError("raw prediction line is not canonical")
        predictions.append(prediction)

    ids = tuple(row.measurement_id for row in predictions)
    if ids != tuple(sorted(ids)):
        raise H9RawArtifactError("raw predictions are not ordered by measurement_id")
    if len(ids) != len(set(ids)) or set(ids) != set(frozen_measurement_ids):
        raise H9RawArtifactError("raw prediction IDs do not equal the frozen cohort")

    audit = _load_mapping(selection_audit_bytes, "H9 selection audit")
    _reject_forbidden_keys(audit)
    _require_exact_keys(audit, H9_SELECTION_AUDIT_FIELDS, "selection audit")
    _require_literal(audit, "schema_version", 1)
    _require_literal(audit, "stage_id", H9_CANDIDATE_NAMESPACE)
    _require_literal(audit, "candidate_id", H9_PRIMARY_HYPOTHESIS)
    _require_literal(audit, "row_count", H9_COMMON_COHORT_COUNT)
    if _require_sha256(audit["measurement_ids_hash"], "measurement_ids_hash") != expected_hash:
        raise H9RawArtifactError("selection audit measurement ID hash drifted")
    raw_hash = _sha256(raw_predictions_bytes)
    if _require_sha256(audit["raw_predictions_sha256"], "raw_predictions_sha256") != raw_hash:
        raise H9RawArtifactError("selection audit raw prediction SHA256 drifted")

    records_value = audit["selection_records"]
    if type(records_value) is not list:
        raise H9RawArtifactError("selection_records must be an exact list")
    records = cast(list[object], records_value)
    expected_records = [_selection_audit_record(row) for row in predictions]
    if _canonical_json(records) != _canonical_json(expected_records):
        raise H9RawArtifactError("selection audit records drifted from raw predictions")
    if _require_sha256(
        audit["selection_records_hash"],
        "selection_records_hash",
    ) != canonical_hash(expected_records):
        raise H9RawArtifactError("selection_records_hash drifted")
    if _canonical_json_bytes(audit) != selection_audit_bytes:
        raise H9RawArtifactError("selection audit is not canonical")
    return tuple(predictions)


def _parse_prediction(payload: Mapping[str, object]) -> H9RawPrediction:
    _require_exact_keys(payload, H9_RAW_PREDICTION_FIELDS, "raw prediction")
    selection_value = payload["selection"]
    if not isinstance(selection_value, Mapping):
        raise H9RawArtifactError("selection must be a mapping")
    selection = cast(Mapping[str, object], selection_value)
    _require_exact_keys(selection, H9_SELECTION_FIELDS, "selection")
    frames = _exact_list(selection["selected_frame_indices"], "selected_frame_indices")
    timestamps = _exact_list(
        selection["selected_timestamps_s"],
        "selected_timestamps_s",
    )
    try:
        metadata = H9SelectionMetadataV1(
            measurement_id=cast(str, selection["measurement_id"]),
            tracker_id=cast(int, selection["tracker_id"]),
            component_id=cast(int, selection["component_id"]),
            frame_start=cast(int, selection["frame_start"]),
            frame_end=cast(int, selection["frame_end"]),
            selected_frame_indices=tuple(cast(list[int], frames)),
            selected_timestamps_s=tuple(cast(list[float], timestamps)),
            selected_observation_count=cast(int, selection["selected_observation_count"]),
            selected_span_s=cast(float, selection["selected_span_s"]),
            maximum_source_frame_gap=cast(
                int,
                selection["maximum_source_frame_gap"],
            ),
            projection_chart_id=cast(str, selection["projection_chart_id"]),
            selected_observations_hash=cast(
                str,
                selection["selected_observations_hash"],
            ),
            structural_conditions_hash=cast(
                str,
                selection["structural_conditions_hash"],
            ),
        )
        return H9RawPrediction(
            measurement_id=cast(str, payload["measurement_id"]),
            tracker_id=cast(int, payload["tracker_id"]),
            component_id=cast(int, payload["component_id"]),
            frame_start=cast(int, payload["frame_start"]),
            frame_end=cast(int, payload["frame_end"]),
            beta_x_mps=cast(float, payload["beta_x_mps"]),
            beta_y_mps=cast(float, payload["beta_y_mps"]),
            raw_speed_kmh=cast(float, payload["raw_speed_kmh"]),
            selection_hash=cast(str, payload["selection_hash"]),
            selection=metadata,
        )
    except (TypeError, ValueError) as exc:
        raise H9RawArtifactError(str(exc)) from exc


def _selection_audit_record(prediction: H9RawPrediction) -> dict[str, object]:
    selection = prediction.selection
    return {
        "measurement_id": prediction.measurement_id,
        "selection_hash": prediction.selection_hash,
        "selected_observations_hash": selection.selected_observations_hash,
        "projection_chart_id": selection.projection_chart_id,
        "selected_observation_count": selection.selected_observation_count,
        "selected_span_s": selection.selected_span_s,
        "maximum_source_frame_gap": selection.maximum_source_frame_gap,
        "structural_conditions_hash": selection.structural_conditions_hash,
    }


def _validate_frozen_ids(
    frozen_measurement_ids: Sequence[str],
    expected_measurement_ids_hash: str,
) -> str:
    expected_hash = _require_sha256(
        expected_measurement_ids_hash,
        "expected_measurement_ids_hash",
    )
    if isinstance(frozen_measurement_ids, (str, bytes)) or not isinstance(
        frozen_measurement_ids,
        Sequence,
    ):
        raise H9RawArtifactError("frozen_measurement_ids must be a sequence")
    ids = tuple(frozen_measurement_ids)
    if len(ids) != H9_COMMON_COHORT_COUNT:
        raise H9RawArtifactError(f"frozen cohort must contain exactly {H9_COMMON_COHORT_COUNT} IDs")
    if any(type(value) is not str or not value for value in ids):
        raise H9RawArtifactError("frozen measurement IDs must be nonempty exact strings")
    if len(ids) != len(set(ids)):
        raise H9RawArtifactError("frozen measurement IDs must be unique")
    if canonical_hash(list(ids)) != expected_hash:
        raise H9RawArtifactError("frozen measurement ID hash drifted")
    return expected_hash


def _load_mapping(source: bytes, label: str) -> dict[str, object]:
    try:
        return load_json_mapping(source, label)
    except ValueError as exc:
        raise H9RawArtifactError(str(exc)) from exc


def _reject_forbidden_keys(value: object) -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if key in _FORBIDDEN_KEYS:
                raise H9RawArtifactError(f"forbidden H9 raw artifact field: {key}")
            _reject_forbidden_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            _reject_forbidden_keys(nested)


def _exact_list(value: object, label: str) -> list[object]:
    if type(value) is not list:
        raise H9RawArtifactError(f"{label} must be an exact list")
    return cast(list[object], value)


def _require_exact_keys(
    mapping: Mapping[str, object],
    expected: frozenset[str],
    label: str,
) -> None:
    if any(type(key) is not str for key in mapping) or set(mapping) != expected:
        raise H9RawArtifactError(f"{label} has missing or extra fields")


def _require_literal(mapping: Mapping[str, object], field: str, expected: object) -> None:
    actual = mapping[field]
    if type(actual) is not type(expected) or actual != expected:
        raise H9RawArtifactError(f"{field} does not match the frozen value")


def _require_sha256(value: object, label: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise H9RawArtifactError(f"{label} must be a lowercase SHA256")
    text = cast(str, value)
    if any(character not in _LOWER_HEX for character in text):
        raise H9RawArtifactError(f"{label} must be a lowercase SHA256")
    return text


def _canonical_json_line(value: object) -> bytes:
    return _canonical_json(value).encode("utf-8") + b"\n"


def _canonical_json_bytes(value: object) -> bytes:
    return _canonical_json(value).encode("utf-8") + b"\n"


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise H9RawArtifactError("artifact is not canonical JSON") from exc


def _sha256(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()
