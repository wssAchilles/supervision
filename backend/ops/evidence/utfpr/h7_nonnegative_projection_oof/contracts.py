from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass
from typing import Any, cast

from ops.evidence.core import canonical_hash

H7_STAGE_ID = "utfpr_h7_nonnegative_projection_oof_v1"
H7_CANDIDATE_ID = "h7_nonnegative_projection_oof_v1"
FROZEN_LANE_UNIVERSE = ("1", "2", "3")
FIXED_DENOMINATOR = 72
PROJECTION_FORMULA = "max(0, signed_final_speed_kmh)"
SIGMA_FORMULA = "abs(signed_affine_slope) * raw_sigma_kmh"
CANONICAL_HASH_ALGORITHM = "canonical_json_sha256_v1"
REQUIRED_OUTPUT_FILES = (
    "manifest.json",
    "predictions.jsonl",
    "fold_calibrations.json",
    "interval_diagnostics.json",
    "point_metrics.json",
    "block_metrics.json",
    "stratified_metrics.json",
    "lineage_audit.json",
    "ledger.json",
    "structure_audit.json",
)


def canonical_output_hash(rows: Iterable[Mapping[str, Any] | Any]) -> str:
    """Hash rows in measurement-id order, independent of input iteration order."""
    normalized = [_jsonable(row) for row in rows]
    if any(not isinstance(row, Mapping) for row in normalized):
        raise TypeError("canonical output rows must serialize to mappings")
    ordered = sorted(normalized, key=lambda row: str(row.get("measurement_id", "")))
    ids = [str(row.get("measurement_id", "")) for row in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("canonical output rows contain duplicate measurement IDs")
    return canonical_hash(ordered)


def deterministic_output_hash(payloads: Mapping[str, Any]) -> str:
    return canonical_hash({name: _jsonable(payloads[name]) for name in sorted(payloads)})


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(cast(Any, value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value
