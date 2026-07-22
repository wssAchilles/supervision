"""Static-only provenance, inventory, and audit for TUMTraf axial heading v3."""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType, ModuleType
from typing import Any, Literal

import numpy as np
import yaml

from ops.evidence.tumtraf_external_validation.axial_heading import canonical_json_bytes
from ops.evidence.tumtraf_external_validation.contracts import _UniqueKeyLoader
from ops.evidence.tumtraf_external_validation.preflight import (
    _strict_json_mapping as _existing_strict_json_mapping,
)

_STAGE_ID = "tumtraf_r2_official_hd_map_axial_interpolation_v3"
_CANDIDATE_ID = _STAGE_ID
_CONFIG_PATH = PurePosixPath("data/tests/tumtraf_r2_official_hd_map_axial_interpolation_v3.yaml")
_CONFIG_SHA256 = "026a126ae23308f06e5e2f929f32829c764264b39feaebfa4de93e5a9ae5763b"
_LITERATURE_PATH = PurePosixPath(
    "docs/superpowers/evidence/tumtraf_r2_official_hd_map_axial_interpolation_v3/literature_review.md"
)
_LITERATURE_SHA256 = "a2e673b45f60883043d72e81c152c954a83857b27196dbf83502967a557bcc31"
_MATRIX_PATH = PurePosixPath(
    "docs/superpowers/evidence/tumtraf_r2_official_hd_map_axial_interpolation_v3/idea_to_code_matrix.md"
)
_MATRIX_SHA256 = "a9c95b84e08d72c101c256454aca423949ce6949d9e1732e54498707568765f3"
_PREREGISTRATION_PATH = PurePosixPath(
    "docs/superpowers/evidence/tumtraf_r2_official_hd_map_axial_interpolation_v3/preregistration.yaml"
)
_PREREGISTRATION_SHA256 = "75c4d11cf6051c74c760a7c0d97f64381e6d52a9fa7e3e18d11cfc12685f0717"
_RESEARCH_RECEIPT_PATH = PurePosixPath(
    "data/tests/tumtraf_r2_official_hd_map_axial_interpolation_research_gate_receipt_v3.json"
)
_RESEARCH_RECEIPT_SHA256 = "68fe940e8a404460ceb1824b3cfbffb56067ba56d6a94cb2e176caa8b6298227"
_REVIEWED_ARTIFACT_COMMIT = "bf9307080869ee586e874a089b3cc5c89b20759f"
_IMPLEMENTATION_BASE_COMMIT = "4167d73eb577834a0950779915033d395678116b"
_V2_INVALIDATION_PATH = PurePosixPath(
    "data/tests/tumtraf_r2_official_hd_map_axial_interpolation_research_gate_invalidation_v2.json"
)
_V2_INVALIDATION_SHA256 = "628f11da245c3d1524b34ace1b245f8cb5890b30162ab4f86a14bf65cef5df11"
_GEOMETRY_RECEIPT_PATH = PurePosixPath(
    "data/tests/tumtraf_r2_official_hd_map_axial_geometry_inventory_v3.json"
)
_PINNED_DEV_KIT_COMMIT = "efa1963dd64277ac9de9251e449bdc1f47e765b1"
_STATIC_FILES = MappingProxyType(
    {
        "map_code": (
            PurePosixPath("src/map/hd_map.py"),
            "41030479d4199de3487fee15b7235098e561a8e20be3500e53cbf47a4225e7cc",
        ),
        "map_archive": (
            PurePosixPath("src/map/map.zip"),
            "08a90aee654aadcdca6b60e3876aaa55b1130d0502d92c1517ccec6b1497db91",
        ),
        "south1_calibration": (
            PurePosixPath("calib/s110_camera_basler_south1_8mm.json"),
            "39aff2b1716e9bd22bbc6fcac94aadfd45144243e5860b47eb68aebb78dc8f1a",
        ),
        "south2_calibration": (
            PurePosixPath("calib/s110_camera_basler_south2_8mm.json"),
            "2de9d5f7a859e71448a05693a1666275206a04bdfe81eb6cc81dc3f3ddb0bab5",
        ),
    }
)
_EXECUTABLE_MODULES = MappingProxyType(
    {
        "src.utils.detection": (
            PurePosixPath("src/utils/detection.py"),
            "91d5ce04d5278ee68394c437b363d9f838a84c93",
            17_747,
        ),
        "src.utils.perspective": (
            PurePosixPath("src/utils/perspective.py"),
            "134b6f8619623d8fcb67dc32bce1cd491c55e50f",
            10_645,
        ),
        "src.map.hd_map": (
            PurePosixPath("src/map/hd_map.py"),
            "6629a994a67efe01b911aa7ea05ccca579d545e3",
            16_747,
        ),
    }
)
_LANE_SAMPLES_SHA256 = "c0bcee6c52a5e8256d89ac27fe30a03c8680c9e05752d7dd1e25a6995cce3ecd"
_LANE_SAMPLES_SIZE = 47_960_649
_EXPECTED_TRIANGLE_COUNTS = MappingProxyType({"south1": 5030, "south2": 8594})
_GRID_RESOLUTION_M = 0.1
_MAX_CAMERA_DISTANCE_M = 200.0

TriangleState = Literal["rendered", "degenerate", "empty_grid_intersection", "nonfinite"]
RawState = Literal["outside_triangle", "defined", "degenerate_triangle", "nonfinite"]


@dataclass(frozen=True, order=True)
class TriangleRowId:
    camera_id: str
    road_id: int
    lane_section_s: float
    strip_index: int
    triangle_index: int

    def values(self) -> tuple[object, ...]:
        return (
            self.camera_id,
            self.road_id,
            self.lane_section_s,
            self.strip_index,
            self.triangle_index,
        )


@dataclass(frozen=True, order=True)
class RawRowId:
    triangle: TriangleRowId
    grid_x: int
    grid_y: int

    def values(self) -> tuple[object, ...]:
        return (*self.triangle.values(), self.grid_x, self.grid_y)


@dataclass(frozen=True, order=True)
class OccupiedCellRowId:
    camera_id: str
    road_id: int
    grid_x: int
    grid_y: int

    def values(self) -> tuple[object, ...]:
        return (self.camera_id, self.road_id, self.grid_x, self.grid_y)


@dataclass(frozen=True, order=True)
class LookupRowId:
    camera_id: str
    road_id: int
    center_grid_x: int
    center_grid_y: int

    def values(self) -> tuple[object, ...]:
        return (self.camera_id, self.road_id, self.center_grid_x, self.center_grid_y)


@dataclass(frozen=True)
class TriangleGeometry:
    camera_id: str
    road_id: int
    lane_section_s: float
    strip_index: int
    triangle_index: int
    vertices_m: tuple[tuple[float, float], ...]
    grid_extent: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id:
            raise ValueError("camera_id must be non-empty")
        if isinstance(self.road_id, bool) or not isinstance(self.road_id, int):
            raise ValueError("road_id must be an integer")
        if isinstance(self.lane_section_s, bool) or not isinstance(
            self.lane_section_s, (int, float)
        ):
            raise ValueError("lane_section_s must be numeric")
        for name in ("strip_index", "triangle_index"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if len(self.vertices_m) != 3 or any(len(vertex) != 2 for vertex in self.vertices_m):
            raise ValueError("vertices_m must contain three 2D vertices")
        if self.grid_extent is not None and (
            len(self.grid_extent) != 4
            or any(
                isinstance(value, bool) or not isinstance(value, int) for value in self.grid_extent
            )
        ):
            raise ValueError("grid_extent must contain four integer indices")

    @property
    def row_id(self) -> TriangleRowId:
        return TriangleRowId(
            self.camera_id,
            self.road_id,
            float(self.lane_section_s),
            self.strip_index,
            self.triangle_index,
        )


@dataclass(frozen=True)
class TriangleInventoryRow:
    row_id: TriangleRowId
    state: TriangleState


@dataclass(frozen=True)
class RawInventoryRow:
    row_id: RawRowId
    point_m: tuple[float, float]
    state: RawState
    barycentric_weights: tuple[float, float, float] | None


@dataclass(frozen=True)
class OccupiedCellInventoryRow:
    row_id: OccupiedCellRowId


@dataclass(frozen=True)
class LookupInventoryRow:
    row_id: LookupRowId
    stencil_cells: tuple[tuple[int, int], ...]

    @property
    def center_grid(self) -> tuple[int, int]:
        return (self.row_id.center_grid_x, self.row_id.center_grid_y)


@dataclass(frozen=True)
class GeometryInventory:
    triangle_rows: tuple[TriangleInventoryRow, ...]
    raw_rows: tuple[RawInventoryRow, ...]
    occupied_cell_rows: tuple[OccupiedCellInventoryRow, ...]
    lookup_rows: tuple[LookupInventoryRow, ...]
    identity_hashes: Mapping[str, str]
    per_camera_counts: Mapping[str, Mapping[str, int]]
    per_camera_hashes: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class _InventorySummary:
    identity_hashes: Mapping[str, str]
    pooled_counts: Mapping[str, int]
    per_camera_counts: Mapping[str, Mapping[str, int]]
    per_camera_hashes: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class _ResearchGate:
    stage_id: str
    candidate_id: str
    config_sha256: str
    preregistration_sha256: str
    research_gate_receipt_sha256: str
    v2_invalidation_receipt_sha256: str
    implementation_authorized: bool
    geometry_preflight_authorized: bool
    static_candidate_run_authorized: bool
    dynamic_reference_access_authorized: bool


@dataclass(frozen=True)
class _VerifiedStaticInputs:
    root: Path
    paths: Mapping[str, Path]


@dataclass(frozen=True)
class _OfficialScene:
    triangles: tuple[TriangleGeometry, ...]
    camera_grid_bounds: Mapping[str, tuple[int, int, int, int]]
    camera_grid_origin_m: Mapping[str, tuple[float, float]]
    loaded_section_count: int
    structural_strip_count: int
    grid_extents_m: Mapping[str, tuple[float, float, float, float]]


def _strict_yaml_mapping(source: bytes, label: str) -> dict[str, object]:
    try:
        value = yaml.load(source.decode("utf-8"), Loader=_UniqueKeyLoader)
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid {label} YAML") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a YAML mapping")
    return value


def _strict_json_mapping(source: bytes, label: str) -> dict[str, object]:
    return _existing_strict_json_mapping(source, label)


def _sha256(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def _repo_path(repo_root: Path, relative: PurePosixPath, label: str) -> Path:
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError(f"{label} path must be a normalized repository-relative path")
    root = repo_root.absolute()
    path = root.joinpath(*relative.parts)
    _reject_symlink_path(root, path, label)
    return path


def _reject_symlink_path(root: Path, path: Path, label: str) -> None:
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} path must be inside its fixed root") from exc
    current = root
    if current.is_symlink():
        raise ValueError(f"{label} path cannot contain symbolic links")
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"{label} path cannot contain symbolic links")


def _read_fixed_file(repo_root: Path, relative: PurePosixPath, label: str) -> bytes:
    path = _repo_path(repo_root, relative, label)
    if not path.is_file():
        raise ValueError(f"{label} must be a regular file")
    return path.read_bytes()


def _require_hash(source: bytes, expected: str, label: str) -> None:
    if _sha256(source) != expected:
        raise ValueError(f"{label} SHA256 differs from the frozen contract")


def _require_exact_fields(value: object, fields: set[str], label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"{label} fields differ from the frozen schema")
    return value


def _load_research_gate(repo_root: Path) -> _ResearchGate:
    config_source = _read_fixed_file(repo_root, _CONFIG_PATH, "axial config")
    _require_hash(config_source, _CONFIG_SHA256, "axial config")
    config = _strict_yaml_mapping(config_source, "axial config")
    _require_exact_fields(
        config,
        {
            "schema_version",
            "stage_id",
            "candidate_namespace",
            "candidate_id",
            "superseded_stage",
            "official_static_inputs",
            "geometry_contract",
            "denominator_contract",
            "terminal_state_contract",
            "fixed_metrics",
            "axial_contract",
            "lookup_contract",
            "provenance_contract",
            "authorization",
        },
        "axial config",
    )
    if (
        config.get("schema_version") != 1
        or config.get("stage_id") != _STAGE_ID
        or config.get("candidate_namespace") != _STAGE_ID
        or config.get("candidate_id") != _CANDIDATE_ID
    ):
        raise ValueError("axial config identity differs from the frozen contract")
    superseded = _require_exact_fields(
        config.get("superseded_stage"),
        {"stage_id", "invalidation_receipt_path", "invalidation_receipt_sha256"},
        "superseded stage",
    )
    if (
        superseded.get("stage_id") != "tumtraf_r2_official_hd_map_axial_interpolation_v2"
        or superseded.get("invalidation_receipt_path") != str(_V2_INVALIDATION_PATH)
        or superseded.get("invalidation_receipt_sha256") != _V2_INVALIDATION_SHA256
    ):
        raise ValueError("superseded v2 stage differs from the frozen contract")
    authorization = _require_exact_fields(
        config.get("authorization"),
        {
            "implementation_requires_approved_research_gate_receipt",
            "renderer_requires_frozen_geometry_inventory_receipt",
            "static_candidate_run_authorized",
            "phase_a_authorized",
            "phase_b_authorized",
            "dynamic_reference_access_authorized",
        },
        "axial authorization",
    )
    if (
        authorization.get("implementation_requires_approved_research_gate_receipt") is not True
        or authorization.get("renderer_requires_frozen_geometry_inventory_receipt") is not True
        or authorization.get("static_candidate_run_authorized") is not False
        or authorization.get("phase_a_authorized") is not False
        or authorization.get("phase_b_authorized") is not False
        or authorization.get("dynamic_reference_access_authorized") is not False
    ):
        raise ValueError("axial authorization differs from the frozen static scope")

    invalidation_source = _read_fixed_file(
        repo_root, _V2_INVALIDATION_PATH, "v2 invalidation receipt"
    )
    _require_hash(invalidation_source, _V2_INVALIDATION_SHA256, "v2 invalidation receipt")
    invalidation = _strict_json_mapping(invalidation_source, "v2 invalidation receipt")
    _require_exact_fields(
        invalidation,
        {
            "schema_version",
            "artifact_kind",
            "receipt_id",
            "stage_id",
            "adjudicated_at",
            "source_commit",
            "review_status",
            "stage_status",
            "authorization_override",
            "research_artifacts",
            "implementation_artifacts",
            "trigger",
            "research_gate_basis",
            "disposition",
            "data_boundary",
        },
        "v2 invalidation receipt",
    )
    override = _require_exact_fields(
        invalidation.get("authorization_override"),
        {
            "supersedes",
            "revokes_prior_implementation_authorization",
            "effective_authorization",
        },
        "v2 invalidation authorization override",
    )
    disposition = _require_exact_fields(
        invalidation.get("disposition"),
        {
            "implementation_authorized",
            "geometry_receipt_authorized",
            "static_candidate_run_authorized",
            "phase_a_authorized",
            "phase_b_authorized",
            "dynamic_reference_access_authorized",
            "same_namespace_rerun_authorized",
            "retained_winner",
            "required_next_step",
        },
        "v2 invalidation disposition",
    )
    revoked_fields = (
        "implementation_authorized",
        "geometry_receipt_authorized",
        "static_candidate_run_authorized",
        "phase_a_authorized",
        "phase_b_authorized",
        "dynamic_reference_access_authorized",
        "same_namespace_rerun_authorized",
    )
    if (
        invalidation.get("schema_version") != 1
        or invalidation.get("artifact_kind") != "tumtraf_algorithm_stage_research_gate_invalidation"
        or invalidation.get("stage_id") != "tumtraf_r2_official_hd_map_axial_interpolation_v2"
        or invalidation.get("stage_status") != "invalidated_before_geometry_preflight"
        or invalidation.get("review_status") != "failed_after_forbidden_path_open_attempt"
        or override.get("supersedes")
        != "data/tests/tumtraf_r2_official_hd_map_axial_interpolation_research_gate_receipt_v2.json"
        or override.get("revokes_prior_implementation_authorization") is not True
        or override.get("effective_authorization")
        != "all_v2_implementation_and_geometry_preflight_permissions_false"
        or any(disposition.get(field) is not False for field in revoked_fields)
        or disposition.get("retained_winner") != "interval_ols_stage_isolated"
    ):
        raise ValueError("v2 invalidation receipt does not revoke the superseded stage")

    preregistration_source = _read_fixed_file(repo_root, _PREREGISTRATION_PATH, "preregistration")
    _require_hash(preregistration_source, _PREREGISTRATION_SHA256, "preregistration")
    preregistration = _strict_yaml_mapping(preregistration_source, "preregistration")
    if (
        preregistration.get("stage_id") != _STAGE_ID
        or preregistration.get("candidate_namespace") != _STAGE_ID
        or preregistration.get("status")
        != "research_gate_approved_implementation_and_geometry_preflight_only"
        or preregistration.get("implementation_authorized") is not True
        or preregistration.get("geometry_only_inventory_preflight_authorized") is not True
        or preregistration.get("static_candidate_run_authorized") is not False
        or preregistration.get("phase_a_authorized") is not False
        or preregistration.get("phase_b_authorized") is not False
        or preregistration.get("dynamic_reference_access_authorized") is not False
    ):
        raise ValueError("preregistration is not approved for the frozen static scope")
    research_artifacts = _require_exact_fields(
        preregistration.get("research_artifacts"),
        {
            "literature_review_path",
            "literature_review_sha256",
            "idea_to_code_matrix_path",
            "idea_to_code_matrix_sha256",
            "preregistration_sha256",
            "frozen",
            "review_status",
        },
        "preregistered research artifacts",
    )
    if (
        research_artifacts.get("literature_review_path") != str(_LITERATURE_PATH)
        or research_artifacts.get("literature_review_sha256") != _LITERATURE_SHA256
        or research_artifacts.get("idea_to_code_matrix_path") != str(_MATRIX_PATH)
        or research_artifacts.get("idea_to_code_matrix_sha256") != _MATRIX_SHA256
        or research_artifacts.get("preregistration_sha256") != "recorded_in_research_gate_receipt"
        or research_artifacts.get("frozen") is not True
        or research_artifacts.get("review_status") != "approved_after_targeted_rereview"
    ):
        raise ValueError("preregistered research artifacts are not frozen")
    prereg_gate = preregistration.get("research_gate")
    if not isinstance(prereg_gate, Mapping):
        raise ValueError("preregistered research gate must be a mapping")
    prereg_reviews = prereg_gate.get("reviews")
    expected_review_kinds = (
        "specification_and_contract",
        "statistical_and_mathematical",
        "source_and_license",
        "data_boundary_and_provenance",
    )
    if (
        prereg_gate.get("review_status") != "approved_after_targeted_rereview"
        or prereg_gate.get("approved_artifact_commit") != "recorded_in_research_gate_receipt"
        or not isinstance(prereg_reviews, list)
        or tuple(review.get("review_kind") for review in prereg_reviews) != expected_review_kinds
    ):
        raise ValueError("preregistered independent reviews differ from the frozen contract")
    for review in prereg_reviews:
        review_fields = _require_exact_fields(
            review,
            {"review_kind", "status", "critical_findings", "important_findings"},
            "preregistered independent review",
        )
        if (
            review_fields.get("status") != "passed_after_targeted_rereview"
            or review_fields.get("critical_findings") != 0
            or review_fields.get("important_findings") != 0
        ):
            raise ValueError("preregistered independent review did not pass")
    prereg_authorization = _require_exact_fields(
        prereg_gate.get("authorization_scope"),
        {
            "code_implementation",
            "geometry_only_inventory_preflight",
            "renderer_static_candidate_run",
            "phase_a_or_phase_b",
            "dynamic_or_reference_access",
        },
        "preregistered authorization scope",
    )
    if prereg_authorization != {
        "code_implementation": True,
        "geometry_only_inventory_preflight": True,
        "renderer_static_candidate_run": False,
        "phase_a_or_phase_b": False,
        "dynamic_or_reference_access": False,
    }:
        raise ValueError("preregistered authorization scope differs from the frozen contract")

    receipt_source = _read_fixed_file(repo_root, _RESEARCH_RECEIPT_PATH, "research gate receipt")
    _require_hash(receipt_source, _RESEARCH_RECEIPT_SHA256, "research gate receipt")
    receipt = _strict_json_mapping(receipt_source, "research gate receipt")
    _require_exact_fields(
        receipt,
        {
            "schema_version",
            "artifact_kind",
            "receipt_id",
            "stage_id",
            "adjudicated_at",
            "reviewed_artifact_commit",
            "implementation_base_commit",
            "official_dev_kit_commit",
            "review_status",
            "reviewed_artifacts",
            "v2_invalidation",
            "approved_status_update",
            "independent_reviews",
            "authorization",
            "next_gate",
            "data_boundary",
            "retained_winner",
        },
        "research gate receipt",
    )
    receipt_authorization = _require_exact_fields(
        receipt.get("authorization"),
        {
            "implementation_authorized",
            "geometry_only_inventory_preflight_authorized",
            "static_candidate_run_authorized",
            "phase_a_authorized",
            "phase_b_authorized",
            "dynamic_reference_access_authorized",
        },
        "research gate authorization",
    )
    if (
        receipt.get("schema_version") != 1
        or receipt.get("artifact_kind") != "tumtraf_algorithm_stage_research_gate_receipt"
        or receipt.get("stage_id") != _STAGE_ID
        or receipt.get("reviewed_artifact_commit") != _REVIEWED_ARTIFACT_COMMIT
        or receipt.get("implementation_base_commit") != _IMPLEMENTATION_BASE_COMMIT
        or receipt.get("official_dev_kit_commit") != _PINNED_DEV_KIT_COMMIT
        or receipt.get("review_status") != "approved_after_targeted_rereview"
        or receipt_authorization.get("implementation_authorized") is not True
        or receipt_authorization.get("geometry_only_inventory_preflight_authorized") is not True
        or receipt_authorization.get("static_candidate_run_authorized") is not False
        or receipt_authorization.get("phase_a_authorized") is not False
        or receipt_authorization.get("phase_b_authorized") is not False
        or receipt_authorization.get("dynamic_reference_access_authorized") is not False
    ):
        raise ValueError("research gate receipt does not authorize the frozen static scope")
    literature_source = _read_fixed_file(repo_root, _LITERATURE_PATH, "literature review")
    matrix_source = _read_fixed_file(repo_root, _MATRIX_PATH, "idea-to-code matrix")
    _require_hash(literature_source, _LITERATURE_SHA256, "literature review")
    _require_hash(matrix_source, _MATRIX_SHA256, "idea-to-code matrix")
    expected_reviewed_artifacts = [
        {"path": str(_CONFIG_PATH), "sha256": _CONFIG_SHA256},
        {"path": str(_LITERATURE_PATH), "sha256": _LITERATURE_SHA256},
        {"path": str(_MATRIX_PATH), "sha256": _MATRIX_SHA256},
        {"path": str(_PREREGISTRATION_PATH), "sha256": _PREREGISTRATION_SHA256},
    ]
    if receipt.get("reviewed_artifacts") != expected_reviewed_artifacts:
        raise ValueError("reviewed artifact set differs from the frozen contract")
    if receipt.get("v2_invalidation") != {
        "path": str(_V2_INVALIDATION_PATH),
        "sha256": _V2_INVALIDATION_SHA256,
        "stage_id": "tumtraf_r2_official_hd_map_axial_interpolation_v2",
        "stage_status": "invalidated_before_geometry_preflight",
        "review_status": "failed_after_forbidden_path_open_attempt",
        "revokes_prior_implementation_authorization": True,
        "all_v2_permissions_false": True,
    }:
        raise ValueError("receipt v2 invalidation binding differs from the loaded file")
    reviews = receipt.get("independent_reviews")
    if (
        not isinstance(reviews, list)
        or tuple(review.get("review_kind") for review in reviews) != expected_review_kinds
    ):
        raise ValueError("research gate independent reviews differ from the frozen schema")
    for review in reviews:
        review_fields = _require_exact_fields(
            review,
            {"review_kind", "result", "critical_findings", "important_findings"},
            "independent review",
        )
        if (
            review_fields.get("result") != "passed_after_targeted_rereview"
            or review_fields.get("critical_findings") != 0
            or review_fields.get("important_findings") != 0
        ):
            raise ValueError("research gate independent review did not pass")
    approved_update = _require_exact_fields(
        receipt.get("approved_status_update"),
        {"path", "sha256", "allowed_changes"},
        "approved preregistration update",
    )
    if (
        approved_update.get("path") != str(_PREREGISTRATION_PATH)
        or approved_update.get("sha256") != _PREREGISTRATION_SHA256
        or approved_update.get("allowed_changes")
        != [
            "status",
            "implementation_authorized",
            "geometry_only_inventory_preflight_authorized",
            "research_artifacts.frozen",
            "research_artifacts.review_status",
            "research_gate.review_status",
            "research_gate.approved_artifact_commit",
            "research_gate.approved_at",
            "research_gate.reviews",
            "research_gate.authorization_scope",
        ]
    ):
        raise ValueError("approved preregistration update hash differs from the loaded file")
    next_gate = _require_exact_fields(
        receipt.get("next_gate"),
        {
            "required_receipt_path",
            "static_candidate_run_authorized",
            "dynamic_reference_access_authorized",
        },
        "research gate next gate",
    )
    if next_gate != {
        "required_receipt_path": str(_GEOMETRY_RECEIPT_PATH),
        "static_candidate_run_authorized": False,
        "dynamic_reference_access_authorized": False,
    }:
        raise ValueError("research gate next gate differs from the frozen geometry receipt")
    data_boundary = _require_exact_fields(
        receipt.get("data_boundary"),
        {"dynamic_or_reference_access", "forbidden_dataset_access", "original_assets_modified"},
        "research gate data boundary",
    )
    forbidden_access = data_boundary.get("forbidden_dataset_access")
    if (
        data_boundary.get("dynamic_or_reference_access") is not False
        or data_boundary.get("original_assets_modified") is not False
        or forbidden_access
        != [
            "TUMTraf image/video/OpenLABEL/LiDAR/reference/association/result bytes",
            "UTFPR Set03/Set02/Set04/Set05 files, caches or results",
            "INFRA-3DRC assets or results",
        ]
    ):
        raise ValueError("research gate data boundary differs from the frozen contract")
    retained_winner = _require_exact_fields(
        receipt.get("retained_winner"),
        {"candidate_id", "selection_scope", "external_feedback_into_utfpr"},
        "research gate retained winner",
    )
    if (
        retained_winner.get("candidate_id") != "interval_ols_stage_isolated"
        or retained_winner.get("selection_scope") != "frozen_utfpr_set01_ledger"
        or retained_winner.get("external_feedback_into_utfpr") is not False
    ):
        raise ValueError("research gate retained winner differs from the frozen UTFPR ledger")
    return _ResearchGate(
        stage_id=_STAGE_ID,
        candidate_id=_CANDIDATE_ID,
        config_sha256=_sha256(config_source),
        preregistration_sha256=_sha256(preregistration_source),
        research_gate_receipt_sha256=_sha256(receipt_source),
        v2_invalidation_receipt_sha256=_sha256(invalidation_source),
        implementation_authorized=True,
        geometry_preflight_authorized=True,
        static_candidate_run_authorized=False,
        dynamic_reference_access_authorized=False,
    )


def _point_line_side(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    return (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])


def _barycentric_weights(
    vertices: tuple[tuple[float, float], ...],
    point: tuple[float, float],
) -> tuple[float, float, float] | None:
    area = _point_line_side(vertices[0], vertices[1], vertices[2])
    if not math.isfinite(area) or area == 0.0:
        return None
    weights = (
        _point_line_side(vertices[1], vertices[2], point) / area,
        _point_line_side(vertices[2], vertices[0], point) / area,
        _point_line_side(vertices[0], vertices[1], point) / area,
    )
    return weights if all(math.isfinite(value) for value in weights) else None


def _identity_hash(rows: Sequence[Sequence[object]]) -> str:
    hasher = _InventoryRowHasher()
    for row in sorted(tuple(row) for row in rows):
        hasher.add(row)
    return hasher.hexdigest()


class _InventoryRowHasher:
    def __init__(self) -> None:
        self._hasher = hashlib.sha256(b"tumtraf-axial-inventory-row-v1\n")
        self.count = 0

    def add(self, row: Sequence[object]) -> None:
        self._hasher.update(canonical_json_bytes(list(row)))
        self.count += 1

    def hexdigest(self) -> str:
        copy = self._hasher.copy()
        copy.update(f"count={self.count}\n".encode("ascii"))
        return copy.hexdigest()


def _paired_diagonal_stencil(
    center: tuple[int, int],
    bounds: tuple[int, int, int, int],
) -> tuple[tuple[int, int], ...]:
    min_x, max_x, min_y, max_y = bounds
    cells = {
        (
            min(max(center[0] + delta, min_x), max_x),
            min(max(center[1] + delta, min_y), max_y),
        )
        for delta in (-1, 0, 1)
    }
    return tuple(sorted(cells))


def _triangle_inventory_records(
    triangle: TriangleGeometry,
    *,
    grid_resolution_m: float,
    bounds: tuple[int, int, int, int],
    origin: tuple[float, float],
) -> tuple[TriangleInventoryRow, Sequence[RawInventoryRow]]:
    row_id = triangle.row_id
    vertices_finite = all(
        math.isfinite(value) for vertex in triangle.vertices_m for value in vertex
    )
    if not vertices_finite:
        return TriangleInventoryRow(row_id, "nonfinite"), ()
    area = _point_line_side(*triangle.vertices_m)
    degenerate = not math.isfinite(area) or area == 0.0
    if triangle.grid_extent is None:
        extent = (
            math.floor(
                (min(vertex[0] for vertex in triangle.vertices_m) - origin[0]) / grid_resolution_m
            ),
            math.ceil(
                (max(vertex[0] for vertex in triangle.vertices_m) - origin[0]) / grid_resolution_m
            ),
            math.floor(
                (min(vertex[1] for vertex in triangle.vertices_m) - origin[1]) / grid_resolution_m
            ),
            math.ceil(
                (max(vertex[1] for vertex in triangle.vertices_m) - origin[1]) / grid_resolution_m
            ),
        )
    else:
        extent = triangle.grid_extent
    min_x = max(extent[0], bounds[0])
    max_x = min(extent[1], bounds[1])
    min_y = max(extent[2], bounds[2])
    max_y = min(extent[3], bounds[3])
    if min_x > max_x or min_y > max_y:
        return TriangleInventoryRow(row_id, "empty_grid_intersection"), ()
    triangle_state: TriangleState = "degenerate" if degenerate else "rendered"

    def rows() -> Sequence[RawInventoryRow]:
        result: list[RawInventoryRow] = []
        for grid_x in range(min_x, max_x + 1):
            for grid_y in range(min_y, max_y + 1):
                point = (
                    origin[0] + grid_x * grid_resolution_m,
                    origin[1] + grid_y * grid_resolution_m,
                )
                weights = None if degenerate else _barycentric_weights(triangle.vertices_m, point)
                if degenerate:
                    state: RawState = "degenerate_triangle"
                elif weights is None:
                    state = "nonfinite"
                elif all(weight >= 0.0 for weight in weights):
                    state = "defined"
                else:
                    state = "outside_triangle"
                result.append(
                    RawInventoryRow(
                        row_id=RawRowId(row_id, grid_x, grid_y),
                        point_m=point,
                        state=state,
                        barycentric_weights=weights,
                    )
                )
        return result

    return TriangleInventoryRow(row_id, triangle_state), rows()


def _build_geometry_inventory(
    triangles: Sequence[TriangleGeometry],
    *,
    grid_resolution_m: float,
    camera_grid_bounds: Mapping[str, tuple[int, int, int, int]],
    camera_grid_origin_m: Mapping[str, tuple[float, float]] | None = None,
) -> GeometryInventory:
    if not math.isfinite(grid_resolution_m) or grid_resolution_m <= 0.0:
        raise ValueError("grid_resolution_m must be finite and positive")
    origins = camera_grid_origin_m or {camera: (0.0, 0.0) for camera in camera_grid_bounds}
    if set(origins) != set(camera_grid_bounds):
        raise ValueError("camera origins and bounds must have identical camera IDs")
    triangle_by_id: dict[TriangleRowId, TriangleGeometry] = {}
    for triangle in triangles:
        if not isinstance(triangle, TriangleGeometry):
            raise TypeError("triangles must contain TriangleGeometry values")
        if triangle.row_id in triangle_by_id:
            raise ValueError("duplicate triangle row identity")
        if triangle.camera_id not in camera_grid_bounds:
            raise ValueError("triangle camera is missing frozen grid bounds")
        triangle_by_id[triangle.row_id] = triangle

    triangle_rows: list[TriangleInventoryRow] = []
    raw_rows: list[RawInventoryRow] = []
    for row_id in sorted(triangle_by_id):
        triangle = triangle_by_id[row_id]
        triangle_row, triangle_raw_rows = _triangle_inventory_records(
            triangle,
            grid_resolution_m=grid_resolution_m,
            bounds=camera_grid_bounds[triangle.camera_id],
            origin=origins[triangle.camera_id],
        )
        triangle_rows.append(triangle_row)
        raw_rows.extend(triangle_raw_rows)

    raw_rows.sort(key=lambda row: row.row_id)
    occupied_ids = {
        OccupiedCellRowId(
            row.row_id.triangle.camera_id,
            row.row_id.triangle.road_id,
            row.row_id.grid_x,
            row.row_id.grid_y,
        )
        for row in raw_rows
        if row.state == "defined"
    }
    occupied_rows = tuple(OccupiedCellInventoryRow(row_id) for row_id in sorted(occupied_ids))
    lookup_rows = tuple(
        LookupInventoryRow(
            LookupRowId(
                occupied.row_id.camera_id,
                occupied.row_id.road_id,
                occupied.row_id.grid_x,
                occupied.row_id.grid_y,
            ),
            _paired_diagonal_stencil(
                (occupied.row_id.grid_x, occupied.row_id.grid_y),
                camera_grid_bounds[occupied.row_id.camera_id],
            ),
        )
        for occupied in occupied_rows
    )
    triangle_tuple = tuple(triangle_rows)
    raw_tuple = tuple(raw_rows)
    identity_rows = {
        "triangle_inventory_sha256": tuple(row.row_id.values() for row in triangle_tuple),
        "raw_inventory_sha256": tuple(row.row_id.values() for row in raw_tuple),
        "occupied_cell_inventory_sha256": tuple(row.row_id.values() for row in occupied_rows),
        "lookup_inventory_sha256": tuple(
            (*row.row_id.values(), [list(cell) for cell in row.stencil_cells])
            for row in lookup_rows
        ),
    }
    identity_hashes = MappingProxyType(
        {name: _identity_hash(rows) for name, rows in identity_rows.items()}
    )
    counts_by_camera: dict[str, Mapping[str, int]] = {}
    hashes_by_camera: dict[str, Mapping[str, str]] = {}
    for camera in sorted(camera_grid_bounds):
        camera_rows = {
            "triangle": tuple(
                row.row_id.values() for row in triangle_tuple if row.row_id.camera_id == camera
            ),
            "raw": tuple(
                row.row_id.values() for row in raw_tuple if row.row_id.triangle.camera_id == camera
            ),
            "occupied_cell": tuple(
                row.row_id.values() for row in occupied_rows if row.row_id.camera_id == camera
            ),
            "lookup": tuple(
                (*row.row_id.values(), [list(cell) for cell in row.stencil_cells])
                for row in lookup_rows
                if row.row_id.camera_id == camera
            ),
        }
        counts_by_camera[camera] = MappingProxyType(
            {name: len(rows) for name, rows in camera_rows.items()}
        )
        hashes_by_camera[camera] = MappingProxyType(
            {name: _identity_hash(rows) for name, rows in camera_rows.items()}
        )
    return GeometryInventory(
        triangle_rows=triangle_tuple,
        raw_rows=raw_tuple,
        occupied_cell_rows=occupied_rows,
        lookup_rows=lookup_rows,
        identity_hashes=identity_hashes,
        per_camera_counts=MappingProxyType(counts_by_camera),
        per_camera_hashes=MappingProxyType(hashes_by_camera),
    )


def _stream_geometry_inventory(scene: _OfficialScene) -> _InventorySummary:
    """Hash production denominators with bounded memory and SQLite uniqueness."""

    kinds = ("triangle", "raw", "occupied_cell", "lookup")
    cameras = tuple(sorted(scene.camera_grid_bounds))
    pooled_hashers = {kind: _InventoryRowHasher() for kind in kinds}
    camera_hashers = {camera: {kind: _InventoryRowHasher() for kind in kinds} for camera in cameras}
    pooled_counts = {kind: 0 for kind in kinds}
    camera_counts = {camera: {kind: 0 for kind in kinds} for camera in cameras}
    with tempfile.TemporaryDirectory(prefix="tumtraf-axial-inventory-") as temporary:
        database_path = Path(temporary) / "occupied.sqlite3"
        connection = sqlite3.connect(database_path)
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute(
                "CREATE TABLE occupied ("
                "camera_id TEXT NOT NULL, road_id INTEGER NOT NULL, "
                "grid_x INTEGER NOT NULL, grid_y INTEGER NOT NULL, "
                "PRIMARY KEY (camera_id, road_id, grid_x, grid_y)) WITHOUT ROWID"
            )
            for triangle in sorted(scene.triangles, key=lambda value: value.row_id):
                camera = triangle.camera_id
                triangle_row, raw_rows = _triangle_inventory_records(
                    triangle,
                    grid_resolution_m=_GRID_RESOLUTION_M,
                    bounds=scene.camera_grid_bounds[camera],
                    origin=scene.camera_grid_origin_m[camera],
                )
                triangle_identity = triangle_row.row_id.values()
                pooled_hashers["triangle"].add(triangle_identity)
                camera_hashers[camera]["triangle"].add(triangle_identity)
                pooled_counts["triangle"] += 1
                camera_counts[camera]["triangle"] += 1
                for raw in raw_rows:
                    raw_identity = raw.row_id.values()
                    pooled_hashers["raw"].add(raw_identity)
                    camera_hashers[camera]["raw"].add(raw_identity)
                    pooled_counts["raw"] += 1
                    camera_counts[camera]["raw"] += 1
                    if raw.state == "defined":
                        connection.execute(
                            "INSERT OR IGNORE INTO occupied VALUES (?, ?, ?, ?)",
                            (
                                camera,
                                raw.row_id.triangle.road_id,
                                raw.row_id.grid_x,
                                raw.row_id.grid_y,
                            ),
                        )
            connection.commit()
            rows = connection.execute(
                "SELECT camera_id, road_id, grid_x, grid_y FROM occupied "
                "ORDER BY camera_id, road_id, grid_x, grid_y"
            )
            for camera, road_id, grid_x, grid_y in rows:
                occupied_identity = (camera, road_id, grid_x, grid_y)
                pooled_hashers["occupied_cell"].add(occupied_identity)
                camera_hashers[camera]["occupied_cell"].add(occupied_identity)
                pooled_counts["occupied_cell"] += 1
                camera_counts[camera]["occupied_cell"] += 1
                stencil = _paired_diagonal_stencil(
                    (grid_x, grid_y), scene.camera_grid_bounds[camera]
                )
                lookup_identity = (
                    camera,
                    road_id,
                    grid_x,
                    grid_y,
                    [list(cell) for cell in stencil],
                )
                pooled_hashers["lookup"].add(lookup_identity)
                camera_hashers[camera]["lookup"].add(lookup_identity)
                pooled_counts["lookup"] += 1
                camera_counts[camera]["lookup"] += 1
        finally:
            connection.close()
    pooled_names = {
        "triangle": "triangle_inventory_sha256",
        "raw": "raw_inventory_sha256",
        "occupied_cell": "occupied_cell_inventory_sha256",
        "lookup": "lookup_inventory_sha256",
    }
    return _InventorySummary(
        identity_hashes=MappingProxyType(
            {pooled_names[kind]: pooled_hashers[kind].hexdigest() for kind in kinds}
        ),
        pooled_counts=MappingProxyType(pooled_counts),
        per_camera_counts=MappingProxyType(
            {camera: MappingProxyType(camera_counts[camera]) for camera in cameras}
        ),
        per_camera_hashes=MappingProxyType(
            {
                camera: MappingProxyType(
                    {kind: camera_hashers[camera][kind].hexdigest() for kind in kinds}
                )
                for camera in cameras
            }
        ),
    )


def _git(repo_root: Path, *arguments: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", "-C", os.fspath(repo_root), *arguments],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Git provenance verification failed") from exc
    return result.stdout


def _git_head(repo_root: Path, *, require_clean: bool) -> str:
    head = _git(repo_root, "rev-parse", "HEAD").decode("ascii").strip()
    if len(head) != 40 or any(character not in "0123456789abcdef" for character in head):
        raise ValueError("Git HEAD is not a full lowercase commit hash")
    if require_clean and _git(repo_root, "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Git worktree must have no tracked or untracked changes")
    return head


def _verify_dev_kit(dev_kit_root: Path) -> _VerifiedStaticInputs:
    root = dev_kit_root.absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("static input dev-kit root must be a non-symlink directory")
    if _git_head(root, require_clean=True) != _PINNED_DEV_KIT_COMMIT:
        raise ValueError("static input dev-kit Git HEAD differs from the pinned commit")
    paths: dict[str, Path] = {}
    for label, (relative, expected_hash) in _STATIC_FILES.items():
        path = root.joinpath(*relative.parts)
        _reject_symlink_path(root, path, f"static input {label}")
        if not path.is_file():
            raise ValueError(f"static input {label} must be a regular file")
        source = path.read_bytes()
        _require_hash(source, expected_hash, f"static input {label}")
        paths[label] = path
    archive = paths["map_archive"]
    try:
        with zipfile.ZipFile(archive) as container:
            if container.namelist() != ["lane_samples.json"] or container.testzip() is not None:
                raise ValueError("static input map archive member or CRC differs from contract")
            info = container.getinfo("lane_samples.json")
            if info.file_size != _LANE_SAMPLES_SIZE:
                raise ValueError("lane_samples size differs from the frozen contract")
            lane_samples = container.read("lane_samples.json")
    except zipfile.BadZipFile as exc:
        raise ValueError("static input map archive is not a valid ZIP") from exc
    _require_hash(lane_samples, _LANE_SAMPLES_SHA256, "lane_samples")
    return _VerifiedStaticInputs(root, MappingProxyType(paths))


@contextmanager
def _pinned_dev_kit_modules(root: Path) -> Iterator[tuple[ModuleType, ModuleType]]:
    if any(name == "src" or name.startswith("src.") for name in sys.modules):
        raise ValueError("official dev-kit src modules were imported before static verification")
    verified: dict[str, tuple[Path, bytes]] = {}
    for name, (relative, expected_blob, expected_size) in _EXECUTABLE_MODULES.items():
        path = root.joinpath(*relative.parts)
        _reject_symlink_path(root, path, f"official parser module {name}")
        if not path.is_file():
            raise ValueError(f"official parser module {name} must be a regular file")
        source = path.read_bytes()
        blob = hashlib.sha1(
            b"blob " + str(len(source)).encode("ascii") + b"\0" + source,
            usedforsecurity=False,
        ).hexdigest()
        if (
            len(source) != expected_size
            or blob != expected_blob
            or source != _git(root, "show", f"{_PINNED_DEV_KIT_COMMIT}:{relative}")
        ):
            raise ValueError(f"official parser module {name} differs from the pinned commit")
        verified[name] = (path, source)

    packages = {
        "src": ModuleType("src"),
        "src.utils": ModuleType("src.utils"),
        "src.map": ModuleType("src.map"),
    }
    for name, package in packages.items():
        package.__package__ = name
        package.__path__ = []  # type: ignore[attr-defined]
        sys.modules[name] = package

    def load(name: str) -> ModuleType:
        path, source = verified[name]
        module = ModuleType(name)
        module.__file__ = os.fspath(path)
        module.__package__ = name.rpartition(".")[0]
        sys.modules[name] = module
        exec(compile(source, os.fspath(path), "exec", dont_inherit=True), module.__dict__)
        return module

    try:
        load("src.utils.detection")
        perspective = load("src.utils.perspective")
        hd_map = load("src.map.hd_map")
        yield hd_map, perspective
    finally:
        for name in tuple(sys.modules):
            if name == "src" or name.startswith("src."):
                sys.modules.pop(name, None)


def _snap_to_grid(
    values: np.ndarray, *, force_inside: bool, grid_min: np.ndarray, grid_max: np.ndarray
) -> np.ndarray:
    snapped = (
        (np.ceil(np.abs(values[:2]) / _GRID_RESOLUTION_M) + 0.5)
        * _GRID_RESOLUTION_M
        * np.sign(values[:2])
    )
    if force_inside:
        snapped = np.minimum(grid_max, np.maximum(grid_min, snapped))
    return snapped


def _visible_sections(lanes: Sequence[Any], perspective: Any) -> list[Any]:
    visible: list[Any] = []
    for lane_section in lanes:
        aabb = np.asarray(lane_section.aabb)
        positions = np.hstack([aabb, np.zeros((4, 1))]).T
        distance = np.linalg.norm((positions - perspective.translation).T, axis=0)
        if np.any(distance > _MAX_CAMERA_DISTANCE_M):
            continue
        height, width = perspective.image_shape
        image_points = perspective.project_from_base_to_image(positions, filter_behind=True).T
        in_image = np.any(
            np.logical_and(
                np.all(np.greater_equal(image_points, [0, 0]), axis=1),
                np.all(np.less(image_points, [width, height]), axis=1),
            )
        )
        if in_image:
            visible.append(lane_section)
    return visible


def _structural_strip_keys(sections: Sequence[Any]) -> set[tuple[int, float, int]]:
    return {
        (int(section.id[0]), float(section.id[1]), strip_index)
        for section in sections
        for strip_index in range(max(0, len(section.lanes) - 1))
    }


def _paired_lane_triangle_indices(
    lanes: Sequence[Sequence[Any]],
) -> Iterator[tuple[int, int, int, int]]:
    for strip_index, lane in enumerate(lanes[1:]):
        previous_lane = lanes[strip_index]
        if len(lane) != len(previous_lane):
            raise ValueError("official paired lane sample counts differ")
        for sample_index in range(1, len(lane)):
            for half_index in range(2):
                yield strip_index, sample_index, 2 * (sample_index - 1) + half_index, half_index


def _load_official_scene(inputs: _VerifiedStaticInputs) -> _OfficialScene:
    with _pinned_dev_kit_modules(inputs.root) as (hd_map, perspective_module):
        lanes = hd_map.load_map_for_local_frame("s110_base", zero_plane=True)
        if len(lanes) != 1806:
            raise ValueError("official static loaded section count differs from 1806")
        structural_keys = _structural_strip_keys(lanes)
        if len(structural_keys) != 10954:
            raise ValueError("official structural strip count differs from 10954")
        triangles: list[TriangleGeometry] = []
        bounds: dict[str, tuple[int, int, int, int]] = {}
        origins: dict[str, tuple[float, float]] = {}
        extents: dict[str, tuple[float, float, float, float]] = {}
        for camera_id in ("south1", "south2"):
            calibration_path = inputs.paths[f"{camera_id}_calibration"]
            perspective = perspective_module.parse_perspective(os.fspath(calibration_path))
            if perspective is None:
                raise ValueError("official calibration parser returned no perspective")
            visible = _visible_sections(lanes, perspective)
            corners = np.concatenate([section.aabb for section in visible])
            placeholder = np.zeros(2)
            grid_min = _snap_to_grid(
                np.min(corners, axis=0),
                force_inside=False,
                grid_min=placeholder,
                grid_max=placeholder,
            )
            grid_max = _snap_to_grid(
                np.max(corners, axis=0),
                force_inside=False,
                grid_min=placeholder,
                grid_max=placeholder,
            )
            grid_size = np.rint((grid_max - grid_min) / _GRID_RESOLUTION_M).astype(int) + np.ones(
                2, dtype=int
            )
            bounds[camera_id] = (0, int(grid_size[0] - 1), 0, int(grid_size[1] - 1))
            origins[camera_id] = (float(grid_min[0]), float(grid_min[1]))
            extents[camera_id] = (
                float(grid_min[0]),
                float(grid_min[1]),
                float(grid_max[0]),
                float(grid_max[1]),
            )
            for section in visible:
                for (
                    strip_index,
                    sample_index,
                    triangle_index,
                    half_index,
                ) in _paired_lane_triangle_indices(section.lanes):
                    previous_lane = section.lanes[strip_index]
                    lane = section.lanes[strip_index + 1]
                    triangle_values = (
                        (
                            lane[sample_index - 1],
                            lane[sample_index],
                            previous_lane[sample_index - 1],
                        ),
                        (
                            previous_lane[sample_index - 1],
                            lane[sample_index],
                            previous_lane[sample_index],
                        ),
                    )
                    vertices = triangle_values[half_index]
                    vertex_array = np.asarray(vertices)
                    snapped_min = _snap_to_grid(
                        np.min(vertex_array, axis=0),
                        force_inside=True,
                        grid_min=grid_min,
                        grid_max=grid_max,
                    )
                    snapped_max = _snap_to_grid(
                        np.max(vertex_array, axis=0),
                        force_inside=True,
                        grid_min=grid_min,
                        grid_max=grid_max,
                    )
                    snapped_size = np.rint((snapped_max - snapped_min) / _GRID_RESOLUTION_M).astype(
                        int
                    ) + np.ones(2, dtype=int)
                    start = ((snapped_min - grid_min) / _GRID_RESOLUTION_M + 0.5).astype(int)
                    extent = (
                        int(start[0]),
                        int(start[0] + snapped_size[0] - 1),
                        int(start[1]),
                        int(start[1] + snapped_size[1] - 1),
                    )
                    triangle = TriangleGeometry(
                        camera_id=camera_id,
                        road_id=int(section.id[0]),
                        lane_section_s=float(section.id[1]),
                        strip_index=strip_index,
                        triangle_index=triangle_index,
                        vertices_m=tuple(
                            (float(vertex[0]), float(vertex[1])) for vertex in vertices
                        ),
                        grid_extent=extent,
                    )
                    triangles.append(triangle)
            camera_count = sum(1 for triangle in triangles if triangle.camera_id == camera_id)
            if camera_count != _EXPECTED_TRIANGLE_COUNTS[camera_id]:
                raise ValueError(f"official visible triangle count differs for {camera_id}")
    return _OfficialScene(
        triangles=tuple(triangles),
        camera_grid_bounds=MappingProxyType(bounds),
        camera_grid_origin_m=MappingProxyType(origins),
        loaded_section_count=len(lanes),
        structural_strip_count=len(structural_keys),
        grid_extents_m=MappingProxyType(extents),
    )


def _write_new_canonical_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source = canonical_json_bytes(payload)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".part",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            os.fchmod(stream.fileno(), 0o644)
            stream.write(source)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary_path, path, follow_symlinks=False)
    finally:
        temporary_path.unlink(missing_ok=True)

    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _geometry_receipt_payload(
    gate: _ResearchGate,
    source_commit: str,
    scene: _OfficialScene,
    inventory: _InventorySummary,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "artifact_kind": "tumtraf_r2_official_hd_map_axial_geometry_inventory_receipt",
        "stage_id": gate.stage_id,
        "candidate_id": gate.candidate_id,
        "inventory_source_commit": source_commit,
        "config_sha256": gate.config_sha256,
        "preregistration_sha256": gate.preregistration_sha256,
        "research_gate_receipt_sha256": gate.research_gate_receipt_sha256,
        "v2_invalidation_receipt_sha256": gate.v2_invalidation_receipt_sha256,
        "official_static_inputs": {
            "dev_kit_commit": _PINNED_DEV_KIT_COMMIT,
            **{f"{label}_sha256": digest for label, (_, digest) in _STATIC_FILES.items()},
            "lane_samples_sha256": _LANE_SAMPLES_SHA256,
        },
        "geometry_contract": {
            "grid_resolution_m": _GRID_RESOLUTION_M,
            "loaded_section_count": scene.loaded_section_count,
            "structural_strip_count": scene.structural_strip_count,
            "grid_extents_m": dict(scene.grid_extents_m),
        },
        "inventory": {
            "per_camera_counts": {
                camera: dict(values) for camera, values in inventory.per_camera_counts.items()
            },
            "per_camera_hashes": {
                camera: dict(values) for camera, values in inventory.per_camera_hashes.items()
            },
            "pooled_counts": {name: count for name, count in inventory.pooled_counts.items()},
            "pooled_hashes": dict(inventory.identity_hashes),
        },
        "authorization": {
            "geometry_only_inventory": True,
            "static_candidate_run_authorized": False,
            "phase_a_authorized": False,
            "phase_b_authorized": False,
            "dynamic_reference_access_authorized": False,
        },
        "data_boundary": {
            "dynamic_or_reference_access": False,
            "per_cell_geometry_emitted": False,
            "original_assets_modified": False,
        },
    }


def freeze_geometry_inventory(repo_root: Path, dev_kit_root: Path) -> Path:
    """Freeze a no-replace geometry-only inventory receipt from pinned static inputs."""

    gate = _load_research_gate(repo_root)
    if not gate.implementation_authorized or not gate.geometry_preflight_authorized:
        raise ValueError("research gate does not authorize geometry inventory preflight")
    receipt_path = _repo_path(repo_root, _GEOMETRY_RECEIPT_PATH, "geometry inventory receipt")
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    source_commit = _git_head(repo_root, require_clean=True)
    inputs = _verify_dev_kit(dev_kit_root)
    try:
        scene = _load_official_scene(inputs)
    finally:
        _verify_dev_kit(dev_kit_root)
    inventory = _stream_geometry_inventory(scene)
    for camera, expected in _EXPECTED_TRIANGLE_COUNTS.items():
        if inventory.per_camera_counts[camera]["triangle"] != expected:
            raise ValueError(f"visible triangle denominator differs for {camera}")
    _write_new_canonical_json(
        receipt_path,
        _geometry_receipt_payload(gate, source_commit, scene, inventory),
    )
    return receipt_path


def run_static_audit(repo_root: Path, dev_kit_root: Path) -> Mapping[str, object]:
    """Fail closed until a later gate authorizes and reviews the static runner."""

    gate = _load_research_gate(repo_root)
    if not gate.static_candidate_run_authorized:
        raise ValueError("static candidate run is not authorized by the research gate")
    raise NotImplementedError(
        "static candidate runner requires a separately reviewed streaming implementation"
    )


__all__ = ["freeze_geometry_inventory", "run_static_audit"]
