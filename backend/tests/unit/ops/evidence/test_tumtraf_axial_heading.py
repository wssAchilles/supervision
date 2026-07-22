from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ops.evidence.tumtraf_external_validation import axial_heading_static_audit as static_audit
from ops.evidence.tumtraf_external_validation.axial_heading import (
    AxialContribution,
    AxialHeadingError,
    canonical_float_bytes,
    canonical_json_bytes,
    normalize_resultant,
    normalize_segment_axis,
    resolve_lookup,
    weighted_axial_mean,
)
from ops.evidence.tumtraf_external_validation.axial_heading_static_audit import (
    TriangleGeometry,
    _barycentric_weights,
    _build_geometry_inventory,
    _geometry_receipt_payload,
    _git_head,
    _InventorySummary,
    _load_research_gate,
    _OfficialScene,
    _paired_lane_triangle_indices,
    _pinned_dev_kit_modules,
    _stream_geometry_inventory,
    _strict_json_mapping,
    _strict_yaml_mapping,
    _structural_strip_keys,
    _verify_dev_kit,
    _write_new_canonical_json,
    freeze_geometry_inventory,
    run_static_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[5]


def test_weighted_axial_kernel_matches_closed_form_and_tensor_oracle() -> None:
    axes = tuple(
        normalize_segment_axis((0.0, 0.0), endpoint)
        for endpoint in ((1.0, 0.0), (3.0, 4.0), (0.0, 1.0))
    )
    result = weighted_axial_mean(axes, (1.0, 2.0, 1.0))

    assert result.vertex_doubled_axes[1] == (-0.28000000000000014, 0.96)
    assert result.components == (-0.14000000000000007, 0.48)
    assert result.resultant_raw == 0.5
    assert result.doubled_axis == (-0.28000000000000014, 0.96)

    tensor = (
        sum(
            weight * np.outer(np.asarray(axis), np.asarray(axis))
            for axis, weight in zip(axes, (1.0, 2.0, 1.0), strict=True)
        )
        / 4.0
    )
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    dominant_projector = np.outer(eigenvectors[:, -1], eigenvectors[:, -1])
    np.testing.assert_allclose(
        dominant_projector,
        [[9.0 / 25.0, 12.0 / 25.0], [12.0 / 25.0, 16.0 / 25.0]],
    )
    assert eigenvalues == pytest.approx((0.25, 0.75))


def test_all_eight_vertex_axis_sign_flips_are_byte_identical() -> None:
    axes = ((1.0, 0.0), (0.6, 0.8), (0.0, 1.0))
    baseline = weighted_axial_mean(axes, (1.0, 2.0, 1.0))
    baseline_bytes = (
        tuple(
            canonical_float_bytes(value) for axis in baseline.vertex_doubled_axes for value in axis
        ),
        tuple(canonical_float_bytes(value) for value in baseline.doubled_axis),
        canonical_float_bytes(baseline.resultant_raw),
        canonical_float_bytes(baseline.resultant_diagnostic),
    )

    for signs in itertools.product((-1.0, 1.0), repeat=3):
        variant = weighted_axial_mean(
            tuple((sign * x, sign * y) for sign, (x, y) in zip(signs, axes, strict=True)),
            (1.0, 2.0, 1.0),
        )
        assert (
            tuple(
                canonical_float_bytes(value)
                for axis in variant.vertex_doubled_axes
                for value in axis
            ),
            tuple(canonical_float_bytes(value) for value in variant.doubled_axis),
            canonical_float_bytes(variant.resultant_raw),
            canonical_float_bytes(variant.resultant_diagnostic),
        ) == baseline_bytes


def test_exact_computed_zero_is_rejected_but_near_zero_is_not() -> None:
    with pytest.raises(AxialHeadingError, match="R_computed_zero"):
        weighted_axial_mean(((1.0, 0.0), (0.0, 1.0)), (1.0, 1.0))

    near_one = math.nextafter(1.0, 0.0)
    result = weighted_axial_mean(((1.0, 0.0), (0.0, 1.0)), (1.0, near_one))
    assert result.components == (2.0**-54, 0.0)
    assert result.resultant_raw == 2.0**-54

    above_one = normalize_resultant(math.nextafter(1.0, math.inf), 0.0)
    assert above_one.resultant_raw > 1.0
    assert above_one.resultant_diagnostic == 1.0


@pytest.mark.parametrize(
    ("axes", "weights"),
    [
        (((1.0, 0.0),), (-1.0,)),
        (((1.0, 0.0),), (math.nan,)),
        (((1.0, 0.0),), (0.0,)),
        (((math.inf, 0.0),), (1.0,)),
    ],
)
def test_axial_kernel_fails_closed_on_invalid_inputs(
    axes: tuple[tuple[float, float], ...],
    weights: tuple[float, ...],
) -> None:
    with pytest.raises(AxialHeadingError):
        weighted_axial_mean(axes, weights)


def test_v1_counterexample_is_axial_and_never_scalar_average() -> None:
    angles = tuple(math.radians(value) for value in (175.6839875, -177.531125, 176.712609))
    axes = tuple((math.cos(value), math.sin(value)) for value in angles)
    result = weighted_axial_mean(axes, (0.571005, 0.2986946, 0.1303004))
    angle_deg = math.degrees(0.5 * math.atan2(result.doubled_axis[1], result.doubled_axis[0]))
    assert angle_deg == pytest.approx(-2.1601831, abs=1e-6)
    assert abs(angle_deg - 70.3145785) > 70.0


def _triangle(
    *,
    camera_id: str = "south1",
    road_id: int = 7,
    lane_section_s: float = 0.0,
    strip_index: int = 0,
    triangle_index: int = 0,
    vertices_m: tuple[tuple[float, float], ...] = ((0.0, 0.0), (2.0, 0.0), (0.0, 2.0)),
) -> TriangleGeometry:
    return TriangleGeometry(
        camera_id=camera_id,
        road_id=road_id,
        lane_section_s=lane_section_s,
        strip_index=strip_index,
        triangle_index=triangle_index,
        vertices_m=vertices_m,
    )


def test_geometry_inventory_freezes_raw_extent_including_outside_rows() -> None:
    inventory = _build_geometry_inventory(
        (_triangle(),),
        grid_resolution_m=0.5,
        camera_grid_bounds={"south1": (0, 4, 0, 4)},
    )
    assert len(inventory.triangle_rows) == 1
    assert len(inventory.raw_rows) == 25
    by_point = {row.point_m: row for row in inventory.raw_rows}
    assert by_point[(0.5, 0.5)].state == "defined"
    assert by_point[(1.0, 1.0)].state == "defined"
    assert by_point[(0.0, 0.0)].state == "defined"
    assert by_point[(1.5, 1.0)].state == "outside_triangle"
    assert len(inventory.occupied_cell_rows) == 15
    assert len(inventory.lookup_rows) == 15

    shuffled = _build_geometry_inventory(
        tuple(reversed((_triangle(triangle_index=1), _triangle(triangle_index=0)))),
        grid_resolution_m=0.5,
        camera_grid_bounds={"south1": (0, 4, 0, 4)},
    )
    ordered = _build_geometry_inventory(
        (_triangle(triangle_index=0), _triangle(triangle_index=1)),
        grid_resolution_m=0.5,
        camera_grid_bounds={"south1": (0, 4, 0, 4)},
    )
    assert shuffled.identity_hashes == ordered.identity_hashes


def test_barycentric_weights_follow_triangle_vertex_order() -> None:
    vertices = ((0.0, 0.0), (2.0, 0.0), (0.0, 2.0))
    assert _barycentric_weights(vertices, vertices[0]) == (1.0, 0.0, 0.0)
    assert _barycentric_weights(vertices, vertices[1]) == (0.0, 1.0, 0.0)
    assert _barycentric_weights(vertices, vertices[2]) == (0.0, 0.0, 1.0)


def test_streaming_inventory_matches_small_in_memory_oracle() -> None:
    triangle = _triangle()
    bounds = {"south1": (0, 4, 0, 4)}
    origins = {"south1": (0.0, 0.0)}
    oracle = _build_geometry_inventory(
        (triangle,),
        grid_resolution_m=0.1,
        camera_grid_bounds=bounds,
        camera_grid_origin_m=origins,
    )
    streamed = _stream_geometry_inventory(
        _OfficialScene(
            triangles=(triangle,),
            camera_grid_bounds=bounds,
            camera_grid_origin_m=origins,
            loaded_section_count=1,
            structural_strip_count=1,
            grid_extents_m={"south1": (0.0, 0.0, 0.4, 0.4)},
        )
    )

    assert dict(streamed.identity_hashes) == dict(oracle.identity_hashes)
    assert dict(streamed.pooled_counts) == {
        "triangle": len(oracle.triangle_rows),
        "raw": len(oracle.raw_rows),
        "occupied_cell": len(oracle.occupied_cell_rows),
        "lookup": len(oracle.lookup_rows),
    }
    assert dict(streamed.per_camera_counts["south1"]) == dict(oracle.per_camera_counts["south1"])
    assert dict(streamed.per_camera_hashes["south1"]) == dict(oracle.per_camera_hashes["south1"])


def test_stencil_is_clamped_and_deduplicated_before_lookup() -> None:
    inventory = _build_geometry_inventory(
        (_triangle(vertices_m=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))),),
        grid_resolution_m=1.0,
        camera_grid_bounds={"south1": (0, 1, 0, 1)},
    )
    corner = next(row for row in inventory.lookup_rows if row.center_grid == (0, 0))
    assert corner.stencil_cells == ((0, 0), (1, 1))


def _contribution(
    *,
    road_id: int = 7,
    lane_section_s: float = 0.0,
    strip_index: int = 0,
    triangle_index: int = 0,
    grid_cell: tuple[int, int] = (0, 0),
    axis: tuple[float, float] = (1.0, 0.0),
) -> AxialContribution:
    return AxialContribution(
        camera_id="south1",
        road_id=road_id,
        lane_section_s=lane_section_s,
        strip_index=strip_index,
        triangle_index=triangle_index,
        grid_cell=grid_cell,
        doubled_axis=axis,
    )


def test_lookup_rejection_precedence_is_road_cluster_then_overlap() -> None:
    road_collision = (
        _contribution(road_id=7),
        _contribution(road_id=8, lane_section_s=1.0, strip_index=1, triangle_index=1),
    )
    assert resolve_lookup(road_collision).state == "multiple_roads"

    cluster_collision = (
        _contribution(),
        _contribution(lane_section_s=1.0, strip_index=1, triangle_index=1),
    )
    assert resolve_lookup(cluster_collision).state == "multiple_structural_clusters"

    same_axis_different_triangle = (
        _contribution(),
        _contribution(triangle_index=1),
    )
    assert resolve_lookup(same_axis_different_triangle).state == "overlap_collision"

    duplicated_identical = (_contribution(), _contribution())
    result = resolve_lookup(duplicated_identical)
    assert result.state == "valid"
    assert result.doubled_axis == (1.0, 0.0)


def test_degenerate_nonfinite_and_empty_triangle_states_fail_closed() -> None:
    inventory = _build_geometry_inventory(
        (
            _triangle(triangle_index=0, vertices_m=((0.0, 0.0), (1.0, 1.0), (2.0, 2.0))),
            _triangle(
                triangle_index=1,
                vertices_m=((math.nan, 0.0), (1.0, 0.0), (0.0, 1.0)),
            ),
            _triangle(
                triangle_index=2,
                vertices_m=((10.0, 10.0), (11.0, 10.0), (10.0, 11.0)),
            ),
        ),
        grid_resolution_m=1.0,
        camera_grid_bounds={"south1": (0, 2, 0, 2)},
    )
    assert tuple(row.state for row in inventory.triangle_rows) == (
        "degenerate",
        "nonfinite",
        "empty_grid_intersection",
    )
    assert {row.state for row in inventory.raw_rows} == {"degenerate_triangle"}


def test_canonical_serialization_normalizes_signed_zero_and_order() -> None:
    first = {"b": [-0.0, 2], "a": {"z": 1, "x": -0.0}}
    second = {"a": {"x": 0.0, "z": 1}, "b": [0.0, 2]}
    assert canonical_json_bytes(first) == canonical_json_bytes(second)
    assert b"-0.0" not in canonical_json_bytes(first)


def test_strict_loaders_reject_duplicate_keys_and_current_gate_is_approved() -> None:
    with pytest.raises(ValueError, match="duplicate YAML key"):
        _strict_yaml_mapping(b"schema_version: 1\nschema_version: 1\n", "config")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        _strict_json_mapping(b'{"schema_version":1,"schema_version":1}', "receipt")

    gate = _load_research_gate(REPO_ROOT)
    assert gate.stage_id == "tumtraf_r2_official_hd_map_axial_interpolation_v3"
    assert gate.v2_invalidation_receipt_sha256 == (
        "628f11da245c3d1524b34ace1b245f8cb5890b30162ab4f86a14bf65cef5df11"
    )
    assert gate.implementation_authorized is True
    assert gate.geometry_preflight_authorized is True
    assert gate.static_candidate_run_authorized is False
    assert gate.dynamic_reference_access_authorized is False


def test_v2_invalidation_is_verified_before_v3_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = static_audit._read_fixed_file
    labels: list[str] = []

    def read_fixed_file(repo_root: Path, relative: object, label: str) -> bytes:
        labels.append(label)
        if label == "v2 invalidation receipt":
            return b"{}"
        if label == "research gate receipt":
            raise AssertionError("v3 receipt must not be read before v2 invalidation passes")
        return original(repo_root, relative, label)  # type: ignore[arg-type]

    monkeypatch.setattr(static_audit, "_read_fixed_file", read_fixed_file)
    with pytest.raises(ValueError, match="v2 invalidation receipt SHA256"):
        _load_research_gate(REPO_ROOT)
    assert labels == ["axial config", "v2 invalidation receipt"]


def test_v2_invalidation_revocation_drift_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = static_audit._read_fixed_file
    original_require_hash = static_audit._require_hash
    path = REPO_ROOT / static_audit._V2_INVALIDATION_PATH
    payload = json.loads(path.read_bytes())
    payload["authorization_override"]["revokes_prior_implementation_authorization"] = False
    mutated = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()

    def read_fixed_file(repo_root: Path, relative: object, label: str) -> bytes:
        if label == "v2 invalidation receipt":
            return mutated
        return original(repo_root, relative, label)  # type: ignore[arg-type]

    def require_hash(source: bytes, expected: str, label: str) -> None:
        if label != "v2 invalidation receipt":
            original_require_hash(source, expected, label)

    monkeypatch.setattr(static_audit, "_read_fixed_file", read_fixed_file)
    monkeypatch.setattr(static_audit, "_require_hash", require_hash)
    with pytest.raises(ValueError, match="v2 invalidation receipt does not revoke"):
        _load_research_gate(REPO_ROOT)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("v2_next_gate", "next gate differs"),
        ("missing_reviewed_artifact", "reviewed artifact set differs"),
        ("weakened_data_boundary", "data boundary differs"),
    ],
)
def test_v3_receipt_semantic_drift_is_rejected(
    mutation: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = static_audit._read_fixed_file
    original_require_hash = static_audit._require_hash
    path = REPO_ROOT / static_audit._RESEARCH_RECEIPT_PATH
    payload = json.loads(path.read_bytes())
    if mutation == "v2_next_gate":
        payload["next_gate"]["required_receipt_path"] = (
            "data/tests/tumtraf_r2_official_hd_map_axial_geometry_inventory_v2.json"
        )
    elif mutation == "missing_reviewed_artifact":
        payload["reviewed_artifacts"].pop()
    else:
        payload["data_boundary"]["forbidden_dataset_access"].pop()
    mutated = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()

    def read_fixed_file(repo_root: Path, relative: object, label: str) -> bytes:
        if label == "research gate receipt":
            return mutated
        return original(repo_root, relative, label)  # type: ignore[arg-type]

    def require_hash(source: bytes, expected: str, label: str) -> None:
        if label != "research gate receipt":
            original_require_hash(source, expected, label)

    monkeypatch.setattr(static_audit, "_read_fixed_file", read_fixed_file)
    monkeypatch.setattr(static_audit, "_require_hash", require_hash)
    with pytest.raises(ValueError, match=message):
        _load_research_gate(REPO_ROOT)


def test_geometry_receipt_uses_v3_identity_and_v2_invalidation() -> None:
    gate = _load_research_gate(REPO_ROOT)
    payload = _geometry_receipt_payload(
        gate,
        "a" * 40,
        _OfficialScene((), {}, {}, 0, 0, {}),
        _InventorySummary({}, {}, {}, {}),
    )
    assert payload["stage_id"] == "tumtraf_r2_official_hd_map_axial_interpolation_v3"
    assert payload["v2_invalidation_receipt_sha256"] == gate.v2_invalidation_receipt_sha256
    assert "v1_invalidation_receipt_sha256" not in payload


def test_structural_strip_keys_count_adjacent_lane_pairs_not_sample_segments() -> None:
    sections = (
        SimpleNamespace(id=(7, 12.5), lanes=(range(4), range(4), range(4))),
        SimpleNamespace(id=(8, 1.0), lanes=(range(6), range(6), range(6), range(6))),
        SimpleNamespace(id=(7, 12.5), lanes=(range(2), range(2), range(2))),
    )

    assert _structural_strip_keys(sections) == {
        (7, 12.5, 0),
        (7, 12.5, 1),
        (8, 1.0, 0),
        (8, 1.0, 1),
        (8, 1.0, 2),
    }


def test_paired_lane_triangle_indices_keep_one_cluster_per_lane_pair() -> None:
    assignments = tuple(_paired_lane_triangle_indices((range(4), range(4), range(4))))
    identities = {
        (7, 12.5, strip_index, triangle_index) for strip_index, _, triangle_index, _ in assignments
    }

    assert len(identities) == 12
    assert {strip_index for _, _, strip_index, _ in identities} == {0, 1}
    assert {
        triangle_index for _, _, strip_index, triangle_index in identities if strip_index == 0
    } == set(range(6))
    assert {
        triangle_index for _, _, strip_index, triangle_index in identities if strip_index == 1
    } == set(range(6))
    with pytest.raises(ValueError, match="paired lane sample counts differ"):
        tuple(_paired_lane_triangle_indices((range(4), range(3))))


def test_static_run_fails_closed_before_static_inputs_or_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser_called = False
    static_input_called = False

    def forbidden_parser(*_args: object, **_kwargs: object) -> object:
        nonlocal parser_called
        parser_called = True
        raise AssertionError("parser must not run before provenance and static hashes pass")

    def forbidden_static_input(*_args: object, **_kwargs: object) -> object:
        nonlocal static_input_called
        static_input_called = True
        raise AssertionError("static input must not load before static authorization")

    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.axial_heading_static_audit._load_official_scene",
        forbidden_parser,
    )
    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.axial_heading_static_audit._verify_dev_kit",
        forbidden_static_input,
    )
    with pytest.raises(ValueError, match="static candidate run is not authorized"):
        run_static_audit(REPO_ROOT, tmp_path)
    assert static_input_called is False
    assert parser_called is False


def test_geometry_preflight_verifies_static_inputs_before_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = _load_research_gate(REPO_ROOT)
    parser_called = False
    static_input_called = False

    def forbidden_parser(*_args: object, **_kwargs: object) -> object:
        nonlocal parser_called
        parser_called = True
        raise AssertionError("parser must not run before static input verification")

    def stop_after_static_input_verification(*_args: object, **_kwargs: object) -> object:
        nonlocal static_input_called
        static_input_called = True
        raise ValueError("stop after static input verification")

    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.axial_heading_static_audit._git_head",
        lambda *_args, **_kwargs: "a" * 40,
    )
    monkeypatch.setattr(static_audit, "_load_research_gate", lambda _root: gate)
    monkeypatch.setattr(
        static_audit,
        "_repo_path",
        lambda *_args, **_kwargs: tmp_path / "geometry-receipt.json",
    )
    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.axial_heading_static_audit._load_official_scene",
        forbidden_parser,
    )
    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.axial_heading_static_audit._verify_dev_kit",
        stop_after_static_input_verification,
    )
    with pytest.raises(ValueError, match="stop after static input verification"):
        freeze_geometry_inventory(REPO_ROOT, tmp_path)
    assert static_input_called is True
    assert parser_called is False


def test_geometry_preflight_reverifies_static_inputs_after_parser_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = _load_research_gate(REPO_ROOT)
    events: list[str] = []
    verified = object()

    monkeypatch.setattr(
        static_audit,
        "_git_head",
        lambda *_args, **_kwargs: "a" * 40,
    )
    monkeypatch.setattr(static_audit, "_load_research_gate", lambda _root: gate)
    monkeypatch.setattr(
        static_audit,
        "_repo_path",
        lambda *_args, **_kwargs: tmp_path / "geometry-receipt.json",
    )

    def verify(_root: Path) -> object:
        events.append("verify")
        return verified

    def parse(value: object) -> object:
        assert value is verified
        events.append("parse")
        raise ValueError("synthetic parser failure")

    monkeypatch.setattr(static_audit, "_verify_dev_kit", verify)
    monkeypatch.setattr(static_audit, "_load_official_scene", parse)
    with pytest.raises(ValueError, match="synthetic parser failure"):
        freeze_geometry_inventory(REPO_ROOT, tmp_path)
    assert events == ["verify", "parse", "verify"]


def test_static_dev_kit_requires_a_clean_pinned_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_clean_values: list[bool] = []

    def fake_git_head(_root: Path, *, require_clean: bool) -> str:
        require_clean_values.append(require_clean)
        raise ValueError("stop after cleanliness contract")

    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.axial_heading_static_audit._git_head",
        fake_git_head,
    )
    with pytest.raises(ValueError, match="cleanliness contract"):
        _verify_dev_kit(tmp_path)
    assert require_clean_values == [True]


def test_pinned_parser_modules_are_verified_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "dev-kit"
    sources = {
        "src/utils/detection.py": b"class Detection:\n    pass\n",
        "src/utils/perspective.py": b"class Perspective:\n    pass\n",
        "src/map/hd_map.py": (
            b"from src.utils.detection import Detection\n"
            b"from src.utils.perspective import Perspective\n"
            b"MARKER = (Detection, Perspective)\n"
        ),
    }
    for relative, source in sources.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source)

    def fake_git(_root: Path, *args: str) -> bytes:
        assert args[0] == "show"
        return sources[args[1].split(":", 1)[1]]

    executable_modules = {
        name: (
            Path(relative),
            hashlib.sha1(
                b"blob " + str(len(source)).encode("ascii") + b"\0" + source,
                usedforsecurity=False,
            ).hexdigest(),
            len(source),
        )
        for name, relative in {
            "src.utils.detection": "src/utils/detection.py",
            "src.utils.perspective": "src/utils/perspective.py",
            "src.map.hd_map": "src/map/hd_map.py",
        }.items()
        for source in (sources[relative],)
    }

    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.axial_heading_static_audit._git",
        fake_git,
    )
    monkeypatch.setattr(static_audit, "_EXECUTABLE_MODULES", executable_modules)
    with _pinned_dev_kit_modules(root) as (hd_map, perspective):
        assert hd_map.MARKER[1] is perspective.Perspective
        assert Path(hd_map.__file__).resolve() == (root / "src/map/hd_map.py").resolve()
    assert not any(name == "src" or name.startswith("src.") for name in sys.modules)
    assert not any(root.rglob("__pycache__"))

    (root / "src/utils/detection.py").write_text("raise AssertionError('executed')\n")
    with pytest.raises(ValueError, match="differs from the pinned commit"):
        with _pinned_dev_kit_modules(root):
            pass


def test_clean_git_provenance_rejects_untracked_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = b"a" * 40 + b"\n"

    def fake_git(_repo_root: Path, *args: str) -> bytes:
        if args == ("rev-parse", "HEAD"):
            return head
        if args == ("status", "--porcelain", "--untracked-files=normal"):
            return b"?? uncommitted.py\n"
        raise AssertionError(f"unexpected git command: {args!r}")

    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.axial_heading_static_audit._git",
        fake_git,
    )
    with pytest.raises(ValueError, match="tracked or untracked changes"):
        _git_head(tmp_path, require_clean=True)


def test_receipt_writer_never_replaces_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    _write_new_canonical_json(path, {"value": 1})
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        _write_new_canonical_json(path, {"value": 2})
    assert path.read_bytes() == original
    assert json.loads(original) == {"value": 1}


def test_receipt_writer_interruption_never_exposes_partial_final(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "receipt.json"

    def interrupt_publish(*_args: object, **_kwargs: object) -> None:
        raise OSError("synthetic publish interruption")

    monkeypatch.setattr(static_audit.os, "link", interrupt_publish)
    with pytest.raises(OSError, match="synthetic publish interruption"):
        _write_new_canonical_json(path, {"value": 1})
    assert not path.exists()
    assert not tuple(tmp_path.glob(".receipt.json.*.part"))
