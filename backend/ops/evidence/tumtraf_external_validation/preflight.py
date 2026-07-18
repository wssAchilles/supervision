from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path, PurePosixPath

from ops.evidence.tumtraf_external_validation.contracts import (
    TumtrafExternalValidationConfig,
    VerifiedH5Handoff,
    load_tumtraf_external_validation_config,
    verify_h5_retained_winner_handoff,
)

_GEOMETRY_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_kind",
        "dataset_id",
        "subset",
        "geometry_source",
        "static_camera_geometry_path",
        "static_camera_geometry_sha256",
        "road_plane",
        "longitudinal_axis",
        "projection_gates",
        "road_plane_sha256",
        "longitudinal_axis_sha256",
        "reference_derived",
        "geometry_contract_sha256",
    }
)
_SEAL_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_kind",
        "dataset_id",
        "subset",
        "phase",
        "camera_stream",
        "config_sha256",
        "h5_handoff_sha256",
        "geometry_receipt_sha256",
        "geometry_contract_sha256",
        "road_plane_sha256",
        "longitudinal_axis_sha256",
        "model_sha256",
        "prediction_kernel_sha256",
        "affine_slope",
        "affine_offset_kmh",
        "timestamp_policy",
        "timestamp_source",
        "fps_override_applied",
        "lidar_time_offset_applied",
        "reference_data_accessed",
        "reference_field_names",
        "ordered_image_list_sha256",
        "timestamp_sequence_sha256",
        "files",
    }
)
_SEALED_FILE_NAMES = ("camera_manifest", "observation_cache", "tracks")
_CAMERA_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_kind",
        "dataset_id",
        "subset",
        "camera_stream",
        "timestamp_source",
        "reference_data_accessed",
        "reference_field_names",
        "image_count",
        "images",
    }
)
_CAMERA_IMAGE_FIELDS = frozenset({"path", "timestamp_ns", "size_bytes", "sha256"})
_PHASE_A_TOKEN = object()
_PHASE_B_ARTIFACT_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_kind",
        "prediction_seal_sha256",
        "sealed_files",
        "reference_sources",
        "predictions",
    }
)


@dataclass(frozen=True, init=False)
class VerifiedPhaseAAuthorization:
    _provenance: object = dataclass_field(repr=False)
    config_path: Path
    config_sha256: str
    h5_handoff_sha256: str
    model_sha256: str
    geometry_receipt_sha256: str
    geometry_contract_sha256: str
    road_plane_sha256: str
    longitudinal_axis_sha256: str
    static_camera_geometry_path: Path
    static_camera_geometry_sha256: str
    road_coordinate_system: str
    road_plane_normal: tuple[float, float, float]
    road_plane_offset_m: float
    road_longitudinal_axis: tuple[float, float, float]
    max_intrinsic_condition_number: float
    minimum_ray_plane_incidence_cosine: float
    maximum_road_intersection_distance_m: float
    prediction_kernel_sha256: str
    camera_streams: tuple[str, ...]
    repo_root: Path
    output_path: Path


@dataclass(frozen=True)
class VerifiedSealedFile:
    name: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class VerifiedCameraImage:
    path: Path
    timestamp_ns: int
    size_bytes: int
    sha256: str


@dataclass(frozen=True, init=False)
class VerifiedPredictionSeal:
    phase_a: VerifiedPhaseAAuthorization
    seal_manifest_path: Path
    seal_manifest_sha256: str
    camera_stream: str
    config_sha256: str
    h5_handoff_sha256: str
    geometry_receipt_sha256: str
    geometry_contract_sha256: str
    road_plane_sha256: str
    longitudinal_axis_sha256: str
    model_sha256: str
    prediction_kernel_sha256: str
    ordered_image_list_sha256: str
    timestamp_sequence_sha256: str
    sealed_files: tuple[VerifiedSealedFile, ...]
    camera_images: tuple[VerifiedCameraImage, ...]


@dataclass(frozen=True)
class VerifiedPhaseBArtifact:
    artifact_path: Path
    artifact_sha256: str
    prediction_seal_sha256: str


def authorize_phase_a(
    config: TumtrafExternalValidationConfig,
) -> VerifiedPhaseAAuthorization:
    """Verify every GT-blind dependency before camera prediction is authorized."""
    if not isinstance(config, TumtrafExternalValidationConfig):
        raise TypeError("config must be TumtrafExternalValidationConfig")
    config_path = _verified_config_path(config)
    handoff = verify_h5_retained_winner_handoff(config)
    model_path = _repo_file(
        config.repo_root,
        _text(config.upstream_runtime, "model_path"),
        "model",
    )
    model_sha256 = _file_sha256(model_path)
    expected_model_sha256 = _sha256(
        _text(config.upstream_runtime, "model_sha256"),
        "model_sha256",
    )
    if model_sha256 != expected_model_sha256:
        raise ValueError("model SHA256 differs from the frozen contract")

    geometry_path = _repo_file(
        config.repo_root,
        _text(config.geometry_freeze_protocol, "receipt_path"),
        "geometry receipt",
    )
    geometry_source = geometry_path.read_bytes()
    geometry = _strict_json_mapping(geometry_source, "geometry receipt")
    if set(geometry) != _GEOMETRY_FIELDS:
        raise ValueError("geometry receipt fields differ from schema version 1")
    if (
        type(geometry.get("schema_version")) is not int
        or geometry.get("schema_version") != 1
        or geometry.get("artifact_kind") != "tumtraf_r2_s1_official_static_geometry_freeze_receipt"
        or geometry.get("dataset_id") != "tumtraf"
        or geometry.get("subset") != "R2_S1"
        or geometry.get("geometry_source") != "official_static_geometry"
    ):
        raise ValueError("geometry receipt is not the official static R2_S1 contract")
    if geometry.get("reference_derived") is not False:
        raise ValueError("geometry receipt must be reference-derived=false")
    road_plane_sha256 = _sha256(geometry.get("road_plane_sha256"), "road_plane_sha256")
    longitudinal_axis_sha256 = _sha256(
        geometry.get("longitudinal_axis_sha256"),
        "longitudinal_axis_sha256",
    )
    geometry_contract_sha256 = _sha256(
        geometry.get("geometry_contract_sha256"),
        "geometry_contract_sha256",
    )
    static_geometry_path = _repo_file(
        config.repo_root,
        _nonempty_text(
            geometry.get("static_camera_geometry_path"),
            "static_camera_geometry_path",
        ),
        "static camera geometry",
    )
    static_geometry_sha256 = _sha256(
        geometry.get("static_camera_geometry_sha256"),
        "static_camera_geometry_sha256",
    )
    if _file_sha256(static_geometry_path) != static_geometry_sha256:
        raise ValueError("static camera geometry SHA256 mismatch")
    road_plane = _strict_section(
        geometry.get("road_plane"),
        {"coordinate_system", "normal", "offset_m"},
        "road_plane",
    )
    road_coordinate_system = _nonempty_text(
        road_plane.get("coordinate_system"),
        "road_plane.coordinate_system",
    )
    road_plane_normal = _unit_vector3(road_plane.get("normal"), "road_plane.normal")
    road_plane_offset_m = _finite_number(road_plane.get("offset_m"), "road_plane.offset_m")
    road_longitudinal_axis = _unit_vector3(
        geometry.get("longitudinal_axis"),
        "longitudinal_axis",
    )
    canonical_road_plane = {
        "coordinate_system": road_coordinate_system,
        "normal": list(road_plane_normal),
        "offset_m": road_plane_offset_m,
    }
    if road_plane_sha256 != _canonical_sha256(canonical_road_plane):
        raise ValueError("road plane SHA256 is not reproducible from its canonical value")
    if longitudinal_axis_sha256 != _canonical_sha256(list(road_longitudinal_axis)):
        raise ValueError("longitudinal axis SHA256 is not reproducible from its canonical value")
    if not math.isclose(
        sum(
            left * right
            for left, right in zip(road_plane_normal, road_longitudinal_axis, strict=True)
        ),
        0.0,
        abs_tol=1e-9,
        rel_tol=0.0,
    ):
        raise ValueError("longitudinal axis must lie in the road plane")
    projection_gates = _strict_section(
        geometry.get("projection_gates"),
        {
            "max_intrinsic_condition_number",
            "min_ray_plane_incidence_cosine",
            "max_road_intersection_distance_m",
        },
        "projection_gates",
    )
    expected_gates = {
        "max_intrinsic_condition_number": 1_000_000.0,
        "min_ray_plane_incidence_cosine": 0.01,
        "max_road_intersection_distance_m": 300.0,
    }
    for field, expected in expected_gates.items():
        if (
            type(projection_gates.get(field)) is not float
            or projection_gates.get(field) != expected
        ):
            raise ValueError(f"projection gate {field} differs from the frozen contract")
    geometry_contract = {
        "geometry_source": "official_static_geometry",
        "longitudinal_axis": list(road_longitudinal_axis),
        "longitudinal_axis_sha256": longitudinal_axis_sha256,
        "projection_gates": dict(projection_gates),
        "reference_derived": False,
        "road_plane": canonical_road_plane,
        "road_plane_sha256": road_plane_sha256,
        "static_camera_geometry_path": static_geometry_path.relative_to(
            config.repo_root
        ).as_posix(),
        "static_camera_geometry_sha256": static_geometry_sha256,
    }
    if geometry_contract_sha256 != _canonical_sha256(geometry_contract):
        raise ValueError("geometry contract SHA256 is not reproducible")
    _verify_phase_a_contract(config)

    camera_streams_value = config.camera_execution_protocol.get("camera_streams")
    if not isinstance(camera_streams_value, (list, tuple)) or not camera_streams_value:
        raise ValueError("camera streams must be a non-empty sequence")
    camera_streams = tuple(_nonempty_text(value, "camera stream") for value in camera_streams_value)
    if len(set(camera_streams)) != len(camera_streams):
        raise ValueError("camera streams must be unique")

    output_path = _repo_output_path(config.repo_root, config.output_path)
    token = object.__new__(VerifiedPhaseAAuthorization)
    values = {
        "_provenance": _PHASE_A_TOKEN,
        "config_path": config_path,
        "config_sha256": _sha256(config.config_sha256, "config_sha256"),
        "h5_handoff_sha256": _handoff_sha256(handoff),
        "model_sha256": model_sha256,
        "geometry_receipt_sha256": hashlib.sha256(geometry_source).hexdigest(),
        "geometry_contract_sha256": geometry_contract_sha256,
        "road_plane_sha256": road_plane_sha256,
        "longitudinal_axis_sha256": longitudinal_axis_sha256,
        "static_camera_geometry_path": static_geometry_path,
        "static_camera_geometry_sha256": static_geometry_sha256,
        "road_coordinate_system": road_coordinate_system,
        "road_plane_normal": road_plane_normal,
        "road_plane_offset_m": road_plane_offset_m,
        "road_longitudinal_axis": road_longitudinal_axis,
        "max_intrinsic_condition_number": 1_000_000.0,
        "minimum_ray_plane_incidence_cosine": 0.01,
        "maximum_road_intersection_distance_m": 300.0,
        "prediction_kernel_sha256": _prediction_kernel_sha256(config),
        "camera_streams": camera_streams,
        "repo_root": config.repo_root,
        "output_path": output_path,
    }
    for field, value in values.items():
        object.__setattr__(token, field, value)
    return token


def verify_phase_a_authorization(
    phase_a: VerifiedPhaseAAuthorization,
) -> VerifiedPhaseAAuthorization:
    """Reload and re-run Phase A so its token cannot outlive any frozen input."""
    if type(phase_a) is not VerifiedPhaseAAuthorization:
        raise TypeError("phase_a must be minted by authorize_phase_a")
    try:
        provenance = phase_a._provenance
        config_path = phase_a.config_path
        repo_root = phase_a.repo_root
    except AttributeError as exc:
        raise TypeError("phase_a must be minted by authorize_phase_a") from exc
    if provenance is not _PHASE_A_TOKEN:
        raise TypeError("phase_a must be minted by authorize_phase_a")
    config = load_tumtraf_external_validation_config(config_path, repo_root)
    verified = authorize_phase_a(config)
    if verified != phase_a:
        raise ValueError("Phase A authorization differs from the current frozen inputs")
    return verified


def authorize_phase_b(
    phase_a: VerifiedPhaseAAuthorization,
    seal_manifest_path: Path,
    reference_loader: Callable[[VerifiedPredictionSeal], VerifiedPhaseBArtifact],
) -> tuple[VerifiedPredictionSeal, VerifiedPhaseBArtifact]:
    """Verify the camera-only seal completely, then and only then open reference data."""
    if not callable(reference_loader):
        raise TypeError("reference_loader must be callable")
    verified_phase_a = verify_phase_a_authorization(phase_a)
    token = _load_prediction_seal(verified_phase_a, seal_manifest_path)
    artifact = reference_loader(token)
    if not isinstance(artifact, VerifiedPhaseBArtifact):
        raise TypeError("reference_loader must return VerifiedPhaseBArtifact")
    verify_phase_b_artifact(artifact, token)
    return token, artifact


def verify_prediction_seal_artifacts(
    seal: VerifiedPredictionSeal,
) -> VerifiedPredictionSeal:
    """Re-run all file and camera checks before a seal authorizes evaluation."""
    if type(seal) is not VerifiedPredictionSeal:
        raise TypeError("prediction seal must be minted by authorize_phase_b")
    try:
        phase_a = verify_phase_a_authorization(seal.phase_a)
        seal_path = seal.seal_manifest_path
    except AttributeError as exc:
        raise TypeError("prediction seal must be minted by authorize_phase_b") from exc
    verified_path = _output_file(
        phase_a.repo_root,
        phase_a.output_path,
        seal_path,
        "prediction seal",
    )
    if _file_sha256(verified_path) != seal.seal_manifest_sha256:
        raise ValueError("prediction seal manifest SHA256 changed after authorization")
    verified = _load_prediction_seal(phase_a, seal_path)
    if verified != seal:
        raise ValueError("prediction seal token differs from the verified artifacts")
    return verified


def verify_phase_b_artifact(
    artifact: VerifiedPhaseBArtifact,
    seal: VerifiedPredictionSeal,
) -> dict[str, object]:
    """Re-read the Phase B artifact and bind it to the current verified seal."""
    if not isinstance(artifact, VerifiedPhaseBArtifact):
        raise TypeError("artifact must be VerifiedPhaseBArtifact")
    verified_seal = verify_prediction_seal_artifacts(seal)
    artifact_path = _output_file(
        verified_seal.phase_a.repo_root,
        verified_seal.phase_a.output_path,
        artifact.artifact_path,
        "Phase B artifact",
    )
    source = artifact_path.read_bytes()
    actual_sha256 = hashlib.sha256(source).hexdigest()
    if actual_sha256 != _sha256(artifact.artifact_sha256, "Phase B artifact SHA256"):
        raise ValueError("Phase B artifact SHA256 changed after sealing")
    payload = _strict_json_mapping(source, "Phase B artifact")
    if set(payload) != _PHASE_B_ARTIFACT_FIELDS:
        raise ValueError("Phase B artifact fields differ from schema version 1")
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 1
        or payload.get("artifact_kind") != "tumtraf_phase_b_evaluation_artifact"
    ):
        raise ValueError("Phase B artifact identity differs from schema version 1")
    expected_seal_sha256 = verified_seal.seal_manifest_sha256
    if (
        _sha256(artifact.prediction_seal_sha256, "prediction_seal_sha256") != expected_seal_sha256
        or payload.get("prediction_seal_sha256") != expected_seal_sha256
    ):
        raise ValueError("Phase B artifact does not bind the verified prediction seal")
    expected_files = {row.name: row.sha256 for row in verified_seal.sealed_files}
    if payload.get("sealed_files") != expected_files:
        raise ValueError("Phase B artifact does not bind the verified sealed files")
    return payload


def _load_prediction_seal(
    phase_a: VerifiedPhaseAAuthorization,
    seal_manifest_path: Path,
) -> VerifiedPredictionSeal:
    seal_path = _output_file(
        phase_a.repo_root,
        phase_a.output_path,
        seal_manifest_path,
        "prediction seal",
    )
    seal_source = seal_path.read_bytes()
    payload = _strict_json_mapping(seal_source, "prediction seal")
    if set(payload) != _SEAL_FIELDS:
        raise ValueError("prediction seal fields differ from schema version 1")
    _verify_seal_identity(payload, phase_a)

    files = payload.get("files")
    if not isinstance(files, Mapping) or set(files) != set(_SEALED_FILE_NAMES):
        raise ValueError("prediction seal must bind camera manifest, observation cache, and tracks")
    verified_files: list[VerifiedSealedFile] = []
    for name in _SEALED_FILE_NAMES:
        record = files[name]
        if not isinstance(record, Mapping) or set(record) != {"path", "sha256"}:
            raise ValueError(f"{name} seal fields differ from schema version 1")
        path = _output_file(
            phase_a.repo_root,
            phase_a.output_path,
            _nonempty_text(record.get("path"), f"{name} path"),
            name,
        )
        expected = _sha256(record.get("sha256"), f"{name} SHA256")
        if _file_sha256(path) != expected:
            raise ValueError(f"{name} SHA256 differs from the prediction seal")
        verified_files.append(VerifiedSealedFile(name=name, path=path, sha256=expected))

    sealed_camera_manifest = next(
        sealed for sealed in verified_files if sealed.name == "camera_manifest"
    )
    camera_images = _verify_camera_manifest(
        sealed_camera_manifest.path,
        sealed_camera_manifest.sha256,
        phase_a,
        _nonempty_text(payload.get("camera_stream"), "camera_stream"),
    )
    ordered_image_list_sha256 = _canonical_sha256(
        [
            {
                "path": image.path.relative_to(phase_a.repo_root).as_posix(),
                "timestamp_ns": image.timestamp_ns,
                "size_bytes": image.size_bytes,
                "sha256": image.sha256,
            }
            for image in camera_images
        ]
    )
    if payload.get("ordered_image_list_sha256") != ordered_image_list_sha256:
        raise ValueError("ordered image list SHA256 differs from the camera manifest")
    timestamp_sequence_sha256 = _canonical_sha256([image.timestamp_ns for image in camera_images])
    if payload.get("timestamp_sequence_sha256") != timestamp_sequence_sha256:
        raise ValueError("timestamp sequence SHA256 differs from the camera manifest")

    token = object.__new__(VerifiedPredictionSeal)
    values = {
        "phase_a": phase_a,
        "seal_manifest_path": seal_path,
        "seal_manifest_sha256": hashlib.sha256(seal_source).hexdigest(),
        "camera_stream": _nonempty_text(payload.get("camera_stream"), "camera_stream"),
        "config_sha256": phase_a.config_sha256,
        "h5_handoff_sha256": phase_a.h5_handoff_sha256,
        "geometry_receipt_sha256": phase_a.geometry_receipt_sha256,
        "geometry_contract_sha256": phase_a.geometry_contract_sha256,
        "road_plane_sha256": phase_a.road_plane_sha256,
        "longitudinal_axis_sha256": phase_a.longitudinal_axis_sha256,
        "model_sha256": phase_a.model_sha256,
        "prediction_kernel_sha256": phase_a.prediction_kernel_sha256,
        "ordered_image_list_sha256": ordered_image_list_sha256,
        "timestamp_sequence_sha256": timestamp_sequence_sha256,
        "sealed_files": tuple(verified_files),
        "camera_images": camera_images,
    }
    for field, value in values.items():
        object.__setattr__(token, field, value)
    return token


def _verify_phase_a_contract(config: TumtrafExternalValidationConfig) -> None:
    method = config.method_contract
    expected_method: dict[str, object] = {
        "interval_method": "ols",
        "raw_estimator": "interval_longitudinal_regression",
        "structural_conditions": {
            "min_samples": 8,
            "min_span_s": 0.4,
            "min_frame_coverage": 0.5,
            "max_source_frame_gap": 20,
        },
        "timestamp_policy": "actual_camera_timestamp",
        "affine_policy": "identity_no_reference_fit",
        "affine_slope": 1.0,
        "affine_offset_kmh": 0.0,
        "truth_refit_permitted": False,
    }
    for field, expected in expected_method.items():
        if type(method.get(field)) is not type(expected) or method.get(field) != expected:
            raise ValueError(f"Phase A method {field} differs from the frozen contract")
    geometry = config.geometry_freeze_protocol
    expected_geometry = {
        "receipt_required_before_phase_a": True,
        "geometry_source": "official_static_geometry",
        "road_plane_bound_by_receipt": True,
        "longitudinal_axis_bound_by_receipt": True,
        "reference_trajectory_may_define_geometry": False,
    }
    for field, expected in expected_geometry.items():
        if geometry.get(field) is not expected and geometry.get(field) != expected:
            raise ValueError(f"Phase A geometry {field} differs from the frozen contract")
    camera = config.camera_execution_protocol
    if (
        camera.get("timestamp_policy") != "actual_camera_timestamp_per_stream"
        or camera.get("lidar_time_offset_allowed_for_prediction") is not False
    ):
        raise ValueError("Phase A requires real camera timestamps without LiDAR offset")
    separation = config.prediction_reference_separation
    if (
        separation.get("camera_only_prediction_seal_required") is not True
        or separation.get("seal_before_reference_access") is not True
        or separation.get("reference_values_allowed_during_prediction") is not False
    ):
        raise ValueError("Phase A prediction/reference separation is not frozen")
    drive = config.drive_policy
    if (
        drive.get("raw_assets_read_only") is not True
        or drive.get("raw_asset_overwrite_permitted") is not False
    ):
        raise ValueError("raw Drive assets must remain read-only")


def _verify_seal_identity(
    payload: Mapping[str, object],
    phase_a: VerifiedPhaseAAuthorization,
) -> None:
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 1
        or payload.get("artifact_kind") != "tumtraf_camera_only_prediction_seal"
        or payload.get("dataset_id") != "tumtraf"
        or payload.get("subset") != "R2_S1"
        or payload.get("phase") != "phase_a_camera_only"
    ):
        raise ValueError("prediction seal identity differs from schema version 1")
    camera_stream = _nonempty_text(payload.get("camera_stream"), "camera_stream")
    if camera_stream not in phase_a.camera_streams:
        raise ValueError("prediction seal camera stream is not frozen")
    bindings = {
        "config_sha256": phase_a.config_sha256,
        "h5_handoff_sha256": phase_a.h5_handoff_sha256,
        "geometry_receipt_sha256": phase_a.geometry_receipt_sha256,
        "geometry_contract_sha256": phase_a.geometry_contract_sha256,
        "road_plane_sha256": phase_a.road_plane_sha256,
        "longitudinal_axis_sha256": phase_a.longitudinal_axis_sha256,
        "model_sha256": phase_a.model_sha256,
        "prediction_kernel_sha256": phase_a.prediction_kernel_sha256,
    }
    for field, expected in bindings.items():
        if payload.get(field) != expected:
            label = "config" if field == "config_sha256" else field
            raise ValueError(f"prediction seal {label} binding differs from Phase A")
    if (
        type(payload.get("affine_slope")) is not float
        or payload.get("affine_slope") != 1.0
        or type(payload.get("affine_offset_kmh")) is not float
        or payload.get("affine_offset_kmh") != 0.0
    ):
        raise ValueError("prediction seal must bind identity affine")
    if (
        payload.get("timestamp_policy") != "actual_camera_timestamp_per_stream"
        or payload.get("timestamp_source") != "image_filename_nanoseconds"
        or payload.get("fps_override_applied") is not False
        or payload.get("lidar_time_offset_applied") is not False
    ):
        raise ValueError("prediction seal timestamp binding is invalid")
    if (
        payload.get("reference_data_accessed") is not False
        or payload.get("reference_field_names") != []
    ):
        raise ValueError("prediction seal is not reference-free")
    _sha256(payload.get("ordered_image_list_sha256"), "ordered_image_list_sha256")
    _sha256(payload.get("timestamp_sequence_sha256"), "timestamp_sequence_sha256")


def _verify_camera_manifest(
    manifest_path: Path,
    expected_sha256: str,
    phase_a: VerifiedPhaseAAuthorization,
    camera_stream: str,
) -> tuple[VerifiedCameraImage, ...]:
    source = manifest_path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected_sha256:
        raise ValueError("camera_manifest SHA256 changed before parsing")
    payload = _strict_json_mapping(source, "camera manifest")
    if set(payload) != _CAMERA_MANIFEST_FIELDS:
        raise ValueError("camera manifest fields differ from schema version 1")
    if (
        type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 1
        or payload.get("artifact_kind") != "tumtraf_camera_image_manifest"
        or payload.get("dataset_id") != "tumtraf"
        or payload.get("subset") != "R2_S1"
    ):
        raise ValueError("camera manifest identity differs from schema version 1")
    if payload.get("camera_stream") != camera_stream:
        raise ValueError("camera manifest camera stream differs from the prediction seal")
    if payload.get("timestamp_source") != "image_filename_nanoseconds":
        raise ValueError("camera manifest timestamp source is not filename nanoseconds")
    if (
        payload.get("reference_data_accessed") is not False
        or payload.get("reference_field_names") != []
    ):
        raise ValueError("camera manifest is not reference-free")
    images = payload.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("camera manifest images must be a non-empty list")
    image_count = payload.get("image_count")
    if (
        isinstance(image_count, bool)
        or not isinstance(image_count, int)
        or image_count != len(images)
    ):
        raise ValueError("camera manifest image_count differs from images")

    filename_pattern = re.compile(
        rf"^(0|[1-9][0-9]*)_([0-9]{{9}})_{re.escape(camera_stream)}\.jpg$"
    )
    verified: list[VerifiedCameraImage] = []
    previous_timestamp_ns: int | None = None
    for index, value in enumerate(images):
        if not isinstance(value, Mapping) or set(value) != _CAMERA_IMAGE_FIELDS:
            raise ValueError(f"camera manifest image {index} fields differ from schema version 1")
        path = _repo_file(
            phase_a.repo_root,
            _nonempty_text(value.get("path"), f"camera image {index} path"),
            f"camera image {index}",
        )
        match = filename_pattern.fullmatch(path.name)
        if match is None:
            raise ValueError(f"camera image {index} basename does not match the frozen stream")
        filename_timestamp_ns = int(match.group(1)) * 1_000_000_000 + int(match.group(2))
        timestamp_ns = value.get("timestamp_ns")
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int):
            raise ValueError(f"camera image {index} timestamp_ns must be an integer")
        if timestamp_ns != filename_timestamp_ns:
            raise ValueError(f"camera image {index} basename timestamp differs from timestamp_ns")
        if previous_timestamp_ns is not None and timestamp_ns <= previous_timestamp_ns:
            raise ValueError(
                "camera image timestamps must be strictly increasing without duplicates"
            )
        previous_timestamp_ns = timestamp_ns
        size_bytes = value.get("size_bytes")
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes <= 0:
            raise ValueError(f"camera image {index} size_bytes must be a positive integer")
        if path.stat().st_size != size_bytes:
            raise ValueError(f"camera image {index} size differs from the camera manifest")
        image_sha256 = _sha256(value.get("sha256"), f"camera image {index} SHA256")
        if _file_sha256(path) != image_sha256:
            raise ValueError(f"camera image {index} SHA256 differs from the camera manifest")
        verified.append(
            VerifiedCameraImage(
                path=path,
                timestamp_ns=timestamp_ns,
                size_bytes=size_bytes,
                sha256=image_sha256,
            )
        )
    return tuple(verified)


def _prediction_kernel_sha256(config: TumtrafExternalValidationConfig) -> str:
    method = config.method_contract
    return _canonical_sha256(
        {
            "affine_offset_kmh": method["affine_offset_kmh"],
            "affine_slope": method["affine_slope"],
            "interval_method": method["interval_method"],
            "raw_estimator": method["raw_estimator"],
            "structural_conditions": method["structural_conditions"],
            "timestamp_policy": method["timestamp_policy"],
            "truth_refit_permitted": method["truth_refit_permitted"],
        }
    )


def _handoff_sha256(handoff: VerifiedH5Handoff) -> str:
    return _canonical_sha256(
        {
            "candidate_grid_hash": handoff.candidate_grid_hash,
            "candidate_namespace": handoff.candidate_namespace,
            "drive_receipt_sha256": handoff.drive_receipt_sha256,
            "ledger_sha256": handoff.ledger_sha256,
            "manifest_sha256": handoff.manifest_sha256,
            "retained_winner_candidate_id": handoff.retained_winner_candidate_id,
            "retained_winner_contract_hash": handoff.retained_winner_contract_hash,
            "source_commit": handoff.source_commit,
        }
    )


def _repo_file(repo_root: Path, value: str, label: str) -> Path:
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError(f"{label} path must be a normalized repository-relative path")
    path = repo_root.joinpath(*relative.parts)
    _reject_symlink_components(repo_root, path, label)
    if not path.is_file():
        raise ValueError(f"{label} must be a regular file")
    return path


def _verified_config_path(config: TumtrafExternalValidationConfig) -> Path:
    path = config.config_path
    path = path if path.is_absolute() else config.repo_root / path
    try:
        path.relative_to(config.repo_root)
    except ValueError as exc:
        raise ValueError("config path must be inside the repository") from exc
    _reject_symlink_components(config.repo_root, path, "config")
    if not path.is_file():
        raise ValueError("config must be a regular file")
    if _file_sha256(path) != _sha256(config.config_sha256, "config_sha256"):
        raise ValueError("config SHA256 differs from the loaded configuration")
    return path


def _repo_output_path(repo_root: Path, output_path: Path) -> Path:
    path = output_path if output_path.is_absolute() else repo_root / output_path
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError("versioned output directory must be normalized")
    try:
        path.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError("versioned output directory must be inside the repository") from exc
    _reject_symlink_components(repo_root, path, "versioned output directory")
    return path


def _output_file(repo_root: Path, output_path: Path, value: Path | str, label: str) -> Path:
    path = value if isinstance(value, Path) else Path(value)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{label} path must be normalized")
    path = path if path.is_absolute() else repo_root / path
    try:
        path.relative_to(output_path)
    except ValueError as exc:
        raise ValueError(f"{label} must be inside the versioned output directory") from exc
    _reject_symlink_components(repo_root, path, label)
    if not path.is_file():
        raise ValueError(f"{label} must be a regular file")
    return path


def _reject_symlink_components(repo_root: Path, path: Path, label: str) -> None:
    try:
        relative = path.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError(f"{label} path must be inside the repository") from exc
    current = repo_root
    if current.is_symlink():
        raise ValueError(f"{label} path cannot contain symbolic links")
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"{label} path cannot contain symbolic links")


def _strict_json_mapping(source: bytes, label: str) -> dict[str, object]:
    def pairs(values: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in values:
            if key in result:
                raise ValueError(f"duplicate JSON key in {label}: {key}")
            result[key] = value
        return result

    try:
        payload = json.loads(source.decode("utf-8"), object_pairs_hook=pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid {label} JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _strict_section(value: object, fields: set[str], label: str) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"{label} fields differ from the frozen contract")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must be strings")
    return dict(value)


def _unit_vector3(value: object, field: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{field} must contain three numbers")
    vector = tuple(_finite_number(item, field) for item in value)
    length = math.sqrt(sum(item * item for item in vector))
    if not math.isclose(length, 1.0, abs_tol=1e-9, rel_tol=0.0):
        raise ValueError(f"{field} must be a unit vector")
    return vector[0], vector[1], vector[2]


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _canonical_sha256(payload: object) -> str:
    source = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(source).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text(mapping: Mapping[str, object], field: str) -> str:
    return _nonempty_text(mapping.get(field), field)


def _nonempty_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value


def _sha256(value: object, field: str) -> str:
    text = _nonempty_text(value, field)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{field} must be a lowercase SHA256")
    return text
