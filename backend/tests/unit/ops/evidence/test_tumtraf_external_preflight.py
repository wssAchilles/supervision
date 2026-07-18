from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from typing import Any

import pytest
from ops.evidence.tumtraf_external_validation.contracts import (
    TumtrafExternalValidationConfig,
    VerifiedH5Handoff,
)
from ops.evidence.tumtraf_external_validation.preflight import (
    VerifiedCameraImage,
    VerifiedPhaseAAuthorization,
    VerifiedPhaseBArtifact,
    VerifiedPredictionSeal,
    authorize_phase_a,
    authorize_phase_b,
    verify_prediction_seal_artifacts,
)

_STREAM = "s110_camera_basler_south1_8mm"


def _sha256(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def _canonical_sha256(payload: object) -> str:
    return _sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    source = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(source)
    return _sha256(source)


def _geometry_payload(*, reference_derived: bool = False) -> dict[str, Any]:
    road_plane = {
        "coordinate_system": "map",
        "normal": [0.0, 0.0, 1.0],
        "offset_m": 0.0,
    }
    longitudinal_axis = [1.0, 0.0, 0.0]
    projection_gates = {
        "max_intrinsic_condition_number": 1_000_000.0,
        "min_ray_plane_incidence_cosine": 0.01,
        "max_road_intersection_distance_m": 300.0,
    }
    contract = {
        "geometry_source": "official_static_geometry",
        "static_camera_geometry_path": "data/tests/tumtraf_static_geometry.json",
        "static_camera_geometry_sha256": _sha256(b"{}"),
        "road_plane": road_plane,
        "longitudinal_axis": longitudinal_axis,
        "projection_gates": projection_gates,
        "longitudinal_axis_sha256": _canonical_sha256(longitudinal_axis),
        "reference_derived": reference_derived,
        "road_plane_sha256": _canonical_sha256(road_plane),
    }
    return {
        "schema_version": 1,
        "artifact_kind": "tumtraf_r2_s1_official_static_geometry_freeze_receipt",
        "dataset_id": "tumtraf",
        "subset": "R2_S1",
        **contract,
        "geometry_contract_sha256": _sha256(
            json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
        ),
    }


def _config(tmp_path: Path, model_sha256: str) -> TumtrafExternalValidationConfig:
    config_path = tmp_path / "data/tests/tumtraf.yaml"
    config_source = b"synthetic versioned TUMTraf external config\n"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_bytes(config_source)
    return TumtrafExternalValidationConfig(
        config_path=config_path,
        config_sha256=_sha256(config_source),
        repo_root=tmp_path,
        schema_version=1,
        config_kind="tumtraf_r2_s1_retained_ols_external_validation",
        dataset_id="tumtraf",
        subset="R2_S1",
        split="external_validation",
        source_artifact_contract={},
        h5_handoff={},
        method_contract={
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
        },
        upstream_runtime={"model_path": "model.pt", "model_sha256": model_sha256},
        geometry_freeze_protocol={
            "receipt_path": "data/tests/tumtraf_geometry.json",
            "receipt_required_before_phase_a": True,
            "geometry_source": "official_static_geometry",
            "road_plane_bound_by_receipt": True,
            "longitudinal_axis_bound_by_receipt": True,
            "reference_trajectory_may_define_geometry": False,
        },
        camera_execution_protocol={
            "camera_streams": [_STREAM, "s110_camera_basler_south2_8mm"],
            "timestamp_policy": "actual_camera_timestamp_per_stream",
            "lidar_time_offset_allowed_for_prediction": False,
        },
        reference_protocol={},
        prediction_reference_separation={
            "camera_only_prediction_seal_required": True,
            "seal_before_reference_access": True,
            "reference_values_allowed_during_prediction": False,
        },
        evaluation_protocol={},
        access_policy={},
        drive_policy={
            "raw_assets_read_only": True,
            "raw_asset_overwrite_permitted": False,
        },
        stop_protocol={},
        output_path=tmp_path / "data/outputs/evidence/tumtraf/external_v1",
    )


def _handoff() -> VerifiedH5Handoff:
    return VerifiedH5Handoff(
        manifest_sha256="1" * 64,
        ledger_sha256="2" * 64,
        drive_receipt_sha256="3" * 64,
        source_commit="4" * 40,
        candidate_namespace="utfpr_h5_interval_regression_v1",
        candidate_grid_hash="5" * 64,
        retained_winner_candidate_id="interval_ols_stage_isolated",
        retained_winner_contract_hash="6" * 64,
    )


def _phase_a(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reference_derived: bool = False,
) -> VerifiedPhaseAAuthorization:
    model = b"frozen model"
    (tmp_path / "model.pt").write_bytes(model)
    static_geometry = tmp_path / "data/tests/tumtraf_static_geometry.json"
    static_geometry.parent.mkdir(parents=True, exist_ok=True)
    static_geometry.write_bytes(b"{}")
    _write_json(
        tmp_path / "data/tests/tumtraf_geometry.json",
        _geometry_payload(reference_derived=reference_derived),
    )
    config = _config(tmp_path, _sha256(model))
    calls: list[TumtrafExternalValidationConfig] = []

    def verify_handoff(value: TumtrafExternalValidationConfig) -> VerifiedH5Handoff:
        calls.append(value)
        return _handoff()

    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.preflight.verify_h5_retained_winner_handoff",
        verify_handoff,
    )
    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.preflight.load_tumtraf_external_validation_config",
        lambda path, repo_root: config,
    )
    authorization = authorize_phase_a(config)
    assert calls == [config]
    return authorization


def _seal_payload(
    tmp_path: Path,
    phase_a: VerifiedPhaseAAuthorization,
) -> tuple[Path, dict[str, Any]]:
    output = tmp_path / "data/outputs/evidence/tumtraf/external_v1"
    image_dir = tmp_path / "data/cache/evidence/raw/tumtraf/R2_S1" / _STREAM
    images: list[dict[str, object]] = []
    for timestamp_ns, source in (
        (1_700_000_000_100_000_000, b"first jpeg"),
        (1_700_000_000_200_000_000, b"second jpeg"),
    ):
        seconds, nanoseconds = divmod(timestamp_ns, 1_000_000_000)
        path = image_dir / f"{seconds}_{nanoseconds:09d}_{_STREAM}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source)
        images.append(
            {
                "path": path.relative_to(tmp_path).as_posix(),
                "timestamp_ns": timestamp_ns,
                "size_bytes": len(source),
                "sha256": _sha256(source),
            }
        )
    camera_manifest = {
        "schema_version": 1,
        "artifact_kind": "tumtraf_camera_image_manifest",
        "dataset_id": "tumtraf",
        "subset": "R2_S1",
        "camera_stream": _STREAM,
        "timestamp_source": "image_filename_nanoseconds",
        "reference_data_accessed": False,
        "reference_field_names": [],
        "image_count": len(images),
        "images": images,
    }
    files: dict[str, dict[str, str]] = {}
    for name, source in (
        (
            "camera_manifest",
            json.dumps(camera_manifest, sort_keys=True, separators=(",", ":")).encode(),
        ),
        ("observation_cache", b'{"timestamp_ns":1000000000}\n'),
        ("tracks", b'{"tracker_id":1}\n'),
    ):
        path = output / _STREAM / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source)
        files[name] = {
            "path": path.relative_to(tmp_path).as_posix(),
            "sha256": _sha256(source),
        }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "artifact_kind": "tumtraf_camera_only_prediction_seal",
        "dataset_id": "tumtraf",
        "subset": "R2_S1",
        "phase": "phase_a_camera_only",
        "camera_stream": _STREAM,
        "config_sha256": phase_a.config_sha256,
        "h5_handoff_sha256": phase_a.h5_handoff_sha256,
        "geometry_receipt_sha256": phase_a.geometry_receipt_sha256,
        "geometry_contract_sha256": phase_a.geometry_contract_sha256,
        "road_plane_sha256": phase_a.road_plane_sha256,
        "longitudinal_axis_sha256": phase_a.longitudinal_axis_sha256,
        "model_sha256": phase_a.model_sha256,
        "prediction_kernel_sha256": phase_a.prediction_kernel_sha256,
        "affine_slope": 1.0,
        "affine_offset_kmh": 0.0,
        "timestamp_policy": "actual_camera_timestamp_per_stream",
        "timestamp_source": "image_filename_nanoseconds",
        "fps_override_applied": False,
        "lidar_time_offset_applied": False,
        "reference_data_accessed": False,
        "reference_field_names": [],
        "ordered_image_list_sha256": _canonical_sha256(images),
        "timestamp_sequence_sha256": _canonical_sha256([row["timestamp_ns"] for row in images]),
        "files": files,
    }
    return output / "south1_prediction_seal.json", payload


def _phase_b_artifact(
    tmp_path: Path,
    seal: VerifiedPredictionSeal,
) -> VerifiedPhaseBArtifact:
    payload = {
        "schema_version": 1,
        "artifact_kind": "tumtraf_phase_b_evaluation_artifact",
        "prediction_seal_sha256": seal.seal_manifest_sha256,
        "sealed_files": {row.name: row.sha256 for row in seal.sealed_files},
        "reference_sources": [],
        "predictions": [],
    }
    path = (
        tmp_path / "data/outputs/evidence/tumtraf/external_v1" / _STREAM / "phase_b_evaluation.json"
    )
    return VerifiedPhaseBArtifact(
        artifact_path=path,
        artifact_sha256=_write_json(path, payload),
        prediction_seal_sha256=seal.seal_manifest_sha256,
    )


def test_phase_a_verifies_handoff_model_and_official_geometry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authorization = _phase_a(tmp_path, monkeypatch)

    assert isinstance(authorization, VerifiedPhaseAAuthorization)
    assert authorization.config_path == tmp_path / "data/tests/tumtraf.yaml"
    assert authorization.model_sha256 == _sha256(b"frozen model")
    assert authorization.geometry_contract_sha256 == _geometry_payload()["geometry_contract_sha256"]
    assert authorization.road_coordinate_system == "map"
    assert authorization.road_plane_normal == (0.0, 0.0, 1.0)
    assert authorization.road_longitudinal_axis == (1.0, 0.0, 0.0)
    assert authorization.static_camera_geometry_sha256 == _sha256(b"{}")
    assert authorization.camera_streams == (
        _STREAM,
        "s110_camera_basler_south2_8mm",
    )
    with pytest.raises(FrozenInstanceError):
        authorization.model_sha256 = "0" * 64  # type: ignore[misc]


def test_phase_a_rejects_reference_derived_geometry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="reference-derived"):
        _phase_a(tmp_path, monkeypatch, reference_derived=True)


@pytest.mark.parametrize("field", ("road_plane", "longitudinal_axis"))
def test_phase_a_recomputes_canonical_geometry_value_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    model = b"frozen model"
    (tmp_path / "model.pt").write_bytes(model)
    static_geometry = tmp_path / "data/tests/tumtraf_static_geometry.json"
    static_geometry.parent.mkdir(parents=True, exist_ok=True)
    static_geometry.write_bytes(b"{}")
    payload = _geometry_payload()
    if field == "road_plane":
        payload[field]["offset_m"] = 1.0
    else:
        payload[field] = [0.0, 1.0, 0.0]
    contract = {
        key: value
        for key, value in payload.items()
        if key
        not in {
            "schema_version",
            "artifact_kind",
            "dataset_id",
            "subset",
            "geometry_contract_sha256",
        }
    }
    payload["geometry_contract_sha256"] = _canonical_sha256(contract)
    _write_json(tmp_path / "data/tests/tumtraf_geometry.json", payload)
    monkeypatch.setattr(
        "ops.evidence.tumtraf_external_validation.preflight.verify_h5_retained_winner_handoff",
        lambda _: _handoff(),
    )

    with pytest.raises(ValueError, match=field.replace("_", " ")):
        authorize_phase_a(_config(tmp_path, _sha256(model)))


def test_phase_b_verifies_seal_before_reference_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    _write_json(seal_path, payload)
    calls: list[VerifiedPredictionSeal] = []

    def load_reference(seal: VerifiedPredictionSeal) -> VerifiedPhaseBArtifact:
        calls.append(seal)
        return _phase_b_artifact(tmp_path, seal)

    seal, reference = authorize_phase_b(phase_a, seal_path, load_reference)

    assert isinstance(seal, VerifiedPredictionSeal)
    assert seal.camera_stream == _STREAM
    assert seal.camera_images == (
        VerifiedCameraImage(
            path=tmp_path
            / "data/cache/evidence/raw/tumtraf/R2_S1"
            / _STREAM
            / f"1700000000_100000000_{_STREAM}.jpg",
            timestamp_ns=1_700_000_000_100_000_000,
            size_bytes=len(b"first jpeg"),
            sha256=_sha256(b"first jpeg"),
        ),
        VerifiedCameraImage(
            path=tmp_path
            / "data/cache/evidence/raw/tumtraf/R2_S1"
            / _STREAM
            / f"1700000000_200000000_{_STREAM}.jpg",
            timestamp_ns=1_700_000_000_200_000_000,
            size_bytes=len(b"second jpeg"),
            sha256=_sha256(b"second jpeg"),
        ),
    )
    assert isinstance(reference, VerifiedPhaseBArtifact)
    assert reference.prediction_seal_sha256 == seal.seal_manifest_sha256
    assert calls == [seal]
    with pytest.raises(FrozenInstanceError):
        seal.camera_stream = "changed"  # type: ignore[misc]


def test_phase_b_rejects_loader_that_ignores_verified_seal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    _write_json(seal_path, payload)

    with pytest.raises(TypeError, match="VerifiedPhaseBArtifact"):
        authorize_phase_b(phase_a, seal_path, lambda _: "unsealed scalar")
    with pytest.raises(TypeError):
        VerifiedPredictionSeal(phase_a=phase_a)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        VerifiedPhaseAAuthorization(config_path=phase_a.config_path)  # type: ignore[call-arg]


def test_phase_b_rejects_forged_phase_a_before_reference_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    forged = object.__new__(VerifiedPhaseAAuthorization)
    for field in fields(VerifiedPhaseAAuthorization):
        object.__setattr__(forged, field.name, getattr(phase_a, field.name))
    object.__setattr__(forged, "_provenance", object())
    called = False

    def load_reference(_: VerifiedPredictionSeal) -> VerifiedPhaseBArtifact:
        nonlocal called
        called = True
        raise AssertionError("reference loader must not run")

    with pytest.raises(TypeError, match="minted by authorize_phase_a"):
        authorize_phase_b(forged, tmp_path / "missing-seal.json", load_reference)
    assert called is False


@pytest.mark.parametrize(
    ("relative_path", "message"),
    (
        ("data/tests/tumtraf.yaml", "config SHA256"),
        ("model.pt", "model SHA256"),
        ("data/tests/tumtraf_geometry.json", "geometry receipt"),
    ),
)
def test_phase_b_reverifies_phase_a_inputs_before_reference_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative_path: str,
    message: str,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    _write_json(seal_path, payload)
    path = tmp_path / relative_path
    path.write_bytes(path.read_bytes() + b"tampered")
    called = False

    def load_reference(_: VerifiedPredictionSeal) -> VerifiedPhaseBArtifact:
        nonlocal called
        called = True
        raise AssertionError("reference loader must not run")

    with pytest.raises(ValueError, match=message):
        authorize_phase_b(phase_a, seal_path, load_reference)
    assert called is False


def test_prediction_seal_reverification_rechecks_phase_a_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    _write_json(seal_path, payload)
    seal, _ = authorize_phase_b(
        phase_a,
        seal_path,
        lambda verified: _phase_b_artifact(tmp_path, verified),
    )
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(model_path.read_bytes() + b"tampered")

    with pytest.raises(ValueError, match="model SHA256"):
        verify_prediction_seal_artifacts(seal)


def test_prediction_seal_reverification_rejects_missing_or_tampered_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    _write_json(seal_path, payload)
    seal, _ = authorize_phase_b(
        phase_a,
        seal_path,
        lambda verified: _phase_b_artifact(tmp_path, verified),
    )

    missing = seal_path.with_name("missing.json")
    seal_path.rename(missing)
    with pytest.raises(ValueError, match="prediction seal"):
        verify_prediction_seal_artifacts(seal)
    missing.rename(seal_path)
    seal_path.write_bytes(seal_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="prediction seal.*SHA256"):
        verify_prediction_seal_artifacts(seal)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("reference_data_accessed", True, "reference-free"),
        ("config_sha256", "0" * 64, "config"),
        ("affine_slope", 2.0, "identity affine"),
        ("timestamp_source", "lidar_aligned", "timestamp"),
    ),
)
def test_phase_b_invalid_seal_never_calls_reference_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
    message: str,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    payload[field] = value
    _write_json(seal_path, payload)
    calls = 0

    def load_reference(_: VerifiedPredictionSeal) -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(ValueError, match=message):
        authorize_phase_b(phase_a, seal_path, load_reference)
    assert calls == 0


def test_phase_b_tampered_file_never_calls_reference_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    _write_json(seal_path, payload)
    tracked = tmp_path / payload["files"]["tracks"]["path"]
    tracked.write_bytes(tracked.read_bytes() + b"tampered")
    called = False

    def load_reference(_: VerifiedPredictionSeal) -> None:
        nonlocal called
        called = True

    with pytest.raises(ValueError, match="tracks SHA256"):
        authorize_phase_b(phase_a, seal_path, load_reference)
    assert called is False


def test_phase_b_rejects_raw_or_drive_path_as_sealed_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    raw_path = tmp_path / "data/cache/evidence/raw/tumtraf/camera_manifest.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(b"raw")
    payload["files"]["camera_manifest"] = {
        "path": raw_path.relative_to(tmp_path).as_posix(),
        "sha256": _sha256(b"raw"),
    }
    _write_json(seal_path, payload)
    called = False

    def load_reference(_: VerifiedPredictionSeal) -> None:
        nonlocal called
        called = True

    with pytest.raises(ValueError, match="versioned output directory"):
        authorize_phase_b(phase_a, seal_path, load_reference)
    assert called is False


def _camera_manifest(tmp_path: Path, seal_payload: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    path = tmp_path / seal_payload["files"]["camera_manifest"]["path"]
    return path, json.loads(path.read_text(encoding="utf-8"))


def _reseal_camera_manifest(
    tmp_path: Path,
    seal_payload: dict[str, Any],
    manifest_path: Path,
    manifest: dict[str, Any],
    *,
    bind_sequences: bool = True,
) -> None:
    source = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest_path.write_bytes(source)
    seal_payload["files"]["camera_manifest"]["sha256"] = _sha256(source)
    if bind_sequences:
        seal_payload["ordered_image_list_sha256"] = _canonical_sha256(manifest["images"])
        seal_payload["timestamp_sequence_sha256"] = _canonical_sha256(
            [row["timestamp_ns"] for row in manifest["images"]]
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("timestamp_mismatch", "basename timestamp"),
        ("non_increasing", "strictly increasing"),
        ("reference_accessed", "reference-free"),
        ("wrong_stream", "camera stream"),
        ("bad_basename", "basename"),
    ),
)
def test_phase_b_rejects_camera_manifest_semantic_drift_before_reference_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    message: str,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    manifest_path, manifest = _camera_manifest(tmp_path, payload)
    if mutation == "timestamp_mismatch":
        manifest["images"][0]["timestamp_ns"] += 1
    elif mutation == "non_increasing":
        manifest["images"].reverse()
    elif mutation == "reference_accessed":
        manifest["reference_data_accessed"] = True
    elif mutation == "wrong_stream":
        manifest["camera_stream"] = "s110_camera_basler_south2_8mm"
    else:
        image_path = tmp_path / manifest["images"][0]["path"]
        renamed = image_path.with_name("invalid.jpg")
        image_path.rename(renamed)
        manifest["images"][0]["path"] = renamed.relative_to(tmp_path).as_posix()
    _reseal_camera_manifest(tmp_path, payload, manifest_path, manifest)
    _write_json(seal_path, payload)
    calls = 0

    def load_reference(_: VerifiedPredictionSeal) -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(ValueError, match=message):
        authorize_phase_b(phase_a, seal_path, load_reference)
    assert calls == 0


def test_phase_b_recomputes_image_sequence_hash_before_reference_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    payload["ordered_image_list_sha256"] = "0" * 64
    _write_json(seal_path, payload)
    called = False

    def load_reference(_: VerifiedPredictionSeal) -> None:
        nonlocal called
        called = True

    with pytest.raises(ValueError, match="ordered image list SHA256"):
        authorize_phase_b(phase_a, seal_path, load_reference)
    assert called is False


def test_phase_b_rejects_symlink_camera_image_before_reference_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    manifest_path, manifest = _camera_manifest(tmp_path, payload)
    first = tmp_path / manifest["images"][0]["path"]
    target = first.with_name("target.jpg")
    first.rename(target)
    first.symlink_to(target)
    _reseal_camera_manifest(tmp_path, payload, manifest_path, manifest)
    _write_json(seal_path, payload)
    called = False

    def load_reference(_: VerifiedPredictionSeal) -> None:
        nonlocal called
        called = True

    with pytest.raises(ValueError, match="symbolic links"):
        authorize_phase_b(phase_a, seal_path, load_reference)
    assert called is False


@pytest.mark.parametrize(
    ("replacement", "message"),
    ((b"larger replacement", "size"), (b"other jpeg", "SHA256")),
)
def test_phase_b_rejects_camera_image_integrity_drift_before_reference_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: bytes,
    message: str,
) -> None:
    phase_a = _phase_a(tmp_path, monkeypatch)
    seal_path, payload = _seal_payload(tmp_path, phase_a)
    _, manifest = _camera_manifest(tmp_path, payload)
    image_path = tmp_path / manifest["images"][0]["path"]
    image_path.write_bytes(replacement)
    _write_json(seal_path, payload)
    called = False

    def load_reference(_: VerifiedPredictionSeal) -> None:
        nonlocal called
        called = True

    with pytest.raises(ValueError, match=message):
        authorize_phase_b(phase_a, seal_path, load_reference)
    assert called is False
