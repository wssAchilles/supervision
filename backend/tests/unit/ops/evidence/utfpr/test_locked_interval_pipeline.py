from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from infrastructure.benchmarks.utfpr_geometry import load_utfpr_geometry
from ops.evidence.core import (
    canonical_hash,
    load_ground_truth_associations_csv,
    load_truth_events_csv,
    sha256_file,
    write_observation_cache,
)
from ops.evidence.fetch_drive_asset import FetchedAsset
from ops.evidence.utfpr.locked_test.execution_contract import (
    LockedGeometryBinding,
    LockedIntervalExecutionContract,
)
from ops.evidence.utfpr.metric_observation_cache.io import (
    load_metric_observation_cache,
)

_LANES = b"""<?xml version="1.0"?>
<RegionOfInterest>
  <lanes>
    <lane id="1">
      <pTopLeft x="0" y="0"/><pTopRight x="100" y="0"/>
      <pBotLeft x="0" y="1000"/><pBotRight x="100" y="1000"/>
    </lane>
    <measure id="1">
      <pTopLeft x="10" y="10"/><pTopRight x="90" y="10"/>
      <pBotLeft x="10" y="900"/><pBotRight x="90" y="900"/>
    </measure>
    <lane id="2">
      <pTopLeft x="200" y="0"/><pTopRight x="300" y="0"/>
      <pBotLeft x="200" y="1000"/><pBotRight x="300" y="1000"/>
    </lane>
    <measure id="2">
      <pTopLeft x="210" y="10"/><pTopRight x="290" y="10"/>
      <pBotLeft x="210" y="900"/><pBotRight x="290" y="900"/>
    </measure>
    <lane id="3">
      <pTopLeft x="400" y="0"/><pTopRight x="500" y="0"/>
      <pBotLeft x="400" y="1000"/><pBotRight x="500" y="1000"/>
    </lane>
    <measure id="3">
      <pTopLeft x="410" y="10"/><pTopRight x="490" y="10"/>
      <pBotLeft x="410" y="900"/><pBotRight x="490" y="900"/>
    </measure>
  </lanes>
  <nLanes total="3"/>
</RegionOfInterest>
"""
_MATRIX = b"1 0 0\n0 1 0\n0 0 1\n\n1 0 0\n0 1 0\n0 0 1\n\n1 0 0\n0 1 0\n0 0 1"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _pipeline() -> Any:
    try:
        from ops.evidence.utfpr.locked_test import pipeline
    except ModuleNotFoundError as exc:
        raise AssertionError("locked interval artifact pipeline is not implemented") from exc
    return pipeline


def _truth_xml() -> bytes:
    return b"""<GroundTruthRoot><gtruth>
<vehicle iframe="0" lane="1" moto="False" plate="True" radar="True" sema="False">
  <region x="10" y="10" w="20" h="20"/>
  <radar frame_start="0" frame_end="15" speed="50.0"/>
</vehicle>
</gtruth></GroundTruthRoot>"""


def _observations() -> list[dict[str, object]]:
    return [
        {
            "frame_index": frame,
            "timestamp_s": frame / 30.15,
            "tracker_id": 7,
            "class_id": 2,
            "class_name": "car",
            "bbox": [10.0, 10.0 + frame, 30.0, 30.0 + frame],
            "detection_confidence": 0.9,
            "ground_contact_point": [20.0, 30.0 + frame],
            "world_point": [20.0, 30.0 + frame],
            "calibration_quality": 0.8,
        }
        for frame in range(16)
    ]


def _synthetic_geometry_contract(
    contract: LockedIntervalExecutionContract,
) -> LockedIntervalExecutionContract:
    from ops.evidence.utfpr.locked_test.pipeline import _projection_config
    from ops.evidence.utfpr.metric_observation_cache.contracts import projection_contract

    lanes_sha256 = _sha256(_LANES)
    matrix_sha256 = _sha256(_MATRIX)
    geometry = {
        set_id: LockedGeometryBinding(
            verified_partitions=binding.verified_partitions,
            projection_partition=binding.projection_partition,
            selection_rule=binding.selection_rule,
            partitions={
                partition: {
                    "lanes_sha256": lanes_sha256,
                    "matrix_sha256": matrix_sha256,
                }
                for partition in binding.verified_partitions
            },
        )
        for set_id, binding in contract.geometry.items()
    }
    projection = projection_contract(_projection_config(contract.metric_projection))
    projection_hashes = {
        set_id: canonical_hash(
            {
                "projection_contract": projection,
                "geometry_asset_group": (
                    f"utfpr_official_{binding.projection_partition.lower()}_geometry"
                ),
                "lanes_sha256": lanes_sha256,
                "matrix_sha256": matrix_sha256,
            }
        )
        for set_id, binding in contract.geometry.items()
    }
    metric_projection = dict(contract.metric_projection)
    metric_projection["metric_observation_projection_hashes"] = projection_hashes
    return replace(contract, geometry=geometry, metric_projection=metric_projection)


def _install_synthetic_contract_validator(
    pipeline: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def validate(value: LockedIntervalExecutionContract) -> LockedIntervalExecutionContract:
        canonical = LockedIntervalExecutionContract.from_yaml(
            value.source_path,
            expected_source_hash=value.source_hash,
        )
        assert canonical.source_path == Path(os.path.abspath(value.source_path))
        assert canonical.source_hash == value.source_hash
        expected = _synthetic_geometry_contract(canonical)
        assert value == expected
        return expected

    # Synthetic geometry is the only intentionally resealed part; all other
    # canonical/source provenance checks remain active in this test harness.
    monkeypatch.setattr(pipeline, "validate_locked_execution_contract", validate)


def _fixture(
    repo_root: Path,
    set_id: str,
    *,
    mismatched_set02_matrix: bool = False,
    mismatched_test_file_id: bool = False,
    monkeypatch: pytest.MonkeyPatch | None = None,
    synthetic_contract: bool = False,
) -> tuple[LockedIntervalExecutionContract, Path, Any, list[dict[str, object]]]:
    source_root = Path(__file__).resolve().parents[6]
    config_dir = repo_root / "data/tests"
    config_dir.mkdir(parents=True)
    for name in (
        "utfpr_evidence.yaml",
        "thesis_datasets.yaml",
        "utfpr_public_assets.yaml",
        "utfpr_metric_observation_cache_v1.yaml",
        "utfpr_locked_interval_execution_v1.yaml",
    ):
        (config_dir / name).write_bytes((source_root / "data/tests" / name).read_bytes())
    contract_source_path = config_dir / "utfpr_locked_interval_execution_v1.yaml"
    contract = LockedIntervalExecutionContract.from_yaml(contract_source_path)
    if synthetic_contract:
        if monkeypatch is None:
            raise TypeError("monkeypatch is required for synthetic_contract")
        contract = _synthetic_geometry_contract(contract)
        _install_synthetic_contract_validator(_pipeline(), monkeypatch)
    model_path = source_root / "yolo11n.pt"
    if not model_path.is_file() and source_root.parent.name == ".worktrees":
        model_path = source_root.parents[1] / "yolo11n.pt"

    bindings = contract.test_sets[set_id]
    video_binding = bindings["video"]
    xml_binding = bindings["xml"]
    video_id = video_binding.asset_id
    xml_id = xml_binding.asset_id
    video_bytes = f"video:{set_id}".encode()
    xml_bytes = _truth_xml()
    test_assets = {"video": video_binding, "xml": xml_binding}
    partitions = contract.geometry[set_id].verified_partitions
    geometry_payloads: dict[str, bytes] = {}
    for partition in partitions:
        geometry_payloads[f"{partition}_lanes.xml"] = _LANES
        matrix = _MATRIX
        if mismatched_set02_matrix and partition == "Set02b":
            matrix += b"\n0"
        geometry_payloads[f"{partition}_matrix.txt"] = matrix
    payloads = {xml_id: xml_bytes, **geometry_payloads}
    calls: list[dict[str, object]] = []

    def fetcher(**kwargs: object) -> FetchedAsset:
        calls.append(dict(kwargs))
        asset_id = str(kwargs["asset_id"])
        dataset_id = str(kwargs["dataset_id"])
        output_root = Path(kwargs["output_root"])
        if dataset_id == "utfpr":
            local_path = output_root / "utfpr" / set_id / asset_id
            binding = test_assets["video" if asset_id == video_id else "xml"]
            size_bytes = binding.size_bytes
            drive_md5 = binding.drive_md5
            config_sha256 = contract.config_hashes["thesis_datasets_sha256"]
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if asset_id == video_id:
                with local_path.open("wb") as handle:
                    handle.write(video_bytes)
                    handle.truncate(size_bytes)
            else:
                local_path.write_bytes(xml_bytes + b" " * (size_bytes - len(xml_bytes)))
        else:
            partition = asset_id.split("_", 1)[0]
            suffix = "lanes.xml" if asset_id.endswith("lanes.xml") else "matrix.txt"
            local_path = output_root / "utfpr" / partition / suffix
            size_bytes = len(payloads[asset_id])
            drive_md5 = "c" * 32
            config_sha256 = contract.config_hashes["public_geometry_sha256"]
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(payloads[asset_id])
        return FetchedAsset(
            dataset_id=dataset_id,
            asset_id=asset_id,
            file_id=(
                "wrong-drive-file"
                if mismatched_test_file_id and asset_id == video_id
                else (
                    test_assets["video" if asset_id == video_id else "xml"].file_id
                    if dataset_id == "utfpr"
                    else f"synthetic:{asset_id}"
                )
            ),
            local_path=local_path,
            size_bytes=size_bytes,
            drive_md5=drive_md5,
            sha256=sha256_file(local_path),
            config_sha256=config_sha256,
            extracted_path=None,
        )

    return contract, model_path, fetcher, calls


def _prepare_stub(
    repo_root: Path,
    set_id: str,
    contract: LockedIntervalExecutionContract,
    prepared: list[dict[str, object]],
    *,
    metadata_override: dict[str, object] | None = None,
) -> Any:
    def prepare_observation_cache(config_path: Path, **kwargs: object) -> str:
        prepared.append({"config_path": config_path, **kwargs})
        output_dir = Path(kwargs["output_dir"])
        video_sha = sha256_file(repo_root / f"data/utfpr/{set_id}/{set_id}_video01.h264")
        truth_sha = sha256_file(repo_root / f"data/utfpr/{set_id}/{set_id}_video01.xml")
        metadata = {
            "dataset_id": "utfpr",
            "set_id": set_id,
            "split": "test",
            "clip": f"{set_id}_video01.h264",
            "camera_id": f"utfpr_{set_id.lower()}",
            "model_hash": contract.model_sha256,
            "video_hash": video_sha,
            "truth_hash": truth_sha,
            "calibration_config_hash": contract.config_hashes["utfpr_evidence_sha256"],
            "pilot_only": False,
            "calibration_source": "utfpr_pixel_proxy",
            "calibration_mode": "utfpr_pixel_proxy",
            "metric_speed_admitted": False,
            "metric_units": "pixel_proxy_not_meters",
        }
        metadata.update(metadata_override or {})
        return write_observation_cache(output_dir, _observations(), metadata)

    return prepare_observation_cache


@pytest.mark.parametrize("set_id", ["Set02", "Set04", "Set05"])
def test_prepare_locked_set_artifacts_round_trips_frozen_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    set_id: str,
) -> None:
    pipeline = _pipeline()
    contract, model_path, fetcher, calls = _fixture(
        tmp_path,
        set_id,
        monkeypatch=monkeypatch,
        synthetic_contract=True,
    )
    prepared: list[dict[str, object]] = []

    synthetic_lanes = tmp_path / "synthetic_lanes.xml"
    synthetic_matrix = tmp_path / "synthetic_matrix.txt"
    synthetic_lanes.write_bytes(_LANES)
    synthetic_matrix.write_bytes(_MATRIX)
    monkeypatch.setattr(
        pipeline,
        "load_utfpr_geometry",
        lambda *_: load_utfpr_geometry(synthetic_lanes, synthetic_matrix),
    )

    real_build_queue = pipeline.build_structure_evaluation_queue
    queue_inputs: list[object] = []

    def build_queue(frozen: object, observations: object) -> object:
        queue_inputs.append(observations)
        return real_build_queue(frozen, observations)

    monkeypatch.setattr(
        pipeline,
        "prepare_observation_cache",
        _prepare_stub(tmp_path, set_id, contract, prepared),
    )
    monkeypatch.setattr(pipeline, "build_structure_evaluation_queue", build_queue)

    result = pipeline.prepare_locked_set_artifacts(
        contract,
        set_id,
        repo_root=tmp_path,
        model_path=model_path,
        fetcher=fetcher,
    )

    partitions = ("Set02a", "Set02b") if set_id == "Set02" else (set_id,)
    expected_calls = [
        ("thesis_datasets.yaml", "utfpr", f"{set_id}_video01.h264", True),
        ("thesis_datasets.yaml", "utfpr", f"{set_id}_video01.xml", True),
        *[
            ("utfpr_public_assets.yaml", f"utfpr_official_{part.lower()}_geometry", asset, False)
            for part in partitions
            for asset in (f"{part}_lanes.xml", f"{part}_matrix.txt")
        ],
    ]
    assert [
        (
            Path(call["config_path"]).name,
            call["dataset_id"],
            call["asset_id"],
            call["bootstrap_sha256"],
        )
        for call in calls
    ] == expected_calls
    assert prepared == [
        {
            "config_path": tmp_path / "data/tests/utfpr_evidence.yaml",
            "data_root": tmp_path / "data",
            "model_path": model_path,
            "output_dir": result.v1_cache_path,
            "set_id": set_id,
            "max_frames": None,
            "pilot_only": False,
        }
    ]
    assert result.root_path == (
        tmp_path / "data/cache/evidence/utfpr/locked_interval_test_v1" / set_id
    )
    assert result.clip == f"{set_id}_video01.h264"
    assert result.camera_id == f"utfpr_{set_id.lower()}"
    assert result.truth_events == tuple(load_truth_events_csv(result.truth_events_path))
    assert result.associations == tuple(load_ground_truth_associations_csv(result.association_path))
    assert len(result.truth_events) == 1
    assert result.associations[0].tracker_id == 7
    assert result.evaluation_queue.structure_eligible_count == 1
    assert queue_inputs == [result.metric_observations]
    assert queue_inputs[0] is result.metric_observations

    loaded_v2 = load_metric_observation_cache(
        result.v2_cache_path,
        expected_metric_cache_hash=result.v2_cache_hash,
    )
    assert loaded_v2.observations == result.metric_observations
    assert loaded_v2.manifest["observation_schema_version"] == 2
    assert loaded_v2.manifest["speed_calibration_applied"] is False
    assert (
        loaded_v2.manifest["projection_contract_hash"]
        == contract.metric_projection["projection_contract_hash"]
    )
    assert (
        loaded_v2.manifest["metric_observation_projection_hash"]
        == contract.metric_projection["metric_observation_projection_hashes"][set_id]
    )

    first = result.metric_observations[0]
    assert first.schema_version == 2
    assert first.frame_index == 0
    assert first.tracker_id == 7
    assert first.component_id == 7
    assert first.bbox_xyxy == (10.0, 10.0, 30.0, 30.0)
    assert first.detection_confidence == pytest.approx(0.9)
    assert first.ground_contact_point_px == (20.0, 30.0)
    assert first.ground_contact_source == "bbox_inset"
    assert first.ground_contact_sigma_px == (0.75, 1.0)
    assert first.world_point_m == pytest.approx((20.0 / 60.0, 30.0 / 60.0))
    assert first.world_covariance_m2[0] == pytest.approx((0.75**2 / 3600.0, 0.0))
    assert first.world_covariance_m2[1] == pytest.approx((0.0, 1.0 / 3600.0))
    assert first.lane_id == "1"
    first_mapping = first.to_mapping()
    assert (
        not {
            "profile_id",
            "speed_kmh",
            "speed_mps",
            "raw_speed_kmh",
        }
        & first_mapping.keys()
    )
    assert first.auxiliary_velocity_mps is None
    assert first.auxiliary_velocity_covariance_m2ps2 is None
    assert first.auxiliary_velocity_confidence is None

    assert result.source_observation_cache_hash == result.v1_cache_hash
    assert result.source_observation_manifest_sha256 == result.v1_manifest_sha256
    assert result.v2_manifest_sha256 == sha256_file(result.v2_manifest_path)
    assert result.v2_rows_sha256 == sha256_file(result.v2_rows_path)
    assert result.truth_events_sha256 == sha256_file(result.truth_events_path)
    assert result.association_csv_sha256 == sha256_file(result.association_path)
    assert result.contract_source_path == contract.source_path
    assert result.contract_source_raw_sha256 == contract.source_hash
    assert result.contract_sha256 == contract.contract_sha256
    assert result.config_source_paths == {
        "utfpr_evidence_sha256": tmp_path / "data/tests/utfpr_evidence.yaml",
        "thesis_datasets_sha256": tmp_path / "data/tests/thesis_datasets.yaml",
        "public_geometry_sha256": tmp_path / "data/tests/utfpr_public_assets.yaml",
        "metric_projection_sha256": (
            tmp_path / "data/tests/utfpr_metric_observation_cache_v1.yaml"
        ),
    }
    assert result.config_source_sha256 == {
        name: contract.config_hashes[name] for name in result.config_source_paths
    }
    assert result.metric_projection_source_path == (
        tmp_path / contract.metric_projection_source_path
    )
    assert (
        result.metric_projection_source_raw_sha256 == contract.metric_projection_source_raw_sha256
    )
    assert result.geometry_partition == ("Set02a" if set_id == "Set02" else set_id)
    assert result.geometry_paths["lanes"].parent.name == result.geometry_partition
    assert set(result.verified_geometry_paths) == set(partitions)
    assert set(result.verified_geometry_hashes) == set(partitions)
    for partition in partitions:
        assert set(result.verified_geometry_paths[partition]) == {"lanes", "matrix"}
        assert (
            result.verified_geometry_hashes[partition]
            == contract.geometry[set_id].partitions[partition]
        )
    assert set(result.asset_sha256) == {
        f"{set_id}_video01.h264",
        f"{set_id}_video01.xml",
        *(f"{part}_{suffix}" for part in partitions for suffix in ("lanes.xml", "matrix.txt")),
    }


def test_prepare_locked_set_artifacts_rejects_nonidentical_set02_geometry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _pipeline()
    contract, model_path, fetcher, calls = _fixture(
        tmp_path,
        "Set02",
        mismatched_set02_matrix=True,
        monkeypatch=monkeypatch,
        synthetic_contract=True,
    )
    monkeypatch.setattr(
        pipeline,
        "prepare_observation_cache",
        lambda *args, **kwargs: pytest.fail("V1 preparation must not start"),
    )

    with pytest.raises(ValueError, match="Set02b_matrix.txt SHA256"):
        pipeline.prepare_locked_set_artifacts(
            contract,
            "Set02",
            repo_root=tmp_path,
            model_path=model_path,
            fetcher=fetcher,
        )

    assert len(calls) == 6


def test_prepare_locked_set_artifacts_checks_contract_type_before_set_id() -> None:
    pipeline = _pipeline()

    with pytest.raises(TypeError, match="LockedIntervalExecutionContract"):
        pipeline.prepare_locked_set_artifacts(
            SimpleNamespace(),
            "Set01",
            repo_root=Path("unused"),
            model_path=Path("unused"),
        )


def test_prepare_locked_set_artifacts_rejects_resealed_contract_before_fetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _pipeline()
    repo_root = Path(__file__).resolve().parents[6]
    contract = LockedIntervalExecutionContract.from_yaml(
        repo_root / "data/tests/utfpr_locked_interval_execution_v1.yaml"
    )
    forged = replace(contract, model_sha256="f" * 64)
    monkeypatch.setattr(
        pipeline,
        "fetch_asset",
        lambda **_: pytest.fail("fetch must not run for a resealed contract"),
    )

    with pytest.raises(ValueError, match="execution contract provenance"):
        pipeline.prepare_locked_set_artifacts(
            forged,
            "Set02",
            repo_root=tmp_path,
            model_path=tmp_path / "yolo11n.pt",
        )


def test_prepare_locked_set_artifacts_rejects_drive_file_id_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _pipeline()
    contract, model_path, fetcher, calls = _fixture(
        tmp_path,
        "Set04",
        mismatched_test_file_id=True,
    )
    monkeypatch.setattr(
        pipeline,
        "prepare_observation_cache",
        lambda *args, **kwargs: pytest.fail("V1 preparation must not start"),
    )

    with pytest.raises(ValueError, match="Drive file ID"):
        pipeline.prepare_locked_set_artifacts(
            contract,
            "Set04",
            repo_root=tmp_path,
            model_path=model_path,
            fetcher=fetcher,
        )

    assert len(calls) == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("calibration_source", "metric_geometry"),
        ("calibration_mode", "metric_geometry"),
        ("metric_speed_admitted", True),
        ("metric_speed_admitted", 0),
        ("metric_units", "meters_per_second"),
    ],
)
def test_prepare_locked_set_artifacts_rejects_v1_pixel_proxy_semantic_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    pipeline = _pipeline()
    contract, model_path, fetcher, _ = _fixture(
        tmp_path,
        "Set04",
        monkeypatch=monkeypatch,
        synthetic_contract=True,
    )
    monkeypatch.setattr(
        pipeline,
        "prepare_observation_cache",
        _prepare_stub(
            tmp_path,
            "Set04",
            contract,
            [],
            metadata_override={field: value},
        ),
    )

    with pytest.raises(ValueError, match=field):
        pipeline.prepare_locked_set_artifacts(
            contract,
            "Set04",
            repo_root=tmp_path,
            model_path=model_path,
            fetcher=fetcher,
        )


@pytest.mark.parametrize(
    "field",
    ["projection_contract_hash", "metric_observation_projection_hashes"],
)
def test_prepare_locked_set_artifacts_rejects_frozen_v2_projection_hash_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    pipeline = _pipeline()
    contract, model_path, fetcher, _ = _fixture(tmp_path, "Set04")
    metric_projection = dict(contract.metric_projection)
    if field == "projection_contract_hash":
        metric_projection[field] = "f" * 64
    else:
        metric_projection[field] = {"Set04": "f" * 64}
    contract = replace(contract, metric_projection=metric_projection)
    monkeypatch.setattr(
        pipeline,
        "prepare_observation_cache",
        _prepare_stub(tmp_path, "Set04", contract, []),
    )

    with pytest.raises(ValueError, match="execution contract provenance"):
        pipeline.prepare_locked_set_artifacts(
            contract,
            "Set04",
            repo_root=tmp_path,
            model_path=model_path,
            fetcher=fetcher,
        )


@pytest.mark.parametrize("source", ["contract", "metric_projection"])
def test_prepare_locked_set_artifacts_rejects_provenance_source_drift(
    tmp_path: Path,
    source: str,
) -> None:
    pipeline = _pipeline()
    contract, model_path, _, _ = _fixture(tmp_path, "Set04")
    path = (
        contract.source_path
        if source == "contract"
        else tmp_path / contract.metric_projection_source_path
    )
    path.write_bytes(b"tampered after contract load\n")

    def fetcher(**kwargs: object) -> FetchedAsset:
        raise AssertionError("fetch must not run after provenance drift")

    expected_error = "contract.*provenance" if source == "contract" else f"{source}.*SHA256"
    with pytest.raises(ValueError, match=expected_error):
        pipeline.prepare_locked_set_artifacts(
            contract,
            "Set04",
            repo_root=tmp_path,
            model_path=model_path,
            fetcher=fetcher,
        )


@pytest.mark.parametrize("set_id", ["Set01", "Set03", "Set06"])
def test_prepare_locked_set_artifacts_rejects_noncontract_set(
    tmp_path: Path,
    set_id: str,
) -> None:
    pipeline = _pipeline()
    contract, model_path, _, _ = _fixture(tmp_path, "Set04")

    with pytest.raises(ValueError, match="Set02, Set04, or Set05"):
        pipeline.prepare_locked_set_artifacts(
            contract,
            set_id,
            repo_root=tmp_path,
            model_path=model_path,
        )


def test_prepare_locked_set_artifacts_rejects_existing_output(
    tmp_path: Path,
) -> None:
    pipeline = _pipeline()
    contract, model_path, _, _ = _fixture(tmp_path, "Set04")
    output = tmp_path / "data/cache/evidence/utfpr/locked_interval_test_v1/Set04"
    output.mkdir(parents=True)
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    def fetcher(**kwargs: object) -> FetchedAsset:
        raise AssertionError("fetch must not run when output exists")

    with pytest.raises(ValueError, match="output already exists"):
        pipeline.prepare_locked_set_artifacts(
            contract,
            "Set04",
            repo_root=tmp_path,
            model_path=model_path,
            fetcher=fetcher,
        )

    assert sentinel.read_text(encoding="utf-8") == "keep"
