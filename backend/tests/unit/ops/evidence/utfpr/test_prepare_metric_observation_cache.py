from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml
from domain.speed.interval_estimation import MetricObservationV2
from infrastructure.benchmarks.utfpr_geometry import UTFPRLaneGeometry
from infrastructure.benchmarks.utfpr_metric_observations import (
    ContactPointMode,
    MetricObservationProjection,
    MetricObservationProjectionConfig,
)
from ops.evidence.core import canonical_hash, write_observation_cache
from ops.evidence.utfpr.metric_observation_cache import (
    MetricObservationCacheBuild,
    load_metric_observation_cache,
    write_metric_observation_cache,
)
from ops.evidence.utfpr.metric_observation_cache import prepare as prepare_module
from ops.evidence.utfpr.metric_observation_cache.contracts import projection_contract
from ops.evidence.utfpr.metric_observation_cache.prepare import (
    load_prepare_config,
    prepare_metric_observation_cache,
)

REPO_ROOT = Path(__file__).resolve().parents[6]
CONFIG_PATH = REPO_ROOT / "data/tests/utfpr_metric_observation_cache_v1.yaml"


def test_repository_config_freezes_versioned_set01_and_set03_inputs() -> None:
    payload = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    assert set(payload) == {"schema_version", "dataset_id", "projection", "geometry", "sets"}
    assert payload["schema_version"] == 1
    assert payload["dataset_id"] == "utfpr"
    assert payload["projection"] == {
        "contact_point_mode": "bbox_inset",
        "vertical_inset_ratio": 0.0,
        "base_sigma_ratio": 0.025,
        "minimum_sigma_px": 1.0,
        "projection_contract_hash": (
            "2d16860a2ccb7ad50a092f5d00dd0d3c3fd01e0b387eb298f5338eaddf5d32bc"
        ),
        "metric_observation_projection_hash": (
            "6c01161f5e1006d5d99c1bbb8ee88e3cedb089ae65468a2d12e795263d2a9f75"
        ),
    }
    assert payload["geometry"] == {
        "asset_group": "utfpr_official_set03_geometry",
        "lanes_path": "data/cache/evidence/raw/utfpr/Set03/lanes.xml",
        "lanes_sha256": ("e7e6703458a154ce4f0d6aa89f9ea981e64ee881432aa71b5a5bdf3048046e0b"),
        "matrix_path": "data/cache/evidence/raw/utfpr/Set03/matrix.txt",
        "matrix_sha256": ("ed184dc3c3cf13586e1f8bd17cdc2ee7b427f2e466c5d2c69e0f334127728986"),
    }
    assert payload["sets"] == {
        "Set01": {
            "split": "dev",
            "source_observation_cache_path": (
                "data/cache/evidence/utfpr/Set01/pilot_bundle_protocol_v3_dev_v1/observation_cache"
            ),
            "source_observation_cache_hash": (
                "3bd474482eb38da6b19694a23e2a5aa38667dc9d3e7ee12cba89385cccffa80a"
            ),
            "source_observation_manifest_sha256": (
                "86b07de1c75a0178eff8601eec5a42e31f0831fa255d6cf7964ccfdb4b51271b"
            ),
            "output_path": "data/cache/evidence/utfpr/Set01/metric_observation_v2_v1",
            "expected": {
                "total_observation_count": 13914,
                "projected_observation_count": 9385,
                "outside_lane_observation_count": 4529,
                "ambiguous_lane_observation_count": 0,
                "rows_hash": ("f347163028b61c9f5d7881a150db4a3493b81bb6935a9302ab77616550709454"),
                "rows_sha256": ("fcbd8005cef95359c2698fd19d890600f06dc7262e90457a6f12ef46b37c163a"),
                "metric_cache_hash": (
                    "052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a"
                ),
            },
        },
        "Set03": {
            "split": "validation",
            "source_observation_cache_path": (
                "data/cache/evidence/utfpr/formal_validation_v2/Set03/observation_cache"
            ),
            "source_observation_cache_hash": (
                "6e17a38eca40b0ceb4cca2ef568284aeecc85e8ddfeed076048d7de72cdf8f62"
            ),
            "source_observation_manifest_sha256": (
                "b485e39efaeba051527259ab513b82141fab8d9a9b5e941cce1afbba11ada3cf"
            ),
            "output_path": "data/cache/evidence/utfpr/Set03/metric_observation_v2_v1",
            "expected": {
                "total_observation_count": 45517,
                "projected_observation_count": 39495,
                "outside_lane_observation_count": 6022,
                "ambiguous_lane_observation_count": 0,
                "rows_hash": ("041485419992dc668039b6b26d9d9a5f65097c64182bbc09267d9d2269b47bca"),
                "rows_sha256": ("b0735441fcbb0d5dcf425b2a7c8439ea523cc31f0daa41221af545086053d272"),
                "metric_cache_hash": (
                    "4bbf55d4a8b5613ae41aeb95b25592fc080dcf1c772cf3f6a49d7b1c393bb2f1"
                ),
            },
        },
    }


def test_cli_generates_small_fixture_and_existing_output_is_only_verified(
    fixture: PrepareFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prepare_module, "_REPO_ROOT", fixture.repo_root)

    assert prepare_module.main(["--config", "config/prepare.yaml", "--set-id", "Set01"]) == 0
    artifact = load_metric_observation_cache(
        fixture.output_dir,
        expected_metric_cache_hash=fixture.metric_cache_hash,
    )
    manifest_before = (fixture.output_dir / "metric_cache_manifest.json").read_bytes()

    assert artifact.observations == fixture.projection.observations

    def reject_rewrite(*args: object, **kwargs: object) -> str:
        raise AssertionError("existing output must not be rewritten")

    monkeypatch.setattr(prepare_module, "write_metric_observation_cache", reject_rewrite)
    assert (
        prepare_metric_observation_cache(
            fixture.config_path,
            set_id="Set01",
            repo_root=fixture.repo_root,
        )
        == fixture.metric_cache_hash
    )
    assert (fixture.output_dir / "metric_cache_manifest.json").read_bytes() == manifest_before


@pytest.mark.parametrize(
    "mutation",
    [
        "source_observation_cache_hash",
        "source_observation_manifest_sha256",
        "projection_contract_hash",
        "metric_observation_projection_hash",
        "total_observation_count",
        "rows_hash",
        "rows_sha256",
        "metric_cache_hash",
    ],
)
def test_prepare_rejects_frozen_input_projection_count_or_output_drift(
    fixture: PrepareFixture,
    mutation: str,
) -> None:
    payload = _load_config_payload(fixture.config_path)
    if mutation in {"projection_contract_hash", "metric_observation_projection_hash"}:
        payload["projection"][mutation] = "f" * 64
    elif mutation == "total_observation_count":
        payload["sets"]["Set01"]["expected"][mutation] = 2
    elif mutation in {"rows_hash", "rows_sha256", "metric_cache_hash"}:
        payload["sets"]["Set01"]["expected"][mutation] = "f" * 64
    else:
        payload["sets"]["Set01"][mutation] = "f" * 64
    _write_yaml(fixture.config_path, payload)

    with pytest.raises(ValueError):
        prepare_metric_observation_cache(
            fixture.config_path,
            set_id="Set01",
            repo_root=fixture.repo_root,
        )
    assert not fixture.output_dir.exists()


@pytest.mark.parametrize("set_id", ["Set02", "Set04", "Set05"])
def test_config_rejects_undeclared_test_sets(
    fixture: PrepareFixture,
    set_id: str,
) -> None:
    payload = _load_config_payload(fixture.config_path)
    payload["sets"][set_id] = payload["sets"].pop("Set03")
    _write_yaml(fixture.config_path, payload)

    with pytest.raises(ValueError, match="Set01 and Set03"):
        load_prepare_config(fixture.config_path, repo_root=fixture.repo_root)


def test_config_rejects_test_set_source_path_before_io(fixture: PrepareFixture) -> None:
    payload = _load_config_payload(fixture.config_path)
    payload["sets"]["Set01"]["source_observation_cache_path"] = (
        "data/cache/evidence/utfpr/Set02/observation_cache"
    )
    _write_yaml(fixture.config_path, payload)

    with pytest.raises(ValueError, match="source path differs from frozen contract"):
        load_prepare_config(fixture.config_path, repo_root=fixture.repo_root)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate", "duplicate YAML key"),
        ("extra_top", "fields differ"),
        ("extra_nested", "fields differ"),
        ("escape", "stay inside repository"),
    ],
)
def test_config_rejects_duplicate_keys_schema_drift_and_path_escape(
    fixture: PrepareFixture,
    mutation: str,
    message: str,
) -> None:
    if mutation == "duplicate":
        fixture.config_path.write_text(
            fixture.config_path.read_text(encoding="utf-8") + "schema_version: 1\n",
            encoding="utf-8",
        )
    else:
        payload = _load_config_payload(fixture.config_path)
        if mutation == "extra_top":
            payload["extra"] = True
        elif mutation == "extra_nested":
            payload["sets"]["Set01"]["expected"]["extra"] = 0
        else:
            payload["sets"]["Set01"]["output_path"] = "../outside"
        _write_yaml(fixture.config_path, payload)

    with pytest.raises(ValueError, match=message):
        load_prepare_config(fixture.config_path, repo_root=fixture.repo_root)


@dataclass(frozen=True)
class PrepareFixture:
    repo_root: Path
    config_path: Path
    output_dir: Path
    metric_cache_hash: str
    projection: MetricObservationProjection


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PrepareFixture:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    source_dir = repo_root / "cache/source"
    monkeypatch.setattr(
        prepare_module,
        "_SET_SOURCE_PATHS",
        {"Set01": "cache/source", "Set03": "cache/source"},
    )
    source_hash = write_observation_cache(
        source_dir,
        [_source_observation()],
        {"dataset_id": "utfpr", "set_id": "Set01", "split": "dev"},
    )
    source_manifest_sha256 = hashlib.sha256(
        (source_dir / "cache_manifest.json").read_bytes()
    ).hexdigest()
    lanes_path = repo_root / "geometry/lanes.xml"
    lanes_path.parent.mkdir()
    lanes_path.write_text("fixture lanes", encoding="utf-8")
    matrix_path = lanes_path.with_name("matrix.txt")
    matrix_path.write_text("fixture matrix", encoding="utf-8")
    lanes_sha256 = hashlib.sha256(lanes_path.read_bytes()).hexdigest()
    matrix_sha256 = hashlib.sha256(matrix_path.read_bytes()).hexdigest()
    config = MetricObservationProjectionConfig(
        contact_point_mode=ContactPointMode.BBOX_INSET,
        vertical_inset_ratio=0.0,
        base_sigma_ratio=0.025,
        minimum_sigma_px=1.0,
    )
    projection = MetricObservationProjection(
        observations=(_metric_observation(),),
        total_count=1,
        projected_count=1,
        outside_lane_count=0,
        ambiguous_lane_count=0,
    )
    reference_dir = repo_root / "reference"
    build = MetricObservationCacheBuild(
        dataset_id="utfpr",
        set_id="Set01",
        split="dev",
        source_observation_cache_hash=source_hash,
        source_observation_manifest_sha256=source_manifest_sha256,
        projection_config=config,
        geometry_asset_group="utfpr_official_set03_geometry",
        lanes_sha256=lanes_sha256,
        matrix_sha256=matrix_sha256,
        total_observation_count=1,
        outside_lane_observation_count=0,
        ambiguous_lane_observation_count=0,
        observations=projection.observations,
    )
    metric_cache_hash = write_metric_observation_cache(reference_dir, build)
    manifest = json.loads(
        (reference_dir / "metric_cache_manifest.json").read_text(encoding="utf-8")
    )
    shutil.rmtree(reference_dir)

    def load_geometry(
        lanes: Path,
        matrix: Path,
    ) -> tuple[UTFPRLaneGeometry, ...]:
        assert (lanes, matrix) == (lanes_path, matrix_path)
        return ()

    def project(
        observations: Iterable[Mapping[str, object]],
        lanes: Iterable[UTFPRLaneGeometry],
        projection_config: MetricObservationProjectionConfig,
    ) -> MetricObservationProjection:
        assert len(tuple(observations)) == 1
        assert tuple(lanes) == ()
        assert projection_config == config
        return projection

    monkeypatch.setattr(prepare_module, "load_utfpr_geometry", load_geometry)
    monkeypatch.setattr(prepare_module, "project_utfpr_metric_observations_v2", project)
    expected = {
        field_name: manifest[field_name]
        for field_name in (
            "total_observation_count",
            "projected_observation_count",
            "outside_lane_observation_count",
            "ambiguous_lane_observation_count",
            "rows_hash",
            "rows_sha256",
            "metric_cache_hash",
        )
    }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "projection": {
            "contact_point_mode": config.contact_point_mode.value,
            "vertical_inset_ratio": config.vertical_inset_ratio,
            "base_sigma_ratio": config.base_sigma_ratio,
            "minimum_sigma_px": config.minimum_sigma_px,
            "projection_contract_hash": canonical_hash(projection_contract(config)),
            "metric_observation_projection_hash": manifest["metric_observation_projection_hash"],
        },
        "geometry": {
            "asset_group": "utfpr_official_set03_geometry",
            "lanes_path": "geometry/lanes.xml",
            "lanes_sha256": lanes_sha256,
            "matrix_path": "geometry/matrix.txt",
            "matrix_sha256": matrix_sha256,
        },
        "sets": {
            "Set01": {
                "split": "dev",
                "source_observation_cache_path": "cache/source",
                "source_observation_cache_hash": source_hash,
                "source_observation_manifest_sha256": source_manifest_sha256,
                "output_path": "outputs/set01",
                "expected": expected,
            },
            "Set03": {
                "split": "validation",
                "source_observation_cache_path": "cache/source",
                "source_observation_cache_hash": source_hash,
                "source_observation_manifest_sha256": source_manifest_sha256,
                "output_path": "outputs/set03",
                "expected": expected,
            },
        },
    }
    config_path = repo_root / "config/prepare.yaml"
    _write_yaml(config_path, payload)
    return PrepareFixture(
        repo_root=repo_root,
        config_path=config_path,
        output_dir=repo_root / "outputs/set01",
        metric_cache_hash=metric_cache_hash,
        projection=projection,
    )


def _load_config_payload(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _write_yaml(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(payload), sort_keys=False), encoding="utf-8")


def _source_observation() -> dict[str, object]:
    return {
        "frame_index": 1,
        "timestamp_s": 0.1,
        "tracker_id": 7,
        "class_id": 2,
        "class_name": "car",
        "bbox": [10.0, 20.0, 30.0, 40.0],
        "detection_confidence": 0.9,
        "ground_contact_point": [20.0, 40.0],
        "world_point": [1.0, 3.0],
        "calibration_quality": 0.8,
    }


def _metric_observation() -> MetricObservationV2:
    return MetricObservationV2.from_mapping(
        {
            "schema_version": 2,
            "frame_index": 1,
            "timestamp_s": 0.1,
            "tracker_id": 7,
            "component_id": 7,
            "class_id": 2,
            "bbox_xyxy": [10.0, 20.0, 30.0, 40.0],
            "detection_confidence": 0.9,
            "ground_contact_point_px": [20.0, 40.0],
            "ground_contact_source": "bbox_inset",
            "ground_contact_sigma_px": [1.0, 1.0],
            "world_point_m": [1.0, 3.0],
            "world_covariance_m2": [[0.04, 0.0], [0.0, 0.09]],
            "lane_id": "1",
            "auxiliary_velocity_mps": None,
            "auxiliary_velocity_covariance_m2ps2": None,
            "auxiliary_velocity_confidence": None,
        }
    )
