from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    MatchStatus,
    PredictedCrossingEvent,
    SpeedExperimentProfile,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
)
from ops.evidence import locked_test_protocol, run_dataset_benchmark
from ops.evidence import verify_run as verify_run_command
from ops.evidence.core import (
    EvidenceAcceptancePolicy,
    association_artifact_hash,
    canonical_hash,
    ground_truth_association_completion_path,
    ground_truth_association_manifest_path,
    load_ground_truth_associations_csv,
    repository_provenance,
    sha256_file,
    write_ground_truth_associations_csv,
    write_observation_cache,
    write_truth_events_csv,
)
from ops.evidence.formal import FormalRunProtocol
from ops.evidence.frozen_run_index import FrozenRunIndex, authorize_frozen_test_set

_PROFILES = ("baseline_regression", "kalman", "adaptive_fusion", "full")
_TEST_SETS = ("Set02", "Set04", "Set05")
_ADMISSION_HASH = "a" * 64
_ADMITTED_SOURCE = "utfpr_official_ipm_60px_per_m_lane_speed_admitted_v1"
_POINT_ESTIMATOR_HASH = "c" * 64


@dataclass(frozen=True)
class _DatasetFixture:
    configs: tuple[SimpleNamespace, ...]
    config_path: Path
    bundle_root: Path
    model_path: Path
    output_root: Path
    protocol_path: Path
    frozen_index_path: Path
    locked_protocol_path: Path
    algorithm_freeze_receipt_path: Path
    algorithm_freeze: locked_test_protocol.AlgorithmFreezeContract
    geometry_bindings: dict[str, dict[str, str]]
    bundle_dirs: dict[str, Path]
    cache_hashes: dict[str, str]
    association_hashes: dict[str, str]


def _set_config(set_id: str, split: str) -> SimpleNamespace:
    return SimpleNamespace(
        set_id=set_id,
        split=split,
        camera_id=f"utfpr_{set_id.lower()}",
        video_asset=SimpleNamespace(asset_id=f"{set_id}_video01.h264"),
        truth_asset=SimpleNamespace(asset_id=f"{set_id}_video01.xml"),
    )


def _protocol(split: str) -> FormalRunProtocol:
    return FormalRunProtocol(
        schema_version=1,
        protocol_id="fixture",
        dataset_split=split,
        configuration_hash="1" * 64,
        association_hash="2" * 64,
        statistical_protocol_hash="3" * 64,
        parameters_frozen=True,
        test_access_authorized=True,
        acceptance_policy=EvidenceAcceptancePolicy(policy_id="fixture", minimum_matches=0),
    )


def _algorithm_freeze(
    *,
    point_estimator_hash: str | None = None,
    interval_calibration_hash: str | None = None,
    statistical_protocol_hash: str | None = None,
    association_hash: str | None = None,
    git_commit: str | None = None,
    dependency_lock_hash: str | None = None,
    model_weights_hash: str | None = None,
    geometry_hash: str | None = None,
    observation_cache_hash: str | None = None,
) -> locked_test_protocol.AlgorithmFreezeContract:
    digest = "a" * 64
    return locked_test_protocol.AlgorithmFreezeContract(
        point_estimator_hash=point_estimator_hash or digest,
        interval_calibration_hash=interval_calibration_hash or digest,
        association_hash=association_hash or digest,
        statistical_protocol_hash=statistical_protocol_hash or digest,
        git_commit=git_commit or "a" * 40,
        dependency_lock_hash=dependency_lock_hash or digest,
        model_weights_hash=model_weights_hash or digest,
        geometry_hash=geometry_hash or digest,
        observation_cache_hash=observation_cache_hash or digest,
    )


def _argv(tmp_path: Path, *, split: str, formal: bool) -> list[str]:
    values = [
        "--config",
        str(tmp_path / "config.yaml"),
        "--bundle-root",
        str(tmp_path / "bundles"),
        "--split",
        split,
        "--model",
        str(tmp_path / "yolo11n.pt"),
        "--output-root",
        str(tmp_path / "output"),
    ]
    if formal:
        values.extend(["--formal-protocol", str(tmp_path / "formal.yaml")])
        if split == "test":
            values.extend(["--frozen-run-index", str(tmp_path / "frozen_run_index.yaml")])
        else:
            values.extend(["--statistical-protocol", str(tmp_path / "statistics.yaml")])
    return values


def _batch_configuration(configs: tuple[SimpleNamespace, ...]) -> dict[str, object]:
    return {
        "dataset_id": "utfpr",
        "dataset_split": "test",
        "input_mode": "interval_association",
        "profiles": list(_PROFILES),
        "clips": sorted(config.video_asset.asset_id for config in configs),
        "random_seed": 0,
        "interval_aggregation": {
            "window": "inclusive_frame_start_frame_end",
            "validity": "physics_valid",
            "per_frame_statistic": "median_speed_kmh",
            "window_statistic": "median_of_frame_medians",
            "tracklet_scope": "tracklet_parent_connected_component",
        },
    }


def _frozen_contract() -> dict[str, object]:
    return {
        "schema_version": 2,
        "lifecycle_status": "historical",
        "superseded_by": "utfpr_locked_test_v1",
        "dataset_id": "utfpr",
        "validation_set": "Set03",
        "validation_block_seconds": 60,
        "authorized_test_sets": list(_TEST_SETS),
        "profiles": {
            profile: {
                "calibration": {"p50_radius": 0.5, "p90_radius": 1.5},
                "validation_block_ids": [
                    "Set03:000000-000060",
                    "Set03:000060-000120",
                ],
                "input_sha256": f"{index}" * 64,
                "sample_count": 20,
                "cluster_bootstrap": {"iterations": 10_000, "seed": 0},
            }
            for index, profile in enumerate(_PROFILES, start=1)
        },
    }


def _locked_test_contract(
    freeze: locked_test_protocol.AlgorithmFreezeContract,
    geometry_bindings: Mapping[str, Mapping[str, str]],
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "protocol_id": "utfpr_locked_test_v1",
        "dataset_id": "utfpr",
        "profiles": list(_PROFILES),
        "test_sets": {
            set_id: {
                "split": "test",
                "geometry_bindings": dict(geometry_bindings[set_id]),
                "eligible_cohort": {"truth_count": None, "sha256": None},
                "bindings": {
                    "formal_protocol_hash": None,
                    "statistical_protocol_hash": None,
                    "association_hash": None,
                    "configuration_hash": None,
                },
            }
            for set_id in _TEST_SETS
        },
        "metric_admission_contract_hash": _ADMISSION_HASH,
        "test_access_policy": {
            "state": "released",
            "algorithm_freeze": asdict(freeze),
            "historical_frozen_run_index": {
                "path": "data/tests/frozen_run_index.yaml",
                "status": "historical",
                "superseded_by": "utfpr_locked_test_v1",
            },
            "set03_access_ledger": {
                "historical_full_dataset_access": True,
                "exploratory_run_classification": "exploratory_pre_registration",
                "exploratory_run_ids": [],
                "g1": 0,
                "g2": 0,
                "c1": 0,
                "metric_read_rule": "each_read_consumes_one",
            },
        },
        "acceptance": {"minimum_matched_per_set": 50, "minimum_total_matched": 300},
        "preflight_gates": {
            "require_clean_repository": True,
            "require_hash_match": True,
            "require_parameters_frozen": True,
            "require_eligible_cohort_frozen": True,
            "require_test_access_authorized": True,
        },
    }


def _write_algorithm_freeze_receipt(
    path: Path,
    freeze: locked_test_protocol.AlgorithmFreezeContract,
) -> str:
    freeze_payload = asdict(freeze)
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "algorithm_freeze": freeze_payload,
                "algorithm_freeze_sha256": canonical_hash(freeze_payload),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return sha256_file(path)


def _write_geometry_manifest(tmp_path: Path) -> dict[str, dict[str, str]]:
    partitions = {
        "Set02": ("Set02a", "Set02b"),
        "Set04": ("Set04",),
        "Set05": ("Set05",),
    }
    datasets: dict[str, object] = {}
    bindings: dict[str, dict[str, str]] = {}
    for set_id, set_partitions in partitions.items():
        bindings[set_id] = {}
        for partition in set_partitions:
            dataset_id = f"utfpr_official_{partition.lower()}_geometry"
            assets: dict[str, object] = {}
            binding_assets: dict[str, object] = {}
            for suffix, role in (
                ("lanes.xml", "official_lane_geometry"),
                ("matrix.txt", "official_ipm_matrix"),
            ):
                asset_id = f"{partition}_{suffix}"
                sha256 = canonical_hash({"partition": partition, "asset": suffix})
                asset = {
                    "file_id": f"fixture-{partition.lower()}-{suffix.replace('.', '-')}",
                    "remote_name": suffix,
                    "local_path": f"utfpr/{partition}/{suffix}",
                    "size_bytes": 100,
                    "drive_md5": "1" * 32,
                    "sha256": sha256,
                    "role": role,
                    "split": "geometry_audit",
                }
                assets[asset_id] = asset
                binding_assets[asset_id] = {
                    "file_id": asset["file_id"],
                    "local_path": asset["local_path"],
                    "sha256": sha256,
                    "role": role,
                    "split": "geometry_audit",
                }
            datasets[dataset_id] = {
                "root_folder_id": f"fixture-root-{partition.lower()}",
                "source_url": f"https://example.invalid/{partition}",
                "license_status": "fixture",
                "assets": assets,
            }
            bindings[set_id][partition] = canonical_hash(
                {"dataset_id": dataset_id, "assets": binding_assets}
            )
    (tmp_path / "utfpr_public_assets.yaml").write_text(
        yaml.safe_dump(
            {"schema_version": 1, "datasets": datasets},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return bindings


def _dataset_fixture(tmp_path: Path) -> _DatasetFixture:
    configs = tuple(_set_config(set_id, "test") for set_id in _TEST_SETS)
    geometry_bindings = _write_geometry_manifest(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("schema_version: 1\n", encoding="utf-8")
    config_hash = sha256_file(config_path)
    model_path = tmp_path / "yolo11n.pt"
    model_path.write_bytes(b"fixture model")
    model_hash = sha256_file(model_path)
    bundle_root = tmp_path / "bundles"
    bundle_root.mkdir()
    bundle_dirs: dict[str, Path] = {}
    cache_hashes: dict[str, str] = {}
    association_hashes: dict[str, str] = {}
    for config in configs:
        clip = config.video_asset.asset_id
        bundle_dir = bundle_root / config.set_id
        bundle_dirs[config.set_id] = bundle_dir
        cache_dir = bundle_dir / "observation_cache"
        video_hash = canonical_hash({"video": config.set_id})
        truth_hash = canonical_hash({"truth": config.set_id})
        cache_hash = write_observation_cache(
            cache_dir,
            [],
            {
                "dataset_id": "utfpr",
                "set_id": config.set_id,
                "split": config.split,
                "clip": clip,
                "camera_id": config.camera_id,
                "model_hash": model_hash,
                "video_hash": video_hash,
                "truth_hash": truth_hash,
                "calibration_config_hash": config_hash,
                "detector_config": {"model_name": model_path.name},
                "tracker_config": {"type": "ByteTrack", "frame_rate": 30.15},
                "frame_range": [0, 1],
                "command": "fixture",
                "pilot_only": False,
                "calibration_source": "video_manual_preset",
                "calibration_mode": "metric_homography",
                "metric_speed_admitted": True,
                "metric_units": "km/h",
                "calibration_trusted": True,
                "candidate_parameters_sha256": _POINT_ESTIMATOR_HASH,
            },
        )
        cache_hashes[clip] = cache_hash
        truth = SpeedGroundTruthEvent(
            dataset_id="utfpr",
            clip=clip,
            camera_id=config.camera_id,
            measurement_id=f"{config.set_id}-measurement",
            measurement_line="radar_frame_window",
            gt_speed_kmh=40.0,
            source="utfpr_official_radar",
            frame_index=0,
            frame_start=0,
            frame_end=1,
            anchor_bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
            eligible_group=config.set_id,
        )
        truth_path = bundle_dir / "truth_events.csv"
        write_truth_events_csv(truth_path, [truth])
        association_path = bundle_dir / "associations.csv"
        write_ground_truth_associations_csv(
            association_path,
            [
                GroundTruthAssociation(
                    dataset_id="utfpr",
                    clip=clip,
                    camera_id=config.camera_id,
                    measurement_id=truth.measurement_id,
                    status=AssociationStatus.UNMATCHED,
                    exclusion_reason="fixture_unmatched",
                )
            ],
            observation_cache_hash=cache_hash,
        )
        association_hash = association_artifact_hash(association_path)
        association_hashes[clip] = association_hash
        audit_path = bundle_dir / "audit" / "association_sample.csv"
        audit_path.parent.mkdir()
        audit_path.write_text("fixture\n", encoding="utf-8")
        manifest = {
            "schema_version": 1,
            "dataset_id": "utfpr",
            "set_id": config.set_id,
            "split": config.split,
            "clip": clip,
            "camera_id": config.camera_id,
            "configuration_hash": config_hash,
            "model_hash": model_hash,
            "video_hash": video_hash,
            "truth_hash": truth_hash,
            "observation_cache_path": "observation_cache",
            "observation_cache_hash": cache_hash,
            "truth_events_path": truth_path.name,
            "truth_events_sha256": sha256_file(truth_path),
            "eligible_truth_count": 1,
            "association_path": association_path.name,
            "association_artifact_hash": association_hash,
            "association_status_counts": {"unmatched": 1},
            "audit_sample_path": "audit/association_sample.csv",
            "audit_sample_sha256": sha256_file(audit_path),
            "audit_sample_count": 1,
            "audit_sample_target": 30,
            "audit_sample_seed": 0,
            "pilot_only": False,
            "calibration_source": "video_manual_preset",
            "calibration_mode": "metric_homography",
            "metric_speed_admitted": True,
            "metric_units": "km/h",
        }
        (bundle_dir / "bundle_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    frozen_contract = _frozen_contract()
    frozen_index_path = tmp_path / "frozen_run_index.yaml"
    frozen_index_path.write_text(
        yaml.safe_dump(
            {
                "frozen_contract": frozen_contract,
                "contract_sha256": canonical_hash(frozen_contract),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    algorithm_freeze = _algorithm_freeze(
        point_estimator_hash=_POINT_ESTIMATOR_HASH,
        interval_calibration_hash=sha256_file(frozen_index_path),
        statistical_protocol_hash=canonical_hash(frozen_contract),
        association_hash=canonical_hash(dict(sorted(association_hashes.items()))),
        dependency_lock_hash=sha256_file(Path(__file__).resolve().parents[5] / "uv.lock"),
        model_weights_hash=model_hash,
        geometry_hash=canonical_hash(geometry_bindings),
        observation_cache_hash=canonical_hash(dict(sorted(cache_hashes.items()))),
    )
    locked_contract = _locked_test_contract(algorithm_freeze, geometry_bindings)
    locked_protocol_path = tmp_path / "utfpr_locked_test_protocol_v1.yaml"
    locked_protocol_path.write_text(
        yaml.safe_dump(
            {
                "locked_test_contract": locked_contract,
                "contract_sha256": canonical_hash(locked_contract),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    algorithm_freeze_receipt_path = tmp_path / "algorithm_freeze_receipt.yaml"
    _write_algorithm_freeze_receipt(algorithm_freeze_receipt_path, algorithm_freeze)
    protocol_path = tmp_path / "formal.yaml"
    protocol_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "protocol_id": "fixture",
                "dataset_split": "test",
                "configuration_hash": canonical_hash(_batch_configuration(configs)),
                "association_hash": canonical_hash(dict(sorted(association_hashes.items()))),
                "statistical_protocol_hash": canonical_hash(frozen_contract),
                "parameters_frozen": True,
                "test_access_authorized": True,
                "acceptance_policy": EvidenceAcceptancePolicy(
                    policy_id="fixture",
                    minimum_matches=0,
                ).to_manifest(),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return _DatasetFixture(
        configs=configs,
        config_path=config_path,
        bundle_root=bundle_root,
        model_path=model_path,
        output_root=tmp_path / "output",
        protocol_path=protocol_path,
        frozen_index_path=frozen_index_path,
        locked_protocol_path=locked_protocol_path,
        algorithm_freeze_receipt_path=algorithm_freeze_receipt_path,
        algorithm_freeze=algorithm_freeze,
        geometry_bindings=geometry_bindings,
        bundle_dirs=bundle_dirs,
        cache_hashes=dict(sorted(cache_hashes.items())),
        association_hashes=dict(sorted(association_hashes.items())),
    )


def _fixture_argv(fixture: _DatasetFixture) -> list[str]:
    return [
        "--config",
        str(fixture.config_path),
        "--bundle-root",
        str(fixture.bundle_root),
        "--split",
        "test",
        "--model",
        str(fixture.model_path),
        "--output-root",
        str(fixture.output_root),
        "--formal-protocol",
        str(fixture.protocol_path),
        "--frozen-run-index",
        str(fixture.frozen_index_path),
        "--locked-test-protocol",
        str(fixture.locked_protocol_path),
        "--locked-test-protocol-source-hash",
        sha256_file(fixture.locked_protocol_path),
        "--algorithm-freeze-receipt",
        str(fixture.algorithm_freeze_receipt_path),
        "--algorithm-freeze-receipt-source-hash",
        sha256_file(fixture.algorithm_freeze_receipt_path),
    ]


def _rewrite_fixture_algorithm_freeze(
    fixture: _DatasetFixture,
    freeze: locked_test_protocol.AlgorithmFreezeContract,
) -> None:
    payload = yaml.safe_load(fixture.locked_protocol_path.read_text(encoding="utf-8"))
    contract = payload["locked_test_contract"]
    contract["test_access_policy"]["algorithm_freeze"] = asdict(freeze)
    payload["contract_sha256"] = canonical_hash(contract)
    fixture.locked_protocol_path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    _write_algorithm_freeze_receipt(fixture.algorithm_freeze_receipt_path, freeze)


def _upgrade_fixture_to_admitted_v2(fixture: _DatasetFixture) -> None:
    protocol = yaml.safe_load(fixture.protocol_path.read_text(encoding="utf-8"))
    protocol["schema_version"] = 2
    protocol["metric_admission_contract_hash"] = _ADMISSION_HASH
    association_hashes: dict[str, str] = {}
    for bundle_dir in fixture.bundle_dirs.values():
        bundle_path = bundle_dir / "bundle_manifest.json"
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        cache_path = bundle_dir / "observation_cache" / "cache_manifest.json"
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        cache["calibration_source"] = _ADMITTED_SOURCE
        cache["metric_admission_contract_hash"] = _ADMISSION_HASH
        cache["calibration_config_hash"] = "f" * 64
        metadata = {
            key: value
            for key, value in cache.items()
            if key not in {"observation_cache_hash", "count"}
        }
        cache_hash = canonical_hash({"metadata": metadata, "observations": []})
        cache["observation_cache_hash"] = cache_hash
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
        association_path = bundle_dir / "associations.csv"
        associations = load_ground_truth_associations_csv(association_path)
        association_path.unlink()
        ground_truth_association_manifest_path(association_path).unlink()
        ground_truth_association_completion_path(association_path).unlink()
        write_ground_truth_associations_csv(
            association_path,
            associations,
            observation_cache_hash=cache_hash,
        )
        association_hash = association_artifact_hash(association_path)
        association_hashes[str(bundle["clip"])] = association_hash
        fixture.cache_hashes[str(bundle["clip"])] = cache_hash
        fixture.association_hashes[str(bundle["clip"])] = association_hash
        bundle["calibration_source"] = _ADMITTED_SOURCE
        bundle["metric_admission_contract_hash"] = _ADMISSION_HASH
        bundle["observation_cache_hash"] = cache_hash
        bundle["association_artifact_hash"] = association_hash
        bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    protocol["association_hash"] = canonical_hash(dict(sorted(association_hashes.items())))
    fixture.protocol_path.write_text(
        yaml.safe_dump(protocol, sort_keys=False),
        encoding="utf-8",
    )
    _rewrite_fixture_algorithm_freeze(
        fixture,
        replace(
            fixture.algorithm_freeze,
            association_hash=canonical_hash(dict(sorted(fixture.association_hashes.items()))),
            observation_cache_hash=canonical_hash(dict(sorted(fixture.cache_hashes.items()))),
        ),
    )


def _patch_fixture_config_and_clean_repo(
    monkeypatch: pytest.MonkeyPatch,
    fixture: _DatasetFixture,
) -> None:
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda path, **kwargs: fixture.configs,
    )

    def clean_repository_provenance(
        repo_root: Path,
        *,
        config: Mapping[str, Any],
        dataset_paths: Iterable[Path] = (),
        model_path: Path | None = None,
        observation_cache_hash: str | None = None,
        command: str = "",
        random_seed: int = 0,
        include_asset_hashes: bool = True,
        repository_state: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return repository_provenance(
            repo_root,
            config=config,
            dataset_paths=dataset_paths,
            model_path=model_path,
            observation_cache_hash=observation_cache_hash,
            command=command,
            random_seed=random_seed,
            include_asset_hashes=include_asset_hashes,
            repository_state={
                "git_commit": fixture.algorithm_freeze.git_commit,
                "git_dirty": False,
            },
        )

    monkeypatch.setattr(
        run_dataset_benchmark,
        "repository_provenance",
        clean_repository_provenance,
    )


def test_formal_test_preflight_runs_before_bundle_or_attempt_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    monkeypatch.setattr(
        run_dataset_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: {
            "git_commit": fixture.algorithm_freeze.git_commit,
            "git_dirty": True,
            "dependency_lock_hash": fixture.algorithm_freeze.dependency_lock_hash,
            "model_weights_hash": fixture.algorithm_freeze.model_weights_hash,
        },
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: pytest.fail("bundle access preceded formal preflight"),
    )

    with pytest.raises(SystemExit, match="git_dirty=false"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    assert not (tmp_path / "output").exists()


def test_legacy_test_flags_and_callback_cannot_bypass_access_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[5]
    protocol_path = tmp_path / "utfpr_locked_test_protocol_v1.yaml"
    shutil.copyfile(
        repo_root / "data/tests/utfpr_locked_test_protocol_v1.yaml",
        protocol_path,
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda *args, **kwargs: pytest.fail("config access preceded policy gate"),
    )
    argv = [
        *_argv(tmp_path, split="test", formal=True),
        "--locked-test-protocol",
        str(protocol_path),
        "--locked-test-protocol-source-hash",
        sha256_file(protocol_path),
    ]
    receipt_path = tmp_path / "algorithm_freeze_receipt.yaml"
    receipt_hash = _write_algorithm_freeze_receipt(receipt_path, _algorithm_freeze())
    argv.extend(
        [
            "--algorithm-freeze-receipt",
            str(receipt_path),
            "--algorithm-freeze-receipt-source-hash",
            receipt_hash,
        ]
    )

    with pytest.raises(PermissionError, match="test access policy"):
        run_dataset_benchmark.run_dataset_benchmark(
            argv,
            authorize_test_access=lambda protocol: None,
        )

    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("access_case", ("source_hash_drift", "policy_mismatch"))
def test_invalid_test_access_policy_precedes_utfpr_config_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    access_case: str,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    argv = _fixture_argv(fixture)
    if access_case == "source_hash_drift":
        hash_index = argv.index("--algorithm-freeze-receipt-source-hash") + 1
        argv[hash_index] = "f" * 64
        expected_error = "receipt source hash mismatch"
    else:
        mismatched = replace(fixture.algorithm_freeze, geometry_hash="b" * 64)
        _write_algorithm_freeze_receipt(fixture.algorithm_freeze_receipt_path, mismatched)
        hash_index = argv.index("--algorithm-freeze-receipt-source-hash") + 1
        argv[hash_index] = sha256_file(fixture.algorithm_freeze_receipt_path)
        expected_error = "test access policy"

    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda *args, **kwargs: pytest.fail(f"{access_case} reached UTFPR config loader"),
    )

    with pytest.raises((PermissionError, ValueError), match=expected_error):
        run_dataset_benchmark.run_dataset_benchmark(argv)

    assert not (tmp_path / "output").exists()


def test_formal_test_binds_model_before_utfpr_config_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    fixture.model_path.write_bytes(b"changed after freeze")
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda *args, **kwargs: pytest.fail("model binding followed UTFPR config access"),
    )

    with pytest.raises(ValueError, match="model_weights_hash differs from algorithm freeze"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    assert not fixture.output_root.exists()


@pytest.mark.parametrize(
    ("field_name", "changed_value"),
    [
        ("git_commit", "b" * 40),
        ("dependency_lock_hash", "b" * 64),
    ],
)
def test_formal_test_binds_repository_and_lock_before_utfpr_config_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    changed_value: str,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    clean_provenance = run_dataset_benchmark.repository_provenance

    def changed_provenance(*args: object, **kwargs: object) -> dict[str, Any]:
        provenance = clean_provenance(*args, **kwargs)
        provenance[field_name] = changed_value
        return provenance

    monkeypatch.setattr(run_dataset_benchmark, "repository_provenance", changed_provenance)
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda *args, **kwargs: pytest.fail(f"{field_name} binding followed config access"),
    )

    with pytest.raises(ValueError, match=f"{field_name} differs from algorithm freeze"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


def test_formal_test_binds_geometry_before_utfpr_config_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    manifest_path = tmp_path / "utfpr_public_assets.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["datasets"]["utfpr_official_set02a_geometry"]["assets"][
        "Set02a_matrix.txt"
    ]["sha256"] = "f" * 64
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda *args, **kwargs: pytest.fail("geometry binding followed UTFPR config access"),
    )

    with pytest.raises(ValueError, match="geometry bindings differ from locked test protocol"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    assert not fixture.output_root.exists()


@pytest.mark.parametrize(
    ("field_name", "message"),
    [
        ("association_hash", "association_hash differs from algorithm freeze"),
        ("observation_cache_hash", "observation_cache_hash differs from algorithm freeze"),
    ],
)
def test_formal_test_binds_admitted_association_and_cache_before_replay_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    message: str,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _rewrite_fixture_algorithm_freeze(
        fixture,
        replace(fixture.algorithm_freeze, **{field_name: "f" * 64}),
    )
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_load_bundle_inputs",
        lambda *args, **kwargs: pytest.fail("replay inputs loaded before freeze binding"),
    )

    with pytest.raises(ValueError, match=message):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


def test_formal_test_binds_candidate_parameters_before_replay_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _rewrite_fixture_algorithm_freeze(
        fixture,
        replace(fixture.algorithm_freeze, point_estimator_hash="f" * 64),
    )
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_load_bundle_inputs",
        lambda *args, **kwargs: pytest.fail(
            "replay inputs loaded before candidate parameters were bound"
        ),
    )

    with pytest.raises(ValueError, match="point_estimator_hash differs from algorithm freeze"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


@pytest.mark.parametrize(
    ("field_name", "changed_value"),
    [
        ("git_commit", "b" * 40),
        ("dependency_lock_hash", "b" * 64),
    ],
)
def test_formal_test_rebinds_repository_and_lock_after_bundle_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    changed_value: str,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    clean_provenance = run_dataset_benchmark.repository_provenance
    provenance_calls = 0

    def changed_after_admission(*args: object, **kwargs: object) -> dict[str, Any]:
        nonlocal provenance_calls
        provenance_calls += 1
        provenance = clean_provenance(*args, **kwargs)
        if provenance_calls > 1:
            provenance[field_name] = changed_value
        return provenance

    monkeypatch.setattr(
        run_dataset_benchmark,
        "repository_provenance",
        changed_after_admission,
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_load_bundle_inputs",
        lambda *args, **kwargs: pytest.fail(
            f"replay inputs loaded before {field_name} was rebound"
        ),
    )

    with pytest.raises(ValueError, match=f"{field_name} differs from algorithm freeze"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


def test_formal_test_rebinds_geometry_after_bundle_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    real_admit = run_dataset_benchmark._admit_bundles

    def admit_then_change_geometry(*args: object, **kwargs: object) -> object:
        admissions = real_admit(*args, **kwargs)
        manifest_path = tmp_path / "utfpr_public_assets.yaml"
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        manifest["datasets"]["utfpr_official_set02a_geometry"]["assets"][
            "Set02a_matrix.txt"
        ]["sha256"] = "f" * 64
        manifest_path.write_text(
            yaml.safe_dump(manifest, sort_keys=False),
            encoding="utf-8",
        )
        return admissions

    monkeypatch.setattr(run_dataset_benchmark, "_admit_bundles", admit_then_change_geometry)
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_load_bundle_inputs",
        lambda *args, **kwargs: pytest.fail(
            "replay inputs loaded before geometry was rebound"
        ),
    )

    with pytest.raises(ValueError, match="geometry bindings differ from locked test protocol"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


def test_formal_test_rejects_symlinked_geometry_manifest_before_config_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    manifest_path = tmp_path / "utfpr_public_assets.yaml"
    target_path = tmp_path / "utfpr_public_assets_target.yaml"
    manifest_path.rename(target_path)
    manifest_path.symlink_to(target_path)
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda *args, **kwargs: pytest.fail(
            "UTFPR config loaded before geometry manifest symlink rejection"
        ),
    )

    with pytest.raises(ValueError, match="symbolic link"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


def test_versioned_blocked_policy_cannot_be_overridden_before_config_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = Path(__file__).resolve().parents[5]
    protocol_path = tmp_path / "utfpr_locked_test_protocol_v1.yaml"
    shutil.copyfile(
        repo_root / "data/tests/utfpr_locked_test_protocol_v1.yaml",
        protocol_path,
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda *args, **kwargs: pytest.fail("config access preceded versioned policy gate"),
    )
    argv = [
        *_argv(tmp_path, split="test", formal=True),
        "--locked-test-protocol",
        str(protocol_path),
        "--locked-test-protocol-source-hash",
        sha256_file(protocol_path),
    ]
    receipt_path = tmp_path / "algorithm_freeze_receipt.yaml"
    receipt_hash = _write_algorithm_freeze_receipt(receipt_path, _algorithm_freeze())
    argv.extend(
        [
            "--algorithm-freeze-receipt",
            str(receipt_path),
            "--algorithm-freeze-receipt-source-hash",
            receipt_hash,
        ]
    )

    with pytest.raises(PermissionError, match="test access policy"):
        run_dataset_benchmark.run_dataset_benchmark(argv)

    assert not (tmp_path / "output").exists()


def test_formal_test_requires_frozen_run_index_before_bundle_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    argv = _fixture_argv(fixture)
    option_index = argv.index("--frozen-run-index")
    del argv[option_index : option_index + 2]
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: pytest.fail("bundle access preceded frozen index requirement"),
    )

    with pytest.raises(SystemExit):
        run_dataset_benchmark.run_dataset_benchmark(argv)

    assert "--split test requires --frozen-run-index" in capsys.readouterr().err
    assert not fixture.output_root.exists()


def test_formal_test_rejects_raw_statistical_protocol_second_anchor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    statistics_path = tmp_path / "statistics.yaml"
    statistics_path.write_text("schema_version: 1\n", encoding="utf-8")
    argv = [
        *_fixture_argv(fixture),
        "--statistical-protocol",
        str(statistics_path),
    ]

    with pytest.raises(SystemExit):
        run_dataset_benchmark.run_dataset_benchmark(argv)

    assert "--statistical-protocol is not valid for --split test" in capsys.readouterr().err
    assert not fixture.output_root.exists()


def test_formal_test_authorizes_each_selected_set_before_bundle_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    loaded = FrozenRunIndex.from_yaml(fixture.frozen_index_path)
    events: list[str] = []

    class TrackingFrozenRunIndex:
        @classmethod
        def from_yaml(cls, path: Path) -> FrozenRunIndex:
            assert path == fixture.frozen_index_path
            events.append("load")
            return loaded

    def track_authorization(
        path: Path,
        set_id: str,
        *,
        expected_contract_sha256: str,
        expected_source_hash: str,
        expected_superseded_by: str | None = None,
    ) -> FrozenRunIndex:
        assert path == fixture.frozen_index_path
        assert expected_contract_sha256 == loaded.contract_sha256
        assert expected_source_hash == loaded.source_hash
        assert expected_superseded_by == "utfpr_locked_test_v1"
        events.append(f"authorize:{set_id}")
        return loaded

    def stop_at_bundle_access(*args: object, **kwargs: object) -> tuple[()]:
        assert events == [
            *(f"authorize:{set_id}" for set_id in _TEST_SETS),
            "load",
            "load",
            "load",
        ]
        raise RuntimeError("bundle access followed frozen authorization")

    monkeypatch.setattr(
        run_dataset_benchmark,
        "FrozenRunIndex",
        TrackingFrozenRunIndex,
        raising=False,
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "authorize_frozen_test_set",
        track_authorization,
        raising=False,
    )
    monkeypatch.setattr(run_dataset_benchmark, "_admit_bundles", stop_at_bundle_access)

    with pytest.raises(RuntimeError, match="bundle access followed frozen authorization"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


def test_formal_test_historical_index_still_authorizes_each_set_before_bundle_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    payload = yaml.safe_load(fixture.frozen_index_path.read_text(encoding="utf-8"))
    contract = payload["frozen_contract"]
    contract["schema_version"] = 2
    contract["lifecycle_status"] = "historical"
    contract["superseded_by"] = "utfpr_locked_test_v1"
    payload["contract_sha256"] = canonical_hash(contract)
    fixture.frozen_index_path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    loaded = FrozenRunIndex.from_yaml(fixture.frozen_index_path)
    authorized: list[str] = []

    monkeypatch.setattr(
        run_dataset_benchmark.FrozenRunIndex,
        "from_yaml",
        classmethod(lambda cls, path: loaded),
    )

    def track_authorization(path: Path, set_id: str, **kwargs: object) -> FrozenRunIndex:
        authorized.append(set_id)
        return loaded

    monkeypatch.setattr(
        run_dataset_benchmark,
        "authorize_frozen_test_set",
        track_authorization,
    )

    def stop_at_bundle_access(*args: object, **kwargs: object) -> tuple[()]:
        assert authorized == list(_TEST_SETS)
        raise RuntimeError("bundle access followed historical authorization")

    monkeypatch.setattr(run_dataset_benchmark, "_admit_bundles", stop_at_bundle_access)

    with pytest.raises(RuntimeError, match="bundle access followed historical authorization"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


def test_formal_test_rejects_changed_frozen_index_before_bundle_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    changed = False

    def change_then_authorize(
        path: Path,
        set_id: str,
        *,
        expected_contract_sha256: str,
        expected_source_hash: str,
        expected_superseded_by: str | None = None,
    ) -> FrozenRunIndex:
        nonlocal changed
        if not changed:
            path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            changed = True
        return authorize_frozen_test_set(
            path,
            set_id,
            expected_contract_sha256=expected_contract_sha256,
            expected_source_hash=expected_source_hash,
            expected_superseded_by=expected_superseded_by,
        )

    monkeypatch.setattr(
        run_dataset_benchmark,
        "authorize_frozen_test_set",
        change_then_authorize,
        raising=False,
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: pytest.fail("bundle access followed frozen index mutation"),
    )

    with pytest.raises(ValueError, match="changed after loading"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    assert not fixture.output_root.exists()


@pytest.mark.parametrize(
    "mutation_point",
    ["after_final_authorization", "after_attempt_creation", "before_bundle_admission"],
)
def test_formal_test_rechecks_frozen_index_at_each_pre_admission_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation_point: str,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    real_authorize = run_dataset_benchmark.authorize_frozen_test_set
    real_sha256_file = run_dataset_benchmark.sha256_file
    changed = False

    def change_index() -> None:
        nonlocal changed
        if not changed:
            fixture.frozen_index_path.write_text(
                fixture.frozen_index_path.read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )
            changed = True

    if mutation_point == "after_final_authorization":

        def authorize_then_change(
            path: Path,
            set_id: str,
            *,
            expected_contract_sha256: str,
            expected_source_hash: str,
            expected_superseded_by: str | None = None,
        ) -> FrozenRunIndex:
            index = real_authorize(
                path,
                set_id,
                expected_contract_sha256=expected_contract_sha256,
                expected_source_hash=expected_source_hash,
                expected_superseded_by=expected_superseded_by,
            )
            if set_id == "Set05":
                change_index()
            return index

        monkeypatch.setattr(
            run_dataset_benchmark,
            "authorize_frozen_test_set",
            authorize_then_change,
        )
        monkeypatch.setattr(
            run_dataset_benchmark,
            "_new_attempt_id",
            lambda: pytest.fail("attempt creation preceded final frozen index recheck"),
        )
    elif mutation_point == "after_attempt_creation":

        def create_attempt_then_change() -> str:
            change_index()
            return "batch-id"

        def reject_model_read(path: Path) -> str:
            if path == fixture.model_path:
                pytest.fail("model read preceded frozen index recheck")
            return real_sha256_file(path)

        monkeypatch.setattr(run_dataset_benchmark, "_new_attempt_id", create_attempt_then_change)
        monkeypatch.setattr(run_dataset_benchmark, "sha256_file", reject_model_read)
    else:

        def hash_then_change(path: Path) -> str:
            digest = real_sha256_file(path)
            if path == fixture.config_path:
                change_index()
            return digest

        monkeypatch.setattr(run_dataset_benchmark, "sha256_file", hash_then_change)

    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: pytest.fail("bundle admission preceded frozen index recheck"),
    )

    with pytest.raises(ValueError, match="changed after authorization"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


def test_formal_test_rejects_external_contract_mismatch_before_bundle_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    protocol = yaml.safe_load(fixture.protocol_path.read_text(encoding="utf-8"))
    protocol["statistical_protocol_hash"] = "f" * 64
    fixture.protocol_path.write_text(
        yaml.safe_dump(protocol, sort_keys=False),
        encoding="utf-8",
    )
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: pytest.fail("bundle access preceded contract anchor rejection"),
    )

    with pytest.raises(ValueError, match="external contract anchor"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    assert not fixture.output_root.exists()


@pytest.mark.parametrize(
    ("set_id", "split"),
    [("Set01", "dev"), ("Set03", "validation")],
)
def test_nonformal_dev_and_validation_do_not_require_frozen_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    set_id: str,
    split: str,
) -> None:
    (tmp_path / "config.yaml").write_text("schema_version: 1\n", encoding="utf-8")
    (tmp_path / "yolo11n.pt").write_bytes(b"fixture")
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda path, **kwargs: (_set_config(set_id, split),),
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "authorize_frozen_test_set",
        lambda *args, **kwargs: pytest.fail("non-test split requested frozen authorization"),
        raising=False,
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("admission reached")),
    )

    with pytest.raises(RuntimeError, match="admission reached"):
        run_dataset_benchmark.run_dataset_benchmark(_argv(tmp_path, split=split, formal=False))


@pytest.mark.parametrize(
    ("set_id", "split"),
    [("Set01", "dev"), ("Set03", "validation")],
)
def test_formal_dev_and_validation_keep_raw_statistical_protocol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    set_id: str,
    split: str,
) -> None:
    config = _set_config(set_id, split)
    (tmp_path / "config.yaml").write_text("schema_version: 1\n", encoding="utf-8")
    (tmp_path / "yolo11n.pt").write_bytes(b"fixture")
    statistics_path = tmp_path / "statistics.yaml"
    statistics_path.write_text("schema_version: 1\n", encoding="utf-8")
    protocol_path = tmp_path / "formal.yaml"
    protocol_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "protocol_id": "fixture",
                "dataset_split": split,
                "configuration_hash": canonical_hash(
                    run_dataset_benchmark._dataset_configuration(split, (config,))
                ),
                "association_hash": "2" * 64,
                "statistical_protocol_hash": sha256_file(statistics_path),
                "parameters_frozen": True,
                "test_access_authorized": True,
                "acceptance_policy": EvidenceAcceptancePolicy(
                    policy_id="fixture",
                    minimum_matches=0,
                ).to_manifest(),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda path, **kwargs: (config,),
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "repository_provenance",
        lambda *args, **kwargs: {"git_commit": "abc", "git_dirty": False},
    )
    monkeypatch.setattr(
        run_dataset_benchmark.FrozenRunIndex,
        "from_yaml",
        classmethod(lambda cls, path: pytest.fail("non-test formal split loaded frozen index")),
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("admission reached")),
    )

    with pytest.raises(RuntimeError, match="admission reached"):
        run_dataset_benchmark.run_dataset_benchmark(_argv(tmp_path, split=split, formal=True))


def test_pilot_bundle_admission_fails_before_any_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "config.yaml").write_text("schema_version: 1\n", encoding="utf-8")
    (tmp_path / "yolo11n.pt").write_bytes(b"fixture")
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda path, **kwargs: (_set_config("Set01", "dev"),),
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("dataset bundle rejects pilot_only/pixel_proxy")
        ),
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "replay_observations",
        lambda *args, **kwargs: pytest.fail("replay preceded complete bundle admission"),
    )

    with pytest.raises(ValueError, match="pilot_only/pixel_proxy"):
        run_dataset_benchmark.run_dataset_benchmark(_argv(tmp_path, split="dev", formal=False))

    assert list((tmp_path / "output" / ".invalid").iterdir())
    assert not list((tmp_path / "output").glob("*/aggregate"))


def test_formal_runner_loads_each_bundle_once_and_writes_four_cross_bundle_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    load_calls: list[str] = []
    replay_calls: list[tuple[str, str]] = []
    calibration_calls: list[tuple[str, object]] = []
    lifecycle: list[str] = []
    real_load = run_dataset_benchmark.load_observation_cache
    real_replay = run_dataset_benchmark.replay_observations
    real_write = run_dataset_benchmark.write_evidence_run
    real_verify = run_dataset_benchmark.verify_run
    real_aggregate = run_dataset_benchmark.aggregate_ablation_runs

    def matched_rows(
        truth_events: Iterable[SpeedGroundTruthEvent],
        associations: Iterable[GroundTruthAssociation],
        frame_reports: Iterable[Mapping[str, Any]],
        *,
        run_id: str,
    ) -> list[SpeedGroundTruthMatch]:
        del associations, frame_reports
        truth = next(iter(truth_events))
        return [
            SpeedGroundTruthMatch(
                run_id=run_id,
                status=MatchStatus.MATCHED,
                clip=truth.clip,
                camera_id=truth.camera_id,
                measurement_line=truth.measurement_line,
                measurement_id=truth.measurement_id,
                tracker_id=1,
                gt_speed_kmh=truth.gt_speed_kmh,
                predicted_speed_kmh=truth.gt_speed_kmh,
                class_name=truth.class_name,
                lane_id=truth.lane_id,
                truth_frame_index=truth.frame_index,
                eligible_group=truth.eligible_group,
            )
        ]

    def tracked_load(path: Path) -> tuple[list[dict[str, Any]], str]:
        load_calls.append(path.parent.name)
        return real_load(path)

    def tracked_replay(
        observations: Iterable[Mapping[str, Any]],
        *,
        profile: SpeedExperimentProfile,
        clip: str,
        camera_id: str,
        measurement_line: tuple[str, tuple[float, float], tuple[float, float]] | None,
    ) -> tuple[list[PredictedCrossingEvent], list[dict[str, Any]]]:
        replay_calls.append((profile.name, clip))
        return real_replay(
            observations,
            profile=profile,
            clip=clip,
            camera_id=camera_id,
            measurement_line=measurement_line,
        )

    def tracked_write(run_dir: Path, **kwargs: Any) -> dict[str, Any]:
        lifecycle.append(f"write:{run_dir.name}")
        calibration_calls.append(
            (kwargs["profile"].name, kwargs.get("interval_calibration")),
        )
        return real_write(run_dir, **kwargs)

    def tracked_verify(run_dir: Path, **kwargs: Any) -> list[str]:
        lifecycle.append(f"verify:{run_dir.name}")
        assert "expected_interval_calibration" in kwargs
        expected_calibration = kwargs.pop("expected_interval_calibration")
        expected_provenance = kwargs.pop("expected_provenance")
        frozen_index = FrozenRunIndex.from_yaml(fixture.frozen_index_path)
        assert expected_calibration.profile == run_dir.name
        assert expected_calibration.frozen_contract_sha256 == frozen_index.contract_sha256
        assert expected_calibration.frozen_source_hash == frozen_index.source_hash
        assert expected_calibration.frozen_profile == frozen_index.profiles[run_dir.name]
        assert expected_provenance["algorithm_freeze"]["actual_anchors"][
            "point_estimator_hash"
        ] == _POINT_ESTIMATOR_HASH
        assert kwargs == {
            "require_clean": True,
            "require_final": True,
            "require_formal": True,
            "expected_policy": FormalRunProtocol.from_yaml(fixture.protocol_path).acceptance_policy,
        }
        assert all((run_dir.parent / profile).is_dir() for profile in _PROFILES)
        return real_verify(
            run_dir,
            expected_interval_calibration=expected_calibration,
            expected_provenance=expected_provenance,
            **kwargs,
        )

    def aggregate(run_dirs: Iterable[Path], output_dir: Path) -> None:
        assert not [path for path in fixture.output_root.iterdir() if not path.name.startswith(".")]
        real_aggregate(run_dirs, output_dir)

    monkeypatch.setattr(run_dataset_benchmark, "load_observation_cache", tracked_load)
    monkeypatch.setattr(run_dataset_benchmark, "replay_observations", tracked_replay)
    monkeypatch.setattr(run_dataset_benchmark, "build_interval_matches", matched_rows)
    monkeypatch.setattr(run_dataset_benchmark, "write_evidence_run", tracked_write)
    monkeypatch.setattr(run_dataset_benchmark, "verify_run", tracked_verify)
    monkeypatch.setattr(run_dataset_benchmark, "aggregate_ablation_runs", aggregate)

    attempt = run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    assert attempt.parent == fixture.output_root
    assert json.loads((attempt / "attempt.json").read_text(encoding="utf-8"))["status"] == (
        "verified"
    )
    assert load_calls == list(_TEST_SETS)
    assert replay_calls == [
        (profile, f"{set_id}_video01.h264") for profile in _PROFILES for set_id in _TEST_SETS
    ]
    assert lifecycle == [
        *(f"write:{profile}" for profile in _PROFILES),
        *(f"verify:{profile}" for profile in _PROFILES),
    ]
    frozen_index = FrozenRunIndex.from_yaml(fixture.frozen_index_path)
    assert calibration_calls == [
        (profile, frozen_index.profiles[profile].calibration) for profile in _PROFILES
    ]
    run_dirs = [attempt / "runs" / profile for profile in _PROFILES]
    assert all(path.is_dir() for path in run_dirs)
    assert (attempt / "aggregate" / "ablation.json").is_file()
    manifests = [
        json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")) for run_dir in run_dirs
    ]
    expected_cache_scalar = canonical_hash(fixture.cache_hashes)
    expected_association_scalar = canonical_hash(fixture.association_hashes)
    expected_keys = sorted(fixture.cache_hashes)
    locked_protocol = locked_test_protocol.LockedTestProtocol.from_yaml(
        fixture.locked_protocol_path
    )
    freeze_receipt = locked_test_protocol.AlgorithmFreezeReceipt.from_yaml(
        fixture.algorithm_freeze_receipt_path
    )
    actual_anchors = {
        "git_commit": freeze_receipt.algorithm_freeze.git_commit,
        "dependency_lock_hash": freeze_receipt.algorithm_freeze.dependency_lock_hash,
        "model_weights_hash": freeze_receipt.algorithm_freeze.model_weights_hash,
        "geometry_hash": canonical_hash(fixture.geometry_bindings),
        "point_estimator_hash": _POINT_ESTIMATOR_HASH,
        "association_hash": expected_association_scalar,
        "observation_cache_hash": expected_cache_scalar,
    }
    for profile, manifest in zip(_PROFILES, manifests, strict=True):
        frozen_profile = frozen_index.profiles[profile]
        assert list(manifest["observation_cache_hashes"]) == expected_keys
        assert list(manifest["association_hashes"]) == expected_keys
        assert list(manifest["dataset_file_hashes"]) == expected_keys
        assert manifest["observation_cache_hash"] == expected_cache_scalar
        assert manifest["association_hash"] == expected_association_scalar
        assert manifest["locked_test_protocol"] == {
            "protocol_id": locked_protocol.protocol_id,
            "contract_sha256": locked_protocol.contract_sha256,
            "source_hash": locked_protocol.source_hash,
        }
        assert manifest["algorithm_freeze"] == {
            "sha256": freeze_receipt.algorithm_freeze_sha256,
            "receipt_schema_version": freeze_receipt.schema_version,
            "receipt_source_hash": freeze_receipt.source_hash,
            "actual_anchors": actual_anchors,
        }
        calibration_source = {
            "frozen_contract_sha256": frozen_index.contract_sha256,
            "frozen_source_hash": frozen_index.source_hash,
            "input_sha256": frozen_profile.input_sha256,
            "validation_block_ids": list(frozen_profile.validation_block_ids),
            "sample_count": frozen_profile.sample_count,
            "cluster_bootstrap": {"iterations": 10_000, "seed": 0},
        }
        assert manifest["interval_calibration_source"] == calibration_source
        assert manifest["interval_calibration_source_hash"] == canonical_hash(
            calibration_source,
        )
        assert manifest["formal_finalized"] is True
        assert manifest["formal_status"] == "verified"


def test_verify_cli_accepts_all_dataset_bundle_associations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)

    def aggregate_fixture(_run_dirs: Iterable[Path], output_dir: Path) -> None:
        output_dir.mkdir()
        (output_dir / "ablation.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        run_dataset_benchmark,
        "aggregate_ablation_runs",
        aggregate_fixture,
    )
    attempt = run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))
    association_args = [
        value
        for set_id in _TEST_SETS
        for value in (
            "--association-file",
            str(fixture.bundle_dirs[set_id] / "associations.csv"),
        )
    ]

    for profile in _PROFILES:
        verify_run_command.main(
            [
                "--run-dir",
                str(attempt / "runs" / profile),
                "--require-clean",
                "--require-final",
                "--require-formal",
                "--formal-protocol",
                str(fixture.protocol_path),
                *association_args,
                "--frozen-run-index",
                str(fixture.frozen_index_path),
                "--profile",
                profile,
            ]
        )

    common_args = [
        "--run-dir",
        str(attempt / "runs" / "baseline_regression"),
        "--require-formal",
        "--formal-protocol",
        str(fixture.protocol_path),
        "--frozen-run-index",
        str(fixture.frozen_index_path),
        "--profile",
        "baseline_regression",
    ]
    with pytest.raises(SystemExit, match="do not cover association_hashes"):
        verify_run_command.main([*common_args, *association_args[:-2]])
    with pytest.raises(SystemExit, match="contain duplicate clips"):
        verify_run_command.main([*common_args, *association_args, *association_args[:2]])


@pytest.mark.parametrize("manifest_name", ["bundle_manifest.json", "cache_manifest.json"])
def test_real_pilot_or_pixel_proxy_manifest_is_rejected_before_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest_name: str,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    set05 = fixture.bundle_dirs["Set05"]
    path = (
        set05 / manifest_name
        if manifest_name == "bundle_manifest.json"
        else set05 / "observation_cache" / manifest_name
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["pilot_only"] = True
    payload["calibration_mode"] = "utfpr_pixel_proxy"
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        run_dataset_benchmark,
        "replay_observations",
        lambda *args, **kwargs: pytest.fail("replay preceded complete bundle admission"),
    )

    with pytest.raises((SystemExit, ValueError), match="pilot_only|pixel_proxy"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    invalid = next((fixture.output_root / ".invalid").iterdir())
    assert json.loads((invalid / "attempt.json").read_text(encoding="utf-8"))["status"] == (
        "voided"
    )
    assert not (invalid / "aggregate").exists()


def test_schema_v2_admission_hash_is_derived_into_run_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _upgrade_fixture_to_admitted_v2(fixture)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)

    def aggregate_fixture(_run_dirs: Iterable[Path], output_dir: Path) -> None:
        output_dir.mkdir()
        (output_dir / "ablation.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        run_dataset_benchmark,
        "aggregate_ablation_runs",
        aggregate_fixture,
    )

    attempt = run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    for profile in _PROFILES:
        manifest = json.loads(
            (attempt / "runs" / profile / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["metric_admission_contract_hash"] == _ADMISSION_HASH


@pytest.mark.parametrize("mismatch", ["bundle-cache", "protocol-cache"])
def test_schema_v2_admission_mismatch_is_rejected_before_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _upgrade_fixture_to_admitted_v2(fixture)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    if mismatch == "bundle-cache":
        path = fixture.bundle_dirs["Set05"] / "bundle_manifest.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["metric_admission_contract_hash"] = "f" * 64
        path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        payload = yaml.safe_load(fixture.protocol_path.read_text(encoding="utf-8"))
        payload["metric_admission_contract_hash"] = "f" * 64
        fixture.protocol_path.write_text(
            yaml.safe_dump(payload, sort_keys=False),
            encoding="utf-8",
        )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "replay_observations",
        lambda *args, **kwargs: pytest.fail("replay preceded admission contract checks"),
    )

    with pytest.raises((SystemExit, ValueError), match="admission contract"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


@pytest.mark.parametrize("failure", ["finalize", "aggregate"])
def test_post_run_failure_voids_and_retains_the_complete_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    if failure == "finalize":
        real_finalize = run_dataset_benchmark.finalize_evidence_run
        calls = 0

        def fail_once(
            run_dir: Path,
            *,
            verification_errors: Sequence[str] = (),
        ) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("finalize failed")
            return real_finalize(run_dir, verification_errors=verification_errors)

        monkeypatch.setattr(run_dataset_benchmark, "finalize_evidence_run", fail_once)
    else:

        def fail_aggregate(run_dirs: object, output_dir: Path) -> None:
            output_dir.mkdir(parents=True, exist_ok=False)
            (output_dir / "partial").write_text("partial\n", encoding="utf-8")
            raise RuntimeError("aggregate failed")

        monkeypatch.setattr(run_dataset_benchmark, "aggregate_ablation_runs", fail_aggregate)

    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    invalid = next((fixture.output_root / ".invalid").iterdir())
    assert (invalid / "runs").is_dir()
    assert not (invalid / "aggregate").exists()
    assert json.loads((invalid / "attempt.json").read_text(encoding="utf-8"))["status"] == (
        "voided"
    )
    for profile in _PROFILES:
        manifest = json.loads(
            (invalid / "runs" / profile / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["formal_status"] == "invalid"


def test_voided_status_write_failure_still_invalidates_and_moves_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    real_write_attempt = run_dataset_benchmark._write_attempt

    def fail_voided_write(
        path: Path,
        *,
        status: str,
        error: str | None = None,
    ) -> None:
        if status == "voided":
            raise OSError("voided status write failed")
        real_write_attempt(path, status=status, error=error)

    monkeypatch.setattr(run_dataset_benchmark, "_write_attempt", fail_voided_write)
    monkeypatch.setattr(
        run_dataset_benchmark,
        "aggregate_ablation_runs",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("aggregate failed")),
    )

    with pytest.raises(ExceptionGroup, match="dataset attempt cleanup failed") as caught:
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    assert [str(error) for error in caught.value.exceptions] == [
        "aggregate failed",
        "voided status write failed",
    ]
    invalid = next((fixture.output_root / ".invalid").iterdir())
    assert json.loads((invalid / "attempt.json").read_text(encoding="utf-8"))["status"] == (
        "running"
    )
    for profile in _PROFILES:
        manifest = json.loads(
            (invalid / "runs" / profile / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["formal_status"] == "invalid"


def test_publication_collision_preserves_existing_target_and_verified_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    monkeypatch.setattr(run_dataset_benchmark, "_new_attempt_id", lambda: "batch-id")
    target = fixture.output_root / "batch-id"
    target.mkdir(parents=True)
    (target / "owner").write_text("existing\n", encoding="utf-8")

    def aggregate(run_dirs: object, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=False)

    monkeypatch.setattr(run_dataset_benchmark, "aggregate_ablation_runs", aggregate)

    with pytest.raises((FileExistsError, ValueError)):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    assert (target / "owner").read_text(encoding="utf-8") == "existing\n"
    verified = fixture.output_root / ".verified" / "batch-id"
    assert verified.is_dir()
    assert json.loads((verified / "attempt.json").read_text(encoding="utf-8"))["status"] == (
        "verified"
    )


def test_failed_invalid_finalization_still_moves_attempt_and_preserves_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    monkeypatch.setattr(run_dataset_benchmark, "_new_attempt_id", lambda: "batch-id")
    real_finalize = run_dataset_benchmark.finalize_evidence_run
    invalidation_calls: list[str] = []

    def finalize_or_fail(
        run_dir: Path,
        *,
        verification_errors: Sequence[str] = (),
    ) -> dict[str, Any]:
        if verification_errors:
            invalidation_calls.append(run_dir.name)
            raise RuntimeError(f"cannot invalidate {run_dir.name}")
        return real_finalize(run_dir)

    def fail_aggregate(run_dirs: object, output_dir: Path) -> None:
        raise RuntimeError("aggregate failed")

    monkeypatch.setattr(run_dataset_benchmark, "finalize_evidence_run", finalize_or_fail)
    monkeypatch.setattr(run_dataset_benchmark, "aggregate_ablation_runs", fail_aggregate)

    with pytest.raises(ExceptionGroup, match="dataset attempt cleanup failed") as caught:
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    assert str(caught.value.exceptions[0]) == "aggregate failed"
    assert "failed to invalidate formal runs" in str(caught.value.exceptions[1])
    invalid = fixture.output_root / ".invalid" / "batch-id"
    assert invalid.is_dir()
    assert invalidation_calls == list(_PROFILES)
    assert json.loads((invalid / "attempt.json").read_text(encoding="utf-8"))["status"] == (
        "voided"
    )
    assert not (fixture.output_root / ".staging" / "batch-id").exists()
    assert not (fixture.output_root / ".verified" / "batch-id").exists()
    assert not (fixture.output_root / "batch-id").exists()


def test_invalid_attempt_collision_preserves_staging_and_existing_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "config.yaml").write_text("schema_version: 1\n", encoding="utf-8")
    (tmp_path / "yolo11n.pt").write_bytes(b"fixture")
    output_root = tmp_path / "output"
    existing = output_root / ".invalid" / "batch-id"
    existing.mkdir(parents=True)
    (existing / "owner").write_text("existing\n", encoding="utf-8")
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda path, **kwargs: (_set_config("Set01", "dev"),),
    )
    monkeypatch.setattr(run_dataset_benchmark, "_new_attempt_id", lambda: "batch-id")
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("admission failed")),
    )

    with pytest.raises(ExceptionGroup, match="dataset attempt cleanup failed") as caught:
        run_dataset_benchmark.run_dataset_benchmark(_argv(tmp_path, split="dev", formal=False))

    assert str(caught.value.exceptions[0]) == "admission failed"
    assert isinstance(caught.value.exceptions[1], FileExistsError)
    staging = output_root / ".staging" / "batch-id"
    assert staging.is_dir()
    assert json.loads((staging / "attempt.json").read_text(encoding="utf-8"))["status"] == (
        "voided"
    )
    assert (existing / "owner").read_text(encoding="utf-8") == "existing\n"


def test_nonformal_post_run_failure_keeps_original_error_and_moves_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "config.yaml").write_text("schema_version: 1\n", encoding="utf-8")
    (tmp_path / "yolo11n.pt").write_bytes(b"fixture")
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_utfpr_dataset_sets",
        lambda path, **kwargs: (_set_config("Set01", "dev"),),
    )
    monkeypatch.setattr(run_dataset_benchmark, "_admit_bundles", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_invalidate_formal_runs",
        lambda *args, **kwargs: pytest.fail("nonformal runs must not be formally invalidated"),
    )

    def fail_aggregate(run_dirs: object, output_dir: Path) -> None:
        raise RuntimeError("nonformal aggregate failed")

    monkeypatch.setattr(run_dataset_benchmark, "aggregate_ablation_runs", fail_aggregate)

    with pytest.raises(RuntimeError, match="nonformal aggregate failed"):
        run_dataset_benchmark.run_dataset_benchmark(_argv(tmp_path, split="dev", formal=False))

    invalid = next((tmp_path / "output" / ".invalid").iterdir())
    assert json.loads((invalid / "attempt.json").read_text(encoding="utf-8"))["status"] == (
        "voided"
    )
    assert all((invalid / "runs" / profile / "manifest.json").is_file() for profile in _PROFILES)


def test_formal_protocol_recheck_precedes_bundle_access_and_attempt_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    real_preflight = run_dataset_benchmark.validate_formal_preflight

    def mutate_after_preflight(
        repository_state: Mapping[str, object],
        protocol: FormalRunProtocol,
        *,
        configuration_hash: str,
    ) -> list[str]:
        errors = real_preflight(
            repository_state,
            protocol,
            configuration_hash=configuration_hash,
        )
        fixture.protocol_path.write_text(
            fixture.protocol_path.read_text(encoding="utf-8") + "# changed\n",
            encoding="utf-8",
        )
        return errors

    monkeypatch.setattr(
        run_dataset_benchmark,
        "validate_formal_preflight",
        mutate_after_preflight,
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: pytest.fail("bundle access preceded anchor recheck"),
    )

    with pytest.raises(SystemExit, match="protocol file changed"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    assert not fixture.output_root.exists()


def test_explicit_test_authorization_is_checked_before_bundle_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    monkeypatch.setattr(
        run_dataset_benchmark,
        "_admit_bundles",
        lambda *args, **kwargs: pytest.fail("bundle access preceded injected authorization"),
    )

    def reject(protocol: FormalRunProtocol) -> None:
        raise PermissionError("frozen authorization denied")

    with pytest.raises(PermissionError, match="authorization denied"):
        run_dataset_benchmark.run_dataset_benchmark(
            _fixture_argv(fixture),
            authorize_test_access=reject,
        )

    assert not fixture.output_root.exists()


@pytest.mark.parametrize(
    "mutation",
    ["missing_bundle", "extra_bundle", "duplicate_key", "missing_key", "extra_key"],
)
def test_bundle_key_mismatch_is_rejected_before_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    manifest_path = fixture.bundle_dirs["Set05"] / "bundle_manifest.json"
    if mutation == "missing_bundle":
        shutil.rmtree(fixture.bundle_dirs["Set05"])
    elif mutation == "extra_bundle":
        (fixture.bundle_root / "Set06").mkdir()
    elif mutation == "duplicate_key":
        source = manifest_path.read_text(encoding="utf-8")
        manifest_path.write_text(
            source.replace(
                '"schema_version": 1',
                '"schema_version": 1, "schema_version": 1',
                1,
            ),
            encoding="utf-8",
        )
    else:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if mutation == "missing_key":
            payload.pop("camera_id")
        else:
            payload["unexpected"] = True
        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        run_dataset_benchmark,
        "replay_observations",
        lambda *args, **kwargs: pytest.fail("replay preceded complete bundle admission"),
    )

    with pytest.raises((SystemExit, ValueError), match="bundle.*key|duplicate bundle"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))

    invalid = next((fixture.output_root / ".invalid").iterdir())
    assert not (invalid / "aggregate").exists()


def test_bundle_path_rejects_intermediate_symlink_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    bundle_dir = fixture.bundle_dirs["Set05"]
    outside = tmp_path / "outside"
    outside.mkdir()
    shutil.copy2(
        bundle_dir / "audit" / "association_sample.csv",
        outside / "association_sample.csv",
    )
    (bundle_dir / "escape").symlink_to(outside, target_is_directory=True)
    manifest_path = bundle_dir / "bundle_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["audit_sample_path"] = "escape/association_sample.csv"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        run_dataset_benchmark,
        "replay_observations",
        lambda *args, **kwargs: pytest.fail("replay followed a bundle path escape"),
    )

    with pytest.raises(ValueError, match="inside the bundle"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))


def test_aggregate_association_anchor_is_checked_before_loading_observations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _dataset_fixture(tmp_path)
    _patch_fixture_config_and_clean_repo(monkeypatch, fixture)
    payload = yaml.safe_load(fixture.protocol_path.read_text(encoding="utf-8"))
    payload["association_hash"] = "f" * 64
    fixture.protocol_path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        run_dataset_benchmark,
        "load_observation_cache",
        lambda *args, **kwargs: pytest.fail("observations loaded before association anchor"),
    )

    with pytest.raises(SystemExit, match="association_hash differs"):
        run_dataset_benchmark.run_dataset_benchmark(_fixture_argv(fixture))
