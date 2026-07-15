from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from domain.speed.evidence import (
    GroundTruthAssociation,
    SpeedExperimentProfile,
    SpeedGroundTruthEvent,
)

from ops.evidence.core import (
    ExpectedIntervalCalibration,
    aggregate_ablation_runs,
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_observation_cache,
    load_truth_events_csv,
    repository_provenance,
    sha256_file,
    verify_run,
    write_evidence_run,
)
from ops.evidence.fetch_drive_asset import _parse_manifest
from ops.evidence.formal import (
    FormalRunProtocol,
    finalize_evidence_run,
    validate_formal_observation_cache_manifest,
    validate_formal_observation_cache_model_binding,
    validate_formal_preflight,
    validate_formal_provenance,
)
from ops.evidence.frozen_run_index import (
    FrozenRunIndex,
    _read_regular_file_without_symlinks,
    authorize_frozen_test_set,
)
from ops.evidence.locked_test_protocol import (
    _GEOMETRY_PARTITIONS,
    AlgorithmFreezeContract,
    AlgorithmFreezeReceipt,
    LockedTestProtocol,
    validate_test_access,
)
from ops.evidence.prepare_utfpr import (
    UTFPRDatasetSetConfig,
    load_utfpr_dataset_sets,
)
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.replay import (
    build_interval_matches,
    replay_observations,
    validate_interval_association_coverage,
)
from ops.evidence.utfpr.locked_test.contracts import LockedTestReadinessProtocol

_PROFILES = ("baseline_regression", "kalman", "adaptive_fusion", "full")
_BUNDLE_MANIFEST_FIELDS = {
    "schema_version",
    "dataset_id",
    "set_id",
    "split",
    "clip",
    "camera_id",
    "configuration_hash",
    "model_hash",
    "video_hash",
    "truth_hash",
    "observation_cache_path",
    "observation_cache_hash",
    "truth_events_path",
    "truth_events_sha256",
    "eligible_truth_count",
    "association_path",
    "association_artifact_hash",
    "association_status_counts",
    "audit_sample_path",
    "audit_sample_sha256",
    "audit_sample_count",
    "audit_sample_target",
    "audit_sample_seed",
    "pilot_only",
    "calibration_source",
    "calibration_mode",
    "metric_speed_admitted",
    "metric_units",
}
_BUNDLE_MANIFEST_OPTIONAL_FIELDS = {
    "candidate_parameters_sha256",
    "metric_admission_contract_hash",
}
_INTERVAL_AGGREGATION = {
    "window": "inclusive_frame_start_frame_end",
    "validity": "physics_valid",
    "per_frame_statistic": "median_speed_kmh",
    "window_statistic": "median_of_frame_medians",
    "tracklet_scope": "tracklet_parent_connected_component",
}
_GEOMETRY_MANIFEST_NAME = "utfpr_public_assets.yaml"


@dataclass(frozen=True)
class _BundleAdmission:
    config: UTFPRDatasetSetConfig
    canonical_clip: str
    bundle_manifest_hash: str
    cache_dir: Path
    cache_hash: str
    truth_path: Path
    truth_events_hash: str
    association_path: Path
    association_hash: str
    point_estimator_hash: str | None
    metric_admission_contract_hash: str | None


@dataclass(frozen=True)
class _LoadedBundle:
    admission: _BundleAdmission
    observations: list[dict[str, Any]]
    truths: list[SpeedGroundTruthEvent]
    associations: list[GroundTruthAssociation]


def run_dataset_benchmark(
    argv: Sequence[str] | None = None,
    *,
    authorize_test_access: Callable[[FormalRunProtocol], None] | None = None,
) -> Path:
    parser = argparse.ArgumentParser(description="Run one benchmark split across all bundles")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "validation", "test"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--formal-protocol", type=Path)
    parser.add_argument("--statistical-protocol", type=Path)
    parser.add_argument("--frozen-run-index", type=Path)
    parser.add_argument("--locked-test-protocol", type=Path)
    parser.add_argument("--locked-test-protocol-source-hash")
    parser.add_argument("--algorithm-freeze-receipt", type=Path)
    parser.add_argument("--algorithm-freeze-receipt-source-hash")
    args = parser.parse_args(argv)
    if args.split == "test" and args.formal_protocol is None:
        parser.error("--split test requires --formal-protocol")
    if args.formal_protocol is None:
        if args.statistical_protocol is not None or args.frozen_run_index is not None:
            parser.error("formal anchors require --formal-protocol")
    elif args.split == "test":
        if args.frozen_run_index is None:
            parser.error("--split test requires --frozen-run-index")
        if args.locked_test_protocol is None:
            parser.error("--split test requires --locked-test-protocol")
        if args.locked_test_protocol_source_hash is None:
            parser.error("--split test requires --locked-test-protocol-source-hash")
        if args.algorithm_freeze_receipt is None:
            parser.error("--split test requires --algorithm-freeze-receipt")
        if args.algorithm_freeze_receipt_source_hash is None:
            parser.error("--split test requires --algorithm-freeze-receipt-source-hash")
        if args.statistical_protocol is not None:
            parser.error("--statistical-protocol is not valid for --split test")
    else:
        if args.statistical_protocol is None:
            parser.error("formal dev/validation requires --statistical-protocol")
        if args.frozen_run_index is not None:
            parser.error("--frozen-run-index is only valid for --split test")
    if args.split != "test" and (
        args.locked_test_protocol is not None
        or args.locked_test_protocol_source_hash is not None
        or args.algorithm_freeze_receipt is not None
        or args.algorithm_freeze_receipt_source_hash is not None
    ):
        parser.error("locked test anchors are only valid for --split test")

    repo_root = Path(__file__).resolve().parents[3]
    protocol: FormalRunProtocol | None = None
    locked_protocol: LockedTestProtocol | None = None
    freeze_receipt: AlgorithmFreezeReceipt | None = None
    freeze: AlgorithmFreezeContract | None = None
    frozen_index: FrozenRunIndex | None = None
    repository_state: Mapping[str, Any] | None = None
    geometry_bindings: dict[str, dict[str, str]] | None = None
    expected_geometry: dict[str, dict[str, str]] | None = None
    actual_freeze_anchors: dict[str, str] = {}
    expected_locked_provenance: dict[str, object] | None = None
    if args.split == "test":
        assert args.locked_test_protocol is not None
        assert args.locked_test_protocol_source_hash is not None
        assert args.algorithm_freeze_receipt is not None
        assert args.algorithm_freeze_receipt_source_hash is not None
        try:
            LockedTestReadinessProtocol.from_yaml(
                args.locked_test_protocol,
                expected_source_hash=args.locked_test_protocol_source_hash,
            )
        except ValueError:
            pass
        else:
            raise ValueError(
                "locked interval schema v2 requires the dedicated locked interval runner"
            )
        locked_protocol = LockedTestProtocol.from_yaml(
            args.locked_test_protocol,
            expected_source_hash=args.locked_test_protocol_source_hash,
        )
        freeze_receipt = AlgorithmFreezeReceipt.from_yaml(
            args.algorithm_freeze_receipt,
            expected_source_hash=args.algorithm_freeze_receipt_source_hash,
        )
        freeze = freeze_receipt.algorithm_freeze
        if not validate_test_access(
            locked_protocol.test_access_policy,
            freeze,
        ):
            raise PermissionError("test access policy is not released or bindings mismatch")
        assert args.formal_protocol is not None
        protocol = FormalRunProtocol.from_yaml(args.formal_protocol)
        if (
            protocol.dataset_split != "test"
            or protocol.parameters_frozen is not True
            or protocol.test_access_authorized is not True
        ):
            raise ValueError("formal test protocol is not frozen and authorized")
        contract_hash = protocol.statistical_protocol_hash
        if contract_hash is None or freeze.statistical_protocol_hash != contract_hash:
            raise ValueError(
                "formal statistical protocol differs from algorithm freeze external contract anchor"
            )
        assert args.frozen_run_index is not None
        for set_id in locked_protocol.test_sets:
            authorized_index = authorize_frozen_test_set(
                args.frozen_run_index,
                set_id,
                expected_contract_sha256=contract_hash,
                expected_source_hash=freeze.interval_calibration_hash,
                expected_superseded_by=locked_protocol.protocol_id,
            )
            if frozen_index is None:
                frozen_index = authorized_index
            elif authorized_index.source_hash != frozen_index.source_hash:
                raise ValueError("frozen run index changed during authorization")

        if args.model.is_symlink() or not args.model.is_file():
            raise ValueError(f"model must be a regular file: {args.model}")
        repository_state = repository_provenance(
            repo_root,
            config={},
            model_path=args.model,
        )
        if repository_state.get("git_dirty") is not False:
            raise SystemExit("formal run requires git_dirty=false")
        geometry_bindings = _load_locked_geometry_bindings(
            args.config.parent / _GEOMETRY_MANIFEST_NAME
        )
        expected_geometry = {
            set_id: dict(set_contract.geometry_bindings or {})
            for set_id, set_contract in locked_protocol.test_sets.items()
        }
        if geometry_bindings != expected_geometry:
            raise ValueError("geometry bindings differ from locked test protocol")
        actual_freeze_anchors.update(
            {
                "git_commit": _required_text(repository_state.get("git_commit"), "git_commit"),
                "dependency_lock_hash": _sha256_value(
                    repository_state.get("dependency_lock_hash"),
                    "dependency_lock_hash",
                ),
                "model_weights_hash": _sha256_value(
                    repository_state.get("model_weights_hash"),
                    "model_weights_hash",
                ),
                "geometry_hash": canonical_hash(geometry_bindings),
            }
        )
        _validate_algorithm_freeze_bindings(freeze, actual_freeze_anchors)

    selected = tuple(
        sorted(
            load_utfpr_dataset_sets(args.config, split=args.split),
            key=lambda item: item.video_asset.asset_id,
        )
    )
    if not selected:
        raise ValueError(f"UTFPR config has no bundles for split {args.split}")
    configuration = _dataset_configuration(args.split, selected)
    if protocol is None and args.formal_protocol is not None:
        protocol = FormalRunProtocol.from_yaml(args.formal_protocol)
    formal_fields: dict[str, Any] = {}
    if protocol is not None:
        if repository_state is None:
            repository_state = repository_provenance(
                repo_root,
                config=configuration,
                include_asset_hashes=False,
            )
        errors = validate_formal_preflight(
            repository_state,
            protocol,
            configuration_hash=canonical_hash(configuration),
        )
        if protocol.dataset_split != args.split:
            errors.append("formal dataset_split differs from requested split")
        if errors:
            raise SystemExit("\n".join(errors))
        if args.split == "test" and authorize_test_access is not None:
            authorize_test_access(protocol)
        formal_fields = _recheck_formal_anchors(
            protocol,
            args.formal_protocol,
            args.statistical_protocol,
        )
        if args.split == "test":
            assert locked_protocol is not None
            selected_set_ids = tuple(config.set_id for config in selected)
            if selected_set_ids != tuple(locked_protocol.test_sets):
                raise ValueError("selected test sets differ from locked test protocol")

    _recheck_frozen_run_index(frozen_index)
    attempt_id = _new_attempt_id()
    staging = args.output_root / ".staging" / attempt_id
    staging.mkdir(parents=True, exist_ok=False)
    _write_attempt(staging, status="running")
    run_dirs: list[Path] = []
    try:
        _recheck_frozen_run_index(frozen_index)
        _recheck_locked_test_anchors(locked_protocol, freeze_receipt)
        if args.model.is_symlink() or not args.model.is_file():
            raise ValueError(f"model must be a regular file: {args.model}")
        model_hash = sha256_file(args.model)
        if freeze is not None and model_hash != freeze.model_weights_hash:
            raise ValueError("model_weights_hash differs from algorithm freeze")
        config_source_hash = sha256_file(args.config)
        _recheck_frozen_run_index(frozen_index)
        admissions = _admit_bundles(
            args.bundle_root,
            selected,
            config_source_hash=config_source_hash,
            model_name=args.model.name,
            model_hash=model_hash,
            protocol=protocol,
        )
        if protocol is not None:
            _recheck_formal_anchors(
                protocol,
                args.formal_protocol,
                args.statistical_protocol,
            )
        association_hashes = _ordered_map(
            (item.canonical_clip, item.association_hash) for item in admissions
        )
        observation_cache_hashes = _ordered_map(
            (item.canonical_clip, item.cache_hash) for item in admissions
        )
        dataset_file_hashes = _ordered_map(
            (item.canonical_clip, item.bundle_manifest_hash) for item in admissions
        )
        _require_same_map_keys(
            observation_cache_hashes,
            association_hashes,
            dataset_file_hashes,
        )
        association_hash = canonical_hash(association_hashes)
        observation_cache_hash = canonical_hash(observation_cache_hashes)
        if protocol is not None and association_hash != protocol.association_hash:
            raise SystemExit("formal association_hash differs from admitted bundle associations")
        metric_admission_contract_hash = _common_metric_admission_contract_hash(admissions)
        if (
            protocol is not None
            and metric_admission_contract_hash != protocol.metric_admission_contract_hash
        ):
            raise SystemExit("formal metric admission contract differs from admitted bundles")
        point_estimator_hash = (
            _common_point_estimator_hash(admissions) if freeze is not None else None
        )

        _recheck_frozen_run_index(frozen_index)
        _recheck_locked_test_anchors(locked_protocol, freeze_receipt)
        command_values = (
            sys.argv
            if argv is None
            else ["python", "-m", "ops.evidence.run_dataset_benchmark", *argv]
        )
        base_provenance = repository_provenance(
            repo_root,
            config=configuration,
            model_path=args.model,
            observation_cache_hash=observation_cache_hash,
            command=" ".join(shlex.quote(value) for value in command_values),
            random_seed=0,
            repository_state=(repository_state if freeze is None else None),
        )
        if base_provenance.get("model_weights_hash") != model_hash:
            raise ValueError("model changed after bundle admission")
        if freeze is not None:
            if base_provenance.get("git_dirty") is not False:
                raise SystemExit("formal run requires git_dirty=false")
            assert expected_geometry is not None
            geometry_bindings = _load_locked_geometry_bindings(
                args.config.parent / _GEOMETRY_MANIFEST_NAME
            )
            if geometry_bindings != expected_geometry:
                raise ValueError("geometry bindings differ from locked test protocol")
            actual_freeze_anchors = {
                "git_commit": _required_text(
                    base_provenance.get("git_commit"),
                    "git_commit",
                ),
                "dependency_lock_hash": _sha256_value(
                    base_provenance.get("dependency_lock_hash"),
                    "dependency_lock_hash",
                ),
                "model_weights_hash": _sha256_value(
                    base_provenance.get("model_weights_hash"),
                    "model_weights_hash",
                ),
                "geometry_hash": canonical_hash(geometry_bindings),
                "point_estimator_hash": _required_text(
                    point_estimator_hash,
                    "point_estimator_hash",
                ),
                "association_hash": association_hash,
                "observation_cache_hash": observation_cache_hash,
            }
            _validate_algorithm_freeze_bindings(freeze, actual_freeze_anchors)
        loaded = _load_bundle_inputs(admissions)
        base_provenance.update(
            {
                "configuration": configuration,
                "dataset_split": args.split,
                "dataset_file_hashes": dataset_file_hashes,
                "observation_cache_hashes": observation_cache_hashes,
                "observation_cache_hash": observation_cache_hash,
                "association_hashes": association_hashes,
                "association_hash": association_hash,
                **formal_fields,
            }
        )
        base_provenance["metric_admission_contract_hash"] = metric_admission_contract_hash
        if locked_protocol is not None:
            assert freeze_receipt is not None
            expected_locked_provenance = {
                "locked_test_protocol": {
                    "protocol_id": locked_protocol.protocol_id,
                    "contract_sha256": locked_protocol.contract_sha256,
                    "source_hash": locked_protocol.source_hash,
                },
                "algorithm_freeze": {
                    "sha256": freeze_receipt.algorithm_freeze_sha256,
                    "receipt_schema_version": freeze_receipt.schema_version,
                    "receipt_source_hash": freeze_receipt.source_hash,
                    "actual_anchors": dict(actual_freeze_anchors),
                },
            }
            base_provenance.update(expected_locked_provenance)
        if protocol is not None:
            errors = validate_formal_provenance(base_provenance, protocol)
            if errors:
                raise SystemExit("\n".join(errors))

        run_root = staging / "runs"
        for profile_name in _PROFILES:
            profile = SpeedExperimentProfile.named(profile_name)
            frozen_profile = (
                frozen_index.profiles[profile_name] if frozen_index is not None else None
            )
            truths: list[SpeedGroundTruthEvent] = []
            matches = []
            run_id = f"{attempt_id}-{profile_name}"
            for bundle in loaded:
                truths.extend(bundle.truths)
                _, reports = replay_observations(
                    bundle.observations,
                    profile=profile,
                    clip=bundle.admission.canonical_clip,
                    camera_id=bundle.admission.config.camera_id,
                    measurement_line=None,
                )
                matches.extend(
                    build_interval_matches(
                        bundle.truths,
                        bundle.associations,
                        reports,
                        run_id=run_id,
                    )
                )
            run_dir = run_root / profile_name
            provenance = {**base_provenance, "run_id": run_id}
            if frozen_profile is not None:
                assert frozen_index is not None
                calibration_source = {
                    "frozen_contract_sha256": frozen_index.contract_sha256,
                    "frozen_source_hash": frozen_index.source_hash,
                    "input_sha256": frozen_profile.input_sha256,
                    "validation_block_ids": list(
                        frozen_profile.validation_block_ids,
                    ),
                    "sample_count": frozen_profile.sample_count,
                    "cluster_bootstrap": {
                        "iterations": frozen_profile.cluster_bootstrap_iterations,
                        "seed": frozen_profile.cluster_bootstrap_seed,
                    },
                }
                provenance["interval_calibration_source"] = calibration_source
                provenance["interval_calibration_source_hash"] = canonical_hash(
                    calibration_source,
                )
            write_evidence_run(
                run_dir,
                truth_events=truths,
                matches=matches,
                profile=profile,
                provenance=provenance,
                acceptance_policy=(protocol.acceptance_policy if protocol is not None else None),
                interval_calibration=(
                    frozen_profile.calibration if frozen_profile is not None else None
                ),
            )
            run_dirs.append(run_dir)

        verification_errors: list[str] = []
        for profile_name, run_dir in zip(_PROFILES, run_dirs, strict=True):
            expected_calibration = None
            if frozen_index is not None:
                expected_calibration = ExpectedIntervalCalibration(
                    profile=profile_name,
                    frozen_contract_sha256=frozen_index.contract_sha256,
                    frozen_source_hash=frozen_index.source_hash,
                    frozen_profile=frozen_index.profiles[profile_name],
                )
            errors = verify_run(
                run_dir,
                require_clean=protocol is not None,
                require_final=protocol is not None,
                require_formal=protocol is not None,
                expected_policy=(protocol.acceptance_policy if protocol is not None else None),
                expected_interval_calibration=expected_calibration,
                expected_provenance=expected_locked_provenance,
            )
            verification_errors.extend(f"{run_dir.name}: {error}" for error in errors)
        if verification_errors:
            raise SystemExit("\n".join(verification_errors))
        if protocol is not None:
            for run_dir in run_dirs:
                finalize_evidence_run(run_dir)

        aggregate_part = staging / ".aggregate.part"
        aggregate_ablation_runs(run_dirs, aggregate_part)
        rename_directory_noreplace(aggregate_part, staging / "aggregate")
        _write_attempt(staging, status="verified")
    except BaseException as exc:
        cleanup_errors: list[BaseException] = []
        try:
            _write_attempt(staging, status="voided", error=str(exc))
        except BaseException as cleanup_error:
            cleanup_errors.append(cleanup_error)
        if protocol is not None:
            try:
                _invalidate_formal_runs(run_dirs, str(exc))
            except BaseException as cleanup_error:
                cleanup_errors.append(cleanup_error)
        try:
            _move_invalid_attempt(staging, args.output_root / ".invalid" / attempt_id)
        except BaseException as cleanup_error:
            cleanup_errors.append(cleanup_error)
        if cleanup_errors:
            raise BaseExceptionGroup(
                "dataset attempt cleanup failed",
                [exc, *cleanup_errors],
            ) from None
        raise

    verified = args.output_root / ".verified" / attempt_id
    verified.parent.mkdir(parents=True, exist_ok=True)
    rename_directory_noreplace(staging, verified)
    public = args.output_root / attempt_id
    rename_directory_noreplace(verified, public)
    return public


def _dataset_configuration(
    split: str,
    selected: Sequence[UTFPRDatasetSetConfig],
) -> dict[str, object]:
    return {
        "dataset_id": "utfpr",
        "dataset_split": split,
        "input_mode": "interval_association",
        "profiles": list(_PROFILES),
        "clips": sorted(item.video_asset.asset_id for item in selected),
        "random_seed": 0,
        "interval_aggregation": dict(_INTERVAL_AGGREGATION),
    }


def _load_locked_geometry_bindings(
    manifest_path: Path,
) -> dict[str, dict[str, str]]:
    _, source = _read_regular_file_without_symlinks(manifest_path)
    manifest = _parse_manifest(source)
    bindings: dict[str, dict[str, str]] = {}
    for set_id, partitions in _GEOMETRY_PARTITIONS.items():
        bindings[set_id] = {}
        for partition in sorted(partitions):
            dataset_id = f"utfpr_official_{partition.lower()}_geometry"
            binding_assets: dict[str, object] = {}
            for suffix, role in (
                ("lanes.xml", "official_lane_geometry"),
                ("matrix.txt", "official_ipm_matrix"),
            ):
                asset_id = f"{partition}_{suffix}"
                asset = manifest.asset(dataset_id, asset_id)
                if asset.role != role or asset.split != "geometry_audit":
                    raise ValueError(f"{asset_id} is not an official geometry audit asset")
                expected_path = f"utfpr/{partition}/{suffix}"
                if asset.local_path != expected_path:
                    raise ValueError(f"{asset_id} geometry path differs from canonical mapping")
                binding_assets[asset_id] = {
                    "file_id": asset.file_id,
                    "local_path": asset.local_path,
                    "sha256": _sha256_value(asset.sha256, f"{asset_id} sha256"),
                    "role": asset.role,
                    "split": asset.split,
                }
            bindings[set_id][partition] = canonical_hash(
                {"dataset_id": dataset_id, "assets": binding_assets}
            )
    return bindings


def _validate_algorithm_freeze_bindings(
    freeze: AlgorithmFreezeContract,
    actual: Mapping[str, str],
) -> None:
    for field_name, actual_value in actual.items():
        if actual_value != getattr(freeze, field_name):
            raise ValueError(f"{field_name} differs from algorithm freeze")


def _recheck_locked_test_anchors(
    protocol: LockedTestProtocol | None,
    receipt: AlgorithmFreezeReceipt | None,
) -> None:
    if protocol is None and receipt is None:
        return
    if protocol is None or receipt is None:
        raise ValueError("locked test protocol and algorithm freeze receipt must be paired")
    LockedTestProtocol.from_yaml(
        protocol.source_path,
        expected_source_hash=protocol.source_hash,
    )
    AlgorithmFreezeReceipt.from_yaml(
        receipt.source_path,
        expected_source_hash=receipt.source_hash,
    )


def _recheck_formal_anchors(
    protocol: FormalRunProtocol,
    protocol_path: Path,
    statistical_protocol_path: Path | None,
) -> dict[str, Any]:
    try:
        formal_fields = protocol.provenance_fields(protocol_path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if protocol.dataset_split == "test":
        return formal_fields
    if statistical_protocol_path is None:
        raise SystemExit("formal run requires a statistical protocol file")
    if statistical_protocol_path.is_symlink() or not statistical_protocol_path.is_file():
        raise SystemExit("formal run requires a regular statistical protocol file")
    if sha256_file(statistical_protocol_path) != protocol.statistical_protocol_hash:
        raise SystemExit("formal statistical_protocol_hash differs from frozen protocol")
    return formal_fields


def _recheck_frozen_run_index(index: FrozenRunIndex | None) -> None:
    if index is None:
        return
    if FrozenRunIndex.from_yaml(index.source_path).source_hash != index.source_hash:
        raise ValueError("frozen run index changed after authorization")


def _admit_bundles(
    bundle_root: Path,
    selected: Sequence[UTFPRDatasetSetConfig],
    *,
    config_source_hash: str,
    model_name: str,
    model_hash: str,
    protocol: FormalRunProtocol | None,
) -> tuple[_BundleAdmission, ...]:
    if bundle_root.is_symlink():
        raise ValueError("bundle root must not be a symlink")
    try:
        root = bundle_root.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"bundle root is unavailable: {bundle_root}") from exc
    if not root.is_dir():
        raise ValueError(f"bundle root must be a directory: {bundle_root}")
    expected_keys = [item.set_id for item in selected]
    if len(set(expected_keys)) != len(expected_keys):
        raise ValueError("duplicate bundle keys in dataset config")
    actual_keys = sorted(path.name for path in root.iterdir())
    missing = sorted(set(expected_keys) - set(actual_keys))
    extra = sorted(set(actual_keys) - set(expected_keys))
    if missing or extra:
        raise ValueError(f"bundle key mismatch: missing={missing}, extra={extra}")

    admissions: list[_BundleAdmission] = []
    for config in selected:
        bundle_dir = root / config.set_id
        if bundle_dir.is_symlink() or not bundle_dir.is_dir():
            raise ValueError(f"bundle must be a regular directory: {config.set_id}")
        manifest_path = bundle_dir / "bundle_manifest.json"
        manifest, manifest_hash = _load_json_object(manifest_path, "bundle manifest")
        missing_fields = sorted(_BUNDLE_MANIFEST_FIELDS - manifest.keys())
        extra_fields = sorted(
            manifest.keys() - (_BUNDLE_MANIFEST_FIELDS | _BUNDLE_MANIFEST_OPTIONAL_FIELDS)
        )
        if missing_fields or extra_fields:
            raise ValueError(
                f"bundle manifest key mismatch: missing={missing_fields}, extra={extra_fields}"
            )
        canonical_clip = config.video_asset.asset_id
        expected_identity = {
            "schema_version": 1,
            "dataset_id": "utfpr",
            "set_id": config.set_id,
            "split": config.split,
            "clip": canonical_clip,
            "camera_id": config.camera_id,
            "configuration_hash": config_source_hash,
            "model_hash": model_hash,
        }
        _require_fields(manifest, expected_identity, "bundle manifest")
        _validate_metric_manifest(manifest, "dataset bundle")

        cache_dir = _bundle_path(
            bundle_dir,
            manifest.get("observation_cache_path"),
            "observation_cache_path",
        )
        if cache_dir.is_symlink() or not cache_dir.is_dir():
            raise ValueError("observation cache must be a regular directory")
        cache_manifest, _ = _load_json_object(
            cache_dir / "cache_manifest.json",
            "observation cache manifest",
        )
        _require_fields(
            cache_manifest,
            {
                "dataset_id": "utfpr",
                "set_id": config.set_id,
                "split": config.split,
                "clip": canonical_clip,
                "camera_id": config.camera_id,
                "model_hash": model_hash,
            },
            "observation cache manifest",
        )
        expected_admission_hash = (
            protocol.metric_admission_contract_hash if protocol is not None else None
        )
        cache_errors = validate_formal_observation_cache_manifest(
            cache_manifest,
            expected_metric_admission_contract_hash=expected_admission_hash,
        )
        cache_errors.extend(
            validate_formal_observation_cache_model_binding(
                cache_manifest,
                model_name=model_name,
                model_weights_hash=model_hash,
            )
        )
        if cache_errors:
            raise SystemExit("\n".join(cache_errors))
        bundle_admission_hash = _optional_sha256_value(
            manifest.get("metric_admission_contract_hash"),
            "bundle metric_admission_contract_hash",
        )
        cache_admission_hash = _optional_sha256_value(
            cache_manifest.get("metric_admission_contract_hash"),
            "cache metric_admission_contract_hash",
        )
        if bundle_admission_hash != cache_admission_hash:
            raise ValueError("bundle and cache metric admission contract mismatch")
        if bundle_admission_hash != expected_admission_hash:
            raise SystemExit("formal metric admission contract differs from admitted bundle")
        cache_hash = _sha256_value(
            cache_manifest.get("observation_cache_hash"),
            "observation_cache_hash",
        )
        point_estimator_hash = _optional_sha256_value(
            cache_manifest.get("candidate_parameters_sha256"),
            "candidate_parameters_sha256",
        )
        bundle_point_estimator_hash = _optional_sha256_value(
            manifest.get("candidate_parameters_sha256"),
            "bundle candidate_parameters_sha256",
        )
        if (
            bundle_point_estimator_hash is not None
            and bundle_point_estimator_hash != point_estimator_hash
        ):
            raise ValueError("bundle candidate_parameters_sha256 differs from observation cache")
        if manifest.get("observation_cache_hash") != cache_hash:
            raise ValueError("bundle observation cache hash differs from cache manifest")
        for field_name in ("video_hash", "truth_hash"):
            if manifest.get(field_name) != cache_manifest.get(field_name):
                raise ValueError(f"bundle {field_name} differs from cache manifest")
        if (
            bundle_admission_hash is None
            and cache_manifest.get("calibration_config_hash") != config_source_hash
        ):
            raise ValueError("cache calibration_config_hash differs from dataset config")

        truth_path = _bundle_path(
            bundle_dir,
            manifest.get("truth_events_path"),
            "truth_events_path",
        )
        if truth_path.is_symlink() or not truth_path.is_file():
            raise ValueError("truth_events_path must be a regular file")
        truth_events_hash = _sha256_value(
            manifest.get("truth_events_sha256"),
            "truth_events_sha256",
        )
        if sha256_file(truth_path) != truth_events_hash:
            raise ValueError("truth events hash differs from bundle manifest")
        association_path = _bundle_path(
            bundle_dir,
            manifest.get("association_path"),
            "association_path",
        )
        association_manifest = load_ground_truth_association_manifest(association_path)
        _require_fields(
            association_manifest,
            {
                "dataset_id": "utfpr",
                "clip": canonical_clip,
                "camera_id": config.camera_id,
                "observation_cache_hash": cache_hash,
            },
            "association manifest",
        )
        association_hash = association_artifact_hash(association_path)
        if association_hash != manifest.get("association_artifact_hash"):
            raise ValueError("association artifact hash differs from bundle manifest")
        audit_path = _bundle_path(
            bundle_dir,
            manifest.get("audit_sample_path"),
            "audit_sample_path",
        )
        if audit_path.is_symlink() or not audit_path.is_file():
            raise ValueError("audit_sample_path must be a regular file")
        if sha256_file(audit_path) != manifest.get("audit_sample_sha256"):
            raise ValueError("audit sample hash differs from bundle manifest")
        admissions.append(
            _BundleAdmission(
                config=config,
                canonical_clip=canonical_clip,
                bundle_manifest_hash=manifest_hash,
                cache_dir=cache_dir,
                cache_hash=cache_hash,
                truth_path=truth_path,
                truth_events_hash=truth_events_hash,
                association_path=association_path,
                association_hash=association_hash,
                point_estimator_hash=point_estimator_hash,
                metric_admission_contract_hash=bundle_admission_hash,
            )
        )
    return tuple(admissions)


def _load_bundle_inputs(
    admissions: Sequence[_BundleAdmission],
) -> tuple[_LoadedBundle, ...]:
    loaded: list[_LoadedBundle] = []
    for admission in admissions:
        observations, cache_hash = load_observation_cache(admission.cache_dir)
        if cache_hash != admission.cache_hash:
            raise ValueError("observation cache changed after admission")
        truths = load_truth_events_csv(admission.truth_path)
        associations = load_ground_truth_associations_csv(admission.association_path)
        if sha256_file(admission.truth_path) != admission.truth_events_hash:
            raise ValueError("truth events changed after admission")
        if association_artifact_hash(admission.association_path) != admission.association_hash:
            raise ValueError("association artifact changed after admission")
        for truth in truths:
            if (
                truth.dataset_id != "utfpr"
                or truth.clip != admission.canonical_clip
                or truth.camera_id != admission.config.camera_id
            ):
                raise ValueError("truth identity differs from dataset config")
        validate_interval_association_coverage(truths, associations)
        loaded.append(
            _LoadedBundle(
                admission=admission,
                observations=observations,
                truths=truths,
                associations=associations,
            )
        )
    return tuple(loaded)


def _load_json_object(path: Path, label: str) -> tuple[dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file")
    source = path.read_bytes()

    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for key, value in pairs:
            if key in payload:
                raise ValueError(f"duplicate {label} key: {key}")
            payload[key] = value
        return payload

    try:
        payload: object = json.loads(source.decode("utf-8"), object_pairs_hook=unique_pairs)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError(f"invalid {label} JSON") from exc
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError(f"{label} must be a JSON object with string keys")
    return payload, hashlib.sha256(source).hexdigest()


def _bundle_path(bundle_dir: Path, value: object, field_name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"bundle {field_name} must be a non-empty relative path")
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"bundle {field_name} must stay inside the bundle")
    candidate = bundle_dir.joinpath(*relative.parts)
    if candidate.is_symlink():
        raise ValueError(f"bundle {field_name} must not be a symlink")
    try:
        resolved_bundle = bundle_dir.resolve(strict=True)
        resolved_candidate = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"bundle {field_name} must resolve to an existing path") from exc
    try:
        resolved_candidate.relative_to(resolved_bundle)
    except ValueError as exc:
        raise ValueError(f"bundle {field_name} must stay inside the bundle") from exc
    return resolved_candidate


def _require_fields(
    payload: Mapping[str, object],
    expected: Mapping[str, object],
    label: str,
) -> None:
    for field_name, value in expected.items():
        if payload.get(field_name) != value:
            raise ValueError(f"{label} {field_name} differs from frozen contract")


def _validate_metric_manifest(manifest: Mapping[str, object], label: str) -> None:
    if manifest.get("pilot_only") is not False:
        raise ValueError(f"{label} requires pilot_only=false")
    if manifest.get("metric_speed_admitted") is not True:
        raise ValueError(f"{label} requires metric_speed_admitted=true")
    for field_name in ("calibration_mode", "calibration_source"):
        value = manifest.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} requires non-empty {field_name}")
        if "pixel_proxy" in value.casefold():
            raise ValueError(f"{label} rejects pixel_proxy {field_name}")


def _ordered_map(items: Iterable[tuple[str, str]]) -> dict[str, str]:
    pairs = sorted(items)
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate canonical clip key")
    return dict(pairs)


def _require_same_map_keys(*maps: Mapping[str, str]) -> None:
    key_sets = [set(payload) for payload in maps]
    if any(keys != key_sets[0] for keys in key_sets[1:]):
        raise ValueError("bundle hash maps must use the same canonical clip keys")


def _sha256_value(value: object, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value.casefold())
    ):
        raise ValueError(f"{field_name} must be a SHA256 hex digest")
    return value.casefold()


def _optional_sha256_value(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _sha256_value(value, field_name)


def _common_metric_admission_contract_hash(
    admissions: Sequence[_BundleAdmission],
) -> str | None:
    if not admissions:
        return None
    values = {item.metric_admission_contract_hash for item in admissions}
    if values == {None}:
        return None
    if None in values or len(values) != 1:
        raise ValueError("dataset bundles disagree on metric admission contract")
    value = values.pop()
    assert value is not None
    return value


def _common_point_estimator_hash(admissions: Sequence[_BundleAdmission]) -> str:
    values = {item.point_estimator_hash for item in admissions}
    if None in values:
        raise ValueError("formal test observation cache is missing candidate_parameters_sha256")
    if len(values) != 1:
        raise ValueError("formal test observation caches use different candidate parameters")
    value = next(iter(values))
    assert value is not None
    return value


def _required_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _invalidate_formal_runs(run_dirs: Sequence[Path], error: str) -> None:
    failures: list[BaseException] = []
    for run_dir in run_dirs:
        if not (run_dir / "manifest.json").is_file():
            continue
        try:
            finalize_evidence_run(run_dir, verification_errors=[error or "dataset attempt void"])
        except BaseException as exc:
            failures.append(exc)
    if failures:
        raise BaseExceptionGroup("failed to invalidate formal runs", failures)


def _move_invalid_attempt(staging: Path, invalid: Path) -> None:
    invalid.parent.mkdir(parents=True, exist_ok=True)
    rename_directory_noreplace(staging, invalid)


def _new_attempt_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12]


def _write_attempt(path: Path, *, status: str, error: str | None = None) -> None:
    payload = {"status": status}
    if error is not None:
        payload["error"] = error
    (path / "attempt.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> None:
    run_dataset_benchmark(argv)


if __name__ == "__main__":
    main()
