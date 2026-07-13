from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_association_manifest,
    load_observation_cache,
    load_observation_cache_manifest,
    sha256_file,
    write_ground_truth_associations_csv,
    write_observation_cache,
    write_truth_events_csv,
)

_CANDIDATE_SOURCE = "utfpr_official_ipm_60px_per_m_lane_speed_candidate_v2"
_PROMOTION_SOURCE = "utfpr_official_ipm_60px_per_m_lane_speed_admitted_v1"
_OFFICIAL_REFERENCE = {
    "repository": "https://github.com/dluvizon/vehicle-dsm",
    "commit": "7f1ac866d06c6b51dc55c16546d25f0e00c7b037",
    "path": "gst-plugin/src/speed/speed.cpp",
    "function": "metric_calc_velocity_ipm",
    "source_lines": "14-20,136-150",
}


@dataclass(frozen=True)
class _Fixture:
    candidate_cache: Path
    validation_bundle: Path
    contract_path: Path
    output_dir: Path
    contract: dict[str, object]


def test_metric_admission_contract_rejects_missing_or_unknown_fields(tmp_path: Path) -> None:
    from ops.evidence.promote_utfpr_set03_metric import load_metric_admission_contract

    fixture = _write_fixture(tmp_path)
    payload = dict(fixture.contract)
    payload.pop("parameter_tuning_performed")
    fixture.contract_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="missing.*parameter_tuning_performed"):
        load_metric_admission_contract(fixture.contract_path)

    payload = dict(fixture.contract)
    payload["unexpected"] = True
    fixture.contract_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected.*unexpected"):
        load_metric_admission_contract(fixture.contract_path)

    payload = dict(fixture.contract)
    payload["schema_version"] = True
    fixture.contract_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version"):
        load_metric_admission_contract(fixture.contract_path)


def test_promote_set03_metric_copies_evidence_without_mutating_candidate(
    tmp_path: Path,
) -> None:
    from ops.evidence.promote_utfpr_set03_metric import promote_utfpr_set03_metric

    fixture = _write_fixture(tmp_path)
    source_hashes = _tree_hashes(fixture.candidate_cache)

    bundle_hash = promote_utfpr_set03_metric(
        fixture.contract_path,
        candidate_cache=fixture.candidate_cache,
        validation_bundle=fixture.validation_bundle,
        output_dir=fixture.output_dir,
    )

    source_rows, source_cache_hash = load_observation_cache(fixture.candidate_cache)
    promoted_rows, promoted_cache_hash = load_observation_cache(
        fixture.output_dir / "observation_cache"
    )
    cache_manifest = load_observation_cache_manifest(
        fixture.output_dir / "observation_cache"
    )
    bundle_manifest_path = fixture.output_dir / "bundle_manifest.json"
    bundle_manifest = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
    contract_hash = sha256_file(fixture.contract_path)

    assert all(row["calibration_quality"] == 0.0 for row in source_rows)
    assert all(row["calibration_quality"] == 1.0 for row in promoted_rows)
    assert [
        {key: value for key, value in row.items() if key != "calibration_quality"}
        for row in source_rows
    ] == [
        {key: value for key, value in row.items() if key != "calibration_quality"}
        for row in promoted_rows
    ]
    assert source_cache_hash != promoted_cache_hash
    assert source_hashes == _tree_hashes(fixture.candidate_cache)
    assert bundle_hash == sha256_file(bundle_manifest_path)
    assert cache_manifest["candidate_only"] is False
    assert cache_manifest["calibration_trusted"] is True
    assert cache_manifest["metric_speed_admitted"] is True
    assert cache_manifest["formal_runner_admitted"] is True
    assert cache_manifest["parameter_tuning_performed"] is False
    assert cache_manifest["admitted_calibration_quality"] == 1.0
    assert cache_manifest["calibration_mode"] == "metric_homography"
    assert cache_manifest["calibration_source"] == _PROMOTION_SOURCE
    assert cache_manifest["metric_admission_contract_hash"] == contract_hash
    assert bundle_manifest["metric_admission_contract_hash"] == contract_hash
    assert bundle_manifest["observation_cache_hash"] == promoted_cache_hash
    assert bundle_manifest["calibration_source"] == _PROMOTION_SOURCE
    assert sha256_file(fixture.output_dir / "truth_events.csv") == bundle_manifest[
        "truth_events_sha256"
    ]
    assert sha256_file(fixture.output_dir / "audit/association_sample.csv") == bundle_manifest[
        "audit_sample_sha256"
    ]
    association_path = fixture.output_dir / "associations.csv"
    assert association_artifact_hash(association_path) == bundle_manifest[
        "association_artifact_hash"
    ]
    assert load_ground_truth_association_manifest(association_path)[
        "observation_cache_hash"
    ] == promoted_cache_hash


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("candidate_hash", "candidate observation_cache_hash"),
        ("validation_hash", "validation bundle_manifest_sha256"),
        ("threshold", "association_policy"),
    ],
)
def test_promote_set03_metric_rejects_hash_or_threshold_drift(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    from ops.evidence.promote_utfpr_set03_metric import promote_utfpr_set03_metric

    fixture = _write_fixture(tmp_path)
    payload = yaml.safe_load(fixture.contract_path.read_text(encoding="utf-8"))
    if mutation == "candidate_hash":
        payload["candidate"]["observation_cache_hash"] = "f" * 64
    elif mutation == "validation_hash":
        payload["validation"]["bundle_manifest_sha256"] = "f" * 64
    else:
        payload["admission_thresholds"]["min_anchor_coverage"] = 0.8
    fixture.contract_path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        promote_utfpr_set03_metric(
            fixture.contract_path,
            candidate_cache=fixture.candidate_cache,
            validation_bundle=fixture.validation_bundle,
            output_dir=fixture.output_dir,
        )

    assert not fixture.output_dir.exists()


@pytest.mark.parametrize("source_name", ["candidate", "validation"])
def test_promote_set03_metric_rejects_source_output_alias(
    tmp_path: Path,
    source_name: str,
) -> None:
    from ops.evidence.promote_utfpr_set03_metric import promote_utfpr_set03_metric

    fixture = _write_fixture(tmp_path)
    output_dir = (
        fixture.candidate_cache if source_name == "candidate" else fixture.validation_bundle
    )

    with pytest.raises(ValueError, match="output.*source"):
        promote_utfpr_set03_metric(
            fixture.contract_path,
            candidate_cache=fixture.candidate_cache,
            validation_bundle=fixture.validation_bundle,
            output_dir=output_dir,
        )


def test_promote_set03_metric_rejects_symlink_or_existing_output(tmp_path: Path) -> None:
    from ops.evidence.promote_utfpr_set03_metric import promote_utfpr_set03_metric

    fixture = _write_fixture(tmp_path)
    target = tmp_path / "target"
    target.mkdir()
    fixture.output_dir.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="output already exists"):
        promote_utfpr_set03_metric(
            fixture.contract_path,
            candidate_cache=fixture.candidate_cache,
            validation_bundle=fixture.validation_bundle,
            output_dir=fixture.output_dir,
        )

    fixture.output_dir.unlink()
    fixture.output_dir.mkdir()
    with pytest.raises(ValueError, match="output already exists"):
        promote_utfpr_set03_metric(
            fixture.contract_path,
            candidate_cache=fixture.candidate_cache,
            validation_bundle=fixture.validation_bundle,
            output_dir=fixture.output_dir,
        )


@pytest.mark.parametrize("symlink_role", ["candidate-parent", "output-parent"])
def test_promote_set03_metric_rejects_symlink_path_components(
    tmp_path: Path,
    symlink_role: str,
) -> None:
    from ops.evidence.promote_utfpr_set03_metric import promote_utfpr_set03_metric

    fixture = _write_fixture(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    candidate_cache = fixture.candidate_cache
    output_dir = fixture.output_dir
    if symlink_role == "candidate-parent":
        candidate_cache = alias / fixture.candidate_cache.name
    else:
        output_dir = alias / fixture.output_dir.name

    with pytest.raises(ValueError, match="symbolic link"):
        promote_utfpr_set03_metric(
            fixture.contract_path,
            candidate_cache=candidate_cache,
            validation_bundle=fixture.validation_bundle,
            output_dir=output_dir,
        )

    assert not fixture.output_dir.exists()


def test_promote_set03_metric_preserves_concurrent_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import promote_utfpr_set03_metric as command

    fixture = _write_fixture(tmp_path)

    def occupy_destination(source: Path, destination: Path) -> None:
        destination.mkdir()
        (destination / "sentinel").write_text("other-writer", encoding="utf-8")
        raise FileExistsError(destination)

    monkeypatch.setattr(command, "rename_directory_noreplace", occupy_destination)

    with pytest.raises(ValueError, match="output already exists"):
        command.promote_utfpr_set03_metric(
            fixture.contract_path,
            candidate_cache=fixture.candidate_cache,
            validation_bundle=fixture.validation_bundle,
            output_dir=fixture.output_dir,
        )

    assert (fixture.output_dir / "sentinel").read_text(encoding="utf-8") == "other-writer"
    assert not list(tmp_path.glob(".*.part"))


def _write_fixture(tmp_path: Path) -> _Fixture:
    candidate_cache = tmp_path / "candidate-cache"
    clip = "Set03_video01.h264"
    camera_id = "utfpr_set03"
    hashes = {
        "model_hash": "1" * 64,
        "video_hash": "2" * 64,
        "truth_hash": "3" * 64,
        "lanes_sha256": "4" * 64,
        "matrix_sha256": "5" * 64,
        "candidate_parameters_sha256": "6" * 64,
        "asset_manifest_sha256": "7" * 64,
        "calibration_config_hash": "8" * 64,
        "utfpr_config_sha256": "9" * 64,
    }
    uncovered_hash = canonical_hash({"measurement_ids": []})
    observation = {
        "frame_index": 2,
        "timestamp_s": 2 / 30.15,
        "tracker_id": 1,
        "class_id": 2,
        "class_name": "car",
        "bbox": [0.0, 0.0, 20.0, 20.0],
        "detection_confidence": 0.9,
        "ground_contact_point": [10.0, 20.0],
        "world_point": [9.72, 19.44],
        "calibration_quality": 0.0,
    }
    candidate_hash = write_observation_cache(
        candidate_cache,
        [observation],
        {
            "dataset_id": "utfpr",
            "set_id": "Set03",
            "split": "validation",
            "clip": clip,
            "camera_id": camera_id,
            **hashes,
            "detector_config": {"model_name": "yolo11n.pt"},
            "tracker_config": {"type": "ByteTrack", "frame_rate": 30.15},
            "frame_range": [1, 24301],
            "decoded_frame_count": 24301,
            "expected_decoded_frame_count": 24301,
            "observation_frame_range": [2, 2],
            "max_truth_anchor_frame": 2,
            "max_truth_frame_end": 3,
            "full_video_coverage": True,
            "truth_window_coverage_complete": True,
            "uncovered_truth_window_count": 0,
            "uncovered_truth_window_ids_hash": uncovered_hash,
            "command": "fixture",
            "candidate_schema_version": 2,
            "calibration_source": _CANDIDATE_SOURCE,
            "calibration_mode": _CANDIDATE_SOURCE,
            "pilot_only": False,
            "calibration_trusted": False,
            "metric_speed_admitted": False,
            "metric_units": "meters_candidate_untrusted",
            "candidate_only": True,
            "lane_speed_corrections": {"1": 0.972, "2": 0.933, "3": 0.901},
            "speed_correction_application": "isotropic_world_scale",
            "official_speed_reference": dict(_OFFICIAL_REFERENCE),
            "projection_counts": {
                "ambiguous_lane": 0,
                "outside_lane": 0,
                "projected": 1,
                "total": 1,
            },
        },
    )
    candidate_manifest_sha = sha256_file(candidate_cache / "cache_manifest.json")

    validation_bundle = tmp_path / "validation-bundle"
    shutil.copytree(candidate_cache, validation_bundle / "observation_cache")
    truth = SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip=clip,
        camera_id=camera_id,
        measurement_id="Set03:fixture:000001",
        measurement_line="radar_frame_window",
        gt_speed_kmh=40.0,
        source="utfpr_official_radar",
        frame_index=2,
        frame_start=2,
        frame_end=3,
        anchor_bbox_xyxy=(0.0, 0.0, 20.0, 20.0),
        eligible_group="Set03",
    )
    truth_path = validation_bundle / "truth_events.csv"
    write_truth_events_csv(truth_path, [truth])
    association_path = validation_bundle / "associations.csv"
    write_ground_truth_associations_csv(
        association_path,
        [
            GroundTruthAssociation(
                dataset_id="utfpr",
                clip=clip,
                camera_id=camera_id,
                measurement_id=truth.measurement_id,
                status=AssociationStatus.ASSOCIATED,
                tracker_id=1,
                spatial_compatible=True,
                temporal_overlap_frames=2,
            )
        ],
        observation_cache_hash=candidate_hash,
    )
    audit_path = validation_bundle / "audit" / "association_sample.csv"
    audit_path.parent.mkdir()
    audit_path.write_text("fixture\n", encoding="utf-8")
    validation_manifest = {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "set_id": "Set03",
        "split": "validation",
        "clip": clip,
        "camera_id": camera_id,
        "configuration_hash": hashes["utfpr_config_sha256"],
        "model_hash": hashes["model_hash"],
        "video_hash": hashes["video_hash"],
        "truth_hash": hashes["truth_hash"],
        "source_cache_manifest_sha256": candidate_manifest_sha,
        "observation_cache_path": "observation_cache",
        "observation_cache_hash": candidate_hash,
        "truth_events_path": truth_path.name,
        "truth_events_sha256": sha256_file(truth_path),
        "eligible_truth_count": 1,
        "association_path": association_path.name,
        "association_artifact_hash": association_artifact_hash(association_path),
        "association_status_counts": {
            "associated": 1,
            "unmatched": 0,
            "ambiguous": 0,
        },
        "association_policy": {
            "min_anchor_coverage": 0.9,
            "ambiguity_coverage_margin": 0.05,
        },
        "audit_sample_path": "audit/association_sample.csv",
        "audit_sample_sha256": sha256_file(audit_path),
        "audit_sample_count": 1,
        "audit_sample_target": 1,
        "audit_sample_seed": 0,
        "frame_range": [1, 24301],
        "forced_window_exclusion_count": 0,
        "forced_window_exclusion_reason": "truth_window_outside_decoded_range",
        "uncovered_truth_window_ids_hash": uncovered_hash,
        "candidate_only": True,
        "pilot_only": False,
        "calibration_source": _CANDIDATE_SOURCE,
        "calibration_mode": _CANDIDATE_SOURCE,
        "calibration_trusted": False,
        "metric_speed_admitted": False,
        "metric_units": "meters_candidate_untrusted",
        "formal_runner_admitted": False,
    }
    validation_manifest_path = validation_bundle / "validation_bundle_manifest.json"
    validation_manifest_path.write_text(
        json.dumps(validation_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    contract = {
        "schema_version": 1,
        "contract_id": "utfpr_set03_metric_admission_v1",
        "dataset_id": "utfpr",
        "set_id": "Set03",
        "candidate": {
            "observation_cache_hash": candidate_hash,
            "cache_manifest_sha256": candidate_manifest_sha,
            "candidate_schema_version": 2,
            "candidate_parameters_sha256": hashes["candidate_parameters_sha256"],
            "calibration_config_hash": hashes["calibration_config_hash"],
            "calibration_source": _CANDIDATE_SOURCE,
            "lane_speed_corrections": {"1": 0.972, "2": 0.933, "3": 0.901},
            "speed_correction_application": "isotropic_world_scale",
            "official_speed_reference": dict(_OFFICIAL_REFERENCE),
            "video_hash": hashes["video_hash"],
            "truth_hash": hashes["truth_hash"],
            "lanes_sha256": hashes["lanes_sha256"],
            "matrix_sha256": hashes["matrix_sha256"],
            "asset_manifest_sha256": hashes["asset_manifest_sha256"],
            "uncovered_truth_window_count": 0,
            "uncovered_truth_window_ids_hash": uncovered_hash,
        },
        "validation": {
            "bundle_manifest_sha256": sha256_file(validation_manifest_path),
            "truth_events_sha256": validation_manifest["truth_events_sha256"],
            "association_artifact_hash": validation_manifest["association_artifact_hash"],
            "observation_cache_hash": candidate_hash,
            "audit_sample_sha256": validation_manifest["audit_sample_sha256"],
            "audit_sample_count": 1,
            "audit_sample_target": 1,
            "audit_sample_seed": 0,
            "eligible_truth_count": 1,
            "association_status_counts": {
                "associated": 1,
                "unmatched": 0,
                "ambiguous": 0,
            },
            "forced_window_exclusion_count": 0,
            "forced_window_exclusion_reason": "truth_window_outside_decoded_range",
        },
        "admission_thresholds": {
            "min_anchor_coverage": 0.9,
            "ambiguity_coverage_margin": 0.05,
            "require_full_video_coverage": True,
            "max_uncovered_truth_window_count": 0,
            "expected_eligible_truth_count": 1,
            "audit_sample_target": 1,
        },
        "parameter_tuning_performed": False,
        "promotion": {
            "calibration_mode": "metric_homography",
            "calibration_source": _PROMOTION_SOURCE,
            "calibration_trusted": True,
            "metric_speed_admitted": True,
            "metric_units": "meters",
            "admitted_calibration_quality": 1.0,
        },
    }
    contract_path = tmp_path / "admission-contract.yaml"
    contract_path.write_text(
        yaml.safe_dump(contract, sort_keys=False),
        encoding="utf-8",
    )
    return _Fixture(
        candidate_cache=candidate_cache,
        validation_bundle=validation_bundle,
        contract_path=contract_path,
        output_dir=tmp_path / "trusted-bundle",
        contract=contract,
    )


def _tree_hashes(path: Path) -> dict[str, str]:
    return {
        item.relative_to(path).as_posix(): sha256_file(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }
