from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
from domain.speed.evidence import AssociationStatus
from infrastructure.benchmarks.utfpr_metric_candidate import (
    load_utfpr_metric_candidate_parameters,
    metric_candidate_calibration_config_payload,
)
from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_associations_csv,
    load_observation_cache,
    load_truth_events_csv,
    sha256_file,
    write_observation_cache,
)


def test_prepare_set03_validation_bundle_preserves_denominator_and_excludes_tail_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path, uncovered_tracker_id=1)
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        )
        if set_id == "Set01"
        else None,
    )

    bundle_hash = command.prepare_set03_validation_bundle(
        fixture.config_path,
        parameters_path=fixture.parameters_path,
        cache_dir=fixture.cache_dir,
        truth_path=fixture.truth_path,
        output_dir=fixture.output_dir,
    )

    manifest_path = fixture.output_dir / "validation_bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    truths = load_truth_events_csv(fixture.output_dir / "truth_events.csv")
    associations = load_ground_truth_associations_csv(
        fixture.output_dir / "associations.csv"
    )
    copied_observations, copied_cache_hash = load_observation_cache(
        fixture.output_dir / "observation_cache"
    )

    assert bundle_hash == sha256_file(manifest_path)
    assert manifest["configuration_hash"] == sha256_file(fixture.config_path)
    assert len(truths) == manifest["eligible_truth_count"] == 2
    assert [truth.measurement_id for truth in truths] == [
        "Set03:Set03_video01.h264:000001",
        "Set03:Set03_video01.h264:000002",
    ]
    assert len(copied_observations) == 2
    assert copied_cache_hash == manifest["observation_cache_hash"]
    assert [item.status for item in associations] == [
        AssociationStatus.ASSOCIATED,
        AssociationStatus.UNMATCHED,
    ]
    assert associations[0].tracker_id == 1
    assert associations[1].exclusion_reason == "truth_window_outside_decoded_range"
    assert associations[1].spatial_compatible is True
    assert associations[1].temporal_overlap_frames == 1
    assert manifest["association_artifact_hash"] == association_artifact_hash(
        fixture.output_dir / "associations.csv"
    )
    assert manifest["association_status_counts"] == {"associated": 1, "unmatched": 1}
    assert manifest["association_policy"] == {
        "ambiguity_coverage_margin": 0.05,
        "min_anchor_coverage": 0.9,
    }
    assert manifest["forced_window_exclusion_count"] == 1
    assert manifest["candidate_only"] is True
    assert manifest["calibration_trusted"] is False
    assert manifest["metric_speed_admitted"] is False
    assert manifest["formal_runner_admitted"] is False
    source_manifest_hash = sha256_file(fixture.cache_dir / "cache_manifest.json")
    assert manifest["source_cache_manifest_sha256"] == source_manifest_hash
    assert (
        sha256_file(
            fixture.output_dir / "observation_cache" / "cache_manifest.json"
        )
        == source_manifest_hash
    )


def test_prepare_set03_validation_bundle_pins_provenance_to_copied_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    alternate_cache = tmp_path / "candidate-cache-b"
    shutil.copytree(fixture.cache_dir, alternate_cache)
    _rewrite_cache_manifest(alternate_cache, {"model_hash": "8" * 64})
    source_manifest = json.loads(
        (fixture.cache_dir / "cache_manifest.json").read_text(encoding="utf-8")
    )
    source_manifest_hash = sha256_file(fixture.cache_dir / "cache_manifest.json")
    alternate_manifest = json.loads(
        (alternate_cache / "cache_manifest.json").read_text(encoding="utf-8")
    )
    _, source_hash = load_observation_cache(fixture.cache_dir)
    _, alternate_hash = load_observation_cache(alternate_cache)
    assert source_hash == source_manifest["observation_cache_hash"]
    assert alternate_hash == alternate_manifest["observation_cache_hash"]

    original_load_manifest = command.load_observation_cache_manifest
    source_manifest_reads = 0

    def load_manifest_with_source_swap(path: Path) -> dict[str, object]:
        nonlocal source_manifest_reads
        if path == fixture.cache_dir:
            source_manifest_reads += 1
            return alternate_manifest
        return original_load_manifest(path)

    monkeypatch.setattr(
        command,
        "load_observation_cache_manifest",
        load_manifest_with_source_swap,
    )
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    command.prepare_set03_validation_bundle(
        fixture.config_path,
        parameters_path=fixture.parameters_path,
        cache_dir=fixture.cache_dir,
        truth_path=fixture.truth_path,
        output_dir=fixture.output_dir,
    )

    bundle_manifest = json.loads(
        (fixture.output_dir / "validation_bundle_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    _, copied_hash = load_observation_cache(fixture.output_dir / "observation_cache")
    assert source_manifest_reads == 0
    assert bundle_manifest["model_hash"] == source_manifest["model_hash"]
    assert bundle_manifest["model_hash"] != alternate_manifest["model_hash"]
    assert bundle_manifest["source_cache_manifest_sha256"] == source_manifest_hash
    assert copied_hash == bundle_manifest["observation_cache_hash"] == source_hash
    assert (
        sha256_file(
            fixture.output_dir / "observation_cache" / "cache_manifest.json"
        )
        == source_manifest_hash
    )


def test_prepare_set03_validation_bundle_rejects_source_manifest_whitespace_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    _, original_cache_hash = load_observation_cache(fixture.cache_dir)
    original_write_audit_csv = command._write_audit_csv

    def write_audit_csv_and_drift_source(
        path: Path,
        rows: Sequence[Mapping[str, object]],
    ) -> None:
        original_write_audit_csv(path, rows)
        _append_manifest_whitespace(fixture.cache_dir)

    monkeypatch.setattr(command, "_write_audit_csv", write_audit_csv_and_drift_source)
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    with pytest.raises(ValueError, match="cache manifest changed"):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )

    _, drifted_cache_hash = load_observation_cache(fixture.cache_dir)
    assert drifted_cache_hash == original_cache_hash
    assert not fixture.output_dir.exists()
    assert not list(tmp_path.glob(".*.part"))


def test_prepare_set03_validation_bundle_rejects_copied_manifest_whitespace_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    _, source_cache_hash = load_observation_cache(fixture.cache_dir)
    original_copytree = command.shutil.copytree

    def copytree_and_drift_manifest(source: Path, destination: Path) -> Path:
        original_copytree(source, destination)
        _append_manifest_whitespace(destination)
        _, copied_cache_hash = load_observation_cache(destination)
        assert copied_cache_hash == source_cache_hash
        return destination

    monkeypatch.setattr(command.shutil, "copytree", copytree_and_drift_manifest)
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    with pytest.raises(ValueError, match="copied cache manifest"):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )

    assert not fixture.output_dir.exists()
    assert not list(tmp_path.glob(".*.part"))


def test_prepare_set03_validation_bundle_rejects_file_added_before_cache_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    original_copytree = command.shutil.copytree

    def copytree_after_source_injection(source: Path, destination: Path) -> Path:
        (source / "bundle_manifest.json").write_text("{}\n", encoding="utf-8")
        return original_copytree(source, destination)

    monkeypatch.setattr(command.shutil, "copytree", copytree_after_source_injection)
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    with pytest.raises(ValueError, match="frozen cache schema"):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )

    assert not fixture.output_dir.exists()
    assert not list(tmp_path.glob(".*.part"))


def test_prepare_set03_validation_bundle_rejects_extra_file_in_copied_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    original_copytree = command.shutil.copytree

    def copytree_and_add_file(source: Path, destination: Path) -> Path:
        copied = original_copytree(source, destination)
        (destination / "bundle_manifest.json").write_text("{}\n", encoding="utf-8")
        return copied

    monkeypatch.setattr(command.shutil, "copytree", copytree_and_add_file)
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    with pytest.raises(ValueError, match="frozen cache schema"):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )

    assert not fixture.output_dir.exists()
    assert not list(tmp_path.glob(".*.part"))


def test_prepare_set03_validation_bundle_rejects_uncovered_truth_hash_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    _rewrite_cache_manifest(
        fixture.cache_dir,
        {"uncovered_truth_window_ids_hash": "0" * 64},
    )
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    with pytest.raises(ValueError, match="uncovered truth window hash"):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )

    assert not fixture.output_dir.exists()
    assert not list(tmp_path.glob(".*.part"))


def test_prepare_set03_validation_bundle_rejects_truncated_candidate_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    _rewrite_cache_manifest(
        fixture.cache_dir,
        {
            "frame_range": [1, 20000],
            "decoded_frame_count": 20000,
            "expected_decoded_frame_count": 20000,
        },
    )
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    with pytest.raises(ValueError, match="frame_range"):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )


@pytest.mark.parametrize(
    "candidate_parameters_sha256",
    [
        "19279a30b53e0137105fec77cd9331fa4f32d7ee6900b518f1bf2ad6133e8a83",
        "f" * 64,
    ],
    ids=["v1-parameters", "arbitrary-valid-sha256"],
)
def test_prepare_set03_validation_bundle_rejects_unbound_candidate_parameters_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    candidate_parameters_sha256: str,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    _rewrite_cache_manifest(
        fixture.cache_dir,
        {"candidate_parameters_sha256": candidate_parameters_sha256},
    )
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    with pytest.raises(ValueError, match="candidate_parameters_sha256"):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )


def test_prepare_set03_validation_bundle_rejects_calibration_config_hash_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    _rewrite_cache_manifest(fixture.cache_dir, {"calibration_config_hash": "f" * 64})
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    with pytest.raises(ValueError, match="calibration_config_hash"):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("candidate_schema_version", 1),
        ("lane_speed_corrections", {"1": 0.972, "2": 0.934, "3": 0.901}),
        ("speed_correction_application", "longitudinal_y_only"),
        (
            "official_speed_reference",
            {
                "repository": "https://github.com/dluvizon/vehicle-dsm",
                "commit": "0" * 40,
                "path": "gst-plugin/src/speed/speed.cpp",
                "function": "metric_calc_velocity_ipm",
                "source_lines": "14-20,136-150",
            },
        ),
    ],
)
def test_prepare_set03_validation_bundle_rejects_v2_semantic_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    value: object,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    _rewrite_cache_manifest(fixture.cache_dir, {field_name: value})
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    with pytest.raises(ValueError, match=field_name):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )


def test_prepare_set03_validation_bundle_rejects_nonfrozen_ambiguity_margin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.07,
        ),
    )

    with pytest.raises(ValueError, match="ambiguity_coverage_margin"):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )


def test_prepare_set03_validation_bundle_rejects_clip_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence import prepare_utfpr_set03_validation as command

    fixture = _write_fixture(tmp_path)
    drifted_clip = "other.h264"
    _rewrite_cache_manifest(
        fixture.cache_dir,
        {
            "clip": drifted_clip,
            "uncovered_truth_window_ids_hash": canonical_hash(
                {"measurement_ids": [f"Set03:{drifted_clip}:000002"]}
            ),
        },
    )
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda path, *, set_id: SimpleNamespace(
            source_hash=sha256_file(path),
            min_anchor_coverage=0.90,
            ambiguity_coverage_margin=0.05,
        ),
    )

    with pytest.raises(ValueError, match="candidate cache clip"):
        command.prepare_set03_validation_bundle(
            fixture.config_path,
            parameters_path=fixture.parameters_path,
            cache_dir=fixture.cache_dir,
            truth_path=fixture.truth_path,
            output_dir=fixture.output_dir,
        )


class _Fixture:
    def __init__(
        self,
        *,
        config_path: Path,
        parameters_path: Path,
        cache_dir: Path,
        truth_path: Path,
        output_dir: Path,
    ) -> None:
        self.config_path = config_path
        self.parameters_path = parameters_path
        self.cache_dir = cache_dir
        self.truth_path = truth_path
        self.output_dir = output_dir


def _write_fixture(tmp_path: Path, *, uncovered_tracker_id: int = 2) -> _Fixture:
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text("frozen-config\n", encoding="utf-8")
    parameters_path = (
        Path(__file__).resolve().parents[5]
        / "data/tests/utfpr_set03_metric_candidate.yaml"
    )
    parameters = load_utfpr_metric_candidate_parameters(parameters_path)
    truth_path = tmp_path / "Set03_video01.xml"
    truth_path.write_text(
        """<GroundTruthRoot><gtruth>
  <vehicle iframe="2" lane="1" moto="False" plate="True" radar="True" sema="False">
    <region x="10" y="10" w="5" h="5" />
    <radar frame_start="2" frame_end="3" speed="40.0" />
  </vehicle>
  <vehicle iframe="24294" lane="2" moto="False" plate="True" radar="True" sema="False">
    <region x="50" y="50" w="5" h="5" />
    <radar frame_start="24294" frame_end="24334" speed="49.81" />
  </vehicle>
  <vehicle iframe="100" lane="3" moto="False" plate="True" radar="True" sema="True">
    <region x="90" y="90" w="5" h="5" />
    <radar frame_start="100" frame_end="110" speed="45.0" />
  </vehicle>
</gtruth></GroundTruthRoot>
""",
        encoding="utf-8",
    )
    clip = "Set03_video01.h264"
    uncovered_id = f"Set03:{clip}:000002"
    cache_dir = tmp_path / "candidate-cache"
    write_observation_cache(
        cache_dir,
        [
            _observation(2, 1, [0.0, 0.0, 30.0, 30.0]),
            _observation(
                24294,
                uncovered_tracker_id,
                [40.0, 40.0, 70.0, 70.0],
            ),
        ],
        {
            "dataset_id": "utfpr",
            "set_id": "Set03",
            "split": "validation",
            "clip": clip,
            "camera_id": "utfpr_set03",
            "candidate_only": True,
            "pilot_only": False,
            "calibration_trusted": False,
            "metric_speed_admitted": False,
            "calibration_source": "utfpr_official_ipm_60px_per_m_lane_speed_candidate_v2",
            "calibration_mode": "utfpr_official_ipm_60px_per_m_lane_speed_candidate_v2",
            "candidate_schema_version": 2,
            "lane_speed_corrections": {"1": 0.972, "2": 0.933, "3": 0.901},
            "speed_correction_application": "isotropic_world_scale",
            "official_speed_reference": {
                "repository": "https://github.com/dluvizon/vehicle-dsm",
                "commit": "7f1ac866d06c6b51dc55c16546d25f0e00c7b037",
                "path": "gst-plugin/src/speed/speed.cpp",
                "function": "metric_calc_velocity_ipm",
                "source_lines": "14-20,136-150",
            },
            "metric_units": "meters_candidate_untrusted",
            "frame_range": [1, 24301],
            "decoded_frame_count": 24301,
            "expected_decoded_frame_count": 24301,
            "max_truth_anchor_frame": 24294,
            "max_truth_frame_end": 24334,
            "full_video_coverage": True,
            "truth_window_coverage_complete": False,
            "uncovered_truth_window_count": 1,
            "uncovered_truth_window_ids_hash": canonical_hash(
                {"measurement_ids": [uncovered_id]}
            ),
            "truth_hash": sha256_file(truth_path),
            "utfpr_config_sha256": sha256_file(config_path),
            "model_hash": "1" * 64,
            "video_hash": "2" * 64,
            "asset_manifest_sha256": "3" * 64,
            "lanes_sha256": "4" * 64,
            "matrix_sha256": "5" * 64,
            "candidate_parameters_sha256": parameters.source_sha256,
            "calibration_config_hash": canonical_hash(
                metric_candidate_calibration_config_payload(
                    parameters,
                    utfpr_config_sha256=sha256_file(config_path),
                    asset_manifest_sha256="3" * 64,
                    lanes_sha256="4" * 64,
                    matrix_sha256="5" * 64,
                )
            ),
            "detector_config": {"model_name": "yolo11n.pt"},
            "tracker_config": {"type": "ByteTrack", "frame_rate": 30.15},
            "command": "fixture",
        },
    )
    return _Fixture(
        config_path=config_path,
        parameters_path=parameters_path,
        cache_dir=cache_dir,
        truth_path=truth_path,
        output_dir=tmp_path / "validation-bundle",
    )


def _rewrite_cache_manifest(cache_dir: Path, updates: dict[str, object]) -> None:
    observations, _ = load_observation_cache(cache_dir)
    manifest_path = cache_dir / "cache_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(updates)
    metadata = {
        key: value
        for key, value in manifest.items()
        if key not in {"count", "observation_cache_hash"}
    }
    manifest["observation_cache_hash"] = canonical_hash(
        {"metadata": metadata, "observations": observations}
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _append_manifest_whitespace(cache_dir: Path) -> None:
    manifest_path = cache_dir / "cache_manifest.json"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8") + " \n",
        encoding="utf-8",
    )


def _observation(
    frame_index: int,
    tracker_id: int,
    bbox: list[float],
) -> dict[str, object]:
    return {
        "frame_index": frame_index,
        "timestamp_s": frame_index / 30.15,
        "tracker_id": tracker_id,
        "class_id": 2,
        "class_name": "car",
        "bbox": bbox,
        "detection_confidence": 0.9,
        "ground_contact_point": [(bbox[0] + bbox[2]) / 2.0, bbox[3]],
        "world_point": [(bbox[0] + bbox[2]) / 2.0, bbox[3]],
        "calibration_quality": 0.0,
    }
