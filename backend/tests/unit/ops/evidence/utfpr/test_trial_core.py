from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import ops.evidence.utfpr.trial_core as trial_core_module
import pytest
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from domain.speed.interval_estimation import IntervalSpeedMethod
from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    sha256_file,
    write_ground_truth_associations_csv,
    write_observation_cache,
    write_truth_events_csv,
)
from ops.evidence.utfpr.trial_core import (
    UTFPRBaseTrialConfig,
    UTFPRGroundContactMode,
    UTFPRSet01TrialInputs,
    UTFPRSet01TrialSourceSpec,
    build_set01_base_trial,
    load_base_trial_artifact,
    load_set01_trial_inputs,
    write_base_trial_artifact,
)


def test_base_trial_is_truth_blind_and_preserves_all_eligible_measurements(
    tmp_path: Path,
) -> None:
    original_inputs = load_set01_trial_inputs(_write_source_bundle(tmp_path / "original"))
    changed_inputs = load_set01_trial_inputs(
        _write_source_bundle(tmp_path / "changed", truth_speed_offset=100.0)
    )
    config = _config()

    original = build_set01_base_trial(original_inputs, config)
    changed = build_set01_base_trial(changed_inputs, config)

    assert original.records == changed.records
    assert original.records_hash == changed.records_hash
    assert [record.measurement_id for record in original.records] == [
        "Set01:clip:000001",
        "Set01:clip:000002",
    ]

    associated, unmatched = original.records
    assert associated.tracker_id == 7
    assert associated.observed_lane_id == "1"
    assert associated.predicted_speed_kmh == pytest.approx(0.06)
    assert associated.frame_coverage == 1.0
    assert associated.maximum_frame_gap == 0
    assert associated.estimation_exclusion_reason is None

    assert unmatched.association_status is AssociationStatus.UNMATCHED
    assert unmatched.tracker_id is None
    assert unmatched.predicted_speed_kmh is None
    assert unmatched.association_exclusion_reason == "no_spatial_match"


def test_base_trial_config_hash_covers_every_effective_fixed_parameter() -> None:
    config = UTFPRBaseTrialConfig(
        contact_point_mode=UTFPRGroundContactMode.CACHED,
        method=IntervalSpeedMethod.HUBER,
        max_frame_gap=20,
    )
    expected = {
        "base_sigma_ratio": 0.025,
        "contact_point_mode": "cached",
        "huber_delta_m": 0.2,
        "lane_speed_scales": [],
        "longitudinal_axis": [0.0, 1.0],
        "max_frame_gap": 20,
        "method": "huber",
        "min_frame_coverage": 0.5,
        "min_samples": 8,
        "min_span_s": 0.4,
        "minimum_sigma_px": 1.0,
        "projection_contact_point_mode": "cached",
        "vertical_inset_ratio": 0.0,
    }

    assert config.scalar_config == expected
    assert config.configuration_hash == canonical_hash(expected)
    assert config.estimation_config().lane_speed_scales == ()

    with pytest.raises(ValueError, match="max_frame_gap"):
        UTFPRBaseTrialConfig(
            contact_point_mode=UTFPRGroundContactMode.CACHED,
            method=IntervalSpeedMethod.OLS,
            max_frame_gap=10,
        )


def test_base_trial_artifact_is_deterministic_verified_and_write_once(
    tmp_path: Path,
) -> None:
    build = _build(tmp_path / "source")
    output_dir = tmp_path / "trial"

    artifact_hash = write_base_trial_artifact(output_dir, build)
    loaded = load_base_trial_artifact(output_dir, artifact_hash)

    assert loaded.records == build.records
    assert loaded.manifest["artifact_hash"] == artifact_hash
    assert loaded.manifest["records_hash"] == build.records_hash
    assert loaded.manifest["source_hashes"] == build.source_hashes.to_mapping()

    with pytest.raises(FileExistsError):
        write_base_trial_artifact(output_dir, build)

    records_path = output_dir / "records.jsonl"
    records_path.write_text(records_path.read_text() + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="records SHA256"):
        load_base_trial_artifact(
            output_dir,
            expected_artifact_hash=artifact_hash,
        )


def test_base_trial_artifact_rejects_self_consistent_reanchoring(tmp_path: Path) -> None:
    build = _build(tmp_path / "source")
    output_dir = tmp_path / "trial"
    expected_hash = write_base_trial_artifact(output_dir, build)
    reanchored_hash = _rewrite_artifact_manifest(
        output_dir,
        projected_observation_count=build.projected_observation_count + 1,
    )

    assert reanchored_hash != expected_hash
    with pytest.raises(ValueError, match="expected artifact hash"):
        load_base_trial_artifact(
            output_dir,
            expected_artifact_hash=expected_hash,
        )


@pytest.mark.parametrize("expected_hash", ["", "A" * 64, True])
def test_base_trial_artifact_rejects_invalid_external_hash(
    tmp_path: Path,
    expected_hash: object,
) -> None:
    output_dir = tmp_path / "trial"
    write_base_trial_artifact(output_dir, _build(tmp_path / "source"))

    with pytest.raises(ValueError, match="expected_artifact_hash"):
        load_base_trial_artifact(
            output_dir,
            expected_artifact_hash=expected_hash,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("dataset_id", "other"),
        ("set_id", "Set03"),
        ("split", "test"),
    ],
)
def test_base_trial_artifact_loader_enforces_identity(
    tmp_path: Path,
    field_name: str,
    value: object,
) -> None:
    output_dir = tmp_path / "trial"
    write_base_trial_artifact(output_dir, _build(tmp_path / "source"))
    expected_hash = _rewrite_artifact_manifest(output_dir, **{field_name: value})

    with pytest.raises(ValueError, match=field_name):
        load_base_trial_artifact(
            output_dir,
            expected_artifact_hash=expected_hash,
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("eligible_truth_count", True),
        ("record_count", 2.0),
        ("projected_observation_count", -1),
        ("outside_lane_observation_count", False),
        ("ambiguous_lane_observation_count", 1.5),
    ],
)
def test_base_trial_artifact_loader_rejects_invalid_count_types(
    tmp_path: Path,
    field_name: str,
    value: object,
) -> None:
    output_dir = tmp_path / "trial"
    write_base_trial_artifact(output_dir, _build(tmp_path / "source"))
    expected_hash = _rewrite_artifact_manifest(output_dir, **{field_name: value})

    with pytest.raises(ValueError, match=field_name):
        load_base_trial_artifact(
            output_dir,
            expected_artifact_hash=expected_hash,
        )


@pytest.mark.parametrize("mutation", ["reverse", "duplicate"])
def test_base_trial_artifact_loader_requires_canonical_unique_records(
    tmp_path: Path,
    mutation: str,
) -> None:
    output_dir = tmp_path / "trial"
    write_base_trial_artifact(output_dir, _build(tmp_path / "source"))
    rows = _artifact_rows(output_dir)
    if mutation == "reverse":
        rows.reverse()
    else:
        rows[1] = dict(rows[0])
    expected_hash = _write_artifact_rows(output_dir, rows)

    with pytest.raises(ValueError, match="canonical order|duplicate"):
        load_base_trial_artifact(
            output_dir,
            expected_artifact_hash=expected_hash,
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("dataset_id", "other"),
        ("eligible_group", "Set03"),
    ],
)
def test_base_trial_artifact_loader_enforces_record_identity(
    tmp_path: Path,
    field_name: str,
    value: object,
) -> None:
    output_dir = tmp_path / "trial"
    write_base_trial_artifact(output_dir, _build(tmp_path / "source"))
    rows = _artifact_rows(output_dir)
    rows[0][field_name] = value
    expected_hash = _write_artifact_rows(output_dir, rows)

    with pytest.raises(ValueError, match=field_name):
        load_base_trial_artifact(
            output_dir,
            expected_artifact_hash=expected_hash,
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("frame_start", True),
        ("frame_start", 1.0),
        ("frame_start", -1),
        ("frame_end", False),
        ("frame_end", 9.0),
        ("frame_end", -1),
        ("tracker_id", True),
        ("tracker_id", 7.0),
        ("tracker_id", -1),
    ],
)
def test_base_trial_record_rejects_non_integer_or_negative_identifiers(
    tmp_path: Path,
    field_name: str,
    value: object,
) -> None:
    record = _build(tmp_path / "source").records[0]

    with pytest.raises(ValueError, match=field_name):
        replace(record, **{field_name: value})


@pytest.mark.parametrize("value", [True, "invalid", None, -0.1, 1.1, float("inf")])
def test_base_trial_record_frame_coverage_errors_are_value_errors(
    tmp_path: Path,
    value: object,
) -> None:
    record = _build(tmp_path / "source").records[0]

    with pytest.raises(ValueError, match="frame_coverage"):
        replace(record, frame_coverage=value)


def test_loaded_inputs_cannot_be_publicly_forged_or_replaced(tmp_path: Path) -> None:
    inputs = load_set01_trial_inputs(_write_source_bundle(tmp_path))

    with pytest.raises(TypeError):
        UTFPRSet01TrialInputs(
            truths=inputs.truths,
            associations=inputs.associations,
            observation_rows=inputs.observation_rows,
            lanes=inputs.lanes,
            source_hashes=inputs.source_hashes,
        )
    with pytest.raises(TypeError):
        replace(inputs, truths=inputs.truths)


def test_loaded_inputs_are_deeply_immutable(tmp_path: Path) -> None:
    inputs = load_set01_trial_inputs(_write_source_bundle(tmp_path))

    with pytest.raises(FrozenInstanceError):
        inputs.truths[0].gt_speed_kmh = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        inputs.associations[0].tracker_id = 8  # type: ignore[misc]
    with pytest.raises(TypeError):
        inputs.observation_rows[0]["tracker_id"] = 8  # type: ignore[index]
    bbox = inputs.observation_rows[0]["bbox"]
    assert isinstance(bbox, list)
    with pytest.raises(TypeError):
        bbox[0] = 0.0
    with pytest.raises(ValueError):
        inputs.lanes[0].image_to_ipm_px.setflags(write=True)


@pytest.mark.parametrize(
    "field_name",
    ["truths", "associations", "observation_rows", "lanes", "source_hashes"],
)
def test_build_revalidates_loaded_input_provenance(
    tmp_path: Path,
    field_name: str,
) -> None:
    inputs = load_set01_trial_inputs(_write_source_bundle(tmp_path))
    if field_name == "truths":
        value = (replace(inputs.truths[0], gt_speed_kmh=999.0), *inputs.truths[1:])
    elif field_name == "associations":
        value = (replace(inputs.associations[0], tracker_id=8), *inputs.associations[1:])
    elif field_name == "observation_rows":
        row = dict(inputs.observation_rows[0])
        row["detection_confidence"] = 0.8
        value = (row, *inputs.observation_rows[1:])
    elif field_name == "lanes":
        lane = inputs.lanes[0]
        shifted = tuple((x + 1.0, y) for x, y in lane.lane_polygon_px)
        value = (replace(lane, lane_polygon_px=shifted), *inputs.lanes[1:])
    else:
        value = replace(inputs.source_hashes, lanes_sha256="f" * 64)
    object.__setattr__(inputs, field_name, value)

    with pytest.raises(ValueError, match="provenance"):
        build_set01_base_trial(inputs, _config())


def test_set01_source_loader_binds_bundle_cache_association_and_geometry(
    tmp_path: Path,
) -> None:
    spec = _write_source_bundle(tmp_path)

    inputs = load_set01_trial_inputs(spec)

    assert len(inputs.truths) == 2
    assert len(inputs.associations) == 2
    assert len(inputs.observation_rows) == 10
    assert inputs.source_hashes.bundle_manifest_sha256 == spec.bundle_manifest_sha256
    assert inputs.source_hashes.lanes_sha256 == spec.lanes_sha256


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("dataset_id", "other"),
        ("set_id", "Set03"),
        ("split", "test"),
    ],
)
def test_set01_source_loader_enforces_identity(
    tmp_path: Path,
    field_name: str,
    value: object,
) -> None:
    spec = _rewrite_bundle_manifest(
        _write_source_bundle(tmp_path),
        **{field_name: value},
    )

    with pytest.raises(ValueError, match=field_name):
        load_set01_trial_inputs(spec)


@pytest.mark.parametrize("value", [True, 2.0, -1])
def test_set01_source_loader_rejects_invalid_eligible_count(
    tmp_path: Path,
    value: object,
) -> None:
    spec = _rewrite_bundle_manifest(
        _write_source_bundle(tmp_path),
        eligible_truth_count=value,
    )

    with pytest.raises(ValueError, match="eligible_truth_count"):
        load_set01_trial_inputs(spec)


def test_set01_source_loader_rejects_symlinked_geometry(tmp_path: Path) -> None:
    spec = _write_source_bundle(tmp_path)
    linked_lanes = tmp_path / "linked-lanes.xml"
    linked_lanes.symlink_to(spec.lanes_path)

    with pytest.raises(ValueError, match="regular file|symlink"):
        load_set01_trial_inputs(replace(spec, lanes_path=linked_lanes))


def test_set01_source_loader_rejects_symlinked_parent(tmp_path: Path) -> None:
    real_root = tmp_path / "real"
    spec = _write_source_bundle(real_root)
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(real_root, target_is_directory=True)
    linked_spec = replace(
        spec,
        bundle_dir=linked_root / "bundle",
        lanes_path=linked_root / "lanes.xml",
        matrix_path=linked_root / "matrix.txt",
    )

    with pytest.raises(ValueError, match="symlink"):
        load_set01_trial_inputs(linked_spec)


def test_source_loader_does_not_hash_then_reread_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _write_source_bundle(tmp_path)
    truth_path = spec.bundle_dir / "truth_events.csv"
    original_sha256_file = sha256_file

    def hash_then_mutate(path: Path) -> str:
        digest = original_sha256_file(path)
        if path == truth_path:
            source = path.read_text(encoding="utf-8")
            path.write_text(source.replace("50.0", "150.0", 1), encoding="utf-8")
        return digest

    monkeypatch.setattr(trial_core_module, "sha256_file", hash_then_mutate, raising=False)

    inputs = load_set01_trial_inputs(spec)

    assert inputs.truths[0].gt_speed_kmh == 50.0


def test_artifact_io_rejects_symlinked_parent(tmp_path: Path) -> None:
    build = _build(tmp_path / "source")
    real_parent = tmp_path / "real"
    real_parent.mkdir()
    linked_parent = tmp_path / "linked"
    linked_parent.symlink_to(real_parent, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        write_base_trial_artifact(linked_parent / "trial", build)

    output_dir = real_parent / "trial"
    artifact_hash = write_base_trial_artifact(output_dir, build)
    with pytest.raises(ValueError, match="symlink"):
        load_base_trial_artifact(
            linked_parent / "trial",
            expected_artifact_hash=artifact_hash,
        )


def _config() -> UTFPRBaseTrialConfig:
    return UTFPRBaseTrialConfig(
        contact_point_mode=UTFPRGroundContactMode.BBOX_BOTTOM,
        method=IntervalSpeedMethod.OLS,
        max_frame_gap=15,
    )


def _build(tmp_path: Path):
    return build_set01_base_trial(
        load_set01_trial_inputs(_write_source_bundle(tmp_path)),
        _config(),
    )


def _truth(
    measurement_id: str,
    *,
    frame_start: int,
    frame_end: int,
    speed: float,
) -> SpeedGroundTruthEvent:
    return SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="clip",
        camera_id="utfpr_set01",
        measurement_id=measurement_id,
        measurement_line="utfpr_annotation_window",
        lane_id="1",
        frame_index=frame_start,
        frame_start=frame_start,
        frame_end=frame_end,
        class_name="vehicle",
        gt_speed_kmh=speed,
        source="utfpr_inductive_loop",
        confidence=1.0,
        eligible_group="Set01",
    )


def _truths(speed_offset: float = 0.0) -> tuple[SpeedGroundTruthEvent, ...]:
    return (
        _truth(
            "Set01:clip:000001",
            frame_start=0,
            frame_end=9,
            speed=50.0 + speed_offset,
        ),
        _truth(
            "Set01:clip:000002",
            frame_start=20,
            frame_end=29,
            speed=40.0 + speed_offset,
        ),
    )


def _associations(
    truths: tuple[SpeedGroundTruthEvent, ...],
) -> tuple[GroundTruthAssociation, ...]:
    return (
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="clip",
            camera_id="utfpr_set01",
            measurement_id=truths[0].measurement_id,
            status=AssociationStatus.ASSOCIATED,
            tracker_id=7,
            spatial_compatible=True,
            temporal_overlap_frames=10,
        ),
        GroundTruthAssociation(
            dataset_id="utfpr",
            clip="clip",
            camera_id="utfpr_set01",
            measurement_id=truths[1].measurement_id,
            status=AssociationStatus.UNMATCHED,
            exclusion_reason="no_spatial_match",
        ),
    )


def _observations() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for frame_index in range(10):
        bottom_y = 10.0 + frame_index
        rows.append(
            {
                "frame_index": frame_index,
                "timestamp_s": frame_index / 10.0,
                "tracker_id": 7,
                "class_id": 2,
                "class_name": "car",
                "bbox": [4.0, bottom_y - 4.0, 6.0, bottom_y],
                "detection_confidence": 0.9,
                "ground_contact_point": [5.0, 1000.0 - frame_index],
                "world_point": [0.0, 0.0],
                "calibration_quality": 0.0,
            }
        )
    return rows


def _write_source_bundle(
    tmp_path: Path,
    *,
    truth_speed_offset: float = 0.0,
) -> UTFPRSet01TrialSourceSpec:
    bundle_dir = tmp_path / "bundle"
    cache_dir = bundle_dir / "observation_cache"
    bundle_dir.mkdir(parents=True)
    truths = _truths(truth_speed_offset)
    associations = _associations(truths)
    truth_path = bundle_dir / "truth_events.csv"
    association_path = bundle_dir / "associations.csv"
    write_truth_events_csv(truth_path, truths)
    cache_hash = write_observation_cache(
        cache_dir,
        _observations(),
        {
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "split": "dev",
            "camera_id": "utfpr_set01",
            "clip": "clip",
        },
    )
    write_ground_truth_associations_csv(
        association_path,
        associations,
        observation_cache_hash=cache_hash,
    )
    bundle_manifest = {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "camera_id": "utfpr_set01",
        "clip": "clip",
        "eligible_truth_count": len(truths),
        "truth_events_path": "truth_events.csv",
        "truth_events_sha256": sha256_file(truth_path),
        "association_path": "associations.csv",
        "association_artifact_hash": association_artifact_hash(association_path),
        "observation_cache_path": "observation_cache",
        "observation_cache_hash": cache_hash,
        "metric_speed_admitted": False,
        "pilot_only": True,
    }
    manifest_path = bundle_dir / "bundle_manifest.json"
    manifest_path.write_text(
        json.dumps(bundle_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lanes_path = tmp_path / "lanes.xml"
    matrix_path = tmp_path / "matrix.txt"
    lanes_path.write_text(_lanes_xml(), encoding="utf-8")
    matrix_path.write_text(_matrix_text(), encoding="utf-8")
    return UTFPRSet01TrialSourceSpec(
        bundle_dir=bundle_dir,
        lanes_path=lanes_path,
        matrix_path=matrix_path,
        bundle_manifest_sha256=sha256_file(manifest_path),
        lanes_sha256=sha256_file(lanes_path),
        matrix_sha256=sha256_file(matrix_path),
    )


def _rewrite_bundle_manifest(
    spec: UTFPRSet01TrialSourceSpec,
    **changes: object,
) -> UTFPRSet01TrialSourceSpec:
    manifest_path = spec.bundle_dir / "bundle_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload.update(changes)
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return replace(spec, bundle_manifest_sha256=sha256_file(manifest_path))


def _artifact_rows(output_dir: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in (output_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_artifact_rows(
    output_dir: Path,
    rows: list[dict[str, object]],
) -> str:
    records_bytes = b"".join(
        (
            json.dumps(
                row,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            )
            + "\n"
        ).encode("utf-8")
        for row in rows
    )
    (output_dir / "records.jsonl").write_bytes(records_bytes)
    return _rewrite_artifact_manifest(
        output_dir,
        eligible_truth_count=len(rows),
        record_count=len(rows),
        records_hash=canonical_hash(rows),
        records_sha256=hashlib.sha256(records_bytes).hexdigest(),
    )


def _rewrite_artifact_manifest(output_dir: Path, **changes: object) -> str:
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(changes)
    manifest.pop("artifact_hash", None)
    artifact_hash = canonical_hash(manifest)
    manifest["artifact_hash"] = artifact_hash
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return artifact_hash


def _lanes_xml() -> str:
    rows = ["<root><lanes>"]
    for lane_id, left in enumerate((0, 20, 40), start=1):
        right = left + 20
        points = (
            f'<pTopLeft x="{left}" y="0"/>',
            f'<pTopRight x="{right}" y="0"/>',
            f'<pBotRight x="{right}" y="30"/>',
            f'<pBotLeft x="{left}" y="30"/>',
        )
        rows.append(f'<lane id="{lane_id}">{"".join(points)}</lane>')
        rows.append(f'<measure id="{lane_id}">{"".join(points)}</measure>')
    rows.append("</lanes></root>")
    return "".join(rows)


def _matrix_text() -> str:
    block = "0.1 0 0\n0 0.1 0\n0 0 1"
    return f"{block}\n\n{block}\n\n{block}\n"
