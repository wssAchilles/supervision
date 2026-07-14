from __future__ import annotations

import hashlib
import json
from dataclasses import fields, replace
from pathlib import Path

import pytest
from domain.speed.interval_estimation import MetricObservationV2
from infrastructure.benchmarks.utfpr_metric_observations import (
    ContactPointMode,
    MetricObservationProjectionConfig,
)
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.metric_observation_cache import (
    MetricObservationCacheBuild,
    load_metric_observation_cache,
    write_metric_observation_cache,
)
from ops.evidence.utfpr.metric_observation_cache import io as metric_cache_io


def test_metric_cache_is_deterministic_verified_and_write_once(tmp_path: Path) -> None:
    build = _build()
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first_hash = write_metric_observation_cache(first_dir, build)
    second_hash = write_metric_observation_cache(
        second_dir,
        replace(build, observations=tuple(reversed(build.observations))),
    )
    loaded = load_metric_observation_cache(
        first_dir,
        expected_metric_cache_hash=first_hash,
    )

    assert first_hash == second_hash
    assert [row.frame_index for row in loaded.observations] == [1, 2]
    assert loaded.manifest["metric_cache_hash"] == first_hash
    assert loaded.manifest["rows_hash"] == canonical_hash(
        [row.to_mapping() for row in loaded.observations]
    )

    with pytest.raises(FileExistsError):
        write_metric_observation_cache(first_dir, build)


def test_metric_cache_build_has_no_point_calibration_input() -> None:
    assert "point_calibration_hash" not in {
        field.name for field in fields(MetricObservationCacheBuild)
    }


def test_metric_cache_manifest_omits_point_calibration_hash(tmp_path: Path) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    manifest = json.loads((output_dir / "metric_cache_manifest.json").read_text(encoding="utf-8"))

    assert "point_calibration_hash" not in manifest


def test_metric_cache_loader_rejects_resealed_point_calibration_hash(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    expected_hash = _rewrite_manifest(output_dir, point_calibration_hash="3" * 64)

    with pytest.raises(ValueError, match="fields differ"):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def test_metric_cache_loader_rejects_tampered_rows(tmp_path: Path) -> None:
    output_dir = tmp_path / "cache"
    expected_hash = write_metric_observation_cache(output_dir, _build())
    rows_path = output_dir / "metric_observations.jsonl"
    rows_path.write_bytes(rows_path.read_bytes() + b"{}\n")

    with pytest.raises(ValueError, match="rows SHA256"):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("schema_version", 2, "schema_version"),
        ("truth_hash", "a" * 64, "fields differ"),
        ("profile", "full", "fields differ"),
    ],
)
def test_metric_cache_loader_rejects_rehashed_schema_or_forbidden_fields(
    tmp_path: Path,
    field_name: str,
    value: object,
    message: str,
) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    expected_hash = _rewrite_manifest(output_dir, **{field_name: value})

    with pytest.raises(ValueError, match=message):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def test_metric_cache_loader_rejects_resealed_lane_speed_calibration_fields(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    expected_hash = _rewrite_manifest(
        output_dir,
        lane_speed_corrections={"1": {"scale": 1.02, "offset_mps": -0.1}},
        speed_correction_application="per_lane_affine",
    )

    with pytest.raises(ValueError, match="fields differ"):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def test_metric_cache_rejects_duplicate_or_reordered_row_identity(tmp_path: Path) -> None:
    duplicate = replace(
        _build(),
        observations=(_observation(1, 0.1, 1.0), _observation(1, 0.1, 2.0)),
    )
    with pytest.raises(ValueError, match="duplicate"):
        write_metric_observation_cache(tmp_path / "duplicate", duplicate)

    output_dir = tmp_path / "reordered"
    write_metric_observation_cache(output_dir, _build())
    rows = _read_rows(output_dir)
    rows.reverse()
    expected_hash = _write_rows_and_reseal(output_dir, rows)

    with pytest.raises(ValueError, match="canonical order"):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def test_metric_cache_identity_binds_all_projection_sources(tmp_path: Path) -> None:
    build = _build()
    variants = (
        replace(build, source_observation_cache_hash="8" * 64),
        replace(build, source_observation_manifest_sha256="7" * 64),
        replace(build, geometry_asset_group="utfpr_official_other_geometry"),
        replace(build, lanes_sha256="5" * 64),
        replace(build, matrix_sha256="4" * 64),
        replace(
            build,
            projection_config=MetricObservationProjectionConfig(
                contact_point_mode=ContactPointMode.BBOX_INSET,
                vertical_inset_ratio=0.01,
                base_sigma_ratio=0.025,
                minimum_sigma_px=1.0,
            ),
        ),
    )

    hashes = {
        write_metric_observation_cache(tmp_path / f"cache-{index}", candidate)
        for index, candidate in enumerate((build, *variants))
    }

    assert len(hashes) == len(variants) + 1


def test_metric_observation_projection_hash_binds_only_projection_and_geometry(
    tmp_path: Path,
) -> None:
    build = _build()
    config = build.projection_config
    projection_variants = (
        replace(
            build, projection_config=replace(config, contact_point_mode=ContactPointMode.CACHED)
        ),
        replace(build, projection_config=replace(config, vertical_inset_ratio=0.01)),
        replace(build, projection_config=replace(config, base_sigma_ratio=0.03)),
        replace(build, projection_config=replace(config, minimum_sigma_px=2.0)),
        replace(build, geometry_asset_group="utfpr_official_other_geometry"),
        replace(build, lanes_sha256="5" * 64),
        replace(build, matrix_sha256="4" * 64),
    )
    content_variants = (
        replace(build, source_observation_cache_hash="8" * 64),
        replace(build, source_observation_manifest_sha256="7" * 64),
        replace(
            build,
            observations=(
                _observation(2, 0.2, 20.0),
                _observation(1, 0.1, 10.0),
            ),
        ),
    )

    def write(candidate: MetricObservationCacheBuild, index: int) -> tuple[str, str]:
        output_dir = tmp_path / f"projection-{index}"
        cache_hash = write_metric_observation_cache(output_dir, candidate)
        manifest = json.loads(
            (output_dir / "metric_cache_manifest.json").read_text(encoding="utf-8")
        )
        projection_hash = manifest["metric_observation_projection_hash"]
        assert isinstance(projection_hash, str)
        return cache_hash, projection_hash

    base_cache_hash, base_projection_hash = write(build, 0)
    projection_results = [
        write(candidate, index) for index, candidate in enumerate(projection_variants, start=1)
    ]
    content_results = [
        write(candidate, index) for index, candidate in enumerate(content_variants, start=20)
    ]

    assert all(projection_hash != base_projection_hash for _, projection_hash in projection_results)
    assert all(projection_hash == base_projection_hash for _, projection_hash in content_results)
    assert all(
        cache_hash != base_cache_hash for cache_hash, _ in (*projection_results, *content_results)
    )


def test_metric_cache_round_trip_strips_geometry_asset_group(tmp_path: Path) -> None:
    build = replace(_build(), geometry_asset_group=" canonical-group ")
    output_dir = tmp_path / "cache"

    expected_hash = write_metric_observation_cache(output_dir, build)
    loaded = load_metric_observation_cache(
        output_dir,
        expected_metric_cache_hash=expected_hash,
    )

    assert build.geometry_asset_group == "canonical-group"
    assert loaded.manifest["geometry_asset_group"] == "canonical-group"
    assert loaded.manifest["metric_cache_hash"] == expected_hash


def test_metric_cache_round_trip_canonicalizes_projection_numbers_to_float(
    tmp_path: Path,
) -> None:
    build = replace(
        _build(),
        projection_config=MetricObservationProjectionConfig(
            contact_point_mode=ContactPointMode.BBOX_INSET,
            vertical_inset_ratio=0,
            base_sigma_ratio=0.025,
            minimum_sigma_px=1,
        ),
    )
    output_dir = tmp_path / "cache"

    expected_hash = write_metric_observation_cache(output_dir, build)
    loaded = load_metric_observation_cache(
        output_dir,
        expected_metric_cache_hash=expected_hash,
    )
    projection = loaded.manifest["projection_contract"]
    assert isinstance(projection, dict)

    assert type(projection["vertical_inset_ratio"]) is float
    assert type(projection["base_sigma_ratio"]) is float
    assert type(projection["minimum_sigma_px"]) is float


def test_metric_cache_loader_rejects_resealed_noncanonical_geometry_asset_group(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    manifest = json.loads((output_dir / "metric_cache_manifest.json").read_text(encoding="utf-8"))
    projection = manifest["projection_contract"]
    geometry_asset_group = manifest["geometry_asset_group"]
    assert isinstance(projection, dict)
    assert isinstance(geometry_asset_group, str)
    expected_hash = _rewrite_manifest(
        output_dir,
        geometry_asset_group=f" {geometry_asset_group} ",
        metric_observation_projection_hash=canonical_hash(
            {
                "projection_contract": projection,
                "geometry_asset_group": geometry_asset_group,
                "lanes_sha256": manifest["lanes_sha256"],
                "matrix_sha256": manifest["matrix_sha256"],
            }
        ),
    )

    with pytest.raises(ValueError, match="geometry_asset_group"):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def test_metric_cache_loader_rejects_resealed_noncanonical_projection_number_types(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    manifest = json.loads((output_dir / "metric_cache_manifest.json").read_text(encoding="utf-8"))
    projection = manifest["projection_contract"]
    assert isinstance(projection, dict)
    canonical_projection = dict(projection)
    projection["vertical_inset_ratio"] = 0
    projection["minimum_sigma_px"] = 1
    expected_hash = _rewrite_manifest(
        output_dir,
        projection_contract=projection,
        projection_contract_hash=canonical_hash(canonical_projection),
        metric_observation_projection_hash=canonical_hash(
            {
                "projection_contract": canonical_projection,
                "geometry_asset_group": manifest["geometry_asset_group"],
                "lanes_sha256": manifest["lanes_sha256"],
                "matrix_sha256": manifest["matrix_sha256"],
            }
        ),
    )

    with pytest.raises(ValueError, match="normalized values"):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def test_metric_cache_loader_rejects_resealed_projection_hash(tmp_path: Path) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    expected_hash = _rewrite_manifest(
        output_dir,
        metric_observation_projection_hash="f" * 64,
    )

    with pytest.raises(ValueError, match="projection hash mismatch"):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def test_metric_cache_manifest_declares_unscaled_observation_schema(tmp_path: Path) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    manifest = json.loads((output_dir / "metric_cache_manifest.json").read_text(encoding="utf-8"))

    assert type(manifest["observation_schema_version"]) is int
    assert manifest["observation_schema_version"] == 2
    assert manifest["speed_calibration_applied"] is False
    assert "speed_calibration_applied" not in {
        field.name for field in fields(MetricObservationCacheBuild)
    }


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("missing", "fields differ"),
        (2.0, "observation_schema_version"),
        (True, "observation_schema_version"),
    ],
)
def test_metric_cache_loader_requires_observation_schema_version_two(
    tmp_path: Path,
    value: object,
    message: str,
) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    if value == "missing":
        expected_hash = _remove_manifest_field(output_dir, "observation_schema_version")
    else:
        expected_hash = _rewrite_manifest(output_dir, observation_schema_version=value)

    with pytest.raises(ValueError, match=message):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("missing", "fields differ"),
        (True, "speed_calibration_applied"),
        (1, "speed_calibration_applied"),
        (0, "speed_calibration_applied"),
    ],
)
def test_metric_cache_loader_requires_speed_calibration_not_applied(
    tmp_path: Path,
    value: object,
    message: str,
) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    if value == "missing":
        expected_hash = _remove_manifest_field(output_dir, "speed_calibration_applied")
    else:
        expected_hash = _rewrite_manifest(output_dir, speed_calibration_applied=value)

    with pytest.raises(ValueError, match=message):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def test_metric_cache_loader_rejects_extra_files_and_symlinked_parent(
    tmp_path: Path,
) -> None:
    build = _build()
    real_parent = tmp_path / "real"
    real_parent.mkdir()
    linked_parent = tmp_path / "linked"
    linked_parent.symlink_to(real_parent, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        write_metric_observation_cache(linked_parent / "cache", build)

    output_dir = real_parent / "cache"
    expected_hash = write_metric_observation_cache(output_dir, build)
    (output_dir / "unexpected.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="files differ"):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def test_successful_publish_does_not_clean_reused_temporary_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reused: dict[str, Path] = {}

    def publish_then_reuse(
        parent_descriptor: int,
        source_name: str,
        destination_name: str,
    ) -> None:
        metric_cache_io.os.rename(
            source_name,
            destination_name,
            src_dir_fd=parent_descriptor,
            dst_dir_fd=parent_descriptor,
        )
        source = tmp_path / source_name
        source.mkdir()
        (source / "later-owner.txt").write_text("preserve", encoding="utf-8")
        reused["path"] = source

    monkeypatch.setattr(
        metric_cache_io,
        "_rename_directory_noreplace_at",
        publish_then_reuse,
    )

    write_metric_observation_cache(tmp_path / "cache", _build())

    assert (reused["path"] / "later-owner.txt").read_text(encoding="utf-8") == "preserve"


def test_metric_cache_publish_rejects_parent_swapped_to_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    approved_parent = tmp_path / "approved"
    approved_parent.mkdir()
    displaced_parent = tmp_path / "approved-original"
    external_parent = tmp_path / "external"
    external_parent.mkdir()
    real_mkdir = metric_cache_io.os.mkdir
    swapped = False

    def swap_parent_before_staging(
        path: str | bytes | Path,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal swapped
        if not swapped:
            approved_parent.rename(displaced_parent)
            approved_parent.symlink_to(external_parent, target_is_directory=True)
            swapped = True
        real_mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(metric_cache_io.os, "mkdir", swap_parent_before_staging)

    with pytest.raises(RuntimeError, match="parent changed"):
        write_metric_observation_cache(approved_parent / "cache", _build())

    assert not (external_parent / "cache").exists()
    assert not (displaced_parent / "cache").exists()
    assert not list(displaced_parent.glob(".cache.*"))


@pytest.mark.parametrize("schema_location", ["manifest", "projection_contract"])
def test_metric_cache_loader_requires_integer_schema_versions(
    tmp_path: Path,
    schema_location: str,
) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    if schema_location == "manifest":
        expected_hash = _rewrite_manifest(output_dir, schema_version=1.0)
    else:
        manifest = json.loads(
            (output_dir / "metric_cache_manifest.json").read_text(encoding="utf-8")
        )
        projection = manifest["projection_contract"]
        assert isinstance(projection, dict)
        projection["schema_version"] = 1.0
        expected_hash = _rewrite_manifest(
            output_dir,
            projection_contract=projection,
            projection_contract_hash=canonical_hash(projection),
        )

    with pytest.raises(ValueError, match="schema_version"):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def test_metric_cache_build_rejects_auxiliary_velocity() -> None:
    observation = replace(
        _observation(1, 0.1, 1.0),
        auxiliary_velocity_mps=(4.0, 0.0),
        auxiliary_velocity_covariance_m2ps2=((0.1, 0.0), (0.0, 0.2)),
        auxiliary_velocity_confidence=0.8,
    )

    with pytest.raises(ValueError, match="auxiliary velocity"):
        replace(
            _build(),
            total_observation_count=2,
            observations=(observation,),
        )


def test_metric_cache_loader_rejects_resealed_auxiliary_velocity(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "cache"
    write_metric_observation_cache(output_dir, _build())
    rows = _read_rows(output_dir)
    rows[0]["auxiliary_velocity_mps"] = [4.0, 0.0]
    rows[0]["auxiliary_velocity_covariance_m2ps2"] = [
        [0.1, 0.0],
        [0.0, 0.2],
    ]
    rows[0]["auxiliary_velocity_confidence"] = 0.8
    expected_hash = _write_rows_and_reseal(output_dir, rows)

    with pytest.raises(ValueError, match="auxiliary velocity"):
        load_metric_observation_cache(
            output_dir,
            expected_metric_cache_hash=expected_hash,
        )


def _build() -> MetricObservationCacheBuild:
    return MetricObservationCacheBuild(
        dataset_id="utfpr",
        set_id="Set01",
        split="dev",
        source_observation_cache_hash="1" * 64,
        source_observation_manifest_sha256="2" * 64,
        projection_config=MetricObservationProjectionConfig(
            contact_point_mode=ContactPointMode.BBOX_INSET,
            vertical_inset_ratio=0.0,
            base_sigma_ratio=0.025,
            minimum_sigma_px=1.0,
        ),
        geometry_asset_group="utfpr_official_set03_geometry",
        lanes_sha256="a" * 64,
        matrix_sha256="b" * 64,
        total_observation_count=3,
        outside_lane_observation_count=1,
        ambiguous_lane_observation_count=0,
        observations=(
            _observation(2, 0.2, 2.0),
            _observation(1, 0.1, 1.0),
        ),
    )


def _observation(frame_index: int, timestamp_s: float, world_x: float) -> MetricObservationV2:
    return MetricObservationV2.from_mapping(
        {
            "schema_version": 2,
            "frame_index": frame_index,
            "timestamp_s": timestamp_s,
            "tracker_id": 7,
            "component_id": 70,
            "class_id": 2,
            "bbox_xyxy": [10.0, 20.0, 30.0, 40.0],
            "detection_confidence": 0.9,
            "ground_contact_point_px": [20.0, 40.0],
            "ground_contact_source": "bbox_inset",
            "ground_contact_sigma_px": [1.0, 2.0],
            "world_point_m": [world_x, 3.0],
            "world_covariance_m2": [[0.04, 0.0], [0.0, 0.09]],
            "lane_id": "1",
            "auxiliary_velocity_mps": None,
            "auxiliary_velocity_covariance_m2ps2": None,
            "auxiliary_velocity_confidence": None,
        }
    )


def _read_rows(output_dir: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in (output_dir / "metric_observations.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]


def _write_rows_and_reseal(
    output_dir: Path,
    rows: list[dict[str, object]],
) -> str:
    rows_bytes = b"".join(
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
    (output_dir / "metric_observations.jsonl").write_bytes(rows_bytes)
    return _rewrite_manifest(
        output_dir,
        rows_sha256=hashlib.sha256(rows_bytes).hexdigest(),
        rows_hash=canonical_hash(rows),
    )


def _rewrite_manifest(output_dir: Path, **changes: object) -> str:
    manifest_path = output_dir / "metric_cache_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(changes)
    manifest.pop("metric_cache_hash", None)
    cache_hash = canonical_hash(manifest)
    manifest["metric_cache_hash"] = cache_hash
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return cache_hash


def _remove_manifest_field(output_dir: Path, field_name: str) -> str:
    manifest_path = output_dir / "metric_cache_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop(field_name, None)
    manifest.pop("metric_cache_hash", None)
    cache_hash = canonical_hash(manifest)
    manifest["metric_cache_hash"] = cache_hash
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return cache_hash
