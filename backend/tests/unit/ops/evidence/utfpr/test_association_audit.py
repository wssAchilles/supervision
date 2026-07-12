from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from infrastructure.cv.video_processor import OpenCVVideoFrameSource, VideoFrame
from ops.evidence.core import (
    association_artifact_hash,
    ground_truth_association_completion_path,
    ground_truth_association_manifest_path,
    write_ground_truth_associations_csv,
    write_observation_cache,
    write_truth_events_csv,
)
from ops.evidence.prepare_utfpr import build_association_audit_rows
from ops.evidence.utfpr import association_audit

SAMPLE_FIELDS = (
    "audit_rank",
    "selection_hash",
    "dataset_id",
    "clip",
    "camera_id",
    "measurement_id",
    "frame_index",
    "frame_start",
    "frame_end",
    "class_name",
    "lane_id",
    "gt_speed_kmh",
    "anchor_bbox_xyxy",
    "association_status",
    "tracker_id",
    "spatial_compatible",
    "temporal_overlap_frames",
    "exclusion_reason",
)
REAL_VIDEO_FIXTURE = (
    Path(__file__).parents[4]
    / "fixtures"
    / "benchmarks"
    / "utfpr"
    / "opencv_two_frame.avi"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reseal_association_manifest(
    bundle_dir: Path,
    *,
    field: str,
    value: str,
) -> None:
    association_path = bundle_dir / "associations.csv"
    manifest_path = ground_truth_association_manifest_path(association_path)
    completion_path = ground_truth_association_completion_path(association_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field] = value
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["association_manifest_sha256"] = _sha256(manifest_path)
    completion_path.write_text(
        json.dumps(completion, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    bundle_manifest_path = bundle_dir / "bundle_manifest.json"
    bundle_manifest = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
    bundle_manifest["association_artifact_hash"] = association_artifact_hash(
        association_path
    )
    bundle_manifest_path.write_text(
        json.dumps(bundle_manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _assert_manifest_rejected_before_decode(
    *,
    bundle_dir: Path,
    video_path: Path,
    output_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    message: str,
) -> None:
    decode_attempted = False

    def tracking_frame_source(
        path: str,
        *,
        max_frames: int,
        fps_override: float,
    ) -> OpenCVVideoFrameSource:
        nonlocal decode_attempted
        decode_attempted = True
        return OpenCVVideoFrameSource(
            path,
            max_frames=max_frames,
            fps_override=fps_override,
        )

    monkeypatch.setattr(
        association_audit,
        "_FRAME_SOURCE_FACTORY",
        tracking_frame_source,
    )
    with pytest.raises(ValueError, match=message):
        association_audit.render_set01_association_audit(
            bundle_dir=bundle_dir,
            video_path=video_path,
            output_dir=output_dir,
        )
    assert decode_attempted is False
    assert not output_dir.exists()


def _observation(*, frame_index: int, tracker_id: int) -> dict[str, object]:
    x1 = float(4 + tracker_id * 8)
    return {
        "frame_index": frame_index,
        "timestamp_s": frame_index / 30.15,
        "tracker_id": tracker_id,
        "class_id": 2,
        "class_name": "car",
        "bbox": [x1, 60.0, x1 + 18.0, 82.0],
        "detection_confidence": 0.9,
        "ground_contact_point": [x1 + 9.0, 82.0],
        "world_point": [x1 + 9.0, 82.0],
        "calibration_quality": 0.0,
    }


def _write_bundle(
    tmp_path: Path,
    *,
    target_frame: int = 2,
    missing_tracker_id: int | None = None,
    video_fixture: Path | None = None,
) -> tuple[Path, Path]:
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    video_path = tmp_path / (
        f"Set01_video01{video_fixture.suffix}"
        if video_fixture is not None
        else "Set01_video01.h264"
    )
    if video_fixture is None:
        video_path.write_bytes(b"fixed-video-input")
    else:
        shutil.copyfile(video_fixture, video_path)
    video_hash = _sha256(video_path)

    truths = [
        SpeedGroundTruthEvent(
            dataset_id="utfpr",
            clip=video_path.name,
            camera_id="utfpr_set01",
            measurement_id=f"measurement-{rank:02d}",
            measurement_line="utfpr_annotation_window",
            gt_speed_kmh=40.0 + rank,
            source="utfpr_inductive_loop",
            frame_index=target_frame,
            lane_id=str((rank % 3) + 1),
            class_name="vehicle",
            frame_start=target_frame,
            frame_end=target_frame + 40,
            anchor_bbox_xyxy=(20.0, 90.0, 60.0, 115.0),
            eligible_group="Set01",
        )
        for rank in range(1, 31)
    ]
    truth_path = bundle_dir / "truth_events.csv"
    write_truth_events_csv(truth_path, truths)
    truth_sha256 = _sha256(truth_path)

    observations = [
        _observation(frame_index=target_frame, tracker_id=tracker_id)
        for tracker_id in range(1, 23)
        if tracker_id != missing_tracker_id
    ]
    cache_hash = write_observation_cache(
        bundle_dir / "observation_cache",
        observations,
        {
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "clip": video_path.name,
            "camera_id": "utfpr_set01",
            "pilot_only": True,
            "metric_speed_admitted": False,
            "calibration_source": "utfpr_pixel_proxy",
            "video_hash": video_hash,
            "truth_hash": truth_sha256,
            "frame_range": [1, target_frame],
            "command": "test fixture",
        },
    )

    associations = [
        GroundTruthAssociation(
            dataset_id=truth.dataset_id,
            clip=truth.clip,
            camera_id=truth.camera_id,
            measurement_id=truth.measurement_id,
            status=(AssociationStatus.ASSOCIATED if rank <= 22 else AssociationStatus.UNMATCHED),
            tracker_id=rank if rank <= 22 else None,
            spatial_compatible=True if rank <= 22 else False,
            temporal_overlap_frames=20 if rank <= 22 else None,
            exclusion_reason=None if rank <= 22 else "anchor_coverage_below_threshold",
        )
        for rank, truth in enumerate(truths, start=1)
    ]
    association_path = bundle_dir / "associations.csv"
    write_ground_truth_associations_csv(
        association_path,
        associations,
        observation_cache_hash=cache_hash,
    )

    sample_path = bundle_dir / "audit" / "association_sample.csv"
    sample_path.parent.mkdir()
    with sample_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(build_association_audit_rows(truths, associations))

    bundle_manifest = {
        "schema_version": 1,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "clip": video_path.name,
        "camera_id": "utfpr_set01",
        "pilot_only": True,
        "metric_speed_admitted": False,
        "calibration_source": "utfpr_pixel_proxy",
        "truth_events_path": "truth_events.csv",
        "truth_events_sha256": truth_sha256,
        "truth_hash": truth_sha256,
        "association_path": "associations.csv",
        "association_artifact_hash": association_artifact_hash(association_path),
        "observation_cache_path": "observation_cache",
        "observation_cache_hash": cache_hash,
        "audit_sample_path": "audit/association_sample.csv",
        "audit_sample_count": 30,
        "audit_sample_target": 30,
        "audit_sample_sha256": _sha256(sample_path),
        "video_hash": video_hash,
    }
    (bundle_dir / "bundle_manifest.json").write_text(
        json.dumps(bundle_manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return bundle_dir, video_path


def test_real_opencv_source_decodes_preencoded_fixture_on_macos(tmp_path: Path) -> None:
    assert REAL_VIDEO_FIXTURE.is_file()
    assert association_audit._FRAME_SOURCE_FACTORY is OpenCVVideoFrameSource
    bundle_dir, video_path = _write_bundle(
        tmp_path,
        video_fixture=REAL_VIDEO_FIXTURE,
    )

    manifest_hash = association_audit.render_set01_association_audit(
        bundle_dir=bundle_dir,
        video_path=video_path,
        output_dir=tmp_path / "output",
    )

    output_dir = tmp_path / "output"
    image = cv2.imread(str(output_dir / "images/01_frame_000002.png"))
    manifest = json.loads((output_dir / "audit_manifest.json").read_text(encoding="utf-8"))
    assert manifest_hash == _sha256(output_dir / "audit_manifest.json")
    assert manifest["decode"] == {
        "mode": "1-based sequential",
        "fps_override": 30.15,
        "max_target_frame": 2,
    }
    assert image is not None
    decoded_patch = image[-8:, -8:].mean(axis=(0, 1))
    assert decoded_patch == pytest.approx([17.0, 33.0, 65.0], abs=5.0)


def test_target_frame_two_uses_second_sequentially_decoded_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, video_path = _write_bundle(tmp_path)
    seen: dict[str, object] = {}

    class FakeFrameSource:
        def __init__(
            self,
            path: str,
            *,
            max_frames: int,
            fps_override: float,
        ) -> None:
            seen.update(
                path=path,
                max_frames=max_frames,
                fps_override=fps_override,
            )

        def frames(self) -> list[VideoFrame]:
            return [
                VideoFrame(
                    np.full((160, 240, 3), (1, 2, 3), dtype=np.uint8),
                    frame_index=1,
                    timestamp_sec=1 / 30.15,
                ),
                VideoFrame(
                    np.full((160, 240, 3), (17, 33, 65), dtype=np.uint8),
                    frame_index=2,
                    timestamp_sec=2 / 30.15,
                ),
            ]

    monkeypatch.setattr(association_audit, "_FRAME_SOURCE_FACTORY", FakeFrameSource)

    manifest_hash = association_audit.render_set01_association_audit(
        bundle_dir=bundle_dir,
        video_path=video_path,
        output_dir=tmp_path / "output",
    )

    image = cv2.imread(str(tmp_path / "output/images/01_frame_000002.png"))
    assert seen == {
        "path": str(video_path),
        "max_frames": 2,
        "fps_override": 30.15,
    }
    assert manifest_hash == _sha256(tmp_path / "output/audit_manifest.json")
    assert image is not None
    assert image[-1, -1].tolist() == [17, 33, 65]


def test_identical_inputs_produce_identical_audit_and_blank_manual_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, video_path = _write_bundle(tmp_path)

    class FakeFrameSource:
        def __init__(
            self,
            path: str,
            *,
            max_frames: int,
            fps_override: float,
        ) -> None:
            assert path == str(video_path)
            assert max_frames == 2
            assert fps_override == 30.15

        def frames(self) -> list[VideoFrame]:
            return [
                VideoFrame(
                    np.full((160, 240, 3), (1, 2, 3), dtype=np.uint8),
                    frame_index=1,
                    timestamp_sec=1 / 30.15,
                ),
                VideoFrame(
                    np.full((160, 240, 3), (17, 33, 65), dtype=np.uint8),
                    frame_index=2,
                    timestamp_sec=2 / 30.15,
                ),
            ]

    monkeypatch.setattr(association_audit, "_FRAME_SOURCE_FACTORY", FakeFrameSource)
    first_output = tmp_path / "first-output"
    second_output = tmp_path / "second-output"

    first_hash = association_audit.render_set01_association_audit(
        bundle_dir=bundle_dir,
        video_path=video_path,
        output_dir=first_output,
    )
    second_hash = association_audit.render_set01_association_audit(
        bundle_dir=bundle_dir,
        video_path=video_path,
        output_dir=second_output,
    )

    expected_images = [f"images/{rank:02d}_frame_000002.png" for rank in range(1, 31)]
    first_files = sorted(
        path.relative_to(first_output).as_posix()
        for path in first_output.rglob("*")
        if path.is_file()
    )
    second_files = sorted(
        path.relative_to(second_output).as_posix()
        for path in second_output.rglob("*")
        if path.is_file()
    )
    assert (
        first_files
        == second_files
        == [
            "audit_manifest.json",
            *expected_images,
            "manual_review.csv",
        ]
    )
    assert first_hash == second_hash
    assert [_sha256(first_output / path) for path in expected_images] == [
        _sha256(second_output / path) for path in expected_images
    ]

    with (first_output / "manual_review.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        review_rows = list(reader)
    assert reader.fieldnames == [
        "audit_manifest_sha256",
        "audit_rank",
        "selection_hash",
        "measurement_id",
        "image_path",
        "image_sha256",
        "generated_status",
        "generated_tracker_id",
        "human_verdict",
        "corrected_tracker_id",
        "reviewer",
        "reviewed_at_utc",
        "notes",
    ]
    assert len(review_rows) == 30
    assert all(row["audit_manifest_sha256"] == first_hash for row in review_rows)
    assert all(
        row[field] == ""
        for row in review_rows
        for field in (
            "human_verdict",
            "corrected_tracker_id",
            "reviewer",
            "reviewed_at_utc",
            "notes",
        )
    )


@pytest.mark.parametrize(
    ("drift", "message"),
    [
        ("dataset_id", "dataset_id"),
        ("set_id", "set_id"),
        ("pilot_only", "pilot_only"),
        ("metric_speed_admitted", "metric_speed_admitted"),
        ("calibration_source", "calibration_source"),
        ("sample_hash", "audit sample SHA256"),
        ("video_hash", "video SHA256"),
    ],
)
def test_manifest_and_hash_drift_fail_before_video_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
    message: str,
) -> None:
    bundle_dir, video_path = _write_bundle(tmp_path)
    manifest_path = bundle_dir / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    replacements: dict[str, object] = {
        "dataset_id": "other",
        "set_id": "OtherSet",
        "pilot_only": False,
        "metric_speed_admitted": True,
        "calibration_source": "other",
    }
    if drift in replacements:
        manifest[drift] = replacements[drift]
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
    elif drift == "sample_hash":
        sample_path = bundle_dir / "audit/association_sample.csv"
        sample_path.write_bytes(sample_path.read_bytes() + b"\n")
    else:
        video_path.write_bytes(video_path.read_bytes() + b"drift")

    decode_attempted = False

    def unexpected_frame_source(*args: object, **kwargs: object) -> object:
        nonlocal decode_attempted
        decode_attempted = True
        raise AssertionError("video decode must not start")

    monkeypatch.setattr(
        association_audit,
        "_FRAME_SOURCE_FACTORY",
        unexpected_frame_source,
    )

    with pytest.raises(ValueError, match=message):
        association_audit.render_set01_association_audit(
            bundle_dir=bundle_dir,
            video_path=video_path,
            output_dir=tmp_path / "output",
        )

    assert decode_attempted is False
    assert not list(tmp_path.glob(".*.part"))


def test_association_cache_binding_mismatch_fails_before_video_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, video_path = _write_bundle(tmp_path, video_fixture=REAL_VIDEO_FIXTURE)
    _reseal_association_manifest(
        bundle_dir,
        field="observation_cache_hash",
        value=hashlib.sha256(b"different-valid-cache").hexdigest(),
    )
    _assert_manifest_rejected_before_decode(
        bundle_dir=bundle_dir,
        video_path=video_path,
        output_dir=tmp_path / "output",
        monkeypatch=monkeypatch,
        message="association manifest observation_cache_hash does not match observation cache",
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dataset_id", "other-dataset"),
        ("clip", "other-clip.avi"),
        ("camera_id", "other-camera"),
    ],
)
def test_association_context_mismatch_fails_before_video_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
) -> None:
    bundle_dir, video_path = _write_bundle(tmp_path, video_fixture=REAL_VIDEO_FIXTURE)
    _reseal_association_manifest(bundle_dir, field=field, value=value)
    _assert_manifest_rejected_before_decode(
        bundle_dir=bundle_dir,
        video_path=video_path,
        output_dir=tmp_path / "output",
        monkeypatch=monkeypatch,
        message=rf"association manifest {field} does not match bundle/truth context",
    )


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("missing_frame", "video ended before target frames"),
        ("missing_tracker", "associated tracker 1 is missing at anchor frame 2"),
    ],
)
def test_decode_integrity_failure_cleans_temporary_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    message: str,
) -> None:
    bundle_dir, video_path = _write_bundle(
        tmp_path,
        missing_tracker_id=1 if failure == "missing_tracker" else None,
    )

    class FakeFrameSource:
        def __init__(
            self,
            path: str,
            *,
            max_frames: int,
            fps_override: float,
        ) -> None:
            assert path == str(video_path)
            assert max_frames == 2
            assert fps_override == 30.15

        def frames(self) -> list[VideoFrame]:
            frames = [
                VideoFrame(
                    np.full((160, 240, 3), (1, 2, 3), dtype=np.uint8),
                    frame_index=1,
                    timestamp_sec=1 / 30.15,
                )
            ]
            if failure != "missing_frame":
                frames.append(
                    VideoFrame(
                        np.full((160, 240, 3), (17, 33, 65), dtype=np.uint8),
                        frame_index=2,
                        timestamp_sec=2 / 30.15,
                    )
                )
            return frames

    monkeypatch.setattr(association_audit, "_FRAME_SOURCE_FACTORY", FakeFrameSource)
    output_dir = tmp_path / "output"

    with pytest.raises(ValueError, match=message):
        association_audit.render_set01_association_audit(
            bundle_dir=bundle_dir,
            video_path=video_path,
            output_dir=output_dir,
        )

    assert not output_dir.exists()
    assert not list(tmp_path.glob(".*.part"))


@pytest.mark.parametrize("output_kind", ["directory", "file", "symlink"])
def test_existing_output_is_rejected_without_damage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output_kind: str,
) -> None:
    bundle_dir, video_path = _write_bundle(tmp_path)
    output_dir = tmp_path / "output"
    target_dir = tmp_path / "symlink-target"
    if output_kind == "directory":
        output_dir.mkdir()
    elif output_kind == "file":
        output_dir.write_bytes(b"sentinel")
    else:
        target_dir.mkdir()
        output_dir.symlink_to(target_dir, target_is_directory=True)
    original_inode = output_dir.lstat().st_ino
    original_link = output_dir.readlink() if output_dir.is_symlink() else None

    decode_attempted = False

    def unexpected_frame_source(*args: object, **kwargs: object) -> object:
        nonlocal decode_attempted
        decode_attempted = True
        raise AssertionError("existing output must be rejected before decode")

    monkeypatch.setattr(
        association_audit,
        "_FRAME_SOURCE_FACTORY",
        unexpected_frame_source,
    )

    with pytest.raises(ValueError, match="output path already exists"):
        association_audit.render_set01_association_audit(
            bundle_dir=bundle_dir,
            video_path=video_path,
            output_dir=output_dir,
        )

    assert decode_attempted is False
    assert output_dir.lstat().st_ino == original_inode
    if output_kind == "directory":
        assert output_dir.is_dir()
        assert not list(output_dir.iterdir())
    elif output_kind == "file":
        assert output_dir.read_bytes() == b"sentinel"
    else:
        assert output_dir.is_symlink()
        assert output_dir.readlink() == original_link
        assert target_dir.is_dir()
        assert not list(target_dir.iterdir())
    assert not list(tmp_path.glob(".*.part"))


@pytest.mark.parametrize(
    ("drift", "message"),
    [
        ("count", "exactly 30"),
        ("rank", "ranks 1 through 30"),
        ("selection_hash", "selection_hash must be unique"),
        ("canonical", "canonical seed-0 selection"),
        ("ambiguous", "22 associated, 8 unmatched, and 0 ambiguous"),
    ],
)
def test_fixed_sample_shape_drift_fails_before_video_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drift: str,
    message: str,
) -> None:
    bundle_dir, video_path = _write_bundle(tmp_path)
    sample_path = bundle_dir / "audit/association_sample.csv"
    with sample_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if drift == "count":
        rows.pop()
    elif drift == "rank":
        rows[1]["audit_rank"] = "1"
    elif drift == "selection_hash":
        rows[1]["selection_hash"] = rows[0]["selection_hash"]
    elif drift == "canonical":
        rows[0]["selection_hash"] = "f" * 64
    else:
        rows[0]["association_status"] = "ambiguous"
        rows[0]["tracker_id"] = ""
        rows[0]["spatial_compatible"] = "False"
        rows[0]["temporal_overlap_frames"] = ""
        rows[0]["exclusion_reason"] = "ambiguous_candidates"
    with sample_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    manifest_path = bundle_dir / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["audit_sample_sha256"] = _sha256(sample_path)
    if drift == "count":
        manifest["audit_sample_count"] = len(rows)
        manifest["audit_sample_target"] = len(rows)
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    decode_attempted = False

    def unexpected_frame_source(*args: object, **kwargs: object) -> object:
        nonlocal decode_attempted
        decode_attempted = True
        raise AssertionError("video decode must not start")

    monkeypatch.setattr(
        association_audit,
        "_FRAME_SOURCE_FACTORY",
        unexpected_frame_source,
    )

    with pytest.raises(ValueError, match=message):
        association_audit.render_set01_association_audit(
            bundle_dir=bundle_dir,
            video_path=video_path,
            output_dir=tmp_path / "output",
        )

    assert decode_attempted is False
    assert not list(tmp_path.glob(".*.part"))


def test_duplicate_sample_identity_fails_before_video_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, video_path = _write_bundle(tmp_path)
    sample_path = bundle_dir / "audit/association_sample.csv"
    with sample_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    duplicate = dict(rows[0])
    duplicate["audit_rank"] = rows[1]["audit_rank"]
    duplicate["selection_hash"] = hashlib.sha256(b"unique-duplicate").hexdigest()
    rows[1] = duplicate
    with sample_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest_path = bundle_dir / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["audit_sample_sha256"] = _sha256(sample_path)
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        association_audit,
        "_FRAME_SOURCE_FACTORY",
        lambda *_args, **_kwargs: pytest.fail("video decode must not start"),
    )

    with pytest.raises(ValueError, match="identity must be unique"):
        association_audit.render_set01_association_audit(
            bundle_dir=bundle_dir,
            video_path=video_path,
            output_dir=tmp_path / "output",
        )


def test_source_drift_during_render_fails_and_cleans_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, video_path = _write_bundle(tmp_path)
    sample_path = bundle_dir / "audit/association_sample.csv"

    def mutate_sample(**_kwargs: object) -> list[dict[str, object]]:
        sample_path.write_bytes(sample_path.read_bytes() + b"\n")
        return []

    monkeypatch.setattr(association_audit, "_render_images", mutate_sample)

    with pytest.raises(ValueError, match="audit sample changed during rendering"):
        association_audit.render_set01_association_audit(
            bundle_dir=bundle_dir,
            video_path=video_path,
            output_dir=tmp_path / "output",
        )

    assert not (tmp_path / "output").exists()
    assert not list(tmp_path.glob(".*.part"))


def test_successful_publish_does_not_clean_reused_temporary_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, video_path = _write_bundle(tmp_path)

    class FakeFrameSource:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def frames(self) -> list[VideoFrame]:
            return [
                VideoFrame(
                    np.full((160, 240, 3), (1, 2, 3), dtype=np.uint8),
                    frame_index=1,
                    timestamp_sec=1 / 30.15,
                ),
                VideoFrame(
                    np.full((160, 240, 3), (17, 33, 65), dtype=np.uint8),
                    frame_index=2,
                    timestamp_sec=2 / 30.15,
                ),
            ]

    reused: dict[str, Path] = {}

    def publish_then_reuse(source: Path, destination: Path) -> None:
        source.rename(destination)
        source.mkdir()
        (source / "later-owner.txt").write_text("preserve", encoding="utf-8")
        reused["path"] = source

    monkeypatch.setattr(association_audit, "_FRAME_SOURCE_FACTORY", FakeFrameSource)
    monkeypatch.setattr(
        association_audit._publish,
        "rename_directory_noreplace",
        publish_then_reuse,
    )

    association_audit.render_set01_association_audit(
        bundle_dir=bundle_dir,
        video_path=video_path,
        output_dir=tmp_path / "output",
    )

    assert (reused["path"] / "later-owner.txt").read_text(encoding="utf-8") == "preserve"
