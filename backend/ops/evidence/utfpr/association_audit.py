from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from infrastructure.cv import video_processor as _video_processor

from ops.evidence import core as _core
from ops.evidence import publish as _publish
from ops.evidence import replay as _replay
from ops.evidence.prepare_utfpr import build_association_audit_rows

__all__ = ("render_set01_association_audit",)

_FPS_OVERRIDE = 30.15
_FRAME_SOURCE_FACTORY = _video_processor.OpenCVVideoFrameSource
_SAMPLE_FIELDS = (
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
_BUNDLE_PATHS = {
    "truth_events_path": "truth_events.csv",
    "association_path": "associations.csv",
    "observation_cache_path": "observation_cache",
    "audit_sample_path": "audit/association_sample.csv",
}
_MANUAL_REVIEW_FIELDS = (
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
)


@dataclass(frozen=True)
class _Sample:
    audit_rank: int
    selection_hash: str
    dataset_id: str
    clip: str
    camera_id: str
    measurement_id: str
    frame_index: int
    frame_start: int
    frame_end: int
    class_name: str
    lane_id: str | None
    gt_speed_kmh: float
    anchor_bbox_xyxy: tuple[float, float, float, float]
    association_status: AssociationStatus
    tracker_id: int | None
    spatial_compatible: bool | None
    temporal_overlap_frames: int | None
    exclusion_reason: str | None

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.dataset_id, self.clip, self.camera_id, self.measurement_id)


def render_set01_association_audit(
    *,
    bundle_dir: Path,
    video_path: Path,
    output_dir: Path,
) -> str:
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"output path already exists: {output_dir}")
    bundle_manifest_path = bundle_dir / "bundle_manifest.json"
    bundle_manifest_sha256 = _sha256_file(bundle_manifest_path)
    bundle_manifest = _load_json_object(bundle_manifest_path, "bundle manifest")
    _validate_bundle_manifest(bundle_manifest, video_path=video_path)
    truth_path = bundle_dir / _BUNDLE_PATHS["truth_events_path"]
    association_path = bundle_dir / _BUNDLE_PATHS["association_path"]
    cache_dir = bundle_dir / _BUNDLE_PATHS["observation_cache_path"]
    sample_path = bundle_dir / _BUNDLE_PATHS["audit_sample_path"]

    video_sha256_before = _sha256_file(video_path)
    truth_sha256 = _sha256_file(truth_path)
    sample_sha256 = _sha256_file(sample_path)
    _require_hash(
        "video SHA256",
        actual=video_sha256_before,
        expected=bundle_manifest.get("video_hash"),
    )
    _require_hash(
        "truth events SHA256",
        actual=truth_sha256,
        expected=bundle_manifest.get("truth_events_sha256"),
    )
    _require_hash(
        "audit sample SHA256",
        actual=sample_sha256,
        expected=bundle_manifest.get("audit_sample_sha256"),
    )

    association_manifest = _core.load_ground_truth_association_manifest(association_path)
    association_hash = _core.association_artifact_hash(association_path)
    truths = _core.load_truth_events_csv(truth_path)
    associations = _core.load_ground_truth_associations_csv(association_path)
    _require_hash(
        "association artifact hash",
        actual=association_hash,
        expected=bundle_manifest.get("association_artifact_hash"),
    )
    observations, cache_hash = _core.load_observation_cache(cache_dir)
    _require_hash(
        "observation cache hash",
        actual=cache_hash,
        expected=bundle_manifest.get("observation_cache_hash"),
    )
    if association_manifest["observation_cache_hash"] != cache_hash:
        raise ValueError(
            "association manifest observation_cache_hash does not match observation cache"
        )
    cache_manifest = _load_json_object(cache_dir / "cache_manifest.json", "cache manifest")
    _validate_cache_manifest(cache_manifest, bundle_manifest=bundle_manifest)
    association_by_key = _replay.validate_interval_association_coverage(truths, associations)
    _validate_truth_context(truths, bundle_manifest=bundle_manifest)
    for field in ("dataset_id", "clip", "camera_id"):
        association_value = association_manifest[field]
        if (
            association_value != bundle_manifest.get(field)
            or association_value != getattr(truths[0], field)
        ):
            raise ValueError(
                f"association manifest {field} does not match bundle/truth context"
            )
    truth_by_key = {
        (truth.dataset_id, truth.clip, truth.camera_id, truth.measurement_id): truth
        for truth in truths
    }
    samples = _load_samples(sample_path)
    _validate_samples(
        samples,
        bundle_manifest=bundle_manifest,
        truth_by_key=truth_by_key,
        association_by_key=association_by_key,
        canonical_rows=build_association_audit_rows(truths, associations),
    )
    max_target = max(sample.frame_index for sample in samples)
    samples_by_frame: dict[int, list[_Sample]] = defaultdict(list)
    for sample in samples:
        samples_by_frame[sample.frame_index].append(sample)
    observations_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for observation in observations:
        observations_by_frame[int(observation["frame_index"])].append(observation)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    part_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.",
            suffix=".part",
            dir=output_dir.parent,
        )
    )
    published = False
    try:
        images_dir = part_dir / "images"
        images_dir.mkdir()
        image_entries = _render_images(
            video_path=video_path,
            images_dir=images_dir,
            max_target=max_target,
            samples_by_frame=samples_by_frame,
            observations_by_frame=observations_by_frame,
            truth_by_key=truth_by_key,
            association_by_key=association_by_key,
        )
        video_sha256_after = _sha256_file(video_path)
        if video_sha256_after != video_sha256_before:
            raise ValueError("video SHA256 changed during sequential decode")
        _recheck_source_inputs(
            bundle_manifest_path=bundle_manifest_path,
            bundle_manifest_sha256=bundle_manifest_sha256,
            truth_path=truth_path,
            truth_sha256=truth_sha256,
            association_path=association_path,
            association_hash=association_hash,
            cache_dir=cache_dir,
            cache_hash=cache_hash,
            sample_path=sample_path,
            sample_sha256=sample_sha256,
        )
        status_counts = Counter(association_by_key[sample.key].status.value for sample in samples)
        audit_manifest = {
            "schema_version": 1,
            "dataset_id": "utfpr",
            "set_id": "Set01",
            "bundle_manifest_path": "bundle_manifest.json",
            "bundle_manifest_sha256": bundle_manifest_sha256,
            "video_path": video_path.name,
            "video_sha256_before": video_sha256_before,
            "video_sha256_after": video_sha256_after,
            "truth_path": _BUNDLE_PATHS["truth_events_path"],
            "truth_sha256": truth_sha256,
            "truth_hash": bundle_manifest["truth_hash"],
            "sample_path": _BUNDLE_PATHS["audit_sample_path"],
            "sample_sha256": sample_sha256,
            "association_path": _BUNDLE_PATHS["association_path"],
            "association_artifact_hash": association_hash,
            "observation_cache_path": _BUNDLE_PATHS["observation_cache_path"],
            "observation_cache_hash": cache_hash,
            "decode": {
                "mode": "1-based sequential",
                "fps_override": _FPS_OVERRIDE,
                "max_target_frame": max_target,
            },
            "opencv_version": cv2.__version__,
            "status_counts": {
                status.value: status_counts.get(status.value, 0) for status in AssociationStatus
            },
            "images": sorted(image_entries, key=lambda entry: int(str(entry["audit_rank"]))),
        }
        manifest_path = part_dir / "audit_manifest.json"
        _write_json(manifest_path, audit_manifest)
        manifest_hash = _sha256_file(manifest_path)
        _write_manual_review(
            part_dir / "manual_review.csv",
            manifest_hash=manifest_hash,
            image_entries=image_entries,
        )
        try:
            _publish.rename_directory_noreplace(part_dir, output_dir)
        except FileExistsError as exc:
            raise ValueError(f"output path already exists: {output_dir}") from exc
        published = True
        return manifest_hash
    finally:
        if not published:
            shutil.rmtree(part_dir, ignore_errors=True)


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    payload: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _load_samples(path: Path) -> list[_Sample]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != _SAMPLE_FIELDS:
            raise ValueError("audit sample CSV header is invalid")
        rows = list(reader)
    return [
        _Sample(
            audit_rank=int(_required_text(row, "audit_rank")),
            selection_hash=_required_text(row, "selection_hash"),
            dataset_id=_required_text(row, "dataset_id"),
            clip=_required_text(row, "clip"),
            camera_id=_required_text(row, "camera_id"),
            measurement_id=_required_text(row, "measurement_id"),
            frame_index=int(_required_text(row, "frame_index")),
            frame_start=int(_required_text(row, "frame_start")),
            frame_end=int(_required_text(row, "frame_end")),
            class_name=_required_text(row, "class_name"),
            lane_id=_optional_text(row.get("lane_id")),
            gt_speed_kmh=float(_required_text(row, "gt_speed_kmh")),
            anchor_bbox_xyxy=_bbox(
                json.loads(_required_text(row, "anchor_bbox_xyxy")),
                "audit sample anchor bbox",
            ),
            association_status=AssociationStatus(_required_text(row, "association_status")),
            tracker_id=_optional_int(row.get("tracker_id")),
            spatial_compatible=_optional_bool(row.get("spatial_compatible")),
            temporal_overlap_frames=_optional_int(row.get("temporal_overlap_frames")),
            exclusion_reason=_optional_text(row.get("exclusion_reason")),
        )
        for row in rows
    ]


def _validate_bundle_manifest(
    manifest: Mapping[str, object],
    *,
    video_path: Path,
) -> None:
    expected_values: tuple[tuple[str, object], ...] = (
        ("schema_version", 1),
        ("dataset_id", "utfpr"),
        ("set_id", "Set01"),
        ("pilot_only", True),
        ("metric_speed_admitted", False),
        ("calibration_source", "utfpr_pixel_proxy"),
    )
    for field, expected in expected_values:
        value = manifest.get(field)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"bundle manifest {field} must be {expected!r}")
    for field, expected in _BUNDLE_PATHS.items():
        if manifest.get(field) != expected:
            raise ValueError(f"bundle manifest {field} must be {expected}")
    if manifest.get("clip") != video_path.name:
        raise ValueError("bundle manifest clip must match the video filename")


def _require_hash(label: str, *, actual: str, expected: object) -> None:
    if not isinstance(expected, str) or actual != expected:
        raise ValueError(f"{label} does not match bundle manifest")


def _validate_cache_manifest(
    cache_manifest: Mapping[str, object],
    *,
    bundle_manifest: Mapping[str, object],
) -> None:
    for field in (
        "dataset_id",
        "set_id",
        "clip",
        "camera_id",
        "pilot_only",
        "metric_speed_admitted",
        "calibration_source",
        "video_hash",
        "truth_hash",
    ):
        if cache_manifest.get(field) != bundle_manifest.get(field):
            raise ValueError(f"cache manifest {field} does not match bundle manifest")


def _validate_truth_context(
    truths: Sequence[SpeedGroundTruthEvent],
    *,
    bundle_manifest: Mapping[str, object],
) -> None:
    if not truths:
        raise ValueError("truth events must not be empty")
    expected = (
        "utfpr",
        str(bundle_manifest["clip"]),
        str(bundle_manifest["camera_id"]),
        "Set01",
    )
    for truth in truths:
        actual = (truth.dataset_id, truth.clip, truth.camera_id, truth.eligible_group)
        if actual != expected:
            raise ValueError(f"truth context drift for {truth.measurement_id}")


def _validate_samples(
    samples: Sequence[_Sample],
    *,
    bundle_manifest: Mapping[str, object],
    truth_by_key: Mapping[tuple[str, str, str, str], SpeedGroundTruthEvent],
    association_by_key: Mapping[tuple[str, str, str, str], GroundTruthAssociation],
    canonical_rows: Sequence[Mapping[str, object]],
) -> None:
    if (
        len(samples) != 30
        or bundle_manifest.get("audit_sample_count") != 30
        or bundle_manifest.get("audit_sample_target") != 30
    ):
        raise ValueError("fixed audit sample must contain exactly 30 rows")
    if [sample.audit_rank for sample in samples] != list(range(1, 31)):
        raise ValueError("audit sample must have ranks 1 through 30 in order")
    if len({sample.selection_hash for sample in samples}) != 30:
        raise ValueError("audit sample selection_hash must be unique")
    if len({sample.key for sample in samples}) != 30:
        raise ValueError("audit sample identity must be unique")
    if len(canonical_rows) != len(samples):
        raise ValueError("audit sample must match the canonical seed-0 selection")
    for sample, expected in zip(samples, canonical_rows, strict=True):
        expected_key = (
            expected["dataset_id"],
            expected["clip"],
            expected["camera_id"],
            expected["measurement_id"],
        )
        if (
            sample.audit_rank != expected["audit_rank"]
            or sample.selection_hash != expected["selection_hash"]
            or sample.key != expected_key
        ):
            raise ValueError("audit sample must match the canonical seed-0 selection")
    status_counts = Counter(sample.association_status for sample in samples)
    if status_counts != Counter({AssociationStatus.ASSOCIATED: 22, AssociationStatus.UNMATCHED: 8}):
        raise ValueError("audit sample must contain 22 associated, 8 unmatched, and 0 ambiguous")

    for sample in samples:
        truth = truth_by_key.get(sample.key)
        association = association_by_key.get(sample.key)
        if truth is None or association is None:
            raise ValueError(f"audit sample identity is absent: {sample.measurement_id}")
        sample_truth = (
            sample.frame_index,
            sample.frame_start,
            sample.frame_end,
            sample.class_name,
            sample.lane_id,
            sample.gt_speed_kmh,
            sample.anchor_bbox_xyxy,
        )
        truth_identity = (
            truth.frame_index,
            truth.frame_start,
            truth.frame_end,
            truth.class_name,
            truth.lane_id,
            truth.gt_speed_kmh,
            truth.anchor_bbox_xyxy,
        )
        if sample_truth != truth_identity:
            raise ValueError(f"audit sample truth mismatch: {sample.measurement_id}")
        sample_association = (
            sample.association_status,
            sample.tracker_id,
            sample.spatial_compatible,
            sample.temporal_overlap_frames,
            sample.exclusion_reason,
        )
        association_identity = (
            association.status,
            association.tracker_id,
            association.spatial_compatible,
            association.temporal_overlap_frames,
            association.exclusion_reason,
        )
        if sample_association != association_identity:
            raise ValueError(f"audit sample association mismatch: {sample.measurement_id}")


def _recheck_source_inputs(
    *,
    bundle_manifest_path: Path,
    bundle_manifest_sha256: str,
    truth_path: Path,
    truth_sha256: str,
    association_path: Path,
    association_hash: str,
    cache_dir: Path,
    cache_hash: str,
    sample_path: Path,
    sample_sha256: str,
) -> None:
    file_checks = (
        (bundle_manifest_path, bundle_manifest_sha256, "bundle manifest"),
        (truth_path, truth_sha256, "truth events"),
        (sample_path, sample_sha256, "audit sample"),
    )
    for path, expected, label in file_checks:
        if _sha256_file(path) != expected:
            raise ValueError(f"{label} changed during rendering")
    if _core.association_artifact_hash(association_path) != association_hash:
        raise ValueError("association artifact changed during rendering")
    _, actual_cache_hash = _core.load_observation_cache(cache_dir)
    if actual_cache_hash != cache_hash:
        raise ValueError("observation cache changed during rendering")


def _required_text(row: Mapping[str, str | None], field: str) -> str:
    value = row.get(field)
    if value is None or not value.strip():
        raise ValueError(f"audit sample {field} must not be empty")
    return value


def _optional_text(value: str | None) -> str | None:
    return value.strip() if value is not None and value.strip() else None


def _optional_int(value: str | None) -> int | None:
    text = _optional_text(value)
    return int(text) if text is not None else None


def _optional_bool(value: str | None) -> bool | None:
    text = _optional_text(value)
    if text is None:
        return None
    if text == "True":
        return True
    if text == "False":
        return False
    raise ValueError("audit sample boolean must be True, False, or empty")


def _render_images(
    *,
    video_path: Path,
    images_dir: Path,
    max_target: int,
    samples_by_frame: Mapping[int, list[_Sample]],
    observations_by_frame: Mapping[int, list[dict[str, Any]]],
    truth_by_key: Mapping[tuple[str, str, str, str], SpeedGroundTruthEvent],
    association_by_key: Mapping[tuple[str, str, str, str], GroundTruthAssociation],
) -> list[dict[str, object]]:
    image_entries: list[dict[str, object]] = []
    rendered_frames: set[int] = set()
    source = _FRAME_SOURCE_FACTORY(
        str(video_path),
        max_frames=max_target,
        fps_override=_FPS_OVERRIDE,
    )
    for decoded_index, video_frame in enumerate(source.frames(), start=1):
        if decoded_index not in samples_by_frame:
            continue
        frame = np.asarray(video_frame.image).copy()
        for sample in samples_by_frame[decoded_index]:
            truth = truth_by_key[sample.key]
            association = association_by_key[sample.key]
            image = frame.copy()
            _draw_audit_overlay(
                image,
                sample=sample,
                truth=truth,
                association=association,
                observations=observations_by_frame.get(decoded_index, []),
            )
            relative_path = Path("images") / (
                f"{sample.audit_rank:02d}_frame_{sample.frame_index:06d}.png"
            )
            destination = images_dir.parent / relative_path
            ok, encoded = cv2.imencode(
                ".png",
                image,
                [cv2.IMWRITE_PNG_COMPRESSION, 9],
            )
            if not ok:
                raise ValueError(f"failed to encode audit image for rank {sample.audit_rank}")
            destination.write_bytes(encoded.tobytes())
            image_entries.append(
                {
                    "audit_rank": sample.audit_rank,
                    "selection_hash": sample.selection_hash,
                    "dataset_id": sample.dataset_id,
                    "clip": sample.clip,
                    "camera_id": sample.camera_id,
                    "measurement_id": sample.measurement_id,
                    "frame_index": sample.frame_index,
                    "generated_status": association.status.value,
                    "generated_tracker_id": association.tracker_id,
                    "image_path": relative_path.as_posix(),
                    "image_sha256": _sha256_file(destination),
                }
            )
        rendered_frames.add(decoded_index)
    missing = sorted(set(samples_by_frame) - rendered_frames)
    if missing:
        raise ValueError(f"video ended before target frames: {missing}")
    return image_entries


def _draw_audit_overlay(
    image: np.ndarray,
    *,
    sample: _Sample,
    truth: SpeedGroundTruthEvent,
    association: GroundTruthAssociation,
    observations: Sequence[Mapping[str, Any]],
) -> None:
    for observation in observations:
        bbox = _bbox(observation["bbox"], "observation bbox")
        _draw_box(
            image,
            bbox,
            color=(160, 160, 160),
            thickness=1,
            label=f"T{int(observation['tracker_id'])} {observation['class_name']}",
        )
    if truth.anchor_bbox_xyxy is None:
        raise ValueError(f"truth anchor is missing for {truth.measurement_id}")
    _draw_box(
        image,
        truth.anchor_bbox_xyxy,
        color=(255, 0, 255),
        thickness=3,
        label="truth anchor",
    )
    if association.status is AssociationStatus.ASSOCIATED:
        selected = next(
            (
                observation
                for observation in observations
                if int(observation["tracker_id"]) == association.tracker_id
            ),
            None,
        )
        if selected is None:
            raise ValueError(
                f"associated tracker {association.tracker_id} is missing at "
                f"anchor frame {sample.frame_index}"
            )
        _draw_box(
            image,
            _bbox(selected["bbox"], "selected bbox"),
            color=(0, 255, 0),
            thickness=4,
            label=f"selected T{association.tracker_id}",
        )
    image[:52, :] = 0
    tracker_text = association.tracker_id if association.tracker_id is not None else "-"
    first_line = (
        f"rank {sample.audit_rank} | {sample.measurement_id} | frame {sample.frame_index} | "
        f"{association.status.value} | tracker {tracker_text}"
    )
    if association.status is AssociationStatus.ASSOCIATED:
        second_line = (
            f"annotation window {truth.frame_start}-{truth.frame_end} | "
            f"overlap {association.temporal_overlap_frames}"
        )
    else:
        second_line = (
            f"annotation window {truth.frame_start}-{truth.frame_end} | "
            f"reason {association.exclusion_reason}"
        )
    cv2.putText(image, first_line, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(image, second_line, (8, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def _bbox(value: object, label: str) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{label} must contain four coordinates")
    coordinates = tuple(float(coordinate) for coordinate in value)
    x1, y1, x2, y2 = coordinates
    if not all(math.isfinite(coordinate) for coordinate in coordinates) or x2 <= x1 or y2 <= y1:
        raise ValueError(f"{label} must contain a finite positive-area box")
    return x1, y1, x2, y2


def _draw_box(
    image: np.ndarray,
    bbox: tuple[float, float, float, float],
    *,
    color: tuple[int, int, int],
    thickness: int,
    label: str,
) -> None:
    x1, y1, x2, y2 = (int(round(value)) for value in bbox)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        image,
        label,
        (x1, max(12, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        max(1, thickness // 2),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_manual_review(
    path: Path,
    *,
    manifest_hash: str,
    image_entries: Sequence[Mapping[str, object]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=_MANUAL_REVIEW_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        for entry in sorted(
            image_entries,
            key=lambda item: int(str(item["audit_rank"])),
        ):
            writer.writerow(
                {
                    "audit_manifest_sha256": manifest_hash,
                    "audit_rank": entry["audit_rank"],
                    "selection_hash": entry["selection_hash"],
                    "measurement_id": entry["measurement_id"],
                    "image_path": entry["image_path"],
                    "image_sha256": entry["image_sha256"],
                    "generated_status": entry["generated_status"],
                    "generated_tracker_id": (
                        ""
                        if entry["generated_tracker_id"] is None
                        else entry["generated_tracker_id"]
                    ),
                    "human_verdict": "",
                    "corrected_tracker_id": "",
                    "reviewer": "",
                    "reviewed_at_utc": "",
                    "notes": "",
                }
            )


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render the fixed UTFPR Set01 association audit")
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        render_set01_association_audit(
            bundle_dir=args.bundle_dir,
            video_path=args.video,
            output_dir=args.output_dir,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
