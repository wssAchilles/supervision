from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from domain.detection.models import Detection, Detections
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from domain.zones.models import ZoneConfig
from infrastructure.cv.supervision_adapter import SupervisionRuntimeAdapter
from infrastructure.cv.video_processor import SupervisionVideoProcessor, VideoFrame
from ops.evidence import core as evidence_core
from ops.evidence import prepare_utfpr
from ops.evidence.core import (
    association_artifact_hash,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_observation_cache,
    load_truth_events_csv,
    sha256_file,
    write_observation_cache,
)


class FakeEvidenceProcessor:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []
        self.reset_flags: list[bool] = []
        self._observations: list[dict[str, object]] = []

    def process_frames(
        self,
        frames: Iterable[VideoFrame],
        *,
        reset_evidence_geometry_state: bool = True,
    ) -> dict[str, object]:
        batch = list(frames)
        self.batch_sizes.append(len(batch))
        self.reset_flags.append(reset_evidence_geometry_state)
        self._observations = [
            {
                "frame_index": frame.frame_index,
                "timestamp_s": frame.timestamp_sec,
                "tracker_id": 1,
                "class_id": 2,
                "class_name": "car",
                "bbox": [10.0, 10.0, 30.0, 40.0],
                "detection_confidence": 0.9,
                "ground_contact_point": [20.0, 40.0],
                "world_point": [20.0, 40.0],
                "calibration_quality": 0.0,
            }
            for frame in batch
        ]
        return {}

    def evidence_observations(self) -> list[dict[str, object]]:
        return list(self._observations)


class DeterministicDetector:
    def detect(self, _frame: object, frame_index: int, timestamp_sec: float) -> Detections:
        x1 = 10.0 + frame_index * 2.0
        return Detections(
            items=[Detection([x1, 10.0, x1 + 20.0, 40.0], 0.9, 2, "car")],
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
        )


def _real_observation_processor() -> SupervisionVideoProcessor:
    calibration, context = prepare_utfpr.build_utfpr_pixel_proxy(100, 100)
    return SupervisionVideoProcessor(
        detector=DeterministicDetector(),
        adapter=SupervisionRuntimeAdapter(frame_rate=30.15),
        calibration=calibration,
        zone=ZoneConfig("tracking_only", [0.0, 0.0], [100.0, 0.0]),
        fps=30.15,
        frame_width=100,
        frame_height=100,
        calibration_context=context,
        trajectory_reconstruction_enabled=False,
    )


def _observation_frames() -> list[VideoFrame]:
    return [
        VideoFrame(
            image=np.zeros((100, 100, 3), dtype=np.uint8),
            frame_index=index,
            timestamp_sec=index / 30.15,
        )
        for index in range(1, 7)
    ]


def _drive_asset(*, size_bytes: int, drive_md5: str) -> prepare_utfpr.DriveAsset:
    return prepare_utfpr.DriveAsset(
        asset_id="fixture",
        file_id="fixture-file",
        remote_name="fixture.bin",
        local_path="utfpr/Set01/fixture.bin",
        size_bytes=size_bytes,
        drive_md5=drive_md5,
        sha256=None,
        role="fixture",
        split="dev",
        max_uncompressed_bytes=None,
    )


def test_collect_evidence_observations_processes_frames_in_bounded_batches() -> None:
    processor = FakeEvidenceProcessor()
    frames = [
        VideoFrame(image=object(), frame_index=index, timestamp_sec=index / 30.15)
        for index in range(1, 6)
    ]

    observations = prepare_utfpr.collect_evidence_observations(
        processor,
        frames,
        chunk_size=2,
    )

    assert processor.batch_sizes == [2, 2, 1]
    assert processor.reset_flags == [True, False, False]
    assert [row["frame_index"] for row in observations] == [1, 2, 3, 4, 5]


def test_association_audit_sample_is_deterministic_and_capped_at_30() -> None:
    truths = [
        SpeedGroundTruthEvent(
            dataset_id="utfpr",
            clip="Set01_video01.h264",
            camera_id="utfpr_set01",
            measurement_id=f"measurement-{index:02d}",
            measurement_line="utfpr_annotation_window",
            frame_index=index,
            frame_start=index,
            frame_end=index + 5,
            anchor_bbox_xyxy=(1.0, 2.0, 3.0, 4.0),
            class_name="vehicle",
            gt_speed_kmh=30.0 + index,
            source="utfpr_inductive_loop",
            eligible_group="Set01",
        )
        for index in range(40)
    ]
    associations = [
        GroundTruthAssociation(
            dataset_id=truth.dataset_id,
            clip=truth.clip,
            camera_id=truth.camera_id,
            measurement_id=truth.measurement_id,
            status=AssociationStatus.ASSOCIATED,
            tracker_id=index + 1,
            spatial_compatible=True,
            temporal_overlap_frames=6,
        )
        for index, truth in enumerate(truths)
    ]

    first = prepare_utfpr.build_association_audit_rows(truths, associations)
    second = prepare_utfpr.build_association_audit_rows(
        reversed(truths),
        reversed(associations),
    )

    assert first == second
    assert len(first) == 30
    assert [row["audit_rank"] for row in first] == list(range(1, 31))
    assert len({row["measurement_id"] for row in first}) == 30


def test_real_processor_observations_are_identical_across_chunk_sizes() -> None:
    one_frame_chunks = prepare_utfpr.collect_evidence_observations(
        _real_observation_processor(),
        _observation_frames(),
        chunk_size=1,
    )
    three_frame_chunks = prepare_utfpr.collect_evidence_observations(
        _real_observation_processor(),
        _observation_frames(),
        chunk_size=3,
    )

    assert one_frame_chunks == three_frame_chunks


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_collect_evidence_observations_rejects_nonpositive_chunk_size(
    chunk_size: int,
) -> None:
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        prepare_utfpr.collect_evidence_observations(
            FakeEvidenceProcessor(),
            [],
            chunk_size=chunk_size,
        )


def test_build_utfpr_pixel_proxy_is_explicitly_nonmetric_and_pilot_only() -> None:
    calibration, context = prepare_utfpr.build_utfpr_pixel_proxy(1920, 1080)

    assert np.allclose(calibration.homography_matrix, np.eye(3))
    assert context["calibration_source"] == "utfpr_pixel_proxy"
    assert context["calibration_trusted"] is False
    assert context["pilot_only"] is True
    assert context["metric_units"] == "pixel_proxy_not_meters"


@pytest.mark.parametrize(
    ("frame_width", "frame_height"),
    [(0, 1080), (1920, 0), (-1, 1080)],
)
def test_build_utfpr_pixel_proxy_rejects_nonpositive_frame_dimensions(
    frame_width: int,
    frame_height: int,
) -> None:
    with pytest.raises(ValueError, match="frame dimensions must be positive"):
        prepare_utfpr.build_utfpr_pixel_proxy(frame_width, frame_height)


def test_inspect_video_frame_dimensions_uses_the_decoded_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cv2

    class FakeCapture:
        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            return True, np.zeros((1080, 1920, 3), dtype=np.uint8)

        def release(self) -> None:
            return None

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: FakeCapture())

    assert prepare_utfpr.inspect_video_frame_dimensions(Path("set01.h264")) == (
        1920,
        1080,
    )


def test_build_utfpr_pilot_processor_disables_metric_speed_and_uses_locked_fps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prepare_utfpr, "_mps_is_available", lambda: True)
    monkeypatch.setattr(
        prepare_utfpr,
        "inspect_video_frame_dimensions",
        lambda _: (1920, 1080),
    )

    processor = prepare_utfpr.build_utfpr_pilot_processor(
        Path("set01.h264"),
        model_path=Path("yolo11n.pt"),
        device="mps",
        fps_override=30.15,
        confidence_threshold=0.25,
    )

    assert processor.fps == 30.15
    assert processor.metric_speed_admitted is False
    assert processor.trajectory_reconstruction_enabled is False
    assert processor.zone.name == "tracking_only_boundary_not_measurement"
    assert processor.detector.model_path == "yolo11n.pt"
    assert processor.adapter.diagnostics_dict()["tracker_config"] == {
        "track_activation_threshold": 0.25,
        "lost_track_buffer": 30,
        "minimum_matching_threshold": 0.8,
        "frame_rate": 30.15,
    }


def test_build_utfpr_pilot_processor_rejects_unavailable_mps_before_video_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(prepare_utfpr, "_mps_is_available", lambda: False, raising=False)

    def fail_if_called(_: Path) -> tuple[int, int]:
        raise AssertionError("video inspection must not run without MPS")

    monkeypatch.setattr(prepare_utfpr, "inspect_video_frame_dimensions", fail_if_called)

    with pytest.raises(RuntimeError, match="requires available Apple MPS"):
        prepare_utfpr.build_utfpr_pilot_processor(
            Path("set01.h264"),
            model_path=Path("yolo11n.pt"),
            device="mps",
            fps_override=30.15,
            confidence_threshold=0.25,
        )


@pytest.mark.parametrize(
    ("device", "fps_override", "message"),
    [
        ("cpu", 30.15, "device must be mps"),
        ("mps", 25.0, "fps_override must be 30.15"),
    ],
)
def test_build_utfpr_pilot_processor_rejects_runtime_drift(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    fps_override: float,
    message: str,
) -> None:
    monkeypatch.setattr(
        prepare_utfpr,
        "inspect_video_frame_dimensions",
        lambda _: (1920, 1080),
    )

    with pytest.raises(ValueError, match=message):
        prepare_utfpr.build_utfpr_pilot_processor(
            Path("set01.h264"),
            model_path=Path("yolo11n.pt"),
            device=device,
            fps_override=fps_override,
            confidence_threshold=0.25,
        )


def test_load_utfpr_pilot_config_resolves_versioned_drive_assets() -> None:
    config = prepare_utfpr.load_utfpr_pilot_config(
        Path("data/tests/utfpr_evidence.yaml"),
        set_id="Set01",
    )

    assert config.set_id == "Set01"
    assert config.split == "dev"
    assert config.camera_id == "utfpr_set01"
    assert config.fps_override == 30.15
    assert config.device == "mps"
    assert config.chunk_size == 300
    assert config.reusable_cache_config_sha256 == (
        "a01e84994e422b71858637973dd0bb6675c940809ccfb6fca7d948fe95d4df43"
    )
    assert config.video_asset.local_path == "utfpr/Set01/Set01_video01.h264"
    assert config.video_asset.role == "main_benchmark_video"
    assert config.truth_asset.local_path == "utfpr/Set01/Set01_video01.xml"
    assert config.truth_asset.role == "official_loop_annotation"
    assert config.min_anchor_coverage == 0.90
    assert config.ambiguity_coverage_margin == 0.05
    assert config.pilot_only is True


def test_load_utfpr_pilot_config_allows_no_reusable_cache_hash(
    tmp_path: Path,
) -> None:
    source_dir = Path("data/tests")
    config_text = (source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8")
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(
        config_text.replace(
            "  reusable_cache_config_sha256: "
            "a01e84994e422b71858637973dd0bb6675c940809ccfb6fca7d948fe95d4df43\n",
            "",
            1,
        ),
        encoding="utf-8",
    )
    (tmp_path / "utfpr_public_assets.yaml").write_bytes(
        (source_dir / "utfpr_public_assets.yaml").read_bytes()
    )

    config = prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")

    assert config.reusable_cache_config_sha256 is None


@pytest.mark.parametrize("schema_version", [True, 1.0])
def test_load_utfpr_pilot_config_requires_integer_schema_version(
    tmp_path: Path,
    schema_version: object,
) -> None:
    source_dir = Path("data/tests")
    payload = yaml.safe_load((source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8"))
    payload["schema_version"] = schema_version
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    (tmp_path / "thesis_datasets.yaml").write_bytes(
        (source_dir / "thesis_datasets.yaml").read_bytes()
    )

    with pytest.raises(ValueError, match="schema_version 1"):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


@pytest.mark.parametrize(
    "fps_override",
    [
        "30.15",
        True,
        [30.15],
        {"value": 30.15},
        None,
        10**1000,
        float("nan"),
        float("inf"),
    ],
    ids=["string", "bool", "list", "mapping", "null", "huge_int", "nan", "inf"],
)
def test_load_utfpr_pilot_config_rejects_non_numeric_or_non_finite_fps(
    tmp_path: Path,
    fps_override: object,
) -> None:
    source_dir = Path("data/tests")
    payload = yaml.safe_load((source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8"))
    payload["protocol"]["fps_override"] = fps_override
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    (tmp_path / "thesis_datasets.yaml").write_bytes(
        (source_dir / "thesis_datasets.yaml").read_bytes()
    )

    with pytest.raises(ValueError, match="fps_override must be 30.15"):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


def test_load_utfpr_pilot_config_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    source_dir = Path("data/tests")
    config_text = (source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8")
    config_text = config_text.replace(
        "  fps_override: 30.15",
        "  fps_override: 25.0\n  fps_override: 30.15",
        1,
    )
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(config_text, encoding="utf-8")
    (tmp_path / "thesis_datasets.yaml").write_bytes(
        (source_dir / "thesis_datasets.yaml").read_bytes()
    )

    with pytest.raises(ValueError, match="duplicate YAML key: fps_override"):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("truth_speed_definition", "radar_frame_window_average"),
        ("annotation_window_role", "sensor_measurement_window"),
        ("annotation_window_endpoint_policy", "exclusive"),
        ("measurement_geometry", "radar_frame_window_no_line"),
    ],
)
def test_load_utfpr_pilot_config_rejects_protocol_semantic_drift(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    source_dir = Path("data/tests")
    payload = yaml.safe_load((source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8"))
    payload["protocol"][field] = value
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    (tmp_path / "thesis_datasets.yaml").write_bytes(
        (source_dir / "thesis_datasets.yaml").read_bytes()
    )

    with pytest.raises(ValueError, match="protocol semantics"):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


def test_load_utfpr_pilot_config_rejects_legacy_radar_truth_role(
    tmp_path: Path,
) -> None:
    source_dir = Path("data/tests")
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_bytes((source_dir / "utfpr_evidence.yaml").read_bytes())
    manifest = yaml.safe_load((source_dir / "utfpr_public_assets.yaml").read_text(encoding="utf-8"))
    manifest["datasets"]["utfpr"]["assets"]["Set01_video01.xml"]["role"] = (
        "official_radar_annotation"
    )
    (tmp_path / "utfpr_public_assets.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="official_loop_annotation"):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


@pytest.mark.parametrize(
    ("source", "replacement", "message"),
    [
        (
            "    allowed_class_ids: [2, 3, 5, 7]",
            "    allowed_class_ids: [0, 2, 3, 5, 7]",
            "vehicle class IDs",
        ),
        ("    type: ByteTrack", "    type: OtherTracker", "tracker type"),
    ],
)
def test_load_utfpr_pilot_config_rejects_runtime_contract_drift(
    tmp_path: Path,
    source: str,
    replacement: str,
    message: str,
) -> None:
    source_dir = Path("data/tests")
    config_text = (source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8")
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(config_text.replace(source, replacement, 1), encoding="utf-8")
    (tmp_path / "thesis_datasets.yaml").write_bytes(
        (source_dir / "thesis_datasets.yaml").read_bytes()
    )

    with pytest.raises(ValueError, match=message):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


def test_load_utfpr_pilot_config_rejects_noncanonical_fps(tmp_path: Path) -> None:
    source_dir = Path("data/tests")
    config_text = (source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8")
    config_text = config_text.replace("  fps_override: 30.15", "  fps_override: 25.0", 1)
    config_text = config_text.replace("    frame_rate: 30.15", "    frame_rate: 25.0", 1)
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(config_text, encoding="utf-8")
    (tmp_path / "thesis_datasets.yaml").write_bytes(
        (source_dir / "thesis_datasets.yaml").read_bytes()
    )

    with pytest.raises(ValueError, match="fps_override must be 30.15"):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


def test_load_utfpr_pilot_config_rejects_non_mps_device(tmp_path: Path) -> None:
    source_dir = Path("data/tests")
    config_text = (source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8")
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(
        config_text.replace("    device: mps", "    device: cpu", 1),
        encoding="utf-8",
    )
    (tmp_path / "thesis_datasets.yaml").write_bytes(
        (source_dir / "thesis_datasets.yaml").read_bytes()
    )

    with pytest.raises(ValueError, match="device must be mps"):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


def test_load_utfpr_pilot_config_requires_adjacent_canonical_manifest(
    tmp_path: Path,
) -> None:
    source_dir = Path("data/tests")
    config_text = (source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8")
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(
        config_text.replace(
            "asset_manifest: thesis_datasets.yaml",
            "asset_manifest: assets.yaml",
            1,
        ),
        encoding="utf-8",
    )
    (tmp_path / "assets.yaml").write_bytes((source_dir / "thesis_datasets.yaml").read_bytes())

    with pytest.raises(ValueError, match="adjacent thesis_datasets.yaml"):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


@pytest.mark.parametrize(
    ("source", "replacement", "message"),
    [
        (
            "local_path: utfpr/Set01/Set01_video01.h264",
            "local_path: utfpr/Set01/other.h264",
            "video path",
        ),
        (
            "local_path: utfpr/Set01/Set01_video01.xml",
            "local_path: utfpr/Set01/other.xml",
            "truth path",
        ),
    ],
)
def test_load_utfpr_pilot_config_rejects_manifest_path_drift(
    tmp_path: Path,
    source: str,
    replacement: str,
    message: str,
) -> None:
    source_dir = Path("data/tests")
    (tmp_path / "utfpr_evidence.yaml").write_bytes(
        (source_dir / "utfpr_evidence.yaml").read_bytes()
    )
    manifest_text = (source_dir / "utfpr_public_assets.yaml").read_text(encoding="utf-8")
    (tmp_path / "utfpr_public_assets.yaml").write_text(
        manifest_text.replace(source, replacement, 1),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        prepare_utfpr.load_utfpr_pilot_config(
            tmp_path / "utfpr_evidence.yaml",
            set_id="Set01",
        )


@pytest.mark.parametrize(
    ("source", "replacement", "message"),
    [
        ("    split: dev", "    split: validation", "Set01 split"),
        (
            "    video_asset: Set01_video01.h264",
            "    video_asset: Set02_video01.h264",
            "Set01 video asset",
        ),
        (
            "    truth_asset: Set01_video01.xml",
            "    truth_asset: Set02_video01.xml",
            "Set01 truth asset",
        ),
        ("    camera_id: utfpr_set01", "    camera_id: other_camera", "Set01 camera ID"),
    ],
)
def test_load_utfpr_pilot_config_rejects_set01_binding_drift(
    tmp_path: Path,
    source: str,
    replacement: str,
    message: str,
) -> None:
    source_dir = Path("data/tests")
    config_text = (source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8")
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(config_text.replace(source, replacement, 1), encoding="utf-8")
    (tmp_path / "thesis_datasets.yaml").write_bytes(
        (source_dir / "thesis_datasets.yaml").read_bytes()
    )

    with pytest.raises(ValueError, match=message):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


def test_load_utfpr_pilot_config_rejects_anchor_coverage_drift(tmp_path: Path) -> None:
    source_dir = Path("data/tests")
    config_text = (source_dir / "utfpr_evidence.yaml").read_text(encoding="utf-8")
    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text(
        config_text.replace("  min_anchor_coverage: 0.90", "  min_anchor_coverage: 0.80", 1),
        encoding="utf-8",
    )
    (tmp_path / "thesis_datasets.yaml").write_bytes(
        (source_dir / "thesis_datasets.yaml").read_bytes()
    )

    with pytest.raises(ValueError, match="min_anchor_coverage must be 0.90"):
        prepare_utfpr.load_utfpr_pilot_config(config_path, set_id="Set01")


def test_local_asset_verification_binds_size_md5_and_sha256(tmp_path: Path) -> None:
    content = b"verified-asset"
    path = tmp_path / "fixture.bin"
    path.write_bytes(content)
    asset = _drive_asset(
        size_bytes=len(content),
        drive_md5=hashlib.md5(content).hexdigest(),
    )

    digest = prepare_utfpr._verify_and_hash_local_asset(path, asset)

    assert digest == hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize(
    ("size_delta", "drive_md5", "message"),
    [
        (1, hashlib.md5(b"verified-asset").hexdigest(), "size differs"),
        (0, "0" * 32, "MD5 differs"),
    ],
)
def test_local_asset_verification_rejects_manifest_drift(
    tmp_path: Path,
    size_delta: int,
    drive_md5: str,
    message: str,
) -> None:
    content = b"verified-asset"
    path = tmp_path / "fixture.bin"
    path.write_bytes(content)
    asset = _drive_asset(
        size_bytes=len(content) + size_delta,
        drive_md5=drive_md5,
    )

    with pytest.raises(ValueError, match=message):
        prepare_utfpr._verify_and_hash_local_asset(path, asset)


def test_cli_prepares_single_frame_set01_pilot_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_source = Path("data/tests/utfpr_evidence.yaml").read_bytes()
    config_path = config_dir / "utfpr_evidence.yaml"
    config_path.write_bytes(config_source)
    (config_dir / "utfpr_public_assets.yaml").write_bytes(
        Path("data/tests/utfpr_public_assets.yaml").read_bytes()
    )
    expected_config_hash = hashlib.sha256(config_source).hexdigest()
    data_root = tmp_path / "data"
    video_path = data_root / "utfpr/Set01/Set01_video01.h264"
    truth_path = data_root / "utfpr/Set01/Set01_video01.xml"
    model_path = tmp_path / "yolo11n.pt"
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"set01-video")
    truth_path.write_bytes(b"set01-truth")
    model_path.write_bytes(b"model")
    processor = FakeEvidenceProcessor()

    class FakeFrameSource:
        def __init__(
            self,
            _video_path: str,
            max_frames: int | None = None,
            frame_stride: int = 1,
            fps_override: float | None = None,
        ) -> None:
            self.max_frames = max_frames

        def frames(self) -> Iterable[VideoFrame]:
            config_path.write_bytes(config_path.read_bytes() + b"\n")
            frames = _observation_frames()
            return iter(frames if self.max_frames is None else frames[: self.max_frames])

    monkeypatch.setattr(
        prepare_utfpr,
        "build_utfpr_pilot_processor",
        lambda *args, **kwargs: processor,
    )
    monkeypatch.setattr(
        prepare_utfpr,
        "OpenCVVideoFrameSource",
        FakeFrameSource,
        raising=False,
    )
    verified_assets: list[Path] = []

    def fake_verify(path: Path, _asset: prepare_utfpr.DriveAsset) -> str:
        verified_assets.append(path)
        return prepare_utfpr.sha256_file(path)

    monkeypatch.setattr(prepare_utfpr, "_verify_and_hash_local_asset", fake_verify)
    output_dir = tmp_path / "cache"

    exit_code = prepare_utfpr.main(
        [
            "--config",
            str(config_path),
            "--data-root",
            str(data_root),
            "--model",
            str(model_path),
            "--output-dir",
            str(output_dir),
            "--set-id",
            "Set01",
            "--max-frames",
            "1",
        ]
    )

    observations, cache_hash = load_observation_cache(output_dir)
    manifest = json.loads((output_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    assert exit_code == 0
    assert capsys.readouterr().out.strip() == cache_hash
    assert len(observations) == 1
    assert processor.batch_sizes == [1]
    assert manifest["frame_range"] == [1, 1]
    assert manifest["dataset_id"] == "utfpr"
    assert manifest["set_id"] == "Set01"
    assert manifest["clip"] == "Set01_video01.h264"
    assert manifest["camera_id"] == "utfpr_set01"
    assert manifest["split"] == "dev"
    assert manifest["detector_config"]["device"] == "mps"
    assert manifest["tracker_config"] == {"type": "ByteTrack", "frame_rate": 30.15}
    assert manifest["pilot_only"] is True
    assert manifest["calibration_source"] == "utfpr_pixel_proxy"
    assert manifest["calibration_mode"] == "utfpr_pixel_proxy"
    assert manifest["metric_speed_admitted"] is False
    assert manifest["metric_units"] == "pixel_proxy_not_meters"
    assert manifest["truth_hash"]
    assert manifest["calibration_config_hash"] == expected_config_hash
    assert verified_assets == [video_path, truth_path, video_path, truth_path]
    assert not list(tmp_path.glob(".cache.*.part"))


def test_prepare_observation_cache_allows_locked_test_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_path = config_dir / "utfpr_evidence.yaml"
    config_path.write_bytes(Path("data/tests/utfpr_evidence.yaml").read_bytes())
    (config_dir / "utfpr_public_assets.yaml").write_bytes(
        Path("data/tests/utfpr_public_assets.yaml").read_bytes()
    )
    (config_dir / "thesis_datasets.yaml").write_bytes(
        Path("data/tests/thesis_datasets.yaml").read_bytes()
    )
    data_root = tmp_path / "data"
    video_path = data_root / "utfpr/Set02/Set02_video01.h264"
    truth_path = data_root / "utfpr/Set02/Set02_video01.xml"
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"set02-video")
    truth_path.write_bytes(b"set02-truth")
    model_path = tmp_path / "yolo11n.pt"
    model_path.write_bytes(b"model")
    processor = FakeEvidenceProcessor()

    class FakeFrameSource:
        def __init__(
            self,
            _video_path: str,
            max_frames: int | None = None,
            frame_stride: int = 1,
            fps_override: float | None = None,
        ) -> None:
            self.max_frames = max_frames

        def frames(self) -> Iterable[VideoFrame]:
            return iter(_observation_frames()[: self.max_frames])

    monkeypatch.setattr(
        prepare_utfpr,
        "build_utfpr_pilot_processor",
        lambda *args, **kwargs: processor,
    )
    monkeypatch.setattr(prepare_utfpr, "OpenCVVideoFrameSource", FakeFrameSource)
    monkeypatch.setattr(
        prepare_utfpr,
        "_verify_and_hash_local_asset",
        lambda path, _asset: prepare_utfpr.sha256_file(path),
    )

    output_dir = tmp_path / "cache"
    prepare_utfpr.prepare_observation_cache(
        config_path,
        data_root=data_root,
        model_path=model_path,
        output_dir=output_dir,
        set_id="Set02",
        max_frames=1,
        pilot_only=False,
    )

    manifest = json.loads((output_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    assert manifest["set_id"] == "Set02"
    assert manifest["split"] == "test"
    assert manifest["camera_id"] == "utfpr_set02"
    assert manifest["clip"] == "Set02_video01.h264"
    assert manifest["pilot_only"] is False
    assert manifest["metric_speed_admitted"] is False


def test_cli_prepares_set01_truth_association_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_path = config_dir / "utfpr_evidence.yaml"
    config_path.write_bytes(Path("data/tests/utfpr_evidence.yaml").read_bytes())
    asset_manifest_path = config_dir / "utfpr_public_assets.yaml"
    asset_manifest_path.write_bytes(Path("data/tests/utfpr_public_assets.yaml").read_bytes())
    expected_video_hash = hashlib.sha256(b"set01-video").hexdigest()
    asset_manifest = yaml.safe_load(asset_manifest_path.read_text(encoding="utf-8"))
    asset_manifest["datasets"]["utfpr"]["assets"]["Set01_video01.h264"]["sha256"] = (
        expected_video_hash
    )
    asset_manifest_path.write_text(
        yaml.safe_dump(asset_manifest, sort_keys=False),
        encoding="utf-8",
    )
    data_root = tmp_path / "data"
    video_path = data_root / "utfpr/Set01/Set01_video01.h264"
    truth_path = data_root / "utfpr/Set01/Set01_video01.xml"
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"set01-video")
    truth_path.write_bytes(
        Path("backend/tests/fixtures/benchmarks/utfpr/set01_minimal.xml").read_bytes()
    )
    model_path = tmp_path / "yolo11n.pt"
    model_path.write_bytes(b"model")

    def fake_prepare_cache(
        _config_path: Path,
        *,
        data_root: Path,
        model_path: Path,
        output_dir: Path,
        set_id: str = "Set01",
        max_frames: int | None = None,
    ) -> str:
        del max_frames
        assert set_id == "Set01"
        observations = [
            {
                "frame_index": 40,
                "timestamp_s": 40 / 30.15,
                "tracker_id": 1,
                "class_id": 3,
                "class_name": "motorcycle",
                "bbox": [590.0, 690.0, 650.0, 770.0],
                "detection_confidence": 0.9,
                "ground_contact_point": [620.0, 770.0],
                "world_point": [620.0, 770.0],
                "calibration_quality": 0.0,
            },
            {
                "frame_index": 71,
                "timestamp_s": 71 / 30.15,
                "tracker_id": 2,
                "class_id": 2,
                "class_name": "car",
                "bbox": [1600.0, 900.0, 1760.0, 1000.0],
                "detection_confidence": 0.9,
                "ground_contact_point": [1680.0, 1000.0],
                "world_point": [1680.0, 1000.0],
                "calibration_quality": 0.0,
            },
        ]
        return write_observation_cache(
            output_dir,
            observations,
            {
                "dataset_id": "utfpr",
                "clip": "Set01_video01.h264",
                "set_id": set_id,
                "split": "dev",
                "camera_id": "utfpr_set01",
                "model_hash": sha256_file(model_path),
                "video_hash": sha256_file(data_root / "utfpr/Set01/Set01_video01.h264"),
                "truth_hash": sha256_file(data_root / "utfpr/Set01/Set01_video01.xml"),
                "calibration_config_hash": sha256_file(_config_path),
                "detector_config": {
                    "model_name": model_path.name,
                    "device": "mps",
                    "confidence_threshold": 0.25,
                    "allowed_class_ids": [2, 3, 5, 7],
                },
                "tracker_config": {"type": "ByteTrack", "frame_rate": 30.15},
                "pilot_only": True,
                "calibration_source": "utfpr_pixel_proxy",
                "calibration_mode": "utfpr_pixel_proxy",
                "metric_speed_admitted": False,
                "metric_units": "pixel_proxy_not_meters",
            },
        )

    monkeypatch.setattr(prepare_utfpr, "prepare_observation_cache", fake_prepare_cache)
    output_dir = tmp_path / "bundle"
    original_sha256_file = prepare_utfpr.sha256_file

    def reject_post_publish_manifest_read(path: Path) -> str:
        if path == output_dir / "bundle_manifest.json":
            raise AssertionError("published bundle must not be reread to compute its hash")
        return original_sha256_file(path)

    monkeypatch.setattr(prepare_utfpr, "sha256_file", reject_post_publish_manifest_read)

    exit_code = prepare_utfpr.main(
        [
            "--config",
            str(config_path),
            "--data-root",
            str(data_root),
            "--model",
            str(model_path),
            "--bundle-output-dir",
            str(output_dir),
            "--set-id",
            "Set01",
        ]
    )

    manifest_path = output_dir / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    truths = load_truth_events_csv(output_dir / "truth_events.csv")
    associations = load_ground_truth_associations_csv(output_dir / "associations.csv")
    association_manifest = load_ground_truth_association_manifest(output_dir / "associations.csv")
    with (output_dir / "audit" / "association_sample.csv").open(
        newline="",
        encoding="utf-8",
    ) as handle:
        audit_rows = list(csv.DictReader(handle))
    _, cache_hash = load_observation_cache(output_dir / "observation_cache")
    assert exit_code == 0
    assert capsys.readouterr().out.strip() == sha256_file(manifest_path)
    assert len(truths) == 2
    assert sorted(item.tracker_id for item in associations) == [1, 2]
    assert association_manifest["observation_cache_hash"] == cache_hash
    assert manifest["configuration_hash"] == sha256_file(config_path)
    assert manifest["eligible_truth_count"] == 2
    assert manifest["association_status_counts"] == {"associated": 2}
    assert manifest["association_artifact_hash"] == association_artifact_hash(
        output_dir / "associations.csv"
    )
    assert manifest["audit_sample_count"] == 2
    assert manifest["audit_sample_target"] == 30
    assert manifest["audit_sample_seed"] == 0
    assert len(audit_rows) == 2
    assert manifest["audit_sample_sha256"] == sha256_file(
        output_dir / "audit" / "association_sample.csv"
    )
    assert manifest["observation_cache_hash"] == cache_hash
    assert manifest["pilot_only"] is True
    assert manifest["metric_speed_admitted"] is False
    assert manifest["metric_units"] == "pixel_proxy_not_meters"
    assert not list(tmp_path.glob(".bundle.*.part"))


def test_cli_rebuilds_set01_bundle_from_frozen_observation_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config_path = config_dir / "utfpr_evidence.yaml"
    config_path.write_bytes(Path("data/tests/utfpr_evidence.yaml").read_bytes())
    asset_manifest_path = config_dir / "utfpr_public_assets.yaml"
    asset_manifest_path.write_bytes(Path("data/tests/utfpr_public_assets.yaml").read_bytes())
    expected_video_hash = hashlib.sha256(b"set01-video").hexdigest()
    asset_manifest = yaml.safe_load(asset_manifest_path.read_text(encoding="utf-8"))
    asset_manifest["datasets"]["utfpr"]["assets"]["Set01_video01.h264"]["sha256"] = (
        expected_video_hash
    )
    asset_manifest_path.write_text(
        yaml.safe_dump(asset_manifest, sort_keys=False),
        encoding="utf-8",
    )
    data_root = tmp_path / "data"
    video_path = data_root / "utfpr/Set01/Set01_video01.h264"
    truth_path = data_root / "utfpr/Set01/Set01_video01.xml"
    video_path.parent.mkdir(parents=True)
    truth_source = Path("backend/tests/fixtures/benchmarks/utfpr/set01_minimal.xml").read_text(
        encoding="utf-8"
    )
    truth_path.write_text(
        truth_source.replace('sema="False"', 'sema="True"', 1),
        encoding="utf-8",
    )
    model_path = tmp_path / "yolo11n.pt"
    model_path.write_bytes(b"model")
    config_payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    reusable_cache_config_sha256 = config_payload["observation"]["reusable_cache_config_sha256"]
    source_cache = tmp_path / "source-cache"
    source_cache_hash = write_observation_cache(
        source_cache,
        [
            {
                "frame_index": 40,
                "timestamp_s": 40 / 30.15,
                "tracker_id": 1,
                "class_id": 3,
                "class_name": "motorcycle",
                "bbox": [590.0, 690.0, 650.0, 770.0],
                "detection_confidence": 0.9,
                "ground_contact_point": [620.0, 770.0],
                "world_point": [620.0, 770.0],
                "calibration_quality": 0.0,
            },
            {
                "frame_index": 71,
                "timestamp_s": 71 / 30.15,
                "tracker_id": 2,
                "class_id": 2,
                "class_name": "car",
                "bbox": [1600.0, 900.0, 1760.0, 1000.0],
                "detection_confidence": 0.9,
                "ground_contact_point": [1680.0, 1000.0],
                "world_point": [1680.0, 1000.0],
                "calibration_quality": 0.0,
            },
        ],
        {
            "dataset_id": "utfpr",
            "clip": "Set01_video01.h264",
            "set_id": "Set01",
            "split": "dev",
            "camera_id": "utfpr_set01",
            "model_hash": sha256_file(model_path),
            "video_hash": expected_video_hash,
            "truth_hash": sha256_file(truth_path),
            "calibration_config_hash": reusable_cache_config_sha256,
            "detector_config": {
                "model_name": model_path.name,
                "device": "mps",
                "confidence_threshold": 0.25,
                "allowed_class_ids": [2, 3, 5, 7],
            },
            "tracker_config": {"type": "ByteTrack", "frame_rate": 30.15},
            "pilot_only": True,
            "calibration_source": "utfpr_pixel_proxy",
            "calibration_mode": "utfpr_pixel_proxy",
            "metric_speed_admitted": False,
            "metric_units": "pixel_proxy_not_meters",
        },
    )

    def reject_detector_rerun(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("frozen observation cache must bypass detector reruns")

    monkeypatch.setattr(
        prepare_utfpr,
        "prepare_observation_cache",
        reject_detector_rerun,
    )
    output_dir = tmp_path / "rebuilt-bundle"

    exit_code = prepare_utfpr.main(
        [
            "--config",
            str(config_path),
            "--data-root",
            str(data_root),
            "--model",
            str(model_path),
            "--bundle-output-dir",
            str(output_dir),
            "--source-observation-cache",
            str(source_cache),
            "--set-id",
            "Set01",
        ]
    )

    manifest_path = output_dir / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    truths = load_truth_events_csv(output_dir / "truth_events.csv")
    associations = load_ground_truth_associations_csv(output_dir / "associations.csv")
    _, rebuilt_cache_hash = load_observation_cache(output_dir / "observation_cache")
    assert exit_code == 0
    assert capsys.readouterr().out.strip() == sha256_file(manifest_path)
    assert rebuilt_cache_hash == source_cache_hash
    assert manifest["observation_cache_hash"] == source_cache_hash
    assert manifest["source_observation_cache_manifest_sha256"] == sha256_file(
        source_cache / "cache_manifest.json"
    )
    assert manifest["eligible_truth_count"] == 1
    assert [truth.measurement_id for truth in truths] == ["Set01:Set01_video01.h264:000003"]
    assert [association.tracker_id for association in associations] == [1]
    assert not list(tmp_path.glob(".rebuilt-bundle.*.part"))


def test_reused_observation_cache_recheck_rejects_source_drift(
    tmp_path: Path,
) -> None:
    source_cache = tmp_path / "source-cache"
    write_observation_cache(
        source_cache,
        [
            {
                "frame_index": 1,
                "timestamp_s": 1 / 30.15,
                "tracker_id": 1,
                "class_id": 2,
                "class_name": "car",
                "bbox": [10.0, 10.0, 30.0, 40.0],
                "detection_confidence": 0.9,
                "ground_contact_point": [20.0, 40.0],
                "world_point": [20.0, 40.0],
                "calibration_quality": 0.0,
            }
        ],
        {
            "dataset_id": "utfpr",
            "clip": "Set01_video01.h264",
            "set_id": "Set01",
            "split": "dev",
            "camera_id": "utfpr_set01",
            "model_hash": "model-hash",
            "video_hash": "video-hash",
            "truth_hash": "truth-hash",
            "calibration_config_hash": "config-hash",
            "detector_config": {"model_name": "yolo11n.pt", "device": "mps"},
            "tracker_config": {"type": "ByteTrack", "frame_rate": 30.15},
            "pilot_only": True,
            "calibration_source": "utfpr_pixel_proxy",
            "calibration_mode": "utfpr_pixel_proxy",
            "metric_speed_admitted": False,
            "metric_units": "pixel_proxy_not_meters",
        },
    )
    copied_cache = tmp_path / "copied-cache"
    _, _, source_hashes = prepare_utfpr._copy_observation_cache_snapshot(
        source_cache,
        copied_cache,
    )
    with (source_cache / "observations.jsonl").open("ab") as handle:
        handle.write(b"\n")

    with pytest.raises(
        ValueError,
        match="source observation cache changed during bundle rebuild",
    ):
        prepare_utfpr._recheck_observation_cache_snapshot(
            source_cache,
            source_hashes,
        )


def test_regular_file_snapshot_closes_descriptor_when_fdopen_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "source.bin"
    source_path.write_bytes(b"payload")
    descriptor = os.open(source_path, os.O_RDONLY)

    monkeypatch.setattr(evidence_core.os, "open", lambda *_args, **_kwargs: descriptor)

    def fail_fdopen(*_args: object, **_kwargs: object) -> object:
        raise OSError("fdopen failed")

    monkeypatch.setattr(evidence_core.os, "fdopen", fail_fdopen)
    try:
        with pytest.raises(ValueError, match="must be a regular file"):
            evidence_core._read_regular_file_snapshot(source_path, "source")
        with pytest.raises(OSError):
            os.fstat(descriptor)
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass


@pytest.mark.parametrize(
    ("section", "field_name", "bad_value"),
    [
        (None, "clip", "other-video.h264"),
        (None, "video_hash", "0" * 64),
        (None, "calibration_config_hash", "b" * 64),
        (None, "pilot_only", 1),
        (None, "metric_speed_admitted", 0),
        ("detector_config", "device", "cpu"),
        ("detector_config", "confidence_threshold", 0.5),
        ("detector_config", "allowed_class_ids", [2, 3]),
        ("detector_config", "allowed_class_ids", [2.0, 3.0, 5.0, 7.0]),
        ("tracker_config", "type", "OtherTracker"),
        ("tracker_config", "frame_rate", 30.0),
    ],
)
def test_reused_observation_cache_rejects_runtime_contract_drift(
    tmp_path: Path,
    section: str | None,
    field_name: str,
    bad_value: object,
) -> None:
    model_path = tmp_path / "yolo11n.pt"
    model_path.write_bytes(b"model")
    video_path = tmp_path / "Set01_video01.h264"
    video_path.write_bytes(b"video")
    truth_path = tmp_path / "Set01_video01.xml"
    truth_path.write_bytes(b"truth")
    config = SimpleNamespace(
        set_id="Set01",
        split="dev",
        camera_id="utfpr_set01",
        source_hash="a" * 64,
        reusable_cache_config_sha256="c" * 64,
        model_name=model_path.name,
        device="mps",
        confidence_threshold=0.25,
        allowed_class_ids=(2, 3, 5, 7),
        fps_override=30.15,
        video_asset=SimpleNamespace(
            local_path="utfpr/Set01/Set01_video01.h264",
            sha256=sha256_file(video_path),
        ),
    )
    manifest: dict[str, object] = {
        "dataset_id": "utfpr",
        "clip": video_path.name,
        "set_id": config.set_id,
        "split": config.split,
        "camera_id": config.camera_id,
        "model_hash": sha256_file(model_path),
        "video_hash": sha256_file(video_path),
        "truth_hash": sha256_file(truth_path),
        "calibration_config_hash": config.source_hash,
        "detector_config": {
            "model_name": config.model_name,
            "device": config.device,
            "confidence_threshold": config.confidence_threshold,
            "allowed_class_ids": list(config.allowed_class_ids),
        },
        "tracker_config": {"type": "ByteTrack", "frame_rate": config.fps_override},
        "pilot_only": True,
        "calibration_source": "utfpr_pixel_proxy",
        "calibration_mode": "utfpr_pixel_proxy",
        "metric_speed_admitted": False,
        "metric_units": "pixel_proxy_not_meters",
    }
    if section is None:
        manifest[field_name] = bad_value
    else:
        nested = manifest[section]
        assert isinstance(nested, dict)
        nested[field_name] = bad_value

    with pytest.raises(ValueError, match="differs from frozen contract"):
        prepare_utfpr._validate_set01_bundle_cache_manifest(
            manifest,
            config=config,
            model_path=model_path,
            truth_path=truth_path,
        )


def test_reused_observation_cache_rejects_parent_directory_symlink(
    tmp_path: Path,
) -> None:
    real_parent = tmp_path / "real-parent"
    source_cache = real_parent / "source-cache"
    write_observation_cache(source_cache, [], {"dataset_id": "utfpr"})
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(real_parent, target_is_directory=True)

    with pytest.raises(ValueError, match="regular directory"):
        prepare_utfpr._copy_observation_cache_snapshot(
            linked_parent / "source-cache",
            tmp_path / "copied-cache",
        )


@pytest.mark.parametrize("entry_kind", ["symlink", "fifo"])
def test_reused_observation_cache_rejects_nonregular_cache_entry(
    tmp_path: Path,
    entry_kind: str,
) -> None:
    if entry_kind == "fifo" and not hasattr(os, "mkfifo"):
        pytest.skip("requires POSIX FIFO support")
    source_cache = tmp_path / "source-cache"
    write_observation_cache(source_cache, [], {"dataset_id": "utfpr"})
    observations_path = source_cache / "observations.jsonl"
    observations_path.unlink()
    if entry_kind == "symlink":
        observations_path.symlink_to(source_cache / "cache_manifest.json")
    else:
        os.mkfifo(observations_path)

    with pytest.raises(ValueError, match="regular file"):
        prepare_utfpr._copy_observation_cache_snapshot(
            source_cache,
            tmp_path / "copied-cache",
        )


def test_reused_observation_cache_rejects_symlink_hidden_by_parent_component(
    tmp_path: Path,
) -> None:
    source_cache = tmp_path / "source-cache"
    write_observation_cache(source_cache, [], {"dataset_id": "utfpr"})
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(real_parent, target_is_directory=True)
    disguised_source = linked_parent / ".." / source_cache.name

    with pytest.raises(ValueError, match="regular directory"):
        prepare_utfpr._copy_observation_cache_snapshot(
            disguised_source,
            tmp_path / "copied-cache",
        )


def test_reused_observation_cache_recheck_rejects_directory_replacement(
    tmp_path: Path,
) -> None:
    manifest = {"dataset_id": "utfpr"}
    source_cache = tmp_path / "source-cache"
    replacement_cache = tmp_path / "replacement-cache"
    write_observation_cache(source_cache, [], manifest)
    write_observation_cache(replacement_cache, [], manifest)
    _, _, source_snapshot = prepare_utfpr._copy_observation_cache_snapshot(
        source_cache,
        tmp_path / "copied-cache",
    )
    source_cache.rename(tmp_path / "original-cache")
    replacement_cache.rename(source_cache)

    with pytest.raises(
        ValueError,
        match="source observation cache changed during bundle rebuild",
    ):
        prepare_utfpr._recheck_observation_cache_snapshot(
            source_cache,
            source_snapshot,
        )


def test_cli_rejects_source_observation_cache_with_max_frames(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="2"):
        prepare_utfpr.main(
            [
                "--config",
                str(tmp_path / "config.yaml"),
                "--data-root",
                str(tmp_path / "data"),
                "--model",
                str(tmp_path / "model.pt"),
                "--bundle-output-dir",
                str(tmp_path / "bundle"),
                "--source-observation-cache",
                str(tmp_path / "cache"),
                "--max-frames",
                "1",
            ]
        )

    assert "--max-frames cannot be used with --source-observation-cache" in capsys.readouterr().err


def test_bundle_publish_does_not_clobber_concurrent_empty_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "bundle"
    concurrent_dir = tmp_path / "concurrent-bundle"
    concurrent_dir.mkdir()
    concurrent_inode = concurrent_dir.stat().st_ino
    cache_hash = "a" * 64
    cache_manifest = {
        "clip": "Set01_video01.h264",
        "model_hash": "b" * 64,
        "video_hash": "c" * 64,
        "truth_hash": "d" * 64,
    }
    config = SimpleNamespace(
        set_id="Set01",
        split="dev",
        camera_id="utfpr_set01",
        source_hash="e" * 64,
        min_anchor_coverage=0.5,
        ambiguity_coverage_margin=0.05,
        truth_asset=SimpleNamespace(local_path=Path("truth.xml")),
    )
    truth = SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="Set01_video01.h264",
        camera_id="utfpr_set01",
        measurement_id="measurement-1",
        measurement_line="utfpr_annotation_window",
        frame_index=1,
        frame_start=1,
        frame_end=1,
        anchor_bbox_xyxy=(1.0, 2.0, 3.0, 4.0),
        class_name="car",
        gt_speed_kmh=30.0,
        source="utfpr_inductive_loop",
        eligible_group="Set01",
    )
    association = GroundTruthAssociation(
        dataset_id="utfpr",
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_id=truth.measurement_id,
        status=AssociationStatus.ASSOCIATED,
        tracker_id=1,
        spatial_compatible=True,
        temporal_overlap_frames=1,
    )

    def fake_prepare_cache(*args: object, **kwargs: object) -> str:
        del args
        Path(kwargs["output_dir"]).mkdir()
        return cache_hash

    monkeypatch.setattr(prepare_utfpr, "load_utfpr_pilot_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(prepare_utfpr, "prepare_observation_cache", fake_prepare_cache)
    monkeypatch.setattr(
        prepare_utfpr,
        "load_observation_cache",
        lambda _path: ([], cache_hash),
    )
    monkeypatch.setattr(
        prepare_utfpr,
        "load_observation_cache_manifest",
        lambda _path: cache_manifest,
    )
    monkeypatch.setattr(
        prepare_utfpr,
        "_validate_set01_bundle_cache_manifest",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        prepare_utfpr,
        "UTFPRSpeedAdapter",
        lambda: SimpleNamespace(load_ground_truth=lambda *args, **kwargs: [truth]),
    )
    monkeypatch.setattr(
        prepare_utfpr,
        "build_utfpr_associations",
        lambda *args, **kwargs: [association],
    )

    original_noreplace = prepare_utfpr.rename_directory_noreplace
    original_rename = Path.rename

    def publish_after_concurrent_create(source: Path, destination: Path) -> None:
        assert destination == output_dir
        assert not output_dir.exists()
        original_rename(concurrent_dir, output_dir)
        assert output_dir.stat().st_ino == concurrent_inode
        original_noreplace(source, destination)

    monkeypatch.setattr(
        prepare_utfpr,
        "rename_directory_noreplace",
        publish_after_concurrent_create,
    )

    with pytest.raises(ValueError, match="output already exists"):
        prepare_utfpr.prepare_set01_evidence_bundle(
            Path("unused.yaml"),
            data_root=tmp_path,
            model_path=tmp_path / "model.pt",
            output_dir=output_dir,
        )

    assert output_dir.stat().st_ino == concurrent_inode
    assert output_dir.is_dir()
    assert not list(output_dir.iterdir())
    assert not list(tmp_path.glob(".bundle.*.part"))


@pytest.mark.parametrize("output_kind", ["directory", "file", "symlink"])
def test_bundle_publish_rejects_existing_output_without_damage(
    tmp_path: Path,
    output_kind: str,
) -> None:
    output_dir = tmp_path / "bundle"
    if output_kind == "directory":
        output_dir.mkdir()
        (output_dir / "sentinel").write_text("preserve", encoding="utf-8")
    elif output_kind == "file":
        output_dir.write_text("preserve", encoding="utf-8")
    else:
        output_dir.symlink_to(tmp_path / "missing-target", target_is_directory=True)

    with pytest.raises(ValueError, match="output already exists"):
        prepare_utfpr.prepare_set01_evidence_bundle(
            Path("unused.yaml"),
            data_root=tmp_path,
            model_path=tmp_path / "model.pt",
            output_dir=output_dir,
        )

    if output_kind == "directory":
        assert (output_dir / "sentinel").read_text(encoding="utf-8") == "preserve"
    elif output_kind == "file":
        assert output_dir.read_text(encoding="utf-8") == "preserve"
    else:
        assert output_dir.readlink() == tmp_path / "missing-target"
    assert not list(tmp_path.glob(".bundle.*.part"))


@pytest.mark.parametrize("max_frames", [0, -1])
def test_prepare_observation_cache_rejects_nonpositive_max_frames(
    tmp_path: Path,
    max_frames: int,
) -> None:
    with pytest.raises(ValueError, match="max_frames must be positive"):
        prepare_utfpr.prepare_observation_cache(
            Path("data/tests/utfpr_evidence.yaml"),
            data_root=tmp_path,
            model_path=tmp_path / "yolo11n.pt",
            output_dir=tmp_path / "cache",
            max_frames=max_frames,
        )


def test_prepare_observation_cache_rejects_model_name_drift(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="model file name must be yolo11n.pt"):
        prepare_utfpr.prepare_observation_cache(
            Path("data/tests/utfpr_evidence.yaml"),
            data_root=tmp_path / "data",
            model_path=tmp_path / "other-model.pt",
            output_dir=tmp_path / "cache",
            max_frames=1,
        )


def test_prepare_observation_cache_rejects_existing_output(tmp_path: Path) -> None:
    output_dir = tmp_path / "cache"
    output_dir.mkdir()
    sentinel = output_dir / "sentinel"
    sentinel.write_text("preserve", encoding="utf-8")

    with pytest.raises(ValueError, match="output already exists"):
        prepare_utfpr.prepare_observation_cache(
            Path("missing-config.yaml"),
            data_root=tmp_path / "data",
            model_path=tmp_path / "yolo11n.pt",
            output_dir=output_dir,
            max_frames=1,
        )

    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_atomic_cache_publish_cleans_partial_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "cache"

    def fail_write(cache_dir: Path, *args: object, **kwargs: object) -> str:
        (cache_dir / "partial").write_text("partial", encoding="utf-8")
        raise RuntimeError("write failed")

    monkeypatch.setattr(prepare_utfpr, "write_observation_cache", fail_write)

    with pytest.raises(RuntimeError, match="write failed"):
        prepare_utfpr._publish_observation_cache(output_dir, [], {})

    assert not output_dir.exists()
    assert not list(tmp_path.glob(".cache.*.part"))
