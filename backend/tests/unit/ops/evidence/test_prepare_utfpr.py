from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest
from domain.detection.models import Detection, Detections
from domain.zones.models import ZoneConfig
from infrastructure.cv.supervision_adapter import SupervisionRuntimeAdapter
from infrastructure.cv.video_processor import SupervisionVideoProcessor, VideoFrame
from ops.evidence import prepare_utfpr
from ops.evidence.core import load_observation_cache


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
    assert config.video_asset.local_path == "utfpr/Set01/Set01_video01.h264"
    assert config.video_asset.role == "main_benchmark_video"
    assert config.truth_asset.local_path == "utfpr/Set01/Set01_video01.xml"
    assert config.truth_asset.role == "official_radar_annotation"
    assert config.min_anchor_coverage == 0.90
    assert config.ambiguity_coverage_margin == 0.05
    assert config.pilot_only is True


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
    (tmp_path / "assets.yaml").write_bytes(
        (source_dir / "thesis_datasets.yaml").read_bytes()
    )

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
    manifest_text = (source_dir / "thesis_datasets.yaml").read_text(encoding="utf-8")
    (tmp_path / "thesis_datasets.yaml").write_text(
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
    (config_dir / "thesis_datasets.yaml").write_bytes(
        Path("data/tests/thesis_datasets.yaml").read_bytes()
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
