from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest
from domain.detection.models import Detection, Detections
from domain.zones.models import ZoneConfig
from infrastructure.cv.supervision_adapter import SupervisionRuntimeAdapter
from infrastructure.cv.video_processor import SupervisionVideoProcessor, VideoFrame
from ops.evidence import prepare_utfpr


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
            {"frame_index": frame.frame_index, "timestamp_s": frame.timestamp_sec}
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
