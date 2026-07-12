from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from infrastructure.benchmarks.utfpr_geometry import UTFPRLaneGeometry
from infrastructure.cv.video_processor import VideoFrame
from ops.evidence.core import load_observation_cache, load_observation_cache_manifest, sha256_file


def test_prepare_set03_metric_candidate_cache_writes_untrusted_metric_observations(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from ops.evidence import prepare_utfpr_metric_candidate as command

    config_path = tmp_path / "utfpr_evidence.yaml"
    config_path.write_text("config", encoding="utf-8")
    parameters_path = _write_candidate_config(tmp_path)
    data_root = tmp_path / "raw"
    video_path = data_root / "utfpr/Set03/Set03_video01.h264"
    truth_path = data_root / "utfpr/Set03/Set03_video01.xml"
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"set03-video")
    truth_path.write_bytes(b"set03-truth")
    model_path = tmp_path / "yolo11n.pt"
    model_path.write_bytes(b"weights")
    lanes_path = data_root / "utfpr/Set03/lanes.xml"
    matrix_path = data_root / "utfpr/Set03/matrix.txt"
    lanes_path.write_text("lanes", encoding="utf-8")
    matrix_path.write_text("matrix", encoding="utf-8")
    runtime = SimpleNamespace(
        model_name="yolo11n.pt",
        device="mps",
        fps_override=30.15,
        confidence_threshold=0.25,
        chunk_size=300,
        source_hash=sha256_file(config_path),
        allowed_class_ids=(2, 3, 5, 7),
        asset_manifest_path=tmp_path / "thesis_datasets.yaml",
    )
    runtime.asset_manifest_path.write_text("manifest", encoding="utf-8")
    set03 = SimpleNamespace(
        set_id="Set03",
        split="validation",
        camera_id="utfpr_set03",
        video_asset=_asset(video_path, data_root, "Set03_video01.h264"),
        truth_asset=_asset(truth_path, data_root, "Set03_video01.xml"),
    )
    monkeypatch.setattr(
        command,
        "load_utfpr_pilot_config",
        lambda _path, *, set_id: runtime if set_id == "Set01" else None,
    )
    monkeypatch.setattr(command, "load_utfpr_dataset_sets", lambda _path: (set03,))
    geometry_assets = {
        "Set03_lanes.xml": _geometry_asset(
            lanes_path,
            data_root,
            "Set03_lanes.xml",
            role="official_lane_geometry",
        ),
        "Set03_matrix.txt": _geometry_asset(
            matrix_path,
            data_root,
            "Set03_matrix.txt",
            role="official_ipm_matrix",
        ),
    }
    monkeypatch.setattr(
        command,
        "load_manifest",
        lambda _path: SimpleNamespace(
            asset=lambda dataset_id, asset_id: geometry_assets[asset_id]
            if dataset_id == "utfpr_official_set03_geometry"
            else None
        ),
    )
    monkeypatch.setattr(command, "load_utfpr_geometry", lambda *_args: _lane_geometries())
    monkeypatch.setattr(
        command,
        "UTFPRSpeedAdapter",
        lambda: SimpleNamespace(
            load_ground_truth=lambda *_args, **_kwargs: [
                SimpleNamespace(
                    frame_index=2,
                    frame_end=2,
                    measurement_id="Set03:fixture:000001",
                )
            ]
        ),
    )
    processor = object()
    monkeypatch.setattr(command, "build_utfpr_pilot_processor", lambda *_args, **_kwargs: processor)
    frame_stream = [
        VideoFrame(np.zeros((2, 2, 3), dtype=np.uint8), 1, 1 / 30.15),
        VideoFrame(np.zeros((2, 2, 3), dtype=np.uint8), 2, 2 / 30.15),
    ]

    class FakeFrameSource:
        def frames(self):
            return iter(frame_stream)

    monkeypatch.setattr(
        command,
        "OpenCVVideoFrameSource",
        lambda *_args, **_kwargs: FakeFrameSource(),
    )
    def collect_observations(actual_processor, actual_frames, *, chunk_size):
        assert actual_processor is processor
        assert chunk_size == 300
        assert [frame.frame_index for frame in actual_frames] == [1, 2]
        return [
            _observation(1, [5.0, 2.0]),
            _observation(2, [50.0, 2.0]),
        ]

    monkeypatch.setattr(command, "collect_evidence_observations", collect_observations)
    output_dir = tmp_path / "candidate-cache"

    cache_hash = command.prepare_set03_metric_candidate_cache(
        config_path,
        parameters_path=parameters_path,
        data_root=data_root,
        model_path=model_path,
        lanes_path=lanes_path,
        matrix_path=matrix_path,
        output_dir=output_dir,
        max_frames=2,
    )

    observations, actual_hash = load_observation_cache(output_dir)
    manifest = load_observation_cache_manifest(output_dir)
    assert actual_hash == cache_hash
    assert len(observations) == 1
    assert observations[0]["world_point"] == [5.0, 1.944]
    assert observations[0]["calibration_quality"] == 0.0
    assert manifest["dataset_id"] == "utfpr"
    assert manifest["set_id"] == "Set03"
    assert manifest["split"] == "validation"
    assert manifest["camera_id"] == "utfpr_set03"
    assert manifest["calibration_source"] == "utfpr_official_ipm_60px_per_m_candidate"
    assert manifest["calibration_mode"] == "utfpr_official_ipm_60px_per_m_candidate"
    assert manifest["pilot_only"] is False
    assert manifest["calibration_trusted"] is False
    assert manifest["metric_speed_admitted"] is False
    assert manifest["metric_units"] == "meters_candidate_untrusted"
    assert manifest["projection_counts"] == {
        "ambiguous_lane": 0,
        "outside_lane": 1,
        "projected": 1,
        "total": 2,
    }
    assert manifest["frame_range"] == [1, 2]
    assert manifest["decoded_frame_count"] == 2
    assert manifest["expected_decoded_frame_count"] == 24301
    assert manifest["observation_frame_range"] == [1, 1]
    assert manifest["max_truth_frame_end"] == 2
    assert manifest["max_truth_anchor_frame"] == 2
    assert manifest["full_video_coverage"] is False
    assert manifest["truth_window_coverage_complete"] is True
    assert manifest["uncovered_truth_window_count"] == 0
    assert manifest["uncovered_truth_window_ids_hash"]
    assert manifest["video_hash"] == sha256_file(video_path)
    assert manifest["truth_hash"] == sha256_file(truth_path)
    assert manifest["model_hash"] == sha256_file(model_path)
    assert manifest["lanes_sha256"] == sha256_file(lanes_path)
    assert manifest["matrix_sha256"] == sha256_file(matrix_path)
    assert manifest["candidate_parameters_sha256"] == sha256_file(parameters_path)
    assert manifest["utfpr_config_sha256"] == sha256_file(config_path)
    assert manifest["asset_manifest_sha256"] == sha256_file(runtime.asset_manifest_path)


def test_publish_cache_preserves_concurrent_destination_and_cleans_temporary(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from ops.evidence import prepare_utfpr_metric_candidate as command

    output_dir = tmp_path / "candidate-cache"

    def occupy_destination(source: Path, destination: Path) -> None:
        assert source.is_dir()
        destination.mkdir()
        (destination / "owner.txt").write_text("concurrent", encoding="utf-8")
        raise FileExistsError(destination)

    monkeypatch.setattr(command, "rename_directory_noreplace", occupy_destination)

    with pytest.raises(FileExistsError):
        command._publish_cache(
            output_dir,
            [_observation(1, [5.0, 2.0])],
            {"dataset_id": "utfpr", "set_id": "Set03"},
        )

    assert (output_dir / "owner.txt").read_text(encoding="utf-8") == "concurrent"
    assert not list(tmp_path.glob(".candidate-cache.*.part"))


def test_verify_asset_rejects_declared_sha256_drift(tmp_path: Path) -> None:
    from ops.evidence import prepare_utfpr_metric_candidate as command

    data_root = tmp_path / "raw"
    path = data_root / "utfpr/Set03/Set03_video01.h264"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"set03-video")
    asset = _asset(path, data_root, path.name)
    asset.sha256 = "0" * 64

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        command._verify_asset(path, asset, "Set03 video")


def test_load_set03_geometry_assets_rejects_manifest_role_drift(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from ops.evidence import prepare_utfpr_metric_candidate as command

    data_root = tmp_path / "raw"
    lanes_path = data_root / "utfpr/Set03/lanes.xml"
    matrix_path = data_root / "utfpr/Set03/matrix.txt"
    lanes_path.parent.mkdir(parents=True)
    lanes_path.write_text("lanes", encoding="utf-8")
    matrix_path.write_text("matrix", encoding="utf-8")
    assets = {
        "Set03_lanes.xml": _geometry_asset(
            lanes_path,
            data_root,
            "Set03_lanes.xml",
            role="wrong_role",
        ),
        "Set03_matrix.txt": _geometry_asset(
            matrix_path,
            data_root,
            "Set03_matrix.txt",
            role="official_ipm_matrix",
        ),
    }
    monkeypatch.setattr(
        command,
        "load_manifest",
        lambda _path: SimpleNamespace(asset=lambda _dataset_id, asset_id: assets[asset_id]),
    )

    with pytest.raises(ValueError, match="official_lane_geometry"):
        command._load_set03_geometry_assets(
            tmp_path / "thesis_datasets.yaml",
            data_root=data_root,
            lanes_path=lanes_path,
            matrix_path=matrix_path,
        )


def test_full_video_coverage_records_official_tail_window_without_partial_admission() -> None:
    from ops.evidence import prepare_utfpr_metric_candidate as command

    coverage = command._coverage_metadata(
        max_frames=None,
        last_frame_index=24301,
        decoded_frame_count=24301,
        expected_decoded_frames=24301,
        truth_events=[
            SimpleNamespace(
                frame_index=24294,
                frame_end=24334,
                measurement_id="Set03:Set03_video01.h264:000409",
            )
        ],
    )

    assert coverage["full_video_coverage"] is True
    assert coverage["max_truth_anchor_frame"] == 24294
    assert coverage["max_truth_frame_end"] == 24334
    assert coverage["truth_window_coverage_complete"] is False
    assert coverage["uncovered_truth_window_count"] == 1
    assert coverage["uncovered_truth_window_ids_hash"]


def test_full_video_coverage_rejects_decode_before_last_truth_anchor() -> None:
    from ops.evidence import prepare_utfpr_metric_candidate as command

    with pytest.raises(ValueError, match="ended before the final eligible truth anchor"):
        command._coverage_metadata(
            max_frames=None,
            last_frame_index=24293,
            decoded_frame_count=24293,
            expected_decoded_frames=24301,
            truth_events=[
                SimpleNamespace(
                    frame_index=24294,
                    frame_end=24334,
                    measurement_id="Set03:Set03_video01.h264:000409",
                )
            ],
        )


def test_full_video_coverage_rejects_anchor_covered_but_eof_short() -> None:
    from ops.evidence import prepare_utfpr_metric_candidate as command

    with pytest.raises(ValueError, match="expected EOF frame 24301"):
        command._coverage_metadata(
            max_frames=None,
            last_frame_index=24294,
            decoded_frame_count=24294,
            expected_decoded_frames=24301,
            truth_events=[
                SimpleNamespace(
                    frame_index=24294,
                    frame_end=24334,
                    measurement_id="Set03:Set03_video01.h264:000409",
                )
            ],
        )


def _asset(path: Path, data_root: Path, asset_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        asset_id=asset_id,
        local_path=path.relative_to(data_root).as_posix(),
        size_bytes=path.stat().st_size,
        drive_md5=hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest(),
        sha256=None,
    )


def _geometry_asset(
    path: Path,
    data_root: Path,
    asset_id: str,
    *,
    role: str,
) -> SimpleNamespace:
    asset = _asset(path, data_root, asset_id)
    asset.sha256 = sha256_file(path)
    asset.role = role
    asset.split = "validation"
    return asset


def _write_candidate_config(tmp_path: Path) -> Path:
    path = tmp_path / "utfpr_set03_metric_candidate.yaml"
    path.write_text(
        """schema_version: 1
dataset_id: utfpr
set_id: Set03
pixels_per_meter: 60
expected_decoded_frames: 24301
longitudinal_axis: y
lane_longitudinal_corrections:
  1: 0.972
  2: 0.933
  3: 0.901
calibration_source: utfpr_official_ipm_60px_per_m_candidate
calibration_trusted: false
metric_speed_admitted: false
calibration_quality: 0.0
""",
        encoding="utf-8",
    )
    return path


def _lane_geometries() -> tuple[UTFPRLaneGeometry, ...]:
    return tuple(
        UTFPRLaneGeometry(
            lane_id=lane_id,
            lane_polygon_px=(
                (float(start_x), 0.0),
                (float(start_x + 10), 0.0),
                (float(start_x + 10), 10.0),
                (float(start_x), 10.0),
            ),
            measure_polygon_px=(
                (float(start_x + 1), 1.0),
                (float(start_x + 9), 1.0),
                (float(start_x + 9), 9.0),
                (float(start_x + 1), 9.0),
            ),
            image_to_ipm_px=np.eye(3, dtype=np.float64),
            image_to_ipm_metric=np.eye(3, dtype=np.float64),
        )
        for lane_id, start_x in ((1, 0), (2, 10), (3, 20))
    )


def _observation(tracker_id: int, ground_contact_point: list[float]) -> dict[str, object]:
    return {
        "frame_index": 1,
        "timestamp_s": 0.0,
        "tracker_id": tracker_id,
        "class_id": 2,
        "class_name": "car",
        "bbox": [0.0, 0.0, 10.0, 10.0],
        "detection_confidence": 0.9,
        "ground_contact_point": ground_contact_point,
        "world_point": [999.0, 999.0],
        "calibration_quality": 0.7,
    }
