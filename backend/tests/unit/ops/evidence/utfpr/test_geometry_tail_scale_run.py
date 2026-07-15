from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.utfpr import geometry_tail_scale_run as runner


def test_config_rejects_non_set01_before_reading_inputs(tmp_path: Path) -> None:
    source = (
        Path(__file__).resolve().parents[6] / "data/tests/utfpr_set01_geometry_tail_scale_v1.yaml"
    )
    config = tmp_path / "forbidden.yaml"
    config.write_text(source.read_text().replace("set_id: Set01", "set_id: Set03", 1))

    with pytest.raises(ValueError, match="only utfpr/Set01/dev"):
        runner.load_geometry_tail_scale_config(config, tmp_path)


def test_cli_defaults_to_repository_root(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_geometry_tail_scale_v1.yaml"
    captured: dict[str, Path] = {}

    def fake_run(config: Path, root: Path) -> Path:
        captured["config"] = config
        captured["root"] = root
        return root / "output"

    monkeypatch.setattr(runner, "run_set01_geometry_tail_scale", fake_run)
    assert runner.main(["--config", str(config_path)]) == 0
    assert captured == {"config": config_path, "root": repo_root}


def test_file_snapshot_rejects_input_mutation(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_bytes(b"before")
    snapshot = {str(source): hashlib.sha256(source.read_bytes()).hexdigest()}

    runner._verify_file_snapshot(snapshot)
    source.write_bytes(b"after")

    with pytest.raises(ValueError, match="input changed during the experiment"):
        runner._verify_file_snapshot(snapshot)


def test_distance_band_uses_only_inclusive_window_and_less_or_equal_boundaries() -> None:
    prediction = {"frame_start": 10, "frame_end": 12, "tracker_id": 1}
    rows = (
        _observation(frame=9, y=999.0, lane="1"),
        _observation(frame=10, y=1.0, lane="1"),
        _observation(frame=11, y=1.5, lane="2"),
        _observation(frame=12, y=2.0, lane="3"),
        _observation(frame=13, y=-999.0, lane="1"),
    )

    assert runner.distance_band_for_window(rows, prediction, (1.0, 2.0)) == "mid"
    assert (
        runner.distance_band_for_window(
            tuple(replace(row, world_point_m=(0.0, 1.0)) for row in rows[1:4]),
            prediction,
            (1.0, 2.0),
        )
        == "low"
    )
    assert (
        runner.distance_band_for_window(
            tuple(replace(row, world_point_m=(0.0, 2.0)) for row in rows[1:4]),
            prediction,
            (1.0, 2.0),
        )
        == "mid"
    )


def test_scale_observations_changes_entire_target_track_only() -> None:
    observations = (
        _observation(frame=1, y=1.0, tracker_id=1),
        _observation(frame=10, y=1.0, tracker_id=1),
        _observation(frame=20, y=1.0, tracker_id=1),
        _observation(frame=10, y=1.0, tracker_id=2),
    )
    predictions = {
        "m1": {"tracker_id": 1, "frame_start": 10, "frame_end": 10},
    }

    scaled = runner._scale_observations(
        observations,
        ("m1",),
        predictions,
        {"m1": "low"},
        {"low": 2.0},
    )

    for before, after in zip(observations[:3], scaled[:3], strict=True):
        assert after.world_covariance_m2 == ((2.0, 0.0), (0.0, 2.0))
        assert replace(after, world_covariance_m2=before.world_covariance_m2) == before
    assert scaled[3] == observations[3]


def test_replacement_gate_requires_point_and_nis_noninferiority() -> None:
    comparator = {
        "point": {"mae_kmh": 1.0, "rmse_kmh": 1.2, "coverage": 1.0},
        "nis": {"p95": 4.9, "above_9_21_ratio": 0.009},
    }
    passing = runner._replacement_gate(
        {"mae_kmh": 0.9, "rmse_kmh": 1.1, "coverage": 1.0},
        {"p95": 4.8, "above_9_21_ratio": 0.008},
        comparator,
    )
    assert passing["passed"] is True
    failing = runner._replacement_gate(
        {"mae_kmh": 0.9, "rmse_kmh": 1.1, "coverage": 1.0},
        {"p95": 5.0, "above_9_21_ratio": 0.008},
        comparator,
    )
    assert failing["passed"] is False


def test_runner_refuses_existing_output_before_reading_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = Path(__file__).resolve().parents[6]
    config_path = repo_root / "data/tests/utfpr_set01_geometry_tail_scale_v1.yaml"
    output_path = tmp_path / "existing"
    output_path.mkdir()
    frozen = replace(
        runner.load_geometry_tail_scale_config(config_path, repo_root),
        output_path=output_path,
    )
    monkeypatch.setattr(runner, "load_geometry_tail_scale_config", lambda *_args: frozen)
    monkeypatch.setattr(
        runner,
        "_load_lane_tail_comparator",
        lambda *_args: pytest.fail("runner read an input before rejecting existing output"),
    )

    with pytest.raises(FileExistsError):
        runner.run_set01_geometry_tail_scale(config_path, repo_root)


def _observation(
    *,
    frame: int,
    y: float,
    tracker_id: int = 1,
    lane: str = "1",
) -> MetricObservationV2:
    return MetricObservationV2(
        schema_version=2,
        frame_index=frame,
        timestamp_s=frame / 30.15,
        tracker_id=tracker_id,
        component_id=tracker_id,
        class_id=2,
        bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        detection_confidence=0.9,
        ground_contact_point_px=(5.0, 10.0),
        ground_contact_source="bbox_bottom",
        ground_contact_sigma_px=(0.0, 0.0),
        world_point_m=(0.0, y),
        world_covariance_m2=((1.0, 0.0), (0.0, 1.0)),
        lane_id=lane,
        auxiliary_velocity_mps=None,
        auxiliary_velocity_covariance_m2ps2=None,
        auxiliary_velocity_confidence=None,
    )
