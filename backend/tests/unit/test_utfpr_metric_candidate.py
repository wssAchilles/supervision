from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from infrastructure.benchmarks.utfpr_geometry import UTFPRLaneGeometry


def test_versioned_metric_candidate_parameters_use_official_lane_speed_multiplier() -> None:
    from infrastructure.benchmarks.utfpr_metric_candidate import (
        load_utfpr_metric_candidate_parameters,
    )

    repo_root = Path(__file__).resolve().parents[3]
    parameters = load_utfpr_metric_candidate_parameters(
        repo_root / "data/tests/utfpr_set03_metric_candidate.yaml"
    )

    assert dict(parameters.lane_speed_corrections) == {
        1: 0.972,
        2: 0.933,
        3: 0.901,
    }
    assert (
        parameters.calibration_source
        == "utfpr_official_ipm_60px_per_m_lane_speed_candidate_v2"
    )
    assert parameters.calibration_trusted is False
    assert parameters.metric_speed_admitted is False
    assert parameters.calibration_quality == 0.0
    assert parameters.expected_decoded_frames == 24301


def test_metric_candidate_projects_unique_lane_points_and_counts_rejections(
    tmp_path: Path,
) -> None:
    from infrastructure.benchmarks.utfpr_metric_candidate import (
        load_utfpr_metric_candidate_parameters,
        project_metric_candidate_observations,
    )

    config_path = _write_candidate_config(tmp_path)
    parameters = load_utfpr_metric_candidate_parameters(config_path)
    observations = [
        _observation(1, [5.0, 2.0]),
        _observation(2, [15.0, 4.0]),
        _observation(3, [50.0, 2.0]),
        _observation(4, [10.0, 5.0]),
    ]

    result = project_metric_candidate_observations(
        observations,
        _lane_geometries(),
        parameters,
    )

    assert result.total_count == 4
    assert result.projected_count == 2
    assert result.outside_lane_count == 1
    assert result.ambiguous_lane_count == 1
    assert [row["tracker_id"] for row in result.observations] == [1, 2]
    assert result.observations[0]["world_point"] == pytest.approx([4.86, 1.944])
    assert result.observations[1]["world_point"] == pytest.approx([13.995, 3.732])
    assert all(row["calibration_quality"] == 0.0 for row in result.observations)
    assert all(set(row) == set(observations[0]) for row in result.observations)
    assert observations[0]["world_point"] == [999.0, 999.0]
    assert observations[0]["calibration_quality"] == 0.7
    assert parameters.calibration_trusted is False
    assert parameters.metric_speed_admitted is False
    assert parameters.source_sha256


def test_metric_candidate_config_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    from infrastructure.benchmarks.utfpr_metric_candidate import (
        load_utfpr_metric_candidate_parameters,
    )

    config_path = _write_candidate_config(tmp_path)
    config_path.write_text(
        config_path.read_text(encoding="utf-8") + "calibration_trusted: false\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate YAML key"):
        load_utfpr_metric_candidate_parameters(config_path)


def test_metric_candidate_config_rejects_lane_expansion_factor(tmp_path: Path) -> None:
    from infrastructure.benchmarks.utfpr_metric_candidate import (
        load_utfpr_metric_candidate_parameters,
    )

    config_path = _write_candidate_config(tmp_path)
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("1: 0.972", "1: 1.001"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="at most 1.0"):
        load_utfpr_metric_candidate_parameters(config_path)


@pytest.mark.parametrize("invalid_key", ["true", "1.0"])
def test_metric_candidate_config_requires_integer_lane_keys(
    tmp_path: Path,
    invalid_key: str,
) -> None:
    from infrastructure.benchmarks.utfpr_metric_candidate import (
        load_utfpr_metric_candidate_parameters,
    )

    config_path = _write_candidate_config(tmp_path)
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("  1: 0.972", f"  {invalid_key}: 0.972"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="integer lanes"):
        load_utfpr_metric_candidate_parameters(config_path)


def test_metric_candidate_config_rejects_frozen_lane_correction_drift(
    tmp_path: Path,
) -> None:
    from infrastructure.benchmarks.utfpr_metric_candidate import (
        load_utfpr_metric_candidate_parameters,
    )

    config_path = _write_candidate_config(tmp_path)
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("2: 0.933", "2: 0.934"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="frozen schema v2 values"):
        load_utfpr_metric_candidate_parameters(config_path)


def test_metric_candidate_parameters_cannot_be_promoted_in_memory(tmp_path: Path) -> None:
    from infrastructure.benchmarks.utfpr_metric_candidate import (
        load_utfpr_metric_candidate_parameters,
    )

    parameters = load_utfpr_metric_candidate_parameters(_write_candidate_config(tmp_path))

    with pytest.raises(ValueError, match="calibration_trusted"):
        replace(parameters, calibration_trusted=True)


def _write_candidate_config(tmp_path: Path) -> Path:
    path = tmp_path / "utfpr_set03_metric_candidate.yaml"
    path.write_text(
        """schema_version: 2
dataset_id: utfpr
set_id: Set03
pixels_per_meter: 60
expected_decoded_frames: 24301
lane_speed_corrections:
  1: 0.972
  2: 0.933
  3: 0.901
calibration_source: utfpr_official_ipm_60px_per_m_lane_speed_candidate_v2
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
