from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h5_interval_regression.contracts import h5_candidate_specs
from ops.evidence.utfpr.h6_positive_scale_calibration.contracts import (
    REQUIRED_OUTPUT_FILES,
    H6PositiveScaleConfig,
    load_h6_positive_scale_config,
)
from ops.evidence.utfpr.h6_positive_scale_calibration.estimation import (
    RAW_PROJECTION_FIELDS,
)

_CONFIG = Path("data/tests/utfpr_set01_h6_physical_positive_scale_oof_v1.yaml")


def _payload() -> dict[str, Any]:
    value = yaml.safe_load(_CONFIG.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _write(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / _CONFIG.name
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_h6_loader_freezes_set01_contract_without_reading_assets(tmp_path: Path) -> None:
    path = _write(tmp_path, _payload())
    config = load_h6_positive_scale_config(path, tmp_path)

    assert isinstance(config, H6PositiveScaleConfig)
    assert config.fixed_queue["common_queue_count"] == 72
    assert config.structural_conditions == {
        "min_samples": 8,
        "min_span_s": 0.4,
        "min_frame_coverage": 0.5,
        "max_source_frame_gap": 20,
        "fps": 30.15,
        "longitudinal_axis": (0.0, 1.0),
    }
    assert config.frozen_inputs["association_hash"].startswith("30b86d")
    assert tuple(config.raw_prediction_invariance["fields"]) == RAW_PROJECTION_FIELDS
    assert tuple(config.outputs["required_files"]) == REQUIRED_OUTPUT_FILES
    assert config.output_path == tmp_path / (
        "data/outputs/evidence/utfpr/set01_h6_physical_positive_scale_oof_v1"
    )
    with pytest.raises(TypeError):
        config.sources["h5_config_path"] = "drift"  # type: ignore[index]


@pytest.mark.parametrize("section", (None, "sources", "fixed_queue", "raw_prediction_invariance"))
def test_h6_loader_rejects_schema_drift(tmp_path: Path, section: str | None) -> None:
    payload = _payload()
    target = payload if section is None else payload[section]
    target.pop(next(iter(target)))

    with pytest.raises(ValueError, match="differ"):
        load_h6_positive_scale_config(_write(tmp_path, payload), tmp_path)


def test_h6_forbidden_set_path_is_rejected_before_asset_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _payload()
    payload["sources"]["h5_predictions_path"] = (
        "data/outputs/evidence/utfpr/set03_h5_interval_regression_v1/predictions.jsonl"
    )
    path = _write(tmp_path, payload)
    opened: list[Path] = []
    original_open = Path.open

    def track_open(path: Path, *args: object, **kwargs: object):
        opened.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_open)
    with pytest.raises(ValueError, match="forbidden"):
        load_h6_positive_scale_config(path, tmp_path)
    assert opened == [path]


def test_h5_27_and_19_candidate_hashes_remain_frozen() -> None:
    from ops.evidence.utfpr.metric_development import runner as metric_runner

    assert len(metric_runner.development_candidates()) == 27
    assert (
        canonical_hash(
            [
                metric_runner._candidate_mapping(candidate)
                for candidate in metric_runner.development_candidates()
            ]
        )
        == "223f40737bcdd986b9b4b17b9943c065b65baa9953da7f5b9c8f05b5530c7eec"
    )
    assert len(metric_runner.stage_isolated_candidates()) == 19
    assert (
        canonical_hash(
            [
                metric_runner._stage_candidate_mapping(candidate)
                for candidate in metric_runner.stage_isolated_candidates()
            ]
        )
        == "72117ad8689d9ba57de24676071eaa90fab4c78bf319f4afcd4727f4dadc2dfd"
    )
    assert len(h5_candidate_specs()) == 4
