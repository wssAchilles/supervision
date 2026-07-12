from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from ops.evidence import prepare_utfpr

_CONFIG_PATH = Path("data/tests/utfpr_evidence.yaml")
_MANIFEST_PATH = Path("data/tests/thesis_datasets.yaml")


def test_load_utfpr_dataset_sets_returns_frozen_five_set_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_read_bytes = Path.read_bytes
    allowed_paths = {_CONFIG_PATH.resolve(), _MANIFEST_PATH.resolve()}

    def guarded_read_bytes(path: Path) -> bytes:
        assert path.resolve() in allowed_paths
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)

    configs = prepare_utfpr.load_utfpr_dataset_sets(_CONFIG_PATH)

    assert [
        (
            config.set_id,
            config.split,
            config.video_asset.asset_id,
            config.truth_asset.asset_id,
            config.camera_id,
        )
        for config in configs
    ] == [
        ("Set01", "dev", "Set01_video01.h264", "Set01_video01.xml", "utfpr_set01"),
        ("Set02", "test", "Set02_video01.h264", "Set02_video01.xml", "utfpr_set02"),
        (
            "Set03",
            "validation",
            "Set03_video01.h264",
            "Set03_video01.xml",
            "utfpr_set03",
        ),
        ("Set04", "test", "Set04_video01.h264", "Set04_video01.xml", "utfpr_set04"),
        ("Set05", "test", "Set05_video01.h264", "Set05_video01.xml", "utfpr_set05"),
    ]


@pytest.mark.parametrize("schema_version", [True, 1.0])
def test_load_utfpr_dataset_sets_requires_integer_schema_version(
    tmp_path: Path,
    schema_version: object,
) -> None:
    config_path = _copy_versioned_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload["schema_version"] = schema_version
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version 1"):
        prepare_utfpr.load_utfpr_dataset_sets(config_path)


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_load_utfpr_dataset_sets_requires_exact_set_ids(
    tmp_path: Path,
    mutation: str,
) -> None:
    config_path = _copy_versioned_config(tmp_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if mutation == "missing":
        payload["sets"].pop("Set05")
    else:
        payload["sets"]["Set06"] = dict(payload["sets"]["Set05"])
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="exactly Set01 through Set05"):
        prepare_utfpr.load_utfpr_dataset_sets(config_path)


@pytest.mark.parametrize("asset_id", ["Set04_video01.h264", "Set04_video01.xml"])
def test_load_utfpr_dataset_sets_rejects_asset_split_leakage(
    tmp_path: Path,
    asset_id: str,
) -> None:
    config_path = _copy_versioned_config(tmp_path)
    manifest_path = tmp_path / _MANIFEST_PATH.name
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    payload["datasets"]["utfpr"]["assets"][asset_id]["split"] = "validation"
    manifest_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="asset split differs from config for Set04"):
        prepare_utfpr.load_utfpr_dataset_sets(config_path)


def _copy_versioned_config(tmp_path: Path) -> Path:
    config_path = tmp_path / _CONFIG_PATH.name
    payload = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    payload["sets"] = {
        set_id: {
            "split": split,
            "video_asset": f"{set_id}_video01.h264",
            "truth_asset": f"{set_id}_video01.xml",
            "camera_id": f"utfpr_{set_id.lower()}",
        }
        for set_id, split in (
            ("Set01", "dev"),
            ("Set02", "test"),
            ("Set03", "validation"),
            ("Set04", "test"),
            ("Set05", "test"),
        )
    }
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    (tmp_path / _MANIFEST_PATH.name).write_bytes(_MANIFEST_PATH.read_bytes())
    return config_path
