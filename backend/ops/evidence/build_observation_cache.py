from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from ops.evidence.core import write_observation_cache

_REQUIRED_METADATA_FIELDS = (
    "model_hash",
    "video_hash",
    "calibration_config_hash",
    "detector_config",
    "tracker_config",
    "frame_range",
    "command",
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an immutable observation cache")
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    observations_payload: object = json.loads(args.observations.read_text(encoding="utf-8"))
    if not isinstance(observations_payload, list):
        raise ValueError("observations JSON must contain a list")
    observations = [
        _string_key_mapping(value, f"observation {index}")
        for index, value in enumerate(observations_payload)
    ]
    metadata_payload: object = json.loads(args.metadata.read_text(encoding="utf-8"))
    metadata = _string_key_mapping(metadata_payload, "metadata JSON")
    _validate_metadata(metadata)
    cache_hash = write_observation_cache(
        args.output_dir,
        observations,
        metadata,
    )
    print(cache_hash)
    return 0


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object with string keys")
    return value


def _string_key_mapping(value: object, label: str) -> dict[str, object]:
    return dict(_mapping(value, label))


def _validate_metadata(metadata: Mapping[str, object]) -> None:
    for field in _REQUIRED_METADATA_FIELDS:
        if field not in metadata:
            raise ValueError(f"metadata missing required field: {field}")
    for field in ("model_hash", "video_hash", "calibration_config_hash", "command"):
        value = metadata[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"metadata {field} must be a non-empty string")
    for field in ("detector_config", "tracker_config"):
        value = metadata[field]
        if not isinstance(value, Mapping) or not value:
            raise ValueError(f"metadata {field} must be a non-empty object")
    frame_range = metadata["frame_range"]
    if (
        not isinstance(frame_range, list)
        or len(frame_range) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in frame_range
        )
        or frame_range[0] > frame_range[1]
    ):
        raise ValueError(
            "metadata frame_range must contain two non-negative integers in ascending order"
        )


if __name__ == "__main__":
    raise SystemExit(main())
