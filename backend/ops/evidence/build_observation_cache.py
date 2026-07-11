from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ops.evidence.core import write_observation_cache


def observations_from_frame_reports(reports: Iterable[object]) -> list[dict[str, object]]:
    observations: list[dict[str, object]] = []
    for report_index, report_value in enumerate(reports):
        report_label = f"report {report_index}"
        report = _mapping(report_value, report_label)
        frame_index = _integer(
            _required(report, "frame_index", report_label), f"{report_label} frame_index"
        )
        timestamp_s = _number(
            _required(report, "timestamp_sec", report_label),
            f"{report_label} timestamp_sec",
        )
        calibration_quality = _number(
            _required(report, "calibration_quality", report_label),
            f"{report_label} calibration_quality",
        )
        tracks = _required(report, "active_tracks", report_label)
        if not isinstance(tracks, list):
            raise ValueError(f"{report_label} active_tracks must be a list")

        for track_index, track_value in enumerate(tracks):
            track_label = f"{report_label} track {track_index}"
            track = _mapping(track_value, track_label)
            bbox = _numeric_list(
                _required(track, "xyxy", track_label),
                length=4,
                label=f"{track_label} xyxy",
            )
            geometry = _mapping(
                _required(track, "speed_geometry_diagnostics", track_label),
                f"{track_label} speed_geometry_diagnostics",
            )
            observations.append(
                {
                    "frame_index": frame_index,
                    "timestamp_s": timestamp_s,
                    "tracker_id": _integer(
                        _required(track, "tracker_id", track_label),
                        f"{track_label} tracker_id",
                    ),
                    "class_id": _integer(
                        _required(track, "class_id", track_label),
                        f"{track_label} class_id",
                    ),
                    "class_name": _text(
                        _required(track, "class_name", track_label),
                        f"{track_label} class_name",
                    ),
                    "bbox": bbox,
                    "detection_confidence": _number(
                        _required(track, "confidence", track_label),
                        f"{track_label} confidence",
                    ),
                    "ground_contact_point": _numeric_list(
                        _required(
                            geometry, "fused_foot", f"{track_label} speed_geometry_diagnostics"
                        ),
                        length=2,
                        label=f"{track_label} speed_geometry_diagnostics fused_foot",
                    ),
                    "world_point": [
                        _number(
                            _required(track, "ground_x_m", track_label),
                            f"{track_label} ground_x_m",
                        ),
                        _number(
                            _required(track, "ground_y_m", track_label),
                            f"{track_label} ground_y_m",
                        ),
                    ],
                    "calibration_quality": calibration_quality,
                }
            )

    observations.sort(
        key=lambda row: (
            _integer(row["frame_index"], "frame_index"),
            _integer(row["tracker_id"], "tracker_id"),
        )
    )
    return observations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an immutable observation cache")
    parser.add_argument("--frame-reports", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    reports_payload: object = json.loads(args.frame_reports.read_text(encoding="utf-8"))
    if not isinstance(reports_payload, list):
        raise ValueError("frame reports JSON must contain a list")
    metadata_payload: object = json.loads(args.metadata.read_text(encoding="utf-8"))
    metadata = _string_key_mapping(metadata_payload, "metadata JSON")
    cache_hash = write_observation_cache(
        args.output_dir,
        observations_from_frame_reports(reports_payload),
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


def _required(value: Mapping[str, object], field: str, label: str) -> object:
    if field not in value:
        raise ValueError(f"{label} missing required field: {field}")
    return value[field]


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _numeric_list(value: object, *, length: int, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label} must contain {length} finite numbers")
    return [_number(item, label) for item in value]


if __name__ == "__main__":
    raise SystemExit(main())
