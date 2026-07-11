from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    MatchStatus,
    PredictedCrossingEvent,
    SpeedExperimentProfile,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
    build_match_metrics,
)

_OBSERVATION_FIELDS = {
    "frame_index",
    "timestamp_s",
    "tracker_id",
    "class_id",
    "class_name",
    "bbox",
    "detection_confidence",
    "ground_contact_point",
    "world_point",
    "calibration_quality",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def repository_provenance(
    repo_root: Path,
    *,
    config: Mapping[str, Any],
    dataset_paths: Iterable[Path] = (),
    model_path: Path | None = None,
    observation_cache_hash: str | None = None,
    command: str = "",
    random_seed: int = 0,
) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    lock_path = repo_root / "uv.lock"
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "dependency_lock_hash": sha256_file(lock_path) if lock_path.exists() else None,
        "configuration_hash": canonical_hash(dict(config)),
        "dataset_file_hashes": {
            str(path): sha256_file(path) for path in dataset_paths if path.exists()
        },
        "model_weights_hash": (
            sha256_file(model_path) if model_path is not None and model_path.exists() else None
        ),
        "observation_cache_hash": observation_cache_hash,
        "command": command,
        "random_seed": random_seed,
    }


def load_truth_events_csv(path: Path) -> list[SpeedGroundTruthEvent]:
    return [
        SpeedGroundTruthEvent(
            dataset_id=row["dataset_id"],
            clip=row["clip"],
            camera_id=row["camera_id"],
            measurement_id=row["measurement_id"],
            measurement_line=row["measurement_line"],
            lane_id=_optional_text(row.get("lane_id")),
            timestamp_s=_optional_float(row.get("timestamp_s")),
            frame_index=_optional_int(row.get("frame_index")),
            class_name=row.get("class_name") or "vehicle",
            gt_speed_kmh=float(row["gt_speed_kmh"]),
            source=row["source"],
            confidence=float(row.get("confidence") or 1.0),
            frame_start=_optional_int(row.get("frame_start")),
            frame_end=_optional_int(row.get("frame_end")),
            anchor_bbox_xyxy=_optional_bbox(row.get("anchor_bbox_xyxy")),
            eligible_group=_optional_text(row.get("eligible_group")),
        )
        for row in _read_csv(path)
    ]


def load_prediction_events_csv(path: Path) -> list[PredictedCrossingEvent]:
    return [
        PredictedCrossingEvent(
            clip=row["clip"],
            camera_id=row["camera_id"],
            measurement_line=row["measurement_line"],
            tracker_id=int(row["tracker_id"]),
            timestamp_s=float(row["timestamp_s"]),
            frame_index=_optional_int(row.get("frame_index")),
            lane_id=_optional_text(row.get("lane_id")),
            class_name=row.get("class_name") or "vehicle",
            predicted_speed_kmh=float(row["predicted_speed_kmh"]),
            speed_uncertainty_kmh=_optional_float(row.get("speed_uncertainty_kmh")),
            speed_confidence=_optional_float(row.get("speed_confidence")),
            distance_band=_optional_text(row.get("distance_band")),
            occlusion_band=_optional_text(row.get("occlusion_band")),
        )
        for row in _read_csv(path)
    ]


def write_truth_events_csv(path: Path, events: Iterable[SpeedGroundTruthEvent]) -> None:
    _write_csv(path, [_truth_event_row(event) for event in events])


def load_ground_truth_associations_csv(path: Path) -> list[GroundTruthAssociation]:
    associations = [
        GroundTruthAssociation(
            dataset_id=row["dataset_id"],
            clip=row["clip"],
            camera_id=row["camera_id"],
            measurement_id=row["measurement_id"],
            status=AssociationStatus(row["status"]),
            tracker_id=_optional_int(row.get("tracker_id")),
            spatial_compatible=_optional_bool(row.get("spatial_compatible")),
            temporal_overlap_frames=_optional_int(row.get("temporal_overlap_frames")),
            exclusion_reason=_optional_text(row.get("exclusion_reason")),
        )
        for row in _read_csv(path)
    ]
    _reject_duplicate_associations(associations)
    return sorted(associations, key=_association_sort_key)


def write_ground_truth_associations_csv(
    path: Path,
    associations: Iterable[GroundTruthAssociation],
) -> None:
    rows = list(associations)
    _reject_duplicate_associations(rows)
    _write_csv(path, [asdict(item) for item in sorted(rows, key=_association_sort_key)])


def write_observation_cache(
    cache_dir: Path,
    observations: Iterable[Mapping[str, Any]],
    metadata: Mapping[str, Any],
) -> str:
    rows = [dict(row) for row in observations]
    for index, row in enumerate(rows):
        _validate_observation_fields(row, index)
    cache_hash = canonical_hash({"metadata": dict(metadata), "observations": rows})
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / "observations.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    _write_json(
        cache_dir / "cache_manifest.json",
        {**dict(metadata), "observation_cache_hash": cache_hash, "count": len(rows)},
    )
    return cache_hash


def load_observation_cache(cache_dir: Path) -> tuple[list[dict[str, Any]], str]:
    manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (cache_dir / "observations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"observation {index} must be a JSON object")
        _validate_observation_fields(row, index)
    metadata = {
        key: value
        for key, value in manifest.items()
        if key not in {"observation_cache_hash", "count"}
    }
    actual = canonical_hash({"metadata": metadata, "observations": rows})
    expected = str(manifest.get("observation_cache_hash") or "")
    if actual != expected or len(rows) != int(manifest.get("count", -1)):
        raise ValueError("observation cache integrity check failed")
    return rows, actual


def write_evidence_run(
    run_dir: Path,
    *,
    truth_events: Iterable[SpeedGroundTruthEvent],
    matches: Iterable[SpeedGroundTruthMatch],
    profile: SpeedExperimentProfile,
    provenance: Mapping[str, Any],
    matching_sensitivity: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    truths = list(truth_events)
    match_rows = list(matches)
    run_dir.mkdir(parents=True, exist_ok=False)
    write_truth_events_csv(run_dir / "truth_events.csv", truths)
    _write_csv(run_dir / "match_results.csv", [asdict(item) for item in match_rows])
    _write_json(run_dir / "metrics.json", build_match_metrics(match_rows))
    _write_csv(run_dir / "stratified_metrics.csv", _stratified_metrics(match_rows))
    _write_csv(
        run_dir / "exclusions.csv",
        [asdict(item) for item in match_rows if item.status is not MatchStatus.MATCHED],
    )
    _write_json(
        run_dir / "ablation.json",
        {"profile": profile.name, "metrics": build_match_metrics(match_rows)},
    )
    output_names = [
        "truth_events.csv",
        "match_results.csv",
        "metrics.json",
        "stratified_metrics.csv",
        "exclusions.csv",
        "ablation.json",
    ]
    if matching_sensitivity is not None:
        _write_json(run_dir / "matching_sensitivity.json", matching_sensitivity)
        output_names.append("matching_sensitivity.json")
    manifest = {
        "run_id": str(provenance.get("run_id") or run_dir.name),
        "created_at": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "experiment_profile": profile.name,
        "output_file_hashes": {name: sha256_file(run_dir / name) for name in output_names},
        **dict(provenance),
    }
    _write_json(run_dir / "manifest.json", manifest)
    return manifest


def verify_run(
    run_dir: Path,
    *,
    require_clean: bool = False,
    require_final: bool = False,
) -> list[str]:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return ["missing manifest.json"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if (require_clean or require_final) and manifest.get("git_dirty") is not False:
        errors.append("final run requires git_dirty=false")
    hashes = manifest.get("output_file_hashes")
    if not isinstance(hashes, dict):
        return errors + ["manifest has no output_file_hashes"]
    for name, expected in sorted(hashes.items()):
        path = run_dir / name
        if not path.exists():
            errors.append(f"missing output: {name}")
        elif sha256_file(path) != expected:
            errors.append(f"hash mismatch: {name}")
    if require_final and (run_dir / "metrics.json").exists():
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        if metrics.get("proxy_only"):
            errors.append("final run cannot use proxy ground truth")
        if int(metrics.get("matched_count") or 0) < 300:
            errors.append("final run requires at least 300 matched events")
        stratified_rows = _read_csv(run_dir / "stratified_metrics.csv")
        camera_rows = [row for row in stratified_rows if row.get("dimension") == "camera_id"]
        location_rows = [row for row in stratified_rows if row.get("dimension") == "location_id"]
        if len(location_rows) < 3:
            errors.append("final run requires at least 3 locations")
        if len(camera_rows) < 9:
            errors.append("final run requires at least 9 cameras")
        low_sample_cameras = [
            row.get("value", "unknown")
            for row in camera_rows
            if int(float(row.get("matched_count") or 0)) < 20
        ]
        if low_sample_cameras:
            errors.append(
                "final run requires 20 matches per camera: " + ", ".join(low_sample_cameras)
            )
    return errors


def export_thesis_results(run_dir: Path) -> None:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("proxy_only") or not metrics.get("matched_count"):
        raise ValueError("thesis results require matched independent ground truth")
    tables = run_dir / "tables"
    figures = run_dir / "figures"
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    table = (
        "\\begin{tabular}{rrrrr}\n"
        "N & MAE & RMSE & Median AE & P95 AE \\\\\n\n"
        "\\hline\n"
        f"{metrics['matched_count']} & {metrics['speed_mae_kmh']:.3f} & "
        f"{metrics['speed_rmse_kmh']:.3f} & {metrics['speed_median_ae_kmh']:.3f} & "
        f"{metrics['speed_p95_ae_kmh']:.3f} \\\\\n\n"
        "\\end{tabular}\n"
    )
    (tables / "speed_results.tex").write_text(table, encoding="utf-8")

    import matplotlib.pyplot as plt

    labels = ["MAE", "RMSE", "Median AE", "P95 AE"]
    values = [
        metrics["speed_mae_kmh"],
        metrics["speed_rmse_kmh"],
        metrics["speed_median_ae_kmh"],
        metrics["speed_p95_ae_kmh"],
    ]
    figure, axis = plt.subplots(figsize=(6.4, 3.6))
    axis.bar(labels, values, color="#315b7d")
    axis.set_ylabel("Speed error (km/h)")
    axis.set_title(f"Speed evidence run {run_dir.name}")
    figure.tight_layout()
    figure.savefig(figures / "speed_error_summary.png", dpi=180)
    plt.close(figure)


def aggregate_ablation_runs(run_dirs: Iterable[Path], output_dir: Path) -> None:
    order = {
        name: index
        for index, name in enumerate(("baseline_regression", "kalman", "adaptive_fusion", "full"))
    }
    rows: list[dict[str, Any]] = []
    cache_hashes: set[str] = set()
    dataset_hashes: set[str] = set()
    model_hashes: set[str] = set()
    for run_dir in run_dirs:
        errors = verify_run(run_dir)
        if errors:
            raise ValueError(f"invalid evidence run {run_dir}: {'; '.join(errors)}")
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        cache_hash = manifest.get("observation_cache_hash")
        if not cache_hash:
            raise ValueError(f"run has no observation cache hash: {run_dir}")
        cache_hashes.add(str(cache_hash))
        dataset_hashes.add(canonical_hash(manifest.get("dataset_file_hashes")))
        model_hashes.add(str(manifest.get("model_weights_hash")))
        rows.append({"profile": manifest["experiment_profile"], **metrics})
    if {str(row["profile"]) for row in rows} != set(order):
        raise ValueError("ablation export requires all four fixed profiles exactly once")
    if len(cache_hashes) != 1:
        raise ValueError("ablation runs must share one observation cache hash")
    if len(dataset_hashes) != 1 or len(model_hashes) != 1:
        raise ValueError("ablation runs must share dataset and model hashes")
    rows.sort(key=lambda row: order.get(str(row["profile"]), 99))
    output_dir.mkdir(parents=True, exist_ok=False)
    tables = output_dir / "tables"
    figures = output_dir / "figures"
    tables.mkdir()
    figures.mkdir()
    _write_json(
        output_dir / "ablation.json",
        {"observation_cache_hash": next(iter(cache_hashes)), "runs": rows},
    )
    lines = [
        "\\begin{tabular}{lrrr}",
        "Profile & N & MAE & RMSE \\\\",
        "\\hline",
    ]
    lines.extend(
        f"{row['profile']} & {row['matched_count']} & {row['speed_mae_kmh']:.3f} & "
        f"{row['speed_rmse_kmh']:.3f} \\\\"
        for row in rows
    )
    lines.append("\\end{tabular}")
    (tables / "ablation_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    positions = range(len(rows))
    axis.bar(
        [position - 0.2 for position in positions],
        [row["speed_mae_kmh"] for row in rows],
        width=0.4,
        label="MAE",
    )
    axis.bar(
        [position + 0.2 for position in positions],
        [row["speed_rmse_kmh"] for row in rows],
        width=0.4,
        label="RMSE",
    )
    axis.set_xticks(list(positions), [str(row["profile"]) for row in rows], rotation=15)
    axis.set_ylabel("Speed error (km/h)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(figures / "ablation_error.png", dpi=180)
    plt.close(figure)


def _stratified_metrics(matches: list[SpeedGroundTruthMatch]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dimensions = {
        "location_id": lambda item: item.camera_id.rsplit("_", 1)[0],
        "camera_id": lambda item: item.camera_id,
        "class_name": lambda item: item.class_name or "unknown",
        "speed_band": _speed_band,
        "distance_band": lambda item: item.distance_band or "unknown",
        "occlusion_band": lambda item: item.occlusion_band or "unknown",
        "eligible_group": lambda item: item.eligible_group or "unassigned",
    }
    for dimension, getter in dimensions.items():
        groups: dict[str, list[SpeedGroundTruthMatch]] = {}
        for item in matches:
            groups.setdefault(getter(item), []).append(item)
        for value, group in sorted(groups.items()):
            rows.append({"dimension": dimension, "value": value, **build_match_metrics(group)})
    return rows


def _speed_band(item: SpeedGroundTruthMatch) -> str:
    if item.gt_speed_kmh is None:
        return "unknown"
    if item.gt_speed_kmh < 30.0:
        return "low_lt_30"
    return "medium_30_60" if item.gt_speed_kmh < 60.0 else "high_ge_60"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _truth_event_row(event: SpeedGroundTruthEvent) -> dict[str, Any]:
    row = asdict(event)
    row["anchor_bbox_xyxy"] = (
        json.dumps(event.anchor_bbox_xyxy, separators=(",", ":"))
        if event.anchor_bbox_xyxy is not None
        else None
    )
    return row


def _association_sort_key(item: GroundTruthAssociation) -> tuple[str, str, str, str]:
    return item.dataset_id, item.clip, item.camera_id, item.measurement_id


def _reject_duplicate_associations(associations: Iterable[GroundTruthAssociation]) -> None:
    seen: set[tuple[str, str, str, str]] = set()
    for association in associations:
        key = _association_sort_key(association)
        if key in seen:
            raise ValueError("duplicate association key: " + "/".join(key))
        seen.add(key)


def _validate_observation_fields(row: Mapping[str, Any], index: int) -> None:
    missing = sorted(_OBSERVATION_FIELDS - row.keys())
    unexpected = sorted(row.keys() - _OBSERVATION_FIELDS)
    if not missing and not unexpected:
        return
    details: list[str] = []
    if missing:
        details.append("missing: " + ", ".join(missing))
    if unexpected:
        details.append("unexpected: " + ", ".join(unexpected))
    raise ValueError(f"observation {index} field mismatch: {'; '.join(details)}")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _optional_text(value: str | None) -> str | None:
    return value if value not in {None, "", "None"} else None


def _optional_float(value: str | None) -> float | None:
    return float(value) if value not in {None, "", "None"} else None


def _optional_int(value: str | None) -> int | None:
    return int(value) if value not in {None, "", "None"} else None


def _optional_bool(value: str | None) -> bool | None:
    if value in {None, "", "None"}:
        return None
    normalized = value.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean value: {value}")


def _optional_bbox(value: str | None) -> tuple[float, float, float, float] | None:
    if value in {None, "", "None"}:
        return None
    parsed = json.loads(value)
    if not isinstance(parsed, list) or len(parsed) != 4:
        raise ValueError("anchor_bbox_xyxy must be a JSON array with four coordinates")
    return float(parsed[0]), float(parsed[1]), float(parsed[2]), float(parsed[3])
