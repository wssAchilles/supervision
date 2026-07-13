from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    MatchStatus,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
)
from ops.evidence import core as core_module
from ops.evidence import run_speed_benchmark
from ops.evidence import verify_run as verify_run_command
from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    sha256_file,
    verify_run,
    write_ground_truth_associations_csv,
    write_observation_cache,
    write_truth_events_csv,
)


def test_interval_runner_consumes_frozen_association_without_crossing_time(
    tmp_path: Path,
) -> None:
    truth_path, association_path, cache_dir = _interval_inputs(tmp_path)
    output_root = tmp_path / "outputs"

    run_dir = run_speed_benchmark._run(
        [
            "--truth-events",
            str(truth_path),
            "--observation-cache",
            str(cache_dir),
            "--association-file",
            str(association_path),
            "--profile",
            "baseline_regression",
            "--output-root",
            str(output_root),
        ]
    )

    with (run_dir / "match_results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["status"] == "matched"
    assert float(rows[0]["predicted_speed_kmh"]) == pytest.approx(36.0)
    assert rows[0]["truth_crossing_time_s"] == ""
    assert rows[0]["predicted_crossing_time_s"] == ""
    assert rows[0]["time_delta_s"] == ""
    assert not (run_dir / "matching_sensitivity.json").exists()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["association_hash"] == association_artifact_hash(association_path)
    assert set(manifest["dataset_file_hashes"]) >= {
        str(association_path),
        str(association_path.with_name(f"{association_path.name}.manifest.json")),
        str(association_path.with_name(f"{association_path.name}.complete.json")),
    }
    cache_manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    assert manifest["observation_cache_hash"] == cache_manifest["observation_cache_hash"]
    expected_configuration = _interval_configuration()
    assert manifest["configuration"] == expected_configuration
    assert manifest["configuration_hash"] == canonical_hash(expected_configuration)
    assert verify_run(run_dir) == []


def test_interval_runner_rejects_wrong_association_coverage_before_output(
    tmp_path: Path,
) -> None:
    truth_path, association_path, cache_dir = _interval_inputs(
        tmp_path,
        association_measurement_id="extra-truth",
    )
    output_root = tmp_path / "outputs"

    with pytest.raises(ValueError, match="association coverage"):
        run_speed_benchmark._run(
            [
                "--truth-events",
                str(truth_path),
                "--observation-cache",
                str(cache_dir),
                "--association-file",
                str(association_path),
                "--profile",
                "baseline_regression",
                "--output-root",
                str(output_root),
            ]
        )

    assert not output_root.exists()


def test_interval_runner_rejects_association_from_different_cache(tmp_path: Path) -> None:
    truth_path, association_path, cache_dir = _interval_inputs(
        tmp_path,
        association_cache_hash="f" * 64,
    )
    output_root = tmp_path / "outputs"

    with pytest.raises(ValueError, match="association observation cache hash mismatch"):
        run_speed_benchmark._run(
            [
                "--truth-events",
                str(truth_path),
                "--observation-cache",
                str(cache_dir),
                "--association-file",
                str(association_path),
                "--profile",
                "baseline_regression",
                "--output-root",
                str(output_root),
            ]
        )

    assert not output_root.exists()


def test_interval_runner_rejects_cache_hash_changed_after_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed_hash = "f" * 64
    truth_path, association_path, cache_dir = _interval_inputs(
        tmp_path,
        association_cache_hash=changed_hash,
    )
    output_root = tmp_path / "outputs"
    observations, _ = run_speed_benchmark.load_observation_cache(cache_dir)
    changed_manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    changed_manifest["observation_cache_hash"] = changed_hash
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_observation_cache_manifest",
        lambda _: changed_manifest,
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "load_observation_cache",
        lambda _: (observations, changed_hash),
    )

    with pytest.raises(ValueError, match="observation cache hash changed after preflight"):
        run_speed_benchmark._run(
            [
                "--truth-events",
                str(truth_path),
                "--observation-cache",
                str(cache_dir),
                "--association-file",
                str(association_path),
                "--profile",
                "baseline_regression",
                "--output-root",
                str(output_root),
            ]
        )

    assert not output_root.exists()


def test_formal_interval_manifest_hashes_the_payload_used_for_model_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, _, _, _, _ = _formal_interval_inputs(tmp_path, monkeypatch)
    cache_dir = Path(argv[argv.index("--observation-cache") + 1])
    manifest_path = cache_dir / "cache_manifest.json"
    original_bytes = manifest_path.read_bytes()
    replacement = json.loads(original_bytes)
    replacement["model_hash"] = "f" * 64
    replacement["detector_config"]["model_name"] = "replacement.pt"
    replacement_bytes = json.dumps(replacement, sort_keys=True).encode()
    captured_provenance: dict[str, object] = {}

    def provenance(*args: object, **kwargs: object) -> dict[str, object]:
        if kwargs.get("include_asset_hashes") is False:
            return {"git_commit": "abc123", "git_dirty": False}
        manifest_path.write_bytes(replacement_bytes)
        result = core_module.repository_provenance(*args, **kwargs)
        result["model_name"] = "fixture.pt"
        result["model_weights_hash"] = "e" * 64
        captured_provenance.update(result)
        return result

    def stop_after_model_binding(_path: Path) -> str:
        raise RuntimeError("model binding passed")

    monkeypatch.setattr(run_speed_benchmark, "repository_provenance", provenance)
    monkeypatch.setattr(
        run_speed_benchmark,
        "association_artifact_hash",
        stop_after_model_binding,
    )

    with pytest.raises(RuntimeError, match="model binding passed"):
        run_speed_benchmark._run(argv)

    dataset_hashes = captured_provenance["dataset_file_hashes"]
    assert isinstance(dataset_hashes, dict)
    assert dataset_hashes[str(manifest_path)] == hashlib.sha256(original_bytes).hexdigest()


def test_interval_runner_rejects_association_changed_after_consumption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    truth_path, association_path, cache_dir = _interval_inputs(tmp_path)
    output_root = tmp_path / "outputs"
    sidecar_path = association_path.with_name(f"{association_path.name}.manifest.json")
    original_load = run_speed_benchmark.load_ground_truth_associations_csv

    def load_then_change(path: Path):
        associations = original_load(path)
        sidecar_path.write_text(
            sidecar_path.read_text(encoding="utf-8") + "\n",
            encoding="utf-8",
        )
        return associations

    monkeypatch.setattr(
        run_speed_benchmark,
        "load_ground_truth_associations_csv",
        load_then_change,
    )

    with pytest.raises(ValueError, match="association artifact changed after preflight"):
        run_speed_benchmark._run(
            [
                "--truth-events",
                str(truth_path),
                "--observation-cache",
                str(cache_dir),
                "--association-file",
                str(association_path),
                "--profile",
                "baseline_regression",
                "--output-root",
                str(output_root),
            ]
        )

    assert not output_root.exists()


def test_interval_runner_rejects_cache_identity_that_differs_from_truth(
    tmp_path: Path,
) -> None:
    truth_path, association_path, cache_dir = _interval_inputs(
        tmp_path,
        cache_clip="other.mp4",
    )
    output_root = tmp_path / "outputs"

    with pytest.raises(ValueError, match="observation cache identity differs from interval truth"):
        run_speed_benchmark._run(
            [
                "--truth-events",
                str(truth_path),
                "--observation-cache",
                str(cache_dir),
                "--association-file",
                str(association_path),
                "--profile",
                "baseline_regression",
                "--output-root",
                str(output_root),
            ]
        )

    assert not output_root.exists()


@pytest.mark.parametrize(
    ("association_clip", "cache_clip", "association_cache_hash", "message"),
    [
        (
            "other.mp4",
            "set01.mp4",
            None,
            "association identity differs from interval truth",
        ),
        (
            "set01.mp4",
            "other.mp4",
            None,
            "observation cache identity differs from interval truth",
        ),
        (
            "set01.mp4",
            "set01.mp4",
            "f" * 64,
            "association observation cache hash mismatch",
        ),
    ],
)
def test_formal_interval_runner_rejects_source_mismatch_before_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    association_clip: str,
    cache_clip: str,
    association_cache_hash: str | None,
    message: str,
) -> None:
    argv, output_root, _, _, _ = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
        association_clip=association_clip,
        cache_clip=cache_clip,
        association_cache_hash=association_cache_hash,
    )
    monkeypatch.setattr(
        run_speed_benchmark,
        "replay_observations",
        lambda *args, **kwargs: pytest.fail("replay must not run for mismatched sources"),
    )

    with pytest.raises(ValueError, match=message):
        run_speed_benchmark._run(argv)

    assert not output_root.exists()


def test_formal_interval_finalize_rejects_invalid_match_semantics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, output_root, _, _, _ = _formal_interval_inputs(tmp_path, monkeypatch)
    original_build = run_speed_benchmark.build_interval_matches

    def invalid_matches(*args: object, **kwargs: object):
        return [
            replace(match, predicted_frame_index=99) for match in original_build(*args, **kwargs)
        ]

    monkeypatch.setattr(run_speed_benchmark, "build_interval_matches", invalid_matches)

    with pytest.raises(SystemExit, match="formal interval matches cannot contain predicted frames"):
        run_speed_benchmark._run(argv)

    run_dirs = list(output_root.iterdir())
    assert len(run_dirs) == 1
    manifest = json.loads((run_dirs[0] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["formal_status"] == "invalid"
    assert (
        "formal interval matches cannot contain predicted frames"
        in manifest["formal_verification_errors"]
    )


def test_verify_cli_rejects_finalized_interval_without_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
    )
    run_dir = run_speed_benchmark._run(argv)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("configuration")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit, match="formal run requires configuration mapping"):
        verify_run_command.main(
            _formal_verify_argv(
                run_dir,
                protocol_path,
                association_path,
                statistics_path,
            )
        )


def test_verify_cli_rejects_finalized_interval_truth_without_window_anchor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
    )
    run_dir = run_speed_benchmark._run(argv)
    truth_path = run_dir / "truth_events.csv"
    with truth_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for field_name in ("frame_start", "frame_end", "anchor_bbox_xyxy"):
        rows[0][field_name] = ""
    with truth_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _reanchor_run_output(run_dir, truth_path)

    with pytest.raises(SystemExit, match="formal interval truth requires a valid window anchor"):
        verify_run_command.main(
            _formal_verify_argv(
                run_dir,
                protocol_path,
                association_path,
                statistics_path,
            )
        )


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        (
            "predicted_crossing_time_s",
            "1.0",
            "formal interval matches cannot contain crossing times",
        ),
        (
            "predicted_frame_index",
            "99",
            "formal interval matches cannot contain predicted frames",
        ),
        (
            "status",
            "unmatched_prediction",
            "formal interval matches cannot contain unmatched predictions",
        ),
    ],
)
def test_verify_cli_rejects_finalized_interval_match_point_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    value: str,
    message: str,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
    )
    run_dir = run_speed_benchmark._run(argv)
    match_path = run_dir / "match_results.csv"
    with match_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0][field_name] = value
    with match_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _reanchor_run_output(run_dir, match_path)

    with pytest.raises(SystemExit, match=message):
        verify_run_command.main(
            _formal_verify_argv(
                run_dir,
                protocol_path,
                association_path,
                statistics_path,
            )
        )


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        (
            "predicted_speed_kmh",
            "999.0",
            "formal interval metrics differ from match_results.csv",
        ),
        (
            "tracker_id",
            "999",
            "formal interval match tracker differs from frozen association",
        ),
        (
            "status",
            "ambiguous",
            "formal interval match status differs from frozen association",
        ),
    ],
)
def test_verify_cli_rejects_reanchored_interval_match_semantic_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    value: str,
    message: str,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
    )
    run_dir = run_speed_benchmark._run(argv)
    match_path = run_dir / "match_results.csv"
    with match_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0][field_name] = value
    with match_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _reanchor_run_output(run_dir, match_path)

    with pytest.raises(SystemExit, match=message):
        verify_run_command.main(
            _formal_verify_argv(
                run_dir,
                protocol_path,
                association_path,
                statistics_path,
            )
        )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("duplicate", "formal interval match_results.csv has duplicate match measurement_id"),
        ("missing", "formal interval match_results.csv is missing truth rows"),
        ("extra", "formal interval match_results.csv has unknown truth rows"),
    ],
)
@pytest.mark.parametrize("dataset_split", ["dev", "validation"])
def test_nonfinal_split_verify_rejects_reanchored_interval_match_set_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
    message: str,
    dataset_split: str,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
        dataset_split=dataset_split,
    )
    run_dir = run_speed_benchmark._run(argv)
    match_path = run_dir / "match_results.csv"
    with match_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fieldnames = list(rows[0])
    if tamper == "duplicate":
        rows.append(dict(rows[0]))
    elif tamper == "missing":
        rows.clear()
    else:
        extra = dict(rows[0])
        extra["measurement_id"] = "unknown-truth"
        rows.append(extra)
    with match_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    _reanchor_run_output(run_dir, match_path)

    with pytest.raises(SystemExit, match=message):
        verify_run_command.main(
            _formal_verify_argv(
                run_dir,
                protocol_path,
                association_path,
                statistics_path,
                require_final=False,
            )
        )


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("gt_speed_kmh", "999.0", "match gt_speed_kmh differs from truth"),
        ("measurement_line", "other", "match measurement_line differs from truth"),
        ("eligible_group", "Other", "match eligible_group differs from truth"),
        ("class_name", "truck", "match class_name differs from truth"),
        ("lane_id", "other", "match lane_id differs from truth"),
    ],
)
@pytest.mark.parametrize("dataset_split", ["dev", "validation"])
def test_nonfinal_interval_rejects_reanchored_truth_field_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field_name: str,
    value: str,
    message: str,
    dataset_split: str,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
        dataset_split=dataset_split,
    )
    run_dir = run_speed_benchmark._run(argv)
    match_path = run_dir / "match_results.csv"
    with match_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0][field_name] = value
    with match_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            core_module.build_match_metrics(core_module.load_match_results_csv(match_path))
        ),
        encoding="utf-8",
    )
    _reanchor_run_output(run_dir, match_path)
    _reanchor_run_output(run_dir, metrics_path)

    with pytest.raises(SystemExit, match=message):
        verify_run_command.main(
            _formal_verify_argv(
                run_dir,
                protocol_path,
                association_path,
                statistics_path,
                require_final=False,
            )
        )


def test_verify_cli_rejects_finalized_interval_matching_sensitivity_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
    )
    run_dir = run_speed_benchmark._run(argv)
    sensitivity_path = run_dir / "matching_sensitivity.json"
    sensitivity_path.write_text("{}\n", encoding="utf-8")
    _reanchor_run_output(run_dir, sensitivity_path)

    with pytest.raises(
        SystemExit,
        match="formal interval run cannot contain matching_sensitivity.json",
    ):
        verify_run_command.main(
            _formal_verify_argv(
                run_dir,
                protocol_path,
                association_path,
                statistics_path,
            )
        )


def test_verify_cli_rejects_finalized_interval_exclusion_point_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
    )
    run_dir = run_speed_benchmark._run(argv)
    with (run_dir / "match_results.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    row["status"] = "unmatched_prediction"
    row["predicted_frame_index"] = "99"
    exclusions_path = run_dir / "exclusions.csv"
    with exclusions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    _reanchor_run_output(run_dir, exclusions_path)

    with pytest.raises(
        SystemExit,
        match="formal interval exclusions cannot contain unmatched predictions",
    ):
        verify_run_command.main(
            _formal_verify_argv(
                run_dir,
                protocol_path,
                association_path,
                statistics_path,
            )
        )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("cache_hash", "formal interval association cache hash differs from run"),
        ("missing_sidecar", "formal interval run requires association manifest"),
        ("missing_completion", "missing completion marker"),
        ("identity", "formal interval association identity differs from truth"),
        ("coverage", "association coverage mismatch"),
        ("duplicate_tracker", "duplicate associated tracker_id"),
    ],
)
def test_verify_cli_rejects_reanchored_interval_association_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
    message: str,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
    )
    run_dir = run_speed_benchmark._run(argv)
    verify_argv = _formal_verify_argv(
        run_dir,
        protocol_path,
        association_path,
        statistics_path,
    )
    if tamper == "cache_hash":
        assert verify_run_command.main(verify_argv) is None
    sidecar_path = association_path.with_name(f"{association_path.name}.manifest.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if tamper == "missing_sidecar":
        sidecar_path.unlink()
        association_hash = sha256_file(association_path)
    elif tamper == "missing_completion":
        association_path.with_name(f"{association_path.name}.complete.json").unlink()
        association_hash = canonical_hash(
            {
                "association_csv_sha256": sha256_file(association_path),
                "association_manifest_sha256": sha256_file(sidecar_path),
            }
        )
    elif tamper == "cache_hash":
        sidecar["observation_cache_hash"] = "f" * 64
        sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
        _reseal_association_artifact(association_path)
        association_hash = association_artifact_hash(association_path)
    elif tamper == "identity":
        sidecar["clip"] = "other.mp4"
        sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
        _reseal_association_artifact(association_path)
        association_hash = association_artifact_hash(association_path)
    else:
        with association_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if tamper == "coverage":
            rows[0]["measurement_id"] = "other-truth"
        else:
            duplicate = dict(rows[0])
            duplicate["measurement_id"] = "other-truth"
            rows.append(duplicate)
        with association_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        sidecar["association_csv_sha256"] = sha256_file(association_path)
        sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
        _reseal_association_artifact(association_path)
        association_hash = association_artifact_hash(association_path)
    _reanchor_formal_association(
        run_dir,
        protocol_path,
        association_hash,
    )

    with pytest.raises(SystemExit, match=message):
        verify_run_command.main(verify_argv)


def test_verify_cli_accepts_dataset_runner_hash_maps_for_one_clip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
        dataset_split="validation",
    )
    run_dir = run_speed_benchmark._run(argv)
    _promote_to_dataset_hash_maps(run_dir, protocol_path)

    verify_run_command.main(
        _formal_verify_argv(
            run_dir,
            protocol_path,
            association_path,
            statistics_path,
            require_final=False,
        )
    )


def test_verify_cli_rejects_per_clip_association_hash_reanchored_behind_scalar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
        dataset_split="validation",
    )
    run_dir = run_speed_benchmark._run(argv)
    manifest = _promote_to_dataset_hash_maps(run_dir, protocol_path)
    sidecar_path = association_path.with_name(f"{association_path.name}.manifest.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    _reseal_association_artifact(association_path)
    manifest["association_hashes"]["set01.mp4"] = association_artifact_hash(
        association_path
    )
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit, match="association_hash differs from association_hashes"):
        verify_run_command.main(
            _formal_verify_argv(
                run_dir,
                protocol_path,
                association_path,
                statistics_path,
                require_final=False,
            )
        )


def test_verify_cli_rejects_per_clip_cache_hash_reanchored_behind_scalar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv, _, association_path, protocol_path, statistics_path = _formal_interval_inputs(
        tmp_path,
        monkeypatch,
        dataset_split="validation",
    )
    run_dir = run_speed_benchmark._run(argv)
    manifest = _promote_to_dataset_hash_maps(run_dir, protocol_path)
    sidecar_path = association_path.with_name(f"{association_path.name}.manifest.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["observation_cache_hash"] = "f" * 64
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    _reseal_association_artifact(association_path)
    old_association_hash = manifest["association_hash"]
    manifest["association_hashes"]["set01.mp4"] = association_artifact_hash(
        association_path
    )
    manifest["association_hash"] = canonical_hash(manifest["association_hashes"])
    manifest["observation_cache_hashes"]["set01.mp4"] = "f" * 64
    protocol_path.write_text(
        protocol_path.read_text(encoding="utf-8").replace(
            f"association_hash: {old_association_hash}",
            f"association_hash: {manifest['association_hash']}",
        ),
        encoding="utf-8",
    )
    manifest["formal_protocol_hash"] = sha256_file(protocol_path)
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit, match="observation_cache_hash differs from"):
        verify_run_command.main(
            _formal_verify_argv(
                run_dir,
                protocol_path,
                association_path,
                statistics_path,
                require_final=False,
            )
        )


def test_frozen_association_allows_profile_speed_rejection() -> None:
    truth = SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="set03.mp4",
        camera_id="utfpr_set03",
        measurement_id="truth-1",
        measurement_line="utfpr_annotation_window",
        frame_index=5,
        frame_start=0,
        frame_end=10,
        anchor_bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        class_name="vehicle",
        lane_id="1",
        gt_speed_kmh=36.0,
        source="utfpr_inductive_loop",
        eligible_group="Set03",
    )
    association = GroundTruthAssociation(
        dataset_id=truth.dataset_id,
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_id=truth.measurement_id,
        status=AssociationStatus.ASSOCIATED,
        tracker_id=7,
        spatial_compatible=True,
        temporal_overlap_frames=11,
    )
    match = SpeedGroundTruthMatch(
        run_id="fixture",
        status=MatchStatus.UNMATCHED_TRUTH,
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_line=truth.measurement_line,
        measurement_id=truth.measurement_id,
        tracker_id=7,
        gt_speed_kmh=truth.gt_speed_kmh,
        class_name=truth.class_name,
        lane_id=truth.lane_id,
        truth_frame_index=truth.frame_index,
        exclusion_reason="no_valid_speed_in_window",
        eligible_group=truth.eligible_group,
    )

    assert verify_run_command._verify_interval_match_associations(
        [truth],
        {
            (truth.dataset_id, truth.clip, truth.camera_id, truth.measurement_id): association,
        },
        [match],
    ) == []


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("predicted_speed_kmh", 99.0),
        ("speed_uncertainty_kmh", 1.0),
        ("speed_confidence", 0.9),
    ],
)
def test_frozen_association_rejects_profile_rejection_with_prediction(
    field_name: str,
    value: float,
) -> None:
    truth = SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="set03.mp4",
        camera_id="utfpr_set03",
        measurement_id="truth-1",
        measurement_line="utfpr_annotation_window",
        frame_index=5,
        frame_start=0,
        frame_end=10,
        anchor_bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        class_name="vehicle",
        lane_id="1",
        gt_speed_kmh=36.0,
        source="utfpr_inductive_loop",
        eligible_group="Set03",
    )
    association = GroundTruthAssociation(
        dataset_id=truth.dataset_id,
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_id=truth.measurement_id,
        status=AssociationStatus.ASSOCIATED,
        tracker_id=7,
        spatial_compatible=True,
        temporal_overlap_frames=11,
    )
    match = SpeedGroundTruthMatch(
        run_id="fixture",
        status=MatchStatus.UNMATCHED_TRUTH,
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_line=truth.measurement_line,
        measurement_id=truth.measurement_id,
        tracker_id=7,
        gt_speed_kmh=truth.gt_speed_kmh,
        class_name=truth.class_name,
        lane_id=truth.lane_id,
        truth_frame_index=truth.frame_index,
        exclusion_reason="no_valid_speed_in_window",
        eligible_group=truth.eligible_group,
        **{field_name: value},
    )

    assert verify_run_command._verify_interval_match_associations(
        [truth],
        {
            (truth.dataset_id, truth.clip, truth.camera_id, truth.measurement_id): association,
        },
        [match],
    ) == ["formal interval profile rejection contains a prediction"]


def _interval_inputs(
    tmp_path: Path,
    *,
    association_measurement_id: str = "truth-interval",
    association_cache_hash: str | None = None,
    association_clip: str = "set01.mp4",
    cache_clip: str = "set01.mp4",
) -> tuple[Path, Path, Path]:
    truth = SpeedGroundTruthEvent(
        dataset_id="utfpr",
        clip="set01.mp4",
        camera_id="utfpr_set01",
        measurement_id="truth-interval",
        measurement_line="utfpr_annotation_window",
        frame_index=5,
        frame_start=0,
        frame_end=10,
        anchor_bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
        class_name="vehicle",
        lane_id="1",
        gt_speed_kmh=36.0,
        source="utfpr_inductive_loop",
        eligible_group="Set01",
    )
    truth_path = tmp_path / "truth.csv"
    write_truth_events_csv(truth_path, [truth])
    cache_dir = tmp_path / "cache"
    observations = [
        {
            "frame_index": frame_index,
            "timestamp_s": frame_index / 10.0,
            "tracker_id": 7,
            "class_id": 2,
            "class_name": "car",
            "bbox": [frame_index - 0.5, -1.0, frame_index + 0.5, 0.0],
            "detection_confidence": 0.9,
            "ground_contact_point": [float(frame_index), 0.0],
            "world_point": [float(frame_index), 0.0],
            "calibration_quality": 0.9,
        }
        for frame_index in range(11)
    ]
    cache_hash = write_observation_cache(
        cache_dir,
        observations,
        {
            "dataset_id": "utfpr",
            "clip": cache_clip,
            "camera_id": "utfpr_set01",
            "model_hash": "e" * 64,
            "detector_config": {"model_name": "fixture.pt"},
            "pilot_only": False,
            "metric_speed_admitted": True,
            "calibration_trusted": True,
            "calibration_mode": "metric_homography",
            "calibration_source": "video_manual_preset",
        },
    )
    association_path = tmp_path / "associations.csv"
    write_ground_truth_associations_csv(
        association_path,
        [
            GroundTruthAssociation(
                dataset_id="utfpr",
                clip=association_clip,
                camera_id="utfpr_set01",
                measurement_id=association_measurement_id,
                status=AssociationStatus.ASSOCIATED,
                tracker_id=7,
                spatial_compatible=True,
                temporal_overlap_frames=11,
            )
        ],
        observation_cache_hash=association_cache_hash or cache_hash,
    )
    return truth_path, association_path, cache_dir


def _formal_interval_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    association_cache_hash: str | None = None,
    association_clip: str = "set01.mp4",
    cache_clip: str = "set01.mp4",
    dataset_split: str = "test",
) -> tuple[list[str], Path, Path, Path, Path]:
    truth_path, association_path, cache_dir = _interval_inputs(
        tmp_path,
        association_cache_hash=association_cache_hash,
        association_clip=association_clip,
        cache_clip=cache_clip,
    )
    configuration_hash = canonical_hash(_interval_configuration())
    cache_manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    statistics_path = tmp_path / "statistics.yaml"
    statistics_path.write_bytes(b"statistics")
    protocol_path = tmp_path / "formal.yaml"
    protocol_path.write_text(
        f"""
schema_version: 1
protocol_id: fixture_test_v1
dataset_split: {dataset_split}
configuration_hash: {configuration_hash}
association_hash: {association_artifact_hash(association_path)}
statistical_protocol_hash: {sha256_file(statistics_path)}
parameters_frozen: true
test_access_authorized: true
acceptance_policy:
  policy_id: fixture_policy_v1
  minimum_matches: 1
  minimum_groups: {{}}
  minimum_matches_per_group: {{}}
  required_group_values: {{}}
  expected_eligible_truth_by_group: {{}}
  require_clean: true
  reject_proxy_ground_truth: true
""".strip(),
        encoding="utf-8",
    )
    output_root = tmp_path / "outputs"

    def provenance(*args: object, **kwargs: object) -> dict[str, object]:
        return {
            "git_commit": "abc123",
            "git_dirty": False,
            "dependency_lock_hash": "d" * 64,
            "model_name": "fixture.pt",
            "model_weights_hash": "e" * 64,
            "dataset_file_hashes": {"truth.csv": "1" * 64},
            "configuration_hash": configuration_hash,
            "observation_cache_hash": cache_manifest["observation_cache_hash"],
            "command": "python -m ops.evidence.run_speed_benchmark --formal",
            "random_seed": 0,
        }

    monkeypatch.setattr(run_speed_benchmark, "repository_provenance", provenance)
    argv = [
        "--truth-events",
        str(truth_path),
        "--observation-cache",
        str(cache_dir),
        "--association-file",
        str(association_path),
        "--profile",
        "baseline_regression",
        "--output-root",
        str(output_root),
        "--formal",
        "--formal-protocol",
        str(protocol_path),
        "--statistical-protocol",
        str(statistics_path),
    ]
    return argv, output_root, association_path, protocol_path, statistics_path


def _reseal_association_artifact(path: Path) -> None:
    manifest_path = path.with_name(f"{path.name}.manifest.json")
    path.with_name(f"{path.name}.complete.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "association_csv_sha256": sha256_file(path),
                "association_manifest_sha256": sha256_file(manifest_path),
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _promote_to_dataset_hash_maps(run_dir: Path, protocol_path: Path) -> dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clip = "set01.mp4"
    association_hashes = {clip: manifest["association_hash"]}
    cache_hashes = {clip: manifest["observation_cache_hash"]}
    manifest["dataset_file_hashes"] = {clip: next(iter(manifest["dataset_file_hashes"].values()))}
    manifest["association_hashes"] = association_hashes
    manifest["association_hash"] = canonical_hash(association_hashes)
    manifest["observation_cache_hashes"] = cache_hashes
    manifest["observation_cache_hash"] = canonical_hash(cache_hashes)
    protocol_path.write_text(
        protocol_path.read_text(encoding="utf-8").replace(
            f"association_hash: {association_hashes[clip]}",
            f"association_hash: {manifest['association_hash']}",
        ),
        encoding="utf-8",
    )
    manifest["formal_protocol_hash"] = sha256_file(protocol_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _reanchor_formal_association(
    run_dir: Path,
    protocol_path: Path,
    association_hash: str,
) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol_path.write_text(
        protocol_path.read_text(encoding="utf-8").replace(
            f"association_hash: {manifest['association_hash']}",
            f"association_hash: {association_hash}",
        ),
        encoding="utf-8",
    )
    manifest["association_hash"] = association_hash
    manifest["formal_protocol_hash"] = sha256_file(protocol_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _reanchor_run_output(run_dir: Path, output_path: Path) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative_path = output_path.relative_to(run_dir).as_posix()
    manifest["output_file_hashes"][relative_path] = sha256_file(output_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _formal_verify_argv(
    run_dir: Path,
    protocol_path: Path,
    association_path: Path,
    statistics_path: Path,
    *,
    require_final: bool = True,
) -> list[str]:
    argv = [
        "--run-dir",
        str(run_dir),
        "--formal-protocol",
        str(protocol_path),
        "--association-file",
        str(association_path),
        "--statistical-protocol",
        str(statistics_path),
    ]
    if require_final:
        argv.append("--require-final")
    return argv


def _interval_configuration() -> dict[str, object]:
    return {
        "profile": "baseline_regression",
        "max_time_diff_s": None,
        "ambiguity_margin_s": None,
        "input_mode": "interval_association",
        "clip": None,
        "camera_id": None,
        "line_id": None,
        "measurement_line": None,
        "random_seed": 0,
        "interval_aggregation": {
            "window": "inclusive_frame_start_frame_end",
            "validity": "physics_valid",
            "per_frame_statistic": "median_speed_kmh",
            "window_statistic": "median_of_frame_medians",
            "tracklet_scope": "tracklet_parent_connected_component",
        },
    }
