from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from domain.speed.interval_estimation import MetricObservationV2
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h9_planar_vector_ols import runner
from ops.evidence.utfpr.h9_planar_vector_ols.runner import (
    H9GTBlindRunConfig,
    run_h9_gt_blind_raw_seal,
)
from ops.evidence.utfpr.metric_observation_cache.contracts import (
    MetricObservationCacheArtifact,
)

_CODE_COMMIT = "a" * 40
_CACHE_HASH = "b" * 64
_CREATED_AT = "2026-07-26T12:00:00+08:00"
_IMPLEMENTATION_ARTIFACTS = {"backend/h9.py": "c" * 64}
_TEST_IDS = {
    "red_test_ids": ("red-runner",),
    "green_test_ids": ("green-runner",),
    "relevant_regression_ids": ("regression-runner",),
}
_REVIEW_IDS = ("runner-spec-review", "runner-quality-review")
_CONFIG_PATH_FIELDS = (
    "literature_review_path",
    "idea_to_code_matrix_path",
    "preregistration_path",
    "strict_config_path",
    "research_gate_receipt_path",
    "implementation_receipt_path",
    "structure_queue_path",
    "metric_cache_path",
    "fold_membership_receipt_path",
    "raw_output_root",
    "raw_seal_receipt_path",
)


@dataclass(frozen=True)
class _SyntheticCase:
    config: H9GTBlindRunConfig
    observations: tuple[MetricObservationV2, ...]
    queue_bytes: bytes
    measurement_ids_hash: str
    structure_queue_sha256: str


def test_gt_blind_double_run_seals_identical_raw_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    cache_calls: list[tuple[Path, str]] = []
    adapted_objects: list[object] = []
    prediction_objects: list[object] = []
    artifact_objects: list[object] = []
    original_adapt = runner.adapt_h9_raw_window
    original_estimate = runner.estimate_h9_raw
    original_build_artifacts = runner.build_h9_raw_artifacts

    def load_cache(
        path: Path,
        *,
        expected_metric_cache_hash: str,
    ) -> MetricObservationCacheArtifact:
        cache_calls.append((path, expected_metric_cache_hash))
        return MetricObservationCacheArtifact(case.observations, {})

    def adapt_probe(*args: Any, **kwargs: Any) -> Any:
        value = original_adapt(*args, **kwargs)
        adapted_objects.append(value)
        return value

    def estimate_probe(*args: Any, **kwargs: Any) -> Any:
        value = original_estimate(*args, **kwargs)
        prediction_objects.append(value)
        return value

    def artifacts_probe(*args: Any, **kwargs: Any) -> Any:
        value = original_build_artifacts(*args, **kwargs)
        artifact_objects.append(value)
        return value

    monkeypatch.setattr(runner, "load_metric_observation_cache", load_cache)
    monkeypatch.setattr(runner, "adapt_h9_raw_window", adapt_probe)
    monkeypatch.setattr(runner, "estimate_h9_raw", estimate_probe)
    monkeypatch.setattr(runner, "build_h9_raw_artifacts", artifacts_probe)

    result = run_h9_gt_blind_raw_seal(case.config)

    assert result.state == "set01_gt_blind_sealed"
    assert cache_calls == [(case.config.metric_cache_path, _CACHE_HASH)]
    assert result.run_1_path.is_dir()
    assert result.run_2_path.is_dir()
    assert result.fold_membership_receipt_path.is_file()
    assert result.raw_seal_receipt_path.is_file()
    expected_names = {
        "raw_predictions.jsonl",
        "selection_audit.json",
        "raw_run_receipt.json",
    }
    assert {path.name for path in result.run_1_path.iterdir()} == expected_names
    assert {path.name for path in result.run_2_path.iterdir()} == expected_names
    assert (result.run_1_path / "raw_predictions.jsonl").read_bytes() == (
        result.run_2_path / "raw_predictions.jsonl"
    ).read_bytes()
    assert (result.run_1_path / "selection_audit.json").read_bytes() == (
        result.run_2_path / "selection_audit.json"
    ).read_bytes()
    assert result.raw_predictions_sha256 == _sha256(
        (result.run_1_path / "raw_predictions.jsonl").read_bytes()
    )
    assert result.selection_audit_sha256 == _sha256(
        (result.run_1_path / "selection_audit.json").read_bytes()
    )
    assert len(adapted_objects) == 144
    assert len({id(value) for value in adapted_objects}) == 144
    assert len(prediction_objects) == 144
    assert len({id(value) for value in prediction_objects}) == 144
    assert len(artifact_objects) == 2
    assert artifact_objects[0] is not artifact_objects[1]


@pytest.mark.parametrize("broken_gate", ["research", "implementation"])
def test_gate_failure_precedes_queue_and_cache_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    broken_gate: str,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    queue_reads = 0
    cache_reads = 0
    original_read = runner._read_regular_file

    def read_probe(path: Path) -> bytes:
        nonlocal queue_reads
        if path == case.config.structure_queue_path:
            queue_reads += 1
        return original_read(path)

    def load_probe(*args: object, **kwargs: object) -> MetricObservationCacheArtifact:
        nonlocal cache_reads
        cache_reads += 1
        raise AssertionError("cache must not be read")

    monkeypatch.setattr(runner, "_read_regular_file", read_probe)
    monkeypatch.setattr(runner, "load_metric_observation_cache", load_probe)
    if broken_gate == "research":
        case.config.research_gate_receipt_path.write_bytes(b"{}")
    else:
        case.config.implementation_receipt_path.write_bytes(b"{}")

    with pytest.raises(ValueError):
        run_h9_gt_blind_raw_seal(case.config)

    assert queue_reads == 0
    assert cache_reads == 0
    assert not case.config.raw_seal_receipt_path.exists()


@pytest.mark.parametrize("token", ["set03", "locked", "external"])
def test_forbidden_allowlist_path_fails_before_any_input_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    token: str,
) -> None:
    case = _make_case(tmp_path)
    forbidden_config = replace(
        case.config,
        required_implementation_artifact_hashes={f"data/{token}/asset.py": "c" * 64},
    )

    def read_probe(path: Path) -> bytes:
        raise AssertionError(f"runner opened input before path gate: {path}")

    monkeypatch.setattr(runner, "_read_regular_file", read_probe)
    with pytest.raises(ValueError, match="forbidden H9 runner path"):
        run_h9_gt_blind_raw_seal(forbidden_config)


@pytest.mark.parametrize("field", _CONFIG_PATH_FIELDS)
@pytest.mark.parametrize("token", ["locked", "external"])
def test_every_config_path_is_gated_before_any_input_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    token: str,
) -> None:
    case = _make_case(tmp_path)
    forbidden_config = replace(
        case.config,
        **{field: tmp_path / token / field},
    )

    def read_probe(path: Path) -> bytes:
        raise AssertionError(f"runner opened input before path gate: {path}")

    monkeypatch.setattr(runner, "_read_regular_file", read_probe)
    with pytest.raises(ValueError, match="forbidden H9 runner path"):
        run_h9_gt_blind_raw_seal(forbidden_config)


@pytest.mark.parametrize(
    "field",
    ["fold_membership_receipt_path", "raw_seal_receipt_path"],
)
def test_output_target_nested_in_run_checkpoint_fails_before_any_input_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    case = _make_case(tmp_path)
    overlapping_config = replace(
        case.config,
        **{field: case.config.raw_output_root / "run-1" / f"{field}.json"},
    )

    def read_probe(path: Path) -> bytes:
        raise AssertionError(f"runner opened input before output overlap gate: {path}")

    monkeypatch.setattr(runner, "_read_regular_file", read_probe)
    with pytest.raises(ValueError, match="overlap"):
        run_h9_gt_blind_raw_seal(overlapping_config)


@pytest.mark.parametrize(
    ("root_name", "alias_name"),
    [("raw", "RAW"), ("r\u00e5w", "ra\u030aw")],
)
def test_output_target_macos_alias_fails_before_any_input_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root_name: str,
    alias_name: str,
) -> None:
    case = _make_case(tmp_path)
    overlapping_config = replace(
        case.config,
        raw_output_root=tmp_path / root_name,
        raw_seal_receipt_path=tmp_path / alias_name / "run-1" / "raw_seal_receipt.json",
    )

    def read_probe(path: Path) -> bytes:
        raise AssertionError(f"runner opened input before output overlap gate: {path}")

    monkeypatch.setattr(runner, "_read_regular_file", read_probe)
    with pytest.raises(ValueError, match="overlap"):
        run_h9_gt_blind_raw_seal(overlapping_config)


def test_safe_named_symlink_is_rejected_without_following_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    restricted = tmp_path / "locked_set03_source"
    restricted.mkdir()
    (restricted / "literature_review.md").write_bytes(b"must-not-be-read")
    alias = tmp_path / "safe_alias"
    alias.symlink_to(restricted, target_is_directory=True)
    config = replace(
        case.config,
        literature_review_path=alias / "literature_review.md",
    )

    with pytest.raises(ValueError, match="regular file|symlink"):
        run_h9_gt_blind_raw_seal(config)

    assert not config.fold_membership_receipt_path.exists()


def test_receipt_chain_uses_actual_bytes_not_only_self_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    original = case.config.research_gate_receipt_path.read_bytes()
    reformatted = json.dumps(json.loads(original), indent=2).encode("utf-8")
    assert _sha256(reformatted) != _sha256(original)
    case.config.research_gate_receipt_path.write_bytes(reformatted)

    def load_probe(*args: object, **kwargs: object) -> MetricObservationCacheArtifact:
        raise AssertionError("cache must not be read")

    monkeypatch.setattr(runner, "load_metric_observation_cache", load_probe)
    with pytest.raises(ValueError, match="research chain drifted"):
        run_h9_gt_blind_raw_seal(case.config)

    assert not case.config.fold_membership_receipt_path.exists()


def test_checkout_provenance_failure_precedes_queue_and_cache_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    queue_reads = 0
    cache_reads = 0
    original_read = runner._read_regular_file

    def provenance_failure(*args: object, **kwargs: object) -> None:
        raise ValueError("H9 checkout provenance drifted")

    def read_probe(path: Path) -> bytes:
        nonlocal queue_reads
        if path == case.config.structure_queue_path:
            queue_reads += 1
        return original_read(path)

    def cache_probe(*args: object, **kwargs: object) -> MetricObservationCacheArtifact:
        nonlocal cache_reads
        cache_reads += 1
        raise AssertionError("cache must not be read")

    monkeypatch.setattr(runner, "_verify_checkout_provenance", provenance_failure)
    monkeypatch.setattr(runner, "_read_regular_file", read_probe)
    monkeypatch.setattr(runner, "load_metric_observation_cache", cache_probe)

    with pytest.raises(ValueError, match="checkout provenance"):
        run_h9_gt_blind_raw_seal(case.config)

    assert queue_reads == 0
    assert cache_reads == 0
    assert not case.config.fold_membership_receipt_path.exists()


def test_queue_byte_drift_and_duplicate_keys_fail_before_cache_or_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    cache_reads = 0

    def load_probe(*args: object, **kwargs: object) -> MetricObservationCacheArtifact:
        nonlocal cache_reads
        cache_reads += 1
        raise AssertionError("cache must not be read")

    monkeypatch.setattr(runner, "load_metric_observation_cache", load_probe)
    case.config.structure_queue_path.write_bytes(case.queue_bytes + b" ")
    with pytest.raises(ValueError, match="SHA256"):
        run_h9_gt_blind_raw_seal(case.config)
    assert cache_reads == 0
    assert not case.config.fold_membership_receipt_path.exists()

    duplicate = case.queue_bytes[:-1] + b',"windows":[]}'
    case.config.structure_queue_path.write_bytes(duplicate)
    monkeypatch.setattr(runner, "H9_STRUCTURE_QUEUE_SHA256", _sha256(duplicate))
    with pytest.raises(ValueError, match="duplicate"):
        run_h9_gt_blind_raw_seal(case.config)
    assert cache_reads == 0
    assert not case.config.fold_membership_receipt_path.exists()


def test_fold_collision_fails_before_cache_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    case.config.fold_membership_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    case.config.fold_membership_receipt_path.write_bytes(b"preserve")

    def load_probe(*args: object, **kwargs: object) -> MetricObservationCacheArtifact:
        raise AssertionError("cache must not be read")

    monkeypatch.setattr(runner, "load_metric_observation_cache", load_probe)
    with pytest.raises(FileExistsError):
        run_h9_gt_blind_raw_seal(case.config)
    assert case.config.fold_membership_receipt_path.read_bytes() == b"preserve"


def test_raw_failure_publishes_no_partial_run_or_aggregate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    first_tracker = 1
    incomplete = tuple(row for row in case.observations if row.tracker_id != first_tracker)
    monkeypatch.setattr(
        runner,
        "load_metric_observation_cache",
        lambda *args, **kwargs: MetricObservationCacheArtifact(incomplete, {}),
    )

    with pytest.raises(ValueError):
        run_h9_gt_blind_raw_seal(case.config)

    assert not (case.config.raw_output_root / "run-1").exists()
    assert not (case.config.raw_output_root / "run-2").exists()
    assert not case.config.raw_seal_receipt_path.exists()


def test_run_two_drift_preserves_runs_without_aggregate_seal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    monkeypatch.setattr(
        runner,
        "load_metric_observation_cache",
        lambda *args, **kwargs: MetricObservationCacheArtifact(case.observations, {}),
    )
    original_estimate = runner.estimate_h9_raw
    calls = 0

    def drifting_estimate(window: object) -> object:
        nonlocal calls
        calls += 1
        prediction = original_estimate(window)
        if calls == 73:
            beta_x = prediction.beta_x_mps + 0.01
            return replace(
                prediction,
                beta_x_mps=beta_x,
                raw_speed_kmh=3.6 * math.hypot(beta_x, prediction.beta_y_mps),
            )
        return prediction

    monkeypatch.setattr(runner, "estimate_h9_raw", drifting_estimate)

    with pytest.raises(ValueError, match="byte-identical"):
        run_h9_gt_blind_raw_seal(case.config)

    assert (case.config.raw_output_root / "run-1").is_dir()
    assert (case.config.raw_output_root / "run-2").is_dir()
    assert not case.config.raw_seal_receipt_path.exists()


def test_run_two_event_failure_preserves_only_completed_run_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    monkeypatch.setattr(
        runner,
        "load_metric_observation_cache",
        lambda *args, **kwargs: MetricObservationCacheArtifact(case.observations, {}),
    )
    original_estimate = runner.estimate_h9_raw
    calls = 0

    def fail_on_second_run(window: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 73:
            raise ValueError("synthetic second-run failure")
        return original_estimate(window)

    monkeypatch.setattr(runner, "estimate_h9_raw", fail_on_second_run)

    with pytest.raises(ValueError, match="second-run failure"):
        run_h9_gt_blind_raw_seal(case.config)

    assert (case.config.raw_output_root / "run-1").is_dir()
    assert not (case.config.raw_output_root / "run-2").exists()
    assert not case.config.raw_seal_receipt_path.exists()


@pytest.mark.parametrize(
    "filename",
    ["raw_predictions.jsonl", "selection_audit.json", "raw_run_receipt.json"],
)
def test_staging_byte_drift_fails_before_checkpoint_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    monkeypatch.setattr(
        runner,
        "load_metric_observation_cache",
        lambda *args, **kwargs: MetricObservationCacheArtifact(case.observations, {}),
    )
    original_publish = runner._publish_bytes_noreplace
    corrupted = False

    def publish_then_corrupt(path: Path, payload: bytes) -> None:
        nonlocal corrupted
        original_publish(path, payload)
        if not corrupted and path.name == filename:
            path.write_bytes(b"drift")
            corrupted = True

    monkeypatch.setattr(runner, "_publish_bytes_noreplace", publish_then_corrupt)

    with pytest.raises(ValueError):
        run_h9_gt_blind_raw_seal(case.config)

    assert corrupted is True
    assert not (case.config.raw_output_root / "run-1").exists()
    assert not (case.config.raw_output_root / "run-2").exists()
    assert not case.config.raw_seal_receipt_path.exists()


def test_existing_targets_are_never_overwritten(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _make_case(tmp_path)
    _install_frozen_hashes(monkeypatch, case)
    existing = case.config.raw_output_root / "run-1"
    existing.mkdir(parents=True)
    (existing / "marker").write_bytes(b"preserve")
    monkeypatch.setattr(
        runner,
        "load_metric_observation_cache",
        lambda *args, **kwargs: MetricObservationCacheArtifact(case.observations, {}),
    )

    with pytest.raises(FileExistsError):
        run_h9_gt_blind_raw_seal(case.config)

    assert (existing / "marker").read_bytes() == b"preserve"
    assert not case.config.raw_seal_receipt_path.exists()


def test_separate_roots_reproduce_raw_and_selection_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _make_case(tmp_path / "first")
    second = _make_case(tmp_path / "second")
    _install_frozen_hashes(monkeypatch, first)
    active = first

    def load_cache(*args: object, **kwargs: object) -> MetricObservationCacheArtifact:
        return MetricObservationCacheArtifact(active.observations, {})

    monkeypatch.setattr(runner, "load_metric_observation_cache", load_cache)
    first_result = run_h9_gt_blind_raw_seal(first.config)
    active = second
    second_result = run_h9_gt_blind_raw_seal(second.config)

    for name in ("raw_predictions.jsonl", "selection_audit.json"):
        assert (first_result.run_1_path / name).read_bytes() == (
            second_result.run_1_path / name
        ).read_bytes()


def test_file_publish_failure_before_commit_leaves_no_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "receipt.json"

    def fail_file_fsync(descriptor: int) -> None:
        raise OSError("synthetic file fsync failure")

    monkeypatch.setattr(runner.os, "fsync", fail_file_fsync)
    with pytest.raises(OSError, match="file fsync failure"):
        runner._publish_bytes_noreplace(target, b"complete")

    assert not target.exists()


def test_file_publish_parent_fsync_failure_reports_committed_complete_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "receipt.json"
    original_fsync = runner.os.fsync
    calls = 0

    def fail_parent_fsync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("synthetic parent fsync failure")
        original_fsync(descriptor)

    monkeypatch.setattr(runner.os, "fsync", fail_parent_fsync)
    with pytest.raises(runner.H9FilePublishDurabilityError) as error:
        runner._publish_bytes_noreplace(target, b"complete")

    assert error.value.committed is True
    assert target.read_bytes() == b"complete"


def test_checkout_provenance_binds_commit_and_actual_artifact_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    artifact_path = repo_root / "backend/h9.py"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_bytes(b"frozen implementation\n")
    subprocess.run(["git", "init", "-q"], cwd=repo_root, check=True)
    subprocess.run(["git", "add", "backend/h9.py"], cwd=repo_root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=H9 Test",
            "-c",
            "user.email=h9-test@example.invalid",
            "commit",
            "-q",
            "-m",
            "synthetic provenance fixture",
        ],
        cwd=repo_root,
        check=True,
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    artifact_key = "backend/h9.py"
    artifact_hash = _sha256(artifact_path.read_bytes())
    monkeypatch.setattr(
        runner,
        "_REQUIRED_IMPLEMENTATION_ARTIFACT_PATHS",
        frozenset({artifact_key}),
        raising=False,
    )

    runner._verify_checkout_provenance(
        repo_root,
        commit,
        {artifact_key: artifact_hash},
    )
    with pytest.raises(ValueError, match="artifact hash"):
        runner._verify_checkout_provenance(
            repo_root,
            commit,
            {artifact_key: "0" * 64},
        )

    artifact_path.write_bytes(b"drifted implementation\n")
    with pytest.raises(ValueError, match="checkout.*drift"):
        runner._verify_checkout_provenance(
            repo_root,
            commit,
            {artifact_key: artifact_hash},
        )


def test_new_directory_entry_fsync_failure_stops_before_child_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "new-parent" / "child"
    descriptor: int | None = None

    def fail_fsync(_descriptor: int) -> None:
        raise OSError("synthetic directory fsync failure")

    monkeypatch.setattr(runner.os, "fsync", fail_fsync)
    try:
        with pytest.raises(OSError, match="directory fsync"):
            descriptor = runner._open_directory_chain(target, create=True)
    finally:
        if descriptor is not None:
            runner.os.close(descriptor)

    assert (tmp_path / "new-parent").is_dir()
    assert not target.exists()


def _make_case(root: Path) -> _SyntheticCase:
    root.mkdir(parents=True, exist_ok=True)
    research = root / "research"
    research.mkdir()
    literature = research / "literature_review.md"
    matrix = research / "idea_to_code_matrix.md"
    preregistration = research / "preregistration.yaml"
    strict_config = research / "strict_config.yaml"
    for path, content in (
        (literature, b"literature\n"),
        (matrix, b"matrix\n"),
        (preregistration, b"stage: h9\n"),
        (strict_config, b"stage: h9\nstrict: true\n"),
    ):
        path.write_bytes(content)

    windows, observations = _synthetic_windows_and_observations()
    measurement_ids = [row["measurement_id"] for row in windows]
    measurement_ids_hash = canonical_hash(measurement_ids)
    queue = {
        "eligible_truth_count": 101,
        "frozen_associated_count": 78,
        "common_cohort_count": 72,
        "measurement_ids_hash": measurement_ids_hash,
        "windows": windows,
        "exclusions": [
            {
                "measurement_id": f"excluded-{index:02d}",
                "reason": "structure_ineligible",
                "sample_count": 0,
                "span_s": 0.0,
                "frame_coverage": 0.0,
            }
            for index in range(6)
        ],
        "fixed_conditions": {
            "min_samples": 8,
            "min_span_s": 0.4,
            "min_frame_coverage": 0.5,
            "max_source_frame_gap": 20,
        },
    }
    queue_bytes = _json_bytes(queue)
    queue_path = root / "structure_queue.json"
    queue_path.write_bytes(queue_bytes)

    research_hashes = {
        "literature_review_sha256": _sha256(literature.read_bytes()),
        "idea_to_code_matrix_sha256": _sha256(matrix.read_bytes()),
        "preregistration_sha256": _sha256(preregistration.read_bytes()),
        "strict_config_sha256": _sha256(strict_config.read_bytes()),
    }
    research_receipt = _sealed_receipt(
        {
            "schema_version": 1,
            "receipt_kind": "utfpr_h9_research_gate_receipt_v1",
            "stage_id": "utfpr_h9_planar_vector_interval_ols_v1",
            "from_state": "research_draft",
            "to_state": "preregistration_frozen",
            "candidate_namespace": "utfpr_h9_planar_vector_interval_ols_v1",
            "primary_hypothesis": "h9_planar_vector_interval_ols_oof_affine_v1",
            "source_commit": "d" * 40,
            **research_hashes,
            "review_ids": ["research-review"],
            "review_outcomes": [
                {
                    "review_id": "research-review",
                    "scope": "synthetic",
                    "outcome": "passed_zero_critical_zero_important",
                }
            ],
            "implementation_and_synthetic_tests_allowed": True,
            "issued_at": _CREATED_AT,
        }
    )
    research_receipt_path = root / "research_receipt.json"
    research_receipt_path.write_bytes(research_receipt)
    implementation_receipt = _sealed_receipt(
        {
            "schema_version": 1,
            "receipt_kind": "utfpr_h9_implementation_receipt_v1",
            "stage_id": "utfpr_h9_planar_vector_interval_ols_v1",
            "from_state": "preregistration_frozen",
            "to_state": "implementation_verified",
            "research_gate_receipt_sha256": _sha256(research_receipt),
            "code_commit": _CODE_COMMIT,
            **{field: list(values) for field, values in _TEST_IDS.items()},
            "review_ids": list(_REVIEW_IDS),
            "review_outcomes": [
                {
                    "review_id": review_id,
                    "scope": "synthetic",
                    "outcome": "passed_zero_critical_zero_important",
                }
                for review_id in _REVIEW_IDS
            ],
            "artifact_hashes": _IMPLEMENTATION_ARTIFACTS,
            "set01_gt_blind_execution_allowed": True,
            "issued_at": _CREATED_AT,
        }
    )
    implementation_receipt_path = root / "implementation_receipt.json"
    implementation_receipt_path.write_bytes(implementation_receipt)
    config = H9GTBlindRunConfig(
        literature_review_path=literature,
        idea_to_code_matrix_path=matrix,
        preregistration_path=preregistration,
        strict_config_path=strict_config,
        research_gate_receipt_path=research_receipt_path,
        implementation_receipt_path=implementation_receipt_path,
        structure_queue_path=queue_path,
        metric_cache_path=root / "metric_cache",
        fold_membership_receipt_path=root / "fold_membership_receipt.json",
        raw_output_root=root / "raw",
        raw_seal_receipt_path=root / "raw_seal_receipt.json",
        required_code_commit=_CODE_COMMIT,
        required_implementation_artifact_hashes=_IMPLEMENTATION_ARTIFACTS,
        required_implementation_test_ids=_TEST_IDS,
        required_implementation_review_ids=_REVIEW_IDS,
        created_at=_CREATED_AT,
    )
    return _SyntheticCase(
        config=config,
        observations=observations,
        queue_bytes=queue_bytes,
        measurement_ids_hash=measurement_ids_hash,
        structure_queue_sha256=_sha256(queue_bytes),
    )


def _synthetic_windows_and_observations() -> tuple[
    list[dict[str, object]],
    tuple[MetricObservationV2, ...],
]:
    windows: list[dict[str, object]] = []
    observations: list[MetricObservationV2] = []
    for index in range(72):
        frame_start = int((1.0 + index * 3.0) * 30.15)
        frame_end = frame_start + 13
        tracker_id = index + 1
        component_id = index + 1
        measurement_id = f"measurement-{index:03d}"
        windows.append(
            {
                "dataset_id": "utfpr",
                "clip": "synthetic-set01",
                "camera_id": "synthetic-camera",
                "measurement_id": measurement_id,
                "frame_start": frame_start,
                "frame_end": frame_end,
                "tracker_id": tracker_id,
                "component_id": component_id,
            }
        )
        for frame_index in range(frame_start, frame_end + 1):
            timestamp_s = frame_index / 30.15
            observations.append(
                MetricObservationV2(
                    schema_version=2,
                    frame_index=frame_index,
                    timestamp_s=timestamp_s,
                    tracker_id=tracker_id,
                    component_id=component_id,
                    class_id=2,
                    bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
                    detection_confidence=0.9,
                    ground_contact_point_px=(5.0, 10.0),
                    ground_contact_source="synthetic",
                    ground_contact_sigma_px=(1.0, 1.0),
                    world_point_m=(5.0 * timestamp_s, 1.0 * timestamp_s),
                    world_covariance_m2=((0.01, 0.0), (0.0, 0.01)),
                    lane_id=str(index % 3 + 1),
                    auxiliary_velocity_mps=None,
                    auxiliary_velocity_covariance_m2ps2=None,
                    auxiliary_velocity_confidence=None,
                )
            )
    return windows, tuple(observations)


def _install_frozen_hashes(
    monkeypatch: pytest.MonkeyPatch,
    case: _SyntheticCase,
) -> None:
    monkeypatch.setattr(runner, "H9_MEASUREMENT_IDS_HASH", case.measurement_ids_hash)
    monkeypatch.setattr(runner, "H9_STRUCTURE_QUEUE_SHA256", case.structure_queue_sha256)
    monkeypatch.setattr(runner, "H9_OBSERVATION_CACHE_HASH", _CACHE_HASH)
    monkeypatch.setattr(
        runner,
        "_verify_checkout_provenance",
        lambda *args, **kwargs: None,
        raising=False,
    )


def _sealed_receipt(payload: dict[str, object]) -> bytes:
    return _json_bytes({**payload, "receipt_sha256": canonical_hash(payload)})


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()
