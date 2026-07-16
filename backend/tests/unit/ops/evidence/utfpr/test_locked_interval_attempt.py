from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest


def _execute(
    marker_path: Path,
    *,
    run_locked_test: Callable[[], object],
) -> object:
    try:
        from ops.evidence.utfpr.locked_test.attempt import execute_locked_interval_attempt
    except ModuleNotFoundError as exc:
        raise AssertionError("locked interval attempt state machine is not implemented") from exc
    return execute_locked_interval_attempt(
        marker_path,
        run_id="utfpr-locked-interval-test-v1",
        candidate_config_hash="1" * 64,
        git_commit="a" * 40,
        dependency_lock_hash="2" * 64,
        started_at="2026-07-16T00:00:00+00:00",
        run_locked_test=run_locked_test,
    )


def _assert_available(marker_path: Path) -> None:
    from ops.evidence.utfpr.locked_test.attempt import (
        assert_locked_interval_attempt_available,
    )

    assert_locked_interval_attempt_available(marker_path)


def test_availability_assertion_is_side_effect_free(tmp_path: Path) -> None:
    marker = tmp_path / "locked-test.attempt.json"

    _assert_available(marker)

    assert not marker.exists()


def test_existing_attempt_is_rejected_before_runner_callbacks(tmp_path: Path) -> None:
    marker = tmp_path / "locked-test.attempt.json"
    marker.write_bytes(b"existing-attempt\n")
    callbacks: list[str] = []

    def runner() -> None:
        _assert_available(marker)
        callbacks.append("strict_preflight")
        _execute(marker, run_locked_test=lambda: callbacks.append("run"))

    with pytest.raises(FileExistsError):
        runner()

    assert callbacks == []


def test_existing_attempt_is_not_overwritten_and_callback_is_not_run(tmp_path: Path) -> None:
    marker = tmp_path / "locked-test.attempt.json"
    marker.write_bytes(b"existing-attempt\n")
    fetched = False

    def run_locked_test() -> None:
        nonlocal fetched
        fetched = True

    with pytest.raises(FileExistsError):
        _execute(marker, run_locked_test=run_locked_test)

    assert marker.read_bytes() == b"existing-attempt\n"
    assert fetched is False


def test_marker_publish_race_does_not_rewrite_competing_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import attempt

    marker = tmp_path / "locked-test.attempt.json"
    competing = b"competing-attempt\n"

    def competing_link(*_args: object, **_kwargs: object) -> None:
        marker.write_bytes(competing)
        raise FileExistsError("marker appeared concurrently")

    monkeypatch.setattr(attempt.os, "link", competing_link)

    with pytest.raises(FileExistsError, match="marker appeared concurrently"):
        _execute(marker, run_locked_test=lambda: pytest.fail("callback must not run"))

    assert marker.read_bytes() == competing


def test_non_owned_publish_failure_does_not_rewrite_competing_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import attempt

    marker = tmp_path / "locked-test.attempt.json"
    competing = b"competing-attempt\n"

    def competing_link(*_args: object, **_kwargs: object) -> None:
        marker.write_bytes(competing)
        raise OSError("link result became uncertain")

    monkeypatch.setattr(attempt.os, "link", competing_link)

    with pytest.raises(OSError, match="link result became uncertain"):
        _execute(marker, run_locked_test=lambda: pytest.fail("callback must not run"))

    assert marker.read_bytes() == competing


def test_run_first_observes_started_attempt_marker(tmp_path: Path) -> None:
    marker = tmp_path / "locked-test.attempt.json"
    observed: dict[str, Any] = {}

    def run_locked_test() -> str:
        observed.update(json.loads(marker.read_text(encoding="utf-8")))
        return "published-by-later-runner"

    result = _execute(marker, run_locked_test=run_locked_test)

    assert result == "published-by-later-runner"
    assert observed == {
        "candidate_config_hash": "1" * 64,
        "dependency_lock_hash": "2" * 64,
        "git_commit": "a" * 40,
        "run_id": "utfpr-locked-interval-test-v1",
        "started_at": "2026-07-16T00:00:00+00:00",
        "status": "started",
    }
    assert tuple(tmp_path.glob(".*.tmp")) == ()


def test_marker_publish_failure_leaves_no_partial_marker_or_runner_side_effect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import attempt

    marker = tmp_path / "locked-test.attempt.json"
    callbacks: list[str] = []

    def fail_link(*_args: object, **_kwargs: object) -> None:
        raise OSError("link failed")

    monkeypatch.setattr(attempt.os, "link", fail_link)

    with pytest.raises(OSError, match="link failed"):
        _execute(marker, run_locked_test=lambda: callbacks.append("run"))

    assert callbacks == []
    assert not marker.exists()
    assert tuple(tmp_path.iterdir()) == ()


def test_post_link_marker_durability_failure_records_failed_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import attempt

    marker = tmp_path / "locked-test.attempt.json"
    original_fsync = attempt.os.fsync
    calls = 0

    def fail_parent_fsync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("parent fsync failed")
        original_fsync(descriptor)

    monkeypatch.setattr(attempt.os, "fsync", fail_parent_fsync)

    with pytest.raises(OSError, match="parent fsync failed"):
        _execute(marker, run_locked_test=lambda: pytest.fail("callback must not run"))

    failed = json.loads(marker.read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["phase"] == "attempt_marker_publish"
    assert failed["commit_state"] == "not_committed"
    assert failed["failure_type"] == "OSError"


def test_completion_durability_failure_preserves_original_and_marks_uncertain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import attempt

    marker = tmp_path / "locked-test.attempt.json"
    original_complete = attempt._complete_attempt_marker

    def complete_then_fail(
        marker_path: Path,
        payload: dict[str, object],
        manifest_sha256: str,
    ) -> None:
        original_complete(marker_path, payload, manifest_sha256)
        raise OSError("completion fsync failed")

    monkeypatch.setattr(attempt, "_complete_attempt_marker", complete_then_fail)

    def run_locked_test() -> None:
        attempt.complete_locked_interval_attempt(marker, "f" * 64)

    with pytest.raises(OSError, match="completion fsync failed"):
        _execute(marker, run_locked_test=run_locked_test)

    failed = json.loads(marker.read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["commit_state"] == "committed_uncertain"
    assert failed["manifest_sha256"] == "f" * 64
    assert failed["phase"] == "attempt_completion"
    assert failed["failure_type"] == "OSError"


def test_completion_pre_replace_failure_is_also_committed_uncertain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ops.evidence.utfpr.locked_test import attempt

    marker = tmp_path / "locked-test.attempt.json"
    output = tmp_path / "published-output"

    def fail_before_replace(*_args: object, **_kwargs: object) -> None:
        raise OSError("completion write failed")

    monkeypatch.setattr(attempt, "_complete_attempt_marker", fail_before_replace)

    def run_locked_test() -> None:
        attempt.complete_locked_interval_attempt(
            marker,
            "f" * 64,
            output_path=output,
        )

    with pytest.raises(OSError, match="completion write failed"):
        _execute(marker, run_locked_test=run_locked_test)

    failed = json.loads(marker.read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["commit_state"] == "committed_uncertain"
    assert failed["output_path"] == str(output)
    assert failed["manifest_sha256"] == "f" * 64
    assert failed["phase"] == "attempt_completion"


def test_run_failure_atomically_records_void_reason(tmp_path: Path) -> None:
    marker = tmp_path / "locked-test.attempt.json"

    def run_locked_test() -> None:
        assert json.loads(marker.read_text(encoding="utf-8"))["status"] == "started"
        raise RuntimeError("fetch failed")

    with pytest.raises(RuntimeError, match="fetch failed"):
        _execute(marker, run_locked_test=run_locked_test)

    failed = json.loads(marker.read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["phase"] == "locked_test_execution"
    assert failed["failure_type"] == "RuntimeError"
    assert failed["failure_message"] == "fetch failed"


def test_completed_attempt_atomically_binds_manifest_hash(tmp_path: Path) -> None:
    from ops.evidence.utfpr.locked_test.attempt import (
        complete_locked_interval_attempt,
    )

    marker = tmp_path / "locked-test.attempt.json"

    def run_locked_test() -> str:
        complete_locked_interval_attempt(marker, "f" * 64)
        return "complete"

    assert _execute(marker, run_locked_test=run_locked_test) == "complete"
    completed = json.loads(marker.read_text(encoding="utf-8"))
    assert completed["status"] == "completed"
    assert completed["manifest_sha256"] == "f" * 64
