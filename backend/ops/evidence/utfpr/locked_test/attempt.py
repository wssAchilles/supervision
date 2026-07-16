from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

from ops.evidence.utfpr.interval_validation.reporting import (
    _complete_attempt_marker,
    _replace_attempt_marker,
    json_bytes,
)

_T = TypeVar("_T")


def assert_locked_interval_attempt_available(marker_path: Path) -> None:
    marker = Path(marker_path)
    if marker.exists() or marker.is_symlink():
        raise FileExistsError(f"locked interval attempt already exists: {marker}")


def execute_locked_interval_attempt(
    marker_path: Path,
    *,
    run_id: str,
    candidate_config_hash: str,
    git_commit: str,
    dependency_lock_hash: str,
    started_at: str,
    run_locked_test: Callable[[], _T],
) -> _T:
    marker = Path(marker_path)
    try:
        _create_attempt_marker(
            marker,
            run_id=run_id,
            candidate_config_hash=candidate_config_hash,
            git_commit=git_commit,
            dependency_lock_hash=dependency_lock_hash,
            started_at=started_at,
        )
    except Exception as error:
        if getattr(error, "_locked_marker_published", False):
            _record_attempt_failure(marker, error, phase="attempt_marker_publish")
        raise
    try:
        return run_locked_test()
    except Exception as error:
        _record_attempt_failure(marker, error, phase="locked_test_execution")
        raise


def complete_locked_interval_attempt(
    marker_path: Path,
    manifest_sha256: str,
    *,
    output_path: Path | None = None,
) -> None:
    marker = Path(marker_path)
    try:
        attempt = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid locked interval attempt marker") from exc
    if not isinstance(attempt, dict) or attempt.get("status") != "started":
        raise ValueError("locked interval attempt marker must be in started state")
    try:
        _complete_attempt_marker(marker, attempt, manifest_sha256)
    except Exception as error:
        current = _read_attempt(marker)
        _record_completed_uncertain(
            marker,
            current if current is not None else attempt,
            error,
            phase="attempt_completion",
            output_path=output_path,
            manifest_sha256=manifest_sha256,
        )
        raise


def _record_attempt_failure(marker: Path, error: Exception, *, phase: str) -> None:
    attempt = _read_attempt(marker)
    if attempt is None:
        return
    status = attempt.get("status")
    if status == "started":
        _record_started_failure(marker, attempt, error, phase=phase)
        return
    if status == "completed":
        _record_completed_uncertain(marker, attempt, error, phase=phase)


def _record_started_failure(
    marker: Path,
    attempt: Mapping[str, object],
    error: Exception,
    *,
    phase: str,
) -> None:
    payload: dict[str, object] = {
        **dict(attempt),
        "status": "failed",
        "commit_state": (
            "committed_uncertain" if getattr(error, "committed", False) else "not_committed"
        ),
        "failed_at": datetime.now(UTC).isoformat(),
        "phase": phase,
        "failure_type": type(error).__name__,
        "failure_message": str(error) or type(error).__name__,
    }
    output_path = getattr(error, "output_path", None)
    if isinstance(output_path, Path):
        payload["output_path"] = str(output_path)
    manifest_sha256 = getattr(error, "manifest_sha256", None)
    if isinstance(manifest_sha256, str) and len(manifest_sha256) == 64:
        payload["manifest_sha256"] = manifest_sha256
    try:
        _replace_attempt_marker(marker, json_bytes(payload))
    except Exception:
        pass


def _record_completed_uncertain(
    marker: Path,
    attempt: Mapping[str, object],
    error: Exception,
    *,
    phase: str,
    output_path: Path | None = None,
    manifest_sha256: str | None = None,
) -> None:
    output_path = output_path or getattr(error, "output_path", None)
    payload: dict[str, object] = {
        **dict(attempt),
        "status": "failed",
        "commit_state": "committed_uncertain",
        "failed_at": datetime.now(UTC).isoformat(),
        "phase": phase,
        "failure_type": type(error).__name__,
        "failure_message": str(error) or type(error).__name__,
    }
    if isinstance(output_path, Path):
        payload["output_path"] = str(output_path)
    if isinstance(manifest_sha256, str) and len(manifest_sha256) == 64:
        payload["manifest_sha256"] = manifest_sha256
    try:
        _replace_attempt_marker(marker, json_bytes(payload))
    except Exception:
        pass


def _read_attempt(marker: Path) -> dict[str, object] | None:
    try:
        value = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _create_attempt_marker(
    marker_path: Path,
    *,
    run_id: str,
    candidate_config_hash: str,
    git_commit: str,
    dependency_lock_hash: str,
    started_at: str,
) -> None:
    marker = Path(marker_path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            {
                "run_id": run_id,
                "candidate_config_hash": candidate_config_hash,
                "git_commit": git_commit,
                "dependency_lock_hash": dependency_lock_hash,
                "started_at": started_at,
                "status": "started",
            },
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("ascii")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{marker.name}.",
        suffix=".tmp",
        dir=marker.parent,
    )
    temporary = Path(temporary_name)
    published = False
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
        os.link(temporary, marker, follow_symlinks=False)
        published = True
        temporary.unlink()
        parent_descriptor = os.open(
            marker.parent,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
        )
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
    except BaseException as error:
        if published:
            error.__dict__["_locked_marker_published"] = True
        try:
            os.close(descriptor)
        except OSError:
            pass
        temporary.unlink(missing_ok=True)
        raise
