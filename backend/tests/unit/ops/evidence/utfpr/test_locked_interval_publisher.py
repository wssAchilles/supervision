from __future__ import annotations

from pathlib import Path

import pytest
from ops.evidence.utfpr.locked_test.publisher import (
    DirectoryPublishDurabilityError,
    publish_directory_noreplace,
)


def test_publish_directory_noreplace_atomically_moves_staging_directory(
    tmp_path: Path,
) -> None:
    staging = tmp_path / ".result.staging"
    output = tmp_path / "result"
    staging.mkdir()
    (staging / "manifest.json").write_text('{"complete":true}\n', encoding="ascii")

    published = publish_directory_noreplace(staging, output)

    assert published == output
    assert not staging.exists()
    assert (output / "manifest.json").read_text(encoding="ascii") == ('{"complete":true}\n')


def test_publish_directory_noreplace_preserves_existing_output_and_staging(
    tmp_path: Path,
) -> None:
    staging = tmp_path / ".result.staging"
    output = tmp_path / "result"
    staging.mkdir()
    output.mkdir()
    (staging / "manifest.json").write_text("new\n", encoding="ascii")
    (output / "manifest.json").write_text("existing\n", encoding="ascii")

    with pytest.raises(FileExistsError):
        publish_directory_noreplace(staging, output)

    assert (staging / "manifest.json").read_text(encoding="ascii") == "new\n"
    assert (output / "manifest.json").read_text(encoding="ascii") == "existing\n"


@pytest.mark.parametrize("invalid_name", ["nested/staging", "nested/output"])
def test_publish_directory_noreplace_requires_same_parent(
    tmp_path: Path,
    invalid_name: str,
) -> None:
    staging = tmp_path / ".result.staging"
    output = tmp_path / "result"
    staging.mkdir()
    if invalid_name == "nested/staging":
        nested = tmp_path / "nested"
        nested.mkdir()
        staging = nested / "staging"
        staging.mkdir()
    else:
        output = tmp_path / invalid_name

    with pytest.raises(ValueError, match="same parent"):
        publish_directory_noreplace(staging, output)


def test_publish_directory_noreplace_reports_committed_output_when_parent_fsync_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staging = tmp_path / ".result.staging"
    output = tmp_path / "result"
    staging.mkdir()

    def fail_fsync(_: int) -> None:
        raise OSError("injected parent fsync failure")

    monkeypatch.setattr(
        "ops.evidence.utfpr.locked_test.publisher.os.fsync",
        fail_fsync,
    )

    with pytest.raises(DirectoryPublishDurabilityError) as raised:
        publish_directory_noreplace(staging, output)

    assert raised.value.committed is True
    assert raised.value.output_path == output
    assert not staging.exists()
    assert output.is_dir()
