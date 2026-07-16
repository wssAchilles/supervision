import stat
import zipfile
from pathlib import Path
from typing import Any

import pytest
from ops.evidence import upload_tumtraf
from ops.evidence.upload_tumtraf import destination_parts


def test_destination_parts() -> None:
    assert destination_parts(Path("a9_dataset_r02_s04.zip")) == ("R2", "R2_S4")


def test_destination_parts_rejects_unrelated_files() -> None:
    with pytest.raises(ValueError, match="unsupported TUMTraf filename"):
        destination_parts(Path("other.zip"))


def test_safe_extract_zip_extracts_valid_archive_atomically(tmp_path: Path) -> None:
    archive = tmp_path / "valid.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset/file.txt", b"evidence")
    destination = tmp_path / "extracted"

    result = upload_tumtraf.safe_extract_zip(
        archive,
        destination,
        max_uncompressed_bytes=100,
    )

    assert result == destination
    assert (destination / "dataset/file.txt").read_bytes() == b"evidence"
    assert list(tmp_path.glob(".extracted.*")) == []


@pytest.mark.parametrize(
    "member",
    [
        "../escape.txt",
        "/absolute.txt",
        "..\\escape.txt",
        "C:..\\escape.txt",
        "C:folder\\file.txt",
    ],
)
def test_safe_extract_zip_rejects_unsafe_paths(tmp_path: Path, member: str) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(member, b"unsafe")
    destination = tmp_path / "extracted"

    with pytest.raises(ValueError, match="unsafe ZIP member"):
        upload_tumtraf.safe_extract_zip(
            archive,
            destination,
            max_uncompressed_bytes=100,
        )

    assert not destination.exists()
    assert list(tmp_path.glob(".extracted.*")) == []


def test_safe_extract_zip_cleans_temporary_directory_after_midway_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "collision.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset", b"already written")
        handle.writestr("dataset/file.txt", b"cannot create below a file")
    destination = tmp_path / "extracted"
    temporary_paths: list[Path] = []
    real_create = upload_tumtraf._create_staging_directory

    def record_staging(parent_fd: int, prefix: str) -> str:
        name = real_create(parent_fd, prefix)
        temporary_paths.append(destination.parent / name)
        return name

    monkeypatch.setattr(upload_tumtraf, "_create_staging_directory", record_staging)

    with pytest.raises(FileExistsError):
        upload_tumtraf.safe_extract_zip(
            archive,
            destination,
            max_uncompressed_bytes=100,
        )

    assert len(temporary_paths) == 1
    assert ".extracting." in temporary_paths[0].name
    assert not temporary_paths[0].exists()
    assert not destination.exists()


def test_safe_extract_zip_rejects_symbolic_links(tmp_path: Path) -> None:
    archive = tmp_path / "symlink.zip"
    link = zipfile.ZipInfo("dataset/link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(link, "target")
    destination = tmp_path / "extracted"

    with pytest.raises(ValueError, match="symbolic link"):
        upload_tumtraf.safe_extract_zip(
            archive,
            destination,
            max_uncompressed_bytes=100,
        )

    assert not destination.exists()


def test_safe_extract_zip_rejects_symlinked_destination(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "valid.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset/file.txt", b"evidence")
    destination = tmp_path / "approved/extracted"
    destination.parent.mkdir()
    external = tmp_path / "outside/extracted"
    external.parent.mkdir()
    destination.symlink_to(external, target_is_directory=True)

    with pytest.raises(RuntimeError):
        upload_tumtraf.safe_extract_zip(
            archive,
            destination,
            max_uncompressed_bytes=100,
        )

    assert destination.is_symlink()
    assert not external.exists()


def test_safe_extract_zip_rejects_symlinked_parent(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "valid.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset/file.txt", b"evidence")
    external_parent = tmp_path / "outside"
    external_parent.mkdir()
    approved_parent = tmp_path / "approved"
    approved_parent.symlink_to(external_parent, target_is_directory=True)
    destination = approved_parent / "extracted"

    with pytest.raises(RuntimeError):
        upload_tumtraf.safe_extract_zip(
            archive,
            destination,
            max_uncompressed_bytes=100,
        )

    assert not (external_parent / "extracted").exists()


def test_safe_extract_zip_rejects_staging_swapped_to_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "valid.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset/file.txt", b"evidence")
    destination = tmp_path / "approved/extracted"
    destination.parent.mkdir()
    external = tmp_path / "outside"
    external.mkdir()
    real_open = upload_tumtraf._open_staging_directory

    def swap_staging(parent_fd: int, name: str) -> tuple[int, Any]:
        staging = destination.parent / name
        staging.rmdir()
        staging.symlink_to(external, target_is_directory=True)
        return real_open(parent_fd, name)

    monkeypatch.setattr(upload_tumtraf, "_open_staging_directory", swap_staging)

    with pytest.raises(RuntimeError, match="staging"):
        upload_tumtraf.safe_extract_zip(
            archive,
            destination,
            max_uncompressed_bytes=100,
        )

    assert not (external / "dataset/file.txt").exists()
    assert not destination.exists()


def test_safe_extract_zip_removes_staging_symlink_published_during_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "valid.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset/file.txt", b"evidence")
    destination = tmp_path / "approved/extracted"
    destination.parent.mkdir()
    external = tmp_path / "outside"
    external.mkdir()
    real_replace = upload_tumtraf.os.replace

    def swap_before_replace(
        source: str,
        target: str,
        *,
        src_dir_fd: int,
        dst_dir_fd: int,
    ) -> None:
        upload_tumtraf.os.rename(
            source,
            f"{source}.original",
            src_dir_fd=src_dir_fd,
            dst_dir_fd=src_dir_fd,
        )
        upload_tumtraf.os.symlink(
            external,
            source,
            target_is_directory=True,
            dir_fd=src_dir_fd,
        )
        real_replace(
            source,
            target,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
        )

    monkeypatch.setattr(upload_tumtraf.os, "replace", swap_before_replace)

    with pytest.raises(RuntimeError, match="does not match staging"):
        upload_tumtraf.safe_extract_zip(
            archive,
            destination,
            max_uncompressed_bytes=100,
        )

    assert not destination.is_symlink()
    assert not (external / "dataset/file.txt").exists()


def test_safe_extract_zip_rejects_archive_over_budget(tmp_path: Path) -> None:
    archive = tmp_path / "large.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset/file.txt", b"12345")
    destination = tmp_path / "extracted"

    with pytest.raises(ValueError, match="exceeds extraction budget"):
        upload_tumtraf.safe_extract_zip(
            archive,
            destination,
            max_uncompressed_bytes=4,
        )

    assert not destination.exists()
    assert list(tmp_path.glob(".extracted.*")) == []


def test_safe_extract_zip_rejects_too_many_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "many.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset/one.txt", b"1")
        handle.writestr("dataset/two.txt", b"2")
    destination = tmp_path / "extracted"
    monkeypatch.setattr(upload_tumtraf, "_MAX_ZIP_MEMBERS", 1, raising=False)

    with pytest.raises(ValueError, match="member count"):
        upload_tumtraf.safe_extract_zip(
            archive,
            destination,
            max_uncompressed_bytes=100,
        )

    assert not destination.exists()


def test_safe_extract_zip_validates_crc_before_creating_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as handle:
        handle.writestr("dataset/file.txt", b"evidence")
    payload = bytearray(archive.read_bytes())
    payload[payload.index(b"evidence")] ^= 1
    archive.write_bytes(payload)
    monkeypatch.setattr(
        upload_tumtraf,
        "_create_staging_directory",
        lambda *_args, **_kwargs: pytest.fail("corrupt ZIP must fail before staging"),
    )

    destination = tmp_path / "new/nested/extracted"
    with pytest.raises(zipfile.BadZipFile, match="corrupt member"):
        upload_tumtraf.safe_extract_zip(
            archive,
            destination,
            max_uncompressed_bytes=100,
        )

    assert not (tmp_path / "new").exists()


def test_safe_extract_zip_reports_only_new_allocated_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "valid.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset/file.txt", b"evidence")
    real_open = upload_tumtraf._open_destination_parent

    def inflated_existing_allocation(destination: Path):
        resolved, directory_fds, allocations, created = real_open(destination)
        tmp_stat = tmp_path.stat()
        allocations[(tmp_stat.st_dev, tmp_stat.st_ino)] = 100 * 512
        return resolved, directory_fds, allocations, created

    monkeypatch.setattr(
        upload_tumtraf,
        "_open_destination_parent",
        inflated_existing_allocation,
    )
    observed: list[int] = []

    upload_tumtraf.safe_extract_zip(
        archive,
        tmp_path / "new/nested/extracted",
        max_uncompressed_bytes=100,
        after_member=observed.append,
    )

    assert observed
    assert observed[0] < 100 * 512
