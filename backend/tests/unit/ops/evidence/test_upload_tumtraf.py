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
    real_mkdtemp = upload_tumtraf.tempfile.mkdtemp

    def record_mkdtemp(*args: Any, **kwargs: Any) -> str:
        path = Path(real_mkdtemp(*args, **kwargs))
        temporary_paths.append(path)
        return str(path)

    monkeypatch.setattr(upload_tumtraf.tempfile, "mkdtemp", record_mkdtemp)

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
        upload_tumtraf.tempfile,
        "mkdtemp",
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
    real_lstat = Path.lstat

    class FakeStat:
        def __init__(self, path: Path) -> None:
            path_stat = real_lstat(path)
            self.st_dev = path_stat.st_dev
            self.st_ino = path_stat.st_ino
            self.st_blocks = 100 if path == tmp_path else path_stat.st_blocks

    monkeypatch.setattr(Path, "lstat", lambda path: FakeStat(path))
    observed: list[int] = []

    upload_tumtraf.safe_extract_zip(
        archive,
        tmp_path / "new/nested/extracted",
        max_uncompressed_bytes=100,
        after_member=observed.append,
    )

    assert observed
    assert observed[0] < 100 * 512
