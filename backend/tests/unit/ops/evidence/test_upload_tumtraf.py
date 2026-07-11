import stat
import zipfile
from pathlib import Path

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


@pytest.mark.parametrize("member", ["../escape.txt", "/absolute.txt", "..\\escape.txt"])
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
