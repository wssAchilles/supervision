from __future__ import annotations

import argparse
import re
import shutil
import stat
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO

from ops.evidence.upload_to_drive import ensure_folder, upload, write_sha256_sidecar

DEFAULT_SOURCE = Path("/Users/achilles/Downloads")
DEFAULT_THESIS_FOLDER_ID = "1siwRtzYFzXXaaiYX2_itVDX3K-TbEp0n"
FILENAME = re.compile(r"a9_dataset_r(\d{2})_s(\d{2})\.zip", re.IGNORECASE)
_MAX_ZIP_MEMBERS = 100_000


def destination_parts(file: Path) -> tuple[str, str]:
    match = FILENAME.fullmatch(file.name)
    if match is None:
        raise ValueError(f"unsupported TUMTraf filename: {file.name}")
    release, sequence = match.groups()
    return f"R{int(release)}", f"R{int(release)}_S{int(sequence)}"


def validate_zip(file: Path) -> None:
    with zipfile.ZipFile(file) as archive:
        corrupt = archive.testzip()
    if corrupt is not None:
        raise zipfile.BadZipFile(f"{file}: corrupt member {corrupt}")


def _safe_member_parts(member: zipfile.ZipInfo) -> tuple[str, ...]:
    normalized = member.filename.replace("\\", "/")
    path = PurePosixPath(normalized)
    windows_path = PureWindowsPath(member.filename)
    if (
        not normalized
        or path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or ".." in path.parts
    ):
        raise ValueError(f"unsafe ZIP member: {member.filename}")
    if stat.S_ISLNK(member.external_attr >> 16):
        raise ValueError(f"ZIP member is a symbolic link: {member.filename}")
    return path.parts


def safe_extract_zip(
    archive_path: Path | BinaryIO,
    destination: Path,
    *,
    max_uncompressed_bytes: int,
    after_member: Callable[[int], None] | None = None,
) -> Path:
    if max_uncompressed_bytes < 0:
        raise ValueError("max_uncompressed_bytes must be non-negative")
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)

    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        if len(members) > _MAX_ZIP_MEMBERS:
            raise ValueError("ZIP archive exceeds member count limit")
        member_parts = [_safe_member_parts(member) for member in members]
        if sum(member.file_size for member in members) > max_uncompressed_bytes:
            raise ValueError("ZIP archive exceeds extraction budget")
        corrupt = archive.testzip()
        if corrupt is not None:
            raise zipfile.BadZipFile(f"corrupt member {corrupt}")

        created_parents: list[Path] = []
        existing_parent = destination.parent
        while not existing_parent.exists():
            created_parents.append(existing_parent)
            existing_parent = existing_parent.parent
        allocations: dict[tuple[int, int], int] = {}
        allocated_bytes = 0

        def account(path: Path) -> None:
            nonlocal allocated_bytes
            path_stat = path.lstat()
            inode = (path_stat.st_dev, path_stat.st_ino)
            blocks = path_stat.st_blocks * 512
            previous = allocations.get(inode)
            if previous is None:
                allocated_bytes += blocks
            elif blocks > previous:
                allocated_bytes += blocks - previous
            allocations[inode] = max(blocks, previous or 0)

        if after_member is not None:
            parent_stat = existing_parent.lstat()
            allocations[(parent_stat.st_dev, parent_stat.st_ino)] = parent_stat.st_blocks * 512
        temporary: Path | None = None
        extracted_bytes = 0
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(
                tempfile.mkdtemp(
                    prefix=f".{destination.name}.extracting.",
                    dir=destination.parent,
                )
            )
            if after_member is not None:
                for created_parent in reversed(created_parents):
                    account(created_parent)
                account(existing_parent)
                account(temporary)
                after_member(allocated_bytes)
            for member, parts in zip(members, member_parts, strict=True):
                target = temporary.joinpath(*parts)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as source, target.open("xb") as output:
                        while chunk := source.read(1024 * 1024):
                            extracted_bytes += len(chunk)
                            if extracted_bytes > max_uncompressed_bytes:
                                raise ValueError("ZIP archive exceeds extraction budget")
                            output.write(chunk)
                if after_member is not None:
                    current = target
                    while True:
                        account(current)
                        if current == temporary:
                            break
                        current = current.parent
                    after_member(allocated_bytes)
            temporary.replace(destination)
        except BaseException:
            if temporary is not None:
                shutil.rmtree(temporary, ignore_errors=True)
            for created_parent in created_parents:
                try:
                    created_parent.rmdir()
                except OSError:
                    pass
            raise
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and upload completed TUMTraf ZIP files to Google Drive"
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--thesis-folder-id", default=DEFAULT_THESIS_FOLDER_ID)
    parser.add_argument("--skip-zip-check", action="store_true")
    args = parser.parse_args()

    files = sorted(path for path in args.source.iterdir() if FILENAME.fullmatch(path.name))
    if not files:
        raise SystemExit(f"no completed TUMTraf ZIP files found in {args.source}")

    tumtraf_id = ensure_folder(args.thesis_folder_id, "TUMTraf")
    release_ids: dict[str, str] = {}
    for index, file in enumerate(files, start=1):
        release, sequence = destination_parts(file)
        print(f"[{index}/{len(files)}] {file.name} -> TUMTraf/{release}/{sequence}")
        if not args.skip_zip_check:
            print("  checking ZIP integrity...")
            validate_zip(file)
        if release not in release_ids:
            release_ids[release] = ensure_folder(tumtraf_id, release)
        release_id = release_ids[release]
        sequence_id = ensure_folder(release_id, sequence)
        upload(file, sequence_id, file.with_name(f"{file.name}.drive-upload.json"))
        sidecar = write_sha256_sidecar(file)
        upload(
            sidecar,
            sequence_id,
            sidecar.with_name(f"{sidecar.name}.drive-upload.json"),
        )


if __name__ == "__main__":
    main()
