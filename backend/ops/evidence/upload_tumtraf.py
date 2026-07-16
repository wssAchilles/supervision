from __future__ import annotations

import argparse
import os
import re
import secrets
import stat
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO

from ops.evidence.upload_to_drive import (
    _close_directory_fds,
    _directory_path_matches,
    _open_destination_parent,
    _path_matches_inode,
    ensure_folder,
    upload,
    write_sha256_sidecar,
)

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
        or not path.parts
        or path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or ".." in path.parts
    ):
        raise ValueError(f"unsafe ZIP member: {member.filename}")
    if stat.S_ISLNK(member.external_attr >> 16):
        raise ValueError(f"ZIP member is a symbolic link: {member.filename}")
    return path.parts


def _create_staging_directory(parent_fd: int, prefix: str) -> str:
    for _ in range(100):
        name = f"{prefix}{secrets.token_hex(8)}"
        try:
            os.mkdir(name, 0o700, dir_fd=parent_fd)
        except FileExistsError:
            continue
        return name
    raise RuntimeError("could not allocate a unique ZIP staging directory")


def _open_staging_directory(parent_fd: int, name: str) -> tuple[int, os.stat_result]:
    try:
        descriptor = os.open(
            name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise RuntimeError("ZIP staging directory is not safe") from exc
    path_stat = os.fstat(descriptor)
    if not stat.S_ISDIR(path_stat.st_mode):
        os.close(descriptor)
        raise RuntimeError("ZIP staging directory is not safe")
    return descriptor, path_stat


def _open_member_directory(root_fd: int, parts: tuple[str, ...]) -> int:
    descriptor = os.dup(root_fd)
    try:
        for component in parts:
            try:
                os.mkdir(component, 0o777, dir_fd=descriptor)
            except FileExistsError:
                pass
            try:
                child = os.open(
                    component,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=descriptor,
                )
            except NotADirectoryError as exc:
                raise FileExistsError(component) from exc
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _remove_tree_contents(directory_fd: int) -> None:
    with os.scandir(directory_fd) as entries:
        for entry in entries:
            entry_stat = entry.stat(follow_symlinks=False)
            if stat.S_ISDIR(entry_stat.st_mode):
                child_fd = os.open(
                    entry.name,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=directory_fd,
                )
                try:
                    _remove_tree_contents(child_fd)
                finally:
                    os.close(child_fd)
                os.rmdir(entry.name, dir_fd=directory_fd)
            else:
                os.unlink(entry.name, dir_fd=directory_fd)


def _remove_staging_name(parent_fd: int, name: str) -> None:
    try:
        path_stat = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(path_stat.st_mode):
        try:
            os.rmdir(name, dir_fd=parent_fd)
        except OSError:
            pass
    else:
        os.unlink(name, dir_fd=parent_fd)


def safe_extract_zip(
    archive_path: Path | BinaryIO,
    destination: Path,
    *,
    max_uncompressed_bytes: int,
    after_member: Callable[[int], None] | None = None,
) -> Path:
    if max_uncompressed_bytes < 0:
        raise ValueError("max_uncompressed_bytes must be non-negative")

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

        destination, directory_fds, allocations, created_directories = (
            _open_destination_parent(destination)
        )
        parent_fd = directory_fds[-1]
        parent_stat = os.fstat(parent_fd)
        allocated_bytes = 0

        def account(path_stat: os.stat_result) -> None:
            nonlocal allocated_bytes
            inode = (path_stat.st_dev, path_stat.st_ino)
            blocks = path_stat.st_blocks * 512
            previous = allocations.get(inode)
            if previous is None:
                allocated_bytes += blocks
            elif blocks > previous:
                allocated_bytes += blocks - previous
            allocations[inode] = max(blocks, previous or 0)

        staging_name: str | None = None
        staging_fd: int | None = None
        staging_stat: os.stat_result | None = None
        published = False
        extracted_bytes = 0
        try:
            destination_stat = os.stat(
                destination.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        except BaseException:
            _close_directory_fds(directory_fds)
            raise
        else:
            _close_directory_fds(directory_fds)
            if stat.S_ISLNK(destination_stat.st_mode):
                raise RuntimeError("ZIP extraction destination is a symbolic link")
            raise FileExistsError(destination)

        try:
            staging_name = _create_staging_directory(
                parent_fd,
                prefix=f".{destination.name}.extracting.",
            )
            try:
                staging_fd, staging_stat = _open_staging_directory(
                    parent_fd,
                    staging_name,
                )
            except BaseException:
                _remove_staging_name(parent_fd, staging_name)
                raise
            if after_member is not None:
                for directory_fd in directory_fds:
                    account(os.fstat(directory_fd))
                account(staging_stat)
                after_member(allocated_bytes)
            for member, parts in zip(members, member_parts, strict=True):
                if member.is_dir():
                    member_fd = _open_member_directory(staging_fd, parts)
                    os.close(member_fd)
                else:
                    member_parent_fd = _open_member_directory(staging_fd, parts[:-1])
                    try:
                        output_fd = os.open(
                            parts[-1],
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            0o666,
                            dir_fd=member_parent_fd,
                        )
                    finally:
                        os.close(member_parent_fd)
                    with os.fdopen(output_fd, "wb") as output:
                        with archive.open(member) as source:
                            while chunk := source.read(1024 * 1024):
                                extracted_bytes += len(chunk)
                                if extracted_bytes > max_uncompressed_bytes:
                                    raise ValueError("ZIP archive exceeds extraction budget")
                                output.write(chunk)
                if after_member is not None:
                    for depth in range(len(parts), 0, -1):
                        account(
                            os.stat(
                                "/".join(parts[:depth]),
                                dir_fd=staging_fd,
                                follow_symlinks=False,
                            )
                        )
                    account(os.fstat(staging_fd))
                    after_member(allocated_bytes)

            staging_stat = os.fstat(staging_fd)
            if not _path_matches_inode(
                Path(staging_name),
                staging_stat,
                directory_fd=parent_fd,
            ):
                raise RuntimeError("ZIP staging directory changed before promotion")
            if not _directory_path_matches(destination.parent, parent_stat):
                raise RuntimeError("ZIP destination parent changed before promotion")
            try:
                os.stat(
                    destination.name,
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError(destination)
            os.replace(
                staging_name,
                destination.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
            published = True
            if not _path_matches_inode(
                destination,
                os.fstat(staging_fd),
                directory_fd=parent_fd,
            ):
                raise RuntimeError("promoted ZIP destination does not match staging")
            if not _directory_path_matches(destination.parent, parent_stat):
                raise RuntimeError("ZIP destination parent changed after promotion")
        except BaseException:
            if staging_fd is not None and staging_stat is not None:
                try:
                    _remove_tree_contents(staging_fd)
                except OSError:
                    pass
                cleanup_name = destination.name if published else staging_name
                if cleanup_name is not None and _path_matches_inode(
                    Path(cleanup_name),
                    staging_stat,
                    directory_fd=parent_fd,
                ):
                    try:
                        os.rmdir(cleanup_name, dir_fd=parent_fd)
                    except OSError:
                        pass
                elif published:
                    try:
                        cleanup_stat = os.stat(
                            destination.name,
                            dir_fd=parent_fd,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        pass
                    else:
                        if stat.S_ISLNK(cleanup_stat.st_mode):
                            os.unlink(destination.name, dir_fd=parent_fd)
            elif staging_name is not None:
                _remove_staging_name(parent_fd, staging_name)
            for created_parent_fd, component in reversed(created_directories):
                try:
                    os.rmdir(component, dir_fd=created_parent_fd)
                except OSError:
                    pass
            raise
        finally:
            if staging_fd is not None:
                os.close(staging_fd)
            _close_directory_fds(directory_fds)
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
