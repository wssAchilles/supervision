from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, BinaryIO, cast

from ops.evidence.core import sha256_file

DRIVE_API = "https://www.googleapis.com/drive/v3/files"
UPLOAD_API = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable"
CHUNK_SIZE = 32 * 1024 * 1024
DOWNLOAD_CHUNK_SIZE = 1024 * 1024
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
_UNSATISFIED_CONTENT_RANGE = re.compile(r"bytes \*/(\d+)")


def _token() -> str:
    result = subprocess.run(
        ["gcloud", "auth", "print-access-token"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _request(
    url: str,
    token: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    request_headers = {"Authorization": f"Bearer {token}", **(headers or {})}
    request = urllib.request.Request(
        url,
        data=data,
        headers=request_headers,
        method=method,
    )
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), error.read()
        except (TimeoutError, urllib.error.URLError):
            if attempt == 7:
                raise
            time.sleep(min(2**attempt, 30))
    raise AssertionError("unreachable")


def _existing_file(token: str, folder_id: str, name: str) -> dict[str, Any] | None:
    escaped_name = name.replace("'", "\\'")
    query = f"'{folder_id}' in parents and trashed=false and name='{escaped_name}'"
    fields = "files(id,name,size,md5Checksum)"
    url = f"{DRIVE_API}?{urllib.parse.urlencode({'q': query, 'fields': fields})}"
    status, _, body = _request(url, token)
    if status != 200:
        raise RuntimeError(f"Drive list failed with HTTP {status}: {body.decode(errors='replace')}")
    files = json.loads(body)["files"]
    return files[0] if files else None


def ensure_folder(parent_id: str, name: str) -> str:
    """Return an existing Drive child folder ID, or create it."""
    token = _token()
    escaped_name = name.replace("'", "\\'")
    query = (
        f"'{parent_id}' in parents and trashed=false and "
        f"mimeType='application/vnd.google-apps.folder' and name='{escaped_name}'"
    )
    url = f"{DRIVE_API}?{urllib.parse.urlencode({'q': query, 'fields': 'files(id,name)'})}"
    status, _, body = _request(url, token)
    if status != 200:
        raise RuntimeError(f"Drive folder lookup failed with HTTP {status}")
    folders = json.loads(body)["files"]
    if folders:
        return str(folders[0]["id"])

    metadata = json.dumps(
        {
            "name": name,
            "parents": [parent_id],
            "mimeType": "application/vnd.google-apps.folder",
        }
    ).encode()
    status, _, body = _request(
        DRIVE_API,
        token,
        method="POST",
        data=metadata,
        headers={"Content-Type": "application/json; charset=UTF-8"},
    )
    if status != 200:
        raise RuntimeError(f"Drive folder creation failed with HTTP {status}")
    return str(json.loads(body)["id"])


def _start_session(token: str, file: Path, folder_id: str) -> str:
    metadata = json.dumps({"name": file.name, "parents": [folder_id]}).encode()
    status, headers, body = _request(
        UPLOAD_API,
        token,
        method="POST",
        data=metadata,
        headers={
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(file.stat().st_size),
            "X-Upload-Content-Type": "application/octet-stream",
        },
    )
    location = headers.get("Location") or headers.get("location")
    if status != 200 or not location:
        raise RuntimeError(
            f"Drive upload session creation failed with HTTP {status}: "
            f"{body.decode(errors='replace')}"
        )
    return location


def _load_session(
    state_file: Path,
    file: Path,
    folder_id: str,
    sha256: str,
) -> str | None:
    if not state_file.exists():
        return None
    state = json.loads(state_file.read_text())
    stat = file.stat()
    if (
        state.get("file") == str(file.resolve())
        and state.get("size") == stat.st_size
        and state.get("mtime_ns") == stat.st_mtime_ns
        and state.get("folder_id") == folder_id
        and state.get("sha256") == sha256
    ):
        return str(state["session_url"])
    raise RuntimeError(f"Upload state does not match the current file: {state_file}")


def _save_session(
    state_file: Path,
    file: Path,
    folder_id: str,
    session_url: str,
    sha256: str,
) -> None:
    stat = file.stat()
    state_file.write_text(
        json.dumps(
            {
                "file": str(file.resolve()),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "folder_id": folder_id,
                "session_url": session_url,
                "sha256": sha256,
            },
            indent=2,
        )
    )
    state_file.chmod(0o600)


def _uploaded_bytes(token: str, session_url: str, total: int) -> int:
    status, headers, body = _request(
        session_url,
        token,
        method="PUT",
        data=b"",
        headers={"Content-Length": "0", "Content-Range": f"bytes */{total}"},
    )
    if status in {200, 201}:
        return total
    if status == 308:
        byte_range = headers.get("Range") or headers.get("range")
        return int(byte_range.rsplit("-", 1)[1]) + 1 if byte_range else 0
    if status in {404, 410}:
        return -1
    raise RuntimeError(
        f"Drive upload status failed with HTTP {status}: {body.decode(errors='replace')}"
    )


def _md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_remote_id(remote: dict[str, Any], file: Path, md5: str) -> str:
    remote_id = str(remote.get("id") or "")
    if not remote_id:
        raise RuntimeError(f"Drive metadata for {file.name} has no file ID")
    if int(remote.get("size", -1)) != file.stat().st_size:
        raise RuntimeError(f"Drive file {remote_id} has a different size")
    if str(remote.get("md5Checksum") or "").lower() != md5.lower():
        raise RuntimeError(f"Drive file {remote_id} has an MD5 mismatch")
    return remote_id


def write_sha256_sidecar(file: Path, sha256: str | None = None) -> Path:
    file = file.resolve()
    digest = sha256 or sha256_file(file)
    sidecar = file.with_name(f"{file.name}.sha256")
    expected = f"{digest}  {file.name}\n"
    if sidecar.exists() and sidecar.read_text(encoding="ascii") != expected:
        raise RuntimeError(f"SHA256 sidecar does not match {file}: {sidecar}")
    sidecar.write_text(expected, encoding="ascii")
    return sidecar


def upload(file: Path, folder_id: str, state_file: Path) -> str:
    file = file.resolve()
    if not file.is_file():
        raise FileNotFoundError(file)

    local_sha256 = sha256_file(file)
    local_md5 = _md5_file(file)
    token = _token()
    token_created = time.monotonic()
    existing = _existing_file(token, folder_id, file.name)
    if existing:
        remote_id = _verified_remote_id(existing, file, local_md5)
        print(f"already uploaded: {remote_id}")
        return remote_id

    session_url = _load_session(state_file, file, folder_id, local_sha256)
    if session_url is None:
        session_url = _start_session(token, file, folder_id)
        _save_session(state_file, file, folder_id, session_url, local_sha256)

    total = file.stat().st_size
    offset = _uploaded_bytes(token, session_url, total)
    if offset < 0:
        session_url = _start_session(token, file, folder_id)
        _save_session(state_file, file, folder_id, session_url, local_sha256)
        offset = 0

    started = time.monotonic()
    initial_offset = offset
    with file.open("rb") as source:
        source.seek(offset)
        while offset < total:
            if time.monotonic() - token_created > 3_000:
                token = _token()
                token_created = time.monotonic()
            chunk = source.read(min(CHUNK_SIZE, total - offset))
            end = offset + len(chunk) - 1
            uploaded = False
            for attempt in range(8):
                try:
                    status, _, body = _request(
                        session_url,
                        token,
                        method="PUT",
                        data=chunk,
                        headers={
                            "Content-Type": "application/octet-stream",
                            "Content-Length": str(len(chunk)),
                            "Content-Range": f"bytes {offset}-{end}/{total}",
                        },
                    )
                    if status == 401:
                        token = _token()
                        token_created = time.monotonic()
                        continue
                    if status in {200, 201}:
                        if end != total - 1:
                            raise RuntimeError(
                                "Drive reported upload completion before final chunk"
                            )
                        uploaded = True
                        break
                    if status == 308:
                        if end == total - 1 and _uploaded_bytes(
                            token,
                            session_url,
                            total,
                        ) != total:
                            raise RuntimeError("final chunk was not committed")
                        uploaded = True
                        break
                    raise RuntimeError(
                        f"chunk upload failed with HTTP {status}: "
                        f"{body.decode(errors='replace')}"
                    )
                except (TimeoutError, urllib.error.URLError):
                    if attempt == 7:
                        raise
                    time.sleep(min(2**attempt, 30))
            if not uploaded:
                raise RuntimeError("chunk upload authentication retries exhausted")
            offset = end + 1
            elapsed = max(time.monotonic() - started, 0.001)
            speed = ((offset - initial_offset) / 1024**2) / elapsed
            print(f"\r{offset / total:6.2%}  {speed:,.1f} MiB/s", end="", flush=True)

    print()
    completed = _existing_file(token, folder_id, file.name)
    if completed is None:
        raise RuntimeError(f"Drive upload completed but {file.name} was not found")
    remote_id = _verified_remote_id(completed, file, local_md5)
    state_file.unlink(missing_ok=True)
    print(f"uploaded: {file.name}")
    return remote_id


def _header(headers: Any, name: str) -> str | None:
    for key, value in headers.items():
        if str(key).lower() == name.lower():
            return str(value)
    return None


def _open_destination_parent(
    destination: Path,
) -> tuple[
    Path,
    tuple[int, ...],
    dict[tuple[int, int], int],
    tuple[tuple[int, str], ...],
]:
    destination = Path(os.path.abspath(destination))
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory_fds: list[int] = []
    existing_allocations: dict[tuple[int, int], int] = {}
    created_directories: list[tuple[int, str]] = []
    try:
        directory_fds.append(os.open(destination.anchor, flags))
        root_stat = os.fstat(directory_fds[-1])
        existing_allocations[(root_stat.st_dev, root_stat.st_ino)] = root_stat.st_blocks * 512
        for component in destination.parent.parts[1:]:
            parent_fd = directory_fds[-1]
            try:
                os.mkdir(component, dir_fd=parent_fd)
            except FileExistsError:
                created = False
            else:
                created = True
            directory_fds.append(os.open(component, flags, dir_fd=parent_fd))
            path_stat = os.fstat(directory_fds[-1])
            if created:
                created_directories.append((parent_fd, component))
            else:
                existing_allocations[(path_stat.st_dev, path_stat.st_ino)] = (
                    path_stat.st_blocks * 512
                )
    except BaseException as exc:
        for parent_fd, component in reversed(created_directories):
            try:
                os.rmdir(component, dir_fd=parent_fd)
            except OSError:
                pass
        _close_directory_fds(directory_fds)
        if isinstance(exc, OSError):
            raise RuntimeError("destination parent is not a safe directory") from exc
        raise
    return (
        destination,
        tuple(directory_fds),
        existing_allocations,
        tuple(created_directories),
    )


def _close_directory_fds(directory_fds: tuple[int, ...] | list[int]) -> None:
    for directory_fd in reversed(directory_fds):
        os.close(directory_fd)


def _directory_path_matches(path: Path, expected: os.stat_result) -> bool:
    try:
        actual = path.lstat()
    except OSError:
        return False
    return (
        stat.S_ISDIR(actual.st_mode)
        and actual.st_dev == expected.st_dev
        and actual.st_ino == expected.st_ino
    )


def _path_stat(path: Path, *, directory_fd: int | None = None) -> os.stat_result | None:
    try:
        if directory_fd is None:
            return path.lstat()
        return os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _unlink_path(path: Path, *, directory_fd: int, missing_ok: bool = False) -> None:
    try:
        os.unlink(path.name, dir_fd=directory_fd)
    except FileNotFoundError:
        if not missing_ok:
            raise


def _verify_download(
    path: Path,
    *,
    expected_size: int,
    expected_sha256: str | None,
    expected_md5: str | None,
    directory_fd: int | None = None,
) -> bool:
    try:
        descriptor = os.open(
            path if directory_fd is None else path.name,
            os.O_RDONLY | os.O_NOFOLLOW,
            dir_fd=directory_fd,
        )
    except OSError:
        return False
    try:
        verified_stat = _verify_download_descriptor(
            descriptor,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
            expected_md5=expected_md5,
        )
        return verified_stat is not None and _path_matches_stat(
            path,
            verified_stat,
            directory_fd=directory_fd,
        )
    finally:
        os.close(descriptor)


def download(
    file_id: str,
    destination: Path,
    *,
    expected_size: int,
    expected_sha256: str | None,
    expected_md5: str | None = None,
) -> Path:
    if not file_id:
        raise ValueError("Drive file ID is required")
    if expected_size < 0:
        raise ValueError("expected_size must be non-negative")
    if not expected_sha256 and not expected_md5:
        raise ValueError("at least one expected checksum is required")
    destination, directory_fds, _, _ = _open_destination_parent(destination)
    parent_fd = directory_fds[-1]
    parent_stat = os.fstat(parent_fd)
    part = destination.with_name(f"{destination.name}.part")
    try:
        destination_stat = _path_stat(destination, directory_fd=parent_fd)
        if destination_stat is not None:
            if (
                not stat.S_ISREG(destination_stat.st_mode)
                or destination_stat.st_nlink != 1
            ):
                raise RuntimeError("download destination must be an unlinked regular file")
            if _verify_download(
                destination,
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                expected_md5=expected_md5,
                directory_fd=parent_fd,
            ):
                if not _directory_path_matches(destination.parent, parent_stat):
                    raise RuntimeError("download destination parent changed")
                return destination
            raise RuntimeError(
                f"existing destination failed checksum verification: {destination}"
            )

        part_stat = _download_part_stat(part, directory_fd=parent_fd)
        if part_stat is not None and part_stat.st_size > expected_size:
            _unlink_path(part, directory_fd=parent_fd)
        token = _token()
        url = f"{DRIVE_API}/{urllib.parse.quote(file_id, safe='')}?alt=media"
        full_restart_used = False

        while True:
            offset = _download_part_size(part, directory_fd=parent_fd)
            headers = {"Authorization": f"Bearer {token}"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            try:
                response = urllib.request.urlopen(request, timeout=120)
            except urllib.error.HTTPError as error:
                if error.code != 416:
                    raise RuntimeError(
                        f"Drive download failed with HTTP {error.code}"
                    ) from error
                content_range = _header(error.headers or {}, "Content-Range")
                match = _UNSATISFIED_CONTENT_RANGE.fullmatch(content_range or "")
                if match is None or int(match.group(1)) != expected_size:
                    raise RuntimeError(
                        f"unexpected HTTP 416 Content-Range: {content_range!r}"
                    ) from error
                if offset == expected_size:
                    if _promote_verified_download(
                        part,
                        destination,
                        expected_size=expected_size,
                        expected_sha256=expected_sha256,
                        expected_md5=expected_md5,
                        directory_fd=parent_fd,
                        parent_stat=parent_stat,
                    ):
                        return destination
                    _unlink_path(part, directory_fd=parent_fd, missing_ok=True)
                    if full_restart_used:
                        raise RuntimeError(
                            "downloaded file failed checksum verification"
                        ) from error
                    full_restart_used = True
                    continue
                if offset >= expected_size:
                    _unlink_path(part, directory_fd=parent_fd, missing_ok=True)
                    continue
                raise RuntimeError(
                    "Drive returned HTTP 416 before the expected file size"
                ) from error

            with response:
                status = int(response.status)
                if status == 200:
                    if offset:
                        if full_restart_used:
                            raise RuntimeError("Drive ignored Range more than once")
                        full_restart_used = True
                    mode = "wb"
                    response_end = None
                    response_limit = expected_size
                elif status == 206:
                    content_range = _header(response.headers, "Content-Range")
                    match = _CONTENT_RANGE.fullmatch(content_range or "")
                    if match is None:
                        raise RuntimeError(f"invalid Content-Range: {content_range!r}")
                    start, response_end, total = map(int, match.groups())
                    if (
                        start != offset
                        or response_end < start
                        or response_end >= total
                        or total != expected_size
                    ):
                        raise RuntimeError(f"unexpected Content-Range: {content_range}")
                    mode = "wb" if offset == 0 else "ab"
                    response_limit = response_end + 1
                else:
                    raise RuntimeError(f"Drive download failed with HTTP {status}")

                before = (
                    _download_part_size(part, directory_fd=parent_fd)
                    if mode == "ab"
                    else 0
                )
                remaining = response_limit - before
                exceeded = False
                with _open_download_part(
                    part,
                    mode,
                    directory_fd=parent_fd,
                ) as target:
                    while chunk := response.read(
                        min(DOWNLOAD_CHUNK_SIZE, remaining + 1)
                    ):
                        if len(chunk) > remaining:
                            exceeded = True
                            break
                        target.write(chunk)
                        remaining -= len(chunk)
                if exceeded:
                    _unlink_path(part, directory_fd=parent_fd, missing_ok=True)
                    raise RuntimeError("Drive download exceeded the expected response size")
                current = _download_part_size(part, directory_fd=parent_fd)
                if current <= before:
                    raise RuntimeError("Drive download made no progress")
                if status == 206:
                    assert response_end is not None
                    if current != response_end + 1:
                        raise RuntimeError("downloaded bytes do not match Content-Range")
                if current < expected_size:
                    continue

            if not _promote_verified_download(
                part,
                destination,
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                expected_md5=expected_md5,
                directory_fd=parent_fd,
                parent_stat=parent_stat,
            ):
                _unlink_path(part, directory_fd=parent_fd, missing_ok=True)
                if full_restart_used:
                    raise RuntimeError("downloaded file failed checksum verification")
                full_restart_used = True
                continue
            return destination
    finally:
        _close_directory_fds(directory_fds)


def _verify_download_descriptor(
    descriptor: int,
    *,
    expected_size: int,
    expected_sha256: str | None,
    expected_md5: str | None,
) -> os.stat_result | None:
    before = os.fstat(descriptor)
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_nlink != 1
        or before.st_size != expected_size
    ):
        return None
    sha256 = hashlib.sha256() if expected_sha256 is not None else None
    md5 = (
        hashlib.md5(usedforsecurity=False) if expected_md5 is not None else None
    )
    os.lseek(descriptor, 0, os.SEEK_SET)
    while chunk := os.read(descriptor, DOWNLOAD_CHUNK_SIZE):
        if sha256 is not None:
            sha256.update(chunk)
        if md5 is not None:
            md5.update(chunk)
    after = os.fstat(descriptor)
    if _verification_snapshot(before) != _verification_snapshot(after):
        return None
    if expected_sha256 is not None and sha256 is not None:
        if sha256.hexdigest().lower() != expected_sha256.lower():
            return None
    if expected_md5 is not None and md5 is not None:
        if md5.hexdigest().lower() != expected_md5.lower():
            return None
    return after


def _promote_verified_download(
    part: Path,
    destination: Path,
    *,
    expected_size: int,
    expected_sha256: str | None,
    expected_md5: str | None,
    directory_fd: int | None = None,
    parent_stat: os.stat_result | None = None,
) -> bool:
    owned_directory_fds: tuple[int, ...] = ()
    if directory_fd is None:
        original_part = Path(os.path.abspath(part))
        destination, owned_directory_fds, _, _ = _open_destination_parent(destination)
        if original_part.parent != destination.parent:
            _close_directory_fds(owned_directory_fds)
            raise ValueError("download part and destination must share a parent")
        part = destination.with_name(original_part.name)
        directory_fd = owned_directory_fds[-1]
        parent_stat = os.fstat(directory_fd)
    elif parent_stat is None:
        parent_stat = os.fstat(directory_fd)
    assert directory_fd is not None

    try:
        descriptor = os.open(
            part.name,
            os.O_RDONLY | os.O_NOFOLLOW,
            dir_fd=directory_fd,
        )
    except OSError as exc:
        _close_directory_fds(owned_directory_fds)
        raise RuntimeError("could not safely open download part for promotion") from exc
    verified_stat: os.stat_result | None = None
    published = False
    try:
        verified_stat = _verify_download_descriptor(
            descriptor,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
            expected_md5=expected_md5,
        )
        if verified_stat is None:
            return False
        if not _path_matches_stat(
            part,
            verified_stat,
            directory_fd=directory_fd,
        ):
            raise RuntimeError("download part changed before promotion")
        assert parent_stat is not None
        if not _directory_path_matches(destination.parent, parent_stat):
            raise RuntimeError("download destination parent changed before promotion")
        os.replace(
            part.name,
            destination.name,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
        published = True
        promoted_stat = os.fstat(descriptor)
        if (
            _published_file_snapshot(verified_stat)
            != _published_file_snapshot(promoted_stat)
            or not _path_matches_stat(
                destination,
                promoted_stat,
                directory_fd=directory_fd,
            )
        ):
            raise RuntimeError("promoted download path does not match verified file")
        if not _directory_path_matches(destination.parent, parent_stat):
            raise RuntimeError("download destination parent changed after promotion")
        return True
    except BaseException:
        cleanup_path = destination if published else part
        if verified_stat is not None and _path_matches_inode(
            cleanup_path,
            verified_stat,
            directory_fd=directory_fd,
        ):
            _unlink_path(cleanup_path, directory_fd=directory_fd, missing_ok=True)
        elif published:
            cleanup_stat = _path_stat(destination, directory_fd=directory_fd)
            if cleanup_stat is not None and stat.S_ISLNK(cleanup_stat.st_mode):
                _unlink_path(destination, directory_fd=directory_fd, missing_ok=True)
        raise
    finally:
        os.close(descriptor)
        _close_directory_fds(owned_directory_fds)


def _path_matches_stat(
    path: Path,
    expected: os.stat_result,
    *,
    directory_fd: int | None = None,
) -> bool:
    actual = _path_stat(path, directory_fd=directory_fd)
    if actual is None:
        return False
    return _verification_snapshot(actual) == _verification_snapshot(expected)


def _path_matches_inode(
    path: Path,
    expected: os.stat_result,
    *,
    directory_fd: int | None = None,
) -> bool:
    actual = _path_stat(path, directory_fd=directory_fd)
    return actual is not None and (
        actual.st_dev,
        actual.st_ino,
        actual.st_mode,
    ) == (
        expected.st_dev,
        expected.st_ino,
        expected.st_mode,
    )


def _verification_snapshot(path_stat: os.stat_result) -> tuple[int, ...]:
    return (
        path_stat.st_dev,
        path_stat.st_ino,
        path_stat.st_mode,
        path_stat.st_nlink,
        path_stat.st_size,
        path_stat.st_mtime_ns,
        path_stat.st_ctime_ns,
    )


def _published_file_snapshot(path_stat: os.stat_result) -> tuple[int, ...]:
    return (
        path_stat.st_dev,
        path_stat.st_ino,
        path_stat.st_mode,
        path_stat.st_nlink,
        path_stat.st_size,
        path_stat.st_mtime_ns,
    )


def _download_part_stat(
    path: Path,
    *,
    directory_fd: int | None = None,
) -> os.stat_result | None:
    path_stat = _path_stat(path, directory_fd=directory_fd)
    if path_stat is None:
        return None
    if stat.S_ISLNK(path_stat.st_mode):
        raise RuntimeError("download part is a symbolic link")
    if not stat.S_ISREG(path_stat.st_mode) or path_stat.st_nlink != 1:
        raise RuntimeError("download part must be an unlinked regular file")
    return path_stat


def _download_part_size(path: Path, *, directory_fd: int | None = None) -> int:
    path_stat = _download_part_stat(path, directory_fd=directory_fd)
    return 0 if path_stat is None else path_stat.st_size


def _open_download_part(
    path: Path,
    mode: str,
    *,
    directory_fd: int | None = None,
) -> BinaryIO:
    flags = os.O_WRONLY | os.O_NOFOLLOW
    if mode == "wb":
        flags |= os.O_CREAT
    elif mode == "ab":
        flags |= os.O_APPEND
    else:
        raise ValueError(f"unsupported download mode: {mode}")
    try:
        descriptor = os.open(
            path if directory_fd is None else path.name,
            flags,
            0o600,
            dir_fd=directory_fd,
        )
    except OSError as exc:
        raise RuntimeError("could not safely open download part") from exc
    try:
        path_stat = os.fstat(descriptor)
        if not stat.S_ISREG(path_stat.st_mode) or path_stat.st_nlink != 1:
            raise RuntimeError("download part must be an unlinked regular file")
        if mode == "wb":
            os.ftruncate(descriptor, 0)
        return cast(BinaryIO, os.fdopen(descriptor, mode))
    except BaseException:
        os.close(descriptor)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable upload to a Google Drive folder")
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--folder-id", required=True)
    parser.add_argument("--state-file", type=Path)
    parser.add_argument("--write-sha256-sidecar", action="store_true")
    args = parser.parse_args()
    state_file = args.state_file or args.file.with_name(f"{args.file.name}.drive-upload.json")
    upload(args.file, args.folder_id, state_file)
    if args.write_sha256_sidecar:
        sidecar = write_sha256_sidecar(args.file)
        upload(
            sidecar,
            args.folder_id,
            sidecar.with_name(f"{sidecar.name}.drive-upload.json"),
        )


if __name__ == "__main__":
    main()
