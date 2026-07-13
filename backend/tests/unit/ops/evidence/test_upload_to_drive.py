import hashlib
import io
import os
import urllib.error
from pathlib import Path

import pytest
from ops.evidence import upload_to_drive


def test_request_retries_temporary_network_failure(monkeypatch) -> None:
    attempts = 0

    class Response:
        status = 200
        headers: dict[str, str] = {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        @staticmethod
        def read() -> bytes:
            return b"ok"

    def urlopen(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise urllib.error.URLError(TimeoutError("temporary"))
        return Response()

    monkeypatch.setattr(upload_to_drive.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(upload_to_drive.time, "sleep", lambda _seconds: None)

    status, _, body = upload_to_drive._request("https://example.test", "token")

    assert (status, body, attempts) == (200, b"ok", 3)


def test_upload_skips_only_when_remote_md5_matches(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "asset.zip"
    source.write_bytes(b"evidence")
    md5 = hashlib.md5(b"evidence", usedforsecurity=False).hexdigest()
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive,
        "_existing_file",
        lambda *_args: {
            "id": "drive-file-id",
            "name": source.name,
            "size": str(source.stat().st_size),
            "md5Checksum": md5,
        },
    )
    monkeypatch.setattr(
        upload_to_drive,
        "_start_session",
        lambda *_args: pytest.fail("matching remote file must not start an upload"),
    )

    remote_id = upload_to_drive.upload(
        source,
        "folder-id",
        tmp_path / "upload-state.json",
    )

    assert remote_id == "drive-file-id"


def test_upload_rejects_same_size_remote_with_different_md5(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "asset.zip"
    source.write_bytes(b"evidence")
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive,
        "_existing_file",
        lambda *_args: {
            "id": "drive-file-id",
            "name": source.name,
            "size": str(source.stat().st_size),
            "md5Checksum": "0" * 32,
        },
    )

    with pytest.raises(RuntimeError, match="MD5"):
        upload_to_drive.upload(source, "folder-id", tmp_path / "upload-state.json")


def test_upload_keeps_state_until_completed_remote_file_is_verified(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "asset.zip"
    source.write_bytes(b"")
    state_file = tmp_path / "upload-state.json"
    remote_files = iter(
        [
            None,
            {
                "id": "drive-file-id",
                "name": source.name,
                "size": "0",
                "md5Checksum": "0" * 32,
            },
        ]
    )
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(upload_to_drive, "_existing_file", lambda *_args: next(remote_files))
    monkeypatch.setattr(upload_to_drive, "_start_session", lambda *_args: "session-url")
    monkeypatch.setattr(upload_to_drive, "_uploaded_bytes", lambda *_args: 0)

    with pytest.raises(RuntimeError, match="MD5"):
        upload_to_drive.upload(source, "folder-id", state_file)

    assert state_file.exists()


def test_upload_raises_after_eight_unauthorized_chunk_attempts(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "asset.zip"
    source.write_bytes(b"x")
    state_file = tmp_path / "upload-state.json"
    chunk_attempts = 0
    existing_lookups = 0

    def existing_file(*_args):
        nonlocal existing_lookups
        existing_lookups += 1
        return None

    def request(*_args, **_kwargs):
        nonlocal chunk_attempts
        chunk_attempts += 1
        return 401, {}, b"unauthorized"

    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(upload_to_drive, "_existing_file", existing_file)
    monkeypatch.setattr(upload_to_drive, "_start_session", lambda *_args: "session-url")
    monkeypatch.setattr(upload_to_drive, "_uploaded_bytes", lambda *_args: 0)
    monkeypatch.setattr(upload_to_drive, "_request", request)

    with pytest.raises(RuntimeError, match="authentication retries exhausted"):
        upload_to_drive.upload(source, "folder-id", state_file)

    assert chunk_attempts == 8
    assert existing_lookups == 1
    assert state_file.exists()


@pytest.mark.parametrize("status", [200, 201])
def test_upload_rejects_completion_status_before_final_chunk(
    tmp_path: Path, monkeypatch, status: int
) -> None:
    source = tmp_path / "asset.zip"
    source.write_bytes(b"abc")
    chunk_attempts = 0
    monkeypatch.setattr(upload_to_drive, "CHUNK_SIZE", 2)
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(upload_to_drive, "_existing_file", lambda *_args: None)
    monkeypatch.setattr(upload_to_drive, "_start_session", lambda *_args: "session-url")
    monkeypatch.setattr(upload_to_drive, "_uploaded_bytes", lambda *_args: 0)

    def request(*_args, **_kwargs):
        nonlocal chunk_attempts
        chunk_attempts += 1
        return status, {}, b"{}"

    monkeypatch.setattr(upload_to_drive, "_request", request)

    with pytest.raises(RuntimeError, match="before final chunk"):
        upload_to_drive.upload(
            source,
            "folder-id",
            tmp_path / "upload-state.json",
        )

    assert chunk_attempts == 1


def test_upload_rejects_uncommitted_final_chunk_after_308(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "asset.zip"
    source.write_bytes(b"x")
    checks = iter([0, 0])
    md5 = hashlib.md5(b"x", usedforsecurity=False).hexdigest()
    remote_files = iter(
        [
            None,
            {
                "id": "drive-file-id",
                "name": source.name,
                "size": "1",
                "md5Checksum": md5,
            },
        ]
    )
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(upload_to_drive, "_existing_file", lambda *_args: next(remote_files))
    monkeypatch.setattr(upload_to_drive, "_start_session", lambda *_args: "session-url")
    monkeypatch.setattr(upload_to_drive, "_uploaded_bytes", lambda *_args: next(checks))
    monkeypatch.setattr(upload_to_drive, "_request", lambda *_args, **_kwargs: (308, {}, b""))

    with pytest.raises(RuntimeError, match="final chunk was not committed"):
        upload_to_drive.upload(
            source,
            "folder-id",
            tmp_path / "upload-state.json",
        )


def test_upload_confirms_final_308_before_remote_verification(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "asset.zip"
    source.write_bytes(b"x")
    status_checks = 0
    md5 = hashlib.md5(b"x", usedforsecurity=False).hexdigest()
    remote_files = iter(
        [
            None,
            {
                "id": "drive-file-id",
                "name": source.name,
                "size": "1",
                "md5Checksum": md5,
            },
        ]
    )

    def uploaded_bytes(*_args) -> int:
        nonlocal status_checks
        status_checks += 1
        return 0 if status_checks == 1 else 1

    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(upload_to_drive, "_existing_file", lambda *_args: next(remote_files))
    monkeypatch.setattr(upload_to_drive, "_start_session", lambda *_args: "session-url")
    monkeypatch.setattr(upload_to_drive, "_uploaded_bytes", uploaded_bytes)
    monkeypatch.setattr(upload_to_drive, "_request", lambda *_args, **_kwargs: (308, {}, b""))

    remote_id = upload_to_drive.upload(
        source,
        "folder-id",
        tmp_path / "upload-state.json",
    )

    assert remote_id == "drive-file-id"
    assert status_checks == 2


def test_write_sha256_sidecar_uses_standard_checksum_format(tmp_path: Path) -> None:
    source = tmp_path / "asset.zip"
    source.write_bytes(b"evidence")

    sidecar = upload_to_drive.write_sha256_sidecar(source)

    digest = hashlib.sha256(b"evidence").hexdigest()
    assert sidecar.read_text(encoding="ascii") == f"{digest}  asset.zip\n"


class _Response(io.BytesIO):
    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        super().__init__(body)
        self.status = status
        self.headers = headers
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        chunk = super().read(size)
        self.bytes_read += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
        return None


def test_download_resumes_valid_part_with_206(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"abc")
    requests = []
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")

    def urlopen(request, **_kwargs):
        requests.append(request)
        return _Response(206, {"Content-Range": "bytes 3-5/6"}, b"def")

    monkeypatch.setattr(upload_to_drive.urllib.request, "urlopen", urlopen)

    result = upload_to_drive.download(
        "drive-file-id",
        destination,
        expected_size=6,
        expected_sha256=hashlib.sha256(b"abcdef").hexdigest(),
    )

    assert result == destination
    assert destination.read_bytes() == b"abcdef"
    assert not part.exists()
    assert requests[0].get_header("Range") == "bytes=3-"


def test_download_accepts_206_from_zero_offset(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "asset.zip"
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(
            206,
            {"Content-Range": "bytes 0-3/4"},
            b"good",
        ),
    )

    upload_to_drive.download(
        "drive-file-id",
        destination,
        expected_size=4,
        expected_sha256=hashlib.sha256(b"good").hexdigest(),
    )

    assert destination.read_bytes() == b"good"


@pytest.mark.parametrize(
    ("status", "headers"),
    [
        (200, {}),
        (206, {"Content-Range": "bytes 0-3/4"}),
    ],
)
def test_download_stops_and_cleans_when_response_exceeds_declared_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    headers: dict[str, str],
) -> None:
    destination = tmp_path / "asset.zip"
    part = destination.with_name(f"{destination.name}.part")
    response = _Response(status, headers, b"good-extra")
    monkeypatch.setattr(upload_to_drive, "DOWNLOAD_CHUNK_SIZE", 4)
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: response,
    )

    with pytest.raises(RuntimeError, match="exceeded"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=4,
            expected_sha256=hashlib.sha256(b"good").hexdigest(),
        )

    assert response.bytes_read == 5
    assert not part.exists()
    assert not destination.exists()


def test_download_can_verify_drive_md5_when_sha256_is_not_predeclared(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "asset.zip"
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(200, {}, b"data"),
    )

    result = upload_to_drive.download(
        "drive-file-id",
        destination,
        expected_size=4,
        expected_sha256=None,
        expected_md5=hashlib.md5(b"data", usedforsecurity=False).hexdigest(),
    )

    assert result == destination
    assert destination.read_bytes() == b"data"


def test_download_requires_at_least_one_expected_checksum(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="checksum"):
        upload_to_drive.download(
            "drive-file-id",
            tmp_path / "asset.zip",
            expected_size=4,
            expected_sha256=None,
            expected_md5=None,
        )


def test_download_rejects_part_symlink_without_touching_target(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "asset.zip"
    external = tmp_path / "outside.bin"
    external.write_bytes(b"safe")
    destination.with_name(f"{destination.name}.part").symlink_to(external)
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(200, {}, b"data"),
    )

    with pytest.raises(RuntimeError, match="symbolic link"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=4,
            expected_sha256=hashlib.sha256(b"data").hexdigest(),
        )

    assert external.read_bytes() == b"safe"
    assert not destination.exists()


def test_download_rejects_symlinked_destination_without_writing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "approved/asset.zip"
    destination.parent.mkdir()
    external = tmp_path / "outside/asset.zip"
    external.parent.mkdir()
    destination.symlink_to(external)
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(200, {}, b"data"),
    )

    with pytest.raises(RuntimeError):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=4,
            expected_sha256=hashlib.sha256(b"data").hexdigest(),
        )

    assert destination.is_symlink()
    assert not external.exists()


def test_download_rejects_symlinked_parent_without_writing_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    external_parent = tmp_path / "outside"
    external_parent.mkdir()
    approved_parent = tmp_path / "approved"
    approved_parent.symlink_to(external_parent, target_is_directory=True)
    destination = approved_parent / "asset.zip"
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(200, {}, b"data"),
    )

    with pytest.raises(RuntimeError):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=4,
            expected_sha256=hashlib.sha256(b"data").hexdigest(),
        )

    assert not (external_parent / "asset.zip").exists()


def test_download_rejects_parent_swapped_after_open_without_writing_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approved_parent = tmp_path / "approved"
    approved_parent.mkdir()
    original_parent = tmp_path / "approved-original"
    external_parent = tmp_path / "outside"
    external_parent.mkdir()
    destination = approved_parent / "asset.zip"

    def swap_parent() -> str:
        approved_parent.rename(original_parent)
        approved_parent.symlink_to(external_parent, target_is_directory=True)
        return "token"

    monkeypatch.setattr(upload_to_drive, "_token", swap_parent)
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(200, {}, b"data"),
    )

    with pytest.raises(RuntimeError, match="parent changed"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=4,
            expected_sha256=hashlib.sha256(b"data").hexdigest(),
        )

    assert not (external_parent / "asset.zip").exists()
    assert not (original_parent / "asset.zip").exists()
    assert not (original_parent / "asset.zip.part").exists()


def test_download_rejects_part_path_swapped_after_descriptor_verification(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "asset.zip"
    part = destination.with_name(f"{destination.name}.part")
    external = tmp_path / "outside.bin"
    external.write_bytes(b"evil")
    expected_md5 = hashlib.md5(b"good", usedforsecurity=False).hexdigest()
    real_verify = upload_to_drive._verify_download_descriptor
    injected = False
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(200, {}, b"good"),
    )

    def racing_verify(descriptor: int, **kwargs):
        nonlocal injected
        verified = real_verify(descriptor, **kwargs)
        assert not destination.exists()
        part.unlink()
        part.symlink_to(external)
        injected = True
        return verified

    monkeypatch.setattr(
        upload_to_drive,
        "_verify_download_descriptor",
        racing_verify,
    )

    with pytest.raises(RuntimeError, match="download part changed"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=4,
            expected_sha256=None,
            expected_md5=expected_md5,
        )

    assert injected
    assert external.read_bytes() == b"evil"


def test_download_416_promotion_does_not_return_swapped_part(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "asset.zip"
    part = destination.with_name(f"{destination.name}.part")
    part.write_bytes(b"good")
    external = tmp_path / "outside.bin"
    external.write_bytes(b"evil")
    expected_md5 = hashlib.md5(b"good", usedforsecurity=False).hexdigest()
    real_verify = upload_to_drive._verify_download_descriptor
    injected = False
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            urllib.error.HTTPError(
                "https://example.test",
                416,
                "range not satisfiable",
                {"Content-Range": "bytes */4"},
                io.BytesIO(b""),
            )
        ),
    )

    def racing_verify(descriptor: int, **kwargs):
        nonlocal injected
        verified = real_verify(descriptor, **kwargs)
        assert not destination.exists()
        part.unlink()
        part.symlink_to(external)
        injected = True
        return verified

    monkeypatch.setattr(
        upload_to_drive,
        "_verify_download_descriptor",
        racing_verify,
    )

    with pytest.raises(RuntimeError, match="download part changed"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=4,
            expected_sha256=None,
            expected_md5=expected_md5,
        )

    assert injected
    assert external.read_bytes() == b"evil"


def test_promotion_rejects_part_path_swapped_after_descriptor_verification(
    tmp_path: Path, monkeypatch
) -> None:
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"good")
    destination = tmp_path / "asset.zip"
    external = tmp_path / "outside.bin"
    external.write_bytes(b"evil")
    real_verify = upload_to_drive._verify_download_descriptor

    def racing_verify(descriptor: int, **kwargs):
        verified = real_verify(descriptor, **kwargs)
        assert not destination.exists()
        part.unlink()
        part.symlink_to(external)
        return verified

    monkeypatch.setattr(
        upload_to_drive,
        "_verify_download_descriptor",
        racing_verify,
    )

    with pytest.raises(RuntimeError, match="download part changed"):
        upload_to_drive._promote_verified_download(
            part,
            destination,
            expected_size=4,
            expected_sha256=None,
            expected_md5=hashlib.md5(b"good", usedforsecurity=False).hexdigest(),
        )

    assert external.read_bytes() == b"evil"


def test_promotion_rejects_same_inode_content_change_after_hash(
    tmp_path: Path, monkeypatch
) -> None:
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"good")
    destination = tmp_path / "asset.zip"
    real_verify = upload_to_drive._verify_download_descriptor
    injected = False

    def racing_verify(descriptor: int, **kwargs):
        nonlocal injected
        verified = real_verify(descriptor, **kwargs)
        original = part.stat()
        part.write_bytes(b"evil")
        os.utime(
            part,
            ns=(original.st_atime_ns, original.st_mtime_ns),
        )
        injected = True
        return verified

    monkeypatch.setattr(
        upload_to_drive,
        "_verify_download_descriptor",
        racing_verify,
    )

    with pytest.raises(RuntimeError, match="download part changed"):
        upload_to_drive._promote_verified_download(
            part,
            destination,
            expected_size=4,
            expected_sha256=None,
            expected_md5=hashlib.md5(b"good", usedforsecurity=False).hexdigest(),
        )

    assert injected


def test_promotion_verifies_before_publishing_final_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"good")
    destination = tmp_path / "asset.zip"
    real_verify = upload_to_drive._verify_download_descriptor
    observed_destination: list[bool] = []

    def verify_before_publish(descriptor: int, **kwargs):
        observed_destination.append(destination.exists())
        return real_verify(descriptor, **kwargs)

    monkeypatch.setattr(
        upload_to_drive,
        "_verify_download_descriptor",
        verify_before_publish,
    )

    assert upload_to_drive._promote_verified_download(
        part,
        destination,
        expected_size=4,
        expected_sha256=hashlib.sha256(b"good").hexdigest(),
        expected_md5=None,
    )
    assert observed_destination == [False]
    assert destination.read_bytes() == b"good"


def test_promotion_cleans_matching_final_after_post_publish_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"good")
    destination = tmp_path / "asset.zip"
    real_fstat = upload_to_drive.os.fstat

    def fail_after_publish(descriptor: int):
        if destination.exists():
            raise OSError("synthetic post-publish failure")
        return real_fstat(descriptor)

    monkeypatch.setattr(upload_to_drive.os, "fstat", fail_after_publish)

    with pytest.raises(OSError, match="post-publish"):
        upload_to_drive._promote_verified_download(
            part,
            destination,
            expected_size=4,
            expected_sha256=hashlib.sha256(b"good").hexdigest(),
            expected_md5=None,
        )

    assert not destination.exists()


def test_promotion_removes_part_symlink_published_during_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"good")
    destination = tmp_path / "asset.zip"
    external = tmp_path / "outside.bin"
    external.write_bytes(b"evil")
    real_replace = upload_to_drive.os.replace

    def swap_before_replace(
        source: str,
        target: str,
        *,
        src_dir_fd: int,
        dst_dir_fd: int,
    ) -> None:
        upload_to_drive.os.rename(
            source,
            f"{source}.original",
            src_dir_fd=src_dir_fd,
            dst_dir_fd=src_dir_fd,
        )
        upload_to_drive.os.symlink(external, source, dir_fd=src_dir_fd)
        real_replace(
            source,
            target,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
        )

    monkeypatch.setattr(upload_to_drive.os, "replace", swap_before_replace)

    with pytest.raises(RuntimeError, match="promoted download path"):
        upload_to_drive._promote_verified_download(
            part,
            destination,
            expected_size=4,
            expected_sha256=hashlib.sha256(b"good").hexdigest(),
            expected_md5=None,
        )

    assert not destination.is_symlink()
    assert external.read_bytes() == b"evil"


def test_download_rewrites_part_when_server_ignores_range(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"bad")
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(200, {"Content-Length": "4"}, b"good"),
    )

    upload_to_drive.download(
        "drive-file-id",
        destination,
        expected_size=4,
        expected_sha256=hashlib.sha256(b"good").hexdigest(),
    )

    assert destination.read_bytes() == b"good"


def test_download_rejects_incorrect_content_range(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"abc")
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(
            206,
            {"Content-Range": "bytes 2-5/6"},
            b"def",
        ),
    )

    with pytest.raises(RuntimeError, match="Content-Range"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=6,
            expected_sha256=hashlib.sha256(b"abcdef").hexdigest(),
        )

    assert not destination.exists()
    assert part.read_bytes() == b"abc"


def test_download_rejects_content_range_end_outside_total(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"abc")
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(
            206,
            {"Content-Range": "bytes 3-6/6"},
            b"defg",
        ),
    )

    with pytest.raises(RuntimeError, match="Content-Range"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=6,
            expected_sha256=hashlib.sha256(b"abcdef").hexdigest(),
        )

    assert part.read_bytes() == b"abc"


def test_download_rejects_response_without_progress(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"abc")
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response(
            206,
            {"Content-Range": "bytes 3-5/6"},
            b"",
        ),
    )

    with pytest.raises(RuntimeError, match="no progress"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=6,
            expected_sha256=hashlib.sha256(b"abcdef").hexdigest(),
        )

    assert part.read_bytes() == b"abc"


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Content-Range": "bytes */5"},
        {"Content-Range": "bytes 0-3/4"},
    ],
)
def test_download_rejects_invalid_416_content_range(
    tmp_path: Path, monkeypatch, headers: dict[str, str]
) -> None:
    destination = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"good")
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            urllib.error.HTTPError(
                "https://example.test",
                416,
                "range not satisfiable",
                headers,
                io.BytesIO(b""),
            )
        ),
    )

    with pytest.raises(RuntimeError, match="Content-Range"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=4,
            expected_sha256=hashlib.sha256(b"good").hexdigest(),
        )

    assert part.read_bytes() == b"good"


def test_download_stops_when_server_ignores_range_twice(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"a")
    calls = 0
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")

    def urlopen(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls > 2:
            raise AssertionError("download retried without a bound")
        return _Response(200, {"Content-Length": "1"}, b"x")

    monkeypatch.setattr(upload_to_drive.urllib.request, "urlopen", urlopen)

    with pytest.raises(RuntimeError, match="ignored Range more than once"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=2,
            expected_sha256=hashlib.sha256(b"ok").hexdigest(),
        )

    assert calls == 2


def test_download_does_not_restart_twice_after_ignored_range(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"x")
    calls = 0
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")

    def urlopen(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return _Response(200, {"Content-Length": "4"}, b"bad!")

    monkeypatch.setattr(upload_to_drive.urllib.request, "urlopen", urlopen)

    with pytest.raises(RuntimeError, match="checksum"):
        upload_to_drive.download(
            "drive-file-id",
            destination,
            expected_size=4,
            expected_sha256=hashlib.sha256(b"good").hexdigest(),
        )

    assert calls == 1


def test_download_recovers_corrupt_partial_once(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"xx")
    responses = iter(
        [
            _Response(206, {"Content-Range": "bytes 2-3/4"}, b"od"),
            _Response(200, {"Content-Length": "4"}, b"good"),
        ]
    )
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")
    monkeypatch.setattr(
        upload_to_drive.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: next(responses),
    )

    upload_to_drive.download(
        "drive-file-id",
        destination,
        expected_size=4,
        expected_sha256=hashlib.sha256(b"good").hexdigest(),
    )

    assert destination.read_bytes() == b"good"


def test_download_recovers_corrupt_complete_part_after_416(
    tmp_path: Path, monkeypatch
) -> None:
    destination = tmp_path / "asset.zip"
    part = tmp_path / "asset.zip.part"
    part.write_bytes(b"xxxx")
    responses = iter(
        [
            urllib.error.HTTPError(
                "https://example.test",
                416,
                "range not satisfiable",
                {"Content-Range": "bytes */4"},
                io.BytesIO(b""),
            ),
            _Response(200, {"Content-Length": "4"}, b"good"),
        ]
    )
    monkeypatch.setattr(upload_to_drive, "_token", lambda: "token")

    def urlopen(*_args, **_kwargs):
        response = next(responses)
        if isinstance(response, urllib.error.HTTPError):
            raise response
        return response

    monkeypatch.setattr(upload_to_drive.urllib.request, "urlopen", urlopen)

    upload_to_drive.download(
        "drive-file-id",
        destination,
        expected_size=4,
        expected_sha256=hashlib.sha256(b"good").hexdigest(),
    )

    assert destination.read_bytes() == b"good"
