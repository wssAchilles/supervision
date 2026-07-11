import hashlib
import io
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
                {},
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
