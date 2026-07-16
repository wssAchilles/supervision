from __future__ import annotations

import ctypes
import errno
import os
import sys
from pathlib import Path


class DirectoryPublishDurabilityError(OSError):
    """The output was renamed, but its parent directory fsync was uncertain."""

    committed: bool
    output_path: Path

    def __init__(self, output_path: Path, cause: OSError) -> None:
        self.committed = True
        self.output_path = Path(output_path)
        super().__init__(
            f"directory output was published but parent fsync failed: {self.output_path}"
        )
        self.__cause__ = cause


def publish_directory_noreplace(staging_path: Path, output_path: Path) -> Path:
    staging = Path(staging_path)
    output = Path(output_path)
    if os.path.abspath(staging.parent) != os.path.abspath(output.parent):
        raise ValueError("staging and output must have the same parent")
    if staging.is_symlink() or not staging.is_dir():
        raise ValueError("staging path must be a real directory")

    parent = staging.parent
    flags = os.O_RDONLY
    flags |= getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    parent_descriptor = os.open(parent, flags)
    try:
        _rename_directory_noreplace(
            parent_descriptor,
            staging.name,
            output.name,
        )
        try:
            os.fsync(parent_descriptor)
        except OSError as exc:
            raise DirectoryPublishDurabilityError(output, exc) from exc
    finally:
        os.close(parent_descriptor)
    return output


def _rename_directory_noreplace(
    parent_descriptor: int,
    source_name: str,
    destination_name: str,
) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        try:
            rename = libc.renameatx_np
        except AttributeError as exc:
            raise OSError(errno.ENOTSUP, "renameatx_np is unavailable") from exc
        flag = 0x00000004
    elif sys.platform.startswith("linux"):
        try:
            rename = libc.renameat2
        except AttributeError as exc:
            raise OSError(errno.ENOTSUP, "renameat2 is unavailable") from exc
        flag = 0x00000001
    else:
        raise OSError(
            errno.ENOTSUP,
            f"atomic no-replace rename is unavailable on {sys.platform}",
        )
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    result = rename(
        parent_descriptor,
        os.fsencode(source_name),
        parent_descriptor,
        os.fsencode(destination_name),
        flag,
    )
    if result == 0:
        return
    error = ctypes.get_errno()
    if error == errno.EEXIST:
        raise FileExistsError(error, os.strerror(error), destination_name)
    raise OSError(error, os.strerror(error), destination_name)
