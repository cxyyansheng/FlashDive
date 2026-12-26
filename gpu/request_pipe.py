"""One in-flight JSON request between the private controller and its own inference child."""

from __future__ import annotations

import mmap
import os
from collections.abc import Iterator
from contextlib import contextmanager

CAPACITY = 8 * 1024**2
THRESHOLD = 4096


@contextmanager
def request_channel(enabled: bool) -> Iterator[tuple[tuple[int, ...], mmap.mmap | None]]:
    """The descriptor is inherited only by the worker. No path, file name or listening socket."""
    if not enabled:
        yield (), None
        return
    fd = -1
    try:
        if hasattr(os, "memfd_create"):
            fd = os.memfd_create("frame", os.MFD_CLOEXEC)
            os.ftruncate(fd, CAPACITY)
        else:
            # Some portable Python builds omit memfd. O_TMPFILE creates no directory entry.
            fd = os.open("/dev/shm", os.O_TMPFILE | os.O_RDWR | os.O_CLOEXEC, 0o600)
            os.posix_fallocate(fd, 0, CAPACITY)
        if os.fstat(fd).st_nlink:
            raise ValueError("需要匿名共享内存")
        region = mmap.mmap(fd, CAPACITY, access=mmap.ACCESS_WRITE)
    except (OSError, AttributeError, ValueError, NotImplementedError):
        if fd >= 0:
            os.close(fd)
        yield (), None
        return
    try:
        yield (fd,), region
    except BaseException:
        region.close()
        raise
    finally:
        os.close(fd)


def receive_channel(fd: int | None) -> mmap.mmap | None:
    if fd is None:
        return None
    try:
        if fd < 3 or os.fstat(fd).st_size != CAPACITY or os.fstat(fd).st_nlink:
            raise ValueError("请求通道尺寸无效")
        return mmap.mmap(fd, CAPACITY, access=mmap.ACCESS_READ)
    finally:
        if fd >= 3:
            os.close(fd)


def as_message(data: bytes, region: mmap.mmap | None) -> bytes:
    if region is None or not THRESHOLD <= len(data) <= len(region):
        return data + b"\n"
    region[: len(data)] = data
    return f"@{len(data)}\n".encode("ascii")


def receive(line: str, region: mmap.mmap | None) -> str | bytes:
    if not line.startswith("@"):
        return line
    count = line[1:].removesuffix("\n")
    if not count.isascii() or not count.isdecimal() or len(count) > 8:
        raise ValueError("请求长度无效")
    size = int(count)
    if region is None or not THRESHOLD <= size <= len(region):
        raise ValueError("无法接收请求")
    return region[:size]
