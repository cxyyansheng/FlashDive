"""One interrupt flag per private model process. Only the parent writes the last byte during inference."""

from __future__ import annotations

import mmap
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from policy import NoAction

_CHANNEL: mmap.mmap | None = None
OPS = frozenset(("ground", "prime_screen", "stage_history", "review"))


class Halt(Exception):
    """Cooperative exit before the next group of model operations."""


def checkpoint(label: str) -> None:
    if _CHANNEL is not None and _CHANNEL[-1]:
        raise Halt(label)


@contextmanager
def scope(region: mmap.mmap | None, request: dict) -> Iterator[None]:
    global _CHANNEL
    active = request.pop("_interruptible", False)
    _CHANNEL = region if active and request.get("op") in OPS else None
    try:
        checkpoint("start")
        yield
    finally:
        _CHANNEL = None


class Cooperative:
    serial = 0
    in_flight = False
    region: mmap.mmap | None = None
    last_abort: str = ""
    aborts = 0
    visual_kept = False

    def interrupt(self, keep_screen: bool = False) -> bool:
        self.serial += 1
        if self.in_flight and self.region is not None and not self.region.closed:
            self.region[-1] = 2 if keep_screen else 1
            return True
        return False

    def validate(self, serial: int, op: str) -> None:
        if serial != self.serial and op in OPS:
            raise NoAction("The previous request was interrupted")

    def envelope(self, op: str, kwargs: dict[str, Any]) -> bytes:
        import json

        raw = json.dumps(dict(op=op, **kwargs), separators=(",", ":")).encode()
        self.in_flight = self.region is not None and len(raw) + 32 < len(self.region) and op in OPS
        if self.in_flight and self.region is not None:
            self.region[-1] = 0
            return b'{"_interruptible":true,' + raw[1:]
        return raw

    def finished(self, serial: int, op: str, reply: dict) -> dict:
        if reply.get("aborted"):
            self.last_abort = str(reply.get("at", "unknown"))
            self.visual_kept = reply.get("kept") is True
            self.aborts += 1
            raise NoAction("The previous request was interrupted")
        self.validate(serial, op)
        return reply
