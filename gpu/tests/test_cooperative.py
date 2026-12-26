"""The shared-memory channel interrupts only the request being superseded."""

import asyncio
import json
import mmap
from types import SimpleNamespace

import pytest

from cooperative import Cooperative, Halt, checkpoint, scope
from live_frames import LiveFrames
from policy import NoAction
from request_pipe import as_message, receive
from voice import intent


def test_new_command_drops_old_response_and_queue() -> None:
    c = Cooperative()
    c.region = mmap.mmap(-1, 8192)
    try:
        old = c.serial
        raw = c.envelope("ground", {"image": "A" * 4500})
        frame = as_message(raw, c.region).decode()
        with pytest.raises(Halt, match="next"):
            request = json.loads(receive(frame, c.region))
            with scope(c.region, request):
                assert c.interrupt()
                assert request["image"] == "A" * 4500
                checkpoint("next")
        checkpoint("inactive")
        with pytest.raises(NoAction):
            c.finished(old, "ground", {"aborted": True, "at": "next"})
        assert c.aborts == 1 and c.last_abort == "next"
        with pytest.raises(NoAction):
            c.validate(old, "review")
        with pytest.raises(NoAction):
            c.finished(old, "ground", {"point": [1, 2]})
        second = json.loads(c.envelope("ground", {}))
        with scope(c.region, second):
            checkpoint("clear")
        assert c.finished(c.serial, "ground", {"n": 1})["n"] == 1
    finally:
        c.region.close()


def test_oversized_request_unchanged() -> None:
    c = Cooperative()
    c.region = mmap.mmap(-1, 8192)
    try:
        raw = c.envelope("ground", {"image": "Z" * 8165})
        as_message(raw, c.region)
        old = bytes(c.region)
        assert not c.interrupt()
        assert bytes(c.region) == old and "_interruptible" not in json.loads(raw)
        assert not c.envelope("forget", {}).startswith(b'{"_interruptible"')
    finally:
        c.region.close()


@pytest.mark.asyncio
async def test_change_during_capture_drops_outgoing_frame() -> None:
    surface = SimpleNamespace(target=object())
    start = asyncio.Event()
    release = asyncio.Event()

    async def image() -> bytes:
        start.set()
        await release.wait()
        return b"old"

    surface.image = image
    frames = []
    a = SimpleNamespace(surface=surface, cancel=asyncio.Event(), preview_frame=frames.append)
    feed = LiveFrames(a, 0.001)
    feed.start()
    await asyncio.wait_for(start.wait(), 1)
    surface.target = object()
    release.set()
    await asyncio.wait_for(feed.close(), 1)
    assert not frames and not feed.latest and not feed.frames


def test_streaming_asr_never_accepts_partial_click() -> None:
    name = "\u9605\u8bfb\u8bbe\u7f6e"
    click = "\u6253\u5f00" + name
    assert intent(click, False, [name])[0] == "wait"
    assert intent("\u505c\u6b62", False, [name])[0] == "stop"
    assert intent(click, True, [name]) == ("candidate", name)
    assert intent(click, True, [name, name])[0] == "reject"
    assert intent("\u4e0d\u8981" + click, True, [name])[0] == "reject"
