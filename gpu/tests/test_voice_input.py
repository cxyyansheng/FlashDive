"""CPU regressions for cancellation, freshness, packet bounds and confirmed text."""

import asyncio
import base64
import mmap
import threading
from types import SimpleNamespace

import pytest

from cooperative import Cooperative
from voice_api import VoiceGate

WORD = "\u9605\u8bfb\u8bbe\u7f6e"
RAW = base64.b64encode(bytes(2560)).decode()


def message(gate: VoiceGate, seq: int = 0, final: bool = False) -> dict:
    return dict(id=gate.id, seq=seq, final=final, pcm=RAW)


def decode(*args: object) -> tuple:
    return SimpleNamespace(interrupted=False), "\u6253\u5f00" + WORD


@pytest.mark.asyncio
async def test_audio_is_bound_to_one_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    g = VoiceGate()
    monkeypatch.setattr(g, "decode", decode)
    g.begin([WORD])
    first = message(g)
    for changes in (
        {"seq": True},
        {"id": ""},
        {"final": 1},
        {"seq": 1},
        {"pcm": "?"},
        {"pcm": "AA=="},
        {"pcm": "A" * 5404},
        {"pcm": ""},
    ):
        with pytest.raises(ValueError):
            await g.accept(dict(first, **changes))
    assert not g.count and not g.seq
    assert (await g.accept(first))["kind"] == "wait"
    with pytest.raises(ValueError):
        await g.accept(first)
    last = message(g, 1, True)
    r = await g.accept(last)
    assert r["kind"] == "candidate" and r["word"] == WORD and not g.id
    with pytest.raises(ValueError):
        await g.accept(last)
    g.begin([WORD, WORD])
    assert (await g.accept(message(g, final=True)))["kind"] == "reject"
    g.begin([WORD])
    g.count = 256000
    with pytest.raises(ValueError):
        await g.accept(message(g))
    g.deadline = 0
    with pytest.raises(ValueError):
        await g.accept(message(g))
    assert not g.id


@pytest.mark.asyncio
async def test_during_decode_stop_has_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    started = threading.Event()
    finish = threading.Event()

    def slow(*args: object) -> tuple:
        started.set()
        assert finish.wait(4)
        return decode()

    g = VoiceGate()
    monkeypatch.setattr(g, "decode", slow)
    g.begin([WORD])
    task = asyncio.create_task(g.accept(message(g, final=True)))
    assert await asyncio.to_thread(started.wait, 2)
    try:
        with pytest.raises(ValueError):
            await g.accept(message(g, 1, True))
        g.cancel()
        new_id = g.begin([WORD])
    finally:
        finish.set()
    with pytest.raises(ValueError, match="superseded"):
        await task
    assert g.id == new_id and not g.speech


def test_stop_overrides_image_reuse() -> None:
    c = Cooperative()
    with mmap.mmap(-1, 8192) as region:
        c.region = region
        c.envelope("ground", {})
        assert c.interrupt(keep_screen=True) and region[-1] == 2
        assert c.interrupt() and region[-1] == 1
        c.envelope("ground", {})
        assert region[-1] == 0
