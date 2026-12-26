"""An alternate coordinate prompt may run once. It cannot authorize an input."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_engine import Assistant
from focus import PLAIN_SUFFIX, PLAIN_SYSTEM, plain_coordinates
from policy import NoAction, Step
from vision_gate import retry_prompt, secondary_prompt


def test_restore_on_error_and_invalidate_both_prefixes() -> None:
    core = SimpleNamespace(encoder=SimpleNamespace(point_system="normal"), screen_cache=SimpleNamespace(raw=b"a"))
    with pytest.raises(RuntimeError, match="interrupted"):
        with plain_coordinates(core):
            assert core.encoder.point_system == PLAIN_SYSTEM
            assert core.screen_cache.raw is None
            core.screen_cache.raw = b"b"
            raise RuntimeError("interrupted")
    assert core.encoder.point_system == "normal"
    assert core.screen_cache.raw is None
    core.screen_cache = None
    with plain_coordinates(core):
        assert core.encoder.point_system == PLAIN_SYSTEM
    assert core.encoder.point_system == "normal"


@pytest.mark.parametrize("style", [False, True])
@pytest.mark.parametrize("change", ["none", "stale", "moved", "cancel"])
def test_recheck_no_click(monkeypatch: pytest.MonkeyPatch, style: bool, change: str) -> None:
    monkeypatch.setenv("SKY_RETRY_PLAIN", str(int(style)))
    step = Step("Open", "Open", True)
    item = dict(name="Open", rect=[10, 10, 70, 40], xy=[40, 25], role="button")
    before = dict(stamp="A", items=[item])
    cancel = asyncio.Event()

    async def snapshot() -> dict:
        rect = [11, 10, 70, 40] if change == "moved" else item["rect"]
        return dict(stamp="B" if change == "stale" else "A", items=[dict(item, rect=rect)])

    async def image() -> bytes:
        return b"new"

    async def ask(op: str, **data: Any) -> dict:
        assert op == "ground" and data["live"] and data["edge"] == 992
        assert data.get("plain_retry", False) is style
        assert data["goal"] == (secondary_prompt(step) if style else retry_prompt(step, 800))
        if style:
            assert data["goal"].endswith(PLAIN_SUFFIX)
        if change == "cancel":
            cancel.set()
        return dict(ms=7, point=[22, 19])

    surface = SimpleNamespace(
        vision_edge=800,
        cancel=cancel,
        verify=lambda _: None,
        image=image,
        snapshot=snapshot,
        verified_points=True,
        point_clicks=True,
    )
    agent = Assistant(surface, SimpleNamespace(ask=ask), True)
    call = agent.reconsider(step, before, dict(ms=3))
    if change != "none":
        with pytest.raises(NoAction):
            asyncio.run(call)
    else:
        target, reply = asyncio.run(call)
        assert target == item and reply["point"] == [22, 19] and reply["ms"] == 10
