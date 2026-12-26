import asyncio
from types import SimpleNamespace

import pytest

from assistant_engine import Assistant
from policy import NoAction, Step


@pytest.mark.asyncio
@pytest.mark.parametrize("result", ["first", "second", "none", "cancel", "rect", "stamp", "late_stamp"])
async def test_checked_retry(monkeypatch: pytest.MonkeyPatch, result: str) -> None:
    monkeypatch.setenv("SKY_RETRY_PLAIN", "1")
    monkeypatch.setenv("SKY_LAST_RETRY", "1")
    cancel = asyncio.Event()
    target = dict(name="Spring", role="button", rect=[4, 6, 34, 54], xy=[19, 30])
    view = dict(items=[target], stamp="one")
    calls = []

    async def image() -> bytes:
        return b"identical"

    async def snapshot() -> dict:
        if result == "stamp" or (result == "late_stamp" and len(calls) == 2):
            return dict(view, stamp="two")
        if result == "rect":
            return dict(view, items=[dict(target, rect=[5, 7, 35, 55])])
        return view

    async def ask(op: str, **kwargs: object) -> dict:
        calls.append(kwargs)
        if result == "cancel":
            cancel.set()
        ok = result == "first" or (result in ("second", "late_stamp") and len(calls) == 2)
        return dict(point=[15, 18] if ok else [0, 0], ms=20)

    surface = SimpleNamespace(
        point_clicks=True,
        verified_points=True,
        verify=lambda x: None,
        cancel=cancel,
        image=image,
        snapshot=snapshot,
    )
    agent = Assistant(surface, SimpleNamespace(ask=ask), True)
    agent.mini_live = agent.checked_vision = True
    task = agent.reconsider(Step("Spring", "Spring", True), view, dict(ms=7))
    if result in ("first", "second"):
        item, data = await task
        assert item == target
        assert data["point"] == [15, 18]
        assert data["ms"] == 7 + 20 * len(calls)
    else:
        with pytest.raises(NoAction):
            await task
    assert not calls[0].get("plain_retry")
    if result in ("none", "second", "late_stamp"):
        assert len(calls) == 2
        assert calls[1]["plain_retry"]
    else:
        assert len(calls) == 1
