"""Cancellation and time limits also cover page loads, fragment navigation and waits for web fonts."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from playwright.async_api import TimeoutError as BrowserTimeout
from test_stop import request
from test_updates import console

from browser_surface import Browser
from policy import NoAction

URL = "https://docs.example.org/page"


@pytest.mark.asyncio
async def test_pre_cancelled_does_not_start() -> None:
    b = Browser(URL, None, False, asyncio.Event())
    b.cancel.set()
    f = AsyncMock()
    with pytest.raises(NoAction, match="已取消"):
        await b.online_wait(f, 1.0)
    f.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancel_during_loading() -> None:
    b = Browser(URL, None, False, asyncio.Event())
    started = asyncio.Event()
    ended = asyncio.Event()

    async def blocked() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()

    task = asyncio.create_task(b.online_wait(blocked, 60))
    await started.wait()
    b.cancel.set()
    with pytest.raises(NoAction, match="已取消"):
        await asyncio.wait_for(task, 1)
    assert ended.is_set()


@pytest.mark.asyncio
async def test_timeout_and_loading_errors() -> None:
    b = Browser(URL, None, False, asyncio.Event())
    with pytest.raises(NoAction, match="超时"):
        await b.online_wait(asyncio.Event().wait, 0)
    with pytest.raises(NoAction, match="超时"):
        await b.online_wait(AsyncMock(side_effect=BrowserTimeout("load error")), 0.5)
    assert await b.online_wait(AsyncMock(return_value=True), 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("address", [URL, URL + "#start"])
async def test_fragment_navigation_requires_reload(address: str) -> None:
    b = Browser(address, None, False, asyncio.Event())

    async def go(target: str, **kwargs: object) -> None:
        b.page.url = target
        return None

    b.page = SimpleNamespace(
        url=URL + "#other",
        goto=go,
        reload=AsyncMock(return_value=SimpleNamespace(ok=True)),
        evaluate=AsyncMock(),
    )
    await b.home()
    b.page.reload.assert_awaited_once()
    b.page.reload.return_value = SimpleNamespace(ok=False)
    with pytest.raises(NoAction, match="未能加载"):
        await b.home()


@pytest.mark.asyncio
async def test_stale_navigation_does_not_replace_stop_message() -> None:
    c = console()
    c.agent.surface.stop = AsyncMock()
    c.agent.cancel.set()
    c.refresh = AsyncMock()
    started = asyncio.Event()

    async def home() -> None:
        assert not c.agent.cancel.is_set()
        started.set()
        await c.agent.cancel.wait()
        raise NoAction("late")

    c.agent.surface.home = home
    assert (await c.api(request(c, "home", revision=c.revision))).status_code == 200
    await asyncio.wait_for(started.wait(), 1)
    await c.stop("停止切换")
    await c.task
    assert c.latest == {"state": "已停止", "message": "停止切换"}
    assert c.agent.cancel.is_set() and not c.busy
