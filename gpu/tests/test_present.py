"""A page navigation can complete before X11 displays the new surface."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from browser_surface import Browser
from policy import NoAction

START = "https://docs.example.org/start"


def setup_browser(monkeypatch: pytest.MonkeyPatch) -> Browser:
    monkeypatch.setenv("SKY_PRESENT_CHECK", "1")
    b = Browser(START, None, False, asyncio.Event())
    b.viewport = SimpleNamespace(image=AsyncMock(return_value=b"first"))
    b.page = SimpleNamespace(url=START, screenshot=AsyncMock(return_value=b"renderer"))
    return b


@pytest.mark.asyncio
async def test_same_frame_after_navigation_uses_renderer_until_presented(monkeypatch: pytest.MonkeyPatch) -> None:
    b = setup_browser(monkeypatch)
    assert await b.image() == await b.image() == b"first"
    b.page.screenshot.assert_not_awaited()
    b.page.url = START + "/next"
    assert await b.image() == await b.image() == b"renderer"
    assert b.recapture_count == b.page.screenshot.await_count == 2
    b.viewport.image.return_value = b"presented"
    assert await b.image() == await b.image() == b"presented"
    assert b.recapture_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["x11", "renderer", "no_viewport"])
async def test_navigation_during_capture_discards_image(monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    b = setup_browser(monkeypatch)
    await b.image()
    b.page.url = START + "/next"

    def navigate(*args: object, **kwargs: object) -> bytes:
        b.page.url = START + "/later"
        return b"stale"

    if when == "x11":
        b.viewport.image.side_effect = navigate
    else:
        if when == "no_viewport":
            b.viewport = None
        b.page.screenshot.side_effect = navigate
    with pytest.raises(NoAction, match="地址已变化"):
        await b.image()


@pytest.mark.asyncio
async def test_do_not_recapture_off_site(monkeypatch: pytest.MonkeyPatch) -> None:
    b = setup_browser(monkeypatch)
    await b.image()
    b.page.url = "https://elsewhere.example.org/"
    with pytest.raises(NoAction):
        await b.image()
    b.viewport.image.assert_awaited_once()
    b.page.screenshot.assert_not_awaited()


@pytest.mark.parametrize(("value", "edge"), [("672", 672), ("800", 800), ("512", 800), ("xxx", 800)])
def test_smaller_budget_only_on_online_pages(value: str, edge: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKY_WEB_EDGE", value)
    assert setup_browser(monkeypatch).vision_edge == edge
    assert Browser("", None, False, asyncio.Event()).vision_edge == 992
