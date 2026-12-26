"""Verify the link again after real pointer motion, before sending a mouse button event."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from playwright.async_api import async_playwright
from test_link_lines import CHROME, TEST_FLAGS

from browser_surface import Browser
from policy import NoAction


@pytest.mark.asyncio
async def test_rejected_hover_sends_no_mouse_button(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKY_LINK_LINES", "1")
    monkeypatch.setenv("SKY_HOVER_GUARD", "1")
    b = Browser("https://example.invalid/doc/", CHROME, False, asyncio.Event())
    b.verified_points = True
    mouse = SimpleNamespace(move=AsyncMock(), click=AsyncMock())
    b.page = SimpleNamespace(mouse=mouse, evaluate=AsyncMock(side_effect=[True, False, True]))
    item = dict(name="docs", href=b.url + "next", role="link", xy=[33, 44], proposed=[32, 45], newTab=False)
    with pytest.raises(NoAction, match="未按下鼠标"):
        await b.activate(item, {}, 0)
    mouse.move.assert_awaited_once_with(32, 45)
    mouse.click.assert_not_awaited()
    assert b.receipt is None and b.page.evaluate.await_count == 3


@pytest.mark.skipif(not Path(CHROME).is_file(), reason="Set SKY_CHROME to test the compositor")
@pytest.mark.asyncio
async def test_hover_node_must_still_be_present_and_stable() -> None:
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=CHROME, args=TEST_FLAGS, headless=True)
        try:
            page = await browser.new_page(viewport={"width": 800, "height": 500})
            for css, edit, expected in (
                ("color:purple", "", "fixed"),
                ("width:128.4px", "", "subpixel"),
                ("border-bottom:2px solid green", "", "border"),
                ("width:128.4px", "el.replaceWith(el.cloneNode(true))", False),
                ("width:128.4px", "el.setAttribute('href','https://example.invalid/other')", False),
                ("width:128.4px", "el.innerText='Other'", False),
                ("width:128.4px", "el.setAttribute('aria-expanded','true')", False),
                ("width:129px", "", False),
                ("width:127.75px", "", False),
                ("transform:translateX(.25px)", "", False),
                ("transform:translateY(.25px)", "", False),
                ("height:36.25px", "", False),
                ("visibility:hidden", "", False),
            ):
                await page.mouse.move(1, 1)
                await page.goto("about:blank")
                await page.set_content(
                    "<style>body{padding:40px} a{display:block;width:128px;height:36px}"
                    "a:hover{" + css + "}</style><a href='https://example.invalid/doc/'>Help</a>"
                )
                await page.add_script_tag(path=str(Path(__file__).resolve().parents[1] / "observer.js"))
                await page.evaluate("""() => {
                  window.receipts = [];
                  window.__miniEvent = row => window.receipts.push(row);
                  document.addEventListener("click", e => e.preventDefault());
                }""")
                item = await page.evaluate("()=>window.__mini.snapshot().items[0]")
                assert await page.evaluate("r=>window.__mini.arm(r)", dict(item, checkBorder=True))
                await page.mouse.move(*item["xy"])
                if edit:
                    await page.locator("a").evaluate("el => {" + edit + "}")
                assert await page.evaluate("()=>window.__mini.checkHover()") == expected, (css, edit)
                if expected:
                    await page.mouse.click(*item["xy"])
                    assert await page.evaluate("()=>window.receipts.at(-1).ok")
                else:
                    assert await page.evaluate("()=>window.receipts.length") == 0
        finally:
            await browser.close()


@pytest.mark.asyncio
async def test_reenter_hash_home_reloads_document() -> None:
    b = Browser("https://example.invalid/doc/#", CHROME, False, asyncio.Event())
    b.page = SimpleNamespace(
        url=b.url, reload=AsyncMock(return_value=SimpleNamespace(ok=True)), evaluate=AsyncMock(), goto=AsyncMock()
    )
    await b.home()
    b.page.reload.assert_awaited_once()
    b.page.goto.assert_not_awaited()
