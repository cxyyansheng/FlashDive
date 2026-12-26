"""Identity checks for a link split across lines. No network is used by the browser fixture."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from playwright.async_api import async_playwright
from test_checked import controller

from browser_surface import Browser
from policy import NoAction, parse

CHROME = os.getenv("SKY_CHROME", "")
# Temporary headless profiles for the synthetic fixtures. Keep rasterization on the CPU.
TEST_FLAGS = [
    "--disable-gpu",
    "--disable-gpu-compositing",
    "--disable-webgl",
    "--disable-background-networking",
    "--disable-component-update",
    "--no-first-run",
]


@pytest.mark.asyncio
async def test_only_verified_browser_may_disambiguate_a_literal() -> None:
    a = controller()
    a.mini_live = True
    a.surface.online = True
    a.surface.identical_link = AsyncMock(return_value=True)
    items = (await a.surface.snapshot())["items"]
    items[0].update(role="link", href="https://example.invalid/help")
    items[1]["rect"] = [1, 1, 77, 99]
    step = parse("点「帮助」")[0]
    item, detail = await a.propose(step, {"items": items}, {"point": [13, 14], "ms": 12})
    a.surface.identical_link.assert_awaited_once_with(items[0], [13, 14])
    assert item["fragment"] is True and detail["link_verified"] and detail["point"] == [13, 14]
    assert "fragment" not in items[0]
    assert not a.surface.points
    a.control_first = True
    item, detail = await a.propose(step, {"items": items})
    assert item["fragment"] is True and detail["point"] == [36, 23]
    assert not a.surface.points


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["unquoted", "unchecked", "other", "offline", "duplicate", "wrong", "bad", "unknown", "denied", "stop"]
)
async def test_ambiguous_points_must_remain_blocked(mode: str) -> None:
    a = controller()
    a.mini_live = mode != "other"
    a.checked_vision = mode != "unchecked"
    a.surface.online = mode != "offline"
    a.surface.identical_link = AsyncMock(return_value=mode != "wrong")
    items = (await a.surface.snapshot())["items"]
    items[0].update(role="link", href="https://example.invalid/help")
    items[1]["rect"] = [1, 1, 77, 99]
    step = parse({"unquoted": "点帮助", "unknown": "点「页面」"}.get(mode, "点「帮助」"))[0]
    if mode == "duplicate":
        items[1]["name"] = "帮助"
    if mode == "denied":
        a.surface.allow = False
    if mode == "stop":
        a.cancel.set()
    with pytest.raises(NoAction):
        await a.resolve(step, items, [True, 8] if mode == "bad" else [12, 16])
    assert not a.surface.points


@pytest.mark.skipif(not Path(CHROME).is_file(), reason="Set SKY_CHROME to the Chromium executable")
@pytest.mark.asyncio
async def test_chromium_hit_test_checks_exact_node_and_event(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKY_LINK_LINES", "1")
    surface = Browser("https://example.invalid/doc/", CHROME, False, asyncio.Event())
    surface.verified_points = True
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=CHROME, args=TEST_FLAGS, headless=True)
        try:
            p = surface.page = await browser.new_page(viewport={"width": 800, "height": 500})
            content = """<!doctype html><style>
                body { margin:20px; font:20px/48px monospace; }
                #b { position:absolute; left:355px; top:170px }
                #c { position:absolute; left:355px; top:230px }
                </style>
                <a id="a" href="target">Documentation first<br><span>second</span></a>
                <a id="b" href="target">Another link</a>
                <a id="c" href="other">Unrelated link</a>"""
            await p.route("**/*", lambda route: route.fulfill(body=content, content_type="text/html"))
            await p.goto(surface.url)
            await p.add_script_tag(path=str(Path(__file__).resolve().parents[1] / "observer.js"))
            await p.evaluate("""() => {
              window.receipts = [];
              window.__miniEvent = row => window.receipts.push(row);
              document.addEventListener("click", e => e.preventDefault());
            }""")
            info = await surface.snapshot()
            main, duplicate, other = info["items"]
            assert "first" in main["name"]
            point = await p.locator("#a span").evaluate(
                "el => {const r=el.getBoundingClientRect(); return [Math.round(r.x+7),Math.round(r.y+9)]}"
            )
            assert not main["rect"][1] <= point[1] < main["rect"][3]
            assert await surface.identical_link(main, point)
            for invalid in (duplicate["xy"], other["xy"], [450, 30], [0, 0], [False, 1], [15.5, 16]):
                assert not await surface.identical_link(main, invalid)
            props = {**main, "proposed": point, "fragment": True}
            assert not await p.evaluate("r=>window.__mini.arm(r)", {**props, "fragment": False})
            assert await p.evaluate("r=>window.__mini.arm(r)", props)
            await p.mouse.click(*point)
            assert await p.evaluate("()=>window.receipts.at(-1).ok")
            assert await p.evaluate("r=>window.__mini.arm(r)", props)
            await p.locator("#a").evaluate("el=>el.replaceWith(el.cloneNode(true))")
            await p.mouse.click(*point)
            assert not await p.evaluate("()=>window.receipts.at(-1).ok")
            await p.locator("#a span").evaluate("el=>el.setAttribute('role','button')")
            assert not await surface.identical_link(main, point)
            await p.locator("#a span").evaluate("el=>el.removeAttribute('role')")
            await p.locator("#a").evaluate("el=>el.setAttribute('target','_blank')")
            assert not await surface.identical_link(main, point)
            await p.locator("#a").evaluate("el=>{el.removeAttribute('target'); el.href='other'}")
            assert not await surface.identical_link(main, point)
            surface.cancel.set()
            assert not await surface.identical_link(main, point)
        finally:
            await browser.close()


@pytest.mark.skipif(not Path(CHROME).is_file(), reason="Set SKY_CHROME to the Chromium executable")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("css", "active", "expected"),
    [
        ("border-bottom:2px solid red", True, True),
        ("border-bottom:2px solid red", False, False),
        ("padding-bottom:2px", True, False),
        ("margin-left:2px", True, False),
        ("transform:translateX(1px)", True, False),
        ("border-bottom:2px solid red; height:38px", True, False),
    ],
)
async def test_only_a_cosmetic_border_may_change(css: str, active: bool, expected: bool) -> None:
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=CHROME, args=TEST_FLAGS, headless=True)
        try:
            p = await browser.new_page(viewport={"width": 800, "height": 500})
            await p.set_content(
                "<style>body{padding:40px} a{display:block;width:128px;height:36px}"
                "a:hover{" + css + "}</style><a href='https://example.invalid/doc/'>Help</a>"
            )
            await p.add_script_tag(path=str(Path(__file__).resolve().parents[1] / "observer.js"))
            await p.evaluate("""() => {
              window.receipts = [];
              window.__miniEvent = row => window.receipts.push(row);
              document.addEventListener("click", e => e.preventDefault());
            }""")
            item = await p.evaluate("()=>window.__mini.snapshot().items[0]")
            assert await p.evaluate("r=>window.__mini.arm(r)", dict(item, checkBorder=active))
            await p.mouse.click(*item["xy"])
            event = await p.evaluate("()=>window.receipts.at(-1)")
            assert event["ok"] is expected and event["border"] is expected and event["trusted"]
        finally:
            await browser.close()
