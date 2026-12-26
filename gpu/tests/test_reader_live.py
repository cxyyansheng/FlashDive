"""Exercise the actual reader and its guarded events in a disposable browser process."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from test_link_lines import CHROME

from assistant_engine import Assistant
from browser_surface import DEMO, Browser
from start import self_test


@pytest.mark.skipif(not Path(CHROME).is_file(), reason="Set SKY_CHROME for the headless reader")
@pytest.mark.asyncio
async def test_offline_reader_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKY_DIRECT_CAPTURE", "0")
    browser = Browser("", CHROME, False, asyncio.Event())
    model = SimpleNamespace(path=None, ask=AsyncMock(side_effect=AssertionError("No model in literal mode")))
    assistant = Assistant(browser, model, False)
    try:
        await browser.start()
        assert browser.page.url == DEMO and not browser.online
        await self_test(assistant)
        assert assistant.cancel.is_set() and not assistant.busy
        # New input must clear the latch without replaying the pending second step.
        confirm = AsyncMock(return_value=False)
        row = await assistant.run('Click "阅读设置" then click "标准字体"', confirm, lambda _: None)
        assert row["state"] == "已完成" and [s["receipt"] for s in row["steps"]] == ["阅读设置", "标准字体"]
        assert all(s["trusted"] and s["changed"] for s in row["steps"])
        assert not await browser.page.locator("html").evaluate("e => e.classList.contains('large')")
        model.ask.assert_not_awaited()
        confirm.assert_not_awaited()
    finally:
        await browser.close()
