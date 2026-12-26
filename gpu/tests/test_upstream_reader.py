"""CPU contract test against a bundled MiniSkydive runtime. No real LLM or remote API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from test_link_lines import CHROME

from assistant_engine import Assistant
from browser_surface import DEMO, Browser
from start import SAMPLE


class ReviewFixture:
    """Only the model completion is scripted. Inspect calls without persisting prompts or screenshots."""

    def __init__(self) -> None:
        self.allowed = True
        self.calls = 0

    async def ask(self, task: str, *, messages: list[dict]) -> dict:
        assert task == "review" and messages
        self.calls += 1
        verdict = {"task_completed": self.allowed, "should_continue": False, "next_action_plan": ""}
        return {
            "content": json.dumps(verdict),
            "ended": True,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "ms": 0,
            "ttft_ms": 0,
        }


@pytest.mark.skipif(
    not Path(CHROME).is_file(),
    reason="Set SKY_CHROME for the optional upstream contract test",
)
@pytest.mark.asyncio
async def test_upstream_reader_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from mini_live import check_install

    check_install()
    monkeypatch.setenv("SKY_DIRECT_CAPTURE", "0")
    browser = Browser("", CHROME, False, asyncio.Event())
    reviewer = ReviewFixture()
    assistant = Assistant(browser, reviewer, True)
    assistant.control_first = assistant.mini_live = assistant.checked_vision = True
    confirm = AsyncMock(return_value=False)
    events: list[dict] = []

    def interrupt(event: dict) -> None:
        if event["state"] == "已核验":
            assistant.cancel.set()

    try:
        await browser.start()
        assert browser.page.url == DEMO and not browser.online
        row = await assistant.run(SAMPLE, confirm, events.append)
        assert row["state"] == "已完成", row["message"]
        assert row["runtime"] == "MiniSkydive" and reviewer.calls == 1
        assert [s["receipt"] for s in row["steps"]] == ["阅读设置", "大号字体", "夜间模式"]
        assert all(s["trusted"] and s["changed"] for s in row["steps"])
        assert await browser.page.locator("html.large.night").count() == 1

        # All receipts can be correct and still fail the terminal review.
        reviewer.allowed = False
        row = await assistant.run("点「常见问题」", confirm, events.append)
        assert row["state"] == "已停止" and [s["receipt"] for s in row["steps"]] == ["常见问题"]
        assert reviewer.calls == 2
        assert "没有确认" in row["message"]

        # No second click or completion review after interruption.
        row = await assistant.run("点「阅读设置」然后点「标准字体」", confirm, interrupt)
        assert row["state"] == "已停止" and [s["receipt"] for s in row["steps"]] == ["阅读设置"]
        assert not assistant.busy and reviewer.calls == 2
        assert await browser.page.locator("html.large.night").count() == 1
        confirm.assert_not_awaited()
    finally:
        await browser.close()
