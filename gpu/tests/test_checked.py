"""An optional click requires the literal target, a unique verified landing and a trusted receipt."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from assistant_engine import Assistant
from policy import NoAction, parse
from vision_gate import prompt, resolve


class Surface:
    point_clicks = True
    verified_points = True

    def __init__(self) -> None:
        self.cancel = asyncio.Event()
        self.points: list = []
        self.bad_receipt = False
        self.wrong = False
        self.allow = True

    async def reset(self) -> None:
        pass

    async def snapshot(self) -> dict:
        return {
            "items": [
                dict(name="帮助", rect=[5, 12, 70, 35], xy=[36, 23], role="menu"),
                dict(name="File", rect=[4, 45, 70, 71], xy=[38, 52], role="menu"),
            ],
            "stamp": 7,
        }

    async def image(self) -> bytes:
        return b"view"

    def verify(self, item: dict) -> None:
        if not self.allow:
            raise NoAction("目标不在允许范围")

    async def activate(self, item: dict, before: dict, start: float) -> dict:
        self.points.append(item["proposed"])
        pos = [36, 23] if self.wrong else item["proposed"]
        return dict(dispatched=pos, trusted=not self.bad_receipt, changed=True)


class Model:
    def __init__(self) -> None:
        self.questions: list[str] = []

    async def ask(self, op: str, **data: Any) -> dict:
        assert op == "ground" and set(data) <= {"image", "goal", "edge", "live"}
        self.questions.append(data["goal"])
        return {"point": [54, 61] if "file" in data["goal"].lower() else [13, 14], "ms": 15}


async def refuse(_: dict) -> bool:
    return False


def controller() -> Assistant:
    agent = Assistant(Surface(), Model(), True)
    agent.checked_vision = True
    return agent


def test_two_trusted_predictions() -> None:
    agent = controller()
    result = asyncio.run(agent.run('点击「帮助」然后点"File"', refuse, lambda _: None))
    assert result["state"] == "已完成"
    assert agent.surface.points == [[13, 14], [54, 61]]
    assert all(r["manual"] is False and r["route"] == "视觉与原文一致" for r in result["steps"])
    assert agent.model.questions == [prompt(step) for step in parse('点击「帮助」然后点"File"')]


@pytest.mark.parametrize("command", ["点帮助", "我想查帮助", 'Click "file"', "点「缺失」"])
def test_nonliteral_or_missing_never_auto(command: str) -> None:
    agent = controller()
    result = asyncio.run(agent.run(command, refuse, lambda _: None))
    assert result["state"] == "已停止" and not agent.surface.points


@pytest.mark.parametrize("fault", ["allow", "verified_points", "checked_vision"])
def test_disable_or_forbid(fault: str) -> None:
    agent = controller()
    setattr(agent if fault == "checked_vision" else agent.surface, fault, False)
    r = asyncio.run(agent.run("点「帮助」", refuse, lambda _: None))
    assert r["state"] == "已停止" and not agent.surface.points


@pytest.mark.parametrize("bad", ["bad_receipt", "wrong"])
def test_bad_receipt_stops_next_click(bad: str) -> None:
    agent = controller()
    setattr(agent.surface, bad, True)
    r = asyncio.run(agent.run('点「帮助」然后点"File"', refuse, lambda _: None))
    assert r["state"] == "已停止" and agent.surface.points == [[13, 14]] and not r["steps"]


def test_stop_after_prediction() -> None:
    agent = controller()

    def stop(data: dict) -> None:
        if data["state"] == "核验中":
            agent.cancel.set()

    result = asyncio.run(agent.run("点「帮助」", refuse, stop))
    assert result["state"] == "已停止" and not agent.surface.points


def test_ambiguous_name_even_with_a_correct_point() -> None:
    step = parse("点击「帮助」")[0]
    two = [{"name": "帮助", "rect": [5, 6, 7, 8]}, {"name": "帮助", "rect": [9, 10, 20, 23]}]
    with pytest.raises(NoAction):
        resolve(step, two, [6, 7])
