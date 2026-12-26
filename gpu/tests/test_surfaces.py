"""Extra coverage for the screen-only practice and document navigation paths."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from assistant_engine import Assistant
from policy import NoAction, navigation, note_text, parse, practice_request, workspace_command


@pytest.mark.parametrize(
    ("task", "count"),
    [
        ("看到蓝色方块就点击，连续5次", 5),
        ("点击蓝色方块十次", 10),
        ("点击蓝色方块两次", 2),
        ("帮我点蓝色方块二十三次", 23),
        ("请点击蓝色方块一百次", 100),
        ("Please click the blue square 1 time.", 1),
    ],
)
def test_practice(task: str, count: int) -> None:
    assert practice_request(task) == ("Click the blue square.", count)


@pytest.mark.parametrize(
    "command",
    [
        "看到蓝色方块不要点击",
        "点击蓝色方块101次",
        "点击蓝色方块0次",
        "点击蓝色方块然后打开浏览器",
        "点红色方块",
        "Don't click the blue square",
        "click the blue square 1 time followed by pay",
    ],
)
def test_practice_blocks_unknown(command: str) -> None:
    with pytest.raises(NoAction):
        practice_request(command)


def test_document_actions() -> None:
    steps = parse("点击「教程」然后向下滚动然后向上滚动然后返回上一页")
    assert list(map(navigation, steps)) == [None, "down", "up", "back"]
    assert navigation(parse("点「返回上一页」")[0]) is None
    assert list(map(navigation, parse("Scroll down then Page up then go back"))) == ["down", "up", "back"]


class Screen:
    label = "隔离界面"

    def __init__(self) -> None:
        self.cancel = asyncio.Event()
        self.sent = 0

    async def reset(self) -> None:
        pass

    async def snapshot(self) -> dict:
        item = dict(name="帮助", role="button", xy=[20, 25], rect=[10, 20, 30, 30])
        return dict(items=[item], stamp=3)

    async def image(self) -> bytes:
        return b"mock"

    def verify(self, item: dict) -> None:
        assert item["name"] == "帮助"

    async def activate(self, item: dict, before: dict, start: float) -> dict:
        self.sent += 1
        return dict(receipt=item["name"], trusted=True, changed=True, click_ms=8.0)


class Vision:
    def __init__(self, point: list[int] | None) -> None:
        self.point = point

    async def ask(self, op: str, **kwargs: Any) -> dict:
        assert op == "ground" and "items" not in kwargs
        return dict(point=self.point, ms=12)


@pytest.mark.parametrize(
    ("point", "command", "valid"),
    [
        (None, "点击「帮助」", False),
        ([30, 25], "点击「帮助」", False),
        ([15, 25], "点击「选项」", False),
        ([19, 25], "点击「帮助」", True),
    ],
)
def test_visual_confirmation(point: list[int] | None, command: str, valid: bool) -> None:
    async def one() -> None:
        screen = Screen()
        assistant = Assistant(screen, Vision(point), True)
        confirmed = []

        async def allow(row: dict) -> bool:
            assert row["manual"]
            confirmed.append(row["name"])
            return True

        result = await assistant.run(command, allow, lambda _: None)
        assert (result["state"] == "已完成") == valid
        assert len(confirmed) == screen.sent == int(valid)

    asyncio.run(one())


@pytest.mark.parametrize(
    ("command", "app"),
    [
        ("打开计算器然后算 21 乘以 4", "calculator"),
        ("打开 Python 中文文档然后点「教程」", "docs"),
        ("切换到字符映射表", "gucharmap"),
        ("Open Mousepad then click Help", "mousepad"),
        ("切到视觉练习然后点击蓝色方块5次", "practice"),
        ("点击「视觉练习」", None),
        ("打开「计算器」", None),
        ("打开「教程」", None),
    ],
)
def test_select_workspace(command: str, app: str | None) -> None:
    assert workspace_command(parse(command)[0]) == app


def test_scratch() -> None:
    steps = parse("输入「今天的计划」然后换行输入“体验中文，然后切换语言”")
    assert "".join(note_text(s) or "" for s in steps) == "今天的计划\n体验中文，然后切换语言"
    assert note_text(parse('Type "English and 中文"')[0]) == "English and 中文"
    assert note_text(parse("点击「输入」")[0]) is None


@pytest.mark.parametrize("command", ["输入文字", "输入「」", "Type this", "输入「a」和「b」", "输入「x」然后保存"])
def test_no_implicit_insertion(command: str) -> None:
    with pytest.raises(NoAction):
        note_text(parse(command)[0])
