"""The controller can run with just the client dependencies and never needs a GPU for these checks."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import pytest

from arithmetic import calculation
from assistant_engine import Assistant
from policy import NoAction, exact, parse


def test_commands() -> None:
    plan = parse("打开「文档、示例」，然后点击“设置”，最后点「使用帮助」")
    assert [a.label for a in plan] == ["文档、示例", "设置", "使用帮助"]
    assert [v.label for v in parse('Click "News" then press "Next"')] == ["News", "Next"]
    assert exact(parse("点「ＡＢＣ」")[0], [{"name": "abc"}]) == 0
    with pytest.raises(NoAction):
        exact(parse("Click Help")[0], [{"name": "Help"}, {"name": "HELP"}])


@pytest.mark.parametrize(
    "command",
    [
        "",
        " ",
        "点「帮助",
        "点「帮助」点「帮助」",
        "不要点退出",
        "Don't click Help",
        "点击「帮助」然后删除文件",
        "点击「隐私」然后重新登录",
        "Click Donate",
        "Click Download",
        "Click Save",
        "NEVER open settings",
        "点「支\u200b付」",
        "、".join(["点「帮助」"] * 9),
    ],
)
def test_block_before_action(command: str) -> None:
    with pytest.raises(NoAction):
        parse(command)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("请算一下１２加７", "19"),
        ("Calculate 9 divided by 2", "4.5"),
        ("21 × 4", "84"),
        ("What is 13 minus 20?", "−7"),
    ],
)
def test_calculation(text: str, value: str) -> None:
    expr = calculation(text)
    assert expr and expr.expected == Decimal(value.replace("−", "-"))
    assert value in expr.verify({"content": [value]})
    with pytest.raises(NoAction):
        expr.verify({"content": ["999"]})
    with pytest.raises(NoAction):
        expr.plan({"items": [], "content": []})


def test_bounded_expression() -> None:
    assert calculation("1+2+3") is None
    assert calculation("先点登录然后算1+2") is None
    with pytest.raises(NoAction):
        calculation("9 除以 0")


class FakeUI:
    label = "本地测试"

    def __init__(self) -> None:
        self.cancel = asyncio.Event()
        self.revision = 1
        self.sent: list[str] = []

    async def reset(self) -> None:
        return None

    async def snapshot(self) -> dict:
        item = dict(name="帮助", role="button", xy=[100, 80], rect=[80, 70, 120, 90])
        return dict(items=[item], stamp=self.revision)

    def verify(self, item: dict) -> None:
        assert item["name"] == "帮助"

    async def activate(self, item: dict, before: dict, start: float) -> dict:
        assert before["stamp"] == self.revision and not self.cancel.is_set()
        self.sent.append(item["name"])
        self.revision += 1
        return dict(trusted=True, changed=True, receipt=item["name"], click_ms=1.0)


class FakeModel:
    async def ask(self, op: str, **kwargs: Any) -> dict:
        assert op == "choose"
        return dict(index=0, score=1.0, ms=1.0, suggestions=[0])


@pytest.mark.parametrize("change", ["page", "stop", "decline", "accept"])
def test_confirmation(change: str) -> None:
    async def one() -> None:
        ui = FakeUI()
        assistant = Assistant(ui, FakeModel(), False)

        async def confirm(row: dict) -> bool:
            assert row["manual"] and row["name"] == "帮助"
            if change == "page":
                ui.revision += 1
            if change == "stop":
                ui.cancel.set()
            return change != "decline"

        result = await assistant.run("我想查阅用法", confirm, lambda _: None)
        assert len(ui.sent) == (1 if change == "accept" else 0)
        assert (result["state"] == "已完成") == (change == "accept")

    asyncio.run(one())


def test_interrupt_between_steps() -> None:
    async def one() -> None:
        ui = FakeUI()
        assistant = Assistant(ui, FakeModel(), False)

        async def deny(_: dict) -> bool:
            return False

        def publish(row: dict) -> None:
            if row["state"] == "已核验":
                ui.cancel.set()

        result = await assistant.run("点「帮助」然后点「帮助」", deny, publish)
        assert result["state"] == "已停止"
        assert ui.sent == ["帮助"]
        result = await assistant.run("点「不存在」", deny, publish)
        assert result["state"] == "已停止" and not result["steps"]
        assert ui.sent == ["帮助"]

    asyncio.run(one())
