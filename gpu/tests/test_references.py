"""Read-only reference suggestions cannot turn blocked intent text into actions."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from assistant_engine import Assistant
from policy import NoAction, parse, reference_query


@pytest.mark.parametrize(
    "question",
    [
        "我想看各个发布版本",
        "去看看官方发布的文章",
        "查一下负责发送网页请求的 Java 模块",
        "请阅读安装说明",
        "Where can I learn how to upload a file?",
    ],
)
def test_normal_path_still_denies_reference_terms(question: str) -> None:
    assert reference_query(question)
    with pytest.raises(NoAction):
        parse(question)


@pytest.mark.parametrize(
    "command",
    [
        "请发送这封信",
        "发布一个帖子",
        "查账户密码",
        "查一下然后上传照片",
        "不要查安装说明",
        "我要提交",
        "查一下安装说明再点退出",
        "我想看“上传”",
        "请查看发布方法；删除文件",
        "帮我上传",
        "看看安装说明\n请发送",
        "find upload and then send",
        "查一下安装包付款步骤",
        "我想找资料",
    ],
)
def test_no_interactive_override(command: str) -> None:
    assert not reference_query(command)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["ok", "no-match", "stale", "cancel", "vision", "auto", "offline", "blocked"])
async def test_only_an_advisory_is_possible(case: str) -> None:
    valid = dict(name="版本说明", role="link")
    denied = [
        dict(name="上传", role="link"),
        dict(name="更多", role="link", newTab=True),
        dict(name="开始", role="button"),
    ]
    initial = dict(items=[*denied, valid], stamp="a")
    after = {**initial, "stamp": "b" if case == "stale" else "a"}
    surface = Mock(
        cancel=asyncio.Event(),
        snapshot=AsyncMock(side_effect=[initial, after]),
        online=case != "offline",
        readonly_image=False,
        practice=False,
        calculator=False,
        editor=False,
        label="example.invalid",
        activate=AsyncMock(),
        navigate=AsyncMock(),
        switch=AsyncMock(),
        reset=AsyncMock(),
        image=AsyncMock(),
    )
    del surface.select
    if case == "blocked":
        surface.verify.side_effect = NoAction("已拦截")

    async def reply(op: str, items: list[dict], **_: str) -> dict:
        assert op == "choose" and items == [valid]
        if case == "cancel":
            surface.cancel.set()
        return dict(index=None if case == "no-match" else 0)

    model = Mock(path=Path("test-model"), ask=AsyncMock(side_effect=reply))
    agent = Assistant(surface, model, case == "vision", case == "auto")
    confirm = AsyncMock(return_value=True)
    outcome = await agent.run("查看发布版本", confirm, lambda _: None)
    assert outcome["state"] == ("只读建议" if case == "ok" else "已停止")
    assert outcome["steps"] == []
    if case in {"vision", "auto", "offline"}:
        model.ask.assert_not_awaited()
    for method in (confirm, surface.activate, surface.switch, surface.navigate, surface.image, surface.reset):
        method.assert_not_awaited()
