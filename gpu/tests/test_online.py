"""A public document link must be named, same-origin, read-only, visible and unambiguous."""

from __future__ import annotations

import asyncio

import pytest

from browser_surface import Browser
from policy import NoAction, parse, workspace_command
from workspace import PAGES, Workspace


@pytest.mark.parametrize("key", ["docs", "sphinx", "pandas", "numpy", "pytest"])
def test_online_menu(key: str) -> None:
    item = Workspace.options[key].split(" · ")[0]
    assert workspace_command(parse("打开" + item)[0]) == key
    workspace = Workspace(None, "zh_CN", asyncio.Event())
    page = workspace.build(key)
    assert isinstance(page, Browser) and page.url == PAGES[key] and page.online
    assert not workspace.target.online


def test_hides_unavailable_document_controls() -> None:
    page = Browser(PAGES["docs"], None, False, asyncio.Event())
    base = dict(name="教程", role="link", href=page.url + "tutorial/", newTab=False)
    invalid = [
        dict(base, name="支付"),
        dict(base, name="另开", newTab=True),
        dict(base, name="外部", href="https://external.invalid/"),
        dict(base, name="登录", href=page.url + "login"),
        dict(base, name="文件", href="file:///blocked"),
        dict(base, name="按钮", role="button"),
        dict(base, name="无效", href=""),
    ]
    repeated = [dict(base, name="FAQ"), dict(base, name="ＦＡＱ")]
    assert page.public_choices([base, *invalid, *repeated]) == ["教程"]
    for item in invalid:
        with pytest.raises(NoAction):
            page.verify(item)
