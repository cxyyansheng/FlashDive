"""A fixed selection of blank, disposable workspaces. Mode changes never reuse an old target."""

from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path
from typing import Any

from browser_surface import Browser
from policy import NoAction, parse, workspace_command
from static_assets import Assets

OPTIONS = {
    "reader": "离线阅读器",
    "practice": "动态视觉练习",
    "motion": "移动目标 · 视觉跟踪",
    "photo": "截图标点 · 只读",
    "calculator": "计算器",
    "mousepad": "Mousepad 文本编辑器",
    "gucharmap": "字符映射表",
    "xarchiver": "Xarchiver 归档管理器",
    "engrampa": "Engrampa 归档管理器",
    "docs": "Python 中文文档 · 联网",
    "sphinx": "Sphinx 中文文档 · 联网",
    "pandas": "pandas 英文文档 · 联网",
    "numpy": "NumPy 英文文档 · 联网",
    "pytest": "pytest 英文文档 · 联网",
}
PAGES = {
    "docs": "https://docs.python.org/zh-cn/3/",
    "sphinx": "https://www.sphinx-doc.org/zh-cn/master/",
    "pandas": "https://pandas.pydata.org/docs/",
    "numpy": "https://numpy.org/doc/stable/",
    "pytest": "https://docs.pytest.org/en/stable/",
}


class Workspace:
    options = OPTIONS

    def __init__(self, chrome: str | None, language: str, cancel: asyncio.Event, with_model: bool = True) -> None:
        self.options = OPTIONS.copy()
        if not Path(__file__).with_name("patch_match.so").is_file():
            self.options.pop("motion")
        if not with_model:
            for kind in ("practice", "motion", "photo"):
                self.options.pop(kind, None)
        self.chrome = chrome
        self.language = language
        self.cancel = cancel
        self.current = "reader"
        self.target: Any = self.build(self.current)

    def build(self, kind: str) -> Any:
        if kind in PAGES or kind == "reader":
            page = Browser(PAGES.get(kind, ""), self.chrome, False, self.cancel)
            page.verified_points = True
            if kind in PAGES and os.environ.get("SKY_STATIC_ASSETS") == "1":
                page.assets = Assets()
            return page
        if kind == "photo":
            from photo import Photo

            return Photo(self.cancel)
        if kind == "motion":
            from motion import Motion

            return Motion(self.cancel)
        if kind == "practice":
            from practice import Practice

            return Practice(self.cancel)
        if kind not in OPTIONS:
            raise NoAction("此应用不在可选范围内")
        from native_surface import Native

        return Native(kind, self.language, self.cancel)

    def __getattr__(self, key: str) -> Any:
        return getattr(self.target, key)

    async def select(self, text: str) -> tuple[str, str]:
        plan = parse(text)
        destinations = [workspace_command(step) for step in plan]
        if any(destinations[1:]):
            raise NoAction("一次指令只切换一个窗口，请将打开应用写在第一步")
        app = destinations[0]
        if not app:
            return text, ""
        if self.cancel.is_set():
            raise NoAction("已停止")
        if app != self.current and getattr(self.target, "scratch", ""):
            raise NoAction("临时文档还有内容。请用上方窗口菜单手动切换并确认丢弃")
        await self.switch(app)
        if self.cancel.is_set():
            raise NoAction("已停止，未执行后续步骤")
        if self.current != app or not (await self.target.snapshot()).get("title"):
            raise NoAction("没有确认到指定窗口")
        return "然后".join(v.text for v in plan[1:]), OPTIONS[app]

    async def switch(self, kind: str) -> None:
        if kind not in self.options:
            raise NoAction("此窗口需要视觉模型或额外的采屏模块，未切换")
        if kind == self.current:
            return
        await self.target.close()
        self.current = ""
        try:
            self.target = self.build(kind)
            await self.target.start()
            self.current = kind
        except Exception as exc:
            with contextlib.suppress(Exception):
                await self.target.close()
            self.target = self.build("reader")
            await self.target.start()
            self.current = "reader"
            if kind in PAGES:
                raise NoAction("在线文档未能加载，已返回离线阅读器。请检查网络或稍后重试") from exc
            raise NoAction("窗口启动失败，已返回内置阅读器。请检查应用依赖或网络") from exc
