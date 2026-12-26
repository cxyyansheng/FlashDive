"""Drive only the isolated application we start. Verify every point with the current UI tree."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import select
import subprocess
import time
from pathlib import Path

from PIL import Image
from Xlib import XK, X
from Xlib.ext import xtest

from linux_backend import AX, PREFIX, Sandbox, Tree, quit_proc
from policy import NoAction, checked_point, normalized, safe_label, same_target
from xshot import LIB, Shot

APPLICATIONS = {
    "mousepad": "mousepad",
    "xarchiver": "xarchiver",
    "engrampa": "engrampa",
    "gucharmap": "gucharmap",
    "calculator": "mate-calc",
}


def clean(s: str) -> str:
    return re.sub(r"\s*[\(（]_?[A-Za-z][\)）]$", "", s.strip())


class Native:
    point_clicks = True
    verified_points = True
    vision_edge = 800

    def __init__(self, app: str, language: str, cancel: asyncio.Event) -> None:
        self.name = APPLICATIONS[app]
        self.label = self.name + " · " + language
        self.language = language
        self.cancel = cancel
        self.calculator = app == "calculator"
        self.editor = app == "mousepad"
        self.scratch = ""
        self.sandbox = Sandbox()
        self.tree = Tree()
        self.opened = False
        self.popups: set[int] = set()
        self.camera: Shot | None = None

    def guard(self) -> None:
        self.sandbox.guard()
        if self.process.poll() is not None:
            raise NoAction("独立应用窗口已关闭")

    async def start(self) -> None:
        address = self.sandbox.start()
        self.conn = self.sandbox.conn
        self.root = self.conn.screen().root
        if LIB.is_file() and os.environ.get("SKY_DIRECT_CAPTURE") == "1":
            self.camera = Shot(self.sandbox)
        await self.tree.open(address)
        self.pipe, writer = os.pipe()
        self.sandbox.stack.callback(os.close, self.pipe)
        home = self.sandbox.home
        receipt = Path(__file__).with_name("receipt.so")
        if not receipt.exists():
            os.close(writer)
            raise NoAction("缺少回执模块，请先编译 receipt.c")
        env = dict(
            os.environ,
            HOME=home,
            XDG_CONFIG_HOME=home,
            XDG_CACHE_HOME=home,
            XDG_DATA_HOME=home,
            XDG_RUNTIME_DIR=home,
            GDK_BACKEND="x11",
            GTK_MODULES=str(receipt),
            LANGUAGE=self.language,
            LANG="C.UTF-8",
            LC_ALL="C.UTF-8",
            SKY_TRANSLATIONS=str(PREFIX / "share/locale"),
            SKY_RECEIPT_FD=str(writer),
            AT_SPI_BUS_ADDRESS=address,
        )
        try:
            self.process = subprocess.Popen(
                [str(PREFIX / "bin" / self.name)],
                env=env,
                cwd=home,
                pass_fds=[writer],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            )
        finally:
            os.close(writer)
        self.sandbox.stack.callback(quit_proc, self.process)
        for _ in range(70):
            self.guard()
            if self.windows():
                break
            await asyncio.sleep(0.07)
        else:
            raise NoAction("原生窗口未能打开")
        await asyncio.sleep(0.3)
        window, width, height = max(self.windows().values(), key=lambda v: v[1] * v[2])
        window.configure(x=max(0, (1000 - width) // 2), y=max(0, (920 - height) // 2))
        self.conn.sync()
        await asyncio.sleep(0.12)
        if not (await self.snapshot())["items"]:
            raise NoAction("未能获取可用的无障碍控件")

    def windows(self) -> dict:
        windows = {}
        for w in self.root.query_tree().children:
            try:
                if w.get_attributes().map_state == X.IsViewable:
                    q = w.get_geometry()
                    if q.width > 50 and q.height > 8:
                        windows[w.id] = (w, q.width, q.height)
            except Exception:
                continue
        return windows

    async def home(self) -> None:
        self.guard()
        code = self.conn.keysym_to_keycode(XK.string_to_keysym("Escape"))
        xtest.fake_input(self.conn, X.KeyPress, code)
        xtest.fake_input(self.conn, X.KeyRelease, code)
        self.conn.sync()
        if self.opened:
            if not self.popups:
                raise NoAction("弹出的菜单已改变，已暂停")
            for _ in range(32):
                if set(self.windows()).isdisjoint(self.popups):
                    self.opened = False
                    self.popups.clear()
                    return
                await asyncio.sleep(0.003)
            raise NoAction("未能确认菜单收起，已暂停")

    async def reset(self) -> None:
        self.guard()

    async def stop(self) -> None:
        self.cancel.set()

    async def image(self) -> bytes:
        self.guard()
        if self.camera:
            return self.camera.jpeg((0, 0, 1000, 1000), 88)
        data = self.root.get_image(0, 0, 1000, 1000, X.ZPixmap, 0xFFFFFF)
        im = Image.frombytes("RGB", (1000, 1000), data.data, "raw", "BGRX")
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        return buf.getvalue()

    async def snapshot(self) -> dict:
        self.guard()
        roles = {"push button", "menu"} if self.calculator else {"menu"}
        items, content = await self.tree.collect(roles)
        for item in items:
            item["name"] = clean(item["name"])
        title = self.label + ("　" + "  ".join(content) if content else "")
        return dict(items=items, title=title, stamp=json.dumps([items, content]), content=content)

    async def append_text(self, value: str, start: float) -> dict:
        if not self.editor:
            raise NoAction("文字输入只针对本次启动的空白编辑器")
        if self.opened:
            await self.home()
        self.guard()
        editors: list[tuple] = []
        await self.tree.collect(set(), editors)
        if len(editors) != 1:
            raise NoAction("找不到唯一的可见可编辑文档，未输入")
        at = editors[0]
        before = await self.tree.call(at, AX + ".Text", "GetText", "ii", [0, -1])
        if before != self.scratch:
            raise NoAction("当前内容与本次练习记录不符，未输入")
        if len(before + value) > 2048:
            raise NoAction("临时文档最多容纳 2048 个字符")
        self.guard()
        if self.cancel.is_set():
            raise NoAction("已停止")
        sent = await self.tree.call(
            at, AX + ".EditableText", "InsertText", "isi", [len(before), value, len(value.encode("utf-8"))]
        )
        after = await self.tree.call(at, AX + ".Text", "GetText", "ii", [0, -1])
        if not sent or after != before + value:
            raise NoAction("没有读回完全一致的文字，已暂停后续动作")
        self.scratch = after
        ms = round((time.perf_counter() - start) * 1000, 2)
        return dict(
            receipt=f"已输入 {len(value)} 个字符",
            changed=True,
            operation_ms=ms,
            verified_ms=ms,
            after=f"已核对全文，共 {len(after)} 个字符",
        )

    def verify(self, item: dict) -> None:
        if item["role"] != "menu" and not (self.calculator and item["role"] == "push button"):
            raise NoAction("只支持展示菜单或操作计算器按键")
        if not safe_label(item["name"]):
            raise NoAction("该操作超出允许范围")

    def receipts(self) -> list[tuple[str, str]]:
        items = []
        while select.select([self.pipe], [], [], 0)[0]:
            b = os.read(self.pipe, 8192)
            if not b:
                break
            for event in b.decode("utf-8", "replace").splitlines():
                kind, sep, label = event.partition("\t")
                if sep:
                    items.append((kind, clean(label)))
        return items

    async def activate(self, item: dict, before: dict, start: float) -> dict:
        self.verify(item)
        if self.opened:
            await self.home()
        initial = set(self.windows())
        matches = [r for r in before["items"] if same_target(item, r, tolerance=0) and r["rect"] == item["rect"]]
        if len(matches) != 1 or matches[0]["handle"] != item.get("handle"):
            raise NoAction("目标不再唯一，已暂停")
        try:
            current = await self.tree.target(matches[0]["handle"])
            current["name"] = clean(current["name"])
        except (TimeoutError, RuntimeError, KeyError, TypeError) as exc:
            raise NoAction("未能复查原控件，未点击") from exc
        if not same_target(current, item, tolerance=0) or current["rect"] != item["rect"]:
            raise NoAction("控件位置或文字已改变，未点击")
        self.guard()
        if self.cancel.is_set():
            raise NoAction("已停止")
        self.receipts()
        x, y = checked_point(item.get("proposed", item["xy"]), matches[0]["rect"], 1000, 1000)
        xtest.fake_input(self.conn, X.MotionNotify, x=x, y=y)
        xtest.fake_input(self.conn, X.ButtonPress, 1)
        xtest.fake_input(self.conn, X.ButtonRelease, 1)
        self.conn.sync()
        menu = item["role"] == "menu"
        deadline = time.perf_counter() + 0.55
        events: list[tuple[str, str]] = []
        while not self.cancel.is_set() and time.perf_counter() < deadline:
            events.extend(self.receipts())
            if events and (not menu or set(self.windows()) - initial):
                break
            await asyncio.sleep(0.003)
        receipt = time.perf_counter()
        self.opened = menu
        self.popups = set(self.windows()) - initial if menu else set()
        kind = "menu" if menu else "button"
        if not events or events[-1][0] != kind or normalized(events[-1][1]) != normalized(item["name"]):
            raise NoAction("没有核验到目标控件的激活信号，已暂停")
        if menu and not self.popups:
            raise NoAction("未发现新弹出的菜单，已暂停")
        if menu:
            title = self.label + "　" + item["name"]
        else:
            after = await self.snapshot()
            if before["content"] == after["content"]:
                await asyncio.sleep(0.07)
                after = await self.snapshot()
            if before["content"] == after["content"]:
                raise NoAction("按键已触发，但无法核实显示值的变化，已暂停")
            title = after["title"]
        return {
            "click_ms": round((receipt - start) * 1000, 2),
            "verified_ms": round((time.perf_counter() - start) * 1000, 2),
            "receipt": events[-1][1],
            "dispatched": [x, y],
            "trusted": True,
            "after": title,
            "changed": True,
        }

    async def close(self) -> None:
        self.tree.close()
        await asyncio.sleep(0)
        self.sandbox.close()
