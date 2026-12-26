"""A screen-only reaction demo in its own display. The detector never sees the judge or its annotations."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image
from Xlib import X
from Xlib.ext import xtest

from linux_backend import Sandbox
from policy import NoAction, practice_request


def encoded(data: bytes) -> bytes:
    im = Image.frombytes("RGB", (1000, 1000), data, "raw", "BGRX")
    out = io.BytesIO()
    im.save(out, "JPEG", quality=80)
    return out.getvalue()


class Practice:
    label = "动态视觉练习"
    practice = True

    def __init__(self, cancel: asyncio.Event) -> None:
        self.cancel = cancel
        self.sandbox = Sandbox()
        self.proc: asyncio.subprocess.Process | None = None
        self.edge = int(os.getenv("SKY_PRACTICE_EDGE", "512"))
        self.preview: bytes = b""
        self.title = self.label

    def guard(self) -> None:
        self.sandbox.guard()
        if not self.proc or self.proc.returncode is not None:
            raise NoAction("练习窗口已经退出")

    def check(self) -> None:
        if self.cancel.is_set():
            raise NoAction("已停止，未发送后续点击")
        self.guard()

    async def start(self) -> None:
        self.sandbox.start(accessibility=False)
        self.conn = self.sandbox.conn
        self.root = self.conn.screen().root
        await self.new_board()

    async def new_board(self) -> None:
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            str(Path(__file__).with_name("practice_board.py")),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        if not (await self.read()).get("ready"):
            raise NoAction("无法打开练习窗口")

    async def end_board(self) -> None:
        proc = self.proc
        self.proc = None
        if not proc:
            return
        if proc.stdin:
            proc.stdin.close()
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), 0.8)
            except TimeoutError:
                if proc.returncode is None:
                    proc.terminate()
                await proc.wait()

    async def read(self) -> dict:
        self.guard()
        assert self.proc and self.proc.stdout
        try:
            raw = await asyncio.wait_for(self.proc.stdout.readline(), timeout=2.0)
            return json.loads(raw)
        except (TimeoutError, ValueError) as e:
            raise NoAction("未能核实练习窗口的回执") from e

    async def tell(self, command: str) -> None:
        self.guard()
        assert self.proc and self.proc.stdin
        self.proc.stdin.write((command + "\n").encode())
        await self.proc.stdin.drain()

    async def home(self) -> None:
        self.preview = b""
        self.title = self.label
        await self.end_board()
        await self.new_board()

    async def snapshot(self) -> dict:
        return dict(title=self.title, items=[])

    def pixels(self) -> bytes:
        self.guard()
        return self.root.get_image(0, 0, 1000, 1000, X.ZPixmap, 0xFFFFFF).data

    async def image(self) -> bytes:
        return self.preview or encoded(self.pixels())

    async def stop(self) -> None:
        self.cancel.set()

    async def close(self) -> None:
        try:
            await self.end_board()
        finally:
            self.sandbox.close()

    async def run_visual(self, text: str, model: Any, publish: Callable[[dict], None], steps: list[dict]) -> str:
        goal, total = practice_request(text)
        if model.path is None:
            raise NoAction("视觉练习需要本机模型，请启用模型后重试")
        publish(dict(state="准备视觉模型", step=1, count=total, task=text))
        await model.ask("prepare", goal=goal, edge=self.edge)
        self.check()
        interrupted = True
        try:
            for index in range(1, total + 1):
                self.check()
                await self.tell("clear")
                if not (await self.read()).get("clear"):
                    raise NoAction("练习窗口未能复位")
                baseline = self.pixels()
                publish(dict(state="等待画面变化", step=index, count=total, task=text))
                await self.tell("show")
                deadline = time.monotonic() + 2.0
                while True:
                    await asyncio.sleep(0.006)
                    self.check()
                    observed = self.pixels()
                    if observed != baseline:
                        break
                    if time.monotonic() >= deadline:
                        raise NoAction("没有检测到新画面，未点击")
                captured = time.perf_counter_ns()
                raw = encoded(observed)
                self.check()
                publish(dict(state="视觉定位", step=index, count=total, task=text))
                out = await model.ask("ground", image=base64.b64encode(raw).decode(), goal=goal, edge=self.edge)
                self.check()
                xy = out.get("point")
                if not xy or not all(type(v) is int and 0 <= v < 1000 for v in xy):
                    raise NoAction("视觉模型未提供有效坐标，已停止")
                if self.pixels() != observed:
                    raise NoAction("定位时画面变动，已作废旧坐标")
                self.check()
                x, y = xy
                xtest.fake_input(self.conn, X.MotionNotify, x=x, y=y)
                xtest.fake_input(self.conn, X.ButtonPress, 1)
                xtest.fake_input(self.conn, X.ButtonRelease, 1)
                self.conn.sync()
                receipt = await self.read()
                self.preview = raw
                if not receipt["hit"] or xy != receipt["xy"]:
                    self.title = f"第 {index} 次未命中"
                    raise NoAction(f"第 {index} 次点击未命中，已停止。模型坐标为 {xy}")
                self.title = f"已命中 {index} / {total}"
                row = dict(
                    state="已核验",
                    task=text,
                    name="蓝色方块",
                    receipt="蓝色方块",
                    xy=xy,
                    step=index,
                    count=total,
                    trusted=True,
                    changed=True,
                    manual=False,
                    route="截图定位",
                    click_ms=receipt["click_ms"],
                    infer_ms=out["ms"],
                    verified_ms=round((time.perf_counter_ns() - receipt["shown_ns"]) / 1e6, 2),
                    capture_ms=round((captured - receipt["shown_ns"]) / 1e6, 2),
                    cold=out.get("compiled"),
                    after=self.title,
                    engine=out["engine"],
                    edge=self.edge,
                )
                steps.append(row)
                publish(row)
            interrupted = False
        finally:
            if interrupted:
                await self.end_board()
                await self.new_board()
        latencies = sorted(v["click_ms"] for v in steps)
        fast = sum(t <= 200 for t in latencies)
        median = latencies[(len(latencies) - 1) // 2]
        return f"{total} 次全部命中。中位延迟 {median:.1f} ms，{fast} 次在 200 ms 内。"
