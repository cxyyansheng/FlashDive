"""The VLM selects the initial point. Track only local displacement inside a blank practice display."""

from __future__ import annotations

import asyncio
import base64
import io
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from Xlib import X
from Xlib.ext import damage, xtest

from policy import NoAction, motion_request
from practice import Practice, encoded
from registration import Registration


def annotated(raw: bytes, first: list[int], clicked: list[int]) -> bytes:
    """Replay feedback only. Called after the action, outside the measured interval."""
    image = Image.frombytes("RGB", (1000, 1000), raw, "raw", "BGRX")
    draw = ImageDraw.Draw(image)
    line = (*first, *clicked)
    draw.line(line, fill="#ffffff", width=8)
    draw.line(line, fill="#17224a", width=4)
    for pos, color in ((first, "#ffffff"), (clicked, "#f9cb34")):
        x, y = pos
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color, outline="#17224a", width=3)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=86)
    return buf.getvalue()


class Motion(Practice):
    label = "移动目标"
    moving = True

    async def start(self) -> None:
        self.tracker = Registration()
        await super().start()
        self.conn.damage_query_version()
        self.changes = self.root.damage_create(damage.DamageReportNonEmpty)

    async def new_board(self) -> None:
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            str(Path(__file__).with_name("motion_board.py")),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        if not (await self.read()).get("ready"):
            raise NoAction("无法打开移动练习窗口")

    async def changed(self) -> bytes:
        deadline = time.monotonic() + 1.8
        while time.monotonic() < deadline:
            self.check()
            while self.conn.pending_events():
                event = self.conn.next_event()
                # Only the presence of a repaint is used. Never pass regions or rectangles to the model.
                if getattr(event, "damage", None) == self.changes:
                    return self.pixels()
            await asyncio.sleep(0.001)
        raise NoAction("没有检测到新画面")

    async def action(self, goal: str, color: int, model: Any) -> dict:
        await self.tell("clear")
        if not (await self.read()).get("clear"):
            raise NoAction("移动练习窗口未能复位")
        self.conn.damage_subtract(self.changes)
        self.conn.sync()
        while self.conn.pending_events():
            self.conn.next_event()
        await self.tell(f"show {color}")
        previous = await self.changed()
        start = time.perf_counter_ns()
        raw = base64.b64encode(encoded(previous)).decode()
        output = await model.ask("ground", image=raw, goal=goal, edge=512, live=True)
        self.check()
        point = output.get("point")
        if not isinstance(point, list) or len(point) != 2 or not all(type(n) is int and 0 < n < 1000 for n in point):
            raise NoAction("视觉模型没有给出有效初始点")
        t = time.perf_counter_ns()
        if t - start > 280_000_000:
            raise NoAction("识别用时太长，原画面已作废")
        u, v = (min(744, max(0, value - 128)) for value in point)
        current = self.root.get_image(u, v, 256, 256, X.ZPixmap, 0xFFFFFF).data
        xy, confidence, gap = self.tracker.locate(previous, current, point)
        adjusted = (time.perf_counter_ns() - t) / 1e6
        self.check()
        if adjusted > 45:
            raise NoAction("画面更新太慢，放弃过期坐标")
        xtest.fake_input(self.conn, X.MotionNotify, x=xy[0], y=xy[1])
        xtest.fake_input(self.conn, X.ButtonPress, 1)
        xtest.fake_input(self.conn, X.ButtonRelease, 1)
        self.conn.sync()
        receipt = await self.read()
        confirmed = time.perf_counter_ns()
        if "hit" not in receipt or xy != receipt.get("xy"):
            raise NoAction("没有收到有效的移动练习回执")
        self.preview = annotated(self.pixels(), point, xy)
        if not receipt["hit"]:
            raise NoAction(f"本次移动目标没有命中，后续点击已停止。模型点 {point}，实际落点 {xy}。")
        return dict(
            xy=xy,
            initial=point,
            trusted=True,
            changed=True,
            manual=False,
            confidence=confidence,
            separation=gap,
            route="视觉与局部跟踪",
            click_ms=receipt["click_ms"],
            infer_ms=output["ms"],
            verified_ms=round((confirmed - receipt["shown_ns"]) / 1e6, 2),
            adjust_ms=round(adjusted, 2),
            capture_ms=round((start - receipt["shown_ns"]) / 1e6, 2),
            speed=receipt["speed"],
            precision=output.get("precision", "BF16"),
        )

    async def run_visual(self, text: str, model: Any, publish: Callable[[dict], None], steps: list[dict]) -> str:
        goal, color, name, count = motion_request(text)
        if not model.path:
            raise NoAction("移动目标实验需要开启视觉模型")
        publish(dict(state="准备视觉模型", step=1, count=count, task=text))
        blank = base64.b64encode(encoded(bytes(4_000_000))).decode()
        await model.ask("ground", image=blank, goal=goal, edge=512, live=True)
        self.check()
        complete = False
        try:
            for i in range(1, count + 1):
                self.check()
                publish(dict(state="移动定位", step=i, count=count, task=text))
                event = await self.action(goal, color, model)
                self.title = f"第 {i}/{count} 次命中，目标速度约 {event['speed']} 像素/秒"
                row = dict(
                    state="已核验", step=i, count=count, task=text, name=name, receipt=name, after=self.title, **event
                )
                steps.append(row)
                publish(row)
            complete = True
        finally:
            if not complete:
                await self.end_board()
                await self.new_board()
        times = sorted(s["click_ms"] for s in steps)
        fast = sum(t <= 200 for t in times)
        return f"{count} 次命中，{fast} 次在 200 ms 内。白点是模型初始点，黄点是跟踪后的实际落点。"
