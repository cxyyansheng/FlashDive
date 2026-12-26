"""A read-only target preview. This surface has no input, browser or window APIs."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import time
from typing import Any

from PIL import Image, UnidentifiedImageError

from focus import ABSENT, INSTRUCTION, LEVELS, PHOTO_EDGE
from policy import NoAction

PHOTO_LIMIT = 5_000_000


def sanitize(raw: bytes) -> tuple[bytes, tuple[int, int]]:
    """Decode pixels only. Discard metadata, paths, trailing bytes and embedded thumbnails."""
    if not 100 <= len(raw) <= PHOTO_LIMIT:
        raise NoAction("请选择 5 MB 以内的截图")
    try:
        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as src:
            w, h = src.size
            if not (min(w, h) >= 128 and max(w, h) <= 4096 and w * h <= 8_400_000 and max(w, h) <= 4 * min(w, h)):
                raise NoAction("截图过大、过小或过长，请裁剪后重试")
            data = io.BytesIO()
            src.convert("RGB").save(data, format="JPEG", quality=94, subsampling=0)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError) as exc:
        raise NoAction("无法读取截图，请换一张图片") from exc
    if data.tell() > PHOTO_LIMIT:
        raise NoAction("截图细节过多，请缩小后重试")
    return data.getvalue(), (w, h)


class Photo:
    label = "截图标点"
    readonly_image = True

    def __init__(self, cancel: asyncio.Event) -> None:
        self.cancel = cancel
        self.level = "direct"
        self.data = b""
        self.size = (0, 0)
        self.model: Any = None
        self.prime_ms: float | None = None
        stub = io.BytesIO()
        Image.new("RGB", (920, 340), "#edf3f3").save(stub, format="JPEG")
        self.empty = stub.getvalue()

    def set_level(self, name: str) -> None:
        if name not in LEVELS:
            raise NoAction("未知截图模式")
        self.level = name

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        self.cancel.set()

    async def home(self) -> None:
        self.prime_ms = None
        self.data = b""
        self.size = (0, 0)
        if self.model is not None and self.model.ready:
            await self.model.ask("forget")
        self.model = None

    async def close(self) -> None:
        await self.home()

    async def replace(self, raw: bytes) -> None:
        data, size = sanitize(raw)
        await self.home()
        self.data, self.size = data, size

    async def prepare_photo(self, model: Any) -> None:
        if not self.data or self.cancel.is_set() or not model.ready or os.environ.get("SKY_PRIME_SCREEN") != "1":
            return
        start = time.perf_counter()
        self.model = model
        result = await model.ask(
            "prime_screen", image=base64.b64encode(self.data).decode(), edge=PHOTO_EDGE, photo=True
        )
        if result.get("staged") and not self.cancel.is_set():
            self.prime_ms = round(1000 * (time.perf_counter() - start), 2)

    async def snapshot(self) -> dict:
        w, h = self.size
        title = f"已载入 {w} × {h} 截图" if self.data else "选择一张截图开始"
        if self.prime_ms is not None:
            title += f" · 预处理 {self.prime_ms:.0f} ms"
        return dict(title=title, items=[])

    async def image(self) -> bytes:
        return self.data or self.empty

    async def suggest(self, text: str, model: Any) -> dict:
        if not self.data:
            raise NoAction("请先选择截图并确认发送到本地服务")
        if not model.path:
            raise NoAction("截图标点需要启动模型")
        goal = text.strip()
        if not 1 <= len(goal) <= 320 or "<|" in goal or any(ord(c) < 32 and c != "\n" for c in goal):
            raise NoAction("请用不超过 320 个字符描述一个目标")
        if self.cancel.is_set():
            raise NoAction("标点已取消")
        start = time.perf_counter()
        self.model = model
        if self.level == "direct":
            goal = goal + ABSENT + INSTRUCTION
        ans = await model.ask(
            "ground",
            image=base64.b64encode(self.data).decode(),
            goal=goal,
            edge=PHOTO_EDGE,
            level=self.level,
            live=True,
            photo=True,
        )
        if self.cancel.is_set():
            raise NoAction("标点已取消")
        duration = round((time.perf_counter() - start) * 1000, 2)
        xy = ans.get("point")
        if xy == [0, 0]:
            raise NoAction("模型没有找到对应目标。请确认它在截图中可见，或换一种描述。")
        if (
            not isinstance(xy, list)
            or len(xy) != 2
            or not all(type(x) is int and 0 <= x < n for x, n in zip(xy, self.size, strict=True))
        ):
            raise NoAction("模型未给出有效单点，请缩小截图范围或改写目标")
        reuse = bool(ans.get("reused_screen"))
        note = "，已复用同图前缀" if reuse else ""
        if ans.get("precision"):
            note += "，" + ans["precision"]
        if reuse and self.prime_ms is not None:
            note += f"，首次预处理另计 {self.prime_ms:.0f} ms"
        label = LEVELS[self.level]
        if self.level != "direct" and ans.get("passes") == 1:
            note += "，小图沿用全图结果"
        msg = f"{label}建议在 ({xy[0]}, {xy[1]})，耗时 {duration:.0f} ms{note}。目标可能不存在，请核对圆点。"
        return dict(
            state="只读建议",
            xy=xy,
            steps=[],
            message=msg,
            total_ms=duration,
            reuse=reuse,
            level=self.level,
            passes=ans.get("passes", 1),
            view=ans.get("view"),
            prime_ms=self.prime_ms,
            infer_ms=ans.get("ms"),
            engine=ans.get("engine"),
            compiled=bool(ans.get("compiled")),
        )
