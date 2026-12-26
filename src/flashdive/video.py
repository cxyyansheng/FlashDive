"""Capture only the generated tab. Synchronize independent runs by browser timestamps."""

from __future__ import annotations

import asyncio
import base64
import bisect
import io
import math
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image


def encoder() -> str:
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


class Capture:
    def __init__(self) -> None:
        self.frames: list[tuple[float, bytes]] = []
        self.times: list[float] = []
        self.running = False
        self.duration = 0.0

    async def start(self, page: Any) -> None:
        self.cdp = await page.context.new_cdp_session(page)
        self.running = True
        self.cdp.on("Page.screencastFrame", self.accept)
        await self.cdp.send(
            "Page.startScreencast", dict(format="jpeg", quality=94, maxWidth=640, maxHeight=800, everyNthFrame=1)
        )
        self.initial = await page.screenshot(type="jpeg", quality=95)
        await asyncio.sleep(0.15)

    async def accept(self, event: dict) -> None:
        if not self.running:
            return
        self.frames.append((event["metadata"]["timestamp"], base64.b64decode(event["data"])))
        try:
            await self.cdp.send("Page.screencastFrameAck", dict(sessionId=event["sessionId"]))
        except Exception:
            if self.running:
                raise

    async def stop(self, page: Any, epoch: float, elapsed: float) -> None:
        self.duration = elapsed / 1000
        await asyncio.sleep(0.15)
        final = await page.screenshot(type="jpeg", quality=95)
        self.running = False
        await self.cdp.send("Page.stopScreencast")
        await self.cdp.detach()
        series = sorted((t - epoch, data) for t, data in self.frames if 0 <= t - epoch <= self.duration)
        if len(series) < 2:
            raise RuntimeError("No live screencast. Check Chromium CDP timestamps.")
        self.frames = [(-1.0, self.initial), *series, (self.duration, final)]
        self.times = [f[0] for f in self.frames]

    def at(self, t: float) -> Image.Image:
        idx = max(0, bisect.bisect_right(self.times, t) - 1)
        with Image.open(io.BytesIO(self.frames[idx][1])) as im:
            if im.size != (640, 800):
                raise ValueError("Unexpected screencast size")
            return im.convert("RGB")


def combine(captures: list[Capture], out: Path) -> dict:
    if len(captures) != 2 or out.exists():
        raise ValueError("Expected one pair and a new output file")
    fps = 24
    lead = 1
    tail = 2
    n = math.ceil((lead + max(c.duration for c in captures) + tail) * fps)
    args = [
        encoder(),
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x800",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        with proc.stdin:
            for i in range(n):
                frame = Image.new("RGB", (1280, 800))
                for j, c in enumerate(captures):
                    frame.paste(c.at(i / fps - lead), (640 * j, 0))
                proc.stdin.write(frame.tobytes())
        if proc.wait() != 0:
            raise RuntimeError("Video encoding failed")
    return {
        "fps": fps,
        "frames": n,
        "lead_s": lead,
        "tail_s": tail,
        "sequential": True,
        "order": ["original", "flash"],
        "duration_s": [c.duration for c in captures],
        "live_frame_seconds": [c.times[1:-1] for c in captures],
    }
