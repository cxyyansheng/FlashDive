"""Private Chromium viewport on Xvfb. The offline calibration frame has no targets from a task."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from PIL import Image
from Xlib import X

from linux_backend import Sandbox
from policy import NoAction
from xshot import Shot

CALIBRATION = """<!doctype html><style>
html,body{margin:0;background:#107bce}
i{display:block;width:47px;height:13px;background:#ca1b4b}
b{position:fixed;right:0;bottom:0;width:7px;height:9px;background:#09df39}
</style><i></i><b></b>"""


class Viewport:
    def __init__(self) -> None:
        self.display = Sandbox()
        self.camera: Shot | None = None
        self.bounds: tuple[int, int, int, int] | None = None

    async def create(self, chromium: Any, executable: str | None, flags: list[str]) -> Any:
        self.display.start(accessibility=False, wide=True)
        self.camera = Shot(self.display)
        profile = Path(self.display.home) / "private"
        (profile / "Default").mkdir(parents=True)
        preferences = {
            "translate": {"enabled": False},
            "translate_blocked_languages": ["zh-CN", "zh", "zh-TW", "en", "en-US"],
            "intl": {"accept_languages": "zh-CN,zh,en-US,en", "selected_languages": "zh-CN,zh,en-US,en"},
        }
        (profile / "Default" / "Preferences").write_text(json.dumps(preferences), encoding="utf8")
        return await chromium.launch_persistent_context(
            user_data_dir=str(profile),
            executable_path=executable,
            headless=False,
            env=dict(os.environ),
            viewport={"width": 1120, "height": 832},
            device_scale_factor=1,
            service_workers="block",
            accept_downloads=False,
            locale="zh-CN",
            args=[*flags, "--disable-translate", "--lang=zh-CN", "--accept-lang=zh-CN,zh,en-US,en"],
        )

    @staticmethod
    async def geometry(page: Any) -> list:
        return await page.evaluate(
            "() => [screenX, screenY, outerWidth, outerHeight, innerWidth, innerHeight, devicePixelRatio]"
        )

    async def calibrate(self, page: Any) -> None:
        self.display.guard()
        await page.bring_to_front()
        await page.set_content(CALIBRATION)
        self.layout = await self.geometry(page)
        if self.layout[-3:] != [1120, 832, 1]:
            raise NoAction("独立浏览器的尺寸或缩放不符")
        root = self.display.conn.screen().root
        for _ in range(10):
            await asyncio.sleep(0.06)
            self.display.guard()
            data = root.get_image(0, 0, 1500, 1200, X.ZPixmap, 0xFFFFFF).data
            screen = Image.frombytes("RGB", (1500, 1200), data, "raw", "BGRX")
            offset = screen.tobytes().find(bytes.fromhex("ca1b4b") * 28)
            if offset < 0 or offset % 3:
                continue
            y, x = divmod(offset // 3, 1500)
            if x + 1120 > 1500 or y + 832 > 1200:
                continue
            if screen.getpixel((x + 1116, y + 827)) == (9, 223, 57):
                self.bounds = x, y, x + 1120, y + 832
                return
        raise NoAction("独立浏览器校准失败，未开始点击")

    async def image(self, page: Any) -> bytes:
        if not self.camera or not self.bounds or await self.geometry(page) != self.layout:
            raise NoAction("浏览器位置已变，请重新打开当前窗口")
        return self.camera.jpeg(self.bounds)

    def close(self) -> None:
        self.display.close()
