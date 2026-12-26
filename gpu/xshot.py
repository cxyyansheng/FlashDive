"""Fast JPEG capture tied to one authenticated, disposable Xvfb server."""

from __future__ import annotations

import ctypes as c
import threading
from pathlib import Path
from typing import Any

LIB = Path(__file__).with_name("bgr_jpeg.so")


class Shot:
    def __init__(self, sandbox: Any) -> None:
        sandbox.guard()
        name = sandbox.session
        if not isinstance(name, str) or not name.startswith(":") or not name[1:].isdecimal():
            raise ValueError("需要独立的 Xvfb 显示器")
        self.lib = lib = c.CDLL(str(LIB.resolve()))
        self.lock = threading.Lock()
        if not lib.XInitThreads():
            raise RuntimeError("无法初始化 X11 线程同步")
        lib.XOpenDisplay.argtypes = [c.c_char_p]
        lib.XOpenDisplay.restype = c.c_void_p
        lib.XCloseDisplay.argtypes = [c.c_void_p]
        lib.frame.argtypes = [c.c_void_p] + 5 * [c.c_int] + [c.POINTER(c.c_void_p), c.POINTER(c.c_ulong)]
        lib.release.argtypes = [c.c_void_p]
        lib.release.restype = None
        self.sandbox = sandbox
        self.screen = sandbox.conn.screen()
        self.display = lib.XOpenDisplay(name.encode("ascii"))
        if not self.display:
            raise RuntimeError("无法连接本次会话的独立显示器")
        sandbox.stack.callback(self.close)

    def jpeg(self, rect: tuple[int, int, int, int], quality: int = 86) -> bytes:
        with self.lock:
            self.sandbox.guard()
            left, top, x, y = rect
            if not (
                0 <= left < x <= self.screen.width_in_pixels
                and 0 <= top < y <= self.screen.height_in_pixels
                and self.display
            ):
                raise RuntimeError("截取区域超出独立窗口")
            ptr = c.c_void_p()
            size = c.c_ulong()
            if not self.lib.frame(self.display, left, top, x - left, y - top, quality, c.byref(ptr), c.byref(size)):
                raise RuntimeError("独立窗口不是预期的 BGRX 像素格式")
            try:
                return c.string_at(ptr, size.value)
            finally:
                self.lib.release(ptr)

    def close(self) -> None:
        with self.lock:
            if self.display:
                self.lib.XCloseDisplay(self.display)
                self.display = None
