"""Image-pair registration that can be tested without an X11 display."""

from __future__ import annotations

import ctypes as c
from pathlib import Path

from policy import NoAction

LIB = Path(__file__).with_name("patch_match.so")


class Registration:
    def __init__(self) -> None:
        if not LIB.is_file():
            raise NoAction("缺少通用图像位移模块，请先编译 patch_match.c")
        self.compare = c.CDLL(str(LIB)).displacement
        self.compare.argtypes = [c.c_char_p, c.c_char_p, c.c_int, c.c_int, c.POINTER(c.c_int), c.POINTER(c.c_double)]
        self.compare.restype = c.c_int

    def locate(self, previous: bytes, current: bytes, point: list[int]) -> tuple[list[int], float, float]:
        if len(previous) != 4_000_000 or len(current) != 262_144:
            raise NoAction("采屏尺寸不符合预期")
        if len(point) != 2 or not all(type(n) is int and 0 < n < 1000 for n in point):
            raise NoAction("初始点不在目标窗口内")
        displacement = (c.c_int * 2)()
        confidence = (c.c_double * 2)()
        ok = self.compare(previous, current, *point, displacement, confidence)
        xy = [x + d for x, d in zip(point, displacement, strict=True)]
        if not ok or not all(0 < n < 1000 for n in xy):
            raise NoAction("两帧之间没有找到唯一的局部匹配，已停止")
        return xy, round(confidence[0], 3), round(confidence[1], 3)
