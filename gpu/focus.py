"""Geometry for a second, image-only look at small targets. No control trees or screen actions."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

LEVELS = {"direct": "直接定位", "quick": "快速放大", "detail": "精细放大"}
PHOTO_EDGE = 1408 if os.environ.get("SKY_PHOTO_EDGE") == "1408" else 992
SIZES = {"quick": (640, 640), "detail": (PHOTO_EDGE, 800)}
ABSENT = " If no visible control satisfies the request, return [0,0]."
JSON_POINT = os.environ.get("SKY_POINT_STYLE") == "json"
PLAIN_SUFFIX = " Reply only with a single click point [x,y], never a box."
PLAIN_SYSTEM = "Ground this request on the screenshot. Return only its center as [x,y] on a 0-1000 scale."
INSTRUCTION = "" if JSON_POINT else PLAIN_SUFFIX
POINT_SYSTEM = (
    "You are a visual pointer. Output two numbers in a JSON list. The first is the horizontal position and "
    "the second is the vertical position of the center. Each ranges from 0 to 1000."
    if JSON_POINT
    else PLAIN_SYSTEM
)


@contextmanager
def plain_coordinates(core: Any) -> Iterator[None]:
    """A single retry in a single-request worker. Prefix KV from another instruction must never be reused."""
    encoder, memo = core.encoder, core.screen_cache
    saved = encoder.point_system
    if memo is not None:
        memo.raw = None
    encoder.point_system = PLAIN_SYSTEM
    try:
        yield
    finally:
        encoder.point_system = saved
        if memo is not None:
            memo.raw = None


def valid(xy: object, w: int, h: int) -> bool:
    return (
        isinstance(xy, list)
        and len(xy) == 2
        and all(type(x) is int and 0 <= x < cap for x, cap in zip(xy, (w, h), strict=True))
    )


def region(w: int, h: int, center: list[int], side: int) -> tuple[int, int, int, int]:
    if not valid(center, w, h) or side not in (640, 800):
        raise ValueError("截图范围无效")
    width = min(w, side)
    height = min(h, side)
    x = min(w - width, max(0, center[0] - width // 2))
    y = min(h - height, max(0, center[1] - height // 2))
    return x, y, x + width, y + height


def focus(pixels: Any, goal: str, mode: str, locate: Callable[[Any, str, int], dict]) -> dict:
    """Keep the original screen on device. The second pass only sees the crop and the same goal."""
    if mode not in SIZES:
        raise ValueError("未知放大方式")
    h, w = pixels.shape[:2]
    edge, side = SIZES[mode]
    prompt = goal + ABSENT + INSTRUCTION
    first = locate(pixels, prompt, edge)
    first["passes"] = 1
    point = first.get("point")
    if point == [0, 0]:
        return first
    if not valid(point, w, h):
        first["point"] = None
        return first
    x, y, right, bottom = region(w, h, point, side)
    if (right - x, bottom - y) == (w, h) and w * h <= edge * edge:
        return first
    second = locate(pixels[y:bottom, x:right], prompt, side)
    xy = second.get("point")
    final = [x + xy[0], y + xy[1]] if valid(xy, right - x, bottom - y) else None
    if xy == [0, 0]:
        final = [0, 0]
    second.update(
        point=final,
        coarse=point,
        passes=2,
        view=[x, y, right, bottom],
        compiled=bool(first.get("compiled") or second.get("compiled")),
    )
    return second


def zoom_screen(pixels: Any, raw: bytes, goal: str, backend: Any) -> dict:
    """Protect a single verified image prefix while a second pass sees a different crop."""
    core = backend.core
    reused = False

    def locate(image: Any, prompt: str, edge: int) -> dict:
        nonlocal reused
        if image is pixels:
            first = backend.locate(raw, prompt, edge)
            reused = bool(first.get("reused_screen"))
            return first
        memo = core.screen_cache
        if memo is None or memo.raw != raw or memo.edge != SIZES["detail"][0]:
            return backend.locate(image, prompt, edge)
        # Processing a crop uses the same KV bank. Only the immutable image prefix can be restored.
        bank = core.kv[..., : memo.end, :]
        original = bank.clone()
        core.screen_cache = None
        try:
            return backend.locate(image, prompt, edge)
        finally:
            try:
                bank.copy_(original)
            except BaseException:
                memo.raw = None
                raise
            finally:
                core.screen_cache = memo

    result = focus(pixels, goal, "detail", locate)
    result["reused_screen"] = reused
    return result
