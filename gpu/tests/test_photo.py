"""A preview must never be able to send an action or retain an old prediction."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from assistant_engine import Assistant
from photo import Photo, sanitize
from policy import NoAction


def picture(size: tuple[int, int] = (640, 360), fmt: str = "JPEG") -> bytes:
    data = io.BytesIO()
    Image.new("RGB", size, "#c4cbd1").save(data, fmt)
    return data.getvalue()


def test_screenshot_ignores_metadata() -> None:
    raw, size = sanitize(picture() + b"REMOVE_TRAILING_DATA")
    assert size == (640, 360) and b"REMOVE_TRAILING_DATA" not in raw


@pytest.mark.parametrize("raw", [b"", b"x" * 120, picture((800, 160)), picture(fmt="PNG"), picture((96, 96))])
def test_unsupported_screens(raw: bytes) -> None:
    with pytest.raises(NoAction):
        sanitize(raw)


class Worker:
    path = Path("/example")
    ready = True

    def __init__(self, output: Any, cancel: asyncio.Event | None = None) -> None:
        self.operations: list[str] = []
        self.output = output
        self.cancel = cancel

    async def ask(self, op: str, **kwargs: Any) -> dict:
        self.operations.append(op)
        if self.cancel:
            self.cancel.set()
        return {"point": self.output, "ms": 12, "engine": "test"}


async def never_confirm(_: dict) -> bool:
    raise AssertionError("must not request a click")


def test_photo_no_dispatch() -> None:
    async def run() -> None:
        view = Photo(asyncio.Event())
        model = Worker([213, 77])
        session = Assistant(view, model, False)
        await view.replace(picture())
        result = await session.run("打开计算器然后算 1 加 2", never_confirm, lambda _: None)
        assert result["state"] == "只读建议" and result["xy"] == [213, 77] and not result["steps"]
        assert not hasattr(view, "activate") and model.operations == ["ground"]
        await view.home()
        assert not view.data and model.operations == ["ground", "forget"]
        failed = await session.run("继续", never_confirm, lambda _: None)
        assert failed["state"] == "已停止" and "xy" not in failed

    asyncio.run(run())


@pytest.mark.parametrize("point", [None, [0, 0], [0, 360], [-1, 7], [1, True], [640, 3], [1, 2, 3], [0.9, 4]])
def test_photo_rejects_invalid_coordinate(point: Any) -> None:
    async def run() -> None:
        photo = Photo(asyncio.Event())
        await photo.replace(picture())
        with pytest.raises(NoAction):
            await photo.suggest("back", Worker(point))

    asyncio.run(run())


def test_photo_cancel_after_inference() -> None:
    async def run() -> None:
        photo = Photo(asyncio.Event())
        await photo.replace(picture())
        with pytest.raises(NoAction):
            await photo.suggest("back", Worker([120, 90], photo.cancel))

    asyncio.run(run())
