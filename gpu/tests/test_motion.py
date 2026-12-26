"""Check registration on synthetic images. This test suite never opens a display."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from PIL import Image, ImageDraw

from policy import NoAction, motion_request, parse, workspace_command
from workspace import Workspace

if TYPE_CHECKING:
    from registration import Registration


@pytest.mark.parametrize(
    ("text", "color", "index", "number"),
    [
        ("点击移动的绿色方块5次", "green", 2, 5),
        ("看到运动中的红色方块就点击，连续八次", "red", 1, 8),
        ("点击蓝色方块二十次", "blue", 0, 20),
        ("Click the moving purple square 2 times", "purple", 3, 2),
        ("单击紫色方块", "purple", 3, 5),
    ],
)
def test_motion_language(text: str, color: str, index: int, number: int) -> None:
    goal, label, _, count = motion_request(text)
    assert (goal, label, count) == (f"Click the {color} square.", index, number)


@pytest.mark.parametrize(
    "text",
    [
        "点击黄色方块",
        "不要点蓝色方块",
        "点击红色方块0次",
        "点击紫色方块21次",
        "点绿色方块然后点紫色方块",
        "click a moving kitten",
        "点击红色方块然后提交",
        "click red square 100 times",
    ],
)
def test_motion_refusal(text: str) -> None:
    with pytest.raises(NoAction):
        motion_request(text)


def test_disabled_workspace_blocks_language_and_menu() -> None:
    assert workspace_command(parse("打开移动目标")[0]) == "motion"
    desk = Workspace(None, "zh_CN", asyncio.Event(), with_model=False)
    for key in ("practice", "motion", "photo"):
        assert key not in desk.options
        with pytest.raises(NoAction):
            asyncio.run(desk.switch(key))
    with pytest.raises(NoAction):
        asyncio.run(desk.select("打开移动目标然后点击移动的红色方块3次"))
    assert desk.current == "reader"


def register() -> Registration:
    from registration import LIB, Registration

    if not LIB.exists():
        pytest.skip("Build patch_match.so to test native registration")
    return Registration()


def example(points: list[tuple[int, int]], size: int) -> bytes:
    canvas = Image.new("RGB", (size, size), "#eee8df")
    draw = ImageDraw.Draw(canvas)
    for x, y in points:
        draw.rectangle((x - 18, y - 14, x + 16, y + 13), fill="#353d45")
        draw.ellipse((x - 9, y - 8, x + 6, y + 10), fill="#fcdc75")
    return canvas.tobytes("raw", "BGRX")


@pytest.mark.parametrize(("x", "y", "dx", "dy"), [(480, 520, 59, -17), (26, 55, 6, 11), (910, 954, -21, -38)])
def test_registration(x: int, y: int, dx: int, dy: int) -> None:
    u, v = (min(744, max(0, n - 128)) for n in (x, y))
    p, confidence, gap = register().locate(example([(x, y)], 1000), example([(x - u + dx, y - v + dy)], 256), [x, y])
    assert p == [x + dx, y + dy]
    assert confidence == 1 and gap >= 0.11


def test_ambiguous_registration() -> None:
    tracker = register()
    one = example([(512, 512)], 1000)
    both = example([(68, 128), (188, 128)], 256)
    with pytest.raises(NoAction):
        tracker.locate(one, both, [512, 512])
    with pytest.raises(NoAction):
        tracker.locate(example([], 1000), both, [512, 512])
    with pytest.raises(NoAction):
        tracker.locate(one, b"", [512, 512])
    with pytest.raises(NoAction):
        tracker.locate(one, both, [0, 512])
