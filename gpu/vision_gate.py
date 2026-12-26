"""Use only user-provided text for visual predictions. Check the exact named target before dispatch."""

from __future__ import annotations

from typing import Any

from focus import ABSENT, INSTRUCTION, PLAIN_SUFFIX
from policy import NoAction, Step, exact, normalized

SUFFIX = INSTRUCTION


def prompt(step: Step) -> str:
    if not step.quoted:
        return step.text + ABSENT + SUFFIX
    name = step.label
    cmd = f"点击「{name}」。" if any("\u4e00" <= c <= "\u9fff" for c in name) else f'Click "{name}".'
    return cmd + SUFFIX


def secondary_prompt(step: Step) -> str:
    return f'Click the center of the control labeled "{step.label}".' + PLAIN_SUFFIX


def retry_prompt(step: Step, edge: int) -> str:
    if edge < 992:
        return prompt(step)
    return f'Click the center of the control labeled "{step.label}".' + SUFFIX


def resolve(step: Step, items: list[dict], point: object) -> dict:
    index = exact(Step(step.label, step.label, True), items) if step.quoted else None
    if step.quoted and index is None:
        raise NoAction(f"未找到名为“{step.label}”的可见控件，请核对当前窗口的可见选项")
    if not step.quoted and point == [0, 0]:
        raise NoAction("视觉模型没有找到对应目标。请确认当前窗口或指定控件原文。")
    if not isinstance(point, list) or len(point) != 2 or any(type(q) is not int or q <= 0 for q in point):
        raise NoAction("视觉模型未给出有效坐标")
    x, y = point
    hits = [v for v in items if v["rect"][0] <= x < v["rect"][2] and v["rect"][1] <= y < v["rect"][3]]
    if len(hits) != 1:
        raise NoAction("视觉坐标没有落在唯一可核验控件内")
    if index is not None and hits[0] is not items[index]:
        raise NoAction("视觉定位与指定控件名称不一致，未发送点击")
    return hits[0]


def eligible(surface: Any) -> bool:
    return getattr(surface, "point_clicks", False) is True and getattr(surface, "verified_points", False) is True


def agrees(surface: Any, step: Step, items: list[dict], item: dict) -> bool:
    """Use literal equality for automatic dispatch. Even case variants require confirmation."""
    if not step.quoted or not eligible(surface) or item["name"] != step.label:
        return False
    if sum(normalized(v["name"]) == normalized(step.label) for v in items) != 1:
        return False
    surface.verify(item)
    return True
