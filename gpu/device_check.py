"""One offline device acceptance run. No server, user windows, profile files, or external services."""

from __future__ import annotations

import math
import time
from typing import Any

from assistant_engine import Assistant

PLAN = ("阅读设置", "大号字体", "夜间模式")
MENU = ("操作示例", "键盘快捷键", "常见问题")
TRIALS = 20


def measure(values: list[float], expected: int) -> dict:
    """An unanswered action stays in the denominator. JSON null represents an unreachable percentile."""
    if expected < 1 or len(values) > expected or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("点击记录异常")
    data = sorted(values)

    def percentile(count: int, rate: float) -> float | None:
        n = math.ceil(count * rate)
        return round(data[n - 1], 2) if 0 < n <= len(data) else None

    return dict(
        planned=expected,
        hits=len(data),
        hit_rate=round(len(data) / expected, 4),
        correct_within_200_ms=sum(x <= 200 for x in data),
        correct_within_350_ms=sum(x <= 350 for x in data),
        correct_p50_ms=percentile(len(data), 0.50),
        correct_p95_ms=percentile(len(data), 0.95),
        all_p50_ms=percentile(expected, 0.50),
        all_p95_ms=percentile(expected, 0.95),
    )


def summarize(result: dict, names: tuple[str, ...], kind: str) -> dict:
    rows = result["steps"]
    checked = []
    for step, wanted in zip(rows, names, strict=False):
        if not (
            step.get("trusted")
            and step.get("changed")
            and step.get("receipt") == wanted
            and not step.get("manual", True)
        ):
            break
        if kind == "practice":
            if step.get("route") != "截图定位":
                break
        else:
            if not step.get("point") or step["point"] != step.get("actual"):
                break
            route = "控件原文" if kind == "controls" else "视觉"
            if not step.get("route", "").startswith(route):
                break
        checked.append(float(step["click_ms"]))
    summary = measure(checked, len(names))
    review = result.get("review") or {}
    completed = (
        result["state"] == "已完成"
        and len(checked) == len(rows) == len(names)
        and (kind == "practice" or (result.get("runtime") == "MiniSkydive" and review.get("ended") is True))
    )
    return dict(
        **summary,
        completed=completed,
        total_ms=result.get("total_ms"),
        review_ms=review.get("ms"),
        click_ms=checked,
        stop_reason="" if completed else result.get("message", "回执不符"),
    )


async def verify(agent: Assistant, stats: dict, started: float) -> dict:
    """The only active surfaces are an offline reader and an isolated practice window."""
    if not agent.checked_vision or not agent.mini_live or agent.surface.current != "reader":
        raise RuntimeError("设备验收需要独立阅读器、MiniSkydive 和模型")
    device = {key: stats.get(key) for key in ("gpu", "device_mib", "torch", "cuda", "precision", "compact")}
    device["model"] = agent.model.path.name
    device["ready_ms"] = round(1000 * (time.perf_counter() - started), 2)
    device["model_load_ms"] = agent.model.ready.get("load_ms")
    device["warmup_ms"] = stats["ms"]

    async def deny(_request: dict) -> bool:
        return False

    def ignore(_event: dict) -> None:
        pass

    def stop(event: dict) -> None:
        if event["state"] == "已核验":
            agent.cancel.set()

    report: dict[str, Any] = {"device": device}
    for kind, names in (("visual", PLAN), ("controls", MENU)):
        agent.control_first = kind == "controls"
        await agent.surface.home()
        await agent.model.ask("forget")
        command = "然后".join(f"点「{name}」" for name in names)
        result = await agent.run(command, deny, ignore)
        report[kind] = summarize(result, names, kind)

    await agent.surface.home()
    blocked = await agent.run("点「不存在的项」然后点「常见问题」", deny, ignore)
    report["missing_stopped"] = blocked["state"] == "已停止" and not blocked["steps"]
    stopped = await agent.run("点「阅读设置」然后点「大号字体」", deny, stop)
    report["stop_after_first"] = (
        stopped["state"] == "已停止" and len(stopped["steps"]) == 1 and stopped["steps"][0]["receipt"] == PLAN[0]
    )
    if report["missing_stopped"] and report["stop_after_first"]:
        agent.cancel.clear()
        agent.control_first = False
        await agent.surface.switch("practice")
        result = await agent.run(f"看到蓝色方块就点击，连续{TRIALS}次", deny, ignore)
        report["practice"] = summarize(result, ("蓝色方块",) * TRIALS, "practice")
    if hasattr(agent, "resumed"):
        report["early_accepted"] = agent.accepted
        report["early_resumed"] = agent.resumed
    peaks = await agent.model.ask("forget")
    device["peak_allocated_mib"] = peaks["memory_mib"]
    device["peak_reserved_mib"] = peaks["reserved_mib"]
    report["functional_ok"] = (
        report["missing_stopped"]
        and report["stop_after_first"]
        and all(report.get(key, {}).get("completed") for key in ("visual", "controls", "practice"))
    )
    report["scope"] = "短测，仅在内置隔离窗口操作。阅读器从本步采屏开始，练习从目标出现开始。空分位数表示命中不足。"
    return report
