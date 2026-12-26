"""A second visual suggestion is never an automatic retry of an action."""

from __future__ import annotations

import asyncio

import pytest
from test_checked import controller, refuse


@pytest.mark.parametrize("issue", ["none", "both_wrong", "changed", "stopped", "manual", "missing"])
@pytest.mark.parametrize("edge", [800, 992])
def test_second_opinion(edge: int, issue: str) -> None:
    agent = controller()
    agent.surface.vision_edge = edge
    seen = []
    capture_count = 0
    snapshot = agent.surface.snapshot

    async def capture() -> bytes:
        nonlocal capture_count
        capture_count += 1
        return bytes([capture_count])

    async def read() -> dict:
        view = await snapshot()
        if issue == "changed" and len(seen) > 1:
            view["stamp"] += 1
        return view

    async def ask(op: str, **kwargs: object) -> dict:
        assert op == "ground" and set(kwargs) == {"edge", "image", "goal", "live"}
        seen.append(kwargs)
        if issue == "stopped" and len(seen) == 2:
            agent.cancel.set()
        xy = [40, 55] if issue == "both_wrong" or len(seen) == 1 else [19, 17]
        return dict(point=xy, ms=80)

    agent.surface.image = capture
    agent.surface.snapshot = read
    agent.model.ask = ask
    agent.checked_vision = issue != "manual"
    task = "点「缺失」" if issue == "missing" else "点「帮助」"
    result = asyncio.run(agent.run(task, refuse, lambda _: None))
    if issue == "none":
        step = result["steps"][0]
        assert step["retried"] and step["infer_ms"] == 160
        assert agent.surface.points == [[19, 17]]
    else:
        assert result["state"] == "已停止" and not agent.surface.points
    if issue in ("manual", "missing"):
        assert len(seen) == 1
    else:
        assert len(seen) == capture_count == 2
        assert [r["edge"] for r in seen] == [edge, 992]
        assert seen[0]["image"] != seen[1]["image"]
        assert all("帮助" in r["goal"] and "File" not in r["goal"] for r in seen)
        assert (seen[0]["goal"] == seen[1]["goal"]) == (edge == 800)
