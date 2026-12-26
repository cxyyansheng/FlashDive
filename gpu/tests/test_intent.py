"""A no-match output must never resolve to Python's final list element."""

from __future__ import annotations

import asyncio

import pytest
from test_checked import controller
from test_focus import Screen

from focus import focus
from intent_choice import NO_MATCH, choose


@pytest.mark.parametrize("count", [1, 9, 60, 61, 62, 320])
@pytest.mark.parametrize("accept", [True, False])
def test_choice_reserves_fallback(count: int, accept: bool) -> None:
    items = [dict(name=str(n), role="menu") for n in range(count)]

    def classify(goal: str, labels: list[dict], site: str) -> list[float]:
        assert site == "test" and goal == "last"
        assert labels[-1] == NO_MATCH and len(labels) <= 62
        k = labels.index(items[-1]) if accept and items[-1] in labels else len(labels) - 1
        return [float(i == k) for i in range(len(labels))]

    answer = choose(dict(items=items, site="test", goal="last"), classify, 62)
    assert answer["index"] == (count - 1 if accept else None)
    assert all(0 <= k < count for k in answer["suggestions"])


@pytest.mark.parametrize("visual", [True, False])
def test_decline_stops_execution(visual: bool) -> None:
    agent = controller()
    agent.surface.label = "菜单"
    agent.use_vision = agent.checked_vision = visual

    async def unexpected(_: dict) -> bool:
        raise AssertionError("must not show an unrelated suggestion")

    async def decline(op: str, **data: object) -> dict:
        if visual:
            assert op == "ground" and "[0,0]" in data["goal"]
            return dict(point=[0, 0], ms=5)
        return dict(index=None, score=0.99, ms=5, suggestions=[])

    agent.model.ask = decline
    result = asyncio.run(agent.run("看看当天的天气然后点「帮助」", unexpected, lambda _: None))
    assert result["state"] == "已停止" and not result["steps"] and not agent.surface.points


@pytest.mark.parametrize("step", [1, 2])
def test_empty_result_is_not_translated_as_a_crop_corner(step: int) -> None:
    points = iter([[0, 0]] if step == 1 else [[1550, 950], [0, 0]])
    out = focus(Screen(), "label", "quick", lambda *_: dict(point=next(points)))
    assert out["point"] == [0, 0] and out["passes"] == step
