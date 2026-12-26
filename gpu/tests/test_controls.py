"""Control centers, visual predictions and unverified actions must stay separate."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_checked import controller, refuse
from test_stop import request

from control import Control
from policy import NoAction, parse


@pytest.mark.asyncio
async def test_control_path_does_not_use_a_visual_coordinate() -> None:
    a = controller()
    a.mini_live = a.control_first = True
    step = parse("点「帮助」")[0]
    screen, proposal = await a.observe(step, b"view")
    assert proposal is None
    item, details = await a.propose(step, screen)
    assert details["point"] == item["xy"] == [36, 23]
    assert details["route"].startswith("控件原文") and details["infer_ms"] == 0
    assert not a.model.questions and not a.surface.points and not details["manual"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["overlap", "duplicate", "stale", "blocked", "case", "unchecked", "literal"])
async def test_no_substitution_or_unreviewed_click(bad: str) -> None:
    a = controller()
    a.mini_live = a.control_first = True
    step = parse({"case": "点「file」", "literal": "点帮助"}.get(bad, "点「帮助」"))[0]
    screen = await a.surface.snapshot()
    first, other = screen["items"]
    if bad == "overlap":
        other["rect"] = [10, 0, 90, 99]
    if bad == "duplicate":
        other["name"] = first["name"]
    if bad == "stale":
        first["xy"] = [65, 45]
    if bad == "blocked":
        a.surface.allow = False
    if bad == "unchecked":
        a.mini_live = False
    with pytest.raises(NoAction):
        await a.propose(step, screen)
    assert not a.surface.points and not a.model.questions


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [True, 1, 0, [], "true", None])
async def test_control_mode_requires_explicit_review_support(value: object) -> None:
    a = controller()
    a.model.path = Path("test")
    ctl = Control(a, 18760)
    data = dict(vision=True, verified=True, controls=value, revision=ctl.revision)
    assert (await ctl.api(request(ctl, "mode", **data))).status_code == 400
    assert not a.control_first
    a.mini_live = True
    result = await ctl.api(request(ctl, "mode", **data))
    assert result.status_code == (200 if value is True else 400)
    assert a.control_first == (value is True)
    change = request(ctl, "mode", vision=True, verified=True, revision=ctl.revision)
    assert (await ctl.api(change)).status_code == 200
    assert not a.control_first and a.checked_vision


@pytest.mark.asyncio
async def test_reject_unquoted_request_before_mini_starts() -> None:
    a = controller()
    a.control_first = a.mini_live = True
    state = await a.run("我想看帮助", refuse, lambda _: None)
    assert state["state"] == "已停止"
    assert not a.model.questions and not a.surface.points
