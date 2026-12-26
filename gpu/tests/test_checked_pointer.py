import asyncio
from types import SimpleNamespace

import pytest

from checked_pointer import CheckedPointer
from policy import NoAction, Step


def build(point: list[int] | None) -> tuple[CheckedPointer, list]:
    surface = SimpleNamespace(verified_points=True, point_clicks=True, cancel=asyncio.Event(), verify=lambda item: None)
    calls = []

    async def ask(op: str, **kwargs: object) -> dict:
        calls.append(kwargs)
        if kwargs.get("parallel") == "propose":
            return dict(point=point, ms=11, parallel=True)
        return dict(point=[20, 27], ms=43)

    a = CheckedPointer(surface, SimpleNamespace(ask=ask), True)
    a.mini_live = a.checked_vision = True
    return a, calls


step = Step("Garden", "Garden", True)
button = dict(name="Garden", role="button", rect=[14, 17, 45, 52], xy=[29, 34])
before = dict(items=[button, dict(name="Forest", role="button", rect=[60, 15, 95, 55], xy=[77, 35])])


@pytest.mark.asyncio
@pytest.mark.parametrize("point,expected", [([15, 18], 11), ([75, 35], 54), (None, 54), ([False, 1], 54)])
async def test_resumes_only_when_unverified(point: list[int] | None, expected: int) -> None:
    agent, calls = build(point)
    result = await agent.infer(step, b"example")
    item, info = await agent.propose(step, before, result)
    assert item == button
    assert info["infer_ms"] == expected and not info["manual"]
    assert info["point"] == (point if expected == 11 else [20, 27])
    assert len(calls) == (1 if expected == 11 else 2)
    if len(calls) == 2:
        assert calls[1] == dict(calls[0], parallel="resume")
    assert agent.accepted + agent.resumed == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["stop", "changed_goal", "lost_permission", "replay"])
async def test_invalidated_proposal(mode: str) -> None:
    agent, calls = build([15, 18])
    output = await agent.infer(step, b"example")
    request = step
    if mode == "stop":
        agent.cancel.set()
    elif mode == "lost_permission":
        agent.surface.verified_points = False
    elif mode == "changed_goal":
        request = Step("Forest", "Forest", True)
    else:
        await agent.propose(step, before, output)
    with pytest.raises(NoAction):
        await agent.propose(request, before, output)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_unquoted_step_stays_on_regular_path() -> None:
    agent, calls = build(None)
    await agent.infer(Step("Pick a garden", "garden", False), b"example")
    assert len(calls) == 1 and "parallel" not in calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit,expected,requests", [(1, [20, 27], 2), (3, [19, 21], 1)])
async def test_candidates_remain_opt_in(limit: int, expected: list[int], requests: int) -> None:
    agent, calls = build([75, 35])
    agent.candidate_limit = limit
    output = await agent.infer(step, b"example")
    output.update(local=[False, 1], other=[19, 21])
    item, info = await agent.propose(step, before, output)
    assert item is button and info["point"] == expected and len(calls) == requests


@pytest.mark.asyncio
async def test_link_proof_for_each_candidate_and_resume_only_once() -> None:
    agent, calls = build([18, 20])
    agent.candidate_limit = 3
    visited = []

    async def proof(item: dict, point: list[int]) -> bool:
        visited.append(point)
        return False

    agent.surface.identical_link = proof
    output = await agent.infer(step, b"example")
    output.update(local=[18, 20], other=[21, 22])
    await agent.propose(step, {"items": [dict(button, role="link")]}, output)
    assert visited == [[18, 20], [21, 22]] and len(calls) == 2
    assert agent.accepted == 0 and agent.resumed == 1


@pytest.mark.asyncio
async def test_stop_during_link_proof_suppresses_resume() -> None:
    agent, calls = build([18, 20])
    agent.candidate_limit = 3

    async def proof(item: dict, point: list[int]) -> bool:
        agent.cancel.set()
        return True

    agent.surface.identical_link = proof
    output = await agent.infer(step, b"example")
    output.update(local=[19, 20], other=[21, 22])
    with pytest.raises(NoAction):
        await agent.propose(step, {"items": [dict(button, role="link")]}, output)
    assert len(calls) == 1 and agent.resumed == agent.accepted == 0
