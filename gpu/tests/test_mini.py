"""The slow model cannot grant permission for a follow-up action."""

from __future__ import annotations

import asyncio
import json

import pytest
from test_checked import controller, refuse

from mini_live import decision
from review_plan import refused_prefix


@pytest.mark.parametrize(
    ("completed", "continuation", "plan", "ok"),
    [
        (True, False, "", True),
        (True, True, "", False),
        (False, False, "", False),
        (True, False, "retry", False),
        (1, False, "", False),
        (True, 0, "", False),
    ],
)
def test_completion_must_be_explicit(completed: object, continuation: object, plan: str, ok: bool) -> None:
    conclusion = dict(task_completed=completed, should_continue=continuation, next_action_plan=plan)
    assert decision(json.dumps(conclusion)) is ok
    assert not decision(json.dumps({**conclusion, "click": True}))


@pytest.mark.parametrize("content", ["", "yes", "{}", "true", "[]", "done", "null", "42"])
def test_unstructured_completion_does_not_count(content: str) -> None:
    assert not decision(content)


def test_conflicting_completion_is_refused() -> None:
    message = '{"task_completed":false,"task_completed":true,"should_continue":false,"next_action_plan":""}'
    assert not decision(message)
    assert refused_prefix(message)


@pytest.mark.parametrize(
    "text",
    ['{ "task_completed": false,', '\n{\n  "should_continue": true}', '{"task_completed" : false  ,\n  "other": '],
)
def test_negative_prefix(text: str) -> None:
    assert refused_prefix(text)


@pytest.mark.parametrize(
    "text",
    [
        '{"task_completed": false',
        '{"task_completed": false_',
        '{"should_continue":false,',
        'prefix {"task_completed": false,',
        '{"task_completed":"false",',
        '{"task_completed":true,"should_continue":false,"next_action_plan":""}',
    ],
)
def test_dont_extrapolate_from_unconfirmed_prefix(text: str) -> None:
    assert not refused_prefix(text)


@pytest.mark.parametrize(
    "text",
    ["点帮助", "我想查看帮助", "点「帮助」然后向下滚动", "然后".join(["点「帮助」"] * 6)],
)
def test_mini_rejects_nonliteral_or_too_long_before_model(text: str) -> None:
    a = controller()
    a.mini_live = True
    result = asyncio.run(a.run(text, refuse, lambda _: None))
    assert result["state"] == "已停止" and not a.surface.points and not a.model.questions
