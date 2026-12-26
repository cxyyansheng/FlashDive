"""Only a complete ordered sequence can supply trusted input evidence to the review prompt."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy import NoAction
from review_evidence import checked_history


def fixture_case() -> tuple[list, list, list]:
    plan = [SimpleNamespace(label=v, quoted=True) for v in ("A label", "B label")]
    steps = [
        dict(
            name=x.label, step=j, point=[1, j], actual=[1, j], trusted=True, manual=False, receipt=x.label, changed=True
        )
        for j, x in enumerate(plan, 1)
    ]
    return [{"role": "user", "content": [{"type": "text", "text": "check"}]}], plan, steps


def test_input_evidence_is_immutable_and_text_free() -> None:
    msgs, plan, steps = fixture_case()
    out = checked_history(msgs, plan, steps)
    assert out is not msgs and len(msgs[-1]["content"]) == 1
    new = out[-1]["content"][-1]["text"]
    assert "Observed events = 2" in new and "A label" not in new
    assert "task_completed" not in new


@pytest.mark.parametrize(
    "field,value",
    [
        ("trusted", False),
        ("manual", True),
        ("point", [1, False]),
        ("changed", False),
        ("step", 2),
        ("receipt", "B label"),
        ("name", "Wrong label"),
        ("actual", [5, 7]),
    ],
)
def test_tainted_evidence_never_enters_the_prompt(field: str, value: object) -> None:
    msgs, plan, steps = fixture_case()
    steps[0][field] = value
    with pytest.raises(NoAction):
        checked_history(msgs, plan, steps)


def test_ignore_unquoted_and_block_incomplete() -> None:
    msgs, plan, steps = fixture_case()
    with pytest.raises(NoAction):
        checked_history(msgs, plan, steps[:1])
    plan[0].quoted = False
    assert checked_history(msgs, plan, steps) is msgs
