"""The offline device check keeps skipped actions and unverified clicks out of success counts."""

from __future__ import annotations

import math
import sys

import pytest

import start
from device_check import measure, summarize


def test_device_quantiles_count_missing() -> None:
    m = measure([201, 200, 150, 350], 5)
    assert m["hits"] == 4 and m["correct_within_200_ms"] == 2 and m["correct_within_350_ms"] == 4
    assert m["correct_p50_ms"] == 200 and m["correct_p95_ms"] == 350
    assert m["all_p50_ms"] == 201 and m["all_p95_ms"] is None
    assert measure([], 1)["correct_p50_ms"] is None


@pytest.mark.parametrize("values", [[-1.0], [math.inf], [math.nan], [0.1, 0.2]])
def test_device_times_must_be_valid(values: list[float]) -> None:
    with pytest.raises(ValueError):
        measure(values, 1)


def test_summary_checks_position_name_and_review() -> None:
    row = dict(
        trusted=True, changed=True, manual=False, receipt="甲", point=[2, 3], actual=[2, 3], route="视觉", click_ms=9
    )
    result = dict(state="已完成", steps=[row], runtime="MiniSkydive", review={"ended": True})
    assert summarize(result, ("甲",), "visual")["completed"]
    assert not summarize(result, ("甲",), "controls")["completed"]
    assert not summarize(result, ("乙",), "visual")["completed"]
    result["review"] = {"ended": False}
    check = summarize(result, ("甲",), "visual")
    assert not check["completed"] and check["hits"] == 1
    row["actual"] = [3, 4]
    assert not summarize(result, ("甲",), "visual")["hits"]


@pytest.mark.parametrize(
    "args",
    [["--url", "https://example.org"], ["--app", "mousepad"], ["--no-model"], ["--once", "test"], ["--cli"]],
)
def test_device_check_forbids_external_targets(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["start.py", "--verify-device", *args])
    with pytest.raises(SystemExit):
        start.options()
