"""Preparation can stage only a displayed controlled browser, never a coordinate or a user action."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from assistant_engine import Assistant
from control import Control
from model_client import LocalModel
from workspace import Workspace


def panel(monkeypatch: pytest.MonkeyPatch) -> Control:
    monkeypatch.setenv("SKY_PRIME_SCREEN", "1")
    model = LocalModel("python", Path("weights"))
    model.ready = {"loaded": True}
    model.ask = AsyncMock(return_value={"staged": True})
    desk = Workspace(None, "zh_CN", asyncio.Event())
    ctrl = Control(Assistant(desk, model, True), 18760)
    ctrl.image = b"image"
    ctrl.agent.checked_vision = True
    return ctrl


@pytest.mark.asyncio
async def test_prepare_only_sends_once_and_never_acts(monkeypatch: pytest.MonkeyPatch) -> None:
    ctrl = panel(monkeypatch)
    ctrl.prepare()
    ctrl.prepare()
    assert ctrl.preparing
    await ctrl.preparing
    ctrl.agent.model.ask.assert_awaited_once_with("prime_screen", image="aW1hZ2U=", edge=992)
    assert ctrl.events == [] and ctrl.revision == ctrl.version == 0 and ctrl.latest["state"] == "待命"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["controls", "confirm", "text", "closing", "cancelled", "no_model", "other", "off"])
async def test_ineligible_does_not_wake_the_model(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    ctrl = panel(monkeypatch)
    a = ctrl.agent
    if key == "controls":
        a.control_first = True
    if key == "confirm":
        a.checked_vision = False
    if key == "text":
        a.use_vision = False
    if key == "closing":
        ctrl.shutting_down = True
    if key == "cancelled":
        a.cancel.set()
    if key == "no_model":
        a.model.ready = {}
    if key == "other":
        a.surface.target = Mock(spec=["point_clicks", "verified_points"], point_clicks=True, verified_points=True)
    if key == "off":
        monkeypatch.setenv("SKY_PRIME_SCREEN", "0")
    ctrl.prepare()
    assert ctrl.preparing is None
    a.model.ask.assert_not_awaited()


@pytest.mark.asyncio
async def test_stale_or_failed_prefill_never_changes_task_state(monkeypatch: pytest.MonkeyPatch) -> None:
    ctrl = panel(monkeypatch)
    ctrl.prepare()
    ctrl.preview(b"different")
    await ctrl.preparing
    ctrl.agent.model.ask.assert_not_awaited()
    ctrl.agent.model.ask.side_effect = RuntimeError
    ctrl.prepare()
    await ctrl.preparing
    ctrl.agent.model.ask.assert_awaited_once()
    assert ctrl.latest["state"] == "待命" and ctrl.events == [] and ctrl.image == b"different"
