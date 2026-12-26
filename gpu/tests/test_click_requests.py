"""A browser dispatch may precede its cancellation even if the acknowledgement is not yet in the log."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from control import Control


def make_controller() -> tuple[Control, SimpleNamespace]:
    browser = SimpleNamespace(click_requests=3, stop=AsyncMock())
    agent = SimpleNamespace(cancel=asyncio.Event(), surface=browser)
    return Control(agent, 18760), browser


@pytest.mark.asyncio
async def test_acknowledge_already_issued_clicks() -> None:
    ctl, page = make_controller()
    ctl.click_start = ctl.click_state()
    page.click_requests += 2
    ctl.events = [{"step": 1}]
    await ctl.stop()
    assert ctl.agent.cancel.is_set() and len(ctl.events) == 1
    assert ctl.latest["issued"] == 2
    assert " 2 " in ctl.latest["message"]
    assert page.stop.await_count == 1


@pytest.mark.asyncio
async def test_cancel_without_new_dispatch() -> None:
    ctl, page = make_controller()
    ctl.click_start = ctl.click_state()
    await ctl.stop("test")
    assert ctl.latest["message"] == "test"
    assert not ctl.latest["issued"]
    assert page.stop.await_count == 1


def test_window_swap_and_completed_job() -> None:
    ctl, page = make_controller()
    ctl.agent.surface = SimpleNamespace(target=page)
    ctl.click_start = ctl.click_state()
    ctl.agent.surface.target = SimpleNamespace(click_requests=1)
    assert ctl.current_clicks() == 1
    ctl.click_start = None
    assert not ctl.current_clicks()
