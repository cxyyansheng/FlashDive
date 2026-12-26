"""Only the current session receives progress, and a completed task always wakes waiting clients."""

from __future__ import annotations

import asyncio

import pytest

from assistant_engine import Assistant
from control import Control
from model_client import LocalModel
from workspace import Workspace


def console() -> Control:
    desk = Workspace(None, "zh_CN", asyncio.Event(), with_model=False)
    return Control(Assistant(desk, LocalModel("python", None), False), 18760)


@pytest.mark.asyncio
async def test_update_is_not_lost_when_subscription_is_late() -> None:
    control = console()
    before = control.version
    control.notify()
    await asyncio.wait_for(control.wait_for_update(before, 4), 0.3)
    assert control.public_state()["version"] > before


@pytest.mark.asyncio
async def test_progress_wakes_all_panels() -> None:
    control = console()
    version = control.version
    listeners = [asyncio.create_task(control.wait_for_update(version, 2)) for _ in range(2)]
    await asyncio.sleep(0)
    assert not any(job.done() for job in listeners)
    control.publish({"state": "观察", "step": 1})
    await asyncio.wait_for(asyncio.gather(*listeners), 0.5)
    assert control.public_state()["current"]["step"] == 1


@pytest.mark.asyncio
async def test_preview_never_replaces_a_stopped_session() -> None:
    control = console()
    control.preview(b"frame-one")
    version = control.version
    assert control.image == b"frame-one"
    control.agent.cancel.set()
    control.preview(b"late")
    assert control.version == version
    assert control.image == b"frame-one"


@pytest.mark.asyncio
async def test_task_completion_wakes_a_client_without_any_action() -> None:
    control = console()
    release = asyncio.Event()
    control.watch(asyncio.create_task(release.wait()))
    assert control.busy
    version = control.version
    release.set()
    await asyncio.wait_for(control.wait_for_update(version, 3), 0.35)
    assert not control.busy
    assert control.version > version


@pytest.mark.asyncio
async def test_idle_timeout_and_awaiting_shutdown() -> None:
    control = console()
    version = control.version
    await control.wait_for_update(version, 0.001)
    assert version == control.version
    control.shutting_down = True
    await asyncio.wait_for(control.wait_for_update(version, 5), 0.3)
