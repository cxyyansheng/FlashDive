"""A late command, late completion or lost panel must not defeat Stop."""

from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import AsyncMock

import pytest
from starlette.requests import Request
from test_updates import console

from control import Control


def request(control: Control, action: str, **payload: object) -> Request:
    body = json.dumps(payload).encode()

    async def receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path_params": {"op": action},
        "headers": [
            (b"host", control.host.encode()),
            (b"x-session", control.secret.encode()),
            (b"content-type", b"application/json"),
        ],
    }
    return Request(scope, receive)


@pytest.mark.asyncio
async def test_stop_invalidates_already_sent_commands() -> None:
    c = console()
    c.agent.surface.stop = AsyncMock()
    c.agent.run = AsyncMock()
    delayed = request(c, "run", text="点击“帮助”", revision=c.revision)
    assert (await c.api(request(c, "stop"))).status_code == 200
    assert (await c.api(delayed)).status_code == 409
    assert c.agent.cancel.is_set() and not c.busy
    c.agent.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_lost_panel_cannot_confirm_or_report_completion() -> None:
    c = console()
    c.agent.surface.stop = AsyncMock()
    c.refresh = AsyncMock()
    started = asyncio.Event()

    async def running(*args: object) -> dict:
        started.set()
        await c.agent.cancel.wait()
        return {"state": "已完成", "steps": []}

    c.agent.run = running
    assert (await c.api(request(c, "run", revision=c.revision, text="演示"))).status_code == 200
    await asyncio.wait_for(started.wait(), 0.5)
    assert c.heartbeat > time.monotonic()
    await c.check_connection(c.heartbeat - 0.05)
    assert not c.agent.cancel.is_set()
    c.heartbeat = 1.0
    await c.api(request(c, "state"))
    assert c.heartbeat > time.monotonic()
    await c.check_connection(c.heartbeat + 1)
    assert c.agent.cancel.is_set()
    assert c.task is not None
    await asyncio.wait_for(c.task, 0.5)
    assert not c.busy and not c.heartbeat and c.latest["state"] == "已停止"
    assert "面板" in c.latest["message"]
    assert (await c.api(request(c, "confirm", id="prior", allow=True))).status_code == 409


@pytest.mark.asyncio
async def test_waiting_for_stop_does_not_allow_a_new_action() -> None:
    c = console()
    release = asyncio.Event()
    c.agent.surface.stop = release.wait
    stopping = asyncio.create_task(c.stop())
    await asyncio.sleep(0)
    assert c.busy
    delayed = request(c, "run", revision=c.revision, text="这时仍不可执行")
    assert (await c.api(delayed)).status_code == 409
    release.set()
    await asyncio.wait_for(stopping, 0.5)
    assert not c.busy


@pytest.mark.asyncio
async def test_cancel_while_producing_the_confirmation_frame() -> None:
    c = console()
    c.agent.surface.stop = AsyncMock()
    c.refresh = c.stop
    assert not await asyncio.wait_for(c.confirm({}), 0.5)
    assert not c.pending and not c.waiter
