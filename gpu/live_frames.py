"""Retain one current frame from an authorized isolated surface for the duration of a command."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

import vision_gate
from policy import NoAction, Step


class LiveFrames:
    def __init__(self, agent: Any, period: float = 0.065) -> None:
        self.agent = agent
        self.period = period
        self.at_commit = os.getenv("SKY_COMMIT_RECHECK") == "1"
        self.surface = agent.surface
        self.source = getattr(self.surface, "target", self.surface)
        self.latest: bytes | None = None
        self.at = 0.0
        self.frames = self.updates = self.redo = self.invalid = 0
        self.reader: asyncio.Task | None = None
        self.done = asyncio.Event()

    def start(self) -> None:
        if self.reader is None:
            self.reader = asyncio.create_task(self.read())

    def current(self) -> bool:
        return (
            not self.agent.cancel.is_set()
            and not self.done.is_set()
            and self.source is getattr(self.surface, "target", self.surface)
        )

    async def read(self) -> None:
        while self.current():
            try:
                await asyncio.wait_for(self.done.wait(), self.period)
                break
            except TimeoutError:
                pass
            if not self.current():
                break
            begin = time.perf_counter()
            try:
                raw = await self.surface.image()
            except Exception:
                self.invalid += 1
                self.latest = None
                continue
            if not self.current():
                break
            self.frames += 1
            self.at = begin
            if raw != self.latest:
                self.updates += 1
                self.latest = raw
                if self.agent.preview_frame:
                    self.agent.preview_frame(raw)

    async def close(self) -> None:
        self.done.set()
        if self.reader is not None:
            await asyncio.gather(self.reader, return_exceptions=True)
        self.latest = None

    async def update(self, step: Step, raw: bytes, before: dict, response: dict, started: float) -> tuple:
        self.agent.check()
        if not self.current():
            raise NoAction("The active window changed")
        changed = self.at >= started and self.latest is not None and self.latest != raw
        if not changed and not self.at_commit:
            return before, response
        state = await self.surface.snapshot()
        self.agent.check()
        if state.get("url") != before.get("url"):
            raise NoAction("The active page changed")
        items = state["items"]
        if sum(item["name"] == step.label for item in items) != 1:
            raise NoAction("No unique current control")
        try:
            old = vision_gate.resolve(step, items, response.get("point"))
            if vision_gate.agrees(self.surface, step, items, old):
                return state, response
        except NoAction:
            pass
        fresh = self.latest
        if self.at_commit or fresh is None or time.perf_counter() - self.at > 0.095:
            fresh = await self.surface.image()
        self.agent.check()
        if self.at_commit and fresh == raw:
            return state, response
        self.redo += 1
        reply = await self.agent.infer(step, fresh)
        state = await self.surface.snapshot()
        self.agent.check()
        if not self.current() or state.get("url") != before.get("url"):
            raise NoAction("The active page changed")
        if self.agent.preview_frame:
            self.agent.preview_frame(fresh)
        return state, reply
