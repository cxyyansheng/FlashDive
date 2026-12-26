"""Pair the actual pinned MiniSkydive loop on a generated, network-isolated Chromium surface."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from . import runtime
from .models import Reader, positions

ARMS = {"original": (True, False), "ready": (False, False), "reuse": (True, True), "flash": (False, True)}
TITLES = {"original": "MiniSkydive", "ready": "Ready check", "reuse": "Exact reuse", "flash": "FlashDive"}
BOARD = Path(__file__).with_name("board.html")
FLAGS = [
    "--disable-gpu",
    "--disable-gpu-compositing",
    "--disable-webgl",
    "--disable-background-networking",
    "--disable-component-update",
    "--no-first-run",
    "--disable-sync",
    "--disable-extensions",
]


def browser_path(requested: str | None) -> str | None:
    if requested:
        binary = Path(requested).resolve()
        if not binary.is_file():
            raise ValueError("Browser executable not found")
        return str(binary)
    if sys.platform == "win32":
        for folder in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
            if folder not in os.environ:
                continue
            for relative in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
                binary = Path(os.environ[folder]) / relative
                if binary.is_file():
                    return str(binary)
    return shutil.which("chromium") or shutil.which("google-chrome")


@asynccontextmanager
async def surface(executable: str | None) -> AsyncIterator[Any]:
    from playwright.async_api import async_playwright

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(executable_path=browser_path(executable), headless=True, args=FLAGS)
        try:
            page = await browser.new_page(
                viewport={"width": 640, "height": 800},
                device_scale_factor=1,
                offline=True,
                accept_downloads=False,
                service_workers="block",
            )
            page.set_default_timeout(6000)
            await page.route("**/*", lambda route: route.abort())
            await page.set_content(BOARD.read_text(encoding="utf8"))
            if page.url != "about:blank":
                raise ValueError("Unexpected test page")
            yield page
        finally:
            await browser.close()


def task(seed: int, shuffle: bool) -> dict:
    rng = random.Random(seed)
    goal = rng.sample(range(1, 7), 3)
    boards = []
    for _ in range(1 + int(shuffle)):
        digits = rng.sample(range(1, 7), 6)
        if boards and digits == [x[0] for x in boards[0]]:
            digits = digits[1:] + digits[:1]
        boards.append([[d, rng.randint(-3, 3), rng.randint(-3, 3), rng.randint(80, 91)] for d in digits])
    return {"goal": goal, "boards": boards}


class Trial:
    """Same OCR, input whitelist, screenshot provider and terminal review in all arms."""

    def __init__(self, page: Any, goal: list[int], reader: Reader) -> None:
        self.page = page
        self.goal = goal
        self.reader = reader
        self.raw = b""
        self.ts = 0.0
        self.version = -1
        self.armed: tuple[int, int, int] | None = None
        self.events: list[dict] = []
        self.frames: list[dict] = []
        self.review: list[int] = []
        self.failure = ""
        self.ended = False
        self.checkpoint_accepted = False
        self.last_usage: dict = {}
        self.last_ttft_ms: float | None = None

    def refuse(self, reason: str) -> None:
        self.failure = self.failure or reason
        raise ValueError(self.failure)

    def static(self, seq: int) -> Any:
        from skydive_agent.types import ScreenFrame

        return ScreenFrame(jpeg_bytes=self.raw, width=640, height=800, seq=seq, ts=self.ts)

    async def fresh(self, seq: int) -> Any:
        if self.failure or self.armed is not None or len(self.events) != len(self.frames):
            self.refuse("frame_order")
        self.version = await self.page.evaluate("version()")
        self.raw = await self.page.screenshot(type="jpeg", quality=92)
        self.ts = time.time()
        self.frames.append({"sha256": hashlib.sha256(self.raw).hexdigest(), "version": self.version})
        return self.static(seq)

    async def stream_fast_action(self, messages: list[dict]) -> AsyncIterator[str]:
        if self.failure or self.ended or not messages or self.armed is not None:
            self.refuse("unexpected_request")
        i = len(self.events)
        if len(self.frames) != i + 1:
            self.refuse("stale_frame")
        if i == len(self.goal):
            self.ended = True
            yield 'done "Inputs sent. Verify the receipt row."'
            return
        labels = await asyncio.to_thread(self.reader.recognize, self.raw)
        self.last_ttft_ms = self.reader.calls[-1]["ms"]
        if labels.count(self.goal[i]) != 1:
            self.refuse("missing_or_ambiguous")
        slot = labels.index(self.goal[i])
        x, y = positions()[slot]
        self.armed = (slot, x + 64, y + 64)
        yield f"click {x + 64} {y + 64}"

    async def execute(self, cmd: Any, frame: Any) -> Any:
        from skydive_agent.types import ActionResult

        if cmd.verb in ("done", "say") and self.ended and not self.failure:
            return ActionResult(command=cmd, simulated=True)
        if self.failure or cmd.verb != "click" or self.armed is None:
            self.refuse("unexpected_action")
        slot, x, y = self.armed
        self.armed = None
        if (cmd.args.get("x"), cmd.args.get("y")) != (x, y) or not frame or frame.jpeg_bytes != self.raw:
            self.refuse("coordinate_or_frame_mismatch")
        if self.page.url != "about:blank" or not await self.page.evaluate(
            "a=>guard(a)", [slot, self.version, len(self.events)]
        ):
            self.refuse("stale_input")
        start = time.perf_counter()
        await self.page.mouse.click(x, y)
        event = await self.page.evaluate("ack()")
        if not event or not event["trusted"] or (event["x"], event["y"], event["slot"]) != (x, y, slot):
            self.refuse("bad_receipt")
        self.events.append(event)
        if not event["ok"]:
            self.refuse("wrong_click")
        return ActionResult(command=cmd, elapsed_ms=(time.perf_counter() - start) * 1000)

    async def reflect_low_thinking(self, messages: list[dict]) -> Any:
        from skydive_agent.llm.client import LLMCallResult

        # The upstream cycle detector may request review when two correct
        # actions occupy the same slot across a layout revision. Confirm
        # both independent receipts before authorizing the remaining step.
        if (
            messages
            and not self.ended
            and not self.failure
            and not self.checkpoint_accepted
            and len(self.events) == 2
            and len(self.frames) == 3
            and self.armed is None
            and self.events[0]["slot"] == self.events[1]["slot"]
            and all(e["ok"] and e["trusted"] for e in self.events)
            and self.frames[0]["version"] != self.frames[1]["version"] == self.frames[2]["version"]
            and len(self.reader.calls) == 2
            and not self.reader.calls[1]["hit"]
            and self.reader.calls[0]["input_sha256"] != self.reader.calls[1]["input_sha256"]
        ):
            self.checkpoint_accepted = True
            content = json.dumps(
                {
                    "task_completed": False,
                    "should_continue": True,
                    "next_action_plan": "Two acknowledged inputs. Continue from the latest frame.",
                }
            )
            return LLMCallResult(content=content, elapsed_ms=0, ttft_ms=0, usage={})
        if (
            not messages
            or not self.ended
            or self.failure
            or len(self.events) != 3
            or len(self.frames) != 4
            or self.review
        ):
            self.refuse("missing_evidence")
        self.review = await asyncio.to_thread(self.reader.recognize, self.raw, True)
        if self.review != self.goal:
            self.refuse("review_mismatch")
        content = json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""})
        ms = self.reader.calls[-1]["ms"]
        return LLMCallResult(content=content, elapsed_ms=ms, ttft_ms=ms, usage={})

    async def aclose(self) -> None:
        self.armed = None


async def run_one(
    page: Any, model: Any, seed: int, shuffle: bool, arm: str, recorder: Any = None, timeout: int = 180
) -> dict:
    case = task(seed, shuffle)
    goal = case["goal"]
    settle, reuse = ARMS[arm]
    trial = Trial(page, goal, Reader(model, reuse))
    spec = dict(
        case,
        arm=TITLES[arm],
        model=model.title,
        profile=("Shift after 1" if shuffle else "Fixed layout") + "   /   " + str(seed),
    )
    await page.evaluate("s=>prepare(s)", spec)
    await page.evaluate("document.fonts.ready.then(()=>true)")
    await page.evaluate("ack()")
    with tempfile.TemporaryDirectory(prefix="fd-") as folder:
        loop = runtime.build(folder, trial, settle)
        status = ""
        try:
            if recorder:
                await recorder.start(page)
            epoch = await page.evaluate("begin()")
            start = time.perf_counter()

            async def execute() -> str:
                await trial.fresh(0)
                answer = await loop.submit_text(
                    "Click " + " then ".join(map(str, goal)) + ". Verify and stop.", wait=True
                )
                return answer["status"]

            try:
                status = await asyncio.wait_for(execute(), timeout=timeout)
            except TimeoutError:
                trial.failure = "timeout"
            except Exception as err:
                if not trial.failure:
                    raise RuntimeError(f"Runtime failed on {arm}, seed {seed}: {type(err).__name__}") from err
            elapsed = round(1000 * (time.perf_counter() - start), 3)
            ok = status == "completed" and not trial.failure and trial.review == goal and len(trial.events) == 3
            observed = await page.evaluate("a=>finish(a)", [ok, elapsed])
            if observed != trial.events:
                ok = False
                trial.failure = "receipt_discrepancy"
            if recorder:
                await recorder.stop(page, epoch, elapsed)
        finally:
            await loop.aclose()
    if not ok and not trial.failure:
        trial.failure = "upstream_not_completed"
    return {
        "seed": seed,
        "shift": shuffle,
        "arm": arm,
        "goal": goal,
        "task_sha256": hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest(),
        "success": ok,
        "failure": trial.failure,
        "runtime": status,
        "elapsed_ms": elapsed,
        "events": observed,
        "intermediate_review": trial.checkpoint_accepted,
        "review": trial.review,
        "frames": trial.frames,
        "calls": trial.reader.calls,
    }
