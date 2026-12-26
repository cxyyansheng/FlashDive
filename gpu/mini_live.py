"""Optional real MiniSkydive session, restricted to one literal plan in a disposable window."""

from __future__ import annotations

import asyncio
import copy
import io
import json
import os
import sys
import tempfile
import time
import tomllib
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from PIL import Image

from policy import NoAction, Step, navigation
from review_plan import unique_fields
from vision_gate import eligible

DEFAULT_VENDOR = Path(__file__).resolve().parents[1] / "src/flashdive/_upstream"
VENDOR = Path(os.environ.get("SKY_MINISKYDIVE") or DEFAULT_VENDOR).expanduser().resolve()
MAX_STEPS = 5


def check_install() -> None:
    src = VENDOR / "src"
    if not (src / "skydive_agent/agent/runtime.py").is_file() or not (VENDOR / "config.toml").is_file():
        raise NoAction(
            "找不到 MiniSkydive 源码。请设置 SKY_MINISKYDIVE，或使用 bash gpu/start.sh --workspace --preload"
        )
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from skydive_agent.agent.runtime import SkyDiveRuntime

    if not hasattr(SkyDiveRuntime, "submit_text"):
        raise NoAction("MiniSkydive 运行时不兼容")


def configuration(directory: str, count: int) -> Any:
    from skydive_agent import config

    cfg = config.AppConfig()
    settings = tomllib.loads((VENDOR / "config.toml").read_text(encoding="utf-8"))
    for name in ("agent", "context"):
        config._apply_section(getattr(cfg, name), settings[name])
    cfg.agent.device_target = "linux"
    cfg.agent.allow_slow_bash = False
    cfg.agent.auto_capture_screen = False
    cfg.agent.proactive_screen_watch = False
    cfg.agent.early_action_on_partial = False
    cfg.agent.coord_space = "pixel"
    cfg.agent.reflect_mode = "always"
    cfg.agent.post_action_settle_ms = 0
    cfg.agent.post_action_fresh_timeout_ms = 2400
    cfg.agent.max_steps_per_task = count + 2
    cfg.agent.fast_burst_max_steps = count + 1
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.context.prefill_on_rollover = False
    cfg.context.runs_dir = directory
    cfg.vad.backend = "energy"
    return cfg


def decision(content: str) -> bool:
    """Accept only an explicit JSON completion. Suggested tools and follow-up actions are never run."""
    try:
        obj = json.loads(content, object_pairs_hook=unique_fields)
    except (TypeError, ValueError):
        return False
    return (
        type(obj) is dict
        and set(obj) == {"task_completed", "should_continue", "next_action_plan"}
        and obj["task_completed"] is True
        and obj["should_continue"] is False
        and obj["next_action_plan"] in ("", None)
    )


class Session:
    def __init__(self, agent: Any, plan: list[Step], publish: Callable, steps: list[dict]) -> None:
        self.agent = agent
        self.publish = publish
        self.plan = plan
        self.steps = steps
        self.last_usage: dict = {}
        self.last_ttft_ms: float | None = None
        self.armed: tuple | None = None
        self.error = ""
        self.raw = b""
        self.captured = 0.0
        self.frame_index = -1
        self.started = time.perf_counter()
        self.pending: asyncio.Task | None = None
        self.finished = False
        self.review: dict = {}
        self.accepted = False
        self.background: asyncio.Task | None = None
        self.stages: list[dict] = []
        self.history: list[dict] = []

    def overlap(self) -> None:
        if self.background is None and self.history and not self.agent.cancel.is_set():
            self.background = asyncio.create_task(self.agent.model.ask("stage_history", messages=self.history))
            self.history = []

    async def collect(self) -> None:
        if self.background is not None:
            job, self.background = self.background, None
            self.stages.append(await job)

    def check(self) -> None:
        self.agent.check()
        if self.error:
            raise NoAction(self.error)

    def static(self, seq: int) -> Any:
        from skydive_agent.types import ScreenFrame

        with Image.open(io.BytesIO(self.raw), formats=("JPEG",)) as frame:
            width, height = frame.size
        return ScreenFrame(jpeg_bytes=self.raw, width=width, height=height, seq=seq, ts=self.captured)

    async def fresh(self, seq: int) -> Any:
        index = len(self.steps)
        try:
            self.check()
            if self.pending is not None or self.armed is not None or index != self.frame_index + 1:
                raise NoAction("截图时序不一致，已停止")
            if index < len(self.plan):
                self.publish(dict(state="观察", step=index + 1, count=len(self.plan), task=self.plan[index].text))
            self.started = time.perf_counter()
            self.raw = await self.agent.surface.image()
            self.captured = time.time()
            self.check()
            self.frame_index = index
            preview = getattr(self.agent, "preview_frame", None)
            if preview is not None:
                preview(self.raw)
            if index < len(self.plan):
                self.pending = asyncio.create_task(self.agent.observe(self.plan[index], raw=self.raw))
                if os.environ.get("SKY_EARLY_SEND") == "1" and not getattr(self.agent, "control_first", False):
                    # Give observe() and its inference child a turn before the runtime encodes the history.
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    self.check()
            return self.static(seq)
        except Exception as exc:
            self.error = str(exc) if isinstance(exc, NoAction) else "没有收到新的应用截图"
            raise NoAction(self.error) from exc

    async def stream_fast_action(self, messages: list[dict]) -> AsyncIterator[str]:
        from assistant_engine import elapsed

        self.check()
        i = len(self.steps)
        self.last_usage = {}
        await self.collect()
        self.check()
        if self.frame_index != i or self.finished or self.armed is not None:
            raise NoAction("MiniSkydive 请求了计划外的步骤，已停止")
        if i == len(self.plan):
            self.finished = True
            self.last_ttft_ms = 0
            yield f'done "已按顺序发出 {i} 次点击。"'
            return
        if self.pending is None:
            raise NoAction("此步骤缺少新截图，未点击")
        step = self.plan[i]
        before, response = await self.pending
        self.pending = None
        self.check()
        try:
            item, details = await self.agent.propose(step, before, response)
        except NoAction as exc:
            self.error = str(exc)
            raise
        self.check()
        if details["manual"] or item["name"] != step.label or not details.get("point"):
            raise NoAction("落点与用户指定的控件原文未通过检查")
        self.agent.surface.verify(item)
        point = details["point"]
        target = dict(
            step=i + 1,
            count=len(self.plan),
            task=step.text,
            name=item["name"],
            xy=point,
            locate_ms=elapsed(self.started),
            runtime="MiniSkydive",
            **details,
        )
        if getattr(self.agent, "stage_review", False) and item.get("href"):
            self.history = copy.deepcopy(messages)
        self.armed = before, item, target, tuple(point)
        self.last_ttft_ms = target["locate_ms"]
        yield f"click {point[0]} {point[1]}"

    async def execute(self, cmd: Any, frame: Any) -> Any:
        from skydive_agent.types import ActionResult

        self.check()
        if cmd.verb in ("done", "say") and self.finished and self.armed is None:
            return ActionResult(command=cmd, simulated=True)
        if cmd.verb != "click" or self.armed is None or self.finished:
            raise NoAction("不允许执行计划外命令")
        before, item, target, point = self.armed
        self.armed = None
        coords = cmd.args.get("x"), cmd.args.get("y")
        if coords != point or self.frame_index != len(self.steps) or any(type(v) not in (int, float) for v in coords):
            raise NoAction("原始坐标与准备执行的位置不一致")
        if frame is None or frame.jpeg_bytes != self.raw:
            raise NoAction("实际操作前截图发生变化，请重新观察")
        self.publish({**target, "state": "核验中"})
        self.check()
        self.agent.surface.verify(item)
        subscribe = getattr(self.agent.surface, "during_navigation", None) if self.history else None
        if subscribe:
            if os.environ.get("SKY_EARLY_HISTORY") == "1":
                self.overlap()
            subscribe(self.overlap)
        try:
            result = await self.agent.surface.activate({**item, "proposed": list(point)}, before, self.started)
        except NoAction as exc:
            self.error = str(exc)
            raise
        finally:
            if subscribe:
                subscribe(None)
            self.history = []
        if (
            result.get("actual", result.get("dispatched")) != list(point)
            or result.get("receipt") != item["name"]
            or not result.get("trusted")
            or not result.get("changed")
        ):
            raise NoAction("没有收到原落点的可信回执，已停止")
        self.steps.append({**target, **result, "state": "已核验"})
        self.publish(self.steps[-1])
        return ActionResult(command=cmd, elapsed_ms=result["verified_ms"])

    async def reflect_low_thinking(self, messages: list[dict]) -> Any:
        from skydive_agent.llm.client import LLMCallResult

        self.check()
        if self.review or not self.finished or len(self.steps) != len(self.plan) or self.frame_index != len(self.plan):
            raise NoAction("复核请求缺少可信回执，已停止")
        self.publish(dict(state="模型复核", message="正在用同一个模型检查动作记录和最终截图。"))
        ledger = os.environ.get("SKY_REVIEW_RECEIPTS") == "1"
        if ledger:
            from review_evidence import checked_history

            enriched = checked_history(messages, self.plan, self.steps)
            ledger = enriched is not messages
            messages = enriched
        result = await self.agent.model.ask("review", messages=messages)
        result["receipt_evidence"] = ledger
        self.check()
        content = result.pop("content")
        self.review = result
        if self.stages:
            self.review["stages"] = self.stages
        self.accepted = result["ended"] and decision(content)
        if not self.accepted:
            self.error = "点击有回执，但模型没有确认完成。请查看窗口，助手不会重试操作。"
            raise NoAction(self.error)
        usage = dict(
            prompt_tokens=result["prompt_tokens"],
            completion_tokens=result["output_tokens"],
            total_tokens=result["prompt_tokens"] + result["output_tokens"],
        )
        return LLMCallResult(content=content, elapsed_ms=result["ms"], ttft_ms=result["ttft_ms"], usage=usage)

    async def aclose(self) -> None:
        if self.pending is not None:
            await asyncio.gather(self.pending, return_exceptions=True)
            self.pending = None
        if self.background is not None:
            await asyncio.gather(self.collect(), return_exceptions=True)
        if self.stages and not self.review:
            await self.agent.model.ask("stage_history", clear=True)
        self.history = []
        self.raw = b""
        self.armed = None


async def run(agent: Any, plan: list[Step], publish: Callable, steps: list[dict], started: float) -> dict:
    from assistant_engine import elapsed

    if not (agent.use_vision and agent.checked_vision and eligible(agent.surface)):
        raise NoAction("MiniSkydive 仅在隔离窗口的原文核验模式运行")
    if not 1 <= len(plan) <= MAX_STEPS or not all(s.quoted and not navigation(s) for s in plan):
        raise NoAction("MiniSkydive 模式下请用引号给出 1 到 5 个控件原文，或取消自动核验后逐步确认")
    check_install()
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.audio.asr import MockASR

    session = Session(agent, plan, publish, steps)
    goal = "依次" + "，然后".join(f"点击「{step.label}」" for step in plan) + "。完成这些点击后停止。"
    with tempfile.TemporaryDirectory(prefix="mini-checked-") as home:
        runtime = SkyDiveRuntime(
            configuration(home, len(plan)),
            llm=session,
            executor=session,
            asr=MockASR(),
            frame_provider=session.static,
            fresh_frame_provider=session.fresh,
        )
        try:
            await session.fresh(0)
            result = await asyncio.wait_for(runtime.submit_text(goal, wait=True), timeout=105)
            session.check()
            if result["status"] != "completed" or not session.accepted or len(steps) != len(plan):
                raise NoAction("MiniSkydive 没有确认全部步骤，已停止")
        except NoAction:
            raise
        except Exception as exc:
            raise NoAction(session.error or f"MiniSkydive 流程中止（{type(exc).__name__}），请检查回执") from exc
        finally:
            try:
                await runtime.aclose()
            finally:
                await session.aclose()
    agent.check()
    title = f"当前为《{steps[-1]['after']}》。" if steps[-1].get("after") else ""
    message = f"MiniSkydive 已核验 {len(steps)} 步，模型复核用时 {round(session.review['ms'])} ms。{title}"
    return dict(
        state="已完成",
        steps=steps,
        message=message,
        review=session.review,
        total_ms=elapsed(started),
        runtime="MiniSkydive",
    )
