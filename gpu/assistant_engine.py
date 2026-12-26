"""One step at a time: observe, propose, validate the same target, execute, verify receipt."""

from __future__ import annotations

import asyncio
import base64
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any

import vision_gate
from arithmetic import calculation
from model_client import LocalModel
from policy import NoAction, Step, exact, navigation, note_text, parse, reference_query, safe_label, same_target

Confirm = Callable[[dict], Awaitable[bool]]
Publish = Callable[[dict], None]


def elapsed(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


class Assistant:
    def __init__(self, surface: Any, model: LocalModel, use_vision: bool, automatic: bool = False) -> None:
        self.surface = surface
        self.model = model
        self.cancel = surface.cancel
        self.use_vision = use_vision
        self.automatic = automatic
        self.mini_live = False
        self.stage_review = False
        self.preview_frame: Callable[[bytes], None] | None = None
        self.checked_vision = False
        self.control_first = False
        self.busy = False
        self.stream_enabled = os.environ.get("SKY_FOLLOW") == "1"
        self.frames = None
        self.stream_stats: dict = {}

    def check(self) -> None:
        if self.cancel.is_set():
            raise NoAction("已停止，不会发送剩余点击")

    async def infer(self, step: Step, image: bytes) -> dict:
        self.check()
        return await self.model.ask(
            "ground",
            image=base64.b64encode(image).decode(),
            goal=vision_gate.prompt(step),
            live=True,
            edge=getattr(self.surface, "vision_edge", 992),
        )

    async def observe(self, step: Step, raw: bytes | None = None) -> tuple[dict, dict | None]:
        if self.control_first:
            self.check()
            if getattr(self.surface, "opened", False):
                await self.surface.home()
            self.check()
            return await self.surface.snapshot(), None
        # Only a literal command in the opt-in mode can overlap inference with control discovery.
        if not (self.use_vision and self.checked_vision and step.quoted and vision_gate.eligible(self.surface)):
            return await self.surface.snapshot(), None
        if raw is None:
            raw = await self.surface.image()
        self.check()
        started = time.perf_counter()
        task = asyncio.create_task(self.infer(step, raw))
        try:
            if getattr(self.surface, "opened", False):
                await self.surface.home()
            self.check()
            before, result = await self.surface.snapshot(), await task
            if self.frames is not None:
                return await self.frames.update(step, raw, before, result, started)
            return before, result
        finally:
            # Finish draining the private response pipe even if the UI changed or a stop arrived.
            await asyncio.gather(task, return_exceptions=True)

    async def resolve(self, step: Step, items: list[dict], point: object) -> dict:
        try:
            return vision_gate.resolve(step, items, point)
        except NoAction:
            # An exact, unique literal and a trusted isolated browser are mandatory for a second geometry check.
            proof = getattr(self.surface, "identical_link", None)
            if (
                not self.checked_vision
                or not self.mini_live
                or not step.quoted
                or not proof
                or not getattr(self.surface, "online", False)
                or not vision_gate.eligible(self.surface)
                or not isinstance(point, list)
                or len(point) != 2
                or any(type(q) is not int or q <= 0 for q in point)
            ):
                raise
            index = exact(Step(step.label, step.label, True), items)
            if index is None:
                raise
            target = items[index]
            if target.get("role") != "link" or not vision_gate.agrees(self.surface, step, items, target):
                raise
            self.check()
            if await proof(target, point) is not True:
                raise
            self.check()
            return dict(target, fragment=True)

    async def reconsider(
        self, step: Step, before: dict, first: dict, *, last_attempt: bool = False
    ) -> tuple[dict, dict]:
        """Check a new visual proposal. A final alternative prompt must pass the same immutable target checks."""
        items = before["items"]
        index = exact(Step(step.label, step.label, True), items)
        if index is None or not vision_gate.agrees(self.surface, step, items, items[index]):
            raise NoAction("没有唯一且原文一致的控件，已停止")
        self.check()
        raw = await self.surface.image()
        self.check()
        enabled = os.environ.get("SKY_RETRY_PLAIN") == "1" and step.quoted
        defer = enabled and os.environ.get("SKY_LAST_RETRY") == "1"
        plain = enabled and (not defer or last_attempt)
        goal = (
            vision_gate.secondary_prompt(step)
            if plain
            else vision_gate.retry_prompt(step, getattr(self.surface, "vision_edge", 992))
        )
        second = await self.model.ask(
            "ground",
            image=base64.b64encode(raw).decode(),
            goal=goal,
            **({"plain_retry": True} if plain else {}),
            live=True,
            edge=992,
        )
        self.check()
        fresh = await self.surface.snapshot()
        if before["stamp"] != fresh["stamp"]:
            raise NoAction("复看时窗口内容已变化，已作废两次建议")
        try:
            item = await self.resolve(step, fresh["items"], second.get("point"))
        except NoAction:
            self.check()
            if not defer or last_attempt:
                raise
            current = exact(Step(step.label, step.label, True), fresh["items"])
            if current is None:
                raise
            match = fresh["items"][current]
            if not same_target(items[index], match, tolerance=0) or items[index]["rect"] != match["rect"]:
                raise
            combined = {
                "ms": first["ms"] + second["ms"],
                "compiled": bool(first.get("compiled") or second.get("compiled")),
            }
            return await self.reconsider(step, before, combined, last_attempt=True)
        expected = items[index]
        if not same_target(expected, item, tolerance=0) or expected["rect"] != item["rect"]:
            raise NoAction("复看时控件发生变化，已停止")
        second["ms"] = round(first["ms"] + second["ms"], 2)
        second["compiled"] = first.get("compiled") or second.get("compiled", False)
        return (dict(expected, fragment=True) if item.get("fragment") else expected), second

    async def propose(self, step: Step, before: dict, response: dict | None = None) -> tuple[dict, dict]:
        items = before["items"]
        if not items:
            raise NoAction("没有可验证的可见控件，未点击")
        if self.control_first:
            if not (self.use_vision and self.checked_vision and self.mini_live and step.quoted):
                raise NoAction("控件复核需要在 MiniSkydive 中用引号指定原文")
            index = exact(step, items)
            if index is None or not vision_gate.agrees(self.surface, step, items, items[index]):
                raise NoAction("当前不存在唯一且原文一致的可操作控件，未点击")
            item = items[index]
            point = item.get("xy")
            resolved = await self.resolve(step, items, point)
            if resolved is not item and not (resolved.get("fragment") and resolved == dict(item, fragment=True)):
                raise NoAction("控件位置重叠，未点击")
            return resolved, dict(
                route="控件原文 · 模型复核",
                point=list(point),
                infer_ms=0,
                manual=False,
                link_verified=bool(resolved.get("fragment")),
            )
        if self.use_vision:
            if response is None:
                response = await self.infer(step, await self.surface.image())
            retried = False
            try:
                item = await self.resolve(step, items, response.get("point"))
            except NoAction:
                if not (self.checked_vision and step.quoted and vision_gate.eligible(self.surface)):
                    raise
                index = exact(Step(step.label, step.label, True), items)
                if index is None or items[index]["name"] != step.label:
                    raise
                item, response = await self.reconsider(step, before, response)
                retried = True
            point = response["point"]
            allow = self.checked_vision and vision_gate.agrees(self.surface, step, items, item)
            route = "视觉与原文一致" if allow else "视觉建议"
            return item, dict(
                route=route,
                point=point,
                infer_ms=response["ms"],
                manual=not allow,
                retried=retried,
                prepared=not response.get("compiled", False),
                precision=response.get("precision", "BF16"),
                reused_screen=response.get("reused_screen", False),
                link_verified=bool(item.get("fragment")),
            )
        index = exact(step, items)
        if index is not None:
            return items[index], dict(route="原文匹配", manual=False)
        if step.quoted:
            raise NoAction(f"当前画面中没有找到“{step.label}”，未猜测其他位置")
        candidates = [v for v in items if safe_label(v["name"]) and not v.get("newTab")]
        if not candidates:
            raise NoAction("当前页面没有合适的浏览选项")
        prompt = [dict(name=v["name"], role=v["role"]) for v in candidates]
        response = await self.model.ask("choose", items=prompt, goal=step.text, site=self.surface.label)
        self.check()
        if response.get("index") is None:
            raise NoAction("未找到与描述相符的可见控件，请换一种说法或写出控件原文")
        item = candidates[response["index"]]
        details = {
            "route": "语义建议",
            "score": round(response["score"], 4),
            "infer_ms": response["ms"],
            "manual": True,
            "alternatives": [candidates[k]["name"] for k in response["suggestions"][1:]],
        }
        if self.automatic and response["score"] >= 0.9 and len(candidates) >= 3:
            check = await self.model.ask("choose", items=prompt[::-1], goal=step.text, site=self.surface.label)
            details["infer_ms"] += check["ms"]
            if check.get("index") is None:
                raise NoAction("第二次核对没有找到对应控件，已停止")
            if candidates[::-1][check["index"]] == item and check["score"] >= 0.9:
                details.update(route="语义双检", manual=False)
        return item, details

    async def suggest_reference(self, text: str, start: float) -> dict:
        """No arm, click, navigation, workspace switch or confirmation is constructed here."""
        surface = self.surface
        self.check()
        before = await surface.snapshot()
        self.check()
        options = [
            item
            for item in before["items"]
            if item["role"] == "link" and safe_label(item["name"]) and not item.get("newTab")
        ]
        if not options:
            raise NoAction("当前没有可供查阅的安全链接，未操作")
        answer = await self.model.ask(
            "choose", goal=text, site=surface.label, items=[dict(name=v["name"], role=v["role"]) for v in options]
        )
        self.check()
        selected = answer.get("index")
        if type(selected) is not int or not 0 <= selected < len(options):
            raise NoAction("没有找到对应的文档，未操作")
        item = options[selected]
        surface.verify(item)
        if (await surface.snapshot())["stamp"] != before["stamp"]:
            raise NoAction("页面已变化，请重新查询")
        self.check()
        return dict(
            state="只读建议",
            message=f"这条查询只提供文档建议。可查看「{item['name']}」，没有点击或提交任何内容。",
            name=item["name"],
            route="只读查询",
            steps=[],
            total_ms=elapsed(start),
        )

    async def run(
        self, text: str, confirm: Confirm, publish: Publish, redraw: Callable[[], Awaitable[None]] | None = None
    ) -> dict:
        if self.busy:
            raise NoAction("上一条指令尚未结束")
        self.busy = True
        self.cancel.clear()
        start = time.perf_counter()
        steps: list[dict] = []
        try:
            if getattr(self.surface, "readonly_image", False):
                self.check()
                return await self.surface.suggest(text, self.model)
            if (
                not self.use_vision
                and not self.automatic
                and getattr(self.model, "path", None)
                and getattr(self.surface, "online", False)
                and reference_query(text)
            ):
                return await self.suggest_reference(text, start)
            if hasattr(self.surface, "select"):
                text, window = await self.surface.select(text)
                self.check()
                if not text and window:
                    return dict(state="已完成", message=f"已打开并核实{window}", steps=[], total_ms=elapsed(start))
            if getattr(self.surface, "practice", False):
                info = await self.surface.run_visual(text, self.model, publish, steps)
                self.check()
                return dict(state="已完成", message=info, steps=steps, total_ms=elapsed(start))
            plan = parse(text)
            await self.surface.reset()
            math = calculation(text) if getattr(self.surface, "calculator", False) and not self.use_vision else None
            if math:
                plan = math.plan(await self.surface.snapshot())
            notes = [note_text(action) for action in plan]
            if any(notes) and (not getattr(self.surface, "editor", False) or self.use_vision):
                raise NoAction("请在文本编辑器中关闭截图定位后输入文字")
            if self.mini_live and self.checked_vision:
                import mini_live

                if self.stream_enabled and not self.control_first and vision_gate.eligible(self.surface):
                    from live_frames import LiveFrames

                    self.frames = LiveFrames(self)
                    self.frames.start()
                return await mini_live.run(self, plan, publish, steps, start)
            for i, step in enumerate(plan, 1):
                self.check()
                if i > 1 and redraw and getattr(self.surface, "online", False):
                    await redraw()
                    self.check()
                publish(dict(state="观察", step=i, count=len(plan), task=step.text))
                t = time.perf_counter()
                before, suggestion = await self.observe(step)
                self.check()
                addition = notes[i - 1]
                if addition is not None:
                    event = await self.surface.append_text(addition, t)
                    steps.append(
                        dict(
                            step=i,
                            count=len(plan),
                            task=step.text,
                            name=event["receipt"],
                            manual=False,
                            route="临时文档",
                            state="已核验",
                            **event,
                        )
                    )
                    publish(steps[-1])
                    continue
                turn = navigation(step)
                if turn:
                    if not hasattr(self.surface, "navigate"):
                        raise NoAction("当前窗口不支持整页滚动与后退")
                    event = await self.surface.navigate(turn, before, t)
                    steps.append(
                        dict(
                            step=i,
                            count=len(plan),
                            task=step.text,
                            name=event["receipt"],
                            manual=False,
                            route="文档导航",
                            state="已核验",
                            **event,
                        )
                    )
                    publish(steps[-1])
                    continue
                item, details = await self.propose(step, before, suggestion)
                if math:
                    details["route"] = "算式按键"
                self.check()
                self.surface.verify(item)
                point = details.get("point") if getattr(self.surface, "point_clicks", False) else None
                target = dict(
                    step=i, count=len(plan), task=step.text, name=item["name"], xy=point or item["xy"], **details
                )
                target["locate_ms"] = elapsed(t)
                if details["manual"]:
                    target["state"] = "待确认"
                    publish(target)
                    asked = time.perf_counter()
                    if not await confirm(target):
                        raise NoAction("没有确认该建议，已停止")
                    self.check()
                    target["confirmation_ms"] = elapsed(asked)
                    latest = await self.surface.snapshot()
                    current = [v for v in latest["items"] if same_target(item, v)]
                    if len(current) != 1 or latest["stamp"] != before["stamp"]:
                        raise NoAction("等待确认时界面发生了变化，已作废旧建议")
                    item = current[0]
                publish({**target, "state": "核验中"})
                self.check()
                if point:
                    item = {**item, "proposed": point}
                result = await self.surface.activate(item, before, t)
                if point:
                    actual = result.get("actual", result.get("dispatched"))
                    if actual != point or not result.get("trusted") or not result.get("changed"):
                        raise NoAction("实际点击位置或操作回执未通过核验，已停止")
                steps.append({**target, **result, "state": "已核验"})
                publish(steps[-1])
            self.check()
            message = math.verify(await self.surface.snapshot()) if math else ""
            if getattr(self.surface, "online", False) and steps and steps[-1].get("after"):
                message = f"已核验 {len(steps)} 步，目前打开《{steps[-1]['after']}》。"
            if any(notes):
                message = "已读回并核实输入的文字。临时窗口关闭后内容会消失。"
            return dict(state="已完成", message=message, steps=steps, total_ms=elapsed(start))
        except NoAction as exc:
            return dict(state="已停止", message=str(exc), steps=steps, total_ms=elapsed(start))
        finally:
            if self.frames is not None:
                stream, self.frames = self.frames, None
                await stream.close()
                self.stream_stats = dict(
                    frames=stream.frames, updates=stream.updates, redo=stream.redo, invalid=stream.invalid
                )
            self.busy = False
