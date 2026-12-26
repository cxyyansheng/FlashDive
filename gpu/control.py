"""Single-session, loopback-only control console."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import os
import secrets
import time
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from assistant_engine import Assistant
from focus import LEVELS
from photo import PHOTO_LIMIT
from policy import MAX_LENGTH, NoAction, parse
from vision_gate import eligible

HERE = Path(__file__).resolve().parent
HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
    ),
}


class Control:
    def __init__(self, agent: Assistant, port: int) -> None:
        self.agent = agent
        self.host = f"127.0.0.1:{port}"
        self.secret = secrets.token_urlsafe(28)
        self.waiter: asyncio.Future | None = None
        self.preparing: asyncio.Task | None = None
        self.task: asyncio.Task | None = None
        self.generation = 0
        self.turn = ""
        self.previous_issued = 0
        self.events: list[dict] = []
        self.click_start: tuple[int, int] | None = None
        self.latest: dict = {"state": "待命"}
        self.pending: str | None = None
        self.image: bytes = b""
        self.revision = 0
        self.title = ""
        self.options: list[str] = []
        self.shutting_down = False
        self.stopping = 0
        self.heartbeat = 0.0
        self.version = 0
        self.changed = asyncio.Event()
        self.agent.preview_frame = self.preview
        self.voice = None
        if os.getenv("SKY_VOICE") == "1" and getattr(self.agent, "stream_enabled", False):
            from voice_api import VoiceGate

            self.voice = VoiceGate()

    def notify(self) -> None:
        self.version += 1
        wake = self.changed
        self.changed = asyncio.Event()
        wake.set()

    def preview(self, raw: bytes) -> None:
        """Forward the frame already captured by the step. Never take another screen just for the panel."""
        if not self.agent.cancel.is_set() and not self.shutting_down:
            self.image = raw
            self.revision += 1
            self.notify()

    async def wait_for_update(self, version: int, timeout: float = 8) -> None:
        if version == self.version and not self.shutting_down:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.changed.wait(), timeout)

    def watch(self, task: asyncio.Task) -> None:
        if self.voice:
            self.voice.cancel()
        # A submitted command consumes this revision even if the next snapshot fails.
        self.revision += 1
        self.task = task
        task.add_done_callback(lambda _: self.notify())
        self.notify()

    @property
    def busy(self) -> bool:
        return self.stopping > 0 or (self.task is not None and not self.task.done())

    def seen(self) -> None:
        if self.heartbeat:
            self.heartbeat = time.monotonic() + 12

    async def check_connection(self, now: float) -> None:
        if self.voice:
            self.voice.expire()
        if not self.heartbeat:
            return
        if not self.busy:
            self.heartbeat = 0.0
        elif now > self.heartbeat:
            await self.stop("未收到面板响应，已取消尚未执行的步骤。请检查当前窗口。")

    async def refresh(self) -> None:
        info = await self.agent.surface.snapshot()
        self.image = await self.agent.surface.image()
        self.title = info["title"]
        visible = getattr(self.agent.surface, "public_choices", None)
        choices = visible(info["items"]) if visible else [r["name"] for r in info["items"]]
        self.options = choices[:80]
        self.revision += 1
        self.notify()

    def prepare(self) -> None:
        """Stage a displayed browser frame once, only after switching to checked visual operation."""
        m = self.agent.model
        if (
            os.environ.get("SKY_PRIME_SCREEN") != "1"
            or not self.image
            or self.shutting_down
            or self.agent.cancel.is_set()
            or not m.ready
            or not self.agent.use_vision
            or not self.agent.checked_vision
            or self.agent.control_first
            or not eligible(self.agent.surface)
            or not hasattr(self.agent.surface, "navigate")
            or getattr(self.agent.surface, "readonly_image", False)
            or getattr(self.agent.surface, "practice", False)
            or self.pending
            or (self.preparing is not None and not self.preparing.done())
        ):
            return
        revision = self.revision
        image = self.image
        edge = getattr(self.agent.surface, "vision_edge", 992)

        async def run() -> None:
            # The model lock serializes this with commands. A fresh image is always required on the action path.
            if revision != self.revision or self.shutting_down or self.agent.cancel.is_set() or not m.ready:
                return
            with contextlib.suppress(Exception):
                await m.ask("prime_screen", image=base64.b64encode(image).decode("ascii"), edge=edge)

        self.preparing = asyncio.create_task(run())

    def publish(self, item: dict) -> None:
        if not self.agent.cancel.is_set():
            self.latest = item
        if item["state"] == "已核验":
            self.events.append(item)
            if getattr(self.agent.surface, "practice", False):
                self.title = self.agent.surface.title
                self.image = self.agent.surface.preview
                self.revision += 1
        self.notify()

    async def confirm(self, data: dict) -> bool:
        await self.refresh()
        if self.agent.cancel.is_set() or self.shutting_down:
            return False
        self.pending = secrets.token_hex(10)
        self.waiter = asyncio.get_running_loop().create_future()
        self.notify()
        cancelled = asyncio.create_task(self.agent.cancel.wait())
        try:
            await asyncio.wait([self.waiter, cancelled], timeout=90, return_when=asyncio.FIRST_COMPLETED)
            return not self.agent.cancel.is_set() and self.waiter.done() and self.waiter.result()
        finally:
            cancelled.cancel()
            if not self.waiter.done():
                self.waiter.cancel()
            self.pending, self.waiter = None, None
            self.notify()

    def click_state(self) -> tuple[int, int]:
        surface = self.agent.surface
        target = getattr(surface, "target", surface)
        return id(target), getattr(target, "click_requests", 0)

    def current_clicks(self) -> int:
        if self.click_start is None:
            return 0
        target, count = self.click_state()
        prev, base = self.click_start
        return max(0, count - base) if prev == target else count

    async def execute(self, command: str, generation: int) -> None:
        if generation != self.generation or self.shutting_down:
            return
        self.click_start = self.click_state()
        try:
            result = await self.agent.run(command, self.confirm, self.publish, self.refresh)
            if generation == self.generation:
                self.latest = {k: v for k, v in result.items() if k != "steps"}
        except Exception as exc:
            if generation == self.generation:
                self.latest = {"state": "已停止", "message": f"操作中断（{type(exc).__name__}），请检查当前画面"}
        finally:
            self.click_start = None
            self.turn = ""
            self.heartbeat = 0.0
            with contextlib.suppress(Exception):
                await self.refresh()

    async def navigate(self, name: str | None, generation: int) -> None:
        if generation != self.generation or self.shutting_down:
            return
        self.agent.cancel.clear()
        try:
            if name is None:
                await self.agent.surface.home()
            else:
                await self.agent.surface.switch(name)
            if generation == self.generation:
                self.latest = {"state": "待命"}
        except NoAction as exc:
            if generation == self.generation:
                self.latest = {"state": "已停止", "message": str(exc)}
        except Exception:
            if generation == self.generation:
                self.latest = {"state": "已停止", "message": "窗口不可用，请重试或切换其他窗口"}
        finally:
            with contextlib.suppress(Exception):
                await self.refresh()
                if generation == self.generation and self.latest.get("state") == "待命":
                    self.prepare()

    async def stop(self, message: str = "已取消尚未执行的步骤", *, keep_screen: bool = False) -> None:
        self.generation += 1
        self.revision += 1
        self.stopping += 1
        if self.voice:
            self.voice.cancel()
        self.heartbeat = 0.0
        self.agent.cancel.set()
        self.turn = ""
        model = getattr(self.agent, "model", None)
        if hasattr(model, "interrupt"):
            if keep_screen:
                model.interrupt(keep_screen=True)
            else:
                model.interrupt()
        if os.environ.get("SKY_PANEL_TIMING") == "1":
            print("PANEL_CLOCK stop", time.perf_counter_ns(), flush=True)
        issued = self.current_clicks()
        if issued:
            message += f"。已向浏览器提交 {issued} 次点击，无法撤回。操作记录只显示已核验的步骤，请先核对画面。"
        self.latest = {"state": "已停止", "message": message}
        if self.click_start is not None:
            self.latest["issued"] = issued
        if self.waiter and not self.waiter.done():
            self.waiter.set_result(False)
        self.notify()
        try:
            await self.agent.surface.stop()
        finally:
            self.stopping -= 1
            self.notify()

    def can_redirect(self) -> bool:
        return bool(
            self.turn
            and self.busy
            and not self.stopping
            and not self.shutting_down
            and getattr(self.agent, "stream_enabled", False)
            and self.agent.checked_vision
            and self.agent.mini_live
            and not self.agent.control_first
            and eligible(self.agent.surface)
            and not getattr(self.agent.surface, "practice", False)
            and not getattr(self.agent.surface, "readonly_image", False)
        )

    async def redirect(self, turn: str, text: str) -> bool:
        if not self.can_redirect() or not turn or turn != self.turn or self.task is None:
            return False
        previous = self.task
        next_generation = self.generation + 1
        count = self.current_clicks()
        await self.stop("已收到改令，旧步骤已取消", keep_screen=os.getenv("SKY_REDIRECT_CACHE") == "1")
        if self.generation != next_generation or self.shutting_down or self.task is not previous:
            return False

        async def resume() -> None:
            await asyncio.gather(previous, return_exceptions=True)
            if self.generation != next_generation or self.shutting_down or self.stopping:
                return
            if self.agent.busy or not eligible(self.agent.surface):
                return
            self.previous_issued = count
            self.begin_command()
            await self.execute(text, next_generation)

        self.latest = {"state": "切换指令", "message": f"上一条已提交 {count} 次点击。等待正在计算的步骤退出。"}
        self.watch(asyncio.create_task(resume()))
        return True

    def begin_command(self) -> None:
        self.events = []
        self.latest = {"state": "观察"}
        self.turn = secrets.token_hex(12)
        self.heartbeat = time.monotonic() + 12
        self.notify()

    def public_state(self) -> dict:
        m = self.agent.model
        mode = "视觉建议" if self.agent.use_vision else "原文与语义" if m.path else "原文匹配"
        if self.agent.use_vision and self.agent.checked_vision and eligible(self.agent.surface):
            mode = "MiniSkydive · 视觉与原文核对" if self.agent.mini_live else "视觉与原文核对"
            if self.agent.control_first:
                mode = "MiniSkydive · 控件定位与模型复核"
        if getattr(self.agent.surface, "practice", False):
            mode = "截图定位 · 仅练习窗口自动点击"
        if getattr(self.agent.surface, "moving", False):
            mode = "模型定位 · 局部图像跟踪"
        photo = getattr(self.agent.surface, "readonly_image", False)
        if photo:
            mode = "只标点，不执行操作"
        spaces = getattr(self.agent.surface, "options", {})
        if not m.path:
            spaces = {k: v for k, v in spaces.items() if k not in ("practice", "photo", "motion")}
        return {
            "photo": photo,
            "version": self.version,
            "review_ready": self.agent.mini_live,
            "loaded": bool(photo and self.agent.surface.data),
            "current": self.latest,
            "pending": self.pending,
            "busy": self.busy,
            "redirect": self.turn if self.can_redirect() else "",
            "previous_issued": self.previous_issued,
            "following": bool(getattr(self.agent, "stream_enabled", False)),
            "voice": self.can_speak(),
            "voice_turn": self.turn if self.can_speak() and self.busy else "",
            "events": self.events,
            "revision": self.revision,
            "title": self.title,
            "site": self.agent.surface.label,
            "model": m.path.name if m.path else "",
            "ready": bool(m.ready),
            "mode": mode,
            "vision": self.agent.use_vision,
            "verified": self.agent.checked_vision,
            "controls": self.agent.control_first,
            "can_verify": eligible(self.agent.surface),
            "scratch": bool(getattr(self.agent.surface, "scratch", "")),
            "scrollable": hasattr(self.agent.surface, "navigate"),
            "options": self.options,
            "workspaces": spaces,
            "selected": getattr(self.agent.surface, "current", None),
            "native": hasattr(self.agent.surface, "tree"),
            "practice": getattr(self.agent.surface, "practice", False),
        }

    async def replace_photo(self, raw: bytes, generation: int) -> None:
        if generation != self.generation or self.shutting_down:
            return
        try:
            await self.agent.surface.replace(raw)
            if generation == self.generation and not self.shutting_down:
                with contextlib.suppress(Exception):
                    await self.agent.surface.prepare_photo(self.agent.model)
            if generation == self.generation and not self.shutting_down:
                self.latest = {"state": "待命"}
        except NoAction as exc:
            self.latest = {"state": "已停止", "message": str(exc)}
        except Exception:
            self.latest = {"state": "已停止", "message": "处理截图失败，请核实当前画面"}
        finally:
            await self.refresh()

    async def receive_photo(self, request: Request) -> Response:
        if not self.agent.model.path or not getattr(self.agent.surface, "readonly_image", False):
            return Response(status_code=403)
        if request.headers.get("content-type") != "image/jpeg":
            return Response(status_code=415)
        size = request.headers.get("content-length", "")
        if not size.isascii() or not size.isdecimal() or len(size) > 8 or not 100 <= int(size) <= PHOTO_LIMIT:
            return Response(status_code=413)
        generation = self.generation
        raw = bytearray()
        async for block in request.stream():
            if len(raw) + len(block) > int(size):
                return Response(status_code=413)
            raw.extend(block)
        if len(raw) != int(size):
            return Response(status_code=400)
        if (
            self.shutting_down
            or self.busy
            or self.generation != generation
            or request.headers.get("x-revision") != str(self.revision)
            or not getattr(self.agent.surface, "readonly_image", False)
        ):
            return Response(status_code=409)
        self.events = []
        self.latest = {"state": "读取截图"}
        self.watch(asyncio.create_task(self.replace_photo(bytes(raw), generation)))
        return JSONResponse({"ok": True}, headers=HEADERS)

    async def asset(self, request: Request) -> Response:
        if request.headers.get("host") != self.host:
            return Response(status_code=403)
        filename = {
            "/": "panel.html",
            "/panel.js": "panel.js",
            "/panel.css": "panel.css",
            "/speech.js": "speech.js",
            "/pcm.js": "pcm.js",
        }[request.url.path]
        return FileResponse(HERE / filename, headers=HEADERS)

    def can_speak(self) -> bool:
        surface = self.agent.surface
        return bool(
            self.voice
            and eligible(surface)
            and not self.shutting_down
            and not self.stopping
            and not getattr(surface, "readonly_image", False)
            and not getattr(surface, "practice", False)
        )

    async def speech_input(self, op: str, body: dict) -> Response:
        gate = self.voice
        if not self.can_speak() or gate is None:
            return Response(status_code=409)
        if op == "voice_start":
            if self.busy:
                if not self.turn or self.turn != body.get("turn"):
                    return Response(status_code=409)
                generation = self.generation + 1
                await self.stop()
                if self.generation != generation or not self.can_speak():
                    return Response(status_code=409)
            elif type(body.get("revision")) is not int or body["revision"] != self.revision:
                return Response(status_code=409)
            return JSONResponse({"id": gate.begin(self.options)}, headers=HEADERS)
        if op == "voice_end":
            if gate.id == body.get("id"):
                gate.cancel()
            return JSONResponse({"ok": True}, headers=HEADERS)
        try:
            result = await gate.accept(body)
        except (ValueError, TypeError):
            return Response(status_code=409)
        except Exception:
            return Response(status_code=503)
        return JSONResponse(result, headers=HEADERS)

    async def api(self, request: Request) -> Response:
        h = request.headers
        if (
            h.get("host") != self.host
            or h.get("origin", "http://" + self.host) != "http://" + self.host
            or not secrets.compare_digest(h.get("x-session", "").encode(), self.secret.encode())
        ):
            return Response(status_code=403)
        op = request.path_params["op"]
        if op == "photo":
            return await self.receive_photo(request)
        if op == "state":
            self.seen()
            return JSONResponse(self.public_state(), headers=HEADERS)
        if op == "image":
            return Response(self.image, media_type="image/jpeg", headers=HEADERS)
        if op in ("stop", "close"):
            if op == "close":
                self.shutting_down = True
            await self.stop()
            return JSONResponse({"ok": True}, headers=HEADERS)
        if h.get("content-type", "").split(";")[0] != "application/json":
            return Response(status_code=415)
        if len(await request.body()) > 8192:
            return Response(status_code=413)
        try:
            body = await request.json()
        except (ValueError, UnicodeError):
            return Response(status_code=400)
        if not isinstance(body, dict) or self.shutting_down:
            return Response(status_code=400)
        if op in ("voice_start", "voice_end", "voice_chunk"):
            return await self.speech_input(op, body)
        if op == "wait":
            version = body.get("version")
            if type(version) is not int or not 0 <= version <= self.version:
                return Response(status_code=400)
            self.seen()
            await self.wait_for_update(version, 2 if self.heartbeat else 8)
            return JSONResponse(self.public_state(), headers=HEADERS)
        if op == "redirect":
            text = body.get("text")
            if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_LENGTH:
                return Response(status_code=400)
            try:
                plan = parse(text)
                if not 1 <= len(plan) <= 5 or not all(p.quoted for p in plan):
                    return Response(status_code=400)
            except NoAction:
                return Response(status_code=400)
            if not await self.redirect(body.get("turn", ""), text):
                return Response(status_code=409)
        elif op == "confirm":
            if not self.waiter or self.waiter.done() or body.get("id") != self.pending:
                return Response(status_code=409)
            self.waiter.set_result(body.get("allow") is True)
            self.pending = None
            self.notify()
        elif self.busy:
            return Response(status_code=409)
        elif type(body.get("revision")) is not int or body["revision"] != self.revision:
            return Response(status_code=409)
        elif op == "mode":
            vision = body.get("vision")
            if getattr(self.agent.surface, "readonly_image", False):
                return Response(status_code=400)
            if type(vision) is not bool or not self.agent.model.path or getattr(self.agent.surface, "practice", False):
                return Response(status_code=400)
            verified = body.get("verified", False)
            if type(verified) is not bool or (verified and (not vision or not eligible(self.agent.surface))):
                return Response(status_code=400)
            controls = body.get("controls", False)
            if type(controls) is not bool or (controls and not (verified and self.agent.mini_live)):
                return Response(status_code=400)
            if self.voice:
                self.voice.cancel()
            self.agent.control_first = controls
            self.agent.use_vision = vision
            self.agent.checked_vision = verified
            self.events = []
            self.latest = {"state": "待命"}
            self.revision += 1
            self.notify()
            self.prepare()
        elif op in ("switch", "home"):
            name = None
            if op == "switch":
                if getattr(self.agent.surface, "scratch", "") and body.get("discard") is not True:
                    return Response(status_code=409)
                name = body.get("name")
                if name in ("photo", "practice", "motion") and not self.agent.model.path:
                    return Response(status_code=400)
                if not isinstance(name, str) or name not in getattr(self.agent.surface, "options", {}):
                    return Response(status_code=400)
            self.events = []
            self.latest = {"state": "切换中"}
            self.watch(asyncio.create_task(self.navigate(name, self.generation)))
        elif op == "run":
            text = body.get("text")
            if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_LENGTH:
                return Response(status_code=400)
            if getattr(self.agent.surface, "readonly_image", False):
                level = body.get("level", "direct")
                if not isinstance(level, str) or level not in LEVELS:
                    return Response(status_code=400)
                self.agent.surface.set_level(level)
            elif body.get("level", "direct") != "direct":
                return Response(status_code=400)
            self.previous_issued = 0
            self.begin_command()
            self.watch(asyncio.create_task(self.execute(text, self.generation)))
        else:
            return Response(status_code=404)
        return JSONResponse({"ok": True}, headers=HEADERS)

    async def close(self) -> None:
        self.shutting_down = True
        await self.stop()
        if self.preparing is not None:
            await asyncio.gather(self.preparing, return_exceptions=True)
            self.preparing = None
        if self.task and not self.task.done():
            try:
                await asyncio.wait_for(self.task, 2)
            except (TimeoutError, asyncio.CancelledError):
                self.task.cancel()

    def app(self) -> Starlette:
        routes = [Route(p, self.asset) for p in ("/", "/panel.js", "/panel.css", "/speech.js", "/pcm.js")]
        routes.append(Route("/api/{op}", self.api, methods=["POST"]))
        return Starlette(routes=routes)


async def serve(agent: Assistant, port: int) -> None:
    ctl = Control(agent, port)
    if ctl.voice:
        try:
            print("正在载入语音识别模型，麦克风保持关闭。", flush=True)
            await ctl.voice.warm()
        except Exception:
            ctl.voice = None
            print("未能载入语音模型，仍可用文字操作。", flush=True)
    await ctl.refresh()
    ctl.prepare()
    config = uvicorn.Config(
        ctl.app(), host="127.0.0.1", port=port, access_log=False, proxy_headers=False, ws="none", log_level="error"
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                await task
                return
            await asyncio.sleep(0.02)
        print(f"控制台已就绪，请在本机打开 http://{ctl.host}/#{ctl.secret}", flush=True)
        print("链接只供本次会话使用。按 Ctrl+C 结束助手。", flush=True)
        while not ctl.shutting_down and not task.done():
            await ctl.check_connection(time.monotonic())
            await asyncio.sleep(0.15)
    finally:
        server.should_exit = True
        await ctl.close()
        with contextlib.suppress(asyncio.CancelledError):
            await task
