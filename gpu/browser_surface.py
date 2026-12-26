"""Headed or headless Chromium with a separate profile, event verification, and a read-only network policy."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from playwright.async_api import Error, Page, Route, async_playwright
from playwright.async_api import TimeoutError as BrowserTimeout

from policy import NoAction, normalized, safe_label
from static_assets import TYPES, Assets, request_key

HERE = Path(__file__).resolve().parent
DEMO = "https://reader.invalid/"
POLICY = (
    "default-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "font-src 'self' data:; base-uri 'none'; form-action 'none'; object-src 'none'; frame-src 'none'"
)


def origin(url: str) -> tuple[str, str, int]:
    u = urlsplit(url)
    if u.scheme != "https" or u.username or u.password or not u.hostname:
        raise NoAction("网页模式只接受无登录凭据的 HTTPS 地址")
    return u.scheme, u.hostname, u.port or 443


class Browser:
    point_clicks = True

    def __init__(self, url: str, chrome: str | None, headed: bool, cancel: asyncio.Event) -> None:
        self.url = url or DEMO
        self.site = origin(self.url)
        self.online = self.url != DEMO
        self.verified_points = not self.online and not headed
        self.viewport = None
        self.last_frame: tuple[str, bytes] | None = None
        self.recapture_count = 0
        self.click_requests = 0
        self.vision_edge = 992
        if self.online:
            self.vision_edge = 672 if os.environ.get("SKY_WEB_EDGE") == "672" else 800
        self.chrome = chrome
        self.headed = headed
        self.cancel = cancel
        self.previous: list[str] = []
        self.on_navigation: Callable[[], None] | None = None
        self.pw = None
        self.browser = None
        self.page: Page
        self.receipt: asyncio.Future | None = None
        self.assets: Assets | None = None
        self.label = "内置阅读器" if self.url == DEMO else self.site[1]

    def allowed(self, url: str) -> bool:
        try:
            return origin(url) == self.site and safe_label(unquote(urlsplit(url).path or "/"))
        except (ValueError, NoAction):
            return False

    async def route(self, route: Route) -> None:
        req = route.request
        if req.url == DEMO and req.method == "GET" and self.url == DEMO:
            await route.fulfill(path=HERE / "reader.html", content_type="text/html; charset=utf-8")
            return
        if self.url == DEMO or req.method != "GET" or not self.allowed(req.url):
            await route.abort()
            return
        if req.resource_type not in {"document", "stylesheet", "image", "font"}:
            await route.abort()
            return
        response = None
        try:
            key = None
            if self.assets and req.resource_type in TYPES:
                key = request_key(req.resource_type, req.url, await req.all_headers())
                saved = self.assets.get(key)
                if saved:
                    await route.fulfill(response=saved.response, headers=saved.headers)
                    return
            started = time.monotonic()
            response = await route.fetch(max_redirects=0, timeout=11000)
            headers = {k: v for k, v in response.headers.items() if k not in ("set-cookie", "refresh")}
            # A redirect can bypass subsequent route handling. Only the vetted response may be displayed.
            if 300 <= response.status < 400:
                await route.abort()
                return
            if req.resource_type == "document":
                headers["content-security-policy"] = POLICY
                if not response.ok or "text/html" not in headers.get("content-type", "").lower():
                    await route.abort()
                    return
            await route.fulfill(response=response, headers=headers)
            if self.assets and key:
                # Ownership transfers to the current window only after a successful response.
                with contextlib.suppress(Error):
                    if await self.assets.remember(key, response, started):
                        response = None
        except Error:
            with contextlib.suppress(Error):
                await route.abort()
        finally:
            if response is not None:
                with contextlib.suppress(Error):
                    await response.dispose()

    def event(self, source: dict, data: dict) -> None:
        if source["page"] != self.page or source["frame"] != self.page.main_frame:
            return
        if data.get("stop"):
            self.cancel.set()
        if self.receipt and not self.receipt.done():
            if os.environ.get("SKY_PANEL_TIMING") == "1":
                print("PANEL_CLOCK receipt", time.perf_counter_ns(), flush=True)
            self.receipt.set_result((data, time.perf_counter()))

    async def start(self) -> None:
        self.pw = await async_playwright().start()
        flags = ["--disable-gpu", "--disable-dev-shm-usage", "--disable-background-networking", "--disable-sync"]
        if not self.headed and os.environ.get("SKY_DIRECT_CAPTURE") == "1":
            from viewport import Viewport

            self.viewport = Viewport()
            context = self.browser = await self.viewport.create(self.pw.chromium, self.chrome, flags)
        else:
            self.browser = await self.pw.chromium.launch(
                executable_path=self.chrome,
                headless=not self.headed,
                args=flags,
            )
            context = await self.browser.new_context(
                viewport={"width": 1120, "height": 832},
                device_scale_factor=1,
                service_workers="block",
                accept_downloads=False,
                locale="zh-CN",
            )
        await context.route("**/*", self.route)
        self.page = await context.new_page()
        self.page.set_default_timeout(4500)
        await self.page.expose_binding("__miniEvent", self.event)
        await self.page.add_init_script(path=HERE / "observer.js")
        self.page.on("popup", lambda p: asyncio.create_task(p.close()))
        self.page.on("dialog", lambda d: asyncio.create_task(d.dismiss()))
        if self.viewport:
            await self.viewport.calibrate(self.page)
        await self.home()

    async def wait_for_view(self) -> None:
        # A DOM change can precede presentation on X11. Do not let the next step read an old framebuffer.
        if self.viewport:
            await asyncio.wait_for(
                self.page.evaluate(
                    "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))"
                ),
                2.0,
            )

    async def online_wait(self, operation: Callable[[], Awaitable[Any]], timeout: float) -> Any:
        """Stop waiting for navigation or fonts when the user has already cancelled."""
        if not self.online:
            return await operation()
        if self.cancel.is_set():
            raise NoAction("已取消网页操作")
        work = asyncio.ensure_future(operation())
        stop = asyncio.create_task(self.cancel.wait())
        try:
            done, _ = await asyncio.wait((work, stop), timeout=max(0, timeout), return_when=asyncio.FIRST_COMPLETED)
            if self.cancel.is_set():
                raise NoAction("已取消网页操作")
            if work not in done:
                raise NoAction("网页或字体加载超时，请重试或切换到离线阅读器")
            return work.result()
        except (TimeoutError, BrowserTimeout) as exc:
            raise NoAction("网页或字体加载超时，请重试或切换到离线阅读器") from exc
        finally:
            for job in (stop, work):
                if not job.done():
                    job.cancel()
            await asyncio.gather(stop, work, return_exceptions=True)

    async def finish_navigation(self) -> None:
        await self.page.wait_for_load_state("domcontentloaded", timeout=9000)
        await self.page.evaluate("()=>document.fonts.ready.then(()=>true)")
        await self.wait_for_view()

    async def home(self) -> None:
        self.previous.clear()

        async def load() -> None:
            previous = self.page.url
            if "#" in self.url and previous == self.url:
                response = await self.page.reload(wait_until="domcontentloaded", timeout=15000)
            else:
                response = await self.page.goto(self.url, wait_until="domcontentloaded", timeout=15000)
                # A hash-only navigation can return None. Verify a full document before accepting Home.
                if (
                    response is None
                    and self.page.url == self.url
                    and self.online
                    and not self.cancel.is_set()
                    and previous.partition("#")[0] == self.url.partition("#")[0]
                ):
                    response = await self.page.reload(wait_until="domcontentloaded", timeout=15000)
            if not response or not response.ok or not self.allowed(self.page.url):
                raise NoAction("首页未能加载，请检查地址或使用内置阅读器")
            await self.page.evaluate("()=>document.fonts.ready.then(()=>true)")
            await self.wait_for_view()

        await self.online_wait(load, 18.0)

    async def reset(self) -> None:
        await self.page.evaluate("() => window.__mini.reset()")

    async def stop(self) -> None:
        self.cancel.set()
        with contextlib.suppress(Error, asyncio.TimeoutError):
            await asyncio.wait_for(self.page.evaluate("() => window.__mini.stop()"), 0.5)

    async def snapshot(self) -> dict:
        if not self.allowed(self.page.url):
            raise NoAction("已离开当前站点，停止操作")
        snapshot = await self.page.evaluate("() => window.__mini.snapshot()")
        if not self.allowed(snapshot["url"]):
            raise NoAction("页面在读取期间发生变化，已停止")
        return snapshot

    async def identical_link(self, item: dict, point: list[int]) -> bool:
        """Re-check a fragmented same-page link without generating a different point or any input event."""
        if (
            os.environ.get("SKY_LINK_LINES") != "1"
            or not self.online
            or not self.verified_points
            or self.cancel.is_set()
            or not self.allowed(self.page.url)
            or item["role"] != "link"
        ):
            return False
        self.verify(item)
        valid = await self.page.evaluate("([item, p]) => window.__mini.linkAt(item, p)", [item, point])
        return valid is True and not self.cancel.is_set()

    async def image(self) -> bytes:
        location = self.page.url
        if not self.allowed(location):
            raise NoAction("当前画面不在授权站点内")
        direct = self.viewport is not None
        if direct:
            raw = await self.viewport.image(self.page)
            if self.online and os.environ.get("SKY_PRESENT_CHECK") == "1":
                digest = hashlib.sha256(raw).digest()
                # The URL can advance before the compositor presents a new frame on X11.
                if self.last_frame and self.last_frame[0] != location and self.last_frame[1] == digest:
                    self.recapture_count += 1
                    direct = False
                    # Keep the previous digest until the X11 frame itself changes.
                elif self.page.url == location:
                    self.last_frame = location, digest
        if not direct:
            raw = await self.page.screenshot(type="jpeg", quality=86, timeout=3500)
        if self.page.url != location:
            raise NoAction("抓屏时地址已变化，未执行操作")
        return raw

    async def navigate(self, direction: str, before: dict, start: float) -> dict:
        if self.url == DEMO:
            raise NoAction("翻页与后退仅用于在线文档")
        if self.cancel.is_set():
            raise NoAction("已取消页面操作")
        if before["url"] != self.page.url:
            raise NoAction("操作前页面已经改变")
        if direction == "back":
            if not self.previous:
                raise NoAction("没有本次会话内的上一页")
            target = self.previous[-1]
            if not self.allowed(target):
                raise NoAction("上一个地址不在当前站点")
            response = await self.online_wait(
                lambda: self.page.go_back(wait_until="domcontentloaded", timeout=12000),
                12.0,
            )
            if self.page.url != target or (response and not response.ok):
                self.previous.clear()
                raise NoAction("未能核实返回地址，已停止")
            self.previous.pop()
            label = "返回上一页"
        else:
            amount = 570 if direction == "down" else -570
            label = "向下滚动" if amount > 0 else "向上滚动"
            position = await self.page.evaluate("()=>scrollY")
            if self.cancel.is_set():
                raise NoAction("已停止")
            await self.page.mouse.move(560, 405)
            if self.cancel.is_set():
                raise NoAction("已停止")
            await self.page.mouse.wheel(0, amount)
            deadline = time.perf_counter() + 0.8
            latest = position
            while time.perf_counter() < deadline and not self.cancel.is_set():
                await asyncio.sleep(0.04)
                current = await self.page.evaluate("()=>scrollY")
                if current == latest and (current - position) * amount > 0:
                    break
                latest = current
            if (latest - position) * amount <= 0:
                raise NoAction("页面已在边界或不支持整页滚动，已暂停")
        if self.cancel.is_set():
            raise NoAction("已停止")
        await self.wait_for_view()
        after = await self.snapshot()
        if before["stamp"] == after["stamp"]:
            raise NoAction("没有确认到页面变化，已暂停")
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        return {
            "receipt": label,
            "after": after["title"],
            "changed": True,
            "operation_ms": elapsed,
            "verified_ms": elapsed,
        }

    def public_choices(self, items: list[dict]) -> list[str]:
        """Only offer actions that are unique, visible and eligible for a verified click."""
        counts = Counter(normalized(v["name"]) for v in items)
        choices = []
        for v in items:
            if counts[normalized(v["name"])] > 1 or len(v["name"]) > 130:
                continue
            try:
                self.verify(v)
            except NoAction:
                continue
            choices.append(v["name"])
        return choices

    def verify(self, item: dict) -> None:
        if not safe_label(item["name"]):
            raise NoAction("目标不在只读操作范围内")
        if item.get("newTab") or (item["href"] and not self.allowed(item["href"])):
            raise NoAction("目标将打开新标签或离开许可站点，已停止")
        if self.url != DEMO and (not item["href"] or item["role"] != "link"):
            raise NoAction("公开网页只允许浏览同源文档链接")

    def during_navigation(self, callback: Callable[[], None] | None) -> None:
        self.on_navigation = callback

    async def activate(self, item: dict, before: dict, start: float) -> dict:
        self.verify(item)
        if self.cancel.is_set():
            raise NoAction("已停止")
        edge = self.online and self.verified_points and os.environ.get("SKY_LINK_LINES") == "1"
        armed = await self.page.evaluate("item => window.__mini.arm(item)", dict(item, checkBorder=edge))
        if not armed or self.cancel.is_set():
            raise NoAction("目标发生变化或已停止，未发送点击")
        self.receipt = asyncio.get_running_loop().create_future()
        point = item.get("proposed", item["xy"])
        hover = ""
        try:
            if edge and item.get("href") and os.environ.get("SKY_HOVER_GUARD") == "1":
                await self.page.mouse.move(*point)
                hover = await self.page.evaluate("() => window.__mini.checkHover()")
                if self.cancel.is_set() or hover not in ("fixed", "border", "subpixel"):
                    raise NoAction("悬停后目标发生变化，未按下鼠标")
            self.click_requests = getattr(self, "click_requests", 0) + 1
            if os.environ.get("SKY_PANEL_TIMING") == "1":
                print("PANEL_CLOCK dispatch", time.perf_counter_ns(), flush=True)
            await self.page.mouse.click(*point)
            event, stamp = await asyncio.wait_for(self.receipt, timeout=1.8)
            if not event.get("trusted") or not event["ok"] or event["name"] != item["name"]:
                raise NoAction("点击事件未通过核验，后续操作已停止")
            if item["href"] and self.on_navigation and not self.cancel.is_set():
                self.on_navigation()
        except TimeoutError as exc:
            raise NoAction("没有收到可信点击回执，后续操作已停止") from exc
        finally:
            self.receipt = None
            with contextlib.suppress(Error):
                await self.page.evaluate("() => window.__mini.release()")
        deadline = time.perf_counter() + (12 if item["href"] else 1.2)
        while not self.cancel.is_set() and time.perf_counter() < deadline:
            try:
                if item["href"]:
                    # Do not scan a document being unloaded. Verify the exact destination after layout.
                    location = self.page.url
                    if location == before["url"]:
                        await asyncio.sleep(0.012)
                        continue
                    if location != item["href"] or not self.allowed(location):
                        raise NoAction("实际文档地址与链接不符，已暂停")
                    await self.online_wait(self.finish_navigation, deadline - time.perf_counter())
                after = await self.snapshot()
                if after["stamp"] != before["stamp"]:
                    if item["href"]:
                        if after["url"] != item["href"] or not after["title"]:
                            raise NoAction("目标文档没有正确打开，已暂停")
                        self.previous.append(before["url"])
                    else:
                        await self.wait_for_view()
                    return {
                        "click_ms": round((stamp - start) * 1000, 2),
                        "verified_ms": round((time.perf_counter() - start) * 1000, 2),
                        "receipt": event["name"],
                        "actual": event["xy"],
                        "trusted": event["trusted"],
                        "border_only": bool(event.get("border")),
                        "hover_check": hover,
                        "after": after["title"],
                        "changed": True,
                    }
            except Error:
                pass
            await asyncio.sleep(0.02)
        if self.cancel.is_set():
            raise NoAction("已停止，未继续下一步")
        raise NoAction("已收到点击，但没有确认到界面变化，后续操作已暂停")

    async def close(self) -> None:
        try:
            if self.assets:
                await self.assets.close()
            if self.browser:
                await self.browser.close()
        finally:
            try:
                if self.pw:
                    await self.pw.stop()
            finally:
                if self.viewport:
                    self.viewport.close()
