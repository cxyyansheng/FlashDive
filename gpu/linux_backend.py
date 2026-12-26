"""An isolated X11 display and a private AT-SPI bus. Never attach to an existing desktop."""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from dbus_fast import Message, MessageType
from dbus_fast.aio import MessageBus
from Xlib import Xatom, display

PREFIX = Path("/usr")
AX = "org.a11y.atspi"
ROOT = "/org/a11y/atspi/accessible/root"


def quit_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)


class Sandbox:
    def __init__(self) -> None:
        self.stack = contextlib.ExitStack()
        self.session = ""
        self.home = ""
        self.screen_proc: subprocess.Popen | None = None
        self.conn: Any = None

    def guard(self) -> None:
        lock = Path("/tmp") / (".X" + self.session[1:] + "-lock")
        if (
            self.screen_proc is None
            or self.screen_proc.poll() is not None
            or self.session != os.environ.get("DISPLAY")
            or self.auth != os.environ.get("XAUTHORITY")
            or not lock.is_file()
            or lock.read_text().strip() != str(self.screen_proc.pid)
        ):
            raise RuntimeError("独立显示器已失效，停止操作")

    def start(self, accessibility: bool = True, *, wide: bool = False) -> str:
        geometry = "1500x1200x24" if wide else "1000x1000x24"
        self.home = self.stack.enter_context(tempfile.TemporaryDirectory(prefix="mini-display-"))
        auth = Path(self.home) / "auth"
        auth.touch(mode=0o600)
        self.auth = str(auth)
        self.session = ":" + str(300 + secrets.randbelow(6000))
        token = secrets.token_hex(16)
        subprocess.run(
            ["xauth", "-q", "-f", str(auth)],
            text=True,
            input=f"add {self.session} . {token}\n",
            check=True,
        )
        self.screen_proc = subprocess.Popen(
            ["Xvfb", self.session, "-auth", str(auth), "-screen", "0", geometry, "-nolisten", "tcp", "-noreset"],
            stdin=subprocess.DEVNULL,
        )
        self.stack.callback(quit_proc, self.screen_proc)
        for k, value in (("DISPLAY", self.session), ("XAUTHORITY", str(auth))):
            if k in os.environ:
                self.stack.callback(os.environ.__setitem__, k, os.environ[k])
            else:
                self.stack.callback(os.environ.pop, k, None)
            os.environ[k] = value
        for _ in range(160):
            if self.screen_proc.poll() is not None:
                raise RuntimeError("Xvfb 启动失败")
            if (Path("/tmp/.X11-unix") / ("X" + self.session[1:])).is_socket():
                break
            time.sleep(0.02)
        self.guard()
        self.conn = display.Display(self.session)
        self.stack.callback(self.conn.close)
        if not self.conn.has_extension("XTEST"):
            raise RuntimeError("X11 缺少 XTEST 扩展")
        return self.bus() if accessibility else ""

    def bus(self) -> str:
        shares = PREFIX / "share"
        config = (shares / "defaults/at-spi2/accessibility.conf").read_text()
        config = config.replace("/usr/share/dbus-1/", str(shares / "dbus-1") + "/")
        config = config.replace("unix:dir=/tmp", "unix:dir=" + self.home)
        address_file = Path(self.home) / "a11y.conf"
        address_file.write_text(config)
        daemon = subprocess.Popen(
            ["dbus-daemon", "--config-file=" + str(address_file), "--nofork", "--print-address=1"],
            stdout=subprocess.PIPE,
            text=True,
        )
        self.stack.callback(quit_proc, daemon)
        assert daemon.stdout
        address = daemon.stdout.readline().strip()
        if not address.startswith("unix:"):
            raise RuntimeError("无法建立独立的无障碍接口")
        conn = self.conn
        conn.screen().root.change_property(conn.intern_atom("AT_SPI_BUS"), Xatom.STRING, 8, address.encode())
        conn.sync()
        return address

    def close(self) -> None:
        self.stack.close()


class Tree:
    async def open(self, address: str) -> None:
        self.bus = await MessageBus(bus_address=address).connect()
        await self.call((AX + ".Registry", ROOT), AX + ".Accessible", "GetChildren")

    async def call(self, addr: tuple, iface: str, action: str, sig: str = "", args: list | None = None) -> Any:
        msg = Message(destination=addr[0], path=addr[1], interface=iface, member=action, signature=sig, body=args or [])
        reply = await asyncio.wait_for(self.bus.call(msg), 2)
        if reply.message_type == MessageType.ERROR:
            raise RuntimeError(str(reply.error_name))
        return reply.body[0] if reply.body else None

    async def target(self, addr: tuple) -> dict:
        state, props, role, region = await asyncio.gather(
            self.call(addr, AX + ".Accessible", "GetState"),
            self.call(addr, "org.freedesktop.DBus.Properties", "GetAll", "s", [AX + ".Accessible"]),
            self.call(addr, AX + ".Accessible", "GetRoleName"),
            self.call(addr, AX + ".Component", "GetExtents", "u", [0]),
        )
        if not all(state[0] & (1 << bit) for bit in (8, 25)):
            raise RuntimeError("目标已隐藏或停用")
        x, y, w, h = region
        if min(w, h) < 2 or min(x, y) < 0 or x + w > 1000 or y + h > 1000:
            raise RuntimeError("目标不在窗口内")
        return dict(
            name=props["Name"].value,
            role=role,
            rect=[x, y, x + w, y + h],
            xy=[x + w // 2, y + h // 2],
            handle=addr,
        )

    async def collect(self, roles: set[str], editors: list[tuple] | None = None) -> tuple[list[dict], list[str]]:
        result: list[dict] = []
        content: list[str] = []
        visited: set[tuple] = set()
        nodes = await self.call((AX + ".Registry", ROOT), AX + ".Accessible", "GetChildren")

        async def inspect(addr: tuple) -> list:
            if addr in visited:
                return []
            visited.add(addr)
            try:
                props = await self.call(addr, "org.freedesktop.DBus.Properties", "GetAll", "s", [AX + ".Accessible"])
                name = props["Name"].value or ""
                count = props["ChildCount"].value
                role = await self.call(addr, AX + ".Accessible", "GetRoleName")
                if role in roles and name:
                    states = await self.call(addr, AX + ".Accessible", "GetState")
                    if states[0] & (1 << 25) and states[0] & (1 << 8):
                        x, y, w, h = await self.call(addr, AX + ".Component", "GetExtents", "u", [0])
                        cx, cy = x + w // 2, y + h // 2
                        if min(w, h) > 1 and 1 <= cx < 999 and 1 <= cy < 999:
                            result.append(
                                dict(name=name, role=role, xy=[cx, cy], rect=[x, y, x + w, y + h], handle=addr)
                            )
                elif role in {"text", "entry", "static", "paragraph", "edit bar", "document text"}:
                    if editors is not None and role in {"text", "entry", "document text"}:
                        interfaces = await self.call(addr, AX + ".Accessible", "GetInterfaces")
                        if AX + ".EditableText" in interfaces:
                            state = await self.call(addr, AX + ".Accessible", "GetState")
                            visible = all(state[0] & (1 << bit) for bit in (7, 8, 25))
                            x, y, w, h = await self.call(addr, AX + ".Component", "GetExtents", "u", [0])
                            if (
                                visible
                                and w >= 160
                                and h >= 60
                                and x >= 0
                                and y >= 0
                                and x + w <= 1000
                                and y + h <= 1000
                            ):
                                editors.append(addr)
                    with contextlib.suppress(RuntimeError):
                        text = await self.call(addr, AX + ".Text", "GetText", "ii", [0, -1])
                        if text:
                            content.append(text.strip()[:96])
                if role in {"menu", "menu item", "push button", "table cell", "label"}:
                    return []
                if 0 < count < 200:
                    return await self.call(addr, AX + ".Accessible", "GetChildren")
            except (TimeoutError, RuntimeError, KeyError):
                pass
            return []

        for _ in range(16):
            if not nodes:
                break
            levels = await asyncio.gather(*(inspect(tuple(v)) for v in nodes[:256]))
            nodes = [v for level in levels for v in level]
        result.sort(key=lambda q: (q["xy"][1], q["xy"][0], q["name"]))
        return result, sorted(content)

    def close(self) -> None:
        if hasattr(self, "bus"):
            self.bus.disconnect()
