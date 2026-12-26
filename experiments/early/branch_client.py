"""Private model subprocess over stdin/stdout. No API keys and no network listener."""

from __future__ import annotations

import asyncio
import json
import mmap
import os
from pathlib import Path
from typing import Any

from cooperative import Cooperative
from policy import NoAction
from request_pipe import as_message, request_channel


class LocalModel(Cooperative):
    def __init__(self, executable: str, model_path: Path | None, pixels: int = 1024) -> None:
        self.python = executable
        self.path = model_path
        self.pixels = pixels
        self.proc: asyncio.subprocess.Process | None = None
        self.ready: dict[str, Any] = {}
        self.lock = asyncio.Lock()
        self.shared = os.environ.get("SKY_SHARED_REQUEST") == "1"
        self.region: mmap.mmap | None = None

    async def read(self, seconds: float) -> dict:
        if self.proc is None or self.proc.stdout is None:
            raise NoAction("模型进程未启动")
        raw = await asyncio.wait_for(self.proc.stdout.readline(), seconds)
        if not raw:
            raise NoAction("模型进程已退出，请查看启动日志或切换到文字模式")
        msg = json.loads(raw)
        if msg.get("error") == "OutOfMemoryError":
            raise NoAction(
                "模型显存不足。可先退出助手，用 bash gpu/start.sh --workspace --preload "
                "跳过复核与图预热，或用 --workspace --no-model 仅用文字匹配。"
            )
        if "error" in msg:
            raise NoAction(f"模型返回 {msg['error']}，已中止本次操作")
        return msg

    async def start(self) -> None:
        if self.path is None:
            raise NoAction("仅文字模式下，请用引号写出可见按钮名称")
        if self.proc and self.proc.returncode is None and self.ready:
            return
        if self.proc is not None:
            await self.close()
        self.ready = {}
        with request_channel(self.shared) as (fds, region):
            extra = ("--request-fd", str(fds[0])) if fds else ()
            self.proc = await asyncio.create_subprocess_exec(
                self.python,
                "-u",
                str(
                    Path(__file__)
                    .resolve()
                    .with_name("three_worker.py" if os.environ.get("SKY_MULTI_TRIAL") == "1" else "branch_worker.py")
                ),
                str(self.path.resolve()),
                "--pixels",
                str(self.pixels),
                *extra,
                pass_fds=fds,
                cwd=str(Path(__file__).resolve().parents[2]),
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUTF8": "1"},
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
            )
            self.region = region
        try:
            self.ready = await self.read(120)
        except BaseException:
            await self.close()
            raise

    async def ask(self, op: str, **kwargs: Any) -> dict:
        ticket = self.serial
        async with self.lock:
            self.validate(ticket, op)
            await self.start()
            self.validate(ticket, op)
            assert self.proc is not None and self.proc.stdin is not None
            try:
                data = self.envelope(op, kwargs)
                packet = as_message(data, self.region)
                self.proc.stdin.write(packet)
                await self.proc.stdin.drain()
                reply = await self.read(80 if op == "warm" else 25 if op == "review" else 12)
                if self.region is not None and packet.startswith(b"@"):
                    self.region[: len(data)] = bytes(len(data))
            except BaseException:
                await self.close()
                raise
            finally:
                self.in_flight = False
            return self.finished(ticket, op, reply)

    async def close(self) -> None:
        proc = self.proc
        self.proc, self.ready = None, {}
        if self.region is not None:
            self.region.close()
            self.region = None
        if not proc:
            return
        if proc.stdin:
            proc.stdin.close()
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), 3)
            except TimeoutError:
                if proc.returncode is None:
                    proc.terminate()
                    await proc.wait()
