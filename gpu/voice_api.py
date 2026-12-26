"""A short-lived, ordered PCM stream. Suggestions only. This object has no access to any actuator."""

from __future__ import annotations

import asyncio
import base64
import re
import secrets
import time
from typing import Any

from voice import Turn, intent, recognizer


class VoiceGate:
    def __init__(self) -> None:
        self.model: Any = None
        self.lock = asyncio.Lock()
        self.id = ""
        self.speech: Turn | None = None
        self.deadline = 0.0

    async def warm(self) -> None:
        async with self.lock:
            # Load weights before the first spoken phrase, without accessing an input device.
            self.model = await asyncio.to_thread(recognizer, True)

    def cancel(self) -> None:
        self.id = ""
        self.speech = None

    def begin(self, labels: list[str]) -> str:
        self.cancel()
        self.id = secrets.token_hex(16)
        self.labels = list(labels[:80])
        self.seq = self.count = 0
        self.deadline = time.monotonic() + 14
        return self.id

    def expire(self) -> None:
        if self.id and self.deadline <= time.monotonic():
            self.cancel()

    def decode(self, speech: Turn | None, labels: list[str], pcm: bytes, final: bool) -> tuple[Turn, str]:
        import numpy as np

        if self.model is None:
            self.model = recognizer(context=True)
        speech = speech or Turn(self.model, labels)
        data = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        return speech, speech.feed(data, final)

    async def accept(self, msg: dict) -> dict:
        self.expire()
        key = msg.get("id")
        seq, final, chunk = msg.get("seq"), msg.get("final"), msg.get("pcm")
        if not self.id or self.id != key or self.lock.locked():
            raise ValueError("closed")
        if type(seq) is not int or seq != self.seq or seq > 120:
            raise ValueError("out of order")
        if type(final) is not bool or not isinstance(chunk, str) or len(chunk) > 5400:
            raise ValueError("invalid packet")
        pcm = base64.b64decode(chunk, validate=True)
        if not (0 if final else 320) <= len(pcm) <= 4000 or len(pcm) % 2 or self.count + len(pcm) > 256000:
            raise ValueError("size")
        if not pcm and self.count == 0:
            raise ValueError("empty")
        self.seq += 1
        self.count += len(pcm)
        async with self.lock:
            try:
                turn, text = await asyncio.to_thread(self.decode, self.speech, self.labels, pcm, final)
            except Exception:
                if self.id == key:
                    self.cancel()
                raise
        self.expire()
        if self.id != key:
            raise ValueError("superseded")
        self.speech = turn
        kind, word = intent(text, final, self.labels)
        if turn.interrupted:
            kind, word = "stop", ""
        if final or kind == "stop":
            self.cancel()
        clean = re.sub(r"[^\u4e00-\u9fff A-Za-z0-9]", "", text)[:48]
        return dict(kind=kind, word=word, heard=clean, seq=seq, final=final or kind == "stop")
