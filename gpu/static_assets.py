"""Small, per-window HTTP response cache for static assets of built-in read-only documentation only."""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any

MAX_ASSETS = 64
MAX_RAW = 1 << 20
MAX_TOTAL = 8 << 20
MAX_AGE = 90.0
TYPES = {"stylesheet": ("text/css",), "font": ("font/", "application/font-woff"), "image": ("image/",)}
Key = tuple[str, str, str, str]


def request_key(kind: str, url: str, headers: dict[str, str]) -> Key | None:
    # Presence of a cookie or a conditional request disqualifies reuse, including on a hit.
    if kind not in TYPES or any(
        k in {"authorization", "proxy-authorization", "range", "cookie", "cache-control", "pragma"}
        or k.startswith("if-")
        for k in headers
    ):
        return None
    return kind, url, headers.get("accept-encoding", ""), headers.get("origin", "")


def lifetime(kind: str, headers: dict[str, str], now: float, elapsed: float) -> float:
    if kind not in TYPES or any(k in headers for k in ("set-cookie", "content-range", "pragma", "refresh", "location")):
        return 0
    mime = headers.get("content-type", "").partition(";")[0].strip().lower()
    if not any(mime.startswith(t) if t.endswith("/") else mime == t for t in TYPES[kind]):
        return 0
    vary = {v.strip().lower() for v in headers.get("vary", "").split(",")}
    if not vary <= {"", "accept-encoding", "origin"}:
        return 0
    directives = [v.strip().lower().partition("=") for v in headers.get("cache-control", "").split(",")]
    if any(k.strip() in {"no-cache", "private", "no-store"} for k, _, v in directives):
        return 0
    ages = [v for k, _, v in directives if k == "max-age"]
    age = headers.get("age", "0")
    if len(ages) != 1 or not all(s.isascii() and s.isdecimal() and len(s) <= 10 for s in (age, ages[0])):
        return 0
    try:
        dt = parsedate_to_datetime(headers["date"])
        if dt.tzinfo is None or dt.timestamp() > now + 60:
            return 0
        current_age = max(now - dt.timestamp(), float(age) + elapsed)
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return 0
    return max(0.0, min(MAX_AGE, int(ages[0]) - current_age - 1.0))


@dataclass
class Asset:
    response: Any
    headers: dict[str, str]
    expires: float


class Assets:
    """Keep the original Playwright response object so compressed responses follow the same route on reuse."""

    def __init__(self) -> None:
        self.entries: dict[Key, Asset] = {}
        self.size = 0
        self.hits = 0
        self.closed = False

    def get(self, key: Key | None) -> Asset | None:
        saved = self.entries.get(key) if key else None
        if not self.closed and saved and time.monotonic() < saved.expires:
            self.hits += 1
            return saved
        return None

    async def remember(self, key: Key | None, response: Any, start: float) -> bool:
        if not key or self.closed or response.status != 200 or response.url != key[1] or key in self.entries:
            return False
        timestamp = time.monotonic()
        headers = response.headers
        life = lifetime(key[0], headers, time.time(), timestamp - start)
        if not life or len(self.entries) >= MAX_ASSETS:
            return False
        n = len(await response.body())
        if self.closed or not 0 < n <= MAX_RAW or self.size + n > MAX_TOTAL or len(self.entries) >= MAX_ASSETS:
            return False
        if key in self.entries:
            return False
        self.size += n
        self.entries[key] = Asset(response, headers, timestamp + life)
        return True

    async def close(self) -> None:
        self.closed = True
        for saved in self.entries.values():
            with contextlib.suppress(Exception):
                await saved.response.dispose()
        self.entries.clear()
        self.size = 0
