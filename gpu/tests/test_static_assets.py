"""A cached object must be the exact same anonymous, unexpired static request within this window."""

from __future__ import annotations

import asyncio
import time
from email.utils import formatdate

import pytest

from static_assets import MAX_AGE, MAX_ASSETS, MAX_RAW, MAX_TOTAL, Assets, lifetime, request_key
from workspace import Workspace

URL = "https://docs.example.org/_themes/site.css?version=1"
NOW = 1797958955
BASE = {"date": formatdate(NOW, usegmt=True), "content-type": "text/css", "cache-control": "public, max-age=120"}


@pytest.mark.parametrize("kind", ["document", "script", "xhr", "stylesheetx"])
def test_document_not_eligible(kind: str) -> None:
    assert request_key(kind, URL, {}) is None
    assert lifetime(kind, BASE, NOW, 0) == 0


@pytest.mark.parametrize(
    "field",
    ["cookie", "authorization", "range", "if-modified-since", "if-none-match", "cache-control", "pragma"],
)
def test_request_filter(field: str) -> None:
    assert request_key("stylesheet", URL, {field: "example"}) is None


@pytest.mark.parametrize(
    "headers",
    [
        {"cache-control": "max-age=3600, no-cache"},
        {"cache-control": "private, max-age=3600"},
        {"cache-control": "no-store, max-age=3600"},
        {"cache-control": "public, max-age=0"},
        {"cache-control": "max-age=5, max-age=3600"},
        {"cache-control": "s-maxage=3600"},
        {"cache-control": "public"},
        {"date": "not a date"},
        {"date": formatdate(NOW + 61, usegmt=True)},
        {"content-type": "text/html"},
        {"vary": "*"},
        {"vary": "Cookie"},
        {"set-cookie": "placeholder"},
        {"age": "122"},
        {"age": "NaN"},
    ],
)
def test_response_filter(headers: dict[str, str]) -> None:
    assert not lifetime("stylesheet", BASE | headers, NOW, 0)


def test_max_age_and_response_age() -> None:
    assert lifetime("stylesheet", BASE, NOW, 0) == MAX_AGE
    assert lifetime("stylesheet", BASE, NOW + 110, 0) == 9
    assert lifetime("stylesheet", BASE | {"age": "100", "vary": "Accept-Encoding"}, NOW, 1) == 18


class Response:
    def __init__(self) -> None:
        self.headers = BASE | {"date": formatdate(usegmt=True)}
        self.url = URL
        self.status = 200
        self.n = 293
        self.closed = False

    async def body(self) -> bytes:
        return b" " * self.n

    async def dispose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_ownership_and_expiry() -> None:
    cache = Assets()
    response = Response()
    key = request_key("stylesheet", URL, {"accept-encoding": "gzip"})
    assert key is not None
    assert await cache.remember(key, response, time.monotonic())
    assert not await cache.remember(key, Response(), time.monotonic())
    assert not Assets().get(key)
    assert not cache.get(request_key("stylesheet", URL, {"accept-encoding": "br"}))
    assert not cache.get(request_key("stylesheet", URL + "2", {"accept-encoding": "gzip"}))
    assert not cache.get(request_key("stylesheet", URL, {"origin": "other", "accept-encoding": "gzip"}))
    assert cache.get(key).response is response
    cache.entries[key].expires = time.monotonic() - 0.1
    assert not cache.get(key)
    await cache.close()
    assert not cache.get(key) and response.closed and cache.size == 0
    assert not await cache.remember(key, Response(), time.monotonic())


@pytest.mark.asyncio
async def test_size_and_identity() -> None:
    cache = Assets()
    key = request_key("stylesheet", URL, {})
    r = Response()
    r.status = 302
    assert not await cache.remember(key, r, time.monotonic())
    r.status = 200
    r.url = URL + "2"
    assert not await cache.remember(key, r, time.monotonic())
    r.url = URL
    r.n = MAX_RAW + 1
    assert not await cache.remember(key, r, time.monotonic())
    r.n = 10
    cache.size = MAX_TOTAL - 3
    assert not await cache.remember(key, r, time.monotonic())
    cache.size = 0
    for i in range(MAX_ASSETS):
        r = Response()
        r.url = URL + str(i)
        assert await cache.remember(request_key("stylesheet", r.url, {}), r, time.monotonic())
    assert not await cache.remember(key, Response(), time.monotonic())
    await cache.close()


def test_isolated_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKY_STATIC_ASSETS", "1")
    w = Workspace(None, "zh_CN", asyncio.Event())
    assert w.target.assets is None
    assert w.build("sphinx").assets is not None
    monkeypatch.setenv("SKY_STATIC_ASSETS", "0")
    assert w.build("sphinx").assets is None
