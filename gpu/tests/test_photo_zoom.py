"""A read-only full-image prefix can survive a separate crop. No prediction survives logout."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_photo import picture

from focus import zoom_screen
from photo import Photo


class FullImage:
    shape = (1200, 1920)

    def __getitem__(self, index: tuple) -> object:
        return object()


@pytest.mark.parametrize("failure", ["none", "restore", "crop", "mismatch", "uncached"])
def test_full_image_prefix_after_crop(failure: str) -> None:
    memo = SimpleNamespace(raw=b"frame" if failure != "mismatch" else b"other", edge=992, end=612)
    bank = Mock()
    core = SimpleNamespace(screen_cache=memo if failure != "uncached" else None, kv=Mock())
    core.kv.__getitem__ = Mock(return_value=bank)
    if failure == "restore":
        bank.copy_.side_effect = RuntimeError

    def locate(image: object, prompt: str, edge: int) -> dict:
        if isinstance(image, bytes):
            assert image == b"frame" and edge == 992 and "按钮" in prompt
            return dict(point=[1100, 600], reused_screen=failure not in ("uncached", "mismatch"))
        if failure != "mismatch":
            assert core.screen_cache is None
        if failure == "crop":
            raise RuntimeError
        assert edge == 800
        return dict(point=[380, 430], reused_screen=False)

    backend = SimpleNamespace(core=core, locate=locate)
    if failure in ("restore", "crop"):
        with pytest.raises(RuntimeError):
            zoom_screen(FullImage(), b"frame", "按钮", backend)
    else:
        val = zoom_screen(FullImage(), b"frame", "按钮", backend)
        assert val["passes"] == 2 and val["point"] == [1080, 630]
        assert val["reused_screen"] == (failure == "none")
    if failure in ("mismatch", "uncached"):
        bank.clone.assert_not_called()
        bank.copy_.assert_not_called()
    else:
        bank.copy_.assert_called_once_with(bank.clone.return_value)
        assert core.screen_cache is memo
        assert memo.raw == (None if failure == "restore" else b"frame")


@pytest.mark.asyncio
async def test_prime_only_sent_images(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKY_PRIME_SCREEN", "1")
    p = Photo(asyncio.Event())
    model = SimpleNamespace(ready=True, ask=AsyncMock(return_value={"staged": True}))
    await p.prepare_photo(model)
    model.ask.assert_not_awaited()
    await p.replace(picture())
    await p.prepare_photo(model)
    assert p.prime_ms is not None
    assert model.ask.await_args.args == ("prime_screen",)
    assert model.ask.await_args.kwargs["photo"] is True
    assert "预处理" in (await p.snapshot())["title"]
    await p.replace(picture((800, 600)))
    assert p.prime_ms is None
    assert model.ask.await_args.args == ("forget",)
    await p.stop()
    await p.prepare_photo(model)
    assert model.ask.await_count == 2
    await p.close()
    assert not p.data and not p.model


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_prime_disabled_or_model_not_running(enabled: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKY_PRIME_SCREEN", "1" if enabled else "0")
    p = Photo(asyncio.Event())
    await p.replace(picture())
    model = SimpleNamespace(ready=not enabled, ask=AsyncMock())
    await p.prepare_photo(model)
    assert p.prime_ms is None
    model.ask.assert_not_awaited()
