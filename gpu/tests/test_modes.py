"""Both MiniSkydive modes require an isolated, model-backed session."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import mini_live
import start


@pytest.fixture()
def sandbox(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(mini_live, "check_install", lambda: None)
    monkeypatch.setattr(start, "ROOT", tmp_path)
    (tmp_path / "bgr_jpeg.so").touch()
    for key in ("SKY_MINI_REVIEW", "SKY_DIRECT_CAPTURE", "SKY_LIVE_FP8"):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("SKY_MODEL", str(tmp_path))
    monkeypatch.delenv("SKY_VISION_ENGINE", raising=False)


@pytest.mark.parametrize("flag", ["--control-review", "--mini-live"])
def test_review_mode_sets_flags(flag: str, sandbox: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["start.py", flag, "--once", "点「文件」"])
    args = start.options()
    assert args.preload and args.turbo and args.checked_vision and args.vision and args.mini_live
    assert args.control_review is (flag == "--control-review")


@pytest.mark.parametrize(
    "extra",
    [
        ["--mini-live"],
        ["--no-model"],
        ["--headed"],
        ["--practice"],
        ["--auto-intent"],
        ["--url", "https://unlisted.invalid/"],
        ["--workspace", "--once", "点「文件」"],
    ],
)
def test_control_review_fails_closed(extra: list[str], sandbox: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["start.py", "--control-review", *extra])
    with pytest.raises(SystemExit) as status:
        start.options()
    assert status.value.code == 2
