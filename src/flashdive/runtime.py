"""Load the checked, unmodified upstream modules and construct a bounded text-only session."""

from __future__ import annotations

import hashlib
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).resolve().parent / "_upstream"
MANIFEST = "44756afd8de6d78989a0f7db0c19970bc65d4b780a7e7033a90fdbac1996bc68"
REVISION = "19013b5915ab38c379f2b08d48a160fa17e654bd"


def verify() -> int:
    raw = (SOURCE / "source.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Upstream manifest changed. Reinstall from a clean FlashDive archive.")
    meta = json.loads(raw)
    if meta["revision"] != REVISION:
        raise ValueError("Unexpected MiniSkydive revision")
    for name, expected in meta["sha256"].items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Upstream mismatch in {name}")
    return len(meta["sha256"])


def load() -> None:
    verify()
    src = SOURCE / "src"
    for name, module in list(sys.modules.items()):
        if name == "skydive_agent" or name.startswith("skydive_agent."):
            if not Path(getattr(module, "__file__", "") or ".").resolve().is_relative_to(src):
                raise RuntimeError("A different skydive_agent is loaded. Use a fresh Python process.")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from skydive_agent.agent.runtime import SkyDiveRuntime

    if not hasattr(SkyDiveRuntime, "submit_text"):
        raise RuntimeError("Missing upstream text runtime")


def build(folder: str, adapter: Any, settle: bool) -> Any:
    from skydive_agent import config
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.audio.asr import MockASR

    cfg = config.AppConfig()
    original = tomllib.loads((SOURCE / "config.toml").read_text(encoding="utf-8"))
    for name in ("agent", "context"):
        config._apply_section(getattr(cfg, name), original[name])
    # Same isolation, timeouts and terminal review on every arm. Never read a user config.
    cfg.agent.device_target = "linux"
    cfg.agent.allow_slow_bash = False
    cfg.agent.auto_capture_screen = False
    cfg.agent.proactive_screen_watch = False
    cfg.agent.early_action_on_partial = False
    cfg.agent.max_steps_per_task = 5
    cfg.agent.fast_burst_max_steps = 4
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.context.prefill_on_rollover = False
    cfg.context.runs_dir = folder
    cfg.vad.backend = "energy"
    if cfg.agent.post_action_settle_ms != 180 or cfg.agent.reflect_mode != "always" or cfg.agent.dry_run:
        raise RuntimeError("Unexpected upstream timing or reflection policy")
    if not settle:
        cfg.agent.post_action_settle_ms = 0
    return SkyDiveRuntime(
        cfg,
        llm=adapter,
        executor=adapter,
        asr=MockASR(),
        frame_provider=adapter.static,
        fresh_frame_provider=adapter.fresh,
    )
