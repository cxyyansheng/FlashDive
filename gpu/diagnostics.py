"""Check setup without opening a session, running a model or printing environment secrets."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def find(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ValueError, ImportError):
        return False


def main() -> int:
    issues: list[str] = []

    def check(name: str, present: bool) -> None:
        print(("通过　" if present else "缺少　") + name)
        if not present:
            issues.append(name)

    if sys.argv[1:] not in ([], ["--mini-live"]):
        print("用法　bash gpu/start.sh --check [--mini-live]")
        return 2
    print("本次只检查文件和依赖，不加载模型。")
    for ui in ("playwright", "PIL", "uvicorn", "starlette", "Xlib"):
        check("控制面板　" + ui, find(ui))

    chrome = os.environ.get("SKY_CHROME")
    if not chrome and find("playwright"):
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            chrome = p.chromium.executable_path
    check("隔离浏览器", bool(chrome and shutil.which(chrome)))

    prefix = Path("/usr")
    for binary in ("dbus-run-session", "dbus-daemon", "Xvfb", "xauth"):
        check("原生窗口　" + binary, bool(shutil.which(binary)))
    check("原生窗口　dbus-fast", find("dbus_fast"))
    check("原生窗口　AT-SPI", (prefix / "share/defaults/at-spi2/accessibility.conf").is_file())
    check("回执模块　receipt.so", (ROOT / "receipt.so").is_file())
    for label, library in (("快速采屏", "bgr_jpeg.so"), ("局部位移", "patch_match.so")):
        try:
            import ctypes

            ctypes.CDLL(str(ROOT / library))
            linked = True
        except OSError:
            linked = False
        check(label + "　" + library, linked)
    if "--mini-live" in sys.argv:
        try:
            from mini_live import check_install

            check_install()
            from skydive_agent.agent.prompts import SHARED_SYSTEM_PROMPT

            available = bool(SHARED_SYSTEM_PROMPT)
        except Exception:
            available = False
        check("MiniSkydive 运行时和复核依赖", available)
    for app in ("mate-calc", "mousepad", "gucharmap", "xarchiver", "engrampa"):
        check("应用　" + app, os.access(prefix / "bin" / app, os.X_OK))

    binary = os.environ.get("SKY_PYTHON", sys.executable)
    try:
        probe = (
            "import importlib.metadata as meta,json;"
            "print(json.dumps({p:meta.version(p) for p in "
            "['torch','torchvision','transformers','safetensors','Pillow','numpy']}))"
        )
        versions = json.loads(
            subprocess.run([binary, "-c", probe], check=True, timeout=12, capture_output=True, text=True).stdout
        )
    except (subprocess.SubprocessError, OSError, ValueError):
        versions = {}
    check("推理进程的 Python 包", bool(versions))
    if versions:
        print("　　" + "，".join(f"{k} {v}" for k, v in versions.items()))
        if versions["transformers"] != "4.57.6" or not versions["torch"].startswith("2.8.0"):
            print("提示　加速器只在 torch 2.8.0 及 transformers 4.57.6 上测试过。")
    directory = Path(os.environ.get("SKY_MODEL") or "_no_model_")
    check("模型配置", (directory / "config.json").is_file())
    check("模型权重文件", any(directory.glob("*.safetensors")))
    head = os.environ.get("SKY_PROPOSAL")
    plan = os.environ.get("SKY_BRANCH_PLAN")
    if head:
        check("坐标草稿头", Path(head).is_file())
    if plan:
        check("并行分支表", Path(plan).is_file())
    if not head or not plan:
        print("提示　未开启树形草稿。可使用标准生成或线性验证。")
    if issues:
        print(f"缺少 {len(issues)} 项。可分别按部署说明补齐。")
        return 1
    print("依赖检查通过。用 bash gpu/start.sh --no-model --self-test 测试界面。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
