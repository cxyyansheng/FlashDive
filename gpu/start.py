"""Local entry point. No broad desktop permissions or external model APIs are required."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
from pathlib import Path

from assistant_engine import Assistant
from browser_surface import Browser
from model_client import LocalModel
from policy import NoAction

ROOT = Path(__file__).resolve().parent
SAMPLE = "打开“阅读设置”，然后点“大号字体”，最后点“夜间模式”"


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MiniSkydive 桌面助手")
    p.add_argument("--workspace", action="store_true", help="开启面板中的独立应用切换")
    p.add_argument("--practice", action="store_true", help="打开隔离的动态视觉练习窗口")
    p.add_argument("--app", choices=["mousepad", "gucharmap", "xarchiver", "engrampa", "calculator"])
    p.add_argument("--language", choices=["zh_CN", "en"], default="zh_CN")
    p.add_argument("--chrome", default=os.environ.get("SKY_CHROME"))
    p.add_argument("--url", default="", help="指定只读 HTTPS 文档入口。默认打开内置的离线阅读器")
    p.add_argument("--model", type=Path, default=os.environ.get("SKY_MODEL"))
    p.add_argument("--model-python", default=os.environ.get("SKY_PYTHON", sys.executable))
    p.add_argument("--no-model", action="store_true", help="仅按可见原文操作，不启动推理进程")
    p.add_argument("--vision", action="store_true", help="视觉建议模式。每步确认后再执行")
    p.add_argument("--checked-vision", action="store_true", help="截图定位且原文唯一、落点正确时自动点击")
    p.add_argument("--auto-intent", action="store_true", help="允许语义双检通过时自动操作，仅限内置阅读器")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--mini-live", action="store_true", help="由模型定位截图，MiniSkydive 执行带引号的点击并复核")
    source.add_argument(
        "--control-review", action="store_true", help="按唯一控件原文定位，MiniSkydive 执行并由模型复核"
    )
    p.add_argument("--review-ready", action="store_true", help="预热 MiniSkydive，按需在面板中启用")
    p.add_argument("--turbo", action="store_true", help="独立采屏，提前准备视觉和解码计算图")
    p.add_argument("--precision", choices=["auto", "bf16", "fp8"], help="实时图推理精度，默认自动检测")
    p.add_argument("--preload", action="store_true", help="进入交互前加载模型")
    p.add_argument("--headed", action="store_true", help="可见浏览器窗口，需要图形桌面")
    p.add_argument("--port", default=18760, type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--cli", action="store_true", help="在当前终端输入指令")
    mode.add_argument("--once", metavar="COMMAND", help="执行一条指令，打印结果后退出")
    mode.add_argument("--self-test", action="store_true", help="验证离线窗口、连续操作、停止和拒点")
    mode.add_argument("--verify-device", action="store_true", help="在隔离阅读器和练习窗口测本机性能，输出 JSON 后退出")
    args = p.parse_args()
    if args.verify_device:
        if any((args.url, args.app, args.headed, args.practice, args.no_model, args.auto_intent, args.control_review)):
            p.error("--verify-device 只支持内置离线窗口和本地模型")
        args.workspace = True
        args.mini_live = True
    args.mini_live = args.mini_live or args.control_review
    if args.review_ready and (not args.workspace or args.no_model):
        p.error("--review-ready 需要带模型的 --workspace")
    if args.mini_live or args.review_ready:
        from mini_live import check_install

        check_install()
        args.turbo = True
        args.checked_vision = args.checked_vision or args.mini_live
        os.environ["SKY_MINI_REVIEW"] = "1"
    if args.precision:
        if not args.turbo:
            p.error("--precision 需要 --turbo、--mini-live、--control-review 或 --review-ready")
        os.environ["SKY_LIVE_PRECISION"] = args.precision
    if args.turbo:
        if args.headed or args.no_model or args.practice or args.self_test:
            p.error("--turbo 只支持模型驱动的隔离窗口")
        if not (ROOT / "bgr_jpeg.so").is_file():
            p.error("缺少快速采屏模块，请在程序目录运行 bash build.sh 或先使用 --workspace --preload")
        if os.environ.get("SKY_VISION_ENGINE") == "reference":
            p.error("--turbo 需要启用图推理后端")
        args.preload = True
        os.environ["SKY_LIVE_FP8"] = "1"
        os.environ["SKY_DIRECT_CAPTURE"] = "1"
    if args.checked_vision:
        from workspace import PAGES

        if args.auto_intent or args.practice or args.headed or (args.url and args.url not in PAGES.values()):
            p.error("--checked-vision 只支持内置阅读器、预设文档和隔离的应用")
        args.vision = True
    if args.workspace and any(
        [args.url, args.app, args.self_test, args.headed, args.auto_intent, args.once is not None, args.cli]
    ):
        p.error("--workspace 只用于交互式控制面板，请单独使用")
    if args.practice and any([args.workspace, args.auto_intent, args.url, args.headed, args.app, args.self_test]):
        p.error("--practice 需要独立的练习窗口")
    if args.app and (args.url or args.self_test or args.headed):
        p.error("原生应用使用独立显示器，不能与网页、可见浏览器或自检选项一起使用")
    if args.auto_intent and (args.url or args.app):
        p.error("--auto-intent 只允许用于内置离线页面")
    if args.self_test and (args.url or args.vision):
        p.error("请单独执行 --self-test")
    if args.no_model:
        args.model = None
    if (args.vision or args.auto_intent or args.preload or args.practice) and not args.model:
        p.error("请用 --model 或 SKY_MODEL 指定本地模型目录")
    if not 1024 <= args.port <= 65535:
        p.error("端口范围为 1024 至 65535")
    return args


def print_step(data: dict) -> None:
    if data["state"] == "已核验":
        elapsed = data.get("click_ms", data.get("operation_ms"))
        print(f"{data['step']}/{data['count']}  {data['name']}  ·  {data['route']}  ·  {elapsed} ms")


async def confirm(data: dict) -> bool:
    if not sys.stdin.isatty():
        return False
    answer = input(f"建议点击「{data['name']}」 {data['xy']}，输入 y 确认，直接回车取消 > ")
    return answer.strip().lower() == "y"


async def self_test(agent: Assistant) -> None:
    async def refuse(_: dict) -> bool:
        return False

    ok = await agent.run(SAMPLE, refuse, print_step)
    if ok["state"] != "已完成" or [s["receipt"] for s in ok["steps"]] != ["阅读设置", "大号字体", "夜间模式"]:
        raise RuntimeError("连续操作未通过")
    if not all(s["trusted"] and s["changed"] for s in ok["steps"]):
        raise RuntimeError("真实点击或界面复核未通过")
    # This assertion is confined to the offline fixture. It never selects a target for the controller.
    if not await agent.surface.page.evaluate(
        """() => {
            const buttons = [...document.querySelectorAll('button[aria-pressed="true"]')];
            return buttons.map(b => b.textContent).join('|') === '大号字体|夜间模式'
                && document.documentElement.matches('.large.night');
        }"""
    ):
        raise RuntimeError("阅读器最终状态未通过复核")
    for cmd in ("请点“没有这样的按钮”", "打开“常见问题”然后删除文件"):
        miss = await agent.run(cmd, refuse, print_step)
        if miss["state"] != "已停止" or miss["steps"]:
            raise RuntimeError("拒点未通过")

    def interrupt(data: dict) -> None:
        if data["state"] == "已核验":
            agent.cancel.set()

    stopped = await agent.run("点“常见问题”然后打开“操作示例”", refuse, interrupt)
    if len(stopped["steps"]) != 1 or stopped["state"] != "已停止":
        raise RuntimeError("中途停止未通过")
    if await agent.surface.page.locator("nav button[aria-current=page]").text_content() != "常见问题":
        raise RuntimeError("停止后阅读器不在预期页面")
    print("自检通过　连续点击 3 次，复核大号字体和夜间模式，拒点 2 次，第 1 次回执后停止，未发送下一步。", flush=True)


async def main(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    stats: dict = {}
    stop = asyncio.Event()
    if args.practice:
        from practice import Practice

        surface = Practice(stop)
    elif args.workspace:
        from workspace import Workspace

        surface = Workspace(args.chrome, args.language, stop, with_model=bool(args.model))
    elif args.app:
        from native_surface import Native

        surface = Native(args.app, args.language, stop)
    else:
        surface = Browser(args.url, args.chrome, args.headed, stop)
    client_type = LocalModel
    assistant_type = Assistant
    fast_size = "32" if os.environ.get("SKY_EARLY32") == "1" else "8" if os.environ.get("SKY_EARLY8") == "1" else ""
    if fast_size and args.model:
        from checked_pointer import CheckedPointer, worker_client

        expected = f"GUI-Owl-1.5-{fast_size}B-Instruct"
        if Path(args.model).name != expected:
            raise RuntimeError(f"The early proposal head requires {expected}")
        client_type = worker_client()
        assistant_type = CheckedPointer
    model = client_type(args.model_python, args.model)
    agent = assistant_type(surface, model, args.vision, args.auto_intent)
    if args.checked_vision and isinstance(surface, Browser):
        surface.verified_points = True
    if fast_size == "8" and args.model and os.environ.get("SKY_MULTI_TRIAL") == "1":
        agent.candidate_limit = 3
    agent.checked_vision = args.checked_vision
    agent.control_first = args.control_review
    agent.mini_live = args.mini_live or args.review_ready
    agent.stage_review = agent.mini_live and os.environ.get("SKY_OVERLAP", "1") == "1"
    try:
        await surface.start()
        if args.preload:
            await model.start()
            if args.turbo:
                system = ""
                if agent.mini_live:
                    from skydive_agent.agent.prompts import SHARED_SYSTEM_PROMPT

                    system = SHARED_SYSTEM_PROMPT
                stats = await model.ask("warm", system=system)
                if agent.mini_live:
                    print(f"MiniSkydive 已就绪　复用公共系统提示 {stats['cached_system']} tokens", file=sys.stderr)
                print(
                    f"截图加速已就绪　{stats['precision']}，图像规格 {stats['grids']} 种，"
                    f"预热 {stats['ms'] / 1000:.1f} 秒，显存分配 / 预留峰值 "
                    f"{stats['memory_mib']} / {stats['reserved_mib']} MiB",
                    file=sys.stderr,
                    flush=True,
                )
            if args.practice:
                await model.ask("prepare", goal="Click the blue square.", edge=surface.edge)
        if args.verify_device:
            from device_check import verify

            with contextlib.redirect_stdout(sys.stderr):
                report = await verify(agent, stats, started)
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
            return int(not report["functional_ok"])
        if args.self_test:
            await self_test(agent)
        elif args.once is not None:
            with contextlib.redirect_stdout(sys.stderr):
                val = await agent.run(args.once, confirm, lambda _: None)
            print(json.dumps(val, ensure_ascii=False, indent=2))
            return int(val["state"] != "已完成")
        elif args.cli:
            print("输入指令。输入 /home 回到首页，/quit 退出，Ctrl+C 中止。", flush=True)
            while True:
                view = await surface.snapshot()
                print("当前页面　" + view["title"])
                print("可见选项　" + "　".join(v["name"][:40] for v in view["items"][:26]))
                try:
                    text = input("指令 > ").strip()
                except EOFError:
                    break
                if text in ("/quit", "/exit"):
                    break
                if text == "/home":
                    await surface.home()
                    continue
                if text:
                    val = await agent.run(text, confirm, print_step)
                    print(val["state"], val.get("message", ""))
        else:
            from control import serve

            await serve(agent, args.port)
    finally:
        stop.set()
        with contextlib.suppress(Exception):
            await surface.close()
        await model.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main(options())))
    except KeyboardInterrupt:
        print("\n桌面助手已停止")
    except NoAction as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
