"""FlashDive CLI. All real input is restricted to the local test surface."""

from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

from . import __version__, metrics, runtime


def options() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="flashdive", description="Run a controlled MiniSkydive comparison on local pixels."
    )
    subs = p.add_subparsers(dest="cmd", required=True)
    for name in ("doctor", "train", "bench", "record", "report", "fetch"):
        sub = subs.add_parser(name)
        if name == "report":
            sub.add_argument("directory", type=Path)
            continue
        if name == "fetch":
            sub.add_argument("--model", choices=["qwen2", "owl4"], required=True)
            continue
        sub.add_argument("--browser", help="local Chromium executable")
        if name == "train":
            sub.add_argument("--out", type=Path, default=Path("ridge.npy"))
            continue
        sub.add_argument("--model", choices=["ridge", "qwen2", "owl4"], default="ridge")
        sub.add_argument("--model-dir", type=Path, help="local public VLM snapshot")
        sub.add_argument("--download", action="store_true", help="allow a pinned public VLM download")
        sub.add_argument("--weights", type=Path, help="Ridge weights from train")
        sub.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        sub.add_argument("--threads", type=int, default=3)
        if name == "doctor":
            continue
        sub.add_argument("--output", type=Path, help="new directory, never overwritten")
        sub.add_argument("--seed", type=int, default=2026)
        if name == "bench":
            sub.add_argument("--pairs", type=int, default=6)
            sub.add_argument("--ablate", action="store_true", help="also isolate waiting and pixel reuse")
        else:
            sub.add_argument("--shift", action="store_true", help="rearrange after the first click")
    return p.parse_args(sys.argv[1:] or ["bench"])


def save(file: Path, data: dict) -> None:
    with file.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


async def run(args: argparse.Namespace) -> int:
    from . import bench, models

    if args.cmd == "fetch":
        print(models.checkpoint(args.model, None, True))
        return 0
    if args.cmd == "doctor":
        print(
            "System",
            platform.system(),
            platform.machine(),
            "Python",
            platform.python_version(),
            "logical CPUs",
            os.cpu_count(),
            "target",
            args.device,
        )
        if args.device == "cuda":
            import torch

            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("CUDA with BF16 unavailable. Use --device cpu.")
            print("CUDA", torch.cuda.get_device_name(), "free GiB", round(torch.cuda.mem_get_info()[0] / 2**30, 2))
        elif args.model != "ridge":
            print(
                "CPU FP32. Approximate model parameter memory",
                8.5 if args.model == "qwen2" else 17,
                "GB plus loading and inference buffers.",
            )
    runtime.load()
    if args.cmd != "train":
        if not 1 <= args.threads <= 256:
            raise ValueError("Choose 1 to 256 CPU threads")
        if args.model == "ridge" and (args.download or args.model_dir or args.device != "cpu"):
            raise ValueError("Ridge runs on CPU. Use --model qwen2 or owl4 for a pretrained VLM.")
        if args.model != "ridge" and args.weights:
            raise ValueError("--weights is only for ridge")
        if args.download and args.model_dir:
            raise ValueError("Choose --download or --model-dir")
    recording = args.cmd == "record"
    if recording:
        from .video import Capture, combine, encoder

        encoder()
        args.pairs = 1
        args.ablate = False
    if args.cmd in ("record", "bench"):
        if not 1 <= args.pairs <= 10000:
            raise ValueError("Choose 1 to 10000 pairs")
        path = args.output or Path("outputs") / (args.cmd + "-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        path.mkdir(parents=True, exist_ok=False)
        print("Output", path, flush=True)
    async with bench.surface(args.browser) as page:
        browser = page.context.browser.version
        print("FlashDive", __version__, "| upstream", runtime.REVISION[:12], "verified | Chromium", browser, flush=True)
        if args.cmd == "train":
            model = await models.train(page)
            import numpy as np

            if args.out.suffix != ".npy":
                raise ValueError("Select a new .npy file")
            with args.out.open("xb") as f:
                np.save(f, model.w, allow_pickle=False)
            save(args.out.with_suffix(".info.json"), model.info)
            print(model.info)
            return 0
        if args.model == "ridge":
            model = await models.train(page, args.weights)
        else:
            print("Loading", args.model, args.device, "...", flush=True)
            model = await asyncio.to_thread(
                models.VLM, args.model, args.model_dir, args.device, args.threads, args.download
            )
        print(model.info, flush=True)
        if args.cmd == "doctor":
            row = await bench.run_one(page, model, 31, True, "flash")
            print("End-to-end preflight", row["success"], row["failure"], "receipt", row["review"])
            return 0 if row["success"] else 1
        warm = await bench.run_one(page, model, args.seed - 1, False, "flash")
        print("Warm-up excluded", warm["success"], warm["failure"], flush=True)
        meta = {
            "mode": args.cmd,
            "pairs": args.pairs,
            "ablate": args.ablate,
            "seed": args.seed,
            "shift_only": recording and args.shift,
            "model": model.info,
            "version": __version__,
            "upstream": runtime.REVISION,
            "browser": browser,
            "system": platform.system(),
            "arch": platform.machine(),
            "cpu": platform.processor(),
            "python": platform.python_version(),
            "packages": {k: importlib.metadata.version(k) for k in ["playwright", "numpy", "pillow"]},
            "board_sha256": hashlib.sha256(bench.BOARD.read_bytes()).hexdigest(),
            "arms": bench.ARMS,
            "warmup_ok": warm["success"],
            "warmup_failure": warm["failure"],
        }
        captures = []
        data = path / "rows.jsonl"
        with data.open("x", encoding="utf8", newline="\n") as log:
            for seed, shift, arm in metrics.plan(args.seed, args.pairs, args.ablate):
                capture = Capture() if recording else None
                row = await bench.run_one(page, model, seed, shift or meta["shift_only"], arm, capture)
                print(seed, arm, row["elapsed_ms"], "ms", row["failure"] or "verified", flush=True)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if capture:
                    captures.append(capture)
        meta["rows_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
        save(path / "run.json", meta)
    report = metrics.read(path)
    save(path / "summary.json", report)
    metrics.show(report)
    if recording:
        print("Recorded runs include capture overhead. Use bench for timing.")
        save(path / "capture.json", combine(captures, path / "comparison.mp4"))
    return 0 if report["vs_original"]["flash"]["all"]["n"] else 1


def main() -> int:
    args = options()
    if getattr(args, "device", "cpu") == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false")
    if hasattr(args, "threads"):
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    try:
        if args.cmd == "report":
            metrics.show(metrics.read(args.directory))
            return 0
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        print("Stopped", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__} {exc}", file=sys.stderr)
        if args.cmd != "report":
            print(
                "Check the [bench] install and run python -m playwright install chromium. "
                "For VLM use [vlm] plus torch and torchvision. For recording add [video].",
                file=sys.stderr,
            )
        return 2
