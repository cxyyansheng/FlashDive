"""Entry points for the dependency-free, CPU-only tools."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .evidence import Archive, read_json
from .metrics import compare, mtp
from .reader import EXAMPLE, run


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="desktop-lab", description="Offline desktop experiments. No GPU, network, or real clicks."
    )
    commands = p.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run a guarded in-memory reader")
    demo.add_argument("instruction", nargs="?", default=EXAMPLE)
    demo.add_argument("--event", choices=["stop", "change", "refresh", "none"], default="none")
    demo.add_argument("--json", action="store_true")
    commands.add_parser("list", help="List matched comparisons")
    commands.add_parser("verify", help="Check evidence integrity, paired denominators, and counters")
    commands.add_parser("arena", help="Official score and response summary")
    commands.add_parser("mtp", help="Qwen native proposal and acceptance counters")
    commands.add_parser("vision", help="Pixel-only benchmark summaries")
    r = commands.add_parser("report", help="Recompute measured performance")
    r.add_argument("key", nargs="?", default="owl8-three")
    r.add_argument("--json", action="store_true")
    r.add_argument("--bootstrap", action="store_true", help="4,000 paired resamples by site or practice case")
    q = commands.add_parser("preview", help="Save a standalone HTML preview. Does not open a browser.")
    q.add_argument("path", nargs="?", type=Path, default=Path("preview.html"))
    return p


def render(data: dict) -> str:
    side, trial = data["control"], data["candidate"]
    out = [
        f"{data['key']}  |  {data['model']}  |  {' -> '.join(data['precision'])}  |  RTX 6000D",
        f"Completed {side['ok']} -> {trial['ok']} of {side['n']} ({data['delta']:+.2f} pp)",
        f"Correct within 200 ms {side['within200']} -> {trial['within200']} of {side['plan']} planned steps",
    ]
    for k, label in (("first", "First correct step"), ("steps", "Correct clicks"), ("full", "Task incl. review")):
        v = data[k]
        if not v["n"]:
            out.append(f"{label:<22} no joint success")
            continue
        x, y = v["base"], v["proposed"]
        out.append(f"{label:<22} n={v['n']:<4} {x[0]:.1f}/{x[1]:.1f} -> {y[0]:.1f}/{y[1]:.1f} ms  {v['gain']:.2f}x")
    if "ci" in data:
        out.append("Bootstrap 95% intervals " + json.dumps(data["ci"]))
    for label, row in (("Control", side), ("Variant", trial)):
        out.append(
            f"{label}  correct={row['correct']} wrong={row['wrong']} unserved={row['missed']} "
            f"post-step failures={row['reviewFailures']}"
        )
    out.append("P50/P95 on matched successes only. Unserved steps remain in the totals. See docs/MEASUREMENT.md.")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        if args.command == "demo":
            result = run(args.instruction, args.event)
            if args.json:
                print(json.dumps(result))
            else:
                print("CPU simulation | in-memory reader | no desktop actions or model timings")
                for e in result["events"]:
                    print(f"g{e['generation']} f{e['frame']}  {e['op']:<14} {e['action']}")
                print(
                    result["state"], "verified=" + str(result["verified"]), "commits=" + str(len(result["committed"]))
                )
            return 0 if result["state"] in ("complete", "stopped") else 2
        archive = Archive()
        if args.command == "list":
            for k, v in archive.pairs.items():
                print(f"{k:<24} {v['size']:>2}B  n={v['n']:<4} {v['title']}")
        elif args.command == "report":
            report = compare(archive, args.key, 4000 if args.bootstrap else 0)
            print(json.dumps(report, allow_nan=False, indent=2) if args.json else render(report))
        elif args.command == "verify":
            for key in archive.pairs:
                compare(archive, key)
            m = mtp(archive)
            print(
                f"PASS {len(archive.pairs)} comparisons, {sum(map(len, archive.series.values()))} task measurements, "
                f"{m['accepted']}/{m['drafted']} accepted drafts, {len(read_json('arena'))} Arena episodes"
            )
        elif args.command == "preview":
            from .preview import build

            document = build(archive)
            with args.path.open("x", encoding="utf-8", newline="\n") as f:
                f.write(document)
            print("Saved", args.path)
        else:
            data = mtp(archive) if args.command == "mtp" else read_json(args.command)
            print(json.dumps(data, allow_nan=False, indent=2))
        return 0
    except (OSError, ValueError) as e:
        print(e, file=sys.stderr)
        return 2
