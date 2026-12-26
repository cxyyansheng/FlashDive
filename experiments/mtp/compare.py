"""Print matched vLLM commands or verify two local Prometheus snapshots. No model is started."""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import sys
from pathlib import Path

NAME = "Qwen3.6-35B-A3B-FP8"
ALLOW = {
    "spec_decode_num_drafts": "draft_steps",
    "spec_decode_num_draft_tokens": "draft_tokens",
    "spec_decode_num_accepted_tokens": "accepted_tokens",
    "generation_tokens": "generated_tokens",
    "prompt_tokens": "prompt_tokens",
    "prefix_cache_queries": "prefix_queries",
    "prefix_cache_hits": "prefix_hits",
}
STATS = ("draft_tokens", "accepted_tokens")


def command(mode: str, folder: Path) -> list[str]:
    """Keep the two measurement arms identical except for the proposal and graph lengths."""
    if mode not in {"off", "on"}:
        raise ValueError("Choose off or on")
    if not folder.is_absolute() or folder.name != NAME:
        raise ValueError(f"Give an absolute path ending in {NAME}")
    count = int(mode == "on")
    args = [
        "vllm",
        "serve",
        str(folder),
        "--served-model-name",
        NAME,
        "--host",
        "127.0.0.1",
        "--port",
        "18234",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.943",
        "--load-format",
        "safetensors",
        "--enable-prefix-caching",
        "--limit-mm-per-prompt",
        json.dumps({"image": 12, "video": 0}),
        "--max-num-seqs",
        "1",
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": False}),
        "--mm-processor-kwargs",
        json.dumps({"max_pixels": 2097152}),
        "--mm-processor-cache-gb",
        "0",
        "--skip-mm-profiling",
        "--max-num-batched-tokens",
        "4096",
        "--generation-config",
        "vllm",
        "--compilation-config",
        json.dumps({"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1 + count]}),
        "--disable-uvicorn-access-log",
    ]
    if count:
        args += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 1})]
    return args


def counters(raw: str) -> dict[str, int]:
    """Allow-list scalar counters. Never persist or print metric labels."""
    result = {}
    for name, field in ALLOW.items():
        pattern = re.compile(r"^vllm:" + name + r"_total(?:\{[^}]*\})?\s+(\S+)(?:\s+\d+)?$")
        rows = [float(m[1]) for line in raw.splitlines() if (m := pattern.match(line))]
        if any(not math.isfinite(x) or not x.is_integer() or x < 0 or x > 2**53 for x in rows):
            raise ValueError("Invalid counter")
        if rows:
            result[field] = sum(int(x) for x in rows)
    return result


def delta(mode: str, before: dict[str, int], after: dict[str, int]) -> dict:
    if mode not in {"off", "on"}:
        raise ValueError("Choose off or on")
    if set(before) != set(after) or not {"generated_tokens", "prompt_tokens"}.issubset(after):
        raise ValueError("Need the same complete set of counters before and after the phase")
    counts = {key: after[key] - before[key] for key in after}
    if min(counts.values()) < 0 or counts["generated_tokens"] == 0:
        raise ValueError("Counters reset or no output generated")
    drafted, accepted = (counts.get(k, 0) for k in STATS)
    present = [key in counts for key in STATS]
    if any(present) != all(present) or accepted > drafted:
        raise ValueError("Inconsistent MTP counters")
    if mode == "off" and (drafted or accepted or counts.get("draft_steps")):
        raise ValueError("Control has speculative traffic")
    if mode == "on" and not drafted:
        raise ValueError("No evidence of active MTP")
    return {
        "mode": mode,
        "counts": counts,
        "has_spec_counters": all(present),
        "acceptance_pct": 100 * accepted / drafted if drafted else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    serve = sub.add_parser("plan", help="Print a POSIX shell command, without running it")
    serve.add_argument("folder", type=Path)
    phase = sub.add_parser("delta", help="Compare two local metrics files from one server process")
    phase.add_argument("before", type=Path)
    phase.add_argument("after", type=Path)
    for part in (serve, phase):
        part.add_argument("--mode", choices=("off", "on"), required=True)
    args = parser.parse_args()
    try:
        if args.operation == "plan":
            print("HF_HUB_OFFLINE=1 " + shlex.join(command(args.mode, args.folder)))
        else:
            values = [counters(path.read_text(encoding="utf-8")) for path in (args.before, args.after)]
            print(json.dumps(delta(args.mode, *values), indent=2, allow_nan=False))
    except (ValueError, OSError, OverflowError) as e:
        print(
            str(e) if isinstance(e, ValueError) and not isinstance(e, UnicodeError) else "Cannot read metrics",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
