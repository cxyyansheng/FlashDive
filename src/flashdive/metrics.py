"""Validate every planned attempt before comparing common successes."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def stats(values: list[float]) -> dict:
    s = sorted(values)
    if not s:
        return {"n": 0, "p50": None, "p95": None}

    def percentile(p: float) -> float:
        x = (len(s) - 1) * p
        lo = math.floor(x)
        return round(s[lo] + (x - lo) * (s[math.ceil(x)] - s[lo]), 3)

    return {"n": len(s), "p50": percentile(0.5), "p95": percentile(0.95)}


def plan(seed: int, n: int, ablate: bool) -> list[tuple[int, bool, str]]:
    arms = ["original", "flash"] + (["ready", "reuse"] if ablate else [])
    return [(seed + i, bool(i % 2), arm) for i in range(n) for arm in (arms[::-1] if i % 4 in (1, 2) else arms)]


def verify_row(row: dict) -> None:
    ev = row["events"]
    calls = row["calls"]
    if len(ev) > 3 or not math.isfinite(row["elapsed_ms"]) or row["elapsed_ms"] <= 0:
        raise ValueError("Invalid attempt")
    last = 0.0
    for e in ev:
        if not e["trusted"] or not last < e["at"] <= row["elapsed_ms"] + 20:
            raise ValueError("Invalid browser event")
        last = e["at"]
    if row["success"] != (not row["failure"]):
        raise ValueError("Inconsistent failure")
    if row["success"] and not (
        row["runtime"] == "completed"
        and len(ev) == 3
        and all(e["ok"] for e in ev)
        and row["review"] == row["goal"]
        and len(row["frames"]) == 4
        and len(calls) == 4
        and calls[-1]["stage"] == "review"
        and calls[-1]["output"] == row["goal"]
    ):
        raise ValueError("Missing evidence of completion")
    for j, c in enumerate(calls):
        if c["hit"] and (
            row["arm"] not in ("reuse", "flash")
            or c["stage"] != "locate"
            or not j
            or c["input_sha256"] != calls[j - 1]["input_sha256"]
            or c["output"] != calls[j - 1]["output"]
        ):
            raise ValueError("Invalid cache hit")


def measure(rows: list[dict]) -> dict:
    first = []
    steps = []
    for r in rows:
        prev = 0.0
        for i, e in enumerate(r["events"]):
            if e["ok"]:
                if not i:
                    first.append(e["at"])
                steps.append(e["at"] - prev)
            prev = e["at"]
    return {"first_ms": stats(first), "step_ms": stats(steps), "task_ms": stats([r["elapsed_ms"] for r in rows])}


def compute(rows: list[dict], meta: dict) -> dict:
    expected = plan(meta["seed"], meta["pairs"], meta["ablate"])
    if meta.get("shift_only"):
        expected = [(s, True, a) for s, _, a in expected]
    if not expected or [(r["seed"], r["shift"], r["arm"]) for r in rows] != expected:
        raise ValueError("Incomplete, duplicated or reordered benchmark")
    by_arm = {}
    for r in rows:
        verify_row(r)
        by_arm.setdefault(r["arm"], {})[r["seed"]] = r
    result = {"mode": meta["mode"], "model": meta["model"]["model"], "totals": {}, "vs_original": {}}
    ref = by_arm["original"]
    for arm, m in by_arm.items():
        group = list(m.values())
        events = [e for r in group for e in r["events"]]
        timely = sum(
            e["ok"] and e["at"] - (r["events"][i - 1]["at"] if i else 0) <= 200
            for r in group
            for i, e in enumerate(r["events"])
        )
        result["totals"][arm] = dict(
            attempts=len(m),
            successes=sum(r["success"] for r in group),
            failures=dict(Counter(r["failure"] for r in group if not r["success"])),
            planned=len(m) * 3,
            wrong=sum(not e["ok"] for e in events),
            missing=len(m) * 3 - len(events),
            timely=timely,
            reused=sum(c["hit"] for r in group for c in r["calls"]),
            all_elapsed=stats([r["elapsed_ms"] for r in group]),
        )
        if arm == "original":
            continue
        common = []
        for i, r in m.items():
            if r["task_sha256"] != ref[i]["task_sha256"] or r["goal"] != ref[i]["goal"]:
                raise ValueError("Mismatched tasks")
            if ref[i]["success"] and r["success"]:
                if [c["input_sha256"] for c in r["calls"]] != [c["input_sha256"] for c in ref[i]["calls"]]:
                    raise ValueError("Different model inputs on successful pair")
                common.append(i)
        for subset, ids in (
            ("all", common),
            ("fixed", [i for i in common if not m[i]["shift"]]),
            ("shift", [i for i in common if m[i]["shift"]]),
        ):
            a, b = [measure([d[i] for i in ids]) for d in (ref, m)]
            ratio = {k: round(a[k]["p50"] / b[k]["p50"], 3) if b[k]["p50"] else None for k in b}
            result["vs_original"].setdefault(arm, {})[subset] = dict(n=len(ids), baseline=a, candidate=b, speedup=ratio)
    return result


def read(path: Path) -> dict:
    meta = json.loads((path / "run.json").read_bytes())
    data = (path / "rows.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["rows_sha256"]:
        raise ValueError("Rows checksum mismatch")
    return compute([json.loads(line) for line in data.splitlines()], meta)


def show(report: dict) -> None:
    print(report["model"], report["mode"], "| browser keypad, three inputs + visual review")
    print("arm        solved   wrong   missed  correct<=200ms  reused   all task P50/P95 ms")
    for arm, d in report["totals"].items():
        ok = f"{d['successes']}/{d['attempts']}"
        timely = f"{d['timely']}/{d['planned']}"
        print(
            f"{arm:10} {ok:8} {d['wrong']:<7} {d['missing']:<7} {timely:<15} {d['reused']:<8}",
            d["all_elapsed"]["p50"],
            "/",
            d["all_elapsed"]["p95"],
            d["failures"] or "",
        )
    for arm, v in report["vs_original"].items():
        g = v["all"]
        print(arm, "joint successes", g["n"])
        if not g["n"]:
            continue
        for k, x in g["speedup"].items():
            a, b = g["baseline"][k], g["candidate"][k]
            print(f"  {k:10} P50/P95 {a['p50']}/{a['p95']} -> {b['p50']}/{b['p95']}  {x}x (P50)")
