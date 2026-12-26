"""Conditional speed, unconditional accuracy and cluster bootstrap. All times are milliseconds."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from statistics import median
from typing import Any

from .evidence import Archive, Route, read_json, require

Pair = tuple[Route, Route]
Times = list[tuple[float, float]]


def percentile(values: list[float], p: float) -> float | None:
    """Average the middle pair at p50. For other percentiles take the nearest rank."""
    if not values:
        return None
    if not 0 < p <= 1:
        raise ValueError("Percentile must be in (0, 1]")
    result = median(values) if p == 0.5 else sorted(values)[math.ceil(p * len(values)) - 1]
    return result if math.isfinite(result) else None


def latency(times: Iterable[float]) -> list[float | None]:
    observed = list(times)
    return [percentile(observed, p) for p in (0.5, 0.95)]


def speed(pairs: Times) -> dict[str, Any]:
    if not pairs:
        return {"n": 0, "base": None, "proposed": None, "gain": None, "typical": None, "atLeast3": 0}
    require(min(min(x) for x in pairs) > 0, "A latency ratio requires positive measurements")
    a, b = zip(*pairs, strict=True)
    return {
        "n": len(pairs),
        "base": latency(a),
        "proposed": latency(b),
        "gain": median(a) / median(b),
        "typical": median([x / y for x, y in pairs]),
        "atLeast3": sum(x >= 3 * y for x, y in pairs),
    }


def distribution(rows: list[Route]) -> dict[str, Any]:
    clicks = [ms for row in rows for ms in row.steps if ms is not None]
    task = [r.elapsed for r in rows if r.ok]
    planned = sum(len(row.steps) for row in rows)
    sent = sum(r.sent for r in rows)
    unserved = planned - sent
    blocked = sum(r.sent < len(r.steps) for r in rows)
    return {
        "n": len(rows),
        "ok": len(task),
        "plan": planned,
        "correct": len(clicks),
        "wrong": sent - len(clicks),
        "missed": unserved,
        "failedFirstOrNext": blocked,
        "laterNotReached": unserved - blocked,
        "reviewFailures": sum(not r.ok and r.correct == len(r.steps) for r in rows),
        "within200": sum(t <= 200 for t in clicks),
        "within350": sum(t <= 350 for t in clicks),
        "click": latency(clicks),
        "task": latency(task),
        "timeAllMs": sum(r.elapsed for r in rows),
        "service": latency(clicks + [math.inf] * (planned - len(clicks))),
        "taskService": latency(r.elapsed if r.ok else math.inf for r in rows),
        "reasons": dict(Counter(r.outcome for r in rows if not r.ok)),
    }


def bootstrap(rows: list[Pair], rounds: int = 4000) -> dict[str, Any]:
    """Resample anonymous hosts with replacement. Match the archived analysis' deterministic draws."""
    require(0 < rounds <= 20000, "Use 1 to 20000 rounds")
    by_cluster: dict[int, list[Pair]] = defaultdict(list)
    for pair in rows:
        by_cluster[pair[0].cluster].append(pair)
    clusters = list(by_cluster.values())
    require(bool(clusters), "Cannot resample an empty group")
    seed, n = 105089, len(clusters)
    accuracy, ratios = [], []
    for _ in range(rounds):
        delta = total = 0
        before, after = [], []
        for _ in range(n):
            seed = (1664525 * seed + 1013904223) % 2**32
            for a, b in clusters[seed * n // 2**32]:
                total += 1
                delta += int(b.ok) - int(a.ok)
                if a.ok and b.ok:
                    before.append(a.elapsed)
                    after.append(b.elapsed)
        accuracy.append(100 * delta / total)
        if before:
            ratios.append(median(before) / median(after))
    return {
        "clusters": n,
        "rounds": rounds,
        "validSpeed": len(ratios),
        "speed95": [percentile(ratios, p) for p in (0.025, 0.975)] if ratios else None,
        "points95": [percentile(accuracy, p) for p in (0.025, 0.975)],
    }


def compare(archive: Archive, key: str, rounds: int = 0) -> dict[str, Any]:
    rows = archive.select(key)
    meta = archive.pairs[key]
    left, right = (archive.conditions[meta[k]] for k in ("control", "variant"))
    pairs: Times = []
    first: Times = []
    wide: Times = []
    for a, b in rows:
        if a.ok and b.ok:
            wide.append((a.elapsed, b.elapsed))
        for i, (x, y) in enumerate(zip(a.steps, b.steps, strict=True)):
            if x is not None and y is not None:
                pairs.append((x, y))
                if i == 0:
                    first.append((x, y))
    base = distribution([r[0] for r in rows])
    trial = distribution([r[1] for r in rows])
    result = {
        "key": key,
        "model": left["model"],
        "n": len(rows),
        "precision": [left["precision"], right["precision"]],
        "control": base,
        "candidate": trial,
        "delta": 100 * (trial["ok"] - base["ok"]) / len(rows),
        "lost": [a.ordinal for a, b in rows if a.ok and not b.ok],
        "gained": [a.ordinal for a, b in rows if not a.ok and b.ok],
        "first": speed(first),
        "steps": speed(pairs),
        "full": speed(wide),
    }
    for name, attr in [("first_chunk", "first_chunk"), ("first_stream", "first_stream"), ("final_review", "review")]:
        obs = [(getattr(a, attr), getattr(b, attr)) for a, b in rows if attr != "review" or (a.ok and b.ok)]
        result[name] = speed([(x, y) for x, y in obs if x and y])
    if rounds:
        result["ci"] = bootstrap(rows, rounds)
    return result


def mtp(archive: Archive) -> dict[str, Any]:
    data = read_json("mtp", archive.root)
    off, on = data["control"]
    require(off["level"] == 0 and on["level"] == 1, "Missing MTP arm")
    require(not off["aggregate"]["draft_tokens"] and not off["aggregate"]["accepted_tokens"], "Invalid control")
    for item in (off, on):
        for field in ("draft_tokens", "accepted_tokens", "generated_tokens", "prompt_tokens"):
            require(sum(p[field] for p in item["phases"].values()) == item["aggregate"][field], "Counter drift")
        require(all(0 <= p["accepted_tokens"] <= p["draft_tokens"] for p in item["phases"].values()), "Bad counters")
    d, k = on["aggregate"]["draft_tokens"], on["aggregate"]["accepted_tokens"]
    require(0 < k <= d, "No accepted native proposals")
    images = data["images"]
    common = [r for r in images if r["off_ok"] and r["on_ok"]]
    return {
        "drafted": d,
        "accepted": k,
        "acceptance": 100 * k / d,
        "includes_warmup": True,
        "images": len({r["screen"] for r in images}),
        "questions": len(images),
        "ok": [sum(r[key] for r in images) for key in ("off_ok", "on_ok")],
        "coordinates_changed": sum(r["moved"] for r in images),
        "all": speed([(r["off_ms"], r["on_ms"]) for r in images]),
        "joint": speed([(r["off_ms"], r["on_ms"]) for r in common]),
        "phases": on["phases"],
    }
