"""Descriptive time accounting for joint completions. No inference, fabricated timings or changes to scoring."""

from __future__ import annotations

import json
from statistics import median

from desktop_lab.evidence import Archive, require
from desktop_lab.metrics import Pair, latency

if __package__:
    from .host_holdout import holdout
else:
    from host_holdout import holdout


def analyze(rows: list[Pair]) -> dict:
    joint = [(a, b) for a, b in rows if a.ok and b.ok]
    require(bool(joint), "No joint completion")
    require(
        all(b.review is not None and all(t is not None for t in b.steps) for _, b in joint),
        "Incomplete timing evidence",
    )
    reference = [a.elapsed for a, _ in joint]
    total = [b.elapsed for _, b in joint]
    last = [b.review for _, b in joint]
    clicks = [sum(b.steps) for _, b in joint]
    rest = [t - c for t, c in zip(total, clicks, strict=True)]
    other = [r - f for r, f in zip(rest, last, strict=True)]
    require(min(other) >= 0, "Timing windows overlap or do not cover the same task")
    budget = median(reference) / 3
    no_review = [t - f for t, f in zip(total, last, strict=True)]
    shortfalls = [b.elapsed - a.elapsed / 3 for a, b in joint]
    return {
        "n": len(joint),
        "reference_ms": latency(reference),
        "candidate_ms": latency(total),
        "sum_of_ready_to_input_ms": latency(clicks),
        "outside_ready_to_input_ms": latency(rest),
        "reported_final_review_ms": latency(last),
        "unattributed_remainder_ms": latency(other),
        "median_outside_share_pct": 100 * median([r / t for r, t in zip(rest, total, strict=True)]),
        "p50_budget_at_3x_ms": budget,
        "p50_reduction_needed_ms": max(0, median(total) - budget),
        "pairs_slow_at_3x": sum(v > 0 for v in shortfalls),
        "slow_pairs_median_deficit_ms": latency(v for v in shortfalls if v > 0)[0],
        "sensitivity_only": {
            "if_review_took_zero_p50_ms": median(no_review),
            "if_review_took_zero_gain": median(reference) / median(no_review),
            "still_slow_pairs_if_clicks_took_zero": sum(t > a / 3 for a, t in zip(reference, rest, strict=True)),
        },
    }


def report(archive: Archive) -> dict:
    results = {}
    for key in ("owl8-three", "owl8-wide", "owl8-cut-three", "owl32-cut", "qwen-web"):
        rows = archive.select(key)
        results[key] = analyze(rows)
        if key in {"owl8-three", "owl8-wide"}:
            results[key + "-host-excluded-long"] = analyze(holdout(rows, True))
    return results


if __name__ == "__main__":
    print(json.dumps(report(Archive()), indent=2, allow_nan=False))
