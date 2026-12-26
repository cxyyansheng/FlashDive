"""Retrospective sensitivity check. Remove every host represented in the first 16 tuning routes."""

from __future__ import annotations

import json

from desktop_lab.evidence import Archive, require
from desktop_lab.metrics import Pair, bootstrap, distribution, speed

GROUPS = ("owl8-one", "owl8-three", "owl8-cut-three", "owl8-one-three", "owl8-wide")


def holdout(rows: list[Pair], long_only: bool) -> list[Pair]:
    require(len(rows) == 136 and {a.ordinal for a, _ in rows} == set(range(136)), "Use the frozen web cohort")
    tuning = {a.cluster for a, _ in rows if a.ordinal < 16}
    selected = [(a, b) for a, b in rows if a.cluster not in tuning and (not long_only or len(a.steps) in (4, 5))]
    require(
        all(a.ordinal == b.ordinal and a.cluster == b.cluster and a.ordinal >= 16 for a, b in selected),
        "Tuning leakage or unmatched pair",
    )
    return selected


def evaluate(rows: list[Pair], rounds: int = 4000) -> dict:
    left = distribution([a for a, _ in rows])
    right = distribution([b for _, b in rows])
    first = speed([(a.steps[0], b.steps[0]) for a, b in rows if a.steps[0] and b.steps[0]])
    steps = speed([(x, y) for a, b in rows for x, y in zip(a.steps, b.steps, strict=True) if x and y])
    full = speed([(a.elapsed, b.elapsed) for a, b in rows if a.ok and b.ok])
    return {
        "control": left,
        "candidate": right,
        "n": len(rows),
        "first": first,
        "steps": steps,
        "full": full,
        "ci": bootstrap(rows, rounds),
        "delta": 100 * (right["ok"] - left["ok"]) / len(rows),
    }


def analyze(archive: Archive) -> dict:
    results = {}
    for long_only in (False, True):
        reference = holdout(archive.select(GROUPS[0]), long_only)
        ids = [(a.ordinal, a.cluster, len(a.steps)) for a, _ in reference]
        scope = "long" if long_only else "all"
        results[scope] = {}
        for key in GROUPS:
            paired = holdout(archive.select(key), long_only)
            require([(a.ordinal, a.cluster, len(a.steps)) for a, _ in paired] == ids, "Cohort changed across arms")
            results[scope][key] = evaluate(paired)
    return results


if __name__ == "__main__":
    print(json.dumps(analyze(Archive()), indent=2, allow_nan=False))
