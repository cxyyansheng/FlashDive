"""Read the redistributable numerical extracts without touching network, GPU, or source archives."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent / "data"
INDEX = "02685be751b139787973cea53d39a139d8ff0acff59c68ba51360fc0f4a65819"
TABLES = {"arena.json", "vision.json", "conditions.json", "routes.csv", "pairs.json", "mtp.json"}


def require(valid: bool, message: str) -> None:
    if not valid:
        raise ValueError(message)


def verify(root: Path = ROOT) -> None:
    content = (root / "checks.sha256").read_bytes()
    require(hashlib.sha256(content).hexdigest() == INDEX, "The published evidence index has changed")
    seen = set()
    for line in content.decode("ascii").splitlines():
        expected, name = line.split("  ")
        require(name in TABLES and name not in seen, "Invalid evidence file")
        p = root / name
        require(not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest() == expected, f"Mismatch in {name}")
        seen.add(name)
    require(seen == TABLES, "Incomplete evidence index")


def number(value: str) -> float | None:
    if value in ("", "-"):
        return None
    x = float(value)
    require(0 <= x < math.inf, "Invalid time")
    return x


@dataclass(frozen=True)
class Route:
    ordinal: int
    cluster: int
    sent: int
    ok: bool
    outcome: str
    elapsed: float
    steps: tuple[float | None, ...]
    first_chunk: float | None
    first_stream: float | None
    review: float | None

    @property
    def correct(self) -> int:
        return sum(x is not None for x in self.steps)

    @classmethod
    def parse(cls, record: dict[str, str]) -> Route:
        require(record["ok"] in {"0", "1"}, "Unknown task status")
        elapsed = number(record["total_ms"])
        require(elapsed is not None and elapsed > 0, "Expected measured attempt time")
        route = cls(
            int(record["ordinal"]),
            int(record["cluster"]),
            int(record["dispatched"]),
            record["ok"] == "1",
            record["outcome"],
            elapsed,
            tuple(number(x) for x in record["ready_ms_by_step"].split("|")),
            number(record["first_chunk_ms"]),
            number(record["first_stream_ms"]),
            number(record["final_review_ms"]),
        )
        n = len(route.steps)
        require(n == int(record["planned"]) and 0 <= route.correct <= route.sent <= n, "Invalid plan or receipt count")
        require(all(t is None for t in route.steps[route.sent :]), "Receipt for a step never reached")
        require(route.ok == (route.outcome == "success"), "Inconsistent outcome")
        require(not route.ok or route.correct == n, "Missing evidence on successful task")
        return route


def read_json(name: str, root: Path = ROOT) -> Any:
    require(name + ".json" in TABLES, "Unknown evidence table")
    return json.loads((root / (name + ".json")).read_bytes())


class Archive:
    """A pair always uses the same route ordinals, shapes and anonymized host identities."""

    def __init__(self, root: Path = ROOT) -> None:
        verify(root)
        self.root = root
        pairs = read_json("pairs", root)
        conditions = read_json("conditions", root)
        self.pairs = {r["key"]: r for r in pairs}
        self.conditions = {r["series"]: r for r in conditions}
        require(
            len(self.pairs) == len(pairs) and len(self.conditions) == len(conditions), "Duplicate comparison or arm"
        )
        self.series: dict[str, dict[int, Route]] = {k: {} for k in self.conditions}
        with (root / "routes.csv").open(newline="", encoding="utf-8") as stream:
            for item in csv.DictReader(stream):
                group = self.series[item["series"]]
                row = Route.parse(item)
                require(row.ordinal not in group, "Duplicate task ID")
                group[row.ordinal] = row
        for key in self.pairs:
            self.select(key)
        for row in read_json("vision", root):
            require(row["ok"] == row["correctPoints"] + row["correctRefusals"], "Inconsistent screenshot score")
            require(row["abstentions"] == row["correctRefusals"] + row["badRefusals"], "Inconsistent refusals")
            require(
                row["ok"] + row["badRefusals"] + row["invalid"] + row["wrong"] == row["n"],
                "Incomplete screenshot denominator",
            )
            require(0 <= row["under200"] <= row["askUnder200"] <= row["ok"] <= row["n"], "Timing total mismatch")
        for row in read_json("arena", root):
            if row["game"] == "cups":
                require(sum(row["points"]) == row["score"], "Arena score components differ")
                require(sum(x["score"] for x in row["rounds"]) == row["score"], "Arena rounds differ")
                require(len(row["rounds"]) == row["n"], "Arena denominator differs")

    def select(self, key: str) -> list[tuple[Route, Route]]:
        if key not in self.pairs:
            raise ValueError(f"Unknown comparison {key!r}. Run the list command.")
        pair = self.pairs[key]
        require(bool(re.fullmatch("[a-z0-9-]+", key)), "Invalid comparison name")
        a, b = (self.conditions[pair[k]] for k in ("control", "variant"))
        for name in ("model", "config_digest", "cohort_digest"):
            require(a[name] == b[name], f"Mismatch in {name}")
        selection = pair["ordinals"]
        if isinstance(selection, dict):
            selection = list(range(selection["start"], selection["stop"]))
        require(len(set(selection)) == len(selection) == pair["n"], "Invalid comparison denominator")
        left, right = self.series[pair["control"]], self.series[pair["variant"]]
        rows = []
        for i in selection:
            require(i in left and i in right, f"Missing attempt for {key} route {i}")
            lft, rgt = left[i], right[i]
            require((lft.cluster, len(lft.steps)) == (rgt.cluster, len(rgt.steps)), "Mismatched task")
            rows.append((lft, rgt))
        return rows
