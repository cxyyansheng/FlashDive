"""Produce a self-contained preview using only published numbers and the local state machine."""

from __future__ import annotations

import json
from pathlib import Path

from .evidence import Archive, read_json
from .metrics import compare, mtp
from .reader import run


def build(archive: Archive) -> str:
    data = {
        "traces": {event: run(event=event) for event in ("none", "stop", "change", "refresh")},
        "pairs": [
            {**compare(archive, key, 4000), "title": m["title"], "zh": m["zh"], "size": m["size"]}
            for key, m in archive.pairs.items()
        ],
        "games": read_json("arena", archive.root),
        "mtp": mtp(archive),
    }
    template = (Path(__file__).parent / "static" / "report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    if template.count("EVIDENCE_PAYLOAD") != 1:
        raise ValueError("Malformed preview template")
    return template.replace("EVIDENCE_PAYLOAD", payload)
