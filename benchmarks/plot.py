"""Generate the CPU comparison chart from the released, checksum-verified results."""

from __future__ import annotations

import argparse
from pathlib import Path

from flashdive.metrics import read

HERE = Path(__file__).resolve().parent
CHART = HERE.parent / "assets/performance.svg"


def make_chart() -> str:
    ridge = read(HERE / "ridge")
    qwen = read(HERE / "qwen")
    rows = [
        ("Ridge-6", "Wait removed", ridge, "ready"),
        ("Ridge-6", "Reuse only", ridge, "reuse"),
        ("Ridge-6", "Both changes", ridge, "flash"),
        ("Qwen3-VL-2B", "Both changes", qwen, "flash"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="410" viewBox="0 0 1040 410" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">CPU task time including final review</title>',
        '<desc id="desc">Each row compares a variant with the same reader and matched tasks. '
        "Shorter bars mean less time used relative to that baseline.</desc>",
        '<rect width="1040" height="410" rx="16" fill="#0e1c28"/>',
        '<g font-family="Arial,Helvetica,sans-serif" fill="#eef6fb">',
        '<text x="32" y="44" font-size="25" font-weight="bold">Time to complete and verify three clicks</text>',
        '<text x="1004" y="43" text-anchor="end" font-size="16" fill="#98bbc8">WINDOWS CPU  /  MEDIAN</text>',
        '<text x="32" y="77" font-size="17" fill="#b5cbd5">Each track spans the original time for that reader. '
        "Shorter bars are faster.</text>",
    ]
    for x, label in [(32, "READER"), (195, "CHANGE"), (403, "TIME USED"), (681, "BEFORE → AFTER"), (914, "SPEEDUP")]:
        svg.append(f'<text x="{x}" y="123" font-size="15" font-family="monospace" fill="#98bbc8">{label}</text>')
    for index, (name, method, report, arm) in enumerate(rows):
        v = report["vs_original"][arm]["all"]
        total = report["totals"][arm]["attempts"]
        if not v["n"] or v["n"] != total:
            raise ValueError("Chart expects all tasks paired and verified")
        a, b = (v[key]["task_ms"]["p50"] for key in ("baseline", "candidate"))
        if b > a:
            raise ValueError("Expand chart scale before adding regressions")
        elapsed = f"{a:.0f} → {b:.0f} ms" if a < 1000 else f"{a / 1000:.2f} → {b / 1000:.2f} s"
        y = 165 + index * 55
        color = "#64e5c6" if arm == "flash" else "#9cbbe5"
        svg.extend(
            [
                f'<path d="M32 {y - 26}H1008" stroke="#2f4655"/>',
                f'<text x="32" y="{y + 6}" font-size="19" font-weight="bold">{name}</text>',
                f'<text x="195" y="{y + 6}" font-size="18" fill="#c1d3db">{method}</text>',
                f'<rect x="403" y="{y - 9}" width="241" height="18" rx="4" fill="#304758"/>',
                f'<rect x="403" y="{y - 9}" width="{241 * b / a:.2f}" height="18" rx="4" fill="{color}"/>',
                f'<text x="681" y="{y + 6}" font-size="18">{elapsed}</text>',
                f'<text x="915" y="{y + 8}" font-size="24" font-weight="bold" fill="{color}">{a / b:.2f}×</text>',
            ]
        )
    svg.append(
        f'<text x="32" y="387" font-size="17" fill="#b5cbd5">All tasks verified on both sides. '
        f"Ridge-6 · {ridge['totals']['flash']['attempts']} pairs"
        f"      /      Qwen3-VL-2B · {qwen['totals']['flash']['attempts']} pairs</text>"
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the tracked chart without writing it")
    args = parser.parse_args()
    data = make_chart().encode("utf-8")
    if args.check:
        if CHART.read_bytes() != data:
            raise SystemExit("Stale chart. Run python benchmarks/plot.py")
        print("CPU chart matches the paired records.")
    else:
        CHART.write_bytes(data)
