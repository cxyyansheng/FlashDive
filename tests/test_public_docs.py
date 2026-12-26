"""Check the released example data and research navigation without a browser."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from flashdive.metrics import read

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("reader", "count", "ratio"), [("ridge", 12, 3.31), ("qwen", 2, 1.78)])
def test_readme_numbers(reader: str, count: int, ratio: float) -> None:
    report = read(ROOT / "benchmarks" / reader)
    for arm in report["totals"].values():
        assert arm["attempts"] == arm["successes"] == count
    pair = report["vs_original"]["flash"]["all"]
    assert pair["n"] == count
    assert round(pair["speedup"]["task_ms"], 2) == ratio


def test_experiment_navigation() -> None:
    notebook = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    anchors = re.findall(r'<a id="trial-(\d+)"></a>\s+### (\d+)', notebook)
    assert anchors == [(f"{n:02}", f"{n:02}") for n in range(1, 31)]
    for page in (ROOT / "docs/research").glob("*.md"):
        for key in re.findall(r"EXPERIMENTS\.md#trial-(\d+)", page.read_text(encoding="utf-8")):
            assert (key, key) in anchors


def test_readme_assets() -> None:
    for lang in ("README.md", "README.zh-CN.md"):
        page = (ROOT / lang).read_text(encoding="utf-8")
        for filename in ("logo.svg", "architecture.svg", "performance.svg"):
            assert f"(assets/{filename})" in page
            root = ET.parse(ROOT / "assets" / filename).getroot()
            assert root.tag == "{http://www.w3.org/2000/svg}svg"
        for filename in ("qwen.png", "qwen.mp4", "shift.mp4"):
            assert f"(assets/demo/{filename})" in page
            assert (ROOT / "assets/demo" / filename).stat().st_size > 0
