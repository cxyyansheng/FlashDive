import hashlib
import json
from pathlib import Path

import pytest

from flashdive import metrics, runtime


def test_pinned_runtime() -> None:
    assert runtime.verify() == 27


def test_percentiles_and_interleave() -> None:
    assert metrics.stats([0, 10]) == {"n": 2, "p50": 5, "p95": 9.5}
    assert metrics.stats([])["p95"] is None
    rows = metrics.plan(5, 4, True)
    assert len(rows) == 16
    assert [a for _, _, a in rows[::4]] == ["original", "reuse", "reuse", "original"]


def attempt(arm: str) -> dict:
    goal = [6, 2, 4]
    return dict(
        arm=arm,
        seed=11,
        goal=goal,
        shift=False,
        success=True,
        elapsed_ms=900 if arm == "original" else 450,
        runtime="completed",
        failure="",
        frames=[{}] * 4,
        review=goal,
        task_sha256="case",
        events=[dict(ok=True, at=t, trusted=True) for t in (50, 120, 270)],
        calls=[dict(stage="locate", hit=arm == "flash" and i > 0, input_sha256="x", output=goal) for i in range(3)]
        + [dict(stage="review", hit=False, input_sha256="y", output=goal)],
    )


def test_no_paired_speed_for_partial_attempts(tmp_path: Path) -> None:
    meta = dict(pairs=1, seed=11, ablate=False, mode="bench", model=dict(model="test"))
    a, b = attempt("original"), attempt("flash")
    with pytest.raises(ValueError):
        metrics.compute([a], meta)
    with pytest.raises(ValueError):
        metrics.compute([a, a], meta)
    assert metrics.compute([a, b], meta)["vs_original"]["flash"]["all"]["speedup"]["task_ms"] == 2.0
    b.update(success=False, failure="wrong_click", events=[dict(ok=False, at=190, trusted=True)], review=[], calls=[])
    data = b"".join(json.dumps(row).encode() + b"\n" for row in (a, b))
    (tmp_path / "rows.jsonl").write_bytes(data)
    (tmp_path / "run.json").write_text(json.dumps(dict(meta, rows_sha256=hashlib.sha256(data).hexdigest())))
    result = metrics.read(tmp_path)
    assert result["totals"]["flash"]["missing"] == 2
    assert result["totals"]["flash"]["wrong"] == 1
    assert result["totals"]["flash"]["timely"] == 0
    assert result["vs_original"]["flash"]["all"]["speedup"]["task_ms"] is None
    (tmp_path / "rows.jsonl").write_bytes(data + b" ")
    with pytest.raises(ValueError, match="checksum"):
        metrics.read(tmp_path)


def test_no_stale_or_review_hits() -> None:
    trial = attempt("flash")
    trial["calls"][-1]["hit"] = True
    with pytest.raises(ValueError, match="cache"):
        metrics.verify_row(trial)
    trial = attempt("flash")
    trial["calls"][1]["input_sha256"] = "changed"
    with pytest.raises(ValueError, match="cache"):
        metrics.verify_row(trial)


def test_reader_invalidates_changed_pixels() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    import io
    from unittest.mock import Mock

    from PIL import Image

    from flashdive.models import Reader

    model = Mock()
    model.predict.return_value = [1, 2, 3, 4, 5, 6]
    reader = Reader(model, True)
    for level, review in [(0, False), (0, False), (250, False), (250, True)]:
        stream = io.BytesIO()
        Image.new("RGB", (640, 800), (level, 0, 0)).save(stream, "JPEG")
        reader.recognize(stream.getvalue(), review)
    assert [c["hit"] for c in reader.calls] == [False, True, False, False]
    assert model.predict.call_count == 3


def test_duplicate_slot_must_have_fresh_evidence() -> None:
    import asyncio
    from unittest.mock import Mock

    pytest.importorskip("playwright")
    from flashdive.bench import Trial

    runtime.load()
    for versions in ((0, 0, 0), (0, 1, 1)):
        reader = Mock()
        reader.calls = [{"input_sha256": "abc"}, {"input_sha256": "def", "hit": False}]
        trial = Trial(None, [1, 4, 6], reader)
        trial.frames = [{"version": i} for i in versions]
        trial.events = [{"ok": True, "trusted": True, "slot": 2} for _ in range(2)]
        if versions[1]:
            result = asyncio.run(trial.reflect_low_thinking([{}]))
            assert json.loads(result.content)["should_continue"]
            assert trial.checkpoint_accepted
        with pytest.raises(ValueError, match="missing_evidence"):
            asyncio.run(trial.reflect_low_thinking([{}]))
