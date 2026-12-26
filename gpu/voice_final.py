"""Optional second-pass recognizer. No persistent utterance storage."""

from __future__ import annotations

import re
from typing import Any

from voice import ROOT, engine

FOLDER = ROOT / "sense"


def available() -> bool:
    return all((FOLDER / name).is_file() for name in ("model.int8.onnx", "tokens.txt"))


def load() -> Any:
    if not available():
        raise FileNotFoundError("Offline ASR assets not installed")
    return engine().OfflineRecognizer.from_sense_voice(
        model=str(FOLDER / "model.int8.onnx"),
        tokens=str(FOLDER / "tokens.txt"),
        sample_rate=16000,
        num_threads=2,
        language="zh",
        use_itn=False,
        provider="cpu",
    )


def rescore(model: Any, samples: Any) -> str:
    if not 160 <= len(samples) <= 128000:
        raise ValueError("Invalid utterance length")
    local = model.create_stream()
    local.accept_waveform(16000, samples)
    model.decode_stream(local)
    return re.sub(r"<\|[^<>]{1,30}\|>", "", local.result.text).strip()
