"""Optional CPU-only ASR. Every accepted chunk is 16 kHz mono PCM. Do not persist audio."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent / "generated" / "voice"
STOP = frozenset(("\u505c", "\u505c\u6b62", "\u8bf7\u505c\u6b62", "\u53d6\u6d88", "\u522b\u70b9\u4e86"))
VERB = re.compile(r"^(?:\u6539\u4e3a|\u6539\u6210)?(?:\u70b9\u51fb|\u6253\u5f00|\u70b9)([\u4e00-\u9fff]{2,14})$")


def engine() -> Any:
    import sherpa_onnx

    return sherpa_onnx


def recognizer(context: bool = False) -> Any:
    asr = engine()
    model = ROOT / "recognizer"
    return asr.OnlineRecognizer.from_transducer(
        tokens=str(model / "tokens.txt"),
        encoder=str(model / "encoder.int8.onnx"),
        decoder=str(model / "decoder.onnx"),
        joiner=str(model / "joiner.int8.onnx"),
        num_threads=1,
        sample_rate=16000,
        feature_dim=80,
        enable_endpoint_detection=False,
        decoding_method="modified_beam_search" if context else "greedy_search",
        max_active_paths=6,
        hotwords_score=2.2,
        provider="cpu",
    )


def normalize(text: str) -> str:
    return re.sub(r"[\s.,!?\u3002\uff0c\uff01\uff1f]", "", text)


def intent(text: str, final: bool, choices: list[str]) -> tuple[str, str]:
    clean = normalize(text)
    if clean in STOP:
        return "stop", ""
    if not final:
        return "wait", ""
    match = VERB.fullmatch(clean)
    if match and choices.count(match[1]) == 1:
        return "candidate", match[1]
    return "reject", ""


@lru_cache(maxsize=1)
def vocabulary() -> frozenset[str]:
    tokens = (ROOT / "recognizer" / "tokens.txt").read_text(encoding="utf-8")
    return frozenset(line.rsplit(" ", 1)[0] for line in tokens.splitlines())


class Turn:
    def __init__(self, model: Any, labels: list[str] | None = None) -> None:
        self.model = model
        if labels is not None:
            words = sorted(STOP) + ["\u6253\u5f00", "\u70b9\u51fb", "\u6539\u4e3a"]
            words += [x for x in labels[:80] if re.fullmatch(r"[\u4e00-\u9fff]{2,14}", x)]
            # One unknown character can disable the entire list and cause native error logs.
            usable = [s for s in dict.fromkeys(words) if set(s) <= vocabulary()]
            self.stream = model.create_stream("/".join(usable)) if usable else model.create_stream()
        else:
            self.stream = model.create_stream()
        self.ended = False
        self.interrupted = False

    def feed(self, audio: Any, final: bool = False) -> str:
        if self.ended:
            raise ValueError("turn ended")
        self.stream.accept_waveform(16000, audio)
        if final:
            import numpy as np

            self.stream.accept_waveform(16000, np.zeros(9600, dtype=np.float32))
            self.stream.input_finished()
            self.ended = True
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
        text = self.model.get_result(self.stream)
        self.interrupted |= normalize(text) in STOP
        return text
