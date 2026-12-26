"""Fit a draft-only head from an existing, authorized teacher trace. No desktop or dataset access."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
from calibrate import fit
from fast_decode import Draft


def train(size: int, trace: Path, output: Path, epochs: int = 14) -> None:
    if output.exists():
        raise FileExistsError("Choose a new directory")
    if size not in {4, 8, 32} or not 1 <= epochs <= 100:
        raise ValueError("Invalid size or epoch count")
    width = {4: 2560, 8: 4096, 32: 5120}[size]
    with safe_open(str(trace), framework="pt") as f:
        meta = f.metadata() or {}
    if meta.get("size") != str(size) or meta.get("split") != "train":
        raise ValueError("Mark the size and confirm the train split in trace metadata")
    data = load_file(str(trace), device="cuda:0")
    rows, hidden = data["rows"], data["hidden"]
    if hidden.shape != (len(rows), width) or rows.ndim != 2 or rows.shape[1] != 7 or len(rows) < 8:
        raise ValueError("Unexpected feature shape")
    if not bool(torch.isfinite(hidden).all()) or rows.dtype not in {torch.int32, torch.int64}:
        raise ValueError("Invalid draft features")
    if bool(((rows[:, 1:] < 0) | (rows[:, 1:] >= torch.tensor([15, 16, 15, 15, 15, 15], device=rows.device))).any()):
        raise ValueError("Token or step outside the training vocabulary")
    rows = rows.long()
    torch.set_num_threads(2)
    torch.manual_seed(406018)
    weights, trees = fit((hidden.float(), rows[:, 1], rows[:, 2], rows[:, 3:7]), epochs)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    filename = output / "head128.safetensors"
    save_file(weights, str(filename), metadata={"size": str(size), "split": "train", "epochs": str(epochs)})
    Draft(filename, width)
    (output / "trees.json").write_text(json.dumps(trees), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, choices=(4, 8, 32), required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=14)
    a = p.parse_args()
    train(a.size, a.trace, a.out, a.epochs)
