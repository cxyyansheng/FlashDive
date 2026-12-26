"""Preflight uses only small synthetic files, with no model runtime or accelerator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from checkpoint import check


def setup_model(tmp_path: Path, files: list[str]) -> None:
    data = {"text_config": {"hidden_size": 4096}, "vision_config": {}}
    (tmp_path / "config.json").write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict(enumerate(files))}), encoding="utf-8"
    )


def test_missing_shard_and_size_mismatch(tmp_path: Path) -> None:
    names = ["model-1.safetensors", "model-2.safetensors"]
    setup_model(tmp_path, names)
    (tmp_path / names[0]).write_bytes(b"test data")
    with pytest.raises(ValueError, match="absent"):
        check(tmp_path, 8)
    (tmp_path / names[1]).write_bytes(b"test data")
    assert check(tmp_path, 8) == 2
    with pytest.raises(ValueError, match="width"):
        check(tmp_path, 32)


@pytest.mark.parametrize("name", ["../extra.safetensors", "not-a-tensor.pt", "nested/one.safetensors"])
def test_unexpected_filename(tmp_path: Path, name: str) -> None:
    setup_model(tmp_path, [name])
    with pytest.raises(ValueError, match="filename"):
        check(tmp_path, 8)
