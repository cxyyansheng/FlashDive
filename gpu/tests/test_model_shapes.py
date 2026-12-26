"""Grouped attention must be equivalent to expanding grouped keys and masking each path separately."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest

torch = pytest.importorskip("torch", reason="Model shape checks require the optional model environment")
pytest.importorskip("safetensors.torch")
# Load model modules only after checking their optional dependencies.
from safetensors.torch import save_file  # noqa: E402

from fast_decode import TOKEN_IDS, Draft  # noqa: E402
from tree_decode import BranchingVerifier  # noqa: E402


def test_attention_shapes() -> None:
    torch.manual_seed(9006)
    torch.set_num_threads(1)
    for heads in (32, 64):
        obj = object.__new__(BranchingVerifier)
        obj.heads, obj.kv_heads, obj.dim = heads, 8, 128
        obj.group, obj.width = heads // obj.kv_heads, 12
        q = torch.randn(1, heads, obj.width, 128)
        k, v = torch.randn(2, 1, 8, 93, 128).unbind()
        allowed = torch.rand(obj.width, k.shape[2]) > 0.6
        allowed[:, :24] = True
        mask = torch.where(allowed, 0.0, -torch.inf)
        expanded = [x.repeat_interleave(obj.group, 1) for x in (k, v)]
        expected = torch.nn.functional.scaled_dot_product_attention(q, *expanded, attn_mask=mask, scale=0.1)
        expected = expected.transpose(1, 2).reshape(1, obj.width, -1)
        for obj.attention in ("bmm", "sdpa"):
            candidate = obj.attend(q, k, v, mask.repeat(obj.group, 1)[None, None], 0.1)
            torch.testing.assert_close(candidate, expected, atol=1e-5, rtol=1e-5)


def test_size_guard() -> None:
    with tempfile.TemporaryDirectory() as d:
        for width in (2560, 4096, 5120):
            state = {
                "mean": torch.zeros(width),
                "scale": torch.ones(width),
                "table": torch.tensor(TOKEN_IDS),
                "core.1.weight": torch.zeros(128, width + 31),
                "core.1.bias": torch.zeros(128),
                "core.3.weight": torch.zeros(60, 128),
                "core.3.bias": torch.zeros(60),
            }
            path = Path(d, f"{width}.safetensors")
            save_file(state, str(path))
            h = Draft(path, width)
            output = h.scores(torch.zeros(1, width), torch.tensor([58]), torch.tensor([0]))
            assert output.size() == (4, 15)
            try:
                Draft(path, 5120 if width != 5120 else 2560)
            except ValueError:
                continue
            raise AssertionError("Mismatched proposal weights passed initialization")


if __name__ == "__main__":
    test_attention_shapes()
    test_size_guard()
    print("PASSED 32/64 grouped heads, two attention kernels, three draft sizes and mismatch guards")
