"""Optional row-wise FP8 prefill for live screenshots only. Single-threaded model process."""

from __future__ import annotations

import io
import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl
from PIL import Image
from torch import nn

from fast_decode import Context, Grounder
from fast_prefix import Suffix
from fast_vision import serial_workspace
from precision_choice import allocator_limit, select_precision


@triton.jit
def _pack(x, y, scales, k: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, block)
    mask = offsets < k
    values = tl.load(x + row * k + offsets, mask, 0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), 0), 1.0e-12) / 448.0
    encoded = tl.maximum(-448.0, tl.minimum(448.0, values / scale))
    tl.store(y + row * k + offsets, encoded, mask)
    tl.store(scales + row, scale)


def pack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = x.shape
    encoded = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    _pack[(rows,)](x, encoded, scales, width, triton.next_power_of_2(width), num_warps=4 if width <= 6144 else 8)
    return encoded, scales


class RowLinear:
    def __init__(self, base: nn.Linear) -> None:
        self.base = base
        self.normal = base.forward
        self.align_rows = os.environ.get("SKY_ALIGN_PROJECTIONS") == "1"
        self.weights, scales = pack(base.weight.detach().contiguous())
        self.columns = scales.T

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.numel() // x.shape[-1]
        if rows < 128 or (rows % 16 and not self.align_rows):
            return self.normal(x)
        # Pad only inside the linear map. No padding tokens can enter attention or a residual stream.
        inputs = x.reshape(rows, -1)
        if rows % 16:
            inputs = torch.nn.functional.pad(inputs, (0, 0, 0, 16 - rows % 16))
        encoded, scales = pack(inputs.contiguous())
        y = torch._scaled_mm(
            encoded,
            self.weights.T,
            scale_a=scales,
            scale_b=self.columns,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )[:rows]
        if self.base.bias is not None:
            y = y + self.base.bias
        return y.reshape(*x.shape[:-1], -1)


def supports_scaled_rows() -> bool:
    if not hasattr(torch, "_scaled_mm"):
        return False
    try:
        a = torch.ones((128, 128), dtype=torch.bfloat16, device="cuda")
        values, scales = pack(a)
        out = torch._scaled_mm(
            values, values.T, scale_a=scales, scale_b=scales.T, out_dtype=torch.bfloat16, use_fast_accum=False
        )
        return bool(torch.allclose(out, torch.full_like(a, 128.0), atol=1.0))
    except (RuntimeError, AttributeError, NotImplementedError, ValueError):
        return False


class BF16View:
    """Use the existing native graph executor and the same weights without changing the desktop precision."""

    def __init__(self, core: Grounder) -> None:
        self.core = core

    @staticmethod
    def enable() -> nullcontext[None]:
        return nullcontext()

    def locate(self, raw: bytes | torch.Tensor, goal: str, edge: int) -> dict:
        return dict(engine="graph", precision="BF16", **self.core.locate(raw, goal, edge))


class Live:
    """Isolate the mixed graphs and exact-prefix state from BF16 fallback, practice and intent requests."""

    def __init__(
        self,
        net: Any,
        proc: Any,
        proposal: Path | None,
        schedule: Path | None,
        width: int,
        attention: str,
        reuse: bool,
    ) -> None:
        physical = torch.cuda.get_device_properties(0).total_memory
        budget = allocator_limit(os.environ.get("SKY_ALLOCATOR_MIB", ""), physical)
        self.precision = select_precision(
            os.environ.get("SKY_LIVE_PRECISION", "auto"),
            torch.cuda.get_device_capability()[0],
            budget,
            supports_scaled_rows,
        )
        self.compact = budget < 14336
        if self.compact:
            serial_workspace()
        groups = (net.model.language_model.layers, net.model.visual.blocks) if self.precision == "fp8" else ()
        self.layers = [
            RowLinear(layer)
            for group in groups
            for layer in group.modules()
            if isinstance(layer, nn.Linear) and not (layer.in_features % 16 or layer.out_features % 16)
        ]
        # Decoder verification uses short BF16 sequences. The visual and prefill graphs are captured on demand.
        self.core = Grounder(net, proc, proposal, schedule, width, attention, reuse)

    @contextmanager
    def enable(self) -> Iterator[None]:
        try:
            for layer in self.layers:
                layer.base.forward = layer
            yield
        finally:
            for layer in self.layers:
                layer.base.forward = layer.normal

    def locate(self, raw: bytes | torch.Tensor, goal: str, edge: int) -> dict:
        with self.enable():
            out = self.core.locate(raw, goal, edge)
        return dict(engine="graph", precision="FP8 + BF16" if self.layers else "BF16", **out)

    def warm(self) -> dict:
        # These frames contain no controls or test targets. The last warmup is discarded.
        core = self.core
        views = (
            (1000, 1000, 992),
            (1000, 1000, 800),
            (1120, 832, 992),
            (1120, 832, 800),
            (1000, 1000, 512),
            (1312, 736, 992),
            (960, 544, 992),
            (1120, 864, 992),
        )
        if self.compact:
            views = ((1000, 1000, 512), (1120, 832, 800), (1120, 832, 992))
        if not self.compact:
            for key in ("SKY_WEB_EDGE", "SKY_HISTORY_EDGE", "SKY_READER_EDGE"):
                budget = os.environ.get(key)
                if budget not in ("512", "640", "672"):
                    continue
                for shape in ((1120, 832, int(budget)), (1000, 1000, int(budget))):
                    if shape not in views:
                        views = (*views, shape)
        core.encoder.capacity = len(views)
        core.prompt_capacity = 10
        for width, height, edge in views:
            buf = io.BytesIO()
            Image.new("RGB", (width, height), "white").save(buf, "JPEG", quality=86)
            self.locate(buf.getvalue(), "Click a visible label.", edge)
        core.encoder.fixed = True
        with self.enable():
            for length in (384, 640, 768, 1024, 1152):
                if length not in core.prompts:
                    core.prompts[length] = Context(core.model, core.kv, length)
            if core.screen_cache is not None:
                memo = core.screen_cache
                memo.raw = None
                for length in (32, 64, 96, 128):
                    if length not in memo.contexts:
                        memo.contexts[length] = Suffix(core.model, core.kv, length)
        core.kv.zero_()
        torch.cuda.synchronize()
        return dict(
            grids=len(core.encoder.cache),
            buckets=sorted(core.prompts),
            layers=len(self.layers),
            precision="FP8 + BF16" if self.layers else "BF16",
            compact=self.compact,
        )
