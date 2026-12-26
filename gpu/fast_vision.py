"""Single-request Qwen3-VL inference. Reuse compiled graphs, never stale image embeddings."""

from __future__ import annotations

import io
import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.io import ImageReadMode, decode_jpeg
from torchvision.transforms.functional import InterpolationMode, resize

from focus import PHOTO_EDGE, POINT_SYSTEM

# One model worker handles requests one at a time. Only short-lived workspaces may be shared.
# Model KV, graph inputs, retained image features and copied history live outside the temporary pool.
_pool: Any = None
_stream: torch.cuda.Stream | None = None


def serial_workspace() -> None:
    global _pool, _stream
    if _pool is None:
        _pool = torch.cuda.graph_pool_handle()
        _stream = torch.cuda.Stream()


def capture(fn: Callable[[], None]) -> torch.cuda.CUDAGraph:
    stream = _stream if _stream is not None else torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=_pool, stream=stream):
        fn()
    return graph


def allocate(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.zeros(shape, device="cuda", dtype=dtype)


def now() -> float:
    return time.perf_counter() * 1000


class Patches:
    def __init__(self, processor: Any) -> None:
        # Read the normalization table from the loaded checkpoint itself.
        ramp = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None], (256, 256, 3)).copy()
        pixels = processor(images=[Image.fromarray(ramp)], return_tensors="pt").pixel_values
        rgb = pixels.reshape(8, 8, 2, 2, 3, 2, 16, 16)[:, :, :, :, :, 0]
        rgb = rgb.permute(0, 2, 5, 1, 3, 6, 4).reshape(256, 256, 3)
        self.lookup = rgb[0].to("cuda", dtype=torch.bfloat16).contiguous()
        self.channel = torch.arange(3, device="cuda").view(1, 1, 3)

    def read(
        self, jpeg: bytes | torch.Tensor, edge: int, *, decoded: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
        if isinstance(jpeg, torch.Tensor):
            h, w, c = jpeg.shape
            if (
                min(h, w) < 128
                or w * h > 8_500_000
                or c != 3
                or not jpeg.is_cuda
                or jpeg.dtype != torch.uint8
                or edge not in (640, 800, 992, PHOTO_EDGE)
            ):
                raise ValueError("原始截图尺寸或类型无效")
            scale = min(1.0, edge / math.sqrt(w * h))
            rows, cols = (math.floor(n * scale / 32 + 1e-7) for n in (h, w))
            return self.normalize(jpeg.permute(2, 0, 1)[None], rows, cols)
        if (not 320 <= edge <= 1024 and edge != PHOTO_EDGE) or len(jpeg) > 8_500_000:
            raise ValueError("无效视觉输入")
        with Image.open(io.BytesIO(jpeg)) as im:
            w, h = im.size
            if im.format != "JPEG" or w * h > 8_500_000:
                raise ValueError("视觉输入需要 JPEG 截图")
        rows, cols = round(h / 32), round(w / 32)
        if edge == 1408:
            scale = min(1.0, edge / math.sqrt(w * h))
            rows, cols = (math.floor(n * scale / 32 + 1e-7) for n in (h, w))
        elif rows * cols > (edge // 32) ** 2:
            scale = edge / math.sqrt(w * h)
            rows = math.floor(h * scale / 32)
            cols = math.floor(w * scale / 32)
        if min(rows, cols) < 1 or max(rows, cols) > 128:
            raise ValueError("截图宽高比例过大")
        if decoded is not None:
            if decoded.shape != (h, w, 3) or decoded.dtype != torch.uint8 or not decoded.is_cuda:
                raise ValueError("已解码的截图尺寸或格式不符")
            return self.normalize(decoded.permute(2, 0, 1)[None], rows, cols)
        image = decode_jpeg(torch.frombuffer(bytearray(jpeg), dtype=torch.uint8), mode=ImageReadMode.RGB)
        return self.normalize(image.cuda()[None], rows, cols)

    def normalize(self, x: torch.Tensor, rows: int, cols: int) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
        if min(rows, cols) < 1 or max(rows, cols) > 128:
            raise ValueError("截图宽高比例过大")
        h, w = x.shape[-2:]
        size = (32 * rows, 32 * cols)
        if size != (h, w):
            x = resize(x, list(size), interpolation=InterpolationMode.BICUBIC, antialias=True)
        z = x[0].permute(1, 2, 0).contiguous().long()
        norm = self.lookup[z, self.channel]
        blocks = norm.view(rows, 2, 16, cols, 2, 16, 3).permute(0, 3, 1, 4, 6, 2, 5)
        values = blocks.unsqueeze(5).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(-1, 1536)
        return values, (2 * rows, 2 * cols), (w, h)


class Grid:
    def __init__(self, encoder: Any, height: int, width: int, *, graph: bool = True) -> None:
        self.encoder = encoder
        grid = torch.tensor([[1, height, width]], device="cuda")
        self.buffer = allocate(height * width, 1536)
        self.position = encoder.fast_pos_embed_interpolate(grid)
        angles = encoder.rot_pos_emb(grid).reshape(height * width, -1)
        angles = torch.cat((angles, angles), -1)
        self.rope = (angles.cos(), angles.sin())
        self.lengths = torch.tensor([0, height * width], dtype=torch.int32)
        self.layers = {n: i for i, n in enumerate(encoder.deepstack_visual_indexes)}
        self.graph = capture(self.forward) if graph else None

    def forward(self) -> None:
        net = self.encoder
        h = net.patch_embed(self.buffer) + self.position
        extra = []
        for i, block in enumerate(net.blocks):
            h = block(h, cu_seqlens=self.lengths, position_embeddings=self.rope)
            if i in self.layers:
                extra.append(net.deepstack_merger_list[self.layers[i]](h))
        self.outputs = (net.merger(h), *extra)

    def run(self, patches: torch.Tensor) -> tuple[torch.Tensor, ...]:
        self.buffer.copy_(patches)
        if self.graph is None:
            self.forward()
        else:
            self.graph.replay()
            if _pool is not None:
                # A later graph in a shared temporary pool may overwrite these outputs.
                # Protect them until all consumers of this image have finished.
                return tuple(value.clone() for value in self.outputs)
        return self.outputs


class ScreenEncoder:
    def __init__(self, model: Any, processor: Any) -> None:
        self.model = model
        self.processor = processor
        self.point_system = POINT_SYSTEM
        self.pack = Patches(processor.image_processor)
        self.cache: dict[tuple[int, int], Grid] = {}
        self.capacity = 4
        self.fixed = False
        self.extra: tuple[tuple[int, int], Grid] | None = None

    def grid(self, size: tuple[int, int]) -> Grid:
        if size in self.cache:
            return self.cache[size]
        if self.fixed:
            # Keep common compiled sizes. A first look at a rare resolution should not pay for graph capture.
            if self.extra is None or size != self.extra[0]:
                self.extra = size, Grid(self.model.model.visual, *size, graph=False)
            return self.extra[1]
        if len(self.cache) >= self.capacity:
            del self.cache[next(iter(self.cache))]
        self.cache[size] = Grid(self.model.model.visual, *size)
        return self.cache[size]

    def prompt(self, goal: str, count: int) -> torch.Tensor:
        question = [
            {
                "role": "system",
                "content": self.point_system,
            },
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": goal}],
            },
        ]
        text = self.processor.apply_chat_template(question, tokenize=False, add_generation_prompt=True)
        token = self.processor.image_token
        if text.count(token) != 1:
            raise ValueError("截图标记数量不正确")
        text = text.replace(token, token * count)
        return self.processor.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids

    def read(self, raw: bytes | torch.Tensor, goal: str, edge: int, *, decoded: torch.Tensor | None = None) -> dict:
        started = now()
        x, size, original = self.pack.read(raw, edge, decoded=decoded)
        n = size[0] * size[1] // 4
        ids = self.prompt(goal, n)
        thw = torch.tensor([[1, *size]])
        position, _ = self.model.model.get_rope_index(ids, image_grid_thw=thw)
        token_id = self.model.config.image_token_id
        tokens = ids[0].tolist()
        first = tokens.index(token_id)
        if tokens[first : first + n] != [token_id] * n or tokens.count(token_id) != n:
            raise ValueError("图像占位符不连续")
        packed = now()
        new = size not in self.cache and not self.fixed
        features = self.grid(size).run(x)
        return {
            "ids": ids,
            "positions": position,
            "first": first,
            "features": features,
            "original": original,
            "grid": size,
            "compiled": new,
            "pack_ms": round(packed - started, 2),
        }
