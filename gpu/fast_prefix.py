"""Reuse an exact causal prefix for a new instruction on the same byte-identical image."""

from __future__ import annotations

from typing import Any

import torch

from fast_decode import LIMIT, MAX_RESPONSE, project
from fast_vision import ScreenEncoder, allocate, capture, now


class Suffix:
    """The text after the final visual token uses the retained prefix K/V from this session."""

    def __init__(self, model: Any, kv: torch.Tensor, length: int) -> None:
        self.lm = model.model.language_model
        self.head = model.lm_head
        self.kv = kv
        self.length = length
        self.ids = allocate(1, length, dtype=torch.long)
        self.position = allocate(3, 1, length, dtype=torch.long)
        self.last = allocate(1, dtype=torch.long)
        self.base = allocate(1, dtype=torch.long)
        # The warmup and capture themselves write KV. Use the spare tail to preserve the real prefix.
        self.base.fill_(LIMIT - length)
        self.index = torch.arange(length, device="cuda")
        self.cq = torch.tensor([0, length], device="cuda", dtype=torch.int32)
        self.ck = torch.tensor([0, LIMIT], device="cuda", dtype=torch.int32)
        self.graph = capture(self.forward)

    def forward(self) -> None:
        x = self.lm.embed_tokens(self.ids)
        slots = self.index + self.base
        # Causal FlashAttention right-aligns a short query with its prefix + suffix.
        used = (self.base + self.length).int()
        rope = self.lm.rotary_emb(x, self.position)
        for i, layer in enumerate(self.lm.layers):
            a = layer.self_attn
            q, k, v = project(a, layer.input_layernorm(x), rope)
            keys, vals = self.kv[i].unbind()
            keys.index_copy_(2, slots, k)
            vals.index_copy_(2, slots, v)
            h = torch.ops.aten._flash_attention_forward(
                q[0].transpose(0, 1),
                keys[0].transpose(0, 1),
                vals[0].transpose(0, 1),
                self.cq,
                self.ck,
                self.length,
                LIMIT,
                0.0,
                True,
                False,
                scale=a.scaling,
                seqused_k=used,
            )[0]
            x = x + a.o_proj(h.reshape(1, self.length, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        self.hidden = self.lm.norm(x.index_select(1, self.last))
        self.token = self.head(self.hidden)[:, 0].argmax(-1)

    def load(self, data: dict, base: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = data["ids"].shape[1] - base
        if not 0 < n <= self.length or base + self.length > LIMIT:
            raise ValueError("文本后缀长度超出容量")
        self.base.fill_(base)
        self.ids[:, :n].copy_(data["ids"][:, base:])
        self.position[:, :, :n].copy_(data["positions"][:, :, base:])
        self.last.fill_(n - 1)
        self.graph.replay()
        return self.token, self.hidden[:, 0], self.position[:, :, n - 1 : n]


class SameScreen:
    def __init__(self, encoder: ScreenEncoder, kv: torch.Tensor) -> None:
        self.encoder = encoder
        self.kv = kv
        self.model = encoder.model
        self.raw: bytes | None = None
        self.edge = 0
        self.end = 0
        self.contexts: dict[int, Suffix] = {}

    def remember(self, raw: bytes, edge: int, inp: dict) -> None:
        self.original = inp["original"]
        self.grid = inp["grid"]
        n = self.grid[0] * self.grid[1] // 4
        self.end = inp["first"] + n
        self.tokens = inp["ids"][:, : self.end].clone()
        self.pos = inp["positions"][:, :, : self.end].clone()
        self.edge = edge
        self.raw = raw

    def lookup(self, raw: bytes, edge: int, goal: str) -> tuple | None:
        if self.raw is None or self.edge != edge or self.raw != raw:
            self.raw = None
            return None
        started = now()
        n = self.grid[0] * self.grid[1] // 4
        ids = self.encoder.prompt(goal, n)
        length = ids.shape[1]
        remaining = length - self.end
        thw = torch.tensor([[1, *self.grid]])
        pos, _ = self.model.model.get_rope_index(ids, image_grid_thw=thw)
        bucket = 32 * ((remaining + 31) // 32)
        if (
            remaining < 1
            or bucket > 128
            or self.end + bucket > LIMIT
            or length + MAX_RESPONSE + 32 > LIMIT
            or not torch.equal(ids[:, : self.end], self.tokens)
            or not torch.equal(pos[:, :, : self.end], self.pos)
        ):
            self.raw = None
            return None
        new = bucket not in self.contexts
        inp = dict(
            ids=ids,
            positions=pos,
            original=self.original,
            grid=self.grid,
            compiled=new,
            pack_ms=round(now() - started, 2),
        )
        if new:
            self.contexts[bucket] = Suffix(self.model, self.kv, bucket)
        return inp, *self.contexts[bucket].load(inp, self.end)
