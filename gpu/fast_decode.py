"""Verified greedy decoding for small, single-image Qwen3-VL action requests.

Every proposed token must match a full-vocabulary argmax of the main model. The draft
head may change speed. It has no authority to select an unverified coordinate.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

from cooperative import checkpoint
from fast_vision import ScreenEncoder, allocate, capture, now
from focus import PHOTO_EDGE

LIMIT = 2304 if PHOTO_EDGE == 1408 else 1536
MAX_RESPONSE = 16
TOKEN_IDS = [*range(15, 25), 11, 220, 58, 60, 151645]


class Draft(nn.Module):
    def __init__(self, path: Path, hidden_size: int | None = None) -> None:
        super().__init__()
        tensors = load_file(str(path))
        width = tensors["mean"].numel()
        if width not in (2560, 4096, 5120) or hidden_size is not None and width != hidden_size:
            raise ValueError("当前模型和草稿头尺寸不匹配")
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.register_buffer("table", torch.tensor(TOKEN_IDS))
        self.core = nn.Sequential(nn.Identity(), nn.Linear(width + 31, 128), nn.SiLU(), nn.Linear(128, 60))
        self.load_state_dict(tensors)
        if self.table.tolist() != TOKEN_IDS:
            raise ValueError("坐标草稿头的词表不兼容")
        self.register_buffer("index", torch.arange(16), persistent=False)

    def scores(self, hidden: torch.Tensor, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        h = ((hidden.float() - self.mean) * self.scale).clamp(-5, 5)
        tok = (token[:, None] == self.table).float() * 8
        step = (pos[:, None] == self.index).float() * 8
        return self.core(torch.cat((h, tok, step), dim=1)).view(4, -1)

    def forward(self, hidden: torch.Tensor, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.table[self.scores(hidden, token, pos)[:2].argmax(-1)]


def project(a: Any, x: torch.Tensor, rope: tuple) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = (1, x.shape[1], -1, a.head_dim)
    q = a.q_norm(a.q_proj(x).view(shape)).transpose(1, 2)
    k = a.k_norm(a.k_proj(x).view(shape)).transpose(1, 2)
    v = a.v_proj(x).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rope)
    return q, k, v


class Context:
    """Single-image prefill. Right padding is strictly causal and excluded from the generated prefix."""

    def __init__(self, model: Any, kv: torch.Tensor, length: int) -> None:
        self.n = length
        self.lm = model.model.language_model
        self.head = model.lm_head
        self.kv = kv
        self.text = allocate(1, length, dtype=torch.long)
        self.position = allocate(3, 1, length, dtype=torch.long)
        self.last = allocate(1, dtype=torch.long)
        self.mask = allocate(1, length, 1, dtype=torch.bool)
        self.vision = allocate(4, length, self.lm.config.hidden_size)
        self.graph = capture(self.prefill)

    def prefill(self) -> None:
        x = torch.where(self.mask, self.vision[0].unsqueeze(0), self.lm.embed_tokens(self.text))
        rope = self.lm.rotary_emb(x, self.position)
        for i, layer in enumerate(self.lm.layers):
            attn = layer.self_attn
            q, k, v = project(attn, layer.input_layernorm(x), rope)
            keys, values = self.kv[i].unbind()
            keys[:, :, : self.n].copy_(k)
            values[:, :, : self.n].copy_(v)
            h = torch.ops.aten._flash_attention_forward(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                None,
                None,
                self.n,
                self.n,
                0.0,
                True,
                False,
                scale=attn.scaling,
            )[0]
            x = x + attn.o_proj(h.reshape(1, self.n, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            if i < 3:
                x.add_(self.vision[i + 1].unsqueeze(0))
        self.h = self.lm.norm(x.index_select(1, self.last))
        self.token = self.head(self.h)[:, 0].argmax(-1)

    def load(self, inp: dict) -> tuple[torch.Tensor, torch.Tensor]:
        n = inp["ids"].shape[1]
        features = inp["features"]
        start = inp["first"]
        end = start + features[0].shape[0]
        if len(features) != 4 or end > n:
            raise ValueError("视觉特征形状与输入不符")
        self.text[:, :n].copy_(inp["ids"])
        self.position[:, :, :n].copy_(inp["positions"])
        self.mask.zero_()
        self.mask[:, start:end].fill_(True)
        self.vision.zero_()
        for i, feat in enumerate(features):
            self.vision[i, start:end].copy_(feat)
        self.last.fill_(n - 1)
        self.graph.replay()
        return self.token, self.h[:, 0]


class Verify:
    """Each replay reads the generated prefix plus a short causal continuation."""

    def __init__(self, model: Any, kv: torch.Tensor, width: int = 3) -> None:
        if width not in (3, 5, 9):
            raise ValueError("Invalid verification width")
        self.width = width
        self.lm = model.model.language_model
        self.head = model.lm_head
        self.kv = kv
        self.tokens = allocate(1, width, dtype=torch.long)
        self.at = allocate(1, dtype=torch.long)
        self.position = allocate(3, 1, 1, dtype=torch.long)
        self.steps = torch.arange(width, device="cuda")
        self.cq = torch.tensor([0, width], device="cuda", dtype=torch.int32)
        self.ck = torch.tensor([0, LIMIT], device="cuda", dtype=torch.int32)
        self.graph = capture(self.forward)

    def forward(self) -> None:
        x = self.lm.embed_tokens(self.tokens)
        rope = self.lm.rotary_emb(x, self.position + self.steps)
        update = self.at + self.steps
        used = (self.at + self.width).int()
        for i, layer in enumerate(self.lm.layers):
            attn = layer.self_attn
            q, k, v = project(attn, layer.input_layernorm(x), rope)
            keys, values = self.kv[i].unbind()
            keys.index_copy_(2, update, k)
            values.index_copy_(2, update, v)
            h = torch.ops.aten._flash_attention_forward(
                q[0].transpose(0, 1),
                keys[0].transpose(0, 1),
                values[0].transpose(0, 1),
                self.cq,
                self.ck,
                self.width,
                LIMIT,
                0.0,
                True,
                False,
                scale=attn.scaling,
                seqused_k=used,
            )[0]
            x = x + attn.o_proj(h.reshape(1, self.width, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        self.h = self.lm.norm(x)
        self.best = self.head(self.h)[0].argmax(-1)

    def run(self, token: torch.Tensor, proposal: torch.Tensor) -> list[int]:
        self.tokens[0, :1].copy_(token)
        self.tokens[0, 1:].copy_(proposal)
        self.graph.replay()
        return torch.cat([self.best, proposal]).tolist()


class Grounder:
    def __init__(
        self,
        model: Any,
        processor: Any,
        proposal: Path | None,
        schedule: Path | None = None,
        branch_width: int = 16,
        attention: str = "sdpa",
        reuse_screen: bool = False,
    ) -> None:
        self.model = model
        self.tokenizer = processor.tokenizer
        self.encoder = ScreenEncoder(model, processor)
        cfg = model.config.text_config
        self.kv = allocate(cfg.num_hidden_layers, 2, 1, cfg.num_key_value_heads, LIMIT, cfg.head_dim)
        self.prompts: dict[int, Context] = {}
        self.prompt_capacity = 4
        self.draft = Draft(proposal, cfg.hidden_size).eval().cuda() if proposal else None
        self.branches = None
        self.check = None
        chain = int(os.environ.get("SKY_DRAFT_TOKENS", "0"))
        if chain and self.draft:
            from causal_draft import CausalDraft

            self.branches = CausalDraft(model, self.kv, self.draft, chain)
        elif schedule and self.draft:
            from tree_decode import BranchingVerifier

            self.branches = BranchingVerifier(model, self.kv, self.draft, schedule, branch_width, attention)
        else:
            self.check = Verify(model, self.kv)
        self.screen_cache = None
        if reuse_screen:
            from fast_prefix import SameScreen

            self.screen_cache = SameScreen(self.encoder, self.kv)
        self.positions = torch.arange(16, device="cuda")
        self.separator = torch.tensor([11, 220], device="cuda")
        self.fallback = torch.tensor([15, 15], device="cuda")
        if self.tokenizer.encode("[0, ]", add_special_tokens=False) != [58, 15, 11, 220, 60]:
            # Tokenizers can merge a space with ']'. Only individual IDs are required.
            if any(self.tokenizer.decode([i]) != s for i, s in zip([58, 15, 11, 220, 60], "[0, ]", strict=True)):
                raise ValueError("视觉输出词表不兼容")
        eos = model.generation_config.eos_token_id
        self.end = set(eos if isinstance(eos, list) else [eos])

    @torch.inference_mode()
    def locate(self, raw: bytes | torch.Tensor, goal: str, edge: int) -> dict:
        t = now()
        memo = self.screen_cache
        if memo is not None and not isinstance(raw, bytes):
            memo.raw = None
            memo = None
        known = memo.lookup(raw, edge, goal) if memo else None
        if known is not None:
            inp, token, hidden, position = known
            length = inp["ids"].shape[1]
        else:
            inp = self.encoder.read(raw, goal, edge)
            length = inp["ids"].shape[1]
            bucket = 128 * ((length + 127) // 128)
            if bucket > LIMIT or length + MAX_RESPONSE + 3 > LIMIT:
                raise ValueError("视觉请求过长，请缩短指令")
            if bucket not in self.prompts:
                if len(self.prompts) >= self.prompt_capacity:
                    del self.prompts[next(iter(self.prompts))]
                self.prompts[bucket] = Context(self.model, self.kv, bucket)
                inp["compiled"] = True
            ctx = self.prompts[bucket]
            token, hidden = ctx.load(inp)
            position = ctx.position[:, :, length - 1 : length]
            if memo:
                memo.remember(raw, edge, inp)
        if self.branches is not None and length + MAX_RESPONSE + self.branches.width > LIMIT:
            raise ValueError("视觉请求超出并行验证容量")
        token.item()
        prefilled = now()
        if self.branches is not None:
            ids, rounds, accepted = self.branches.run(token, hidden, length, position, self.end)
        else:
            ids, rounds, accepted = self.chain(token, hidden, length, position)
        answer = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
        match = re.fullmatch(r"\[\s*([0-9]{1,4})\s*,\s*([0-9]{1,4})\s*\]", answer)
        point = None
        if match and max(map(int, match.groups())) < 1000:
            point = [int(v) * n // 1000 for v, n in zip(match.groups(), inp["original"], strict=True)]
        return {
            "point": point,
            "compiled": inp["compiled"],
            "rounds": rounds,
            "accepted": accepted,
            "tree_width": self.branches.width if self.branches else 0,
            "reused_screen": known is not None,
            "pack_ms": inp["pack_ms"],
            "prefill_ms": round(prefilled - t, 2),
            "decode_ms": round(now() - prefilled, 2),
            "grid": inp["grid"],
            "assisted_draft": self.draft is not None,
        }

    def chain(
        self, token: torch.Tensor, hidden: torch.Tensor, length: int, position: torch.Tensor
    ) -> tuple[list[int], int, int]:
        verifier = self.check
        assert verifier is not None
        verifier.position.copy_(position)
        verifier.position.add_(1)
        verifier.at.fill_(length)
        ids = [int(token)]
        rounds = accepted = 0
        while len(ids) < MAX_RESPONSE and ids[-1] not in self.end:
            checkpoint("plain")
            if ids[-1] == 60 and ids[0] == 58:
                break
            if len(ids) == 4 and all(15 <= v <= 24 for v in ids[1:]):
                proposal = self.separator
            elif self.draft is not None:
                proposal = self.draft(hidden, token, self.positions[len(ids) - 1 : len(ids)])
            else:
                proposal = self.fallback
            values = verifier.run(token, proposal)
            rounds += 1
            for j, value in enumerate(values[:3]):
                ids.append(value)
                if j == 2 or value in self.end or value == 60 or len(ids) == MAX_RESPONSE or value != values[j + 3]:
                    token = verifier.best[j : j + 1]
                    hidden = verifier.h[0, j : j + 1]
                    verifier.position.add_(j + 1)
                    verifier.at.add_(j + 1)
                    break
                accepted += 1
        return ids, rounds, accepted
