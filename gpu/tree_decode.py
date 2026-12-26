"""Verify a set of candidate digit paths in parallel using a branch-specific attention mask."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from cooperative import checkpoint
from fast_decode import LIMIT, MAX_RESPONSE, Draft, project
from fast_vision import allocate, capture
from proposal_tree import commit, layout


class BranchingVerifier:
    """The small proposal head is never allowed to pick an output token by itself."""

    def __init__(
        self,
        model: Any,
        kv: torch.Tensor,
        draft: Draft,
        schedule: Path,
        width: int = 16,
        attention: str = "sdpa",
    ) -> None:
        if width not in (4, 8, 12, 16, 24, 32) or attention not in ("sdpa", "bmm"):
            raise ValueError("不支持的草稿参数")
        plan = json.loads(schedule.read_text(encoding="utf-8")).get(f"n{width}s1")
        if not plan or len(plan) != MAX_RESPONSE - 1 or any(len(group) != width for group in plan):
            raise ValueError("草稿树配置不完整")
        self.trees = [layout(group) for group in plan]
        self.lm = model.model.language_model
        self.head = model.lm_head
        self.kv = kv
        self.draft = draft
        self.width = width
        self.attention = attention
        cfg = self.lm.config
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.dim = cfg.head_dim
        self.group, remainder = divmod(self.heads, self.kv_heads)
        if remainder or self.group < 1 or tuple(kv.shape[3::2]) != (self.kv_heads, self.dim):
            raise ValueError("模型的查询头和键值头数量与并行验证器不匹配")
        self.depths = torch.tensor([t.depths for t in self.trees], device="cuda")
        self.ranks = torch.tensor([t.ranks for t in self.trees], device="cuda")
        self.ancestors = torch.tensor([t.ancestors for t in self.trees], device="cuda")
        self.rows = torch.arange(width, device="cuda")
        self.cols = torch.arange(LIMIT, device="cuda")
        self.at = allocate(1, dtype=torch.long)
        self.step = allocate(1, dtype=torch.long)
        self.position = allocate(3, 1, 1, dtype=torch.long)
        self.last = allocate(1, dtype=torch.long)
        self.hidden = allocate(1, cfg.hidden_size)
        self.paths: dict[tuple[int, ...], torch.Tensor] = {}
        self.graph = capture(self.forward)

    def attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: float
    ) -> torch.Tensor:
        # Flatten the query heads sharing each KV head into the sequence dimension.
        x = q.reshape(1, self.kv_heads, self.group * self.width, self.dim)
        if self.attention == "sdpa":
            h = F.scaled_dot_product_attention(x, k, v, attn_mask=mask, scale=scale)
        else:
            logits = x @ k.transpose(-1, -2)
            weights = (logits.float() * scale + mask).softmax(-1).to(v.dtype)
            h = weights @ v
        return h.reshape(1, self.heads, self.width, self.dim).transpose(1, 2).reshape(1, self.width, -1)

    def forward(self) -> None:
        width = self.width
        depth = self.depths.index_select(0, self.step)[0]
        ranking = self.ranks.index_select(0, self.step)[0]
        local = self.ancestors.index_select(0, self.step)[0]
        scores = self.draft.scores(self.hidden, self.last, self.step)
        top = scores.topk(8, dim=1).indices.flatten()
        proposals = self.draft.table[top[ranking]]
        proposals[0].copy_(self.last[0])
        offset = self.at + self.rows
        # Forbid siblings and all stale columns beyond the actual prefix, including padded prefill.
        visible = (self.cols < self.at).expand(width, -1).clone()
        visible.index_copy_(1, offset, local)
        bias = torch.where(visible, 0.0, -torch.inf).to(torch.bfloat16)
        bias = bias.repeat(self.group, 1).view(1, 1, self.group * width, -1)
        x = self.lm.embed_tokens(proposals[None])
        rope = self.lm.rotary_emb(x, self.position + depth)
        for i, layer in enumerate(self.lm.layers):
            a = layer.self_attn
            q, k, v = project(a, layer.input_layernorm(x), rope)
            keys, values = self.kv[i].unbind()
            keys.index_copy_(2, offset, k)
            values.index_copy_(2, offset, v)
            x = x + a.o_proj(self.attend(q, keys, values, bias, a.scaling))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        self.output = self.lm.norm(x)[0]
        self.best = self.head(self.output).argmax(-1)
        self.tokens = torch.stack((proposals, self.best))

    @torch.inference_mode()
    def run(
        self,
        token: torch.Tensor,
        hidden: torch.Tensor,
        length: int,
        position: torch.Tensor,
        eos: set[int],
    ) -> tuple[list[int], int, int]:
        if length + MAX_RESPONSE + self.width > LIMIT:
            raise ValueError("剩余上下文不足以并行验证")
        self.position.copy_(position)
        self.position.add_(1)
        self.at.fill_(length)
        ids = [int(token)]
        stop = eos | {60} if ids[0] == 58 else eos
        rounds = 0
        while len(ids) < MAX_RESPONSE and ids[-1] not in stop:
            checkpoint("tree")
            index = len(ids) - 1
            self.step.fill_(index)
            self.last.copy_(token)
            self.hidden.copy_(hidden)
            self.graph.replay()
            predicted, main = self.tokens.tolist()
            output, nodes = commit(self.trees[index], predicted, main, stop, MAX_RESPONSE - len(ids))
            ids.extend(output)
            rounds += 1
            if ids[-1] in stop or len(ids) >= MAX_RESPONSE:
                break
            count = len(nodes)
            # Child IDs are strictly increasing. A noncontiguous path needs KV compaction.
            if nodes[-1] != count - 1:
                key = tuple(nodes)
                if key not in self.paths:
                    self.paths[key] = torch.tensor(nodes, device="cuda")
                active = self.kv.index_select(4, self.paths[key] + self.at)
                start = length + index
                self.kv[:, :, :, :, start : start + count].copy_(active)
            self.position.add_(count)
            self.at.add_(count)
            token = self.best[nodes[-1] : nodes[-1] + 1]
            hidden = self.output[nodes[-1] : nodes[-1] + 1]
        return ids, rounds, len(ids) - 1 - rounds
