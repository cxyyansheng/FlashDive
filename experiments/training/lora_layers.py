"""Small Q and V LoRA updates, anchored by greedy-model token distributions. No frozen weight is overwritten on disk."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
import math

from fast_decode import TOKEN_IDS


class LowRank(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, layer.in_features, device="cuda"))
        self.B = nn.Parameter(torch.zeros(layer.out_features, rank, device="cuda"))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        low = F.linear(x, self.A.to(x.dtype))
        return F.linear(F.dropout(low, p=0.05, training=self.training), self.B.to(x.dtype))


class Adapter(nn.Module):
    def __init__(self, g, tail, rank):
        super().__init__()
        assert 1 <= tail <= 8 and rank in (4, 8, 16)
        self.tail = tail
        self.rank = rank
        for i, b in enumerate(g.model.model.language_model.layers[-tail:]):
            for name in ("q_proj", "v_proj"):
                self.add_module(f"b{i}_{name}", LowRank(getattr(b.self_attn, name), rank))

    def forward(self, g, x, pos, idx):
        lm = g.model.model.language_model
        rope = lm.rotary_emb(x, pos)
        batch, seq, _ = x.shape
        for i, b in enumerate(lm.layers[-self.tail :]):
            a = b.self_attn
            u = b.input_layernorm(x)
            shape = batch, seq, -1, a.head_dim
            q = a.q_norm((a.q_proj(u) + getattr(self, f"b{i}_q_proj")(u)).view(shape)).transpose(1, 2)
            k = a.k_norm(a.k_proj(u).view(shape)).transpose(1, 2)
            v = (a.v_proj(u) + getattr(self, f"b{i}_v_proj")(u)).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *rope)
            h = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=a.scaling, enable_gqa=True)
            x = x + a.o_proj(h.transpose(1, 2).reshape(batch, seq, -1))
            x = x + b.mlp(b.post_attention_layernorm(x))
        t = x[torch.arange(batch, device="cuda")[:, None], idx]
        return g.model.lm_head(lm.norm(t)).float()


def batches(bank, rng, size):
    groups = []
    for length, entries in bank.items():
        ids = list(range(len(entries)))
        rng.shuffle(ids)
        groups.extend((length, ids[i : i + size]) for i in range(0, len(ids), size))
    rng.shuffle(groups)
    for length, ids in groups:
        fields = list(zip(*(bank[length][idx] for idx in ids), strict=True))
        yield length, ids, [torch.stack(column, dim=1 if i == 1 else 0).cuda() for i, column in enumerate(fields)]


def anchor(model, g, bank, batch):
    result = {}
    model.eval()
    with torch.no_grad():
        for length, ids, (x, pos, idx, _label, _weight) in batches(bank, random.Random(4321), batch):
            logits = model(g, x, pos, idx)
            prob = logits.index_select(-1, torch.tensor(TOKEN_IDS, device="cuda")).softmax(-1)
            assert torch.isfinite(prob).all()
            for i, v in zip(ids, prob.unbind(), strict=True):
                result[length, i] = v
    return result
