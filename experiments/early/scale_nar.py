"""One frozen VLM prefill. Parallel location map, subpatch residuals and click / decline outputs."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from fast_decode import Context, project

root = Path(__file__).resolve().parents[2] / "gpu" / "generated"


class ParallelPass(Context):
    keep_prefix = False

    def __init__(self, model, kv, length, heads):
        self.selected = {}
        cfg = model.config.text_config
        self.group = cfg.num_attention_heads // cfg.num_key_value_heads
        for z in heads:
            layer, head = divmod(z, cfg.num_attention_heads)
            self.selected.setdefault(layer, []).append(head)
        self.head_indices = {k: torch.tensor(v, device="cuda") for k, v in self.selected.items()}
        super().__init__(model, kv, length)

    def prefill(self):
        x = torch.where(self.mask, self.vision[0].unsqueeze(0), self.lm.embed_tokens(self.text))
        rope = self.lm.rotary_emb(x, self.position)
        maps = []
        qid = torch.cat((self.last - 1, self.last)).clamp(min=0)
        for i, layer in enumerate(self.lm.layers):
            a = layer.self_attn
            q, k, v = project(a, layer.input_layernorm(x), rope)
            if self.keep_prefix:
                keys, values = self.kv[i].unbind()
                keys[:, :, : self.n].copy_(k)
                values[:, :, : self.n].copy_(v)
            if i in self.head_indices:
                ids = self.head_indices[i]
                qs = q[0].index_select(1, qid).index_select(0, ids)
                ks = k[0].index_select(0, ids // self.group)
                maps.append(torch.bmm(qs, ks.transpose(1, 2)).flatten(0, 1) * a.scaling)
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
                scale=a.scaling,
            )[0]
            x = x + a.o_proj(h.reshape(1, self.n, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            if i < 3:
                x.add_(self.vision[i + 1].unsqueeze(0))
        if self.keep_prefix:
            self.answer = self.lm.norm(x.index_select(1, (self.last - 1).clamp(min=0)))[:, 0]
            self.first = self.head(self.answer).argmax(-1)
        self.h = self.lm.norm(x.index_select(1, self.last))
        self.token = F.linear(self.h[:, 0], self.head.weight[15:25]).float().softmax(-1)
        self.maps = torch.cat(maps, 0)


class SavedPass(ParallelPass):
    keep_prefix = True


class ParallelReader:
    context_type = ParallelPass

    def __init__(self, b, heads):
        self.b = b
        self.heads = sorted(heads)
        self.ctx = {}

    def read(self, raw, goal, edge=800):
        b = self.b
        g = b.core
        if g.screen_cache:
            g.screen_cache.raw = None
        with b.enable():
            inp = g.encoder.read(raw, goal, edge)
            inp["ids"] = F.pad(inp["ids"], (0, 1), value=58)
            pos = inp["positions"]
            inp["positions"] = torch.cat((pos, pos[:, :, -1:] + 1), -1)
            width = 128 * ((inp["ids"].shape[1] + 127) // 128)
            if width not in self.ctx:
                self.ctx[width] = self.context_type(g.model, g.kv, width, self.heads)
            ctx = self.ctx[width]
            self.active = ctx
            p, hidden = ctx.load(inp)
            if ctx.keep_prefix:
                length = inp["ids"].shape[1] - 1
                self.saved = (length, ctx.first, ctx.answer, ctx.position[:, :, length - 1 : length], inp["original"])
            h, w = [k // 2 for k in inp["grid"]]
            f = inp["first"]
            heat = ctx.maps[:, f : f + h * w].reshape(-1, h, w).float()
            heat = ((heat - heat.mean((1, 2), keepdim=True)) / heat.std((1, 2), keepdim=True).clamp_min(0.1)).clamp(
                -5, 8
            )
            return heat, p[0], hidden[0], inp["original"]


def pointer(width):
    from nar_fit import Pointer

    p = Pointer()
    p.reject = nn.Sequential(nn.LayerNorm(width, elementwise_affine=False), nn.Dropout(0.45), nn.Linear(width, 1))
    return p
