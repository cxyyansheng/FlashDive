"""Stop on an intermediate layer. A failed proposal can resume the exact remaining model blocks."""

import torch
import torch.nn.functional as F
from scale_nar import ParallelPass, ParallelReader

from fast_decode import allocate, capture, project


class Split(ParallelPass):
    def __init__(self, model, kv, length, heads, cut):
        self.cut = cut
        self.saved_x = allocate(1, length, model.config.text_config.hidden_size)
        self.token = allocate(1, 10, dtype=torch.float32)
        self.h = allocate(1, 1, model.config.text_config.hidden_size)
        self.h.zero_()
        self.token.zero_()
        super().__init__(model, kv, length, heads)
        self.rest = capture(self.finish)

    def part(self, x, begin, end, maps=None):
        rope = self.lm.rotary_emb(x, self.position)
        qid = torch.cat((self.last - 1, self.last)).clamp_min(0)
        for i in range(begin, end):
            layer = self.lm.layers[i]
            a = layer.self_attn
            q, k, v = project(a, layer.input_layernorm(x), rope)
            keys, values = self.kv[i].unbind()
            keys[:, :, : self.n].copy_(k)
            values[:, :, : self.n].copy_(v)
            if maps is not None and i in self.head_indices:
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
        return x

    def prefill(self):
        x = torch.where(self.mask, self.vision[0].unsqueeze(0), self.lm.embed_tokens(self.text))
        maps = []
        self.saved_x.copy_(self.part(x, 0, self.cut, maps))
        m = torch.cat(maps, 0)
        assert 0 < m.shape[0] <= 96
        self.maps = F.pad(m, (0, 0, 0, 96 - m.shape[0]))

    def finish(self):
        x = self.part(self.saved_x, self.cut, len(self.lm.layers))
        self.answer = self.lm.norm(x.index_select(1, (self.last - 1).clamp_min(0)))[:, 0]
        self.first = self.head(self.answer).argmax(-1)


class SplitReader(ParallelReader):
    def __init__(self, b, heads, cut):
        super().__init__(b, heads)
        self.context_type = lambda *args: Split(*args, cut)
        self.pending = None

    def read(self, *args):
        self.pending = None
        features = super().read(*args)
        self.pending = (self.active, features[-1])
        return features

    def resume(self):
        assert self.pending
        ctx, dims = self.pending
        self.pending = None
        ctx.rest.replay()
        length = int(ctx.last.item())
        return length, ctx.first, ctx.answer, ctx.position[:, :, length - 1 : length], dims
