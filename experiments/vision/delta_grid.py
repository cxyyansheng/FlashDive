"""Experimental image-only ViT recomputation of changed regions. Never dispatch these test results."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
import torch
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision as rotate

from fast_vision import Grid, allocate, capture


def run_step(block, x, cos, sin, original=None, changed=None):
    a = block.attn
    z = a.qkv(block.norm1(x)).reshape(x.shape[0], 3, a.num_heads, -1)
    q, k, v = z.permute(1, 0, 2, 3).unbind()
    q, k = rotate(q, k, cos, sin)
    if changed is None:
        original[0].copy_(k)
        original[1].copy_(v)
    else:
        k = original[0].index_copy(0, changed, k)
        v = original[1].index_copy(0, changed, v)
    y = F.scaled_dot_product_attention(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None], is_causal=False, scale=a.scaling
    )
    x = x + a.proj(y[0].transpose(0, 1).reshape(x.shape[0], -1).contiguous())
    return x + block.mlp(block.norm2(x))


class Refresh:
    """Compare against one immutable reference. Rebuild on large changes, never accumulate drift."""

    def __init__(self, ref, keep):
        self.ref = ref
        self.keep = keep
        self.selected = torch.arange(keep, device="cuda")
        self.indices = torch.arange(4, device="cuda")[None]
        self.graph = capture(self.recompute)

    def recompute(self):
        ref = self.ref
        n = ref.net
        idx = (4 * self.selected[:, None] + self.indices).reshape(-1)
        x = n.patch_embed(ref.buffer.index_select(0, idx)) + ref.position.index_select(0, idx)
        cos, sin = [r.index_select(0, idx) for r in ref.rope]
        extra = []
        for i, b in enumerate(n.blocks):
            x = run_step(b, x, cos, sin, ref.saved[i], idx)
            if i in ref.layers:
                extra.append(n.deepstack_merger_list[ref.layers[i]](x))
        live = (n.merger(x), *extra)
        self.outputs = tuple(base.index_copy(0, self.selected, v) for base, v in zip(ref.original, live, strict=True))

    def run(self, mask):
        # Fill any spare slots with near neighbors to include local context.
        h, w = self.ref.shape
        wanted = mask.float()
        near = F.avg_pool2d(wanted.view(1, 1, h, w), 5, stride=1, padding=2).view(-1)
        indices = (wanted * 2 + near).topk(self.keep).indices.sort().values
        self.selected.copy_(indices)
        self.graph.replay()
        return self.outputs


class DeltaGrid:
    def __init__(self, net, height, width):
        self.net = net
        self.h, self.w = height, width
        n = height * width
        self.count = n // 4
        self.shape = (height // 2, width // 2)
        self.standard = Grid(net, height, width)
        self.buffer = self.standard.buffer
        self.ref = allocate(n, 1536)
        self.position = self.standard.position
        self.rope = self.standard.rope
        self.layers = self.standard.layers
        a = net.blocks[0].attn
        self.saved = allocate(len(net.blocks), 2, n, a.num_heads, a.head_dim)
        self.graph = capture(self.prime)
        self.budgets = {m: Refresh(self, m) for m in (96,) if m < self.count}
        self.policy = "full"
        self.ready = False

    def prime(self):
        self.ref.copy_(self.buffer)
        net = self.net
        x = net.patch_embed(self.buffer) + self.position
        extra = []
        for i, block in enumerate(net.blocks):
            x = run_step(block, x, *self.rope, self.saved[i])
            if i in self.layers:
                extra.append(net.deepstack_merger_list[self.layers[i]](x))
        self.original = (net.merger(x), *extra)

    def run(self, patches):
        self.updated = 0
        self.dirty = None
        self.route = self.policy
        if self.policy == "full":
            return self.standard.run(patches)
        if self.policy == "prime":
            self.buffer.copy_(patches)
            self.graph.replay()
            self.ready = True
            return self.original
        if not self.ready:
            raise ValueError("reference not prepared")
        if self.policy != "delta":
            raise ValueError("Use full, prime or delta")
        mask = (self.ref != patches).view(self.count, -1).any(dim=1)
        self.dirty = changed = int(mask.sum())
        if not changed:
            self.route = "exact"
            return self.original
        for size, routine in self.budgets.items():
            if changed <= size:
                self.route = f"k{size}"
                self.updated = size
                self.buffer.copy_(patches)
                return routine.run(mask)
        self.route = "global"
        return self.standard.run(patches)

    def validate(self, patches):
        self.policy = "full"
        a = [x.clone() for x in self.run(patches)]
        self.policy = "prime"
        b = self.run(patches)
        diffs = [float((x.float() - y.float()).abs().max()) for x, y in zip(a, b, strict=True)]
        cos = [
            float(F.cosine_similarity(x.float().flatten(), y.float().flatten(), 0)) for x, y in zip(a, b, strict=True)
        ]
        print("SAME_VIEW", diffs, cos, flush=True)
        assert min(cos) > 0.99
