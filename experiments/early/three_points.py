"""Three model-only proposals from a single forward pass. No surface structure enters this function."""

from typing import Any

import torch
from nar_fit import grid


def candidates(net: Any, reader: Any, raw: bytes, goal: str, edge: int) -> dict:
    x, p, hidden, dims = reader.read(raw, goal, edge)
    h, w = x.shape[-2:]
    pts = grid(h, w)
    mask = torch.ones((1, len(pts)), device=x.device, dtype=torch.bool)
    scores, offsets, gate = net(x[None], p[None], hidden[None].float(), mask)
    logit = scores[0]
    centers = pts + offsets[0]
    peak = logit.argmax().view(1)
    distance = (pts - pts.index_select(0, peak)).abs().amax(-1)
    near = distance <= 1
    weights = (1.75 * logit).masked_fill(~near, -1e5).softmax(0)
    point = (weights[:, None] * centers).sum(0)
    # The second point tests a small target, the third covers a different high-scoring region.
    local = centers.index_select(0, peak)[0]
    alternate = logit.masked_fill(near, -1e5).argmax().view(1)
    neighbor = (pts - pts.index_select(0, alternate)).abs().amax(-1) <= 1
    shifted = (1.75 * logit).masked_fill(~neighbor, -1e5).softmax(0)
    other = (shifted[:, None] * centers).sum(0)
    batch = torch.cat((point, local, other, gate.sigmoid(), logit.softmax(0).amax().view(1))).tolist()
    confidence = batch[6]

    def coordinate(i: int) -> list[int] | None:
        a, b = int(batch[i] * dims[0] / w), int(batch[i + 1] * dims[1] / h)
        return [a, b] if confidence >= 0.5 and 0 < a < dims[0] and 0 < b < dims[1] else None

    return dict(point=coordinate(0), local=coordinate(2), other=coordinate(4), act=confidence, peak=batch[7], dims=dims)
