"""Tiny spatial pointer. Only training-part images; the rejection training labels are weak swaps."""

import torch
from torch import nn


class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Dropout2d(0.15), nn.Conv2d(96, 48, 1), nn.SiLU(), nn.Conv2d(48, 32, 3, padding=1), nn.SiLU()
        )
        self.score = nn.Conv2d(32, 3, 1)
        self.act = nn.Sequential(nn.Linear(34, 20), nn.SiLU(), nn.Linear(20, 1))
        self.reject = nn.Sequential(nn.LayerNorm(2560, elementwise_affine=False), nn.Dropout(0.45), nn.Linear(2560, 1))

    def forward(self, x, prior, hidden, mask):
        z = self.body(x).flatten(2)
        y = self.score(z.view(x.shape[0], 32, x.shape[2], x.shape[3])).flatten(2)
        patch = y[:, 0].masked_fill(~mask, -1e5)
        off = y[:, 1:].tanh().transpose(1, 2) * 0.85
        prob = patch.softmax(-1)
        agg = torch.bmm(z, prob[:, :, None]).squeeze(-1)
        features = torch.cat([agg, prior[:, :1], prior.max(-1, keepdim=True).values], 1)
        click = (self.act(features) + 0.4 * self.reject(hidden)).squeeze(-1)
        return patch, off, click


def grid(height, width):
    xy = torch.stack(torch.meshgrid(torch.arange(width), torch.arange(height), indexing="xy"), -1)
    return xy.cuda().reshape(-1, 2).float() + 0.5


def predict(net, reader, raw, goal, edge):
    x, p, h, dims = reader.read(raw, goal, edge)
    height, width = x.shape[-2:]
    pts = grid(height, width)
    mask = torch.ones((1, len(pts)), device="cuda", dtype=torch.bool)
    pred, offset, action = net(x[None], p[None], h[None].float(), mask)
    peak = pts.index_select(0, pred[0].argmax().view(1))
    near = (pts - peak).abs().max(-1).values <= 1
    weights = (1.75 * pred[0]).masked_fill(~near, -1e5).softmax(0)
    center = (weights[:, None] * (pts + offset[0])).sum(0)
    xx, yy, prob, p0, maxp = torch.cat((center, action.sigmoid(), p[:1], pred[0].softmax(0).amax().view(1))).tolist()
    xy = [int(xx * dims[0] / width), int(yy * dims[1] / height)]
    if not (0 < xy[0] < dims[0] and 0 < xy[1] < dims[1]):
        xy = None
    return dict(point=xy if prob >= 0.5 else None, proposed=xy, act=prob, p0=p0, peak=maxp, dims=dims)
