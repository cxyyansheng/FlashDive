"""Retrain a spatial readout only on cached attention from the original training set before the cut."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
from nar_fit import grid
from scale_nar import pointer, root


def fit_block(s, tag, cut, iters=430):
    d = root / tag
    filename = d / f"cut{cut}.safetensors"
    width = {8: 4096, 32: 5120}[s]
    heads = sorted(json.loads((d / "heads.json").read_bytes()))
    k = sum(h // (32 if s == 8 else 64) < cut for h in heads)
    assert k >= 4 and len(heads) == 48
    print("CUT", cut, k, len(heads))
    if filename.exists():
        raise FileExistsError("Will not overwrite an existing checkpoint")
    torch.manual_seed(27477)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    data = load_file(str(d / "train.safetensors"), device="cuda:0")
    meta = json.loads((d / "train.json").read_text())
    heat = data["heat"].float()
    heat[:, 2 * k :].zero_()
    data["p"].zero_()
    data["h"].zero_()
    points = grid(*heat.shape[-2:])
    dims = data["dims"].flip(-1).float()[:, None, :]
    valid = (points < dims).all(-1)
    truth = torch.tensor([r[0] or [0.0, 0.0, 0.0, 0.0] for r in meta], device="cuda")[:, None, :].float()
    present = truth[:, 0, 2] > 0.0
    center = (truth[:, :, :2] + truth[:, :, 2:]) * 0.5 * dims
    shift = center - points
    rad = ((truth[:, :, 2:] - truth[:, :, :2]) * dims * 0.18).clamp(0.42, 1.6)
    dist = (-0.5 * (shift / rad).square().sum(-1)).masked_fill(~valid, -1.0e5)
    target = dist.softmax(-1)
    net = pointer(width).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.025, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(iters), eta_min=0.00024)
    for i in range(int(iters)):
        ix = torch.randint(len(heat), (48,), device="cuda")
        keep = present[ix].float()
        scores, offset, act = net(heat[ix], data["p"][ix], data["h"][ix].float(), valid[ix])
        nll = -(scores.log_softmax(1) * target[ix]).sum(1)
        shift_loss = (F.smooth_l1_loss(offset, shift[ix], reduction="none", beta=0.22).sum(-1) * target[ix]).sum(-1)
        loss = ((nll + 1.8 * shift_loss) * keep).mean() + 0.38 * F.binary_cross_entropy_with_logits(
            act, keep, pos_weight=None
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        sched.step()
        if i % 100 == 0:
            print("FIT", i, round(loss.item(), 4))
    save_file(
        net.state_dict(), str(filename), metadata={"kept_heads": str(k), "cut": str(cut), "source": "ShowUI train"}
    )
    print("FITTED", len(meta), int(present.sum()), len(set(m[2] for m in meta)))
    torch.backends.cuda.matmul.allow_tf32 = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True, choices=(8, 32))
    parser.add_argument("--cut", type=int)
    args = parser.parse_args()
    cut = args.cut if args.cut is not None else {8: 25, 32: 53}[args.size]
    if not 0 < cut < {8: 36, 32: 64}[args.size]:
        parser.error("Cut must be strictly inside the model")
    fit_block(args.size, f"pointer{args.size}", cut)
