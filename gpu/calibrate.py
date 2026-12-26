"""Build an optional multi-token proposal head from the frozen model's own predictions.

Requires only the local model. No screenshot files, ground truth boxes or network access are needed.
The primary model still verifies every emitted token during inference.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from fast_decode import MAX_RESPONSE, TOKEN_IDS, Context, Draft, Grounder
from proposal_tree import layout
from worker import Model


def screen(seed: int) -> tuple[bytes, str]:
    """Create varied mock controls. Never pass their positions to the teacher or the student."""
    rng = random.Random(seed)
    w, h = rng.choice([(512, 512), (640, 384), (576, 448)])
    dark = rng.random() < 0.34
    img = Image.new("RGB", (w, h), "#1f2535" if dark else "#edf2f6")
    pen = ImageDraw.Draw(img)
    names = [
        "Apply",
        "File",
        "Help",
        "Tools",
        "Text",
        "Download",
        "Settings",
        "Undo",
        "Profile",
        "Play",
        "Go",
        "Save",
        "View",
        "Close",
        "Next",
        "Filter",
        "Add",
        "Home",
        "Start",
        "Zoom",
        "Search",
        "Insert",
        "Info",
    ]
    colors = {"blue": "#2050ed", "red": "#dc2839", "green": "#15a15a", "gold": "#e3aa24", "purple": "#862ad9"}
    rng.shuffle(names)
    font = ImageFont.load_default(size=rng.randrange(14, 21))
    cols = rng.randint(3, 5)
    rows = rng.randint(3, 6)
    slots = rng.sample(range(cols * rows), min(cols * rows, len(names), rng.randint(5, 20)))
    for idx, slot in enumerate(slots):
        top = math.floor(slot / cols) * h // rows + rng.randrange(4, 14)
        left = (slot % cols) * w // cols + rng.randrange(4, 14)
        x = left + rng.randint(60, w // cols - 16)
        y = top + rng.randint(29, h // rows - 16)
        pen.rounded_rectangle((left, top, x, y), radius=rng.randint(1, 9), fill="#394658" if dark else "white")
        pen.text(
            ((left + x) // 2, (top + y) // 2), names[idx], fill="white" if dark else "#151b2a", font=font, anchor="mm"
        )
    if seed % 4 == 0:
        color = rng.choice(list(colors))
        size = rng.randint(31, 76)
        x, y = rng.randrange(w - size), rng.randrange(h - size)
        pen.rectangle((x, y, x + size, y + size), fill=colors[color])
        goal = f"Click the {color} square."
    else:
        label = rng.choice(names[: len(slots)])
        goal = rng.choice([f'Click "{label}".', f"Locate {label}.", f"点击「{label}」按钮", f"Open {label}"])
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(80, 94))
    return buf.getvalue(), goal


@torch.inference_mode()
def teach(teacher: Grounder, seed: int) -> tuple[list[int], list[torch.Tensor]]:
    raw, goal = screen(seed)
    data = teacher.encoder.read(raw, goal, 512)
    n = data["ids"].shape[1]
    bucket = ((n + 127) // 128) * 128
    if bucket not in teacher.prompts:
        teacher.prompts[bucket] = Context(teacher.model, teacher.kv, bucket)
    ctx = teacher.prompts[bucket]
    token, hidden = ctx.load(data)
    v = teacher.check
    if v is None:
        raise ValueError("必须使用完整的主模型作为教师")
    v.position.copy_(ctx.position[:, :, n - 1 : n])
    v.position.add_(1)
    v.at.fill_(n)
    ids = [int(token)]
    states = []
    while len(ids) < MAX_RESPONSE and ids[-1] not in teacher.end and ids[-1] != 60:
        if ids[-1] not in TOKEN_IDS:
            break
        states.append(hidden[0].clone())
        best = v.run(token, teacher.fallback)
        ids.append(best[0])
        v.position.add_(1)
        v.at.add_(1)
        token, hidden = v.best[:1], v.h[0, :1]
    return ids, states


def rows(teacher: Grounder, count: int) -> tuple[torch.Tensor, ...]:
    states, data = [], []
    accepted = 0
    for seed in range(count):
        ids, h = teach(teacher, seed + 632000)
        if ids[0] == 58 and ids[-1] == 60 and all(v in TOKEN_IDS for v in ids):
            encoded = [TOKEN_IDS.index(v) for v in ids]
            for i, z in enumerate(h):
                labels = encoded[i + 1 : i + 5]
                data.append([encoded[i], i, *labels, *([-100] * (4 - len(labels)))])
                states.append(z)
            accepted += 1
        if seed % 100 == 99 or seed == count - 1:
            print(f"校准样本 {seed + 1}/{count}，完整回答 {accepted}", flush=True)
    if accepted < count // 2:
        raise RuntimeError("坐标输出格式与校准程序不匹配，已停止")
    values = torch.tensor(data, device="cuda", dtype=torch.long)
    return torch.stack(states).float(), values[:, 0], values[:, 1], values[:, 2:]


def schedules(ranks: list[list[int]], steps: list[int], width: int) -> list[list[list[int]]]:
    # A path's count cannot exceed its parent's count. Prefer shorter prefixes on ties.
    pooled: Counter[tuple[int, ...]] = Counter()
    local: list[Counter[tuple[int, ...]]] = [Counter() for _ in range(MAX_RESPONSE - 1)]
    for chain, step in zip(ranks, steps, strict=True):
        prefix: tuple[int, ...] = ()
        for i in chain:
            if i >= 8:
                break
            prefix = (*prefix, i)
            pooled[prefix] += 1
            local[step][prefix] += 1
    trees = []
    for counts in local:
        # Rare sequence positions borrow coverage from the other positions.
        weights = {path: counts[path] + 0.025 * value for path, value in pooled.items()}
        for a in range(8):
            weights.setdefault((a,), 0.0)
            for b in range(8):
                weights.setdefault((a, b), 0.0)
        best = sorted(weights, key=lambda path: (-weights[path], len(path), path))
        group = [[]] + [list(path) for path in best[: width - 1]]
        layout(group)
        trees.append(group)
    return trees


def fit(dataset: tuple[torch.Tensor, ...], epochs: int) -> tuple[dict, dict]:
    h, tokens, step, labels = dataset
    mean = h.mean(0)
    scale = h.std(0).clamp_min(0.01).reciprocal()
    dense = ((h - mean) * scale).clamp(-5, 5)
    x = torch.cat((dense, F.one_hot(tokens, 15).float() * 8, F.one_hot(step, 16).float() * 8), dim=-1)
    net = nn.Sequential(nn.Identity(), nn.Linear(x.shape[1], 128), nn.SiLU(), nn.Linear(128, 60)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    n = int(len(h) * 0.85)
    for turn in range(epochs):
        if turn == epochs * 3 // 4:
            for group in opt.param_groups:
                group["lr"] *= 0.24
        for ids in torch.randperm(n, device="cuda").split(384):
            result = net(x[ids]).reshape(-1, 15)
            loss = F.cross_entropy(result, labels[ids].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        top = net(x[n:]).view(-1, 4, 15).topk(8, dim=-1).indices
        hit = top == labels[n:, :, None]
        ranks = torch.where(hit.any(-1), hit.long().argmax(-1), 8)
        print("留出数字与标点的下一 token 命中率", round(float((ranks[:, 0] == 0).float().mean()), 4))
        trees = {f"n{w}s1": schedules(ranks.tolist(), step[n:].tolist(), w) for w in (4, 8, 12, 16, 24, 32)}
    output = {f"core.{k}": v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
    output.update(mean=mean.cpu(), scale=scale.cpu(), table=torch.tensor(TOKEN_IDS))
    return output, trees


def main() -> None:
    opts = argparse.ArgumentParser(description="使用合成界面生成推测解码草稿头")
    opts.add_argument("--model", required=True, type=Path)
    opts.add_argument("--out", required=True, type=Path)
    opts.add_argument("--screens", type=int, default=1024)
    opts.add_argument("--epochs", type=int, default=14)
    args = opts.parse_args()
    if not 128 <= args.screens <= 8192 or not 1 <= args.epochs <= 100:
        opts.error("screens 和 epochs 超出支持范围")
    if args.out.exists():
        opts.error("请选择新的输出目录，避免覆盖已有草稿头")
    model = Model(args.model.resolve(), 512)
    if model.net.config.text_config.hidden_size not in (2560, 4096, 5120):
        opts.error("当前模型的隐藏层维度尚未适配")
    torch.manual_seed(1372)
    with torch.inference_mode():
        teacher = Grounder(model.net, model.proc, None)
    dataset = rows(teacher, args.screens)
    weights, trees = fit(dataset, args.epochs)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "head128.safetensors"
    save_file(weights, str(path))
    Draft(path)
    (args.out / "trees.json").write_text(json.dumps(trees), encoding="utf-8")
    print("已验证草稿参数结构，保存至", args.out.resolve())


if __name__ == "__main__":
    main()
