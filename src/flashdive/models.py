"""Two pixel readers. The VLM path never uses the synthetic classifier or vice versa."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import io
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

NAMES = {
    "qwen2": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
    "owl4": ("mPLUG/GUI-Owl-1.5-4B-Instruct", "3f061c2c562cc860c42bf32542a70e07a7ff4840"),
}
QWEN_SHA = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
PROMPT = "Read the single printed digit in the image. Reply with only that digit."
TILE = 128


def data(seed: int, count: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [[d, rng.randint(-4, 4), rng.randint(-4, 4), rng.randint(77, 94)] for d in range(1, 7) for _ in range(count)]


def features(images: list[Image.Image]) -> np.ndarray:
    return np.stack(
        [
            1
            - np.asarray(im.convert("L").resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float64).reshape(-1)
            / 255
            for im in images
        ]
    )


async def examples(page: Any, seed: int, count: int) -> tuple[list[Image.Image], np.ndarray]:
    spec = data(seed, count)
    raw = await page.evaluate("s=>window.training(s)", spec)
    return ([Image.open(io.BytesIO(base64.b64decode(v))).convert("RGB") for v in raw], np.asarray([v[0] for v in spec]))


class Ridge:
    title = "Ridge-6   /   CPU   /   synthetic training"

    def __init__(self, weights: np.ndarray) -> None:
        if weights.shape != (256, 6) or not np.isfinite(weights).all():
            raise ValueError("Invalid ridge weights")
        self.w = weights.astype("<f8")
        self.info = {
            "model": "Ridge-6",
            "device": "cpu",
            "dtype": "float64",
            "weights_sha256": hashlib.sha256(self.w.tobytes()).hexdigest(),
        }

    def predict(self, images: list[Image.Image]) -> list[int]:
        return (np.argmax(features(images) @ self.w, axis=1) + 1).tolist()


async def train(page: Any, weights: Path | None = None) -> Ridge:
    if weights:
        with weights.open("rb") as f:
            model = Ridge(np.load(f, allow_pickle=False))
    else:
        images, y = await examples(page, 401, 48)
        x = features(images)
        w = np.linalg.solve(x.T @ x + 0.05 * np.eye(x.shape[1]), x.T @ np.eye(6)[y - 1])
        model = Ridge(w)
    # Independent seed and a JPEG round trip like the test browser.
    xval, yval = await examples(page, 947, 12)
    for i, im in enumerate(xval):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        xval[i] = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    score = int(np.sum(np.asarray(model.predict(xval)) == yval))
    model.info.update({"holdout_correct": score, "holdout_n": len(yval), "source": "external" if weights else "fit"})
    return model


def checkpoint(name: str, path: Path | None, download: bool = False) -> Path:
    repo, rev = NAMES[name]
    if not path:
        from huggingface_hub import snapshot_download

        try:
            path = Path(
                snapshot_download(
                    repo,
                    revision=rev,
                    token=False,
                    local_files_only=not download,
                    allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE*", "README.md"],
                )
            )
        except Exception as err:
            raise RuntimeError(
                f"Public model unavailable ({type(err).__name__}). Run fetch --model {name} or set --model-dir."
            ) from None
    path = path.resolve()
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3_vl" or not config.get("vision_config"):
        raise ValueError("Expected a local Qwen3-VL checkpoint with a vision encoder")
    if config["text_config"]["hidden_size"] != {"qwen2": 2048, "owl4": 2560}[name]:
        raise ValueError("Model size does not match the selected profile")
    index = path / "model.safetensors.index.json"
    shards = set(json.loads(index.read_bytes())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not shards or any(
        Path(s).name != s or "/" in s or "\\" in s or not s.endswith(".safetensors") or not (path / s).is_file()
        for s in shards
    ):
        raise ValueError("Missing or invalid safetensors shard")
    if name == "qwen2":
        with (path / "model.safetensors").open("rb") as f:
            h = hashlib.sha256()
            while chunk := f.read(4 * 1024**2):
                h.update(chunk)
            if h.hexdigest() != QWEN_SHA:
                raise ValueError("Qwen checkpoint SHA-256 mismatch")
    return path


class VLM:
    def __init__(self, name: str, path: Path | None, device: str, threads: int, download: bool = False) -> None:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        local = checkpoint(name, path, download)
        if device == "cpu":
            torch.set_num_threads(threads)
        elif not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 requested but unavailable. Select --device cpu.")
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(local, local_files_only=True, trust_remote_code=False)
        # These are 128px digit tiles. Avoid default upsampling to 256px.
        self.processor.image_processor.size = {"shortest_edge": TILE**2, "longest_edge": TILE**2}
        self.net = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                local,
                dtype=dtype,
                use_safetensors=True,
                local_files_only=True,
                trust_remote_code=False,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )
        self.device = device
        self.title = NAMES[name][0].split("/")[-1] + "   /   " + device.upper()
        self.info = {
            "model": NAMES[name][0],
            "revision": NAMES[name][1] if not path else None,
            "weights_sha256": QWEN_SHA if name == "qwen2" else None,
            "device": device,
            "dtype": str(dtype),
            "torch": str(torch.__version__),
            "transformers": importlib.metadata.version("transformers"),
            "safetensors": importlib.metadata.version("safetensors"),
            "prompt": PROMPT,
            "threads": torch.get_num_threads(),
            "vision_grid": "128x128 per tile, fixed processor size",
        }
        self.template = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def predict(self, images: list[Image.Image]) -> list[int]:
        import torch

        batch = self.processor(text=[self.template] * len(images), images=images, padding=True, return_tensors="pt")
        batch = batch.to(self.device)
        with torch.inference_mode():
            logits = self.net(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, :]
            ids = logits.argmax(dim=-1).cpu().tolist()
        digits = [self.processor.tokenizer.decode([v]).strip() for v in ids]
        return [int(v) if len(v) == 1 and v in "123456" else 0 for v in digits]


def positions(review: bool = False) -> list[tuple[int, int]]:
    return [(96 + (i % 3) * 160, 576 if review else 224 + 160 * (i // 3)) for i in range(3 if review else 6)]


class Reader:
    """One cache per task. Reuse a batch only if the actual RGB input agrees byte for byte."""

    def __init__(self, model: Ridge | VLM, reuse: bool) -> None:
        self.model = model
        self.reuse = reuse
        self.prev: tuple[bytes, ...] | None = None
        self.pred: list[int] = []
        self.calls: list[dict] = []

    def recognize(self, jpeg: bytes, review: bool = False) -> list[int]:
        start = time.perf_counter()
        with Image.open(io.BytesIO(jpeg), formats=("JPEG",)) as im:
            crops = [
                ImageOps.expand(im.crop((x + 16, y + 16, x + TILE - 16, y + TILE - 16)).convert("RGB"), 16, "#f2f5f9")
                for x, y in positions(review)
            ]
        pixels = tuple(crop.tobytes() for crop in crops)
        hit = bool(not review and self.reuse and self.prev == pixels)
        if hit:
            labels = self.pred.copy()
        else:
            labels = self.model.predict(crops)
        if not review and self.reuse:
            self.prev, self.pred = pixels, labels.copy()
        self.calls.append(
            {
                "stage": "review" if review else "locate",
                "hit": hit,
                "input_sha256": hashlib.sha256(b"".join(pixels)).hexdigest(),
                "output": labels,
                "ms": round((time.perf_counter() - start) * 1000, 3),
            }
        )
        return labels
