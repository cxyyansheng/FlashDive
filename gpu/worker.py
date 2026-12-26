"""A single local Qwen3-VL / GUI-Owl weight copy for language choices and screenshot grounding."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import string
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

import cooperative
from focus import LEVELS, SIZES, focus, plain_coordinates, zoom_screen
from intent_choice import INSTRUCTION, choose
from precision_choice import allocator_limit
from request_pipe import receive, receive_channel

if TYPE_CHECKING:
    from live_precision import BF16View, Live

CODES = string.ascii_uppercase + string.ascii_lowercase + string.digits


def elapsed(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 2)


class Model:
    def __init__(self, directory: Path, pixels: int) -> None:
        torch.set_num_threads(2)
        if not torch.cuda.is_available():
            raise RuntimeError("模型进程需要 CUDA，可先使用 --no-model 验证文字点击")
        limit = os.environ.get("SKY_ALLOCATOR_MIB", "")
        if limit:
            size = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(allocator_limit(limit, size) * 2**20 / size)
        if not (directory / "config.json").is_file():
            raise FileNotFoundError("找不到本地模型目录，请指定 --model 指向权重所在目录")
        self.accelerator = None
        self.reviewer = None
        self.live: Live | None = None
        self.photo: tuple[bytes, torch.Tensor] | None = None
        self.turbo = os.environ.get("SKY_LIVE_FP8") == "1"
        self.engine = os.environ.get("SKY_VISION_ENGINE", "auto")
        self.warmed: set[int] = set()
        self.proc = AutoProcessor.from_pretrained(directory, local_files_only=True)
        self.tokenizer = self.proc.tokenizer
        self.proc.image_processor.size["longest_edge"] = pixels * pixels
        self.net = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                directory,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                use_safetensors=True,
            )
            .eval()
            .to("cuda")
        )
        ids = [self.tokenizer.encode(c, add_special_tokens=False) for c in CODES]
        if not all(len(seq) == 1 for seq in ids):
            raise ValueError("模型分词器不支持单 token 候选编号")
        self.head = self.net.lm_head.weight.detach()[[seq[0] for seq in ids]].contiguous()

    @torch.inference_mode()
    def classify(self, goal: str, controls: list[dict], site: str) -> list[float]:
        if not 1 <= len(controls) <= len(CODES):
            raise ValueError("候选数量超出单组范围")
        options = [
            f"[{letter}] {v['role']} {json.dumps(v['name'][:100], ensure_ascii=False)}"
            for letter, v in zip(CODES, controls, strict=False)
        ]
        task = f"Page: {site}\n" + "\n".join(options) + f"\nUser request: {goal}\nBest option ID:"
        chat = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": task}]
        ids = self.tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if len(ids) > 4096:
            raise ValueError("候选文本过长，请先缩小窗口或检索范围")
        inp = torch.tensor([ids], device="cuda")
        hidden = self.net.model.language_model(input_ids=inp, use_cache=False).last_hidden_state
        logits = hidden[:, -1, :] @ self.head[: len(controls)].T
        return torch.softmax(logits.float(), dim=-1)[0].tolist()

    def choose(self, request: dict) -> dict:
        return choose(request, self.classify, len(CODES))

    def config(self) -> tuple:
        name = os.environ.get("SKY_PROPOSAL")
        schedule = os.environ.get("SKY_BRANCH_PLAN")
        return (
            self.net,
            self.proc,
            Path(name) if name else None,
            Path(schedule) if schedule else None,
            int(os.environ.get("SKY_BRANCH_SIZE", "24")),
            os.environ.get("SKY_BRANCH_ATTENTION", "sdpa"),
            os.environ.get("SKY_EXACT_SCREEN") == "1",
        )

    def live_backend(self) -> Live:
        if not self.turbo or self.engine == "reference":
            raise ValueError("未启用交互式图推理")
        if self.live is None:
            from live_precision import Live

            self.live = Live(*self.config())
            if self.live.precision == "bf16":
                # Photo and practice calls may reuse the same BF16 graphs and cache.
                self.accelerator = self.live.core
        return self.live

    def photo_backend(self) -> Live | BF16View:
        """Use an independent graph cache for native BF16 if the interactive worker uses mixed precision."""
        active = self.live_backend()
        if active.precision == "bf16" or os.environ.get("SKY_PHOTO_PRECISION") != "bf16":
            return active
        from fast_decode import Grounder
        from live_precision import BF16View

        if self.accelerator is None:
            self.accelerator = Grounder(*self.config())
        return BF16View(self.accelerator)

    @torch.inference_mode()
    def review(self, request: dict) -> dict:
        if os.environ.get("SKY_MINI_REVIEW") != "1":
            raise ValueError("未启用 MiniSkydive 复核")
        if self.reviewer is None:
            from mini_history import Reviewer

            self.reviewer = Reviewer(self.net, self.proc, self.live_backend())
        if "messages" not in request:
            cached = self.reviewer.prime(request.get("system", ""))
            return {"prepared_review": True, "cached_system": cached}
        try:
            return self.reviewer.evaluate(request["messages"])
        finally:
            self.reviewer.forget()

    @torch.inference_mode()
    def stage_history(self, request: dict) -> dict:
        if self.reviewer is None or os.environ.get("SKY_MINI_REVIEW") != "1":
            raise ValueError("没有已预热的复核模型")
        if request.get("clear") is True:
            self.reviewer.forget()
            return {"cleared": True}
        try:
            return self.reviewer.stage(request["messages"])
        except ValueError:
            # Unusual history layout. Discard it and perform the usual full review at the end.
            self.reviewer.forget()
            return {"prepared": 0, "skipped": True}
        except Exception:
            self.reviewer.forget()
            raise

    @torch.inference_mode()
    def warm(self, request: dict) -> dict:
        backend = self.live_backend()
        if backend.compact and os.environ.get("SKY_MINI_REVIEW") == "1" and self.reviewer is None:
            from mini_history import Reviewer

            # Reserve the largest contiguous KV allocation before capturing smaller shape-specific graphs.
            self.reviewer = Reviewer(self.net, self.proc, backend)
        stats = backend.warm()
        gpu = torch.cuda.get_device_properties(0)
        stats.update(
            gpu=gpu.name,
            device_mib=round(gpu.total_memory / 2**20),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
        )
        if os.environ.get("SKY_MINI_REVIEW") == "1":
            stats.update(self.review({"system": request.get("system", "")}))
        return stats

    @staticmethod
    def photo_pixels(raw: bytes) -> torch.Tensor:
        from torchvision.io import ImageReadMode, decode_jpeg

        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as im:
            if im.width * im.height > 8_500_000:
                raise ValueError("截图太大")
        image = decode_jpeg(torch.frombuffer(bytearray(raw), dtype=torch.uint8), mode=ImageReadMode.RGB)
        return image.permute(1, 2, 0).contiguous().cuda()

    @torch.inference_mode()
    def prime_screen(self, request: dict) -> dict:
        """Stage a displayed frame without a task. Never decode or choose an action here."""
        if self.live is None or self.live.core.screen_cache is None:
            return {"staged": False}
        edge = int(request["edge"])
        raw = base64.b64decode(request["image"], validate=True)
        photo = request.get("photo") is True and edge in (992, SIZES["detail"][0])
        if (not photo and edge not in (672, 800, 992)) or not raw or len(raw) > (5_000_000 if photo else 2_500_000):
            return {"staged": False}
        backend = self.photo_backend() if photo else self.live
        core = backend.core
        memo = core.screen_cache
        if memo is None:
            return {"staged": False}
        if photo and (self.photo is None or self.photo[0] != raw):
            self.photo = raw, self.photo_pixels(raw)
        if memo.raw == raw and memo.edge == edge:
            return {"staged": True, "existing": True}
        memo.raw = None
        decoded = None
        if (
            photo
            and self.photo
            and self.photo[0] == raw
            and (edge == 1408 or os.environ.get("SKY_PHOTO_PRECISION") == "bf16")
        ):
            decoded = self.photo[1]
        with backend.enable():
            inp = core.encoder.read(raw, ".", edge, decoded=decoded)
            width = 128 * ((inp["ids"].shape[1] + 127) // 128)
            if width not in core.prompts:
                if not photo:
                    return {"staged": False}
                from fast_decode import LIMIT, Context

                if width > LIMIT:
                    return {"staged": False}
                if len(core.prompts) >= core.prompt_capacity:
                    del core.prompts[next(iter(core.prompts))]
                core.prompts[width] = Context(core.model, core.kv, width)
            core.prompts[width].load(inp)
            memo.remember(raw, edge, inp)
        torch.cuda.synchronize()
        return {"staged": True, "existing": False, "width": width, "tokens": memo.end}

    @torch.inference_mode()
    def prepare(self, request: dict) -> dict:
        edge = int(request["edge"])
        if edge in self.warmed:
            return {"engine": self.engine}
        image = io.BytesIO()
        Image.new("RGB", (1000, 1000), "white").save(image, "JPEG", quality=80)
        self.ground(dict(goal=request["goal"], image=base64.b64encode(image.getvalue()).decode(), edge=edge))
        self.warmed.add(edge)
        return {"engine": self.engine}

    @torch.inference_mode()
    def keep_visual(self, request: dict, where: str) -> bool:
        """Only a redirect may retain a completed causal image prefix from this very request."""
        if not (
            self.live
            and self.turbo
            and request.get("op") == "ground"
            and request.get("live") is True
            and where in ("plain", "tree")
            and request.get("level", "direct") == "direct"
            and not any(request.get(k) for k in ("photo", "plain_retry", "parallel"))
        ):
            return False
        core = self.live.core
        memo = core.screen_cache
        if memo is None or not memo.raw or not 0 < memo.end < core.kv.shape[-2]:
            return False
        if memo.edge != request.get("edge") or memo.raw != base64.b64decode(request["image"], validate=True):
            return False
        # The next request still has to match raw image, edge, tokens and positions in SameScreen.lookup.
        core.kv[..., memo.end :, :].zero_()
        return True

    @torch.inference_mode()
    def forget(self, request: dict) -> dict:
        if self.photo is not None:
            self.photo[1].zero_()
            self.photo = None
        for core in (self.accelerator, self.live.core if self.live else None):
            if core is None:
                continue
            if core.screen_cache is not None:
                core.screen_cache.raw = None
            core.kv.zero_()
        return {"cleared": True}

    @torch.inference_mode()
    def ground(self, request: dict) -> dict:
        raw = base64.b64decode(request["image"], validate=True)
        edge = int(request.get("edge", 992))
        level = request.get("level", "direct")
        if level not in LEVELS:
            raise ValueError("未知截图定位模式")
        if self.turbo and request.get("live") and level == "direct":
            backend = self.photo_backend() if request.get("photo") is True else self.live_backend()
            if request.get("plain_retry") is True:
                if edge != 992 or request.get("photo") or os.environ.get("SKY_RETRY_PLAIN") != "1":
                    raise ValueError("Invalid secondary grounding request")
                with plain_coordinates(backend.core):
                    return backend.locate(raw, request["goal"], edge)
            return backend.locate(raw, request["goal"], edge)
        if (
            self.turbo
            and request.get("live")
            and request.get("photo") is True
            and level == "detail"
            and os.environ.get("SKY_PHOTO_ZOOM") == "1"
        ):
            pixels = self.photo[1] if self.photo and self.photo[0] == raw else self.photo_pixels(raw)
            return zoom_screen(pixels, raw, request["goal"], self.photo_backend())
        if self.engine != "reference":
            if self.accelerator is None:
                try:
                    from fast_decode import Grounder

                    self.accelerator = Grounder(*self.config())
                    self.engine = "graph"
                except (RuntimeError, ImportError, ValueError, OSError, AttributeError) as exc:
                    if self.engine != "auto":
                        raise
                    self.engine = "reference"
                    print(f"视觉加速器不可用，切换到标准解码（{type(exc).__name__}）", file=sys.stderr)
            if self.accelerator is not None:
                if level in SIZES:
                    pixels = self.photo_pixels(raw)
                    out = focus(pixels, request["goal"], level, self.accelerator.locate)
                    return dict(engine=self.engine, **out)
                return dict(engine=self.engine, **self.accelerator.locate(raw, request["goal"], edge))
        self.proc.image_processor.size["longest_edge"] = edge * edge
        image = Image.open(io.BytesIO(raw))
        if image.width * image.height > 8_500_000:
            raise ValueError("截图太大")
        if level in SIZES:
            import numpy as np

            def reference(pixels: np.ndarray, goal: str, budget: int) -> dict:
                return self.reference(Image.fromarray(pixels), goal, budget)

            return focus(np.asarray(image.convert("RGB")), request["goal"], level, reference)
        return self.reference(image, request["goal"], edge)

    def reference(self, image: Image.Image, goal: str, edge: int) -> dict:
        self.proc.image_processor.size["longest_edge"] = edge * edge
        chat = [
            {
                "role": "system",
                "content": "Ground this request on the screenshot. Return only its center as [x,y] on a 0-1000 scale.",
            },
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": goal}],
            },
        ]
        prompt = self.proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        data = self.proc(text=[prompt], images=[image.convert("RGB")], return_tensors="pt").to("cuda")
        data["pixel_values"] = data["pixel_values"].bfloat16()
        ids = self.net.generate(**data, do_sample=False, max_new_tokens=16, use_cache=True)
        answer = self.tokenizer.decode(ids[0, data.input_ids.shape[1] :], skip_special_tokens=True).strip()
        match = re.fullmatch(r"\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]", answer)
        if not match or max(map(int, match.groups())) >= 1000:
            return {"point": None, "engine": "reference"}
        return {
            "point": [int(match[1]) * image.width // 1000, int(match[2]) * image.height // 1000],
            "engine": "reference",
        }


def serve() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pixels", type=int, default=1024)
    parser.add_argument("--request-fd", type=int)
    args = parser.parse_args()
    channel = receive_channel(args.request_fd)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    start = time.perf_counter()
    model = Model(args.directory, args.pixels)
    warm = [{"name": n, "role": "link"} for n in ["Help", "News", "Overview"]]
    for _ in range(2):
        model.classify("show recent changes", warm, "test")
    print(json.dumps(dict(ready=True, name=args.directory.name, load_ms=elapsed(start))), flush=True)
    for line in sys.stdin:
        t = time.perf_counter()
        try:
            request = json.loads(receive(line, channel))
            if request["op"] == "exit":
                break
            table = {
                "choose": model.choose,
                "ground": model.ground,
                "prepare": model.prepare,
                "prime_screen": model.prime_screen,
                "forget": model.forget,
                "warm": model.warm,
                "review": model.review,
                "stage_history": model.stage_history,
            }
            method = table[request["op"]]
            with cooperative.scope(channel, request):
                result = method(request)
            result["ms"] = elapsed(t)
            result["memory_mib"] = round(torch.cuda.max_memory_allocated() / (1024**2))
            result["reserved_mib"] = round(torch.cuda.max_memory_reserved() / (1024**2))
        except cooperative.Halt as interrupted:
            with torch.inference_mode():
                keep = channel is not None and channel[-1] == 2 and model.keep_visual(request, str(interrupted))
                if not keep:
                    model.forget({})
                if model.reviewer is not None:
                    model.reviewer.forget()
                torch.cuda.synchronize()
            result = {"aborted": True, "kept": keep, "at": str(interrupted), "ms": elapsed(t)}
        except Exception as exc:
            result = {"error": type(exc).__name__}
        finally:
            line = ""
            request = {}
        print(json.dumps(result), flush=True)
    if channel is not None:
        channel.close()


if __name__ == "__main__":
    serve()
