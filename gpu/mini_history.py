"""Batch-one visual review for MiniSkydive. Validate all JSON draft tokens with the same model."""

from __future__ import annotations

import base64
import io
import json
import os
import time
from typing import Any

import torch
from PIL import Image

from cooperative import checkpoint
from fast_decode import project
from fast_vision import ScreenEncoder, allocate, capture
from review_plan import refused_prefix, segments

LIMIT = 12288
GENERATE = 80
VERIFY = 28
BLOCK = 1024


def parse_messages(messages: list[dict]) -> tuple[list[dict], list[bytes]]:
    """No URLs, files or remote model processors. Images arrive from this session's application window."""
    if not isinstance(messages, list) or not 1 <= len(messages) <= 110:
        raise ValueError("复核历史长度异常")
    images: list[bytes] = []
    conversation = []
    chars = 0
    for message in messages:
        role = message["role"]
        if role not in ("assistant", "user", "system"):
            raise ValueError("意外的复核消息角色")
        items = message["content"]
        if isinstance(items, str):
            chars += len(items)
            conversation.append(dict(role=role, content=items))
            continue
        parts = []
        for part in items:
            if part["type"] == "text" and isinstance(part["text"], str):
                chars += len(part["text"])
                parts.append(dict(type="text", text=part["text"]))
            elif part["type"] == "image_url":
                header, _, blob = part["image_url"]["url"].partition(",")
                if header not in ("data:image/jpeg;base64", "data:image/png;base64"):
                    raise ValueError("仅支持会话内的截图")
                if not 80 < len(blob) <= 6_000_000 or len(images) >= 12:
                    raise ValueError("复核输入过大")
                raw = base64.b64decode(blob, validate=True)
                with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as image:
                    if min(image.size) < 64 or max(image.size) > 1600:
                        raise ValueError("截图不在可复核的尺寸范围内")
                    if image.format == "PNG":
                        encoded = io.BytesIO()
                        image.convert("RGB").save(encoded, format="JPEG", quality=90)
                        raw = encoded.getvalue()
                images.append(raw)
                parts.append(dict(type="image"))
            else:
                raise ValueError("复核消息类型不兼容")
        conversation.append(dict(role=role, content=parts))
    if chars > 58000 or not images:
        raise ValueError("复核请求缺少截图或文本量过大")
    return conversation, images


def milliseconds(t: float) -> float:
    return round(1000 * (time.perf_counter() - t), 2)


class Span:
    """One rectangle of the causal history, with right padding that is never committed."""

    def __init__(self, net: Any, bank: torch.Tensor, width: int, *, decode: bool = False) -> None:
        self.lm = net.model.language_model
        self.head = net.lm_head
        self.kv = bank
        self.limit = bank.shape[-2]
        self.width = width
        self.decode = decode
        self.ids = allocate(1, width, dtype=torch.long)
        self.pos = allocate(3, 1, width, dtype=torch.long)
        self.cursor = allocate(1, dtype=torch.long)
        self.last = allocate(1, dtype=torch.long)
        self.offsets = torch.arange(width, device="cuda")
        self.cq = torch.tensor([0, width], dtype=torch.int32, device="cuda")
        self.ck = torch.tensor([0, self.limit], dtype=torch.int32, device="cuda")
        if not decode:
            self.mask = allocate(1, width, 1, dtype=torch.bool)
            self.features = allocate(4, width, self.lm.config.hidden_size)
        self.graph = capture(self.run)

    def run(self) -> None:
        x = self.lm.embed_tokens(self.ids)
        if not self.decode:
            x = torch.where(self.mask, self.features[0][None], x)
        indexes = self.cursor + self.offsets
        used = (self.cursor + self.width).int()
        rope = self.lm.rotary_emb(x, self.pos)
        for index, block in enumerate(self.lm.layers):
            attn = block.self_attn
            q, k, v = project(attn, block.input_layernorm(x), rope)
            keys, vals = self.kv[index].unbind()
            keys.index_copy_(2, indexes, k)
            vals.index_copy_(2, indexes, v)
            h = torch.ops.aten._flash_attention_forward(
                q[0].transpose(0, 1),
                keys[0].transpose(0, 1),
                vals[0].transpose(0, 1),
                self.cq,
                self.ck,
                self.width,
                self.limit,
                0.0,
                True,
                False,
                scale=attn.scaling,
                seqused_k=used,
            )[0]
            x = x + attn.o_proj(h.reshape(1, self.width, -1))
            x = x + block.mlp(block.post_attention_layernorm(x))
            if index < 3 and not self.decode:
                x.add_(self.features[index + 1][None])
        y = x if self.decode else x.index_select(1, self.last)
        self.best = self.head(self.lm.norm(y))[0].argmax(-1)

    def prefill(self, ids: torch.Tensor, pos: torch.Tensor, start: int, count: int, images: list) -> torch.Tensor:
        if self.decode or not 0 < count <= self.width or start < 0 or start + self.width > self.limit:
            raise ValueError("复核超出预填充容量")
        end = start + count
        self.cursor.fill_(start)
        self.last.fill_(count - 1)
        self.ids[:, :count].copy_(ids[:, start:end])
        self.pos[:, :, :count].copy_(pos[:, :, start:end])
        self.features.zero_()
        self.mask.zero_()
        for offset, vectors in images:
            left, right = max(start, offset), min(end, offset + len(vectors[0]))
            if left < right:
                self.mask[:, left - start : right - start].fill_(True)
                for i, feat in enumerate(vectors):
                    self.features[i, left - start : right - start].copy_(feat[left - offset : right - offset])
        self.graph.replay()
        return self.best

    def verify(self, start: int, absolute: int, query: list[int]) -> list[int]:
        if not self.decode or not 1 <= len(query) <= self.width or start < 0 or start + self.width > self.limit:
            raise ValueError("复核草稿长度无效")
        self.cursor.fill_(start)
        self.pos.copy_((self.offsets + absolute).view(1, 1, self.width))
        self.ids[0, : len(query)].copy_(torch.tensor(query, dtype=torch.long))
        self.graph.replay()
        return self.best[: len(query)].tolist()


class Reviewer:
    """The same Qwen3-VL weights evaluate MiniSkydive's slow reflection prompt."""

    def __init__(self, net: Any, proc: Any, backend: Any) -> None:
        self.net = net
        self.proc = proc
        self.prefix = 0
        self.early_refusal = os.environ.get("SKY_EARLY_REFUSAL") == "1"
        self.temporary: dict[bytes, tuple] | None = None
        self.prepared: tuple[torch.Tensor, torch.Tensor, tuple[bytes, ...]] | None = None
        self.backend = backend
        self.encoder: ScreenEncoder = backend.core.encoder
        cfg = net.config.text_config
        self.limit = 9216 if getattr(backend, "compact", False) else LIMIT
        self.extended = self.limit == LIMIT and os.environ.get("SKY_REVIEW_PACK", "1") == "1"
        self.fitted = self.extended and os.environ.get("SKY_FIT_HISTORY") == "1"
        scale = os.environ.get("SKY_HISTORY_EDGE", "800")
        self.history_edge = int(scale) if self.fitted and scale in ("512", "640") else 800
        self.kv = allocate(cfg.num_hidden_layers, 2, 1, cfg.num_key_value_heads, self.limit, cfg.head_dim)
        with backend.enable():
            self.prefill = Span(net, self.kv, BLOCK)
            self.small = Span(net, self.kv, 256)
            self.spans = {BLOCK: self.prefill, 256: self.small}
            if self.extended:
                self.spans[1536] = Span(net, self.kv, 1536)
                if self.fitted:
                    # Capture before system priming. Graph warmup writes into the shared KV bank.
                    for width in (512, 640, 768, 896, 1600) if self.history_edge < 800 else (896, 1600):
                        self.spans[width] = Span(net, self.kv, width)
        self.step = Span(net, self.kv, VERIFY, decode=True)
        eos = net.generation_config.eos_token_id
        self.stop = set(eos if isinstance(eos, list) else [eos])
        message = dict(task_completed=True, should_continue=False, next_action_plan="")
        self.drafts = [
            self.proc.tokenizer.encode(json.dumps(message, indent=size), add_special_tokens=False)
            for size in (2, None, 4)
        ]

    def prime(self, system: str) -> int:
        """Only the original runtime's public system prompt can be retained. Never prime from a user request."""
        self.prefix = 0
        self.temporary = None
        self.prepared = None
        self.kv.zero_()
        if not isinstance(system, str) or not 100 <= len(system) <= 48000:
            return 0
        tok = self.proc.tokenizer
        conversation = [{"role": "system", "content": system}, {"role": "user", "content": "."}]
        rendered = self.proc.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
        ids = tok(rendered, add_special_tokens=False, return_tensors="pt").input_ids
        end = tok.convert_tokens_to_ids("<|im_end|>")
        sequence = ids[0].tolist()
        if end not in sequence or self.net.config.image_token_id in sequence:
            return 0
        length = min(sequence.index(end) + 1, 5 * BLOCK)
        if not self.extended:
            length = length // BLOCK * BLOCK
        if length:
            self.system_ids = ids[:, :length].to("cuda").contiguous()
            self.system_pos = torch.arange(length, device="cuda").view(1, 1, -1).expand(3, 1, -1).contiguous()
            for start in range(0, length, BLOCK):
                self.prefill.prefill(self.system_ids, self.system_pos, start, min(BLOCK, length - start), [])
            torch.cuda.synchronize()
            self.prefix = length
        return self.prefix

    def start(self, ids: torch.Tensor, pos: torch.Tensor, first_image: int) -> int:
        n = self.prefix
        if (
            n
            and n < ids.shape[1]
            and n <= first_image
            and torch.equal(ids[:, :n], self.system_ids)
            and torch.equal(pos[:, :, :n], self.system_pos)
        ):
            return n
        self.prefix = 0
        return 0

    def encode(self, conversation: list[dict], images: list[bytes], *, staging: bool = False) -> tuple:
        text = self.proc.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        marker = self.proc.image_token
        fields = text.split(marker)
        if len(fields) != len(images) + 1:
            raise ValueError("历史截图与占位符数量不同")
        grids = []
        vectors = []
        feature_table: dict[bytes, tuple] = self.temporary if self.temporary is not None else {}
        duplicate = 0
        with self.backend.enable():
            for i, raw in enumerate(images):
                checkpoint("image")
                # Only earlier observations may be reduced. A repeated final frame still needs a full view.
                final = not staging and i == len(images) - 1
                edge = 800 if final else self.history_edge
                bank = {} if final and self.history_edge < 800 else feature_table
                if raw not in bank:
                    patches, size, _ = self.encoder.pack.read(raw, edge)
                    visual = tuple(x.clone() for x in self.encoder.grid(size).run(patches))
                    bank[raw] = size, visual
                else:
                    duplicate += 1
                size, visual = bank[raw]
                grids.append([1, *size])
                fields[i] += marker * len(visual[0])
                vectors.append(visual)
        ids = self.proc.tokenizer("".join(fields), add_special_tokens=False, return_tensors="pt").input_ids
        n = ids.shape[1]
        if n < 1 or n + GENERATE + VERIFY > self.limit:
            raise ValueError("任务记录超过复核窗口，请减少单条指令的步数")
        pos, _ = self.net.model.get_rope_index(ids, image_grid_thw=torch.tensor(grids))
        image_id = self.net.config.image_token_id
        labels = ids[0].tolist()
        features = []
        offset = 0
        for visual in vectors:
            k = labels.index(image_id, offset)
            count = len(visual[0])
            if labels[k : k + count] != [image_id] * count:
                raise ValueError("图像标记不连续")
            features.append((k, visual))
            offset = k + count
        if labels.count(image_id) != sum(len(v[0]) for v in vectors):
            raise ValueError("历史截图长度校验失败")
        return ids.to("cuda"), pos.to("cuda"), features, duplicate, int(pos[:, :, -1].max())

    def resume(self, ids: torch.Tensor, pos: torch.Tensor, images: list[bytes], minimum: int) -> int:
        """Histories may be edited or trimmed. Reuse only an exactly equal causal prefix of this task."""
        if self.prepared is not None and minimum:
            previous_ids, previous_pos, previous_images = self.prepared
            n = previous_ids.shape[1]
            if (
                minimum <= n < ids.shape[1]
                and tuple(images[: len(previous_images)]) == previous_images
                and torch.equal(ids[:, :n], previous_ids)
                and torch.equal(pos[:, :, :n], previous_pos)
            ):
                return n
        return minimum

    def stage(self, messages: list[dict]) -> dict:
        """Process the available prefix during navigation. Reuse requires a later exact prefix match."""
        conversation, images = parse_messages(messages)
        if self.temporary is None:
            self.temporary = {}
        if len(set(self.temporary).union(images)) > 6:
            raise ValueError("临时复核图片过多")
        ids, pos, features, _, _ = self.encode(conversation, images, staging=True)
        system = self.start(ids, pos, features[0][0])
        start = self.resume(ids, pos, images, system)
        end = ids.shape[1] - 1
        if not self.extended:
            end = end // BLOCK * BLOCK
        if not system or end <= start or end > self.limit - 256:
            return {"prepared": 0}
        self.prepared = None
        chunks = segments(
            start, end, self.limit, wide=self.extended, fitted=self.fitted, economy=self.history_edge < 800
        )
        for offset, count, width in chunks:
            checkpoint("stage_chunk")
            self.spans[width].prefill(ids, pos, offset, count, features)
        self.prepared = ids[:, :end].clone(), pos[:, :, :end].clone(), tuple(images)
        torch.cuda.synchronize()
        return {"prepared": end, "new_tokens": end - start, "images": len(images)}

    def decode(self, first: int, length: int, last: int, draft: bool) -> tuple[list[int], int, int]:
        response = [first]
        rounds = accepted = 0
        while len(response) < GENERATE and response[-1] not in self.stop:
            checkpoint("review")
            n = len(response)
            proposals = []
            if draft:
                for template in self.drafts:
                    if template[:n] == response:
                        proposals = template[n : min(n + VERIFY - 1, GENERATE)]
                        break
            outputs = self.step.verify(length + n - 1, last + n, [response[-1], *proposals])
            rounds += 1
            for j, value in enumerate(outputs):
                response.append(value)
                if value in self.stop or len(response) == GENERATE:
                    break
                if j == len(proposals) or value != proposals[j]:
                    break
                accepted += 1
            if self.early_refusal and response[-1] not in self.stop and 6 <= len(response) <= 32:
                # Only reject a decision inconsistent with completion. Never synthesize an end-of-sequence.
                prefix = self.proc.tokenizer.decode(response, skip_special_tokens=True)
                if refused_prefix(prefix):
                    break
        return response, rounds, accepted

    def evaluate(self, messages: list[dict], *, draft: bool = True) -> dict:
        begin = time.perf_counter()
        conversation, images = parse_messages(messages)
        eligible = images[:-1] if self.history_edge < 800 else images
        cached_images = sum(raw in self.temporary for raw in eligible) if self.temporary else 0
        if self.temporary and len(set(self.temporary).union(images)) > 6:
            self.temporary = None
            cached_images = 0
        ids, pos, features, reused, last = self.encode(conversation, images)
        tokens = ids.shape[1]
        matched = self.start(ids, pos, features[0][0])
        start = self.resume(ids, pos, images, matched)
        history = start - matched
        if not start < tokens:
            raise ValueError("需要至少一个新的复核 token")
        chunks = segments(
            start, tokens, self.limit, wide=self.extended, fitted=self.fitted, economy=self.history_edge < 800
        )
        for offset, count, width in chunks:
            checkpoint("review_chunk")
            first = self.spans[width].prefill(ids, pos, offset, count, features)
        token = int(first[0])
        ttft = milliseconds(begin)
        response, rounds, accepted = self.decode(token, tokens, last, draft)
        content = self.proc.tokenizer.decode(response, skip_special_tokens=True).strip()
        return dict(
            content=content,
            prompt_tokens=tokens,
            cached_system=matched,
            cached_history=history,
            cached_images=cached_images,
            output_tokens=len(response),
            ended=response[-1] in self.stop,
            ttft_ms=ttft,
            gen_ms=milliseconds(begin),
            images=len(images),
            reused=reused,
            rounds=rounds,
            accepted=accepted,
        )

    def forget(self) -> None:
        self.temporary = None
        self.prepared = None
        self.kv[..., self.prefix :, :].zero_()
        for span in (*self.spans.values(), self.step):
            span.ids.zero_()
            if not span.decode:
                span.features.zero_()
