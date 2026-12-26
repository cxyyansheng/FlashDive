"""Non-overlapping prefill segments. Graph padding must never exceed the bank or become a committed token."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

# A veto only. A positive prefix never authorizes a new action or counts as success.
_REFUSED = re.compile(r'^\s*\{\s*(?:"task_completed"\s*:\s*false|"should_continue"\s*:\s*true)\s*[,}]')


def refused_prefix(text: str) -> bool:
    return bool(_REFUSED.match(text))


def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("复核结果存在重复字段")
    return values


def segments(
    start: int, end: int, limit: int, *, wide: bool, fitted: bool = False, economy: bool = False
) -> Iterator[tuple[int, int, int]]:
    if not (0 <= start <= end <= limit) or start > limit - 256:
        raise ValueError("复核超出可用上下文")
    while start < end:
        left = end - start
        width = 256 if left <= 256 or start + 1024 > limit else 1024
        if wide and 1024 < left <= 1536 and start + 1536 <= limit:
            width = 1536
        if fitted and wide:
            widths = (256, 512, 640, 768, 896, 1024, 1536, 1600) if economy else (256, 896, 1024, 1536, 1600)
            candidates = [n for n in widths if start + n <= limit]
            width = next((n for n in candidates if n >= left), candidates[-1])
        count = min(left, width)
        if count < left and start + count > limit - 256:
            count = limit - 256 - start
        if not 0 < count <= width or start + width > limit:
            raise ValueError("复核分块参数无效")
        yield start, count, width
        start += count
