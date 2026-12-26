"""Cover boundary conditions after a verified, non-aligned prefix."""

from __future__ import annotations

import random

import pytest

from review_plan import segments


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("limit", [9216, 12288])
def test_causal_segments(limit: int, wide: bool) -> None:
    rng = random.Random(2907)
    for start in [0, 2048, 2887, 3791, 5504, limit - 257, limit - 256]:
        for end in [start, start + 1, limit, limit - 1, *[rng.randint(start, limit) for _ in range(30)]]:
            position = start
            for offset, count, width in segments(start, end, limit, wide=wide):
                assert width in ((256, 1024, 1536) if wide else (256, 1024))
                assert offset == position and 0 < count <= width and offset + width <= limit
                position += count
            assert position == end


def test_one_pass_for_last_1448_tokens() -> None:
    assert list(segments(5504, 6952, 12288, wide=True)) == [(5504, 1448, 1536)]
    assert list(segments(5504, 6952, 12288, wide=False)) == [(5504, 1024, 1024), (6528, 424, 1024)]


@pytest.mark.parametrize("start,end", [(-1, 1), (1490, 1489), (2100, 3023), (2010, 2048)])
def test_impossible_request_is_rejected(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        list(segments(start, end, 2048, wide=True))
