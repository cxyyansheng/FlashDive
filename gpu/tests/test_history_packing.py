"""Review buckets preserve every token, including the final unmodified image."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_plan import segments


def test_reduced_history_segments() -> None:
    for offset in (0, 230, 2887, 9000, 11000, 12032):
        for n in (7, 255, 375, 512, 513, 635, 640, 641, 728, 769, 895, 896, 1083, 1189, 1601, 2450, 7000):
            end = min(offset + n, 12288)
            chunks = list(segments(offset, end, 12288, wide=True, fitted=True, economy=True))
            cursor = offset
            for start, count, padded in chunks:
                assert start == cursor
                assert 0 < count <= padded and start + padded <= 12288
                assert padded in (256, 512, 640, 768, 896, 1024, 1536, 1600)
                cursor += count
            assert cursor == end
    assert list(segments(2887, 3391, 12288, wide=True, fitted=True, economy=True)) == [(2887, 504, 512)]
    assert list(segments(2887, 3391, 12288, wide=True, fitted=True)) == [(2887, 504, 896)]
