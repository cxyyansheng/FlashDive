"""Fitted history replay may pad an allocation, never a committed prefix."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_plan import segments


def test_segments_at_bank_boundaries() -> None:
    for limit in (9216, 12288):
        for start in (0, 7, 2887, limit - 1600, limit - 512, limit - 257, limit - 256):
            for size in (0, 1, 256, 257, 844, 896, 897, 1024, 1537, 1600, 1601, 3200, limit):
                end = min(limit, start + size)
                for wide in (False, True):
                    cursor = start
                    for offset, used, width in segments(start, end, limit, wide=wide, fitted=True):
                        assert offset == cursor
                        assert 0 < used <= width
                        assert offset + width <= limit
                        assert width in ((256, 896, 1024, 1536, 1600) if wide else (256, 1024))
                        cursor += used
                    assert cursor == end


def test_padding_and_splits() -> None:
    assert list(segments(2887, 3733, 12288, wide=True, fitted=True)) == [(2887, 846, 896)]
    assert list(segments(2890, 4427, 12288, wide=True, fitted=True)) == [(2890, 1537, 1600)]
    assert list(segments(2887, 3733, 12288, wide=True)) == [(2887, 846, 1024)]


if __name__ == "__main__":
    test_segments_at_bank_boundaries()
    test_padding_and_splits()
    print("PASS history slices")
