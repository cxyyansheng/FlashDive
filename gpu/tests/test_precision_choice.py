"""Unit tests deliberately use no GPU or device library."""

from __future__ import annotations

import pytest

from precision_choice import allocator_limit, select_precision


def unexpected() -> bool:
    raise AssertionError("No FP8 operation should be requested")


@pytest.mark.parametrize("major,budget", [(8, 24000), (12, 16384), (9, 19000)])
def test_memory_or_capability_fallback(major: int, budget: int) -> None:
    assert select_precision("auto", major, budget, unexpected) == "bf16"


def test_capability_probe() -> None:
    assert select_precision("auto", 12, 24576, lambda: True) == "fp8"
    assert select_precision("auto", 12, 24576, lambda: False) == "bf16"
    assert select_precision("bf16", 12, 24576, unexpected) == "bf16"
    assert select_precision("fp8", 12, 16000, lambda: True) == "fp8"
    with pytest.raises(ValueError):
        select_precision("fp8", 12, 24576, lambda: False)
    with pytest.raises(ValueError):
        select_precision("fp8", 8, 24576, unexpected)
    with pytest.raises(ValueError):
        select_precision("auto", 7, 24000, unexpected)
    with pytest.raises(ValueError):
        select_precision("fastest", 12, 24576, unexpected)


@pytest.mark.parametrize("value", ["0", "16385", "24 GB", "-16", "NaN", "３０００"])
def test_allocator_guards(value: str) -> None:
    with pytest.raises(ValueError):
        allocator_limit(value, 16 * 2**30)
    assert allocator_limit("", 16 * 2**30) == 16384
    assert allocator_limit("12000", 16 * 2**30) == 12000
