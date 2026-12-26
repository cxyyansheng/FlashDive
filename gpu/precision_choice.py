"""Pick an inference path before allocating an additional set of prefill weights."""

from __future__ import annotations

from collections.abc import Callable


def select_precision(requested: str, major: int, budget_mib: int, rowwise_available: Callable[[], bool]) -> str:
    if requested not in {"auto", "bf16", "fp8"}:
        raise ValueError("不认识的精度设置，请使用 auto、bf16、fp8")
    if major < 8:
        raise ValueError("图推理要求支持 BF16 的设备。可以先用 --workspace --no-model 运行文字模式")
    if requested == "bf16":
        return "bf16"
    if requested == "auto" and (major < 9 or budget_mib < 20480):
        return "bf16"
    if major >= 9 and rowwise_available():
        return "fp8"
    if requested == "fp8":
        raise ValueError("此环境未通过按行 FP8 运算检查，请使用 --precision bf16")
    return "bf16"


def allocator_limit(value: str, physical_bytes: int) -> int:
    """Optional process-local PyTorch budget in MiB. This does not resize a device."""
    physical = physical_bytes // 2**20
    if not value:
        return physical
    if not value.isascii() or not value.isdecimal() or not 0 < int(value) <= physical:
        raise ValueError("SKY_ALLOCATOR_MIB 需要正整数，且不能超过实际显存")
    return int(value)
