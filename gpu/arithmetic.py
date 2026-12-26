"""Optional arithmetic grammar for the isolated calculator. This is a parser, not a vision prediction."""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from policy import MAX_STEPS, NoAction, Step, exact, normalized

EXPRESSION = re.compile(
    r"(?:(?:请|帮我|用计算器|计算一下|计算|算一下|算出|算算|算|please|compute|calculate|what is)\s*)*"
    r"([0-9]{1,3})\s*(\+|−|-|×|\*|÷|/|加上?|减去?|乘以?|除以|plus|minus|times|divided by)\s*([0-9]{1,3})"
    r"\s*(?:等于多少|是多少|的结果|=)?[?？。!！]*"
)
FUNCTIONS = {
    "add": (operator.add, ("+", "加", "加上", "plus")),
    "subtract": (operator.sub, ("-", "−", "减", "减去", "minus")),
    "multiply": (operator.mul, ("*", "×", "乘", "乘以", "times")),
    "divide": (operator.truediv, ("/", "÷", "除以", "divided by")),
}


@dataclass(frozen=True)
class Calculation:
    buttons: list[str]
    expected: Decimal

    def plan(self, view: dict) -> list[Step]:
        labels = (["clear"] if view.get("content") else []) + self.buttons
        if len(labels) > MAX_STEPS:
            raise NoAction(f"需要按键超过 {MAX_STEPS} 次，请缩短算式")
        steps = [Step(f"按「{name}」", name, True) for name in labels]
        for step in steps:
            if exact(step, view["items"]) is None:
                raise NoAction(f"未找到所需的「{step.label}」按键，未开始计算")
        return steps

    def verify(self, view: dict) -> str:
        values = view.get("content", [])
        if len(values) == 1:
            raw = normalized(values[0]).replace("−", "-").replace(" ", "")
            try:
                number = Decimal(raw)
                if number.is_finite() and abs(number - self.expected) <= Decimal("0.000000001"):
                    return f"已核对计算器显示值 {values[0]}"
            except InvalidOperation:
                pass
        raise NoAction("结果栏与预期算术结果不一致，请检查窗口")


def calculation(text: str) -> Calculation | None:
    match = EXPRESSION.fullmatch(normalized(text))
    if not match:
        return None
    a, op, b = match.groups()
    for button, (fn, symbols) in FUNCTIONS.items():
        if op in symbols:
            if button == "divide" and int(b) == 0:
                raise NoAction("除数为零，未按键")
            labels = [*str(int(a)), button, *str(int(b)), "result"]
            return Calculation(labels, fn(Decimal(a), Decimal(b)))
    return None
