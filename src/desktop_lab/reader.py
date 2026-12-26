"""Deterministic CPU example. Operates on an in-memory reader with no host input APIs."""

from __future__ import annotations

import re
from dataclasses import dataclass

EXAMPLE = 'Click "Reading settings" then click "Large type" then click "Night mode"'
EXAMPLE_ZH = "点「阅读设置」然后点「大号字体」然后点「夜间模式」"
LABELS = {
    "settings": ("Reading settings", "阅读设置"),
    "large": ("Large type", "大号字体"),
    "normal": ("Normal type", "正常字号"),
    "night": ("Night mode", "夜间模式"),
    "day": ("Day mode", "日间模式"),
}
ALIASES = {text.casefold(): name for name, forms in LABELS.items() for text in forms}
COMMAND = re.compile(
    r'(?:click|open|点(?:击)?|打开)\s*(?:"([^"\r\n]{1,50})"|「([^」\r\n]{1,50})」|“([^”\r\n]{1,50})”)'
    r"(?:\s*(?:,?\s*then\s+|，?然后|，?再)\s*|\s*$)",
    re.IGNORECASE,
)


class Blocked(ValueError):
    """A new observation or an explicit user decision is needed before acting."""


def parse(instruction: str) -> tuple[str, ...]:
    text = instruction.strip()
    if not text or len(text) > 480:
        raise Blocked("empty-or-overlong")
    goals = []
    while text:
        match = COMMAND.match(text)
        if not match or len(goals) >= 8:
            raise Blocked("outside-grammar")
        label = next(s for s in match.groups() if s is not None)
        goal = ALIASES.get(label.casefold())
        if not goal:
            raise Blocked("unknown-label")
        if match.end() == len(text) and text[-1] not in '"」”':
            raise Blocked("unfinished-command")
        goals.append(goal)
        text = text[match.end() :]
    return tuple(goals)


@dataclass(frozen=True)
class Proposal:
    generation: int
    frame: int
    step: int
    action: str


class Reader:
    """A frame changes on every receipt. A new intent immediately invalidates old proposals."""

    def __init__(self) -> None:
        self.expanded = self.large = self.night = False
        self.generation = self.frame = self.step = 0
        self.plan: tuple[str, ...] = ()
        self.receipts: list[tuple[int, int, str]] = []
        self.active = False

    def stop(self) -> None:
        self.generation += 1
        self.active = False
        self.plan = ()
        self.step = 0

    def submit(self, instruction: str) -> None:
        self.stop()
        self.plan = parse(instruction)
        self.active = True

    def observe_change(self) -> None:
        self.frame += 1

    def visible(self) -> tuple[str, ...]:
        if not self.expanded:
            return ("settings",)
        return ("normal" if self.large else "large", "day" if self.night else "night")

    def propose(self) -> Proposal:
        if not self.active or self.step >= len(self.plan):
            raise Blocked("inactive")
        return Proposal(self.generation, self.frame, self.step, self.plan[self.step])

    def commit(self, p: Proposal) -> None:
        if not self.active or p.generation != self.generation:
            raise Blocked("cancelled")
        if p.frame != self.frame or p.step != self.step:
            raise Blocked("stale")
        if p.action != self.plan[self.step] or self.visible().count(p.action) != 1:
            self.stop()
            raise Blocked("mismatch")
        if p.action == "settings":
            self.expanded = True
        elif p.action in ("large", "normal"):
            self.large = p.action == "large"
        else:
            self.night = p.action == "night"
        self.observe_change()
        self.receipts.append((self.generation, self.frame, p.action))
        self.step += 1
        if self.step == len(self.plan):
            self.active = False

    def review(self) -> bool:
        observed = [a for g, _, a in self.receipts if g == self.generation]
        if not self.plan or self.active or tuple(observed) != self.plan:
            return False
        expected = {}
        for action in self.plan:
            if action in ("large", "normal"):
                expected["large"] = action == "large"
            elif action in ("night", "day"):
                expected["night"] = action == "night"
            else:
                expected["expanded"] = True
        return all(getattr(self, k) == v for k, v in expected.items())


def run(instruction: str = EXAMPLE, event: str = "none") -> dict:
    """Inject a deterministic change just before the second commit, or first if only one was requested."""
    if event not in ("none", "stop", "change", "refresh"):
        raise ValueError("Unrecognized intervention")
    reader = Reader()
    trace = []

    def record(op: str, action: str = "") -> None:
        trace.append(
            {
                "op": op,
                "action": action,
                "generation": reader.generation,
                "frame": reader.frame,
                "expanded": reader.expanded,
                "large": reader.large,
                "night": reader.night,
                "commits": len(reader.receipts),
            }
        )

    def result(state: str) -> dict:
        return {
            "source": "simulated reader",
            "state": state,
            "verified": reader.review(),
            "committed": [item[-1] for item in reader.receipts],
            "events": trace,
        }

    try:
        reader.submit(instruction)
        record("receive")
        threshold = min(1, len(reader.plan) - 1)
        injected = False
        while reader.active:
            request = reader.propose()
            record("propose", request.action)
            if not injected and event != "none" and reader.step == threshold:
                injected = True
                if event == "stop":
                    reader.stop()
                elif event == "change":
                    reader.submit('click "Night mode"' if reader.expanded else 'click "Reading settings"')
                else:
                    reader.observe_change()
                record(event)
            try:
                reader.commit(request)
            except Blocked as error:
                if str(error) not in ("cancelled", "stale"):
                    raise
                record("discard", request.action)
                if not reader.active:
                    return result("stopped")
            else:
                record("receipt", request.action)
        record("review")
        return result("complete" if reader.review() else "unverified")
    except Blocked as error:
        record(str(error))
        return result("blocked")
