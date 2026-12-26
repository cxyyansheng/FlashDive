"""Opt-in 8B or 32B click/decline proposal. Automatic input still requires independent literal and geometry checks."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import vision_gate
from assistant_engine import Assistant
from policy import NoAction, Step


def worker_client() -> type:
    root = Path(__file__).resolve().parents[1] / "experiments" / "early"
    if not (root / "branch_client.py").is_file():
        raise RuntimeError("Missing trial modules. Use launch.sh without -fast to run the regular version.")
    sys.path.append(str(root))
    import branch_client

    if Path(branch_client.__file__).resolve() != root / "branch_client.py":
        raise RuntimeError("Unexpected trial module location")
    return branch_client.LocalModel


class CheckedPointer(Assistant):
    accepted = 0
    resumed = 0
    candidate_limit = 1

    def eligible(self, step: Step) -> bool:
        return bool(
            self.use_vision
            and self.checked_vision
            and self.mini_live
            and not self.control_first
            and step.quoted
            and vision_gate.eligible(self.surface)
            and not getattr(self.surface, "readonly_image", False)
        )

    async def infer(self, step: Step, image: bytes) -> dict:
        if not self.eligible(step):
            return await super().infer(step, image)
        self.check()
        request = dict(image=base64.b64encode(image).decode(), goal=vision_gate.prompt(step), live=True, edge=672)
        response = await self.model.ask("ground", parallel="propose", **request)
        self.check()
        if not response.get("parallel"):
            raise NoAction("No independent point proposal")
        response["_trial_request"] = request
        return response

    async def propose(self, step: Step, before: dict, response: dict | None = None) -> tuple[dict, dict]:
        if response is None and self.eligible(step):
            response = await self.infer(step, await self.surface.image())
        if not response or not response.get("parallel"):
            return await super().propose(step, before, response)
        self.check()
        package = response.pop("_trial_request", None)
        if not self.eligible(step) or not package or package["goal"] != vision_gate.prompt(step):
            raise NoAction("The active request changed")
        items = before["items"]
        # The model supplies every point. A verifier may reject one but must never synthesize a replacement.
        considered: list[list[int]] = []
        for field in ("point", "local", "other")[: self.candidate_limit]:
            xy = response.get(field)
            if not isinstance(xy, list) or len(xy) != 2 or any(type(q) is not int for q in xy) or xy in considered:
                continue
            self.check()
            considered.append(xy)
            try:
                item = await self.resolve(step, items, xy)
                self.check()
                if not vision_gate.agrees(self.surface, step, items, item):
                    continue
                if self.candidate_limit > 1 and item.get("role") == "link":
                    proof = getattr(self.surface, "identical_link", None)
                    if proof is None or not await proof(item, xy):
                        continue
                self.check()
                response["point"] = xy
                self.accepted += 1
                break
            except NoAction:
                self.check()
        else:
            self.check()
            if not self.eligible(step):
                raise NoAction("The active permission changed")
            second = await self.model.ask("ground", parallel="resume", **package)
            self.check()
            second["ms"] += response["ms"]
            response = second
            self.resumed += 1
        self.check()
        return await super().propose(step, before, response)
