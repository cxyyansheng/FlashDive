"""Reuse the outer VLM prefill after a failed independent target check. No action is dispatched by this worker."""

import base64
import io
import os
import re
import sys
from pathlib import Path

os.environ["SKY_POINT_STYLE"] = "default" if os.environ.get("SKY_EARLY_STYLE") == "stock" else "json"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
import json

import torch
from nar_fit import predict
from PIL import Image
from safetensors.torch import load_file
from scale_nar import ParallelReader, SavedPass, pointer, root

import worker
from worker import Model


class Cascade:
    def __init__(self, model):
        self.b = model.live_backend()
        folder = os.environ["SKY_POINTER_TRIAL"]
        if folder not in ("pointer8", "pointer32"):
            raise ValueError("Unknown set of proposal heads")
        path = root / folder
        width = self.b.core.model.config.text_config.hidden_size
        self.net = pointer(width).cuda()
        self.cut = int(os.environ.get("SKY_CUT_LAYER", "0"))
        if not 0 <= self.cut < self.b.core.model.config.text_config.num_hidden_layers:
            raise ValueError("Cut outside the text model")
        variant = f"cut{self.cut}.safetensors" if self.cut else "pointer.safetensors"
        self.net.load_state_dict(load_file(str(path / variant), device="cuda:0"))
        self.net.eval()
        selection = json.loads((path / "heads.json").read_text())
        if self.cut:
            from cut_pointer import SplitReader

            self.reader = SplitReader(self.b, selection, self.cut)
        else:
            self.reader = ParallelReader(self.b, selection)
            self.reader.context_type = SavedPass
        self.pending = None

    def propose(self, raw, goal, edge):
        self.pending = None
        output = predict(self.net, self.reader, raw, goal, edge)
        self.pending = raw, goal, edge
        return dict(**output, engine="parallel", precision="BF16", parallel=True)

    def resume(self, raw, goal, edge):
        g = self.b.core
        if self.pending != (raw, goal, edge):
            self.pending = None
            return self.b.locate(raw, goal, edge)
        self.pending = None
        length, token, hidden, pos, dims = self.reader.resume() if self.cut else self.reader.saved
        ids, n, a = g.branches.run(token, hidden, length, pos, g.end)
        text = g.tokenizer.decode(ids, skip_special_tokens=True).strip()
        match = re.fullmatch(r"\[\s*([0-9]{1,4})\s*,\s*([0-9]{1,4})\s*\]", text)
        point = None
        if match and max(map(int, match.groups())) < 1000:
            point = [int(v) * n // 1000 for v, n in zip(match.groups(), dims, strict=True)]
        return dict(point=point, engine="continued", precision="BF16", resumed=True, rounds=n)


ground_base = Model.ground
warm_base = Model.warm
clear_base = Model.forget


@torch.inference_mode()
def warm(self, req):
    data = warm_base(self, req)
    self.cascade = Cascade(self)
    buf = io.BytesIO()
    Image.new("RGB", (1120, 832), "white").save(buf, "JPEG", quality=86)
    for goal in ("Click a visible label.", "Click a visible item. " * 13):
        args = (buf.getvalue(), goal, int(os.environ.get("SKY_TRIAL_EDGE", "800")))
        self.cascade.propose(*args)
        self.cascade.resume(*args)
    return data


@torch.inference_mode()
def ground(self, req):
    if (
        req.get("live")
        and req.get("edge") == int(os.environ.get("SKY_TRIAL_EDGE", "800"))
        and req.get("parallel") in ("propose", "resume")
    ):
        args = (base64.b64decode(req["image"], validate=True), req["goal"], req["edge"])
        if req["parallel"] == "propose":
            return self.cascade.propose(*args)
        return self.cascade.resume(*args)
    if hasattr(self, "cascade"):
        self.cascade.pending = None
    return ground_base(self, req)


def clear(self, req):
    if hasattr(self, "cascade"):
        self.cascade.pending = None
    return clear_base(self, req)


Model.ground = ground
Model.warm = warm
Model.forget = clear
if __name__ == "__main__":
    worker.serve()
