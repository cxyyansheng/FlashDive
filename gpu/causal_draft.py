"""Fuse short, learned token proposals with full-model causal verification in one graph."""

from __future__ import annotations

from typing import Any

import torch

from fast_decode import LIMIT, MAX_RESPONSE, Draft, Verify
from fast_vision import allocate


class CausalDraft(Verify):
    """The proposed suffix never enters the accepted prefix until the backbone agrees."""

    def __init__(self, model: Any, kv: torch.Tensor, draft: Draft, guesses: int = 4) -> None:
        if guesses not in (2, 4) or guesses > draft.core[-1].out_features // draft.table.numel():
            raise ValueError("Incompatible causal proposal length")
        self.draft = draft
        self.hidden = allocate(1, model.config.text_config.hidden_size)
        self.stage = allocate(1, dtype=torch.long)
        super().__init__(model, kv, guesses + 1)

    def forward(self) -> None:
        scores = self.draft.scores(self.hidden, self.tokens[0, :1], self.stage)
        proposals = self.draft.table[scores[: self.width - 1].argmax(-1)]
        self.tokens[0, 1:].copy_(proposals)
        super().forward()
        self.result = torch.cat((self.best, proposals))

    @torch.inference_mode()
    def run(
        self,
        token: torch.Tensor,
        hidden: torch.Tensor,
        length: int,
        position: torch.Tensor,
        eos: set[int],
        *,
        seed: tuple[int, ...] = (),
    ) -> tuple[list[int], int, int]:
        if length + MAX_RESPONSE + self.width > LIMIT or seed not in ((), (58,)):
            raise ValueError("Invalid prefix for causal verification")
        self.position.copy_(position)
        self.position.add_(1)
        self.at.fill_(length)
        ids = [*seed, int(token)]
        stop = eos | {60} if ids[0] == 58 else eos
        rounds = 0
        while len(ids) < MAX_RESPONSE and ids[-1] not in stop:
            self.tokens[0, :1].copy_(token)
            self.stage.fill_(len(ids) - 1)
            self.hidden.copy_(hidden)
            self.graph.replay()
            result = self.result.tolist()
            rounds += 1
            for j, answer in enumerate(result[: self.width]):
                ids.append(answer)
                if answer in stop or len(ids) >= MAX_RESPONSE:
                    break
                if j == self.width - 1 or answer != result[self.width + j]:
                    token = self.best[j : j + 1]
                    hidden = self.h[0, j : j + 1]
                    self.at.add_(j + 1)
                    self.position.add_(j + 1)
                    break
        return ids, rounds, len(ids) - 1 - len(seed) - rounds
