"""Multi-task losses: dampened class-weighted CE + optional hierarchy consistency."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (CLASS_WEIGHT_DAMP, DATA_DIR, EMOTION_CLASSES,
                    LABEL_SMOOTHING_BINARY)


def dampened_weights(counts, damp: float = CLASS_WEIGHT_DAMP) -> torch.Tensor:
    """Mild class weights (1/freq)**damp, mean-normalised (damp=1 -> full inverse freq)."""
    counts = np.asarray(counts, dtype=np.float64)
    w = (1.0 / np.maximum(counts, 1.0)) ** damp
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


class MultiTaskLoss(nn.Module):
    """total = w_a*CE_a + w_v*CE_v + w_e*CE_e (+ hierarchy consistency).

    The consistency term compares the direct arousal/valence head with the
    distribution implied by the emotion head through data-driven conditional
    tables P(arousal|emotion), P(valence|emotion) estimated on the train split
    (near-deterministic on the circumplex).
    """

    def __init__(self, counts: dict[str, list[int]],
                 task_weights: dict[str, float] | None = None,
                 class_weight_damp: float = CLASS_WEIGHT_DAMP,
                 hierarchy_weight: float = 0.1,
                 hierarchy_file: Path | None = None):
        super().__init__()
        self.task_weights = task_weights or {"arousal": 1.0, "valence": 1.0, "emotion": 1.0}
        self.hierarchy_weight = hierarchy_weight
        self.register_buffer("w_arousal", dampened_weights(counts["arousal"], class_weight_damp))
        self.register_buffer("w_valence", dampened_weights(counts["valence"], class_weight_damp))
        self.register_buffer("w_emotion", dampened_weights(counts["emotion"], class_weight_damp))
        hier = json.loads((hierarchy_file or DATA_DIR / "hierarchy.json").read_text(encoding="utf-8"))
        self.register_buffer("p_a_given_e", torch.tensor(
            [hier["p_arousal_given_emotion"][e] for e in EMOTION_CLASSES], dtype=torch.float32))
        self.register_buffer("p_v_given_e", torch.tensor(
            [hier["p_valence_given_emotion"][e] for e in EMOTION_CLASSES], dtype=torch.float32))

    def _ce(self, logits: torch.Tensor, target: torch.Tensor,
            weight: torch.Tensor, smoothing: float) -> torch.Tensor:
        return F.cross_entropy(logits, target, weight=weight, label_smoothing=smoothing)

    def forward(self, logits: dict[str, torch.Tensor], labels: dict[str, torch.Tensor]):
        logits = {k: v.float() for k, v in logits.items()}
        losses = {
            "arousal": self._ce(logits["arousal"], labels["arousal"], self.w_arousal, LABEL_SMOOTHING_BINARY),
            "valence": self._ce(logits["valence"], labels["valence"], self.w_valence, LABEL_SMOOTHING_BINARY),
            "emotion": self._ce(logits["emotion"], labels["emotion"], self.w_emotion, 0.0),
        }
        total = sum(self.task_weights[k] * v for k, v in losses.items())
        if self.hierarchy_weight > 0 and self.training:
            probs_e = F.softmax(logits["emotion"], dim=-1)
            for name, table in (("arousal", self.p_a_given_e), ("valence", self.p_v_given_e)):
                soft = probs_e @ table                       # P(head | emotion)
                cons = -(soft * F.log_softmax(logits[name], dim=-1)).sum(-1).mean()
                total = total + self.hierarchy_weight * cons
                losses[f"{name}_hier"] = cons.detach()
        return total, losses
