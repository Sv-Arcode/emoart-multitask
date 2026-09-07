"""Losses: label-smoothed CE (binary heads), class-balanced focal (emotion),
multi-task combiner with optional Kendall uncertainty weighting."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def effective_number_weights(counts, beta: float = 0.999) -> torch.Tensor:
    """Class-balanced weights 1/E_n with E_n=(1-beta^n)/(1-beta), mean-normalised."""
    counts = np.asarray(counts, dtype=np.float64)
    en = (1.0 - beta ** counts) / (1.0 - beta)
    w = 1.0 / np.maximum(en, 1e-12)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def dampened_weights(counts, damp: float = 0.5) -> torch.Tensor:
    """(1/freq)**damp mean-normalised - used for the mild weighted sampler."""
    counts = np.asarray(counts, dtype=np.float64)
    w = (1.0 / np.maximum(counts, 1.0)) ** damp
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else torch.tensor([]))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        logp = F.log_softmax(logits, dim=-1)
        w = self.weight if self.weight.numel() else None
        ce = F.nll_loss(logp, target, weight=w, reduction="none")
        p_t = logp.gather(1, target.unsqueeze(1)).exp().squeeze(1)
        return ((1.0 - p_t) ** self.gamma * ce).mean()


class MultiTaskLoss(nn.Module):
    def __init__(self, counts: dict[str, list[int]], task_weights: dict[str, float],
                 label_smoothing: float = 0.1, focal_gamma: float = 2.0,
                 focal_beta: float = 0.999, uncertainty: bool = False):
        super().__init__()
        self.task_weights = task_weights
        self.uncertainty = uncertainty
        self.ce_arousal = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.ce_valence = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.focal_emotion = FocalLoss(
            focal_gamma, effective_number_weights(counts["emotion"], focal_beta))
        if uncertainty:
            self.log_vars = nn.Parameter(torch.zeros(3))

    def forward(self, logits: dict[str, torch.Tensor], labels: dict[str, torch.Tensor]):
        losses = {
            "arousal": self.ce_arousal(logits["arousal"].float(), labels["arousal"]),
            "valence": self.ce_valence(logits["valence"].float(), labels["valence"]),
            "emotion": self.focal_emotion(logits["emotion"], labels["emotion"]),
        }
        if self.uncertainty:
            total = sum(0.5 * torch.exp(-lv) * losses[k] + 0.5 * lv
                        for k, lv in zip(("arousal", "valence", "emotion"), self.log_vars))
        else:
            total = sum(self.task_weights[k] * v for k, v in losses.items())
        return total, losses
