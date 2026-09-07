"""DINOv3 ViT-L/16 backbone + 3 classification heads (CLS + mean-patch features)."""
from __future__ import annotations

import re

import torch
import torch.nn as nn
from transformers import AutoModel

from dataset import CLASSES


class DINOv3MultiTask(nn.Module):
    def __init__(self, backbone_id: str, dropout: float = 0.2, emotion_hidden: int = 512,
                 gradient_checkpointing: bool = True, local_files_only: bool = False):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_id,
                                                  local_files_only=local_files_only).float()
        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        d = self.backbone.config.hidden_size
        # sequence = [CLS] + [register x n] + [patch x P] -> skip CLS+registers for the mean
        self.n_special = 1 + getattr(self.backbone.config, "num_register_tokens", 4)
        self.norm = nn.LayerNorm(2 * d)
        self.drop = nn.Dropout(dropout)
        self.head_arousal = nn.Linear(2 * d, len(CLASSES["arousal"]))
        self.head_valence = nn.Linear(2 * d, len(CLASSES["valence"]))
        self.head_emotion = nn.Sequential(
            nn.Linear(2 * d, emotion_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(emotion_hidden, len(CLASSES["emotion"])))
        self.backbone_frozen = False

    def freeze_backbone(self) -> None:
        self.backbone_frozen = True
        for p in self.backbone.parameters():
            p.requires_grad = False

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.backbone_frozen:
            with torch.no_grad():
                h = self.backbone(pixel_values=pixel_values).last_hidden_state
        else:
            h = self.backbone(pixel_values=pixel_values).last_hidden_state
        feat = torch.cat([h[:, 0], h[:, self.n_special:].mean(dim=1)], dim=1)
        feat = self.drop(self.norm(feat))
        return {"arousal": self.head_arousal(feat),
                "valence": self.head_valence(feat),
                "emotion": self.head_emotion(feat)}

    def backbone_depth(self, name: str) -> int:
        """0 = top encoder layer (highest LR), larger = deeper."""
        m = re.search(r"encoder\.layers\.(\d+)\.", name)
        if m:
            return self.backbone.config.num_hidden_layers - 1 - int(m.group(1))
        return self.backbone.config.num_hidden_layers   # embeddings / final norm
