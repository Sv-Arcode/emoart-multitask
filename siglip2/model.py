"""SigLIP2 vision encoder + 3 linear classification heads.

Note on transformers compatibility: in transformers >= 5 the classic
fixed-resolution SigLIP2 checkpoints (google/siglip2-*-patch16-384) are mapped
to the `siglip` architecture (`SiglipModel`), while the `siglip2` class became
the NaFlex-style dynamic-resolution implementation. `AutoModel` resolves the
right class on both 4.x and 5.x; we take `.vision_model` (attention-pooled,
returns `pooler_output`).
"""
from __future__ import annotations

import re

import torch
import torch.nn as nn
from transformers import AutoModel

from config import NUM_CLASSES


class SiglipMultiTask(nn.Module):
    def __init__(self, backbone_id: str, dropout: float = 0.2,
                 freeze_backbone: bool = False, gradient_checkpointing: bool = True):
        super().__init__()
        full = AutoModel.from_pretrained(backbone_id).float()
        self.backbone = full.vision_model if hasattr(full, "vision_model") else full
        if full is not self.backbone:
            del full
        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        hidden = self.backbone.config.hidden_size
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({t: nn.Linear(hidden, n) for t, n in NUM_CLASSES.items()})
        self.backbone_frozen = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.backbone_frozen:
            with torch.no_grad():
                feat = self.backbone(pixel_values=pixel_values).pooler_output
        else:
            feat = self.backbone(pixel_values=pixel_values).pooler_output
        feat = self.drop(self.norm(feat))
        return {t: head(feat) for t, head in self.heads.items()}

    def backbone_depth(self, name: str) -> int:
        """Layer-wise LR depth: 0 = top encoder layer (highest LR), larger = deeper."""
        m = re.search(r"(?:vision_model\.)?encoder\.layers\.(\d+)\.", name)
        if m:
            return self.backbone.config.num_hidden_layers - 1 - int(m.group(1))
        return self.backbone.config.num_hidden_layers   # embeddings / pooler -> deepest
