"""Dataset + transforms for the SigLIP emotion project (EmoArt-5k)."""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import (AROUSAL_CLASSES, CLASSES, EMOTION_CLASSES, IMAGE_SIZE,
                    NORM_MEAN, NORM_STD, VALENCE_CLASSES)

LABEL_TO_IDX = {t: {c: i for i, c in enumerate(cls)} for t, cls in CLASSES.items()}


def load_manifest(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_transform(train: bool, image_size: int = IMAGE_SIZE) -> transforms.Compose:
    norm = transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),   # mild: colour encodes emotion
            transforms.RandAugment(num_ops=2, magnitude=7),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size),
                          interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        norm,
    ])


class EmoArtDataset(Dataset):
    """Rows come from data/manifest.csv with absolute, verified image paths."""

    def __init__(self, rows: list[dict], train: bool, image_size: int = IMAGE_SIZE):
        self.rows = rows
        self.transform = build_transform(train, image_size)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        r = self.rows[idx]
        img = Image.open(r["image_path"]).convert("RGB")
        return {
            "pixel_values": self.transform(img),
            "arousal": LABEL_TO_IDX["arousal"][r["arousal"]],
            "valence": LABEL_TO_IDX["valence"][r["valence"]],
            "emotion": LABEL_TO_IDX["emotion"][r["emotion"]],
            "index": idx,
        }
