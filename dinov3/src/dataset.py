"""Dataset + transforms for the DINOv3 emotion project (EmoArt-5k)."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

AROUSAL_CLASSES = ["Low", "High"]
VALENCE_CLASSES = ["Negative", "Positive"]
EMOTION_CLASSES = ["Alarmed", "Annoyed", "Aroused", "Bored", "Calm", "Contentment",
                   "Excited", "Frustrated", "Glad", "Happy", "Sad", "Tired"]
CLASSES = {"arousal": AROUSAL_CLASSES, "valence": VALENCE_CLASSES, "emotion": EMOTION_CLASSES}
LABEL_TO_IDX = {t: {c: i for i, c in enumerate(cls)} for t, cls in CLASSES.items()}

# DINOv3 uses standard ImageNet normalisation.
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


def load_splits(project_dir: Path, splits_file: str) -> dict:
    data = json.loads((project_dir / splits_file).read_text(encoding="utf-8"))
    return data


def build_transform(train: bool, image_size: int = 224) -> transforms.Compose:
    norm = transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),   # kept mild: colour encodes emotion
            transforms.RandAugment(num_ops=2, magnitude=7),
            transforms.ToTensor(),
            norm,
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),
        ])
    return transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224),
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        norm,
    ])


class EmoArtDataset(Dataset):
    """Rows: [{image_path, arousal, valence, emotion}, ...] from splits.json."""

    def __init__(self, rows: list[dict], train: bool, image_size: int = 224):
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
