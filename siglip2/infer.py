"""Inference: predict arousal/valence/emotion for one image or a folder.

  python infer.py --ckpt outputs/best.pt --image path/to.jpg
  python infer.py --ckpt outputs/best.pt --folder path/to/dir [--fuse-hierarchy]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from config import NORM_MEAN, NORM_STD
from dataset import build_transform
from model import SiglipMultiTask

TASKS = ["arousal", "valence", "emotion"]


def load_ckpt(path: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    model = SiglipMultiTask(meta["backbone"], gradient_checkpointing=False)
    model.load_state_dict(ckpt["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), meta, device


@torch.no_grad()
def predict_image(model, meta, device, image_path: Path, fuse_hierarchy: bool,
                  hierarchy: dict | None):
    tfm = build_transform(train=False, image_size=meta["image_size"])
    x = tfm(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    out = model(x)
    result = {}
    for t in TASKS:
        p = F.softmax(out[t].float(), dim=-1)[0].cpu()
        classes = meta["classes"][t]
        entry = {c: round(float(p[i]), 4) for i, c in enumerate(classes)}
        pred = classes[int(p.argmax())]
        if fuse_hierarchy and hierarchy is not None and t in ("arousal", "valence"):
            key = f"p_{t}_given_emotion"
            e_prob = F.softmax(out["emotion"].float(), dim=-1)[0].cpu()
            table = hierarchy[key]           # emotion -> list of probs over this head's classes
            classes_e = meta["classes"]["emotion"]
            classes_t = meta["classes"][t]
            p_from_e = torch.tensor([
                sum(float(e_prob[i]) * table[ce][j] for i, ce in enumerate(classes_e))
                for j in range(len(classes_t))])
            fused = 0.5 * p + 0.5 * p_from_e
            pred = meta["classes"][t][int(fused.argmax())]
            entry = {**entry, "fused": {c: round(float(fused[i]), 4)
                                        for i, c in enumerate(meta["classes"][t])},
                     "fused_pred": pred}
        result[t] = {"prediction": pred, "probabilities": entry}
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="outputs/best.pt")
    ap.add_argument("--image", default=None)
    ap.add_argument("--folder", default=None)
    ap.add_argument("--fuse-hierarchy", action="store_true",
                    help="blend the direct heads with emotion-derived arousal/valence")
    args = ap.parse_args()

    model, meta, device = load_ckpt(args.ckpt)
    hierarchy = None
    if args.fuse_hierarchy:
        from config import DATA_DIR
        hierarchy = json.loads((DATA_DIR / "hierarchy.json").read_text(encoding="utf-8"))

    paths = []
    if args.image:
        paths = [Path(args.image)]
    elif args.folder:
        paths = sorted(p for p in Path(args.folder).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    else:
        ap.error("--image or --folder required")

    for p in paths:
        res = predict_image(model, meta, device, p, args.fuse_hierarchy, hierarchy)
        print(f"{p}: " + json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
