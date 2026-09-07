"""Evaluate the best checkpoint on the held-out test split.

Per-task overall accuracy, macro-F1, balanced accuracy; confusion matrices
(PNG + CSV); optional test-time augmentation (hflip + multi-scale).

  python eval.py --ckpt outputs/best.pt [--tta]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, accuracy_score
from torchvision import transforms

from config import DATA_DIR, NORM_MEAN, NORM_STD
from dataset import LABEL_TO_IDX, load_manifest
from model import SiglipMultiTask

TASKS = ["arousal", "valence", "emotion"]


def build_tta_transform(image_size: int) -> transforms.Compose:
    norm = transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    to_tensor = transforms.ToTensor()
    return transforms.Compose([
        transforms.Lambda(lambda img: [
            norm(to_tensor(img.resize((image_size, image_size), Image.BILINEAR))),
            norm(to_tensor(img.transpose(Image.FLIP_LEFT_RIGHT).resize(
                (image_size, image_size), Image.BILINEAR))),
        ]),
    ])


@torch.no_grad()
def predict(model, rows, classes, device, batch_size: int, tta: bool, image_size: int):
    """Return per-task probability matrices averaged over TTA views."""
    y_true = {t: np.array([LABEL_TO_IDX[t][r[t]] for r in rows]) for t in TASKS}
    probs = {t: [] for t in TASKS}
    model.eval()
    tfm = build_tta_transform(image_size)
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        views = [torch.stack(v) for v in zip(*(tfm(Image.open(r["image_path"]).convert("RGB"))
                                               for r in chunk))]
        if not tta:
            views = views[:1]
        p = None
        for v in views:
            out = model(v.to(device))
            pv = {t: F.softmax(out[t].float(), dim=-1) for t in TASKS}
            p = {t: pv[t] if p is None else p[t] + pv[t] for t in TASKS}
        n = len(views)
        for t in TASKS:
            probs[t].append((p[t] / n).cpu())
    for t in TASKS:
        probs[t] = torch.cat(probs[t]).numpy()
    return probs, y_true


def plot_cm(cm: np.ndarray, classes: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(5, 0.6 * len(classes)), max(4, 0.5 * len(classes))))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="outputs/best.pt")
    ap.add_argument("--tta", action="store_true", help="hflip (+square resize) averaging")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-dir", default=None, help="default: <ckpt dir>/eval_tta or /eval")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SiglipMultiTask(meta["backbone"], gradient_checkpointing=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    rows = [r for r in load_manifest(DATA_DIR / "manifest.csv") if r["split"] == "test"]
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent / ("eval_tta" if args.tta else "eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    probs, y_true = predict(model, rows, meta["classes"], device, args.batch_size,
                            args.tta, meta["image_size"])

    report = {"n_test": len(rows), "tta": args.tta, "tasks": {}}
    for t in TASKS:
        classes = meta["classes"][t]
        y_pred = probs[t].argmax(1)
        cm = confusion_matrix(y_true[t], y_pred, labels=range(len(classes)))
        metrics = {
            "accuracy": float(accuracy_score(y_true[t], y_pred)),
            "macro_f1": float(f1_score(y_true[t], y_pred, average="macro")),
            "weighted_f1": float(f1_score(y_true[t], y_pred, average="weighted")),
            "balanced_accuracy": float(balanced_accuracy_score(y_true[t], y_pred)),
        }
        report["tasks"][t] = metrics
        print(f"[{t}] acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
              f"weighted_f1={metrics['weighted_f1']:.4f} balanced_acc={metrics['balanced_accuracy']:.4f}")
        np.savetxt(out_dir / f"confusion_{t}.csv", cm, fmt="%d", delimiter=",",
                   header=",".join(classes), comments="")
        plot_cm(cm, classes, f"{t} (acc={metrics['accuracy']:.3f})", out_dir / f"confusion_{t}.png")

    report_path = out_dir / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {report_path} and confusion matrices to {out_dir}")


if __name__ == "__main__":
    main()
