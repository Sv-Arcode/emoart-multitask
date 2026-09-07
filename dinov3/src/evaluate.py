"""Test-split evaluation: per-task accuracy / macro-F1 / weighted-F1,
per-class P/R/F1, confusion matrices (PNG + CSV); optional hflip TTA.

  python src/evaluate.py --ckpt outputs/best.pt [--tta]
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
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from torch.utils.data import DataLoader

from dataset import CLASSES, EmoArtDataset, LABEL_TO_IDX
from model import DINOv3MultiTask

PROJECT_DIR = Path(__file__).resolve().parent.parent
TASKS = ["arousal", "valence", "emotion"]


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


@torch.no_grad()
def predict(model, loader, device: str, tta: bool):
    probs = {t: [] for t in TASKS}
    y_true = {t: [] for t in TASKS}
    model.eval()
    for batch in loader:
        x = batch["pixel_values"].to(device, non_blocking=True)
        views = [x] + ([x.flip(-1)] if tta else [])
        acc = None
        for v in views:
            out = model(v)
            pv = {t: F.softmax(out[t].float(), dim=-1) for t in TASKS}
            acc = pv if acc is None else {t: acc[t] + pv[t] for t in TASKS}
        for t in TASKS:
            probs[t].append((acc[t] / len(views)).cpu())
            y_true[t].append(batch[t])
    return {t: torch.cat(probs[t]).numpy() for t in TASKS}, \
           {t: torch.cat(y_true[t]).numpy() for t in TASKS}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=str(PROJECT_DIR / "outputs" / "best.pt"))
    ap.add_argument("--tta", action="store_true", help="average logits over hflip")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-dir", default=None, help="default: <ckpt dir>/eval_tta or /eval")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt["meta"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = DINOv3MultiTask(meta["backbone"], gradient_checkpointing=False,
                            local_files_only=True)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    splits = json.loads((PROJECT_DIR / "data" / "splits.json").read_text(encoding="utf-8"))
    loader = DataLoader(EmoArtDataset(splits["test"], train=False, image_size=meta["image_size"]),
                        batch_size=args.batch_size, shuffle=False, num_workers=8,
                        pin_memory=True)
    out_dir = Path(args.out_dir) if args.out_dir else ckpt_path.parent / ("eval_tta" if args.tta else "eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    probs, y_true = predict(model, loader, device, args.tta)

    report = {"n_test": int(sum(len(y_true[t]) for t in TASKS) / len(TASKS)),
              "tta": args.tta, "checkpoint": str(ckpt_path), "tasks": {}}
    print(f"test split: {report['n_test']} images | tta={args.tta}")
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
        cls_report = classification_report(y_true[t], y_pred, target_names=classes,
                                           labels=range(len(classes)), output_dict=True,
                                           zero_division=0)
        lines = ["class,precision,recall,f1,support"]
        for c in classes:
            r = cls_report[c]
            lines.append(f"{c},{r['precision']:.4f},{r['recall']:.4f},{r['f1-score']:.4f},{int(r['support'])}")
        (out_dir / f"per_class_{t}.csv").write_text("\n".join(lines), encoding="utf-8")
        np.savetxt(out_dir / f"confusion_{t}.csv", cm, fmt="%d", delimiter=",",
                   header=",".join(classes), comments="")
        plot_cm(cm, classes, f"{t} (acc={metrics['accuracy']:.3f})", out_dir / f"confusion_{t}.png")

    (out_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out_dir / 'metrics.json'} and confusion matrices to {out_dir}")


if __name__ == "__main__":
    main()
