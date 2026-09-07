"""Parse annotation.json and write data/splits.json (stratified 80/10/10).

The annotations store Windows-style paths like Images\\<Style>\\<file>.jpg; the
archive may extract images one level deeper (Images/Images/<Style>/...), with
non-ASCII filename characters replaced by '_' and long filenames truncated.
Resolution order: exact path -> ASCII-sanitised name index -> (style, id) index.
Rare emotion classes are guaranteed in train (Glad=2 -> both samples in train);
val/test coverage where counts permit.

Usage:
  python src/prepare_data.py                      # dataset at the repo root
  EMOART_DATA_ROOT=/path/to/dataset python src/prepare_data.py
  python src/prepare_data.py --data-root /path/to/dataset
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

AROUSAL_CLASSES = ["Low", "High"]
VALENCE_CLASSES = ["Negative", "Positive"]
EMOTION_CLASSES = ["Alarmed", "Annoyed", "Aroused", "Bored", "Calm", "Contentment",
                   "Excited", "Frustrated", "Glad", "Happy", "Sad", "Tired"]

TRAIN_FRAC, VAL_FRAC = 0.8, 0.1
SEED = 42

_INDEX: tuple[dict, dict] | None = None


def _sanitize(s: str) -> str:
    """The on-disk archive replaced every non-ASCII character with '_'.
    Long filenames were also truncated (per-directory length limits)."""
    return "".join(c if ord(c) < 128 else "_" for c in s)


def _file_index(root: Path) -> tuple[dict[tuple[str, str], Path], dict[tuple[str, str], Path]]:
    """Build (name index, id index): (style, sanitised filename) / (style, 7-digit id)."""
    global _INDEX
    if _INDEX is None:
        name_idx: dict[tuple[str, str], Path] = {}
        id_idx: dict[tuple[str, str], Path] = {}
        for base in (root / "Images", root / "Images" / "Images"):
            if not base.is_dir():
                continue
            for style_dir in base.iterdir():
                if not style_dir.is_dir():
                    continue
                s_style = _sanitize(style_dir.name)
                for f in style_dir.iterdir():
                    if not f.is_file():
                        continue
                    name_idx.setdefault((s_style, _sanitize(f.name)), f)
                    m = re.match(r"(\d+)_", f.name)
                    if m:
                        id_idx.setdefault((s_style, m.group(1)), f)
        _INDEX = (name_idx, id_idx)
    return _INDEX


def resolve_image(root: Path, rel: str) -> Path | None:
    p = rel.replace("\\", "/").lstrip("/")
    inner = p[len("Images/"):] if p.startswith("Images/") else p
    for cand in (root / "Images" / inner,
                 root / "Images" / "Images" / inner,
                 root / p):
        if cand.is_file():
            return cand
    parts = inner.split("/", 1)
    if len(parts) != 2:
        return None
    style, fname = parts
    s_style = _sanitize(style)
    name_idx, id_idx = _file_index(root)
    hit = name_idx.get((s_style, _sanitize(fname)))
    if hit is not None:
        return hit
    m = re.match(r"(\d+)_", fname)          # truncated names keep the numeric id
    if m:
        return id_idx.get((s_style, m.group(1)))
    return None


def allocate(count: int) -> tuple[int, int, int]:
    if count == 1:
        return 1, 0, 0
    if count == 2:                       # Glad=2 -> both in train
        return 2, 0, 0
    if count < 10:
        return count - 2, 1, 1
    tr = round(count * TRAIN_FRAC)
    va = max(1, min(round(count * VAL_FRAC), count - tr - 1))
    return tr, va, count - tr - va


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=os.environ.get("EMOART_DATA_ROOT", PROJECT_DIR.parent),
                    help="directory holding annotation.json + Images/ "
                         "(default: $EMOART_DATA_ROOT or the repo root)")
    args = ap.parse_args()
    dataset_dir = Path(args.data_root)
    if not (dataset_dir / "annotation.json").is_file():
        raise SystemExit(
            f"annotation.json not found under {dataset_dir}\n"
            "Place the EmoArt-5k dataset at the repo root, set EMOART_DATA_ROOT, "
            "or pass --data-root (see data/README.md).")

    raw = json.loads((dataset_dir / "annotation.json").read_text(encoding="utf-8"))
    rows, skipped = [], []
    for rec in raw:
        third = rec.get("description", {}).get("third_section", {})
        a = third.get("emotional_arousal_level")
        v = third.get("emotional_valence")
        e = third.get("dominant_emotion")
        if a not in AROUSAL_CLASSES or v not in VALENCE_CLASSES or e not in EMOTION_CLASSES:
            skipped.append((rec.get("image_path"), "bad-labels"))
            continue
        path = resolve_image(dataset_dir, rec["image_path"])
        if path is None:
            skipped.append((rec.get("image_path"), "missing-file"))
            continue
        rows.append({"image_path": str(path), "arousal": a, "valence": v, "emotion": e})

    rng = random.Random(SEED)
    by_class: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_class[r["emotion"]].append(i)
    splits = ["train"] * len(rows)
    for idxs in by_class.values():
        idxs = idxs[:]
        rng.shuffle(idxs)
        tr, va, te = allocate(len(idxs))
        for i in idxs[:tr]:
            splits[i] = "train"
        for i in idxs[tr:tr + va]:
            splits[i] = "val"
        for i in idxs[tr + va:tr + va + te]:
            splits[i] = "test"

    out = {"label_maps": {"arousal": AROUSAL_CLASSES, "valence": VALENCE_CLASSES,
                          "emotion": EMOTION_CLASSES}}
    for split in ("train", "val", "test"):
        out[split] = [r for r, s in zip(rows, splits) if s == split]

    out_dir = PROJECT_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"dataset root: {dataset_dir}")
    print(f"records: {len(rows)} usable, {len(skipped)} skipped")
    for item in skipped[:5]:
        print("  skipped:", item)
    for split in ("train", "val", "test"):
        sub = out[split]
        dist = dict(sorted(Counter(r["emotion"] for r in sub).items(), key=lambda kv: -kv[1]))
        print(f"{split}: {len(sub)} | emotion {dist}")
    print(f"wrote {out_dir / 'splits.json'}")


if __name__ == "__main__":
    sys.exit(main())
