"""Build a stratified manifest for EmoArt-5k (SigLIP project).

Parses annotation.json, resolves image paths (the archive extracts images to
Images/Images/<Style>/... while the annotations reference Images/<Style>/...,
so both layouts are probed), builds the stratified 80/10/10 split by
dominant_emotion (rare classes guaranteed in train; val/test where counts
permit) and writes:

  data/manifest.csv    - split, image_path, arousal, valence, emotion
  data/hierarchy.json  - train-set P(arousal|emotion) and P(valence|emotion)
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from config import (ANNOTATION_JSON, AROUSAL_CLASSES, DATA_DIR, DATASET_DIR,
                    EMOTION_CLASSES, SPLIT_SEED, TRAIN_FRAC, VALENCE_CLASSES,
                    VAL_FRAC)

TRAIN, VAL, TEST = "train", "val", "test"


_INDEX: tuple[dict, dict] | None = None


def _sanitize(s: str) -> str:
    """The on-disk archive replaced every non-ASCII character with '_'.
    Long filenames were also truncated (per-directory length limits)."""
    return "".join(c if ord(c) < 128 else "_" for c in s)


def _file_index() -> tuple[dict[tuple[str, str], Path], dict[tuple[str, str], Path]]:
    """Build (name index, id index): (style, sanitised filename) / (style, 7-digit id)."""
    global _INDEX
    if _INDEX is None:
        name_idx: dict[tuple[str, str], Path] = {}
        id_idx: dict[tuple[str, str], Path] = {}
        for base in (DATASET_DIR / "Images", DATASET_DIR / "Images" / "Images"):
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


def resolve_image(rel: str) -> Path | None:
    """Normalise a Windows-style relative path and probe both on-disk layouts,
    with index fallbacks for sanitised non-ASCII names and truncated names."""
    p = rel.replace("\\", "/").lstrip("/")
    inner = p[len("Images/"):] if p.startswith("Images/") else p
    for cand in (DATASET_DIR / "Images" / inner,
                 DATASET_DIR / "Images" / "Images" / inner,
                 DATASET_DIR / p):
        if cand.is_file():
            return cand
    parts = inner.split("/", 1)
    if len(parts) != 2:
        return None
    style, fname = parts
    s_style = _sanitize(style)
    name_idx, id_idx = _file_index()
    hit = name_idx.get((s_style, _sanitize(fname)))
    if hit is not None:
        return hit
    m = re.match(r"(\d+)_", fname)          # truncated names keep the numeric id
    if m:
        return id_idx.get((s_style, m.group(1)))
    return None


def allocate(count: int) -> tuple[int, int, int]:
    """(train, val, test) sizes for one class of `count` samples."""
    if count == 1:
        return 1, 0, 0
    if count == 2:                 # e.g. Glad=2 -> both stay in train
        return 2, 0, 0
    if count < 10:
        return count - 2, 1, 1
    tr = round(count * TRAIN_FRAC)
    va = max(1, min(round(count * VAL_FRAC), count - tr - 1))
    return tr, va, count - tr - va


def stratified_split(rows: list[dict], seed: int = SPLIT_SEED) -> list[str]:
    rng = random.Random(seed)
    by_class: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_class[r["emotion"]].append(i)
    splits = [TRAIN] * len(rows)
    for idxs in by_class.values():
        idxs = idxs[:]
        rng.shuffle(idxs)
        tr, va, te = allocate(len(idxs))
        for i in idxs[:tr]:
            splits[i] = TRAIN
        for i in idxs[tr:tr + va]:
            splits[i] = VAL
        for i in idxs[tr + va:tr + va + te]:
            splits[i] = TEST
    return splits


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ANNOTATION_JSON.is_file():
        raise SystemExit(
            f"annotation.json not found at {ANNOTATION_JSON}\n"
            "Place the EmoArt-5k dataset at the repo root or set EMOART_DATA_ROOT "
            "(see data/README.md).")
    raw = json.loads(ANNOTATION_JSON.read_text(encoding="utf-8"))

    rows, skipped = [], []
    for rec in raw:
        third = rec.get("description", {}).get("third_section", {})
        a = third.get("emotional_arousal_level")
        v = third.get("emotional_valence")
        e = third.get("dominant_emotion")
        if a not in AROUSAL_CLASSES or v not in VALENCE_CLASSES or e not in EMOTION_CLASSES:
            skipped.append((rec.get("image_path"), "bad-labels"))
            continue
        path = resolve_image(rec["image_path"])
        if path is None:
            skipped.append((rec.get("image_path"), "missing-file"))
            continue
        rows.append({"image_path": str(path), "arousal": a, "valence": v, "emotion": e})

    for r, s in zip(rows, stratified_split(rows)):
        r["split"] = s

    with open(DATA_DIR / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "image_path", "arousal", "valence", "emotion"])
        w.writeheader()
        w.writerows(rows)

    # Hierarchy tables from the TRAIN split only (no val/test leakage).
    def cond_table(target: str, classes: list[str]) -> dict[str, list[float]]:
        joint = Counter((r["emotion"], r[target]) for r in rows if r["split"] == TRAIN)
        marg = Counter(r["emotion"] for r in rows if r["split"] == TRAIN)
        return {e: [joint[(e, c)] / max(marg[e], 1) for c in classes] for e in EMOTION_CLASSES}

    hierarchy = {
        "arousal_classes": AROUSAL_CLASSES,
        "valence_classes": VALENCE_CLASSES,
        "p_arousal_given_emotion": cond_table("arousal", AROUSAL_CLASSES),
        "p_valence_given_emotion": cond_table("valence", VALENCE_CLASSES),
    }
    (DATA_DIR / "hierarchy.json").write_text(
        json.dumps(hierarchy, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"records: {len(rows)} usable, {len(skipped)} skipped")
    for item in skipped[:5]:
        print("  skipped:", item)
    for split in (TRAIN, VAL, TEST):
        sub = [r for r in rows if r["split"] == split]
        dist = dict(sorted(Counter(r["emotion"] for r in sub).items(), key=lambda kv: -kv[1]))
        print(f"{split}: {len(sub)} | emotion {dist}")
    print(f"wrote {DATA_DIR / 'manifest.csv'} and {DATA_DIR / 'hierarchy.json'}")


if __name__ == "__main__":
    main()
