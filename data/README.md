# EmoArt-5k dataset

This repository does **not** redistribute the dataset. Put your own copy of
EmoArt-5k at the repository root, or anywhere and point the scripts at it via:

```bash
export EMOART_DATA_ROOT=/path/to/emoart-5k     # env variable
# or: python prepare_data.py --data-root /path/to/emoart-5k   (dinov3 track)
```

## Expected layout

```
$EMOART_DATA_ROOT/
├── annotation.json                  # 5,532 records; labels in
│                                    # description.third_section:
│                                    #   emotional_arousal_level  (Low/High)
│                                    #   emotional_valence        (Negative/Positive)
│                                    #   dominant_emotion         (12 classes)
└── Images/Images/<Style>/*.jpg      # Images/<Style>/ also works
```

## Path quirks handled automatically

The public archives of this dataset are distributed with Windows-style paths and
can be extracted with mangled names. `prepare_data.py` resolves every record by
trying, in order:

1. exact path (Windows `\` separators normalised, both `Images/` and
   `Images/Images/` prefixes probed);
2. ASCII-sanitised name match — the archive replaces every non-ASCII character
   with `_` (`Weiß` → `Wei_`, `Naïve` → `Na_ve`);
3. `(style, numeric id)` match — long filenames are truncated in the archive,
   but the leading 7-digit id is stable and unique per style.

With all three fallbacks, all 5,532 records resolve (0 skipped).

## Derived artifacts (gitignored, regenerate locally)

| File | Produced by | Contents |
|---|---|---|
| `siglip2/data/manifest.csv` | `siglip2/prepare_data.py` | split + resolved image path + labels |
| `siglip2/data/hierarchy.json` | `siglip2/prepare_data.py` | train-set P(arousal\|emotion), P(valence\|emotion) |
| `dinov3/data/splits.json` | `dinov3/src/prepare_data.py` | train/val/test rows |

The split is stratified 80/10/10 by `dominant_emotion` with seed 42 and is
deterministic: classes with <10 samples keep 1 val + 1 test (if possible);
a class with 2 samples stays entirely in train (e.g. `Glad`).

## Label distribution (full dataset)

- arousal: Low 3,827 / High 1,705
- valence: Positive 4,880 / Negative 652
- emotion: Calm 2,872, Excited 1,240, Contentment 692, Sad 216, Alarmed 207,
  Frustrated 157, Happy 50, Annoyed 28, Bored 25, Aroused 24, Tired 19, Glad 2
