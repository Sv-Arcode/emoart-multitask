"""Central configuration for the SigLIP2 multi-task emotion model (EmoArt-5k)."""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent          # <repo>/siglip2
# Dataset root holding annotation.json + Images/. Defaults to the repo root
# (see data/README.md); override with the EMOART_DATA_ROOT env variable.
DATASET_DIR = Path(os.environ.get("EMOART_DATA_ROOT", str(PROJECT_DIR.parent)))
ANNOTATION_JSON = DATASET_DIR / "annotation.json"
DATA_DIR = PROJECT_DIR / "data"                         # manifest.csv, hierarchy.json
OUTPUT_DIR = PROJECT_DIR / "outputs"

# ---------------------------------------------------------------------------
# Labels (fixed order -> indices)
# ---------------------------------------------------------------------------
AROUSAL_CLASSES = ["Low", "High"]
VALENCE_CLASSES = ["Negative", "Positive"]
EMOTION_CLASSES = [
    "Alarmed", "Annoyed", "Aroused", "Bored", "Calm", "Contentment",
    "Excited", "Frustrated", "Glad", "Happy", "Sad", "Tired",
]
CLASSES = {"arousal": AROUSAL_CLASSES, "valence": VALENCE_CLASSES, "emotion": EMOTION_CLASSES}
NUM_CLASSES = {k: len(v) for k, v in CLASSES.items()}

# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------
BACKBONE = "google/siglip2-giant-opt-patch16-384"       # fixed: largest SigLIP2 vision encoder
SMOKE_BACKBONE = "google/siglip2-base-patch16-384"      # --smoke mode / CPU checks
IMAGE_SIZE = 384
NORM_MEAN = [0.5, 0.5, 0.5]                             # SigLIP2 stats
NORM_STD = [0.5, 0.5, 0.5]

# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
SPLIT_SEED = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.8, 0.1, 0.1

# ---------------------------------------------------------------------------
# Training hyper-parameters
# ---------------------------------------------------------------------------
SEED = 42
PROBE_EPOCHS = 2            # stage 1: frozen backbone (linear probe)
EPOCHS = 12                 # stage 2: full fine-tune
BATCH_SIZE = 8              # per GPU @384 (giant, 8-bit optimizer)
GRAD_ACCUM = 2              # effective batch = 8 x 2 GPUs x 2 = 32
NUM_WORKERS = 8

LR_BACKBONE = 1.2e-5        # top-layer LR; lower layers scaled down by LLRD
LR_HEADS = 1e-3
LLRD = 0.9
WEIGHT_DECAY = 0.05
WARMUP_RATIO = 0.05
GRAD_CLIP = 1.0

# Full fine-tune of the 1.4B giant does not fit 24 GB with vanilla AdamW
# (fp32 weights+grads+optimizer states alone ~22 GB) -> paged 8-bit AdamW.
OPTIMIZER = "paged_adamw_8bit"

LABEL_SMOOTHING_BINARY = 0.05
CLASS_WEIGHT_DAMP = 0.5     # mild class weights: (1/freq)**0.5, mean-normalised
SAMPLER_DAMP = 0.5          # mild weighted sampler driven by emotion frequency
HIERARCHY_WEIGHT = 0.1      # emotion -> (arousal, valence) consistency term
EMA_DECAY = 0.999
PATIENCE = 4                # early stopping on the validation score
