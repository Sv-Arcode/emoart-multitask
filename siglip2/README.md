# SigLIP2 Multi-task Emotion Model (EmoArt-5k)

One shared `google/siglip2-giant-opt-patch16-384` vision encoder + 3 linear heads:
`emotional_arousal_level` (2), `emotional_valence` (2), `dominant_emotion` (12).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or use conda
pip install -r ../requirements.txt
```

For full fine-tuning of the 1.4B-parameter giant on 24 GB GPUs also install
`bitsandbytes` (paged 8-bit AdamW); on larger GPUs plain AdamW works
(`--optimizer adamw`).

## Run

```bash
cd siglip2

# 1) data: manifest.csv + hierarchy.json (stratified 80/10/10 by dominant_emotion)
python prepare_data.py            # dataset root: $EMOART_DATA_ROOT or repo root (see ../data/README.md)

# 2) quick pipeline check (tiny subset, siglip2-base, ~1 min, CPU-friendly)
python train.py --smoke

# 3) real training: linear probe (2 ep) -> full fine-tune (<=12 ep, early stop),
#    DDP, bf16, paged 8-bit AdamW, LLRD 0.9, EMA
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu --num_processes 2 \
    --mixed_precision bf16 train.py

# 4) test-split evaluation (+ optional TTA: hflip averaging)
python eval.py --ckpt outputs/best.pt
python eval.py --ckpt outputs/best.pt --tta

# 5) single image / folder inference
python infer.py --ckpt outputs/best.pt --image some.jpg
python infer.py --ckpt outputs/best.pt --folder Images/ --fuse-hierarchy
```

Outputs: `outputs/best.pt` (best-val checkpoint + metadata), `outputs/train_log.jsonl`,
`outputs/eval*/metrics.json`, `outputs/eval*/confusion_<task>.png|.csv`.

If the giant OOMs, fall back to the 4x smaller so400m:
`--backbone google/siglip2-so400m-patch16-384` (raises batch size to 12-16).

## Notes
- Backbone weights download from huggingface.co on first run (~6 GB for the giant).
- Class weighting is mild (`(1/freq)^0.5`), label smoothing 0.05 on the binary heads,
  optional emotion->arousal/valence consistency term (`--no-hierarchy` to disable),
  weighted sampler on emotion, EMA 0.999.
- In transformers >= 5, classic fixed-resolution SigLIP2 checkpoints map to the
  `siglip` architecture; the code loads via `AutoModel` + `.vision_model`, which
  works on both 4.x and 5.x.
