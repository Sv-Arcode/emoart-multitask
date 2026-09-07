# DINOv3 Multi-Task Emotion Classifier (EmoArt-5k)

One shared DINOv3 ViT-L/16 backbone + 3 heads: `emotional_arousal_level` (2),
`emotional_valence` (2), `dominant_emotion` (12).
Feature: concat[CLS, mean(patch tokens)] (2048-d), skipping register tokens.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or use conda
pip install -r ../requirements.txt
```

Backbone weights (~1.2 GB) download from huggingface.co on first run. The default
checkpoint id in `configs/dinov3_multitask.yaml` is a public mirror of the gated
`facebook/dinov3-vitl16-pretrain-lvd1689m`; swap in the official id if you have
accepted its license.

## Run

```bash
cd dinov3

# 1) data: data/splits.json (stratified 80/10/10 by dominant_emotion, seed 42)
python src/prepare_data.py        # dataset root: $EMOART_DATA_ROOT / --data-root / repo root

# 2) quick pipeline check (tiny subset, 1 GPU, ~2 min)
python src/train.py --smoke

# 3) real training: probe (1 ep) -> full fine-tune (<=20 ep, early stop),
#    DDP, bf16, LLRD 0.7, effective-number focal loss on emotion,
#    sqrt-freq weighted sampler, EMA
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 src/train.py \
    --config configs/dinov3_multitask.yaml

# 4) test-split evaluation (+ optional hflip TTA)
python src/evaluate.py --ckpt outputs/best.pt
python src/evaluate.py --ckpt outputs/best.pt --tta
```

Outputs: `outputs/best.pt`, `outputs/train_log.jsonl`, `outputs/eval*/metrics.json`,
`outputs/eval*/confusion_<task>.png|.csv`, `outputs/eval*/per_class_<task>.csv`.

Optional stage C (384-res continuation, 3 epochs) is off by default — enable via
`finetune_384.enabled: true` in `configs/dinov3_multitask.yaml`.

## Notes
- Batch 32/GPU @224 fits 24 GB GPUs with bf16 + gradient checkpointing.
- DDP uses `find_unused_parameters=True` because the HF DINOv3 embeddings keep a
  `mask_token` that never receives a gradient in a plain forward.
