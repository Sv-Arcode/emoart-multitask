"""Two-stage training (linear probe -> full fine-tune) with accelerate/DDP.

Real run (2 GPUs on this machine):
  CUDA_VISIBLE_DEVICES=2,3 accelerate launch --multi_gpu --num_processes 2 \
      --mixed_precision bf16 train.py

Quick pipeline check (small subset, siglip2-base, CPU-friendly):
  python train.py --smoke
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

import config as cfg
from dataset import EmoArtDataset, LABEL_TO_IDX, load_manifest
from losses import MultiTaskLoss, dampened_weights
from model import SiglipMultiTask

TASKS = ["arousal", "valence", "emotion"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ckpt_meta(backbone: str) -> dict:
    return {"backbone": backbone, "image_size": cfg.IMAGE_SIZE,
            "classes": cfg.CLASSES, "norm_mean": cfg.NORM_MEAN, "norm_std": cfg.NORM_STD}


def make_optimizer(model: SiglipMultiTask, opt_name: str, lr_backbone: float,
                   lr_heads: float, llrd: float, weight_decay: float):
    """Layer-wise LR decay on the backbone; flat (higher) LR on the heads."""
    groups = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            lr = lr_backbone * (llrd ** model.backbone_depth(name))
        else:
            lr = lr_heads
        wd = 0.0 if p.ndim <= 1 or "bias" in name else weight_decay
        groups.append({"params": [p], "lr": lr, "weight_decay": wd})
    if opt_name == "paged_adamw_8bit":
        import bitsandbytes as bnb
        return bnb.optim.PagedAdamW8bit(groups)
    if opt_name == "adamw_torch_fused":
        return torch.optim.AdamW(groups, fused=True)
    return torch.optim.AdamW(groups)


def lr_lambda(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


class EMA:
    """Exponential moving average of floating params (bf16 shadow on GPU)."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone().to(torch.bfloat16)
                       for k, v in model.state_dict().items() if v.dtype.is_floating_point}
        self.backup: dict = {}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            s = self.shadow.get(k)
            if s is not None:
                s.mul_(self.decay).add_(v.detach().to(torch.bfloat16), alpha=1.0 - self.decay)

    @torch.no_grad()
    def load_into(self, model: torch.nn.Module) -> None:
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        model.load_state_dict(self.shadow, strict=False)

    @torch.no_grad()
    def restore(self, model: torch.nn.Module) -> None:
        model.load_state_dict(self.backup, strict=False)
        self.backup = {}


@torch.no_grad()
def validate(accelerator: Accelerator, model, loader: DataLoader) -> dict:
    model.eval()
    preds = {t: [] for t in TASKS}
    labels = {t: [] for t in TASKS}
    for batch in loader:
        with accelerator.autocast():
            out = model(batch["pixel_values"])
        for t in TASKS:
            preds[t].append(out[t].float().argmax(-1))
            labels[t].append(batch[t])
    metrics = {}
    for t in TASKS:
        dev = accelerator.device
        p = accelerator.gather(accelerator.pad_across_processes(
            torch.cat(preds[t]).to(dev), dim=0, pad_index=-100)).cpu().numpy()
        y = accelerator.gather(accelerator.pad_across_processes(
            torch.cat(labels[t]).to(dev), dim=0, pad_index=-100)).cpu().numpy()
        keep = y >= 0
        metrics[t] = {"accuracy": float(accuracy_score(y[keep], p[keep])),
                      "macro_f1": float(f1_score(y[keep], p[keep], average="macro"))}
    metrics["score"] = float(np.mean([(metrics[t]["accuracy"] + metrics[t]["macro_f1"]) / 2
                                      for t in TASKS]))
    model.train()
    return metrics


def run_phase(accelerator: Accelerator, args, backbone: str, train_rows, val_rows,
              counts: dict, sample_w: list[float], epochs: int, freeze: bool,
              init_state: dict | None, ema_decay: float, log_file: Path | None,
              best_path: Path | None, patience: int, tag: str) -> tuple[dict, dict]:
    """One training stage; returns ((best) model state on CPU, best val metrics).

    The best state is tracked on EVERY rank (identical weights) so the caller can
    chain phases; only the main process writes to disk.
    """
    model = SiglipMultiTask(backbone, freeze_backbone=freeze)
    if init_state is not None:
        model.load_state_dict(init_state)
    loss_fn = MultiTaskLoss(
        counts,
        hierarchy_weight=0.0 if (freeze or args.no_hierarchy) else cfg.HIERARCHY_WEIGHT,
    ).to(accelerator.device)

    train_ds = EmoArtDataset(train_rows, train=True)
    val_ds = EmoArtDataset(val_rows, train=False)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        sampler=WeightedRandomSampler(sample_w, num_samples=len(train_ds), replacement=True),
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True,
                            persistent_workers=args.num_workers > 0)

    opt = make_optimizer(model, args.optimizer, args.lr_backbone, args.lr_heads, cfg.LLRD, cfg.WEIGHT_DECAY)
    steps_per_epoch = max(1, len(train_loader) // args.accum)
    total_steps = steps_per_epoch * epochs
    warmup = max(1, int(total_steps * cfg.WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, total_steps, warmup))

    model, opt, train_loader, val_loader = accelerator.prepare(model, opt, train_loader, val_loader)
    ema = EMA(accelerator.unwrap_model(model), ema_decay) if ema_decay > 0 else None

    def snapshot() -> dict:
        return {k: v.detach().cpu().clone()
                for k, v in accelerator.unwrap_model(model).state_dict().items()}

    best = {"score": -1.0, "epoch": -1, "metrics": None, "state": None}
    bad = 0
    for epoch in range(epochs):
        model.train()
        t0, running = time.time(), {}
        for step, batch in enumerate(train_loader):
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    out = model(batch["pixel_values"])
                total, parts = loss_fn(out, {t: batch[t] for t in TASKS})
                accelerator.backward(total)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                if accelerator.sync_gradients and ema is not None:
                    ema.update(accelerator.unwrap_model(model))
            for k, v in parts.items():
                running[k] = running.get(k, 0.0) + float(v)
            if step % 50 == 0 and accelerator.is_main_process:
                msg = " ".join(f"{k}={v / (step + 1):.4f}" for k, v in running.items())
                print(f"  epoch {epoch} step {step}/{len(train_loader)} {msg}", flush=True)

        m = validate(accelerator, model, val_loader)
        if m["score"] > best["score"]:
            best = {"score": m["score"], "epoch": epoch, "metrics": m, "state": snapshot()}
            if accelerator.is_main_process and best_path is not None:
                torch.save({"model": best["state"], "meta": ckpt_meta(backbone)}, best_path)
                print(f"  saved best -> {best_path}", flush=True)
        else:
            bad += 1
        if accelerator.is_main_process:
            line = f"[{tag}] epoch {epoch}/{epochs - 1} ({time.time() - t0:.0f}s) " + " ".join(
                f"{t}: acc={m[t]['accuracy']:.4f} f1={m[t]['macro_f1']:.4f}" for t in TASKS
            ) + f" | score={m['score']:.4f} | best={best['score']:.4f}"
            print(line, flush=True)
            if log_file is not None:
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"phase": tag, "epoch": epoch, **m}) + "\n")
        if patience and bad >= patience:
            if accelerator.is_main_process:
                print(f"  early stopping at epoch {epoch} (no improvement for {patience})", flush=True)
            break

    # Final EMA evaluation (all ranks validate together; main saves if better).
    if ema is not None:
        module = accelerator.unwrap_model(model)
        ema.load_into(module)
        m_ema = validate(accelerator, model, val_loader)
        if accelerator.is_main_process:
            print(f"[{tag}] EMA val score={m_ema['score']:.4f} vs raw best {best['score']:.4f}", flush=True)
            if log_file is not None:
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"phase": f"{tag}_ema", "metrics": m_ema}) + "\n")
            if m_ema["score"] > best["score"] and best_path is not None:
                state = {k: v.detach().cpu().float().clone() for k, v in module.state_dict().items()}
                torch.save({"model": state, "meta": {**ckpt_meta(backbone), "ema": True}}, best_path)
                print(f"  EMA is better -> saved -> {best_path}", flush=True)
        if m_ema["score"] > best["score"]:
            best = {"score": m_ema["score"], "epoch": -1, "metrics": m_ema, "state": snapshot()}
        ema.restore(module)

    # Rank 0 may still be writing best.pt/probe.pt - barrier before other ranks
    # proceed (e.g. to torch.load the checkpoint for the next phase).
    accelerator.wait_for_everyone()
    state = best["state"] if best["state"] is not None else snapshot()
    return state, best["metrics"] or {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="tiny subset + siglip2-base, CPU-friendly")
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--output-dir", default=str(cfg.OUTPUT_DIR))
    ap.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    ap.add_argument("--probe-epochs", type=int, default=cfg.PROBE_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    ap.add_argument("--accum", type=int, default=cfg.GRAD_ACCUM)
    ap.add_argument("--lr-backbone", type=float, default=cfg.LR_BACKBONE)
    ap.add_argument("--lr-heads", type=float, default=cfg.LR_HEADS)
    ap.add_argument("--optimizer", default=cfg.OPTIMIZER,
                    choices=["paged_adamw_8bit", "adamw", "adamw_torch_fused"])
    ap.add_argument("--no-hierarchy", action="store_true", help="disable the consistency term")
    ap.add_argument("--ema-decay", type=float, default=cfg.EMA_DECAY)
    ap.add_argument("--patience", type=int, default=cfg.PATIENCE)
    ap.add_argument("--num-workers", type=int, default=cfg.NUM_WORKERS)
    args = ap.parse_args()

    backbone = args.backbone or (cfg.SMOKE_BACKBONE if args.smoke else cfg.BACKBONE)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_file = out / "train_log.jsonl"

    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=args.accum)
    set_seed(cfg.SEED)
    if accelerator.is_main_process:
        print(f"backbone={backbone} | gpus={accelerator.num_processes} | smoke={args.smoke}", flush=True)

    rows = load_manifest(cfg.DATA_DIR / "manifest.csv")
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    if args.smoke:
        rng = random.Random(0)
        train_rows = rng.sample(train_rows, min(96, len(train_rows)))
        val_rows = rng.sample(val_rows, min(32, len(val_rows)))
        args.num_workers = 0
        args.batch_size = min(args.batch_size, 4)
        args.accum = 1
        args.probe_epochs = min(args.probe_epochs, 1)
        args.epochs = min(args.epochs, 2)
        args.ema_decay = 0.0
        args.optimizer = "adamw"    # paged 8-bit requires CUDA; keep smoke CPU-friendly

    counts = {t: [sum(1 for r in train_rows if r[t] == c) for c in cls]
              for t, cls in cfg.CLASSES.items()}
    sampler_w = dampened_weights(counts["emotion"], cfg.SAMPLER_DAMP)
    sample_w = [float(sampler_w[LABEL_TO_IDX["emotion"][r["emotion"]]]) for r in train_rows]
    if accelerator.is_main_process:
        print(f"train={len(train_rows)} val={len(val_rows)} | emotion counts={counts['emotion']}", flush=True)

    probe_path = out / "probe.pt"
    init_state = None
    if args.probe_epochs > 0:
        if accelerator.is_main_process:
            print(f"[probe] {args.probe_epochs} epoch(s), frozen backbone", flush=True)
        init_state, _ = run_phase(accelerator, args, backbone, train_rows, val_rows, counts,
                                  sample_w, args.probe_epochs, freeze=True, init_state=None,
                                  ema_decay=0.0, log_file=log_file, best_path=probe_path,
                                  patience=0, tag="probe")
        del init_state
        torch.cuda.empty_cache()

    model_init = None
    if args.probe_epochs > 0:
        model_init = torch.load(probe_path, map_location="cpu")["model"]
    if accelerator.is_main_process:
        print(f"[full] {args.epochs} epoch(s), unfrozen backbone, optimizer={args.optimizer}", flush=True)
    _, val_metrics = run_phase(accelerator, args, backbone, train_rows, val_rows, counts,
                               sample_w, args.epochs, freeze=False, init_state=model_init,
                               ema_decay=args.ema_decay, log_file=log_file,
                               best_path=out / "best.pt", patience=args.patience, tag="full")
    if accelerator.is_main_process:
        print(f"done. best val metrics: {json.dumps(val_metrics, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
