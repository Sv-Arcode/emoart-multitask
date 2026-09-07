"""DDP training for the DINOv3 multi-task emotion classifier.

Real run (2 GPUs on this machine):
  CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 src/train.py \
      --config configs/dinov3_multitask.yaml

Quick pipeline check (single process, tiny subset):
  python src/train.py --smoke

Phases: A) linear probe with frozen backbone (sanity, default 1 epoch)
        B) full fine-tune with LLRD + EMA + class-balanced sampling/focal loss
        C) optional 384-res continuation (config finetune_384.enabled)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler

from dataset import CLASSES, EmoArtDataset, load_splits
from losses import MultiTaskLoss, dampened_weights
from model import DINOv3MultiTask

PROJECT_DIR = Path(__file__).resolve().parent.parent
TASKS = ["arousal", "valence", "emotion"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_lambda(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


class DistWeightedSampler(Sampler[int]):
    """Weighted sampling with replacement; rank r takes the r::world slice of the
    per-epoch weighted sequence (deterministic per epoch via set_epoch)."""

    def __init__(self, weights, num_total: int, world: int, rank: int, seed: int):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_total = num_total
        self.world, self.rank, self.seed = world, rank, seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return (self.num_total + self.world - 1) // self.world

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        idx = torch.multinomial(self.weights, self.num_total, replacement=True,
                                generator=g).tolist()
        return iter(idx[self.rank::self.world])


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            s = self.shadow.get(k)
            if s is not None:
                s.mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def load_into(self, model: torch.nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=False)


def make_optimizer(model: DINOv3MultiTask, loss_fn: MultiTaskLoss, tcfg: dict):
    groups = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            lr = tcfg["lr_backbone"] * (tcfg["llrd"] ** model.backbone_depth(name))
        else:
            lr = tcfg["lr_heads"]
        wd = 0.0 if p.ndim <= 1 or "bias" in name else tcfg["weight_decay"]
        groups.append({"params": [p], "lr": lr, "weight_decay": wd})
    for p in loss_fn.parameters():          # Kendall uncertainty log-vars, if any
        groups.append({"params": [p], "lr": tcfg["lr_heads"], "weight_decay": 0.0})
    return torch.optim.AdamW(groups, fused=True)


def ckpt_meta(cfg: dict, image_size: int) -> dict:
    return {"backbone": cfg["backbone"], "image_size": image_size, "classes": CLASSES,
            "norm_mean": [0.485, 0.456, 0.406], "norm_std": [0.229, 0.224, 0.225]}


@torch.no_grad()
def validate(model: DINOv3MultiTask, loader: DataLoader, device: str, amp_dtype) -> dict:
    model.eval()
    preds = {t: [] for t in TASKS}
    labels = {t: [] for t in TASKS}
    for batch in loader:
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(batch["pixel_values"].to(device, non_blocking=True))
        for t in TASKS:
            preds[t].append(out[t].float().argmax(-1).cpu())
            labels[t].append(batch[t])
    metrics = {}
    for t in TASKS:
        p = torch.cat(preds[t]).numpy()
        y = torch.cat(labels[t]).numpy()
        metrics[t] = {"accuracy": float(accuracy_score(y, p)),
                      "macro_f1": float(f1_score(y, p, average="macro"))}
    metrics["score"] = float(np.mean([metrics["arousal"]["accuracy"],
                                      metrics["valence"]["accuracy"],
                                      metrics["emotion"]["macro_f1"]]))
    model.train()
    return metrics


def run_phase(cfg: dict, tcfg: dict, image_size: int, epochs: int, freeze: bool,
              init_state_path: Path | None, best_path: Path | None, patience: int,
              ema_decay: float, tag: str, log_file: Path | None, dist_env: dict,
              lr_overrides: dict | None = None, device: str = "cuda:0",
              train_rows=None, val_rows=None, counts=None, sample_w=None,
              is_main: bool = True) -> None:
    tcfg = {**tcfg, **(lr_overrides or {})}
    model = DINOv3MultiTask(cfg["backbone"], dropout=cfg["model"]["dropout"],
                            emotion_hidden=cfg["model"]["emotion_hidden"],
                            gradient_checkpointing=cfg["model"]["gradient_checkpointing"],
                            local_files_only=cfg.get("local_files_only", False))
    if init_state_path is not None:
        model.load_state_dict(torch.load(init_state_path, map_location="cpu")["model"])
    if freeze:
        model.freeze_backbone()
    model.to(device)

    loss_fn = MultiTaskLoss(counts, task_weights=tcfg["task_weights"],
                            label_smoothing=tcfg["label_smoothing"],
                            focal_gamma=tcfg["focal_gamma"], focal_beta=tcfg["focal_beta"],
                            uncertainty=tcfg["uncertainty_weighting"]).to(device)
    opt = make_optimizer(model, loss_fn, tcfg)

    world = dist_env["world"]
    if world > 1:
        sampler: Sampler = DistWeightedSampler(sample_w, len(train_rows), world,
                                               dist_env["rank"], tcfg["seed"])
        shuffle = False
    else:
        sampler = WeightedRandomSampler(sample_w, num_samples=len(train_rows), replacement=True)
        shuffle = False
    train_loader = DataLoader(EmoArtDataset(train_rows, train=True, image_size=image_size),
                              batch_size=tcfg["batch_size"], sampler=sampler,
                              num_workers=tcfg["num_workers"], pin_memory=True, drop_last=True,
                              persistent_workers=tcfg["num_workers"] > 0)
    val_loader = DataLoader(EmoArtDataset(val_rows, train=False, image_size=image_size),
                            batch_size=tcfg["batch_size"] * 2, shuffle=False,
                            num_workers=tcfg["num_workers"], pin_memory=True,
                            persistent_workers=tcfg["num_workers"] > 0)

    # find_unused_parameters: the HF DINOv3 embeddings keep a mask_token that is
    # never used in a plain forward -> DDP would error on the 2nd iteration.
    net = DDP(model, device_ids=[dist_env["local_rank"]], gradient_as_bucket_view=True,
              find_unused_parameters=True) \
        if world > 1 else model
    total_steps = max(1, len(train_loader)) * epochs
    warmup = max(1, int(total_steps * tcfg["warmup_ratio"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, total_steps, warmup))

    ema = EMA(model, ema_decay) if (ema_decay > 0 and is_main) else None
    amp_dtype = torch.bfloat16 if tcfg.get("amp", "bf16") == "bf16" else None

    best = {"score": -1.0, "epoch": -1}
    bad = 0
    for epoch in range(epochs):
        if isinstance(sampler, DistWeightedSampler):
            sampler.set_epoch(epoch)
        net.train()
        t0, running = time.time(), {}
        for step, batch in enumerate(train_loader):
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                out = net(batch["pixel_values"].to(device, non_blocking=True))
            total, parts = loss_fn(out, {t: batch[t].to(device, non_blocking=True) for t in TASKS})
            total.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], tcfg["grad_clip"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if ema is not None and ema_decay > 0:
                ema.update(model)
            for k, v in parts.items():
                running[k] = running.get(k, 0.0) + float(v)
            if step % 30 == 0 and is_main:
                msg = " ".join(f"{k}={v / (step + 1):.4f}" for k, v in running.items())
                print(f"  epoch {epoch} step {step}/{len(train_loader)} {msg}", flush=True)

        if is_main:
            m = validate(model, val_loader, device, amp_dtype)
            if m["score"] > best["score"]:
                best = {"score": m["score"], "epoch": epoch}
                if best_path is not None:
                    torch.save({"model": {k: v.detach().cpu().clone()
                                          for k, v in model.state_dict().items()},
                                "meta": ckpt_meta(cfg, image_size)}, best_path)
                    print(f"  saved best -> {best_path}", flush=True)
            else:
                bad += 1
            print(f"[{tag}] epoch {epoch}/{epochs - 1} ({time.time() - t0:.0f}s) " + " ".join(
                f"{t}: acc={m[t]['accuracy']:.4f} f1={m[t]['macro_f1']:.4f}" for t in TASKS)
                + f" | score={m['score']:.4f} | best={best['score']:.4f}", flush=True)
            if log_file is not None:
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"phase": tag, "epoch": epoch, **m}) + "\n")
        if world > 1:
            dist.barrier()
        if is_main and patience and bad >= patience:
            print(f"  early stopping at epoch {epoch} (no improvement for {patience})", flush=True)
        stop = torch.tensor([int(is_main and patience and bad >= patience)],
                            device=device if torch.cuda.is_available() else "cpu")
        if world > 1:
            dist.broadcast(stop, src=0)
        if int(stop.item()):
            break

    # Final EMA evaluation on the main process; keep EMA weights if they val better.
    if ema is not None and best_path is not None:
        ema.load_into(model)
        m_ema = validate(model, val_loader, device, amp_dtype)
        if m_ema["score"] > best["score"]:
            torch.save({"model": {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()},
                        "meta": {**ckpt_meta(cfg, image_size), "ema": True}}, best_path)
            print(f"[{tag}] EMA val score={m_ema['score']:.4f} > raw {best['score']:.4f} "
                  f"-> saved EMA weights", flush=True)
            if log_file is not None:
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"phase": f"{tag}_ema", "metrics": m_ema}) + "\n")
        else:
            print(f"[{tag}] EMA val score={m_ema['score']:.4f} <= raw {best['score']:.4f} "
                  f"-> keeping raw best", flush=True)
    if world > 1:
        dist.barrier()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(PROJECT_DIR / "configs" / "dinov3_multitask.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tcfg = cfg["train"]

    dist_env = {"world": 1, "rank": 0, "local_rank": 0}
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        dist_env = {"world": int(os.environ["WORLD_SIZE"]),
                    "rank": int(os.environ["RANK"]),
                    "local_rank": int(os.environ["LOCAL_RANK"])}
        torch.cuda.set_device(dist_env["local_rank"])
        dist.init_process_group("nccl")
    device = f"cuda:{dist_env['local_rank']}" if torch.cuda.is_available() else "cpu"
    is_main = dist_env["rank"] == 0

    set_seed(tcfg["seed"])
    out = Path(args.out_dir) if args.out_dir else PROJECT_DIR / cfg["output_dir"]
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
    log_file = out / "train_log.jsonl"

    splits = load_splits(PROJECT_DIR, cfg["data"]["splits_file"])
    train_rows, val_rows = splits["train"], splits["val"]
    ema_decay, patience = tcfg["ema_decay"], tcfg["patience"]
    if args.smoke:
        rng = random.Random(0)
        train_rows = rng.sample(train_rows, min(64, len(train_rows)))
        val_rows = rng.sample(val_rows, min(24, len(val_rows)))
        tcfg = {**tcfg, "num_workers": 0, "batch_size": 4}
        args.epochs = min(args.epochs or tcfg["epochs"], 2)
        tcfg["probe_epochs"] = min(tcfg["probe_epochs"], 1)
        ema_decay, patience = 0.0, 0
    if args.epochs is not None:
        tcfg["epochs"] = args.epochs

    counts = {t: [sum(1 for r in train_rows if r[t] == c) for c in cls]
              for t, cls in CLASSES.items()}
    sw = dampened_weights(counts["emotion"], tcfg["sampler_damp"])
    from dataset import LABEL_TO_IDX
    sample_w = [float(sw[LABEL_TO_IDX["emotion"][r["emotion"]]]) for r in train_rows]
    if is_main:
        print(f"backbone={cfg['backbone']} | world={dist_env['world']} | smoke={args.smoke}", flush=True)
        print(f"train={len(train_rows)} val={len(val_rows)} | emotion counts={counts['emotion']}", flush=True)

    probe_path = out / "probe.pt"
    if tcfg["probe_epochs"] > 0:
        if is_main:
            print(f"[probe] {tcfg['probe_epochs']} epoch(s), frozen backbone", flush=True)
        run_phase(cfg, tcfg, tcfg["image_size"], tcfg["probe_epochs"], freeze=True,
                  init_state_path=None, best_path=probe_path, patience=0, ema_decay=0.0,
                  tag="probe", log_file=log_file, dist_env=dist_env, device=device,
                  train_rows=train_rows, val_rows=val_rows, counts=counts, sample_w=sample_w,
                  is_main=is_main)
        torch.cuda.empty_cache()

    best_path = out / "best.pt"
    if is_main:
        print(f"[full] {tcfg['epochs']} epoch(s), unfrozen backbone", flush=True)
    run_phase(cfg, tcfg, tcfg["image_size"], tcfg["epochs"], freeze=False,
              init_state_path=probe_path if tcfg["probe_epochs"] > 0 else None,
              best_path=best_path, patience=patience, ema_decay=ema_decay,
              tag="full", log_file=log_file, dist_env=dist_env, device=device,
              train_rows=train_rows, val_rows=val_rows, counts=counts, sample_w=sample_w,
              is_main=is_main)

    # Stage C (optional): continue at 384 res.
    fc = cfg.get("finetune_384", {})
    if fc.get("enabled") and not args.smoke and best_path.exists():
        if is_main:
            print(f"[384] {fc['epochs']} epoch(s) at 384px", flush=True)
        run_phase(cfg, tcfg, 384, fc["epochs"], freeze=False, init_state_path=best_path,
                  best_path=out / "best_384.pt", patience=0, ema_decay=0.0, tag="384",
                  log_file=log_file, dist_env=dist_env, device=device,
                  lr_overrides={"batch_size": fc["batch_size"], "lr_backbone": fc["lr_backbone"]},
                  train_rows=train_rows, val_rows=val_rows, counts=counts, sample_w=sample_w,
                  is_main=is_main)

    if dist_env["world"] > 1:
        dist.destroy_process_group()
    if is_main:
        print("done.", flush=True)


if __name__ == "__main__":
    main()
