import inspect
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard.writer import SummaryWriter
import yaml

from data.dataset import MemmapDataLoader
from engine.evaluator import evaluate
from models.base import BaseLM


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_optimizer(
    model: BaseLM,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Apply weight decay only to 2D+ tensors (linear/embedding weights), never to biases or norms."""
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    fused_supported = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_supported and next(model.parameters()).is_cuda
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps, fused=use_fused)


def get_cosine_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


class Trainer:
    """Unified, architecture-agnostic pretraining loop for dense, hybrid, and MoE LMs."""

    def __init__(
        self,
        model: BaseLM,
        data: MemmapDataLoader,
        cfg: dict,
        resume_from: Path | None = None,
    ):
        self.cfg = cfg
        tcfg = cfg["train"]
        seed_everything(tcfg.get("seed", 42))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.raw_model = model.to(self.device)
        self.data = data

        # Prefer bfloat16 on Ampere+ GPUs (no GradScaler needed); fall back to float16 + GradScaler
        self.amp_dtype: torch.dtype | None = None
        if self.device == "cuda" and tcfg.get("amp", True):
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.use_amp = self.amp_dtype is not None
        self.scaler = torch.GradScaler("cuda", enabled=(self.amp_dtype == torch.float16))

        self.optimizer = configure_optimizer(
            self.raw_model,
            lr=tcfg["max_lr"],
            weight_decay=tcfg.get("weight_decay", 0.1),
            betas=tuple(tcfg.get("betas", [0.9, 0.95])),
        )

        self.start_step = 0
        self.best_val_loss = float("inf")
        if resume_from is not None:
            self._load_checkpoint(resume_from)

        # Compile AFTER loading weights so state_dict keys stay clean on `self.raw_model`
        if tcfg.get("compile", False) and self.device == "cuda":
            self.model = torch.compile(self.raw_model)
        else:
            self.model = self.raw_model

        self.run_dir = Path("runs") / cfg["run_name"]
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        self.log_path = self.run_dir / "metrics.jsonl"
        self.writer = SummaryWriter(log_dir=str(self.run_dir))

    def save_checkpoint(self, path: Path, step: int) -> None:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "step": step,
                "best_val_loss": self.best_val_loss,
                "cfg": self.cfg,
                "model": self.raw_model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
            },
            tmp_path,
        )
        os.replace(tmp_path, path)

    def _load_checkpoint(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler"])
        self.start_step = int(ckpt["step"])
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed from {path} at step {self.start_step} (best_val_loss={self.best_val_loss:.4f})")

    def train(self) -> None:
        tcfg = self.cfg["train"]
        mcfg = self.cfg["model"]

        batch_size = tcfg["batch_size"]
        grad_accum = tcfg.get("grad_accum_steps", 1)
        ctx_len = mcfg["context_length"]
        max_steps = tcfg["max_steps"]
        warmup_steps = tcfg.get("warmup_steps", 0)
        grad_clip = tcfg.get("grad_clip", 1.0)
        log_every = tcfg.get("log_every", 20)
        eval_every = tcfg.get("eval_every", 200)
        eval_batches = tcfg.get("eval_batches", 20)

        tokens_per_step = batch_size * grad_accum * ctx_len
        print(f"Run: {self.cfg['run_name']} | Device: {self.device} | AMP: {self.amp_dtype}")
        print(
            f"Params: {self.raw_model.num_parameters():,} total | "
            f"{self.raw_model.active_parameters():,} active | "
            f"{self.raw_model.num_parameters(non_embedding=True):,} non-emb"
        )
        print(
            f"Micro-batch: {batch_size} x {grad_accum} accum x {ctx_len} ctx = "
            f"{tokens_per_step:,} tok/step | Budget: {tokens_per_step * max_steps:,} tokens"
        )

        self.model.train()
        step = self.start_step

        try:
            for step in range(self.start_step + 1, max_steps + 1):
                t0 = time.perf_counter()

                lr = get_cosine_lr(step - 1, warmup_steps, max_steps, tcfg["max_lr"], tcfg["min_lr"])
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr

                self.optimizer.zero_grad(set_to_none=True)
                accum_ce = 0.0
                accum_extras: dict[str, float] = {}

                for _ in range(grad_accum):
                    x, y = self.data.get_batch("train", batch_size, ctx_len, self.device)
                    with torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                        _, loss, metrics = self.model(x, y)
                        scaled_loss = loss / grad_accum

                    self.scaler.scale(scaled_loss).backward()
                    accum_ce += metrics.get("ce_loss", loss).item() / grad_accum
                    for k, v in metrics.items():
                        if k != "ce_loss":
                            accum_extras[k] = accum_extras.get(k, 0.0) + v.item() / grad_accum

                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.raw_model.parameters(), grad_clip
                ).item()
                self.scaler.step(self.optimizer)
                self.scaler.update()

                # Hook for future aux-loss-free MoE router bias updates (no-op for dense models)
                self.raw_model.post_step_update()

                if self.device == "cuda":
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                tok_per_sec = tokens_per_step / max(dt, 1e-6)
                tokens_seen = step * tokens_per_step

                if step == 1 or step % log_every == 0:
                    extra_str = "".join(f" | {k} {v:.4f}" for k, v in accum_extras.items())
                    print(
                        f"step {step:5d}/{max_steps} | ce_loss {accum_ce:.4f}{extra_str} | "
                        f"lr {lr:.2e} | grad {grad_norm:.2f} | {tok_per_sec:,.0f} tok/s"
                    )
                    self.writer.add_scalar("train/ce_loss", accum_ce, tokens_seen)
                    self.writer.add_scalar("train/lr", lr, tokens_seen)
                    self.writer.add_scalar("train/grad_norm", grad_norm, tokens_seen)
                    self.writer.add_scalar("train/tokens_per_sec", tok_per_sec, tokens_seen)
                    for k, v in accum_extras.items():
                        self.writer.add_scalar(f"train/{k}", v, tokens_seen)

                if step == 1 or step % eval_every == 0 or step == max_steps:
                    ev = evaluate(
                        self.model,
                        self.data,
                        batch_size,
                        ctx_len,
                        eval_batches,
                        self.device,
                        self.amp_dtype,
                    )
                    peak_mb = torch.cuda.max_memory_allocated() / 1e6 if self.device == "cuda" else 0.0

                    record = {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "train_ce_loss": accum_ce,
                        "lr": lr,
                        "grad_norm": grad_norm,
                        "tokens_per_sec": tok_per_sec,
                        "peak_vram_mb": peak_mb,
                        **{f"train_{k}": v for k, v in accum_extras.items()},
                        **ev,
                    }
                    with open(self.log_path, "a") as f:
                        f.write(json.dumps(record) + "\n")

                    self.writer.add_scalar("val/ce_loss", ev["val_ce_loss"], tokens_seen)
                    self.writer.add_scalar("val/ppl", ev["val_ppl"], tokens_seen)
                    self.writer.add_scalar("val/bpb", ev["val_bpb"], tokens_seen)
                    self.writer.add_scalar("system/peak_vram_mb", peak_mb, tokens_seen)
                    for k, v in ev.items():
                        if k not in ("val_ce_loss", "val_ppl", "val_bpb"):
                            self.writer.add_scalar(f"val/{k.removeprefix('val_')}", v, tokens_seen)
                    self.writer.flush()

                    print(
                        f"  [EVAL] step {step:5d} | val_ce {ev['val_ce_loss']:.4f} | "
                        f"ppl {ev['val_ppl']:.2f} | bpb {ev['val_bpb']:.4f} | vram {peak_mb:.0f} MB"
                    )

                    self.save_checkpoint(self.run_dir / "last.pt", step)
                    if ev["val_ce_loss"] < self.best_val_loss:
                        self.best_val_loss = ev["val_ce_loss"]
                        self.save_checkpoint(self.run_dir / "best.pt", step)

        except KeyboardInterrupt:
            print(f"\nInterrupted at step {step}. Saving checkpoint to {self.run_dir / 'interrupted.pt'}...")
            self.save_checkpoint(self.run_dir / "interrupted.pt", step)
        finally:
            self.writer.close()
