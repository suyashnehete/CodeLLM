"""
train.py — Training loop for CodeLLM
--------------------------------------
Trains a GPT-style transformer specialised on source code.
Uses cl100k_base tokenizer (same as GPT-4/Codex) for better
code token efficiency.

Supports: single GPU, multi-GPU (DDP), gradient accumulation,
          cosine LR schedule, mixed precision (bfloat16/fp16),
          checkpointing, and basic logging.

Quick start
-----------
  python train.py                          # tiny model on dummy data
  python train.py --preset small           # scale up
  torchrun --nproc_per_node=4 train.py     # multi-GPU (Linux/CUDA only)

M1 Pro
------
  python train.py --preset small --dtype float32 --batch_size 4 --grad_accum 8
"""

import os
import math
import time
import argparse
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from model import CodeLLM, ModelConfig, PRESETS


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preset",         default="tiny",   choices=list(PRESETS))
    p.add_argument("--data_path",      default=None,     help="Path to tokenised .bin file (uint16)")
    p.add_argument("--out_dir",        default="runs/")
    p.add_argument("--max_iters",      type=int,   default=10_000)
    p.add_argument("--batch_size",     type=int,   default=8,    help="Micro-batch size per GPU")
    p.add_argument("--grad_accum",     type=int,   default=4,    help="Gradient accumulation steps")
    p.add_argument("--warmup_iters",   type=int,   default=200)
    p.add_argument("--lr_decay_iters", type=int,   default=None, help="Defaults to max_iters")
    p.add_argument("--min_lr",         type=float, default=1e-5)
    p.add_argument("--log_interval",   type=int,   default=10)
    p.add_argument("--eval_interval",  type=int,   default=500)
    p.add_argument("--eval_iters",     type=int,   default=100)
    p.add_argument("--ckpt_interval",  type=int,   default=1000)
    p.add_argument("--resume",         default=None, help="Path to checkpoint to resume from")
    p.add_argument("--dtype",          default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--compile",        action="store_true", help="torch.compile() the model (PyTorch ≥2.0)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

import numpy as np

class TokenDataset:
    """
    Memory-mapped token dataset from a flat binary file of uint16 token ids.
    Create it once with: arr.astype(np.uint16).tofile("tokens.bin")
    """

    def __init__(self, path: str, context_length: int):
        self.data   = np.memmap(path, dtype=np.uint16, mode="r")
        self.ctx    = context_length

    def __len__(self):
        return len(self.data) - self.ctx

    def get_batch(self, batch_size: int, device):
        ix = torch.randint(len(self), (batch_size,))
        x  = torch.stack([torch.from_numpy(self.data[i : i + self.ctx].astype(np.int64)) for i in ix])
        y  = torch.stack([torch.from_numpy(self.data[i+1 : i+1+self.ctx].astype(np.int64)) for i in ix])
        return x.to(device), y.to(device)


class DummyDataset:
    """Random token dataset for smoke-testing without real data."""

    def __init__(self, vocab_size: int, context_length: int):
        self.V   = vocab_size
        self.ctx = context_length

    def get_batch(self, batch_size: int, device):
        x = torch.randint(self.V, (batch_size, self.ctx), device=device)
        y = torch.randint(self.V, (batch_size, self.ctx), device=device)
        return x, y


# ---------------------------------------------------------------------------
# LR schedule: linear warmup → cosine decay → min_lr
# ---------------------------------------------------------------------------

def get_lr(it: int, cfg, args) -> float:
    lr_decay_iters = args.lr_decay_iters or args.max_iters
    if it < args.warmup_iters:
        return cfg.learning_rate * it / max(args.warmup_iters, 1)
    if it > lr_decay_iters:
        return args.min_lr
    progress = (it - args.warmup_iters) / max(lr_decay_iters - args.warmup_iters, 1)
    coeff    = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.min_lr + coeff * (cfg.learning_rate - args.min_lr)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(model, dataset, eval_iters: int, batch_size: int, device, ctx):
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        x, y = dataset.get_batch(batch_size, device)
        with ctx:
            _, loss = model(x, y)
        losses[k] = loss.item()
    model.train()
    return losses.mean().item()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ---- Distributed setup ------------------------------------------------
    ddp       = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group("nccl")
        rank       = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        device     = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
        master     = rank == 0
    else:
        rank = 0; world_size = 1; master = True
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if master:
        os.makedirs(args.out_dir, exist_ok=True)

    # ---- Model config & instantiation -------------------------------------
    cfg   = ModelConfig(**PRESETS[args.preset])
    model = CodeLLM(cfg).to(device)

    # ---- Optional torch.compile -------------------------------------------
    if args.compile:
        print("Compiling model…")
        model = torch.compile(model)

    # ---- DDP wrap ---------------------------------------------------------
    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[local_rank])
        raw_model = model.module

    # ---- Optimiser --------------------------------------------------------
    optimizer = raw_model.configure_optimizer()

    # ---- Resume from checkpoint -------------------------------------------
    start_iter = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter = ckpt.get("iter", 0)
        print(f"Resumed from {args.resume} at iter {start_iter}")

    # ---- Dataset ----------------------------------------------------------
    if args.data_path:
        dataset = TokenDataset(args.data_path, cfg.context_length)
    else:
        if master:
            print("No --data_path provided. Using DummyDataset (random tokens).")
            print("For real training, run prepare_data.py first.")
        dataset = DummyDataset(cfg.vocab_size, cfg.context_length)

    # ---- Mixed precision context ------------------------------------------
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    pt_dtype  = dtype_map[args.dtype]
    amp_ctx   = (
        torch.amp.autocast(device_type="cuda", dtype=pt_dtype)
        if "cuda" in device else nullcontext()
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == "float16"))

    # ---- Training loop ----------------------------------------------------
    model.train()
    t0       = time.time()
    iter_num = start_iter

    while iter_num < args.max_iters:

        # Update LR
        lr = get_lr(iter_num, cfg, args)
        for g in optimizer.param_groups:
            g["lr"] = lr

        # Gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for micro_step in range(args.grad_accum):
            x, y = dataset.get_batch(args.batch_size, device)

            if ddp:
                # Only sync gradients on last micro-step
                model.require_backward_grad_sync = (micro_step == args.grad_accum - 1)

            with amp_ctx:
                _, loss = model(x, y)
                loss    = loss / args.grad_accum

            scaler.scale(loss).backward()
            accum_loss += loss.item()

        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        # ---- Logging -------------------------------------------------------
        if master and iter_num % args.log_interval == 0:
            dt = time.time() - t0
            t0 = time.time()
            tokens_per_sec = (args.batch_size * args.grad_accum * cfg.context_length * world_size) / dt
            print(
                f"iter {iter_num:6d} | loss {accum_loss:.4f} | "
                f"lr {lr:.2e} | {tokens_per_sec:,.0f} tok/s"
            )

        # ---- Evaluation ----------------------------------------------------
        if master and iter_num % args.eval_interval == 0 and iter_num > 0:
            val_loss = estimate_loss(model, dataset, args.eval_iters, args.batch_size, device, amp_ctx)
            print(f"  >> val loss: {val_loss:.4f}")

        # ---- Checkpointing -------------------------------------------------
        if master and iter_num % args.ckpt_interval == 0 and iter_num > 0:
            ckpt_path = os.path.join(args.out_dir, f"ckpt_{iter_num:07d}.pt")
            torch.save({
                "iter":      iter_num,
                "model":     raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config":    vars(cfg),
            }, ckpt_path)
            print(f"  >> saved checkpoint: {ckpt_path}")

        iter_num += 1

    if ddp:
        dist.destroy_process_group()

    print("Training complete.")


if __name__ == "__main__":
    main()