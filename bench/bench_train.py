#!/usr/bin/env python3
"""Measure training or inference speed of one chess transformer config on one GPU.

No data loading: batches are random tokens made on the GPU, so this measures the
model, not the pipeline. One config per process (run_bench.sh loops over them),
so an out-of-memory config cannot affect the next one. Each run appends one JSON
line to --out.

Two input layouts:

  dm     DeepMind's action-value design (Ruoss et al. 2024): 79 tokens (a start
         token, 77 FEN characters, the move), one win% bucket read at the last
         token. One label per sequence.
  board  64 square tokens + 4 extra tokens (side, castling, en passant, halfmove
         clock), a learned per-head attention bias, and a head that scores
         --moves move slots per position from their from/to square outputs
         (64 slots = a padded batch; real boards average 29.4 legal moves, so
         real_labels_per_s counts 29.4 per position).

The trunk is the same for both: pre-norm blocks, no causal mask, SwiGLU MLP with
hidden size 4d (so 16 d^2 weights per layer, as in DeepMind's models), head size 64.

FLOPs are counted analytically: 6 per weight per token for training (2 forward +
4 backward), plus attention scores and mixing, plus the head. With --ckpt the GPU
does a second forward (x4, not x3); the reported TFLOP/s still count model FLOPs
(x3). MFU is against the card's dense BF16 tensor peak (FP32 accumulate); the
--matmul run gives the measured ceiling to compare with. Memory is in GiB.

The GPU must be selected explicitly (CUDA numbers the cards fastest first, so
device 0 would be the 3090 Ti on this machine):

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python bench_train.py \
        --layout board --size 200M --batch 256 --out results.jsonl
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python bench_train.py --matmul --out results.jsonl
"""
import argparse
import json
import os
import sys
import time

EXPECT_GPU = os.environ.get("EXPECT_GPU", "NVIDIA GeForce RTX 3090")
if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or not os.environ.get("CUDA_VISIBLE_DEVICES"):
    sys.exit("set CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES to pick the GPU explicitly")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SIZES = {  # name: (width d, layers); weights in the trunk = layers * 16 * d^2
    "10M": (256, 8),     # DeepMind's 9M
    "50M": (512, 12),
    "200M": (1024, 12),  # DeepMind's 136M is (1024, 8), 270M is (1024, 16)
    "400M": (1280, 16),
    "1B": (2048, 16),
}
PEAK_BF16 = {"NVIDIA GeForce RTX 3090": 71e12, "NVIDIA GeForce RTX 3090 Ti": 80e12}
DM_VOCAB = 1968  # DeepMind uses one vocabulary for FEN characters and moves
BOARD_VOCAB = 32
BUCKETS = 128
MOVES_PER_BOARD = 29.4  # mean legal moves per board in the ChessBench test set


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.heads = d // 64
        self.norm1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d)
        self.up = nn.Linear(d, 8 * d, bias=False)  # gate and value halves, 4d each
        self.down = nn.Linear(4 * d, d, bias=False)

    def forward(self, x, bias):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, 64).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias.to(q.dtype))
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        gate, up = self.up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class Net(nn.Module):
    def __init__(self, layout, d, layers, ckpt=False):
        super().__init__()
        self.layout, self.ckpt = layout, ckpt
        self.t = 79 if layout == "dm" else 68
        self.embed = nn.Embedding(DM_VOCAB if layout == "dm" else BOARD_VOCAB, d)
        self.pos = nn.Parameter(torch.randn(self.t, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d) for _ in range(layers))
        self.bias = nn.Parameter(torch.zeros(layers, d // 64, self.t, self.t)) if layout == "board" else None
        self.norm = nn.RMSNorm(d)
        if layout == "dm":
            self.head = nn.Linear(d, BUCKETS)
        else:
            self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, BUCKETS))

    def forward(self, tokens, frm=None, to=None):
        x = self.embed(tokens) + self.pos
        for i, block in enumerate(self.blocks):
            bias = None if self.bias is None else self.bias[i]
            x = checkpoint(block, x, bias, use_reentrant=False) if self.ckpt and self.training else block(x, bias)
        x = self.norm(x)
        if self.layout == "dm":
            return self.head(x[:, -1])  # [B, buckets]
        rows = torch.arange(x.shape[0], device=x.device)[:, None]
        return self.head(torch.cat([x[rows, frm], x[rows, to]], dim=-1))  # [B, moves, buckets]


def flops_per_example(layout, d, layers, moves, train=True):
    t = 79 if layout == "dm" else 68
    trunk = 2 * t * layers * 16 * d * d + layers * 4 * t * t * d  # forward: weights + attention
    head = 2 * d * BUCKETS if layout == "dm" else 2 * moves * (2 * d * d + d * BUCKETS)
    return (trunk + head) * (3 if train else 1)


def batch(layout, b, moves, device):
    if layout == "dm":
        return torch.randint(0, DM_VOCAB, (b, 79), device=device), None, None, torch.randint(0, BUCKETS, (b,), device=device)
    tokens = torch.randint(0, BOARD_VOCAB, (b, 68), device=device)
    frm = torch.randint(0, 64, (b, moves), device=device)
    to = torch.randint(0, 64, (b, moves), device=device)
    return tokens, frm, to, torch.randint(0, BUCKETS, (b, moves), device=device)


def timed(fn, min_steps, min_seconds):
    """Seconds per call, synchronising after every call so the host cannot queue ahead."""
    torch.cuda.synchronize()
    start, steps = time.perf_counter(), 0
    while steps < min_steps or time.perf_counter() - start < min_seconds:
        fn()
        torch.cuda.synchronize()
        steps += 1
    return (time.perf_counter() - start) / steps


def bench_train(args, device, peak):
    d, layers = SIZES[args.size]
    torch.manual_seed(0)
    model = Net(args.layout, d, layers, ckpt=args.ckpt).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if args.opt == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    fwd = torch.compile(model, dynamic=False) if args.compile else model
    tokens, frm, to, target = batch(args.layout, args.batch, args.moves, device)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = fwd(tokens, frm, to)
        loss = F.cross_entropy(logits.float().reshape(-1, BUCKETS), target.reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    start = time.perf_counter()
    for _ in range(args.warmup):  # includes compilation
        step()
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    sec = timed(step, args.steps, args.seconds)
    fl = flops_per_example(args.layout, d, layers, args.moves) * args.batch
    t = 79 if args.layout == "dm" else 68
    free, total = torch.cuda.mem_get_info(device)
    return {
        "params_M": round(n_params / 1e6, 1),
        "step_s": round(sec, 4),
        "examples_per_s": round(args.batch / sec),
        "tokens_per_s": round(args.batch * t / sec),
        "real_labels_per_s": round(args.batch * (1 if args.layout == "dm" else MOVES_PER_BOARD) / sec),
        "tflops": round(fl / sec / 1e12, 1),
        "mfu_spec": round(fl / sec / peak, 3) if peak else None,
        "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "gpu_used_GiB": round((total - free) / 2**30, 2),  # includes the CUDA context
        "warmup_s": round(warmup_s, 1),
    }


def bench_infer(args, device):
    d, layers = SIZES[args.size]
    torch.manual_seed(0)
    model = Net(args.layout, d, layers).to(device, torch.bfloat16).eval()
    out = {"params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
    # One move decision: DeepMind's design runs one sequence per legal move (~35);
    # the board design runs one sequence that scores every legal move. The decision
    # size uses CUDA graphs (reduce-overhead) so it is not just kernel-launch time.
    sizes = {"decision": (35 if args.layout == "dm" else 1, "reduce-overhead"), "bulk": (args.batch, "default")}
    with torch.inference_mode():
        for name, (b, mode) in sizes.items():
            torch._dynamo.reset()
            fwd = torch.compile(model, dynamic=False, mode=mode) if args.compile else model
            tokens, frm, to, _ = batch(args.layout, b, args.moves, device)
            for _ in range(args.warmup):
                fwd(tokens, frm, to)
            sec = timed(lambda: fwd(tokens, frm, to), args.steps, args.seconds)
            positions = b / MOVES_PER_BOARD if args.layout == "dm" else b  # dm: one sequence = one (board, move)
            out[f"{name}_batch"] = b
            out[f"{name}_ms"] = round(sec * 1000, 3)
            out[f"{name}_positions_per_s"] = round(positions / sec)
            out[f"{name}_move_evals_per_s"] = round((b if args.layout == "dm" else b * MOVES_PER_BOARD) / sec)
    return out


def bench_matmul(device, peak):
    out = {}
    for n in (4096, 8192):
        a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
        b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
        for _ in range(3):
            a @ b
        sec = timed(lambda: a @ b, 20, 2.0)
        out[f"matmul{n}_tflops"] = round(2 * n**3 / sec / 1e12, 1)
        out[f"matmul{n}_of_spec"] = round(2 * n**3 / sec / peak, 3) if peak else None
    host = torch.empty(2**30, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(2**30, dtype=torch.uint8, device=device)
    for name, (dst, src) in {"h2d": (dev, host), "d2h": (host, dev)}.items():
        dst.copy_(src)
        sec = timed(lambda: dst.copy_(src, non_blocking=True), 5, 1.0)
        out[f"pcie_{name}_GBps"] = round(2**30 / sec / 1e9, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", choices=["dm", "board"], default="board")
    ap.add_argument("--size", choices=list(SIZES), default="10M")
    ap.add_argument("--batch", type=int, default=1024, help="examples (training) or bulk-inference batch")
    ap.add_argument("--moves", type=int, default=64, help="move slots per position (board layout, padded)")
    ap.add_argument("--opt", choices=["adamw", "adamw8bit"], default="adamw")
    ap.add_argument("--ckpt", action="store_true", help="activation checkpointing per block")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=5.0, help="time at least this long")
    ap.add_argument("--infer", action="store_true")
    ap.add_argument("--matmul", action="store_true", help="matmul ceiling and PCIe copy speed only")
    ap.add_argument("--min-free-gib", type=float, default=20.0, help="refuse to run on a busy GPU")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    name = torch.cuda.get_device_properties(0).name  # before anything allocates on the card
    if name != EXPECT_GPU:
        sys.exit(f"selected GPU is {name!r}, expected {EXPECT_GPU!r}")
    device = torch.device("cuda")
    free, total = torch.cuda.mem_get_info(device)
    if free / 2**30 < args.min_free_gib:
        sys.exit(f"{name} has only {free / 2**30:.1f} GiB free: busy, not benchmarking")
    peak = PEAK_BF16.get(name)
    record = {"gpu": name}
    if args.matmul:
        record.update(kind="matmul", **bench_matmul(device, peak))
    else:
        record.update(kind="infer" if args.infer else "train", layout=args.layout, size=args.size,
                      batch=args.batch, moves=args.moves, compile=args.compile)
        if not args.infer:
            record.update(opt=args.opt, ckpt=args.ckpt)
        try:
            record.update(bench_infer(args, device) if args.infer else bench_train(args, device, peak))
        except Exception as e:  # some OOMs surface as cuBLAS, Triton or compiler errors
            text = str(e)
            record["oom"] = isinstance(e, torch.OutOfMemoryError) or "out of memory" in text.lower() or "ALLOC_FAILED" in text
            record["error"] = text[:300]
    print(json.dumps(record), flush=True)
    with open(args.out, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
