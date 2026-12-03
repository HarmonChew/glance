#!/usr/bin/env python3
"""Time a real two-GPU DDP training step of BoardNet, against each card alone.

Same model as training (model.BoardNet), same optimizer setup as train.py
(fused AdamW, bf16 autocast, grad clip 1.0), torch.compile, and one optimizer
step = --boards boards split evenly over the ranks, in micro-batches of
--micro with gradient accumulation (DDP's no_sync on all but the last). Batches
are random boards with --moves legal moves each on average (random from/to
squares), made on the GPU, so this measures compute plus the gradient exchange,
not the data pipeline. The move count is fixed and the shapes static (train.py
marks them dynamic, and adds the host-to-device copies), so read it as an upper
bound on step speed; the DDP speed-up (both cards / one card) is the point. --ema keeps an fp32 EMA copy on the GPU to measure the
full system's memory. Each rank picks its card by name (gpu.py), so:

    # each card alone, then both
    torchrun --nproc_per_node 1 bench/ddp_step.py --cards 3090 --size 200M
    torchrun --nproc_per_node 1 bench/ddp_step.py --cards ti   --size 200M
    torchrun --nproc_per_node 2 bench/ddp_step.py --cards 3090,ti --size 200M

Rank 0 appends one JSON line to --out.
"""
import argparse
import contextlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gpu  # noqa: E402

SIZES = {"200M": (1024, 12, 16), "400M": (1280, 16, 20)}  # width, layers, heads (head size 64), as bench_train.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="3090,ti", help="one card name per rank, in rank order")
    ap.add_argument("--size", choices=SIZES, default="200M")
    ap.add_argument("--boards", type=int, default=1024, help="boards per optimizer step, over all ranks")
    ap.add_argument("--micro", type=int, default=0, help="boards per micro-batch (default: 256 at 200M, 128 at 400M)")
    ap.add_argument("--moves", type=float, default=29.4)
    ap.add_argument("--steps", type=int, default=20, help="timed optimizer steps")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--bf16-grads", action="store_true", help="DDP bf16 compression hook")
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--force", action="store_true", help="use a card even if it looks busy")
    ap.add_argument("--out", default="bench/ddp-results.jsonl")
    args = ap.parse_args()

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    cards = args.cards.split(",")
    assert len(cards) == world, f"{len(cards)} cards for {world} ranks"
    assert args.boards % world == 0, "--boards must split evenly over the ranks"
    device = gpu.device(cards[rank], force=args.force)

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP

    import encode
    from model import BoardNet

    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda:0"))  # gpu.py exposes one card per process
    d, layers, heads = SIZES[args.size]
    micro = args.micro or {"200M": 256, "400M": 128}[args.size]
    per_rank = args.boards // world
    assert per_rank % micro == 0, f"{per_rank} boards per rank is not a multiple of micro-batch {micro}"
    accum = per_rank // micro

    torch.manual_seed(0)
    net = BoardNet(d, layers, heads, buckets=64).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    model = DDP(net, gradient_as_bucket_view=True) if world > 1 else net
    if world > 1 and args.bf16_grads:
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        model.register_comm_hook(None, default_hooks.bf16_compress_hook)
    step_fn = torch.compile(model)
    decay = [m.weight for m in net.modules() if isinstance(m, torch.nn.Linear)]
    other = [p for p in net.parameters() if not any(p is q for q in decay)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=1e-4, betas=(0.9, 0.95), fused=True)
    ema = [p.detach().clone().float() for p in net.parameters()] if args.ema else None

    g = torch.Generator(device=device).manual_seed(rank)
    m = int(round(micro * args.moves))  # moves per micro-batch, fixed so compile sees one shape

    def batch():
        tok = torch.randint(0, encode.BOARD_VOCAB, (micro, encode.BOARD_TOKENS), device=device, generator=g)
        bidx = torch.sort(torch.randint(0, micro, (m,), device=device, generator=g)).values
        frm, to = (torch.randint(0, 64, (m,), device=device, generator=g) for _ in range(2))
        promo = torch.zeros(m, dtype=torch.long, device=device)
        win = torch.rand(m, device=device, generator=g)
        return tok, bidx, frm, to, promo, win

    def opt_step():
        for k in range(accum):
            tok, bidx, frm, to, promo, win = batch()
            sync = world > 1 and k < accum - 1
            with model.no_sync() if sync else contextlib.nullcontext(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = step_fn(tok, bidx, frm, to, promo)
                loss = -(encode.hl_gauss(win, 64) * F.log_softmax(logits.float(), -1)).sum(-1).mean() / accum
                loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if ema is not None:
            torch._foreach_lerp_(ema, [p.detach().float() for p in net.parameters()], 1e-3)

    for _ in range(args.warmup):
        opt_step()
    torch.cuda.synchronize()
    if world > 1:
        dist.barrier()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        opt_step()
    torch.cuda.synchronize()
    if world > 1:
        dist.barrier()
    sec = (time.perf_counter() - t0) / args.steps
    peak = torch.tensor([torch.cuda.max_memory_allocated() / 2**30], device=device)
    if world > 1:
        peaks = [torch.zeros_like(peak) for _ in range(world)]
        dist.all_gather(peaks, peak)
    else:
        peaks = [peak]
    if rank == 0:
        row = dict(cards=args.cards, size=args.size, params_M=round(n_params / 1e6, 1), boards=args.boards,
                   micro=micro, accum=accum, bf16_grads=args.bf16_grads, ema=args.ema, step_s=round(sec, 4),
                   boards_per_s=round(args.boards / sec, 1), peak_gib=[round(p.item(), 2) for p in peaks])
        print(json.dumps(row), flush=True)
        with open(args.out, "a") as fp:
            fp.write(json.dumps(row) + "\n")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
