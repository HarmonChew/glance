#!/usr/bin/env python3
"""Train BoardNet on grouped boards: every legal move of a board is labelled.

Two data sources:

pilot    (v0, Stage 0 checks) the ChessBench *test* set grouped by board (62,561
         boards), in memory, built once into data/pilot.npz. Validation boards are
         whole groups of linked boards: a board and the boards one move later (after
         move 8, so shared openings don't chain everything together), and the same
         position with other clocks; a random split would put almost every
         validation board's neighbours in training. Batches are random draws.
grouped  (v1) the full training set from group_data.py, memory-mapped from
         data/grouped/bNNN.*.npy. Buckets are random by hash and each bucket's boards
         are already shuffled, so reading contiguous blocks is close to i.i.d.; each
         epoch the blocks come in a new random order and the boards inside a block
         are permuted again. One bucket (--holdout, default 255) is never trained on:
         its first --val-boards boards are the validation set. It shares games with
         training (positions one move apart), so it measures fit, not generalisation.
         The data stream is a pure function of (seed, epoch, step), so resume is
         exact, and with DDP each rank reads its own blocks.

Loss: HL-Gauss cross-entropy over --buckets win% buckets, averaged over the
labelled moves of each micro-batch, then over micro-batches and ranks (the logged
KL is rank 0's). Reported as KL to the targets (cross-entropy minus
the targets' own entropy), so 0 = perfect fit; with sigma = 0.75/64 a KL of 0.05
is ~0.4 win% points off. Evals also report action accuracy (the move the model
would play, i.e. its first highest expected win%, is one of the label's best),
the mean absolute win% error, Kendall tau-b between the model's and the label's
values per board (boards where either side's values are all equal are left out),
and the accuracy of a random legal move.

Stage 2 arms (--arch, --head, --bias): BoardNet with the concat, bilinear or
move-query head, and PerMoveNet, the per-move baseline (one sequence per move, as
DeepMind's). PerMoveNet reads the same board stream but keeps each labelled move
with probability --keep (default 1/29.4, ~1 per board): independent, uniformly
weighted records, as DeepMind's shuffled per-move data. Evals score every move of
every board for all arms. For equal GPU-hours, set --steps per arm from its
measured boards/s; the permove arm gets its own short lr sweep (its batches hold
~30x fewer labels).

Schedule (WSD): warmup (default 1% of steps), constant, then linear decay to
--final-lr × peak over the last --decay of the steps. A checkpoint is kept at the
start of the decay, so a run can be extended later: copy it to last.pt and
resume with a larger --steps. Evals run on the EMA weights (--ema; the raw
weights' val row is added), on rank 0, every --eval-every steps: the held-out
bucket, the ChessBench test set (report only: never tune on it against
DeepMind's numbers), the first --puzzles of DeepMind's puzzles, and the
chess-qwen table loss (no Stockfish; evaluate.py table gives the full row).

    .venv/bin/python train.py --source pilot --train-boards 1000 --batch 256 --steps 3000 --final-lr 0 --ema 0
    .venv/bin/python train.py --layers 8 --width 256 --steps 50000 --out runs/r1
    torchrun --nproc_per_node 2 train.py --cards 3090,ti --steps 200000 --out runs/r2
    .venv/bin/python train.py ... --out runs/r1 --resume    # continues from runs/r1/last.pt
"""
import argparse
import contextlib
import datetime
import glob
import json
import os
import queue
import threading
import time
from collections import defaultdict

import chess
import numpy as np
import scipy.stats
import torch
import torch.nn.functional as F

import chessbench
import encode
import evaluate
import gpu
from model import build_model


PILOT_VERSION = 2  # bump when encode.py or the pilot layout changes
MOVE_ARRAYS = ("frm", "to", "promo", "win")
BOARD_ARRAYS = ("sv",)  # optional per-board arrays, carried only when the data has them (--loss-state-value)


# ---------------------------------------------------------------------- pilot (v0)

def position_key(fen):
    return " ".join(fen.split(" ")[:4])  # board, side, castling, en passant: no clocks


def link_groups(fens):
    """Union-find over boards one move apart (after move 8) and same-position boards."""
    parent = list(range(len(fens)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_key = defaultdict(list)
    for i, fen in enumerate(fens):
        by_key[position_key(fen)].append(i)
    for same in by_key.values():
        for j in same[1:]:
            parent[find(j)] = find(same[0])
    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        if board.fullmove_number <= 8:
            continue
        for move in board.legal_moves:
            board.push(move)
            for j in by_key.get(position_key(board.fen()), ()):
                parent[find(j)] = find(i)
            board.pop()
    roots = np.array([find(i) for i in range(len(fens))])
    return np.unique(roots, return_inverse=True)[1]


def build_pilot(bag, out):
    """ChessBench test action values → per-board arrays (the layout the full group step writes)."""
    buf, starts, ends = chessbench.open_bag(bag)
    by_fen = {}
    for s, e in zip(starts, ends):
        fen, move, win = chessbench.decode_action_value(bytes(buf[s:e]))
        by_fen.setdefault(fen, []).append((move, win))
    tokens, offsets, frm, to, promo, wins, fens = [], [0], [], [], [], [], []
    for fen, moves in by_fen.items():
        board = chess.Board(fen)
        if len(moves) != board.legal_moves.count() or {m for m, _ in moves} != {m.uci() for m in board.legal_moves}:
            raise ValueError(f"incomplete or duplicated move set: {fen}")
        tokens.append(encode.encode_board(board))
        for uci, win in moves:
            f, t, p = encode.encode_move(chess.Move.from_uci(uci), board)
            frm.append(f), to.append(t), promo.append(p), wins.append(win)
        offsets.append(len(frm))
        fens.append(fen)
    d = dict(tokens=np.stack(tokens), offsets=np.array(offsets, dtype=np.int64),
             frm=np.array(frm, dtype=np.uint8), to=np.array(to, dtype=np.uint8),
             promo=np.array(promo, dtype=np.uint8), win=np.array(wins, dtype=np.float32), fens=np.array(fens),
             group=link_groups(fens), version=np.array(PILOT_VERSION))
    check_roundtrip(d, by_key={f: dict(m) for f, m in by_fen.items()})
    with open(out + ".tmp", "wb") as fp:
        np.savez(fp, **d)
    os.replace(out + ".tmp", out)


def check_roundtrip(d, by_key, sample=3000):
    """Batches decoded back to UCI moves must give the bag's labels."""
    rng = np.random.default_rng(0)
    boards = rng.choice(len(d["tokens"]), size=min(sample, len(d["tokens"])), replace=False)
    tok, bidx, f, t, p, win = to_device(gather(d, boards), torch.device("cpu"))
    for row, b in enumerate(boards):
        board = chess.Board(str(d["fens"][b]))
        assert (tok[row].numpy() == encode.encode_board(board)).all()
        back = {encode.encode_move(m, board): m.uci() for m in board.legal_moves}
        sel = (bidx == row).nonzero().flatten()
        labels = {back[(int(f[k]), int(t[k]), int(p[k]))]: float(win[k]) for k in sel}
        assert labels.keys() == by_key[str(d["fens"][b])].keys()
        assert all(abs(labels[m] - by_key[str(d["fens"][b])][m]) < 1e-6 for m in labels)


def pilot_split(d, args):
    groups = np.random.default_rng(args.split_seed).permutation(d["group"].max() + 1)
    rank = np.argsort(groups)[d["group"]]  # boards ordered by their group's random rank
    order = np.argsort(rank, kind="stable")
    val_ids = order[:args.val_boards]
    cut = rank[val_ids[-1]]
    pool = order[rank[order] > cut]  # training never shares a group with validation
    train_ids = np.random.default_rng(args.seed).permutation(pool)[:args.train_boards]
    assert len(train_ids) == args.train_boards, f"only {len(pool)} boards outside the validation groups"
    return train_ids, val_ids


# ---------------------------------------------------------------------- batches

def gather(d, boards):
    """Boards (indices into d's arrays) → a chunk: tokens [B, 65], offsets [B+1], move arrays [M].
    d holds tokens, offsets and the move arrays (numpy or memmap); win is float32 or uint16 × 65535."""
    boards = np.asarray(boards)
    lo, hi = d["offsets"][boards], d["offsets"][boards + 1]
    counts = hi - lo
    offsets = np.concatenate([[0], np.cumsum(counts)])
    moves = np.repeat(lo - offsets[:-1], counts) + np.arange(offsets[-1])
    chunk = {"tokens": d["tokens"][boards], "offsets": offsets}
    chunk.update({k: d[k][moves] for k in MOVE_ARRAYS})
    chunk.update({k: d[k][boards] for k in BOARD_ARRAYS if k in d})
    return chunk


def slice_chunk(c, a, b):
    """Boards a:b of a chunk, as views (on memmaps: lazily read ranges)."""
    lo, hi = int(c["offsets"][a]), int(c["offsets"][b])
    out = {"tokens": c["tokens"][a:b], "offsets": c["offsets"][a:b + 1] - lo}
    out.update({k: c[k][lo:hi] for k in MOVE_ARRAYS})
    out.update({k: c[k][a:b] for k in BOARD_ARRAYS if k in c})
    return out


def concat_chunks(a, b):
    out = {"tokens": np.concatenate([a["tokens"], b["tokens"]]),
           "offsets": np.concatenate([a["offsets"][:-1], b["offsets"] + a["offsets"][-1]])}
    out.update({k: np.concatenate([a[k], b[k]]) for k in MOVE_ARRAYS})
    out.update({k: np.concatenate([a[k], b[k]]) for k in BOARD_ARRAYS if k in a})
    return out


PIN = False  # set by main() when training on a GPU; never opens a CUDA context by itself


def as_win(win):
    """win% labels as float32: uint16 is × 65535."""
    return win.astype(np.float32) / 65535 if win.dtype == np.uint16 else win.astype(np.float32)


def pin(chunk):
    """A chunk → CPU tensors (pinned if PIN): tokens, board_idx, frm, to, promo, win (float32), and, only if the
    chunk has it, sv (float32 [B], the board's own value)."""
    counts = np.diff(chunk["offsets"])
    arrays = (chunk["tokens"], np.repeat(np.arange(len(counts)), counts), chunk["frm"], chunk["to"], chunk["promo"],
              as_win(chunk["win"])) + ((as_win(chunk["sv"]),) if "sv" in chunk else ())
    out = tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in arrays)
    return tuple(t.pin_memory() for t in out) if PIN else out


def to_device(chunk_or_tensors, device):
    """6 tensors: tok, bidx, f, to, p, win; a 7th, sv, only if the chunk carries it."""
    t = pin(chunk_or_tensors) if isinstance(chunk_or_tensors, dict) else chunk_or_tensors
    tok, bidx, f, to, p, win, *sv = (x.to(device, non_blocking=True) for x in t)
    return (tok, bidx.long(), f.long(), to.long(), p.long(), win, *sv)


class Grouped:
    """data/grouped as memmaps, cut into blocks of at most `block` boards."""

    def __init__(self, path, holdout, block, sv=False):
        self.buckets = {}
        names = ("tokens", "offsets") + MOVE_ARRAYS + (("sv",) if sv else ())  # sv: --loss-state-value only
        for js in sorted(glob.glob(os.path.join(path, "b[0-9][0-9][0-9].json"))):
            b = int(os.path.basename(js)[1:4])
            self.buckets[b] = {k: np.load(js[:-5] + f".{k}.npy", mmap_mode="r") for k in names}
            if sv:
                d = self.buckets[b]
                assert d["sv"].shape == (len(d["tokens"]),) == (len(d["offsets"]) - 1,), f"bucket {b}: sv is not per board"
        if not self.buckets:
            raise SystemExit(f"no grouped buckets in {path}")
        if holdout not in self.buckets:
            raise SystemExit(f"holdout bucket {holdout} is missing")
        self.holdout = holdout
        self.blocks = [(b, s, min(s + block, len(d["tokens"])))
                       for b, d in sorted(self.buckets.items()) if b != holdout
                       for s in range(0, len(d["tokens"]), block)]
        self.train_boards = sum(e - s for _, s, e in self.blocks)
        self.train_moves = sum(int(self.buckets[b]["offsets"][e] - self.buckets[b]["offsets"][s]) for b, s, e in self.blocks)
        self.fingerprint = [sorted(self.buckets), self.train_boards, self.train_moves]  # resume needs the same blocks

    def rank_blocks(self, seed, epoch, rank, world):
        order = np.random.default_rng([seed, epoch]).permutation(len(self.blocks))
        return order[rank::world]

    def steps_per_epoch(self, seed, epoch, world, boards_per_step):
        """Optimizer steps in an epoch (boards_per_step over all ranks): the rank with the fewest boards decides,
        so every rank takes the same steps."""
        n = min(sum(self.blocks[i][2] - self.blocks[i][1] for i in self.rank_blocks(seed, epoch, r, world))
                for r in range(world)) // (boards_per_step // world)
        if n == 0:
            raise SystemExit(f"epoch {epoch}: a rank has less than one step of boards")
        return n

    def stream(self, seed, epoch, rank, world, micro, start_micro, n_micro):
        """Micro-batches start_micro .. n_micro-1 of this rank's epoch, as chunks."""
        blocks = self.rank_blocks(seed, epoch, rank, world)
        ends = np.cumsum([self.blocks[i][2] - self.blocks[i][1] for i in blocks])
        pos = start_micro * micro  # board position in this rank's stream
        j = int(np.searchsorted(ends, pos, side="right"))
        carry, skip, done = None, pos - (ends[j - 1] if j else 0), start_micro
        while done < n_micro:
            b, s, e = self.blocks[blocks[j]]
            perm = np.random.default_rng([seed, epoch, int(blocks[j])]).permutation(e - s)
            block = {k: np.array(v) for k, v in slice_chunk(self.buckets[b], s, e).items()}  # one sequential read
            chunk = gather(block, perm[skip:])  # then permute in RAM
            skip, j = 0, j + 1
            chunk = chunk if carry is None else concat_chunks(carry, chunk)
            k = 0
            while k + micro <= len(chunk["tokens"]) and done < n_micro:
                yield slice_chunk(chunk, k, k + micro)
                k, done = k + micro, done + 1
            carry = slice_chunk(chunk, k, len(chunk["tokens"]))

    def val(self, n):
        d = self.buckets[self.holdout]
        return gather(d, np.arange(min(n, len(d["tokens"]))))


def prefetch(gen, depth=6):
    """Run a chunk generator in a thread; yields pinned tensors."""
    q = queue.Queue(depth)
    stop = object()

    def work():
        try:
            for c in gen:
                q.put(pin(c))
        except BaseException as e:  # surface loader errors in the training loop
            q.put(e)
        q.put(stop)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not stop:
        if isinstance(item, BaseException):
            raise item
        yield item


# ---------------------------------------------------------------------- loss and evals

def loss_terms(logits, win, buckets):
    target = encode.hl_gauss(win, buckets)
    ce = -(target * F.log_softmax(logits.float(), dim=-1)).sum(-1)
    entropy = -(target * target.clamp_min(1e-12).log()).sum(-1)
    return ce.mean(), (ce - entropy).mean()


# Optional move-choice losses (see "What didn't work" in the whitepaper): three opt-in changes, each off at 0 (the default).
RANK_TEMP = 0.02  # the rank arm's temperature on win% in [0, 1], for labels and model alike


def segment_log_softmax(x, bidx, nb):
    """log-softmax of x [M] within each board (bidx [M] in 0..nb-1)."""
    top = torch.full((nb,), -torch.inf, device=x.device, dtype=x.dtype).scatter_reduce(0, bidx, x.detach(), "amax")
    z = x - top[bidx]
    lse = torch.zeros(nb, device=x.device, dtype=x.dtype).index_add(0, bidx, z.exp()).log()
    return z - lse[bidx]


def top_weights(win, bidx, nb, temp):
    """Per-move weights exp(-(board's best win - win) / temp), rescaled so each board's weights average 1."""
    best = torch.full((nb,), -1.0, device=win.device, dtype=win.dtype).scatter_reduce(0, bidx, win, "amax")
    w = torch.exp(-(best[bidx] - win) / temp)
    total = torch.zeros(nb, device=win.device, dtype=w.dtype).index_add(0, bidx, w)
    count = torch.zeros(nb, device=win.device, dtype=w.dtype).index_add(0, bidx, torch.ones_like(w))
    return w * (count / total)[bidx]


def training_loss(logits, win, buckets, bidx=None, nb=0, centres=None, sv_logits=None, sv=None,
                  top_temp=0.0, rank_weight=0.0, sv_weight=0.0):
    """The loss the optimizer sees, its plain KL (logged as today) and the extra terms (for the log).
    All three flags at 0: exactly loss_terms. Otherwise
      top-weight (top_temp > 0)  the per-move cross-entropy is weighted by top_weights before the mean over moves;
      rank (rank_weight > 0)     + rank_weight × mean over boards of -sum_i p_i log q_i, with p = softmax(win / 0.02)
                                 and q = softmax(model expected win / 0.02) over the board's moves;
      state value (sv_weight > 0) + sv_weight × mean over boards of the HL-Gauss cross-entropy of sv_logits to sv."""
    if not (top_temp or rank_weight or sv_weight):
        loss, kl = loss_terms(logits, win, buckets)
        return loss, kl, {}
    target = encode.hl_gauss(win, buckets)
    logp = F.log_softmax(logits.float(), dim=-1)
    ce = -(target * logp).sum(-1)
    entropy = -(target * target.clamp_min(1e-12).log()).sum(-1)
    kl = (ce - entropy).mean()
    extra = {}
    if top_temp:
        loss = (top_weights(win, bidx, nb, top_temp) * ce).mean()
        extra["ce_weighted"] = loss.detach()
    else:
        loss = ce.mean()
    if rank_weight:
        expected = logp.exp() @ centres.to(logp.dtype)
        p = segment_log_softmax(win.to(logp.dtype) / RANK_TEMP, bidx, nb).exp()
        logq = segment_log_softmax(expected / RANK_TEMP, bidx, nb)
        rank = torch.zeros(nb, device=logq.device, dtype=logq.dtype).index_add(0, bidx, -p * logq).mean()
        loss = loss + rank_weight * rank
        extra["rank"] = rank.detach()
    if sv_weight:
        sv_ce = -(encode.hl_gauss(sv, buckets) * F.log_softmax(sv_logits.float(), dim=-1)).sum(-1).mean()
        loss = loss + sv_weight * sv_ce
        extra["sv_ce"] = sv_ce.detach()
    return loss, kl, extra


@torch.no_grad()
def evaluate_boards(net, chunk, batch, buckets, device, centres):
    """KL, action accuracy, |win err|, mean Kendall tau-b and random-move accuracy over a chunk's boards."""
    was_training = net.training
    net.eval()
    kl_sum = n_moves = correct = 0
    abs_err = random_acc = 0.0
    taus = []
    n = len(chunk["tokens"])
    for i in range(0, n, batch):
        tok, bidx, f, t, p, win, *_ = to_device(slice_chunk(chunk, i, min(i + batch, n)), device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = net(tok, bidx, f, t, p)
        _, kl = loss_terms(logits, win, buckets)
        kl_sum += kl.item() * len(win)
        n_moves += len(win)
        pred = F.softmax(logits.float(), -1) @ centres
        abs_err += (pred - win).abs().sum().item()
        nb = len(tok)
        best_pred = torch.full((nb,), -1.0, device=device).scatter_reduce(0, bidx, pred, "amax")
        best_true = torch.full((nb,), -1.0, device=device).scatter_reduce(0, bidx, win, "amax")
        index = torch.arange(len(pred), device=device)
        played = torch.full((nb,), len(pred), device=device).scatter_reduce(  # first highest value per board
            0, bidx, torch.where(pred == best_pred[bidx], index, len(pred)), "amin")
        correct += (win[played] >= best_true - 1e-9).sum().item()
        is_best = (win >= best_true[bidx] - 1e-9).float()
        counts = torch.zeros(nb, device=device).index_add_(0, bidx, torch.ones_like(win))
        random_acc += (torch.zeros(nb, device=device).index_add_(0, bidx, is_best) / counts).sum().item()
        bounds = np.concatenate([[0], np.cumsum(counts.long().cpu().numpy())])
        pc, wc = pred.cpu().numpy(), win.cpu().numpy()
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a > 1:
                taus.append(scipy.stats.kendalltau(pc[a:b], wc[a:b])[0])  # nan if all labels are equal
    net.train(was_training)
    return dict(kl=round(kl_sum / n_moves, 5), acc=round(correct / n, 4), win_err=round(abs_err / n_moves, 4),
                tau=round(float(np.nanmean(taus)), 4), random_acc=round(random_acc / n, 4))


# ---------------------------------------------------------------------- training

def lr_at(step, args):
    """WSD: warmup, constant, linear decay to final_lr × peak over the last `decay` of the steps."""
    decay_start = int(args.steps * (1 - args.decay))
    if step <= args.warmup_steps:
        return args.lr * step / max(1, args.warmup_steps)
    if step <= decay_start:
        return args.lr
    frac = (step - decay_start) / max(1, args.steps - decay_start)
    return args.lr * (1 - (1 - args.final_lr) * frac)


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["grouped", "pilot"], default="grouped")
    ap.add_argument("--data", default="data")
    ap.add_argument("--holdout", type=int, default=255, help="grouped: the bucket kept out of training")
    ap.add_argument("--block", type=int, default=65536, help="grouped: boards per shuffle block")
    ap.add_argument("--bag", default="data/chessbench/test/action_value_data.bag")
    ap.add_argument("--pilot", default="data/pilot.npz")
    ap.add_argument("--train-boards", type=int, default=1000, help="pilot: training boards")
    ap.add_argument("--val-boards", type=int, default=10000, help="pilot: 2,500 in v0")
    ap.add_argument("--test-boards", type=int, default=10000, help="grouped: ChessBench test boards per eval (0 = none)")
    ap.add_argument("--puzzles", type=int, default=1000, help="grouped: the first N DeepMind puzzles per eval (0 = none)")
    ap.add_argument("--positions", default="", help="optional JSONL of scored positions for validation")
    ap.add_argument("--arch", choices=["board", "permove"], default="board",
                    help="board: one pass scores every move; permove: one sequence per move (Stage 2 baseline)")
    ap.add_argument("--head", choices=["concat", "bilinear", "query"], default="concat", help="board: the move head")
    ap.add_argument("--query-layers", type=int, default=1, help="board --head query: blocks with move tokens")
    ap.add_argument("--bias", choices=["pair", "disp2d", "none"], default="pair", help="attention bias over the board")
    ap.add_argument("--keep", type=float, default=1 / 29.4,
                    help="permove: each labelled move is trained with this probability (default: ~1 move per board)")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn-mult", type=int, default=4)
    ap.add_argument("--buckets", type=int, default=64)
    ap.add_argument("--batch", type=int, default=1024, help="boards per optimizer step, over all ranks")
    ap.add_argument("--micro", type=int, default=0, help="boards per micro-batch per rank (default: the rank's share)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.01, help="warmup steps, or a fraction of --steps if < 1")
    ap.add_argument("--decay", type=float, default=0.2, help="last fraction of steps: linear decay")
    ap.add_argument("--final-lr", type=float, default=0.1, help="lr at the end, as a fraction of the peak")
    ap.add_argument("--wd", type=float, default=0.1, help="AdamW weight decay on Linear weights")
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay per step (0 = no EMA)")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--ckpt-minutes", type=float, default=60)
    ap.add_argument("--seed", type=int, default=0, help="init and data order")
    ap.add_argument("--split-seed", type=int, default=0, help="pilot: which game groups are validation")
    ap.add_argument("--device", default="cuda", help="cpu, cuda, cuda:N, 3090 or ti; with torchrun use --cards")
    ap.add_argument("--cards", default="", help="torchrun: one card name per rank, e.g. 3090,ti")
    ap.add_argument("--force", action="store_true", help="use the GPU even if it looks busy")
    ap.add_argument("--out", default="", help="run directory: log.jsonl, last.pt, decay-start.pt, final.pt")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt (a larger --steps extends the run)")
    ap.add_argument("--save", default="", help="also save the final weights here")
    ap.add_argument("--loss-top-weight", type=float, default=0.0, metavar="TEMP",
                    help="C3 top-weight arm: weight each move's loss by exp(-(best win - its win) / TEMP), averaging 1 "
                         "per board (plan: 0.10; 0 = off)")
    ap.add_argument("--loss-rank", type=float, default=0.0, metavar="W",
                    help=f"C3 rank arm: add W x a per-board cross-entropy between softmax(label win / {RANK_TEMP}) and "
                         f"softmax(model expected win / {RANK_TEMP}) (plan: 0.5; 0 = off)")
    ap.add_argument("--loss-state-value", type=float, default=0.0, metavar="W",
                    help="C3 state-value arm: a value head on the clock token, add W x its HL-Gauss loss on "
                         "data/grouped/bNNN.sv.npy (plan: 0.1; 0 = off)")
    args = ap.parse_args()
    args.warmup_steps = int(args.warmup * args.steps) if args.warmup < 1 else int(args.warmup)

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    cards = args.cards.split(",") if args.cards else [args.device]
    assert len(cards) == world, f"{len(cards)} cards for {world} ranks"
    device = gpu.device(cards[rank], force=args.force)
    global PIN
    PIN = device.type == "cuda"
    if world > 1:
        torch.distributed.init_process_group("nccl", device_id=torch.device("cuda", device.index or 0),
                                             timeout=datetime.timedelta(minutes=60))  # rank 0's evals take minutes
    main_rank = rank == 0
    say = (lambda *a: print(*a, flush=True)) if main_rank else (lambda *a: None)
    assert args.batch % world == 0, "--batch must split evenly over the ranks"
    micro = args.micro or args.batch // world
    assert (args.batch // world) % micro == 0, "the rank's share of --batch must be a multiple of --micro"
    accum = args.batch // world // micro
    assert not args.resume or args.out, "--resume needs --out"
    c3 = bool(args.loss_top_weight or args.loss_rank or args.loss_state_value)
    assert not c3 or args.arch == "board", "the C3 losses need --arch board (whole boards per batch)"
    assert not args.loss_state_value or args.source == "grouped", "--loss-state-value reads data/grouped/bNNN.sv.npy"
    assert min(args.loss_top_weight, args.loss_rank, args.loss_state_value) >= 0

    # data
    if main_rank and (args.source == "pilot" or args.test_boards) and (
            not os.path.exists(args.pilot) or int(np.load(args.pilot)["version"]) != PILOT_VERSION):
        build_pilot(args.bag, args.pilot)
    if world > 1:
        torch.distributed.barrier()  # the other ranks load the pilot only once rank 0 has built it
    if args.source == "pilot":
        d = dict(np.load(args.pilot))
        train_ids, val_ids = pilot_split(d, args)
        eval_sets = {"train": gather(d, train_ids[:2500]), "val": gather(d, val_ids)}
        say(f"pilot: {len(train_ids)} train / {len(val_ids)} val boards")
    else:
        data = Grouped(os.path.join(args.data, "grouped"), args.holdout, args.block, sv=bool(args.loss_state_value))
        eval_sets = {"val": data.val(args.val_boards)}
        if args.test_boards:
            p = dict(np.load(args.pilot))
            eval_sets["test"] = gather(p, np.sort(np.random.default_rng(0).choice(
                len(p["tokens"]), min(args.test_boards, len(p["tokens"])), replace=False)))
        say(f"grouped: {len(data.buckets)} buckets, {data.train_boards:,} train boards, {data.train_moves:,} moves "
            f"(holdout bucket {args.holdout}); {data.steps_per_epoch(args.seed, 0, world, args.batch):,} steps per epoch")

    # model and optimizer
    torch.manual_seed(args.seed)
    net = build_model(vars(args)).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    decay = [m.weight for m in net.modules() if isinstance(m, torch.nn.Linear)]  # by type, robust to wrappers
    other = [p for p in net.parameters() if not any(p is q for q in decay)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": other, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    ema_net = None
    if args.ema:
        ema_net = build_model(vars(args)).to(device).eval()
        ema_net.load_state_dict(net.state_dict())
        ema_net.requires_grad_(False)
    step = 0
    last = os.path.join(args.out, "last.pt")
    if args.resume:
        state = torch.load(last, map_location="cpu")
        same = ("source", "seed", "batch", "block", "holdout", "layers", "width", "heads", "ffn_mult", "buckets",
                "train_boards", "split_seed", "arch", "head", "query_layers", "bias", "keep",
                "loss_top_weight", "loss_rank", "loss_state_value")
        defaults = dict(arch="board", head="concat", query_layers=1, bias="pair", keep=1 / 29.4,  # pre-Stage-2 runs
                        loss_top_weight=0.0, loss_rank=0.0, loss_state_value=0.0)  # pre-C3 runs
        changed = [k for k in same if state["args"].get(k, defaults.get(k)) != getattr(args, k)]
        assert not changed, f"cannot resume with a different {changed}"
        assert state["world"] == world, f"saved with {state['world']} ranks: the data stream would differ"
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if ema_net is not None:
            assert state["ema"] is not None, "the checkpoint has no EMA weights (resume with --ema 0)"
            ema_net.load_state_dict(state["ema"])
        if args.source == "grouped":
            assert state["data"] == data.fingerprint, "the grouped data changed since the checkpoint"
        args.warmup_steps = state["args"]["warmup_steps"]  # an extension keeps the original warmup
        step = state["step"]
        old_decay = int(state["args"]["steps"] * (1 - state["args"]["decay"]))
        if step > old_decay and args.steps != state["args"]["steps"]:
            say("warning: resuming inside the decay with a new --steps; extend from decay-start.pt instead")
        say(f"resumed from {last} at step {step}")
    model = torch.nn.parallel.DistributedDataParallel(net, gradient_as_bucket_view=True) if world > 1 else net
    fwd = torch.compile(model) if args.compile and device.type == "cuda" else model
    centres = torch.tensor(encode.bucket_values(args.buckets), dtype=torch.float32, device=device)
    name = "PerMoveNet" if args.arch == "permove" else f"BoardNet ({args.head} head)"
    say(f"{name} {args.layers}x{args.width}, {args.bias} bias: {n_params / 1e6:.2f}M params; {world} rank(s), "
        f"{args.batch} boards per step = {accum} x {micro} per rank; {args.steps} steps")
    if c3:
        say(f"C3 loss: top-weight temp {args.loss_top_weight}, rank weight {args.loss_rank} (temp {RANK_TEMP}), "
            f"state-value weight {args.loss_state_value}")
    log = None
    if main_rank and args.out:
        if not args.resume and os.path.exists(os.path.join(args.out, "log.jsonl")):
            raise SystemExit(f"{args.out} already has a run (use --resume, or another --out)")
        os.makedirs(args.out, exist_ok=True)
        log = open(os.path.join(args.out, "log.jsonl"), "a")

    def emit(row):
        say(json.dumps(row))
        if log:
            log.write(json.dumps(row) + "\n")
            log.flush()

    def checkpoint(path):
        if main_rank and args.out:
            save_atomic({"args": vars(args), "world": world, "step": step,
                         "data": data.fingerprint if args.source == "grouped" else None, "model": net.state_dict(),
                         "opt": opt.state_dict(), "ema": None if ema_net is None else ema_net.state_dict()}, path)

    def batches(first_step):
        """Micro-batches from optimizer step first_step + 1 on, as pinned tensors."""
        if args.source == "pilot":
            rng = np.random.default_rng([args.seed, rank, first_step])
            while True:
                yield pin(gather(d, rng.choice(train_ids, size=min(micro, len(train_ids)), replace=False)))
        epoch, within = 0, first_step
        while within >= (n := data.steps_per_epoch(args.seed, epoch, world, args.batch)):
            epoch, within = epoch + 1, within - n
        while True:
            yield from prefetch(data.stream(args.seed, epoch, rank, world, micro, within * accum, n * accum))
            epoch, within = epoch + 1, 0
            n = data.steps_per_epoch(args.seed, epoch, world, args.batch)

    stream = batches(step)
    decay_start = int(args.steps * (1 - args.decay))
    epoch_steps = data.steps_per_epoch(args.seed, 0, world, args.batch) if args.source == "grouped" else 0
    t_log = t_ckpt = time.time()
    sums = defaultdict(float)
    while step < args.steps:
        step += 1
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr
        for k in range(accum):
            tok, bidx, f, t, p, win, *sv = to_device(next(stream), device)
            if args.arch == "permove":  # independent records, as DeepMind's: each move kept with probability --keep
                gen = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + rank * 7919 + step * 64 + k)
                keep = torch.rand(len(bidx), generator=gen, device=device) < args.keep  # a pure function of the step
                keep[0] |= ~keep.any()  # never an empty micro-batch (no host sync)
                bidx, f, t, p, win = (x[keep] for x in (bidx, f, t, p, win))
            if args.compile:
                for x in (bidx, f, t, p):
                    torch._dynamo.mark_dynamic(x, 0)  # the move count changes every batch
            sync = world > 1 and k < accum - 1
            with model.no_sync() if sync else contextlib.nullcontext(), \
                    torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if args.loss_state_value:
                    logits, sv_logits = fwd(tok, bidx, f, t, p, return_sv=True)
                else:
                    logits, sv_logits = fwd(tok, bidx, f, t, p), None
            if c3:
                loss, kl, extra = training_loss(logits, win, args.buckets, bidx, len(tok), centres, sv_logits,
                                                sv[0] if sv else None, args.loss_top_weight, args.loss_rank,
                                                args.loss_state_value)
                for key, v in extra.items():
                    sums[key] += v
                sums["loss"] += loss.detach()
            else:  # exactly as before C3
                loss, kl = loss_terms(logits, win, args.buckets)
            (loss / accum).backward()
            sums["kl"] += kl.detach()
            sums["boards"] += len(tok)
            sums["moves"] += len(win)
        gnorm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if ema_net is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema_net.parameters()), list(net.parameters()), 1 - args.ema)
        sums["gnorm"] += gnorm.detach()
        sums["n"] += 1

        if step % args.log_every == 0 or step == args.steps:
            dt = time.time() - t_log
            row = {"step": step, "lr": lr, "kl": round(float(sums["kl"]) / (sums["n"] * accum), 5),
                   "gnorm": round(float(sums["gnorm"]) / sums["n"], 3),
                   "boards_per_s": round(sums["boards"] * world / dt), "labels_per_s": round(sums["moves"] * world / dt),
                   "boards_seen": step * args.batch, "min": round(dt / 60, 2)}
            for key in ("loss", "ce_weighted", "rank", "sv_ce"):  # C3 runs only
                if key in sums:
                    row[key] = round(float(sums[key]) / (sums["n"] * accum), 5)
            if epoch_steps:
                row["epoch"] = round(step / epoch_steps, 4)
                row["unique_boards"] = min(step, epoch_steps) * args.batch  # each epoch covers every block once
            if device.type == "cuda":
                row["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            emit(row)
            sums.clear()
            t_log = time.time()
        if step == decay_start and args.out:
            checkpoint(os.path.join(args.out, "decay-start.pt"))
        if step % args.eval_every == 0 or step == args.steps:
            if main_rank:
                t0 = time.time()
                eval_net = net if ema_net is None else ema_net
                eb = args.batch if args.arch == "board" else max(1, args.batch // 32)  # permove: ~30 sequences a board
                res = {k: evaluate_boards(eval_net, c, eb, args.buckets, device, centres) for k, c in eval_sets.items()}
                if ema_net is not None:
                    res["val_raw"] = evaluate_boards(net, eval_sets["val"], eb, args.buckets, device, centres)
                if args.source == "grouped":
                    engine = evaluate.BoardEngine(eval_net, device, args.buckets)
                    if args.puzzles:
                        res["puzzles"] = evaluate.puzzles(engine, argparse.Namespace(data=args.data, limit=args.puzzles))
                    if args.positions:
                        res["table_loss"], res["table_exact"] = (round(x, 4) for x in evaluate.table_quick(engine, args.positions))
                    net.train()
                emit({"step": step, "eval": res, "eval_min": round((time.time() - t0) / 60, 2)})
                t_log += time.time() - t0  # evals don't count against throughput
            if world > 1:
                torch.distributed.barrier()
        if args.out and (time.time() - t_ckpt > 60 * args.ckpt_minutes or step == args.steps):
            checkpoint(last)
            t_ckpt = time.time()
    if args.out:
        checkpoint(os.path.join(args.out, "final.pt"))
    if args.save and main_rank:
        torch.save({"args": vars(args), "state_dict": net.state_dict(),
                    "ema": None if ema_net is None else ema_net.state_dict()}, args.save)
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
