#!/usr/bin/env python3
"""CPU s/move of players (default: the selective 3-ply ones; --specs) against a reference, on one pinned core.

The question: can 3plyK / blend3plyK be served inside hchess's ~1 s/move budget? Run pinned:

    taskset -c 3 python bench/time_players.py \
        --ckpt dist/glance-60m.pt \
        --games logs/match-14x512-1e19-blend8+won-vs-dm136M.jsonl

Positions: 10 real game positions from an existing match log (game i at ply 20 + 8*i, history
kept so repetition rules see it), never invented. Each spec plays one warmup move (position 0,
discarded), then the 10 positions; specs are interleaved per position so load drift on a busy
host hits all of them alike. The ratio to blend8+won (same process, same positions) is the
number to read on a loaded box; the absolute s/move are that box's figures.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import chess
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import Player  # noqa: E402
from evaluate import load_engine  # noqa: E402

SPECS = ("blend8+won", "3ply3+won", "blend3ply3+won", "blend3ply5+won")


class Counting:
    """Wraps an engine; counts boards sent to the network (one per values(), len per values_many())."""

    def __init__(self, engine):
        self.engine, self.boards, self.calls = engine, 0, 0

    def values(self, board):
        self.boards, self.calls = self.boards + 1, self.calls + 1
        return self.engine.values(board)

    def values_many(self, boards):
        self.boards, self.calls = self.boards + len(boards), self.calls + 1
        return self.engine.values_many(boards)


def positions(path, n):
    out = []
    with open(path) as f:
        rows = [json.loads(line) for line in f][1:]  # row 0 is the match header
    for i, row in enumerate(rows):
        if len(out) == n:
            break
        ply = 20 + 8 * len(out)
        if len(row["moves"]) <= ply:
            continue
        board = chess.Board()
        for m in row["moves"][:ply]:
            board.push(chess.Move.from_uci(m))
        if not board.is_game_over(claim_draw=True):
            out.append((i, ply, board))
    if len(out) < n:
        raise SystemExit(f"only {len(out)} usable positions in {path}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="dist/glance-60m.pt")
    ap.add_argument("--games", default="logs/match-14x512-1e19-blend8+won-vs-dm136M.jsonl")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--specs", default=",".join(SPECS), help="comma-separated; the first is the reference")
    args = ap.parse_args()
    specs = tuple(args.specs.split(","))
    ref_spec = specs[0]

    torch.set_num_threads(args.threads)
    print(f"host: {subprocess.run(['uptime'], capture_output=True, text=True).stdout.strip()}")
    print(f"nproc: {os.cpu_count()} (os.cpu_count); affinity: {sorted(os.sched_getaffinity(0))}; "
          f"torch threads: {torch.get_num_threads()}")
    print(f"ckpt: {os.path.abspath(args.ckpt)}")
    print(f"games: {os.path.abspath(args.games)}")
    pos = positions(args.games, args.n)
    print("positions (game row, ply, legal moves, fen):")
    for g, ply, b in pos:
        print(f"  {g:3d} {ply:3d} {b.legal_moves.count():3d}  {b.fen()}")

    engine = Counting(load_engine(args.ckpt, torch.device("cpu")))
    players = {s: Player(engine, s) for s in specs}
    secs = {s: [] for s in specs}
    boards = {s: [] for s in specs}
    calls = {s: [] for s in specs}
    for s in specs:  # warmup, discarded
        players[s].play(pos[0][2].copy())
    for _, _, b in pos:
        for s in specs:
            board = b.copy()
            engine.boards = engine.calls = 0
            t = time.perf_counter()
            players[s].play(board)
            secs[s].append(time.perf_counter() - t)
            boards[s].append(engine.boards)
            calls[s].append(engine.calls)

    ref = statistics.mean(secs[ref_spec])
    print(f"\n{'spec':16s} {'mean s':>8s} {'median s':>9s} {'max s':>7s} {'boards/mv':>10s} "
          f"{'net calls':>9s} {'x ref (mean)':>16s} {'x ref (median of per-pos)':>29s}")
    for s in specs:
        per = statistics.median(a / r for a, r in zip(secs[s], secs[ref_spec]))
        print(f"{s:16s} {statistics.mean(secs[s]):8.3f} {statistics.median(secs[s]):9.3f} "
              f"{max(secs[s]):7.3f} {statistics.mean(boards[s]):10.1f} {statistics.mean(calls[s]):9.1f} "
              f"{statistics.mean(secs[s]) / ref:16.2f} {per:29.2f}")
    print(f"\nhost after: {subprocess.run(['uptime'], capture_output=True, text=True).stdout.strip()}")
    print("absolute s/move are loaded-box figures (another job on the host); read the ratio to the reference (first spec).")


if __name__ == "__main__":
    main()
