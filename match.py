#!/usr/bin/env python3
"""Clock-free matches between two players.

Each player is "<checkpoint>[:<spec>]", spec as in engine.py (default 1ply), e.g.
dist/glance-60m.pt:2ply+won or data/checkpoints/9M.pt. Openings come from
DeepMind's eco_openings.pgn (a fixed sample, --seed); each is played with both colours.
A game ends on mate, stalemate, insufficient material, an actual threefold repetition,
the fifty-move rule, or --max-plies (default 400), where depth-12 Stockfish judges at
+-3 pawns. Nothing in a game depends on time or CPU load.

Output: W/D/L for A, the Elo difference A - B with a standard error, and the draws
where one side was >= 5 points of material up at the end (thrown-away wins).

    .venv/bin/python match.py dist/glance-60m.pt:2ply dist/glance-60m.pt:1ply \
        --openings 100 --workers 4 --save logs/match-10x320-2ply-vs-1ply.jsonl
"""
import argparse
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import chess
import chess.engine
import numpy as np
import torch

from engine import Player
from play import STOCKFISH, final_outcome, judge, openings, safe

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
_players = None  # per worker: {"a": Player, "b": Player}


def split(name):
    ckpt, _, spec = name.partition(":")
    return ckpt, spec or "1ply"


def _init(a, b, device, threads):
    global _players
    torch.set_num_threads(threads)
    from evaluate import load_engine
    nets, _players = {}, {}
    for key, name in (("a", a), ("b", b)):
        ckpt, spec = split(name)
        if ckpt not in nets:  # same network, two specs: load it once
            nets[ckpt] = load_engine(ckpt, torch.device(device))
        _players[key] = Player(nets[ckpt], spec)


def material(board, color):
    return sum(v * len(board.pieces(p, color)) for p, v in VALUES.items())


@safe
def play_game(job):
    opening, a_white, max_plies = job
    board = chess.Board()
    for uci in opening:
        board.push_uci(uci)
    a_color = chess.WHITE if a_white else chess.BLACK
    times = {"a": [], "b": []}
    while not board.is_game_over() and not board.is_repetition(3) and board.halfmove_clock < 100 \
            and board.ply() < max_plies:
        key = "a" if board.turn == a_color else "b"
        t = time.perf_counter()
        move = _players[key].play(board)[0]
        times[key].append(time.perf_counter() - t)
        board.push(move)
    outcome = final_outcome(board)
    if outcome:
        result = "draw" if outcome.winner is None else "win" if outcome.winner == a_color else "loss"
        how = outcome.termination.name.lower()
    else:
        with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as sf:
            sf.configure({"Threads": 1, "Hash": 64})
            result, how = judge(sf, board, a_color)
    return {"a_white": a_white, "result": result, "how": how, "plies": board.ply(),
            "material_a": material(board, a_color), "material_b": material(board, not a_color),
            "sec_per_move_a": float(np.mean(times["a"])) if times["a"] else None,
            "sec_per_move_b": float(np.mean(times["b"])) if times["b"] else None,
            "opening": opening, "moves": [m.uci() for m in board.move_stack]}


def elo_diff(scores):
    """Elo of A - B from per-game scores (1, 0.5, 0), with a standard error by the delta method."""
    s = np.asarray(scores, dtype=float)
    m = s.mean()
    if m in (0.0, 1.0):
        return None, None
    elo = -400 * math.log10(1 / m - 1)
    se = s.std(ddof=1) / math.sqrt(len(s)) * 400 / (math.log(10) * m * (1 - m))
    return elo, se


def summary(games, a, b):
    t = {r: sum(g["result"] == r for g in games) for r in ("win", "draw", "loss")}
    elo, se = elo_diff([{"win": 1, "draw": 0.5, "loss": 0}[g["result"]] for g in games])
    up_a = sum(g["result"] == "draw" and g["material_a"] - g["material_b"] >= 5 for g in games)
    up_b = sum(g["result"] == "draw" and g["material_b"] - g["material_a"] >= 5 for g in games)
    spm = lambda k: np.mean([g[k] for g in games if g[k] is not None])
    lines = [f"A = {a}", f"B = {b}",
             f"RESULT A: {t['win']} W / {t['draw']} D / {t['loss']} L in {len(games)} games, "
             + (f"Elo A - B {elo:+.0f} +- {se:.0f}" if elo is not None else "Elo unbounded"),
             f"draws with A >= 5 points up: {up_a}; with B >= 5 points up: {up_b}",
             f"seconds per move: A {spm('sec_per_move_a'):.3f}, B {spm('sec_per_move_b'):.3f}",
             "endings: " + ", ".join(f"{k} {v}" for k, v in sorted(
                 {h: sum(g['how'].split(' ')[0] == h for g in games)
                  for h in {g['how'].split(' ')[0] for g in games}}.items()))]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--openings", type=int, default=100, help="each played with both colours")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    ap.add_argument("--device", default="cpu", help="cpu, cuda, cuda:N, 3090 or ti")
    ap.add_argument("--data", default="data")
    ap.add_argument("--save", required=True)
    args = ap.parse_args()
    device = "cpu"
    if args.device != "cpu":
        import gpu
        device = str(gpu.device(args.device))
    book = openings(os.path.join(args.data, "chessbench", "eco_openings.pgn"), args.openings, args.seed)
    jobs = [(o, w, args.max_plies) for o in book for w in (True, False)]
    ctx = multiprocessing.get_context("spawn")
    games = []
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init,
                             initargs=(args.a, args.b, device, args.threads)) as pool, \
            open(args.save, "w", encoding="utf-8") as out:
        out.write(json.dumps({"a": args.a, "b": args.b, "openings": args.openings, "seed": args.seed,
                              "max_plies": args.max_plies}) + "\n")
        for g in pool.map(play_game, jobs):
            out.write(json.dumps(g) + "\n")
            out.flush()
            if "error" in g:
                print(f"game failed: {g['error']}", flush=True)
            else:
                games.append(g)
    if not games:
        raise SystemExit("every game failed")
    text = summary(games, args.a, args.b)
    print(text)
    with open(args.save[:-6] + ".txt" if args.save.endswith(".jsonl") else args.save + ".txt", "w") as fp:
        fp.write(text + "\n")


if __name__ == "__main__":
    main()
