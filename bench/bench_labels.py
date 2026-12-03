#!/usr/bin/env python3
"""Measure Stockfish labelling speed, and how close cheaper labels come to ChessBench's.

Takes --positions boards, sampled with a fixed seed, from the ChessBench test
action-value file (Stockfish 16, 50 ms per move, every legal move),
labels them with each method below, and reports seconds per position per engine,
labelled moves per second per engine, and agreement with the ChessBench labels:

  regret   ChessBench win% of ChessBench's best move minus ChessBench win% of the
           method's best move (0 = same quality of best move), in win% points
  top1     the method's best move is one of ChessBench's best (ties allowed)
  mae      mean absolute win% difference over all legal moves (all-move methods)

Methods (single-thread engines, hash cleared before each position):

  multipv-d12  one search, multipv = all legal moves, depth 12 (chess-qwen's score_all_moves.py)
  multipv-d8   the same at depth 8
  root-t50ms   each legal move searched on its own (searchmoves), 50 ms: DeepMind's exact
               method, but Stockfish 19 here vs their 16, so its disagreement is the
               baseline noise (version + timing) for the other rows
  root-n50k    the same with a 50k-node limit (reproducible) instead of 50 ms
  root-n10k    the same, 10k nodes
  sv-n50k      one 50k-node search of the position: a state value and a best move (1 label)

Win% uses the Lichess formula DeepMind uses; a forced mate counts as 100% / 0%.
Depth-limited searches are capped at 30 s (Stockfish 19 sometimes never answers at
a depth limit, see chess-qwen's score_all_moves.py); a capped position is dropped.

    python bench_labels.py data/test/action_value_data.bag --workers 2 --out labels.jsonl
"""
import argparse
import collections
import json
import math
import os
import random
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine

METHODS = {
    "multipv-d12": ("multipv", chess.engine.Limit(depth=12, time=30)),
    "multipv-d8": ("multipv", chess.engine.Limit(depth=8, time=30)),
    "root-t50ms": ("root", chess.engine.Limit(time=0.05)),
    "root-n50k": ("root", chess.engine.Limit(nodes=50_000)),
    "root-n10k": ("root", chess.engine.Limit(nodes=10_000)),
    "sv-n50k": ("sv", chess.engine.Limit(nodes=50_000)),
}


def read_bag(path):
    """Records of a ChessBench .bag file (format of searchless_chess/src/bagz.py, uncompressed)."""
    data = open(path, "rb").read()
    (index_start,) = struct.unpack("<Q", data[-8:])
    n = (len(data) - index_start) // 8
    start = 0
    for end in struct.unpack(f"<{n}q", data[index_start:index_start + 8 * n]):
        yield data[start:end]
        start = end


def varint(b, i):
    shift = value = 0
    while True:
        c = b[i]
        i += 1
        value |= (c & 0x7F) << shift
        shift += 7
        if not c & 0x80:
            return value, i


def decode_action_value(rec):
    """Beam TupleCoder(StrUtf8, StrUtf8, Float): length-prefixed fen and move, big-endian double."""
    out, i = [], 0
    for _ in range(2):
        n, i = varint(rec, i)
        out.append(rec[i:i + n].decode())
        i += n
    out.append(struct.unpack(">d", rec[i:i + 8])[0])
    return out


def win_prob(score):
    """PovScore for the side to move -> win probability in [0, 1]."""
    if score.is_mate():
        return 1.0 if score.mate() > 0 else 0.0
    return 0.5 + 0.5 * (2 / (1 + math.exp(-0.00368208 * score.score())) - 1)


def label(engine, fen, kind, limit):
    """{uci: win%} for every legal move (multipv, root) or just the best move (sv)."""
    board = chess.Board(fen)
    game = object()  # a new game id makes python-chess send ucinewgame: cleared hash
    if kind == "multipv":
        start = time.time()
        infos = engine.analyse(board, limit, multipv=board.legal_moves.count(), game=game)
        if time.time() - start >= 0.95 * limit.time:
            return None  # hit the time cap: not a depth-limited label
        return {info["pv"][0].uci(): win_prob(info["score"].pov(board.turn)) for info in infos if info.get("pv")}
    if kind == "root":
        out = {}
        for move in board.legal_moves:
            info = engine.analyse(board, limit, root_moves=[move], game=game)
            out[move.uci()] = win_prob(info["score"].pov(board.turn))
        return out
    info = engine.analyse(board, limit, game=game)
    return {info["pv"][0].uci(): win_prob(info["score"].pov(board.turn))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", help="ChessBench test action_value_data.bag")
    ap.add_argument("--positions", type=int, default=100)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--workers", type=int, default=2, help="single-thread engines in parallel")
    ap.add_argument("--stockfish", default=os.environ.get("STOCKFISH", "stockfish"))
    ap.add_argument("--hash-mb", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    by_fen = collections.defaultdict(dict)
    for rec in read_bag(args.bag):
        fen, move, wp = decode_action_value(rec)
        by_fen[fen][move] = wp
    positions = []
    fens = list(by_fen)
    random.Random(0).shuffle(fens)  # file order favours boards with many moves
    for fen in fens:
        moves = by_fen[fen]
        legal = {m.uci() for m in chess.Board(fen).legal_moves}
        if set(moves) == legal and len(moves) > 1:
            positions.append((fen, moves))
        if len(positions) == args.positions:
            break
    avg_moves = sum(len(m) for _, m in positions) / len(positions)
    print(f"{len(positions)} positions, {avg_moves:.1f} legal moves on average", flush=True)

    local, engines, lock = threading.local(), [], threading.Lock()

    def engine():
        if getattr(local, "engine", None) is None:
            local.engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)
            local.engine.configure({"Threads": 1, "Hash": args.hash_mb})
            with lock:
                engines.append(local.engine)
        return local.engine

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool, open(args.out, "a", encoding="utf-8") as fp:
            # Start every engine (loading the network) before any timing.
            warm = chess.engine.Limit(nodes=1000)
            list(pool.map(lambda p: engine().analyse(chess.Board(p[0]), warm), positions[:args.workers * 4]))
            for name in args.methods.split(","):
                kind, limit = METHODS[name]
                start = time.time()
                labels = list(pool.map(lambda p: label(engine(), p[0], kind, limit), positions))
                took = time.time() - start
                regret, top1, mae, missing, capped = [], 0, [], 0, 0
                for (fen, ref), got in zip(positions, labels):
                    if got is None:
                        capped += 1
                        continue
                    best_ref = max(ref.values())
                    mine = max(got, key=got.get)
                    regret.append(best_ref - ref[mine])
                    top1 += ref[mine] >= best_ref - 1e-9
                    if kind != "sv":
                        both = [m for m in ref if m in got]
                        missing += len(ref) - len(both)
                        mae.append(sum(abs(got[m] - ref[m]) for m in both) / len(both))
                if not regret:
                    print(json.dumps({"method": name, "capped": capped, "error": "every position capped"}), flush=True)
                    continue
                n_labels = len(positions) if kind == "sv" else sum(len(r) for _, r in positions)
                sec_per_pos = took * args.workers / len(positions)  # per engine
                row = {
                    "method": name, "positions": len(positions), "workers": args.workers,
                    "sec_per_position_per_engine": round(sec_per_pos, 3),
                    "labels_per_s_per_engine": round(n_labels / took / args.workers, 1),
                    "regret_winpct": round(100 * sum(regret) / len(regret), 2),
                    "top1": round(top1 / len(regret), 3),
                    "mae_winpct": round(100 * sum(mae) / len(mae), 2) if mae else None,
                    "moves_missing": missing,
                    "capped": capped,
                }
                print(json.dumps(row), flush=True)
                fp.write(json.dumps(row) + "\n")
    finally:
        for e in engines:
            e.quit()


if __name__ == "__main__":
    main()
