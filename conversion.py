#!/usr/bin/env python3
"""Conversion suite: can a player win positions it is clearly winning?

build   From game logs (play.py gauntlet / match.py jsonl), take positions with the
        logged model to move where depth-12 Stockfish says it is >= +5 pawns (mates
        included), at most two per game, spread over game phases (non-pawn material).
        Writes bench/conversion-positions.jsonl.
run     Each position is played out by the player against full-strength Stockfish at a
        fixed node count (default 100k per move, so CPU load cannot change it), until
        mate, stalemate, insufficient material, threefold, fifty moves, or --max-plies
        more plies (then depth-12 Stockfish judges at +-3 pawns). Reports W/D/L.

    .venv/bin/python conversion.py build --logs ../chess-model/logs/gauntlet-s2-*.jsonl
    .venv/bin/python conversion.py run --player dist/glance-60m.pt:1ply+won --workers 6 \
        --save logs/conv-10x320-won.jsonl
"""
import argparse
import collections
import json
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor

import chess
import chess.engine
import torch

from play import STOCKFISH, cp_for, final_outcome, judge, safe

SUITE = "bench/conversion-positions.jsonl"
_player = None


def phase(board):
    """Non-pawn material of both sides (Q 9, R 5, B/N 3): 0 = pawn ending, 62 = all pieces."""
    v = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    return sum(n * len(board.pieces(p, c)) for p, n in v.items() for c in chess.COLORS)


def build(args):
    sf = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    sf.configure({"Threads": 1, "Hash": 64})
    rng = random.Random(args.seed)
    found, seen = [], set()
    vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    mat = lambda b, c: sum(n * len(b.pieces(p, c)) for p, n in vals.items())
    try:
        for path in args.logs:
            for line in open(path, encoding="utf-8"):
                g = json.loads(line)
                if "moves" not in g:
                    continue
                white = g.get("model_white", g.get("a_white"))
                color = chess.WHITE if white else chess.BLACK
                board, plies = chess.Board(), []
                for i, uci in enumerate(g["moves"]):
                    if board.turn == color and i >= 20 and mat(board, color) - mat(board, not color) >= 3:
                        plies.append(board.copy(stack=False))
                    board.push_uci(uci)
                rng.shuffle(plies)
                taken = 0
                for b in plies[:6]:  # a few tries per game, Stockfish confirms
                    key = b.board_fen()
                    if key in seen or b.is_game_over():
                        continue
                    cp = cp_for(sf.analyse(b, chess.engine.Limit(depth=12)), color)
                    if cp >= 500:
                        seen.add(key)
                        found.append({"fen": b.fen(), "cp": cp, "phase": phase(b), "source": path.split("/")[-1]})
                        taken += 1
                        if taken == 2:
                            break
    finally:
        sf.quit()
    # spread over phases: round-robin over phase bands until n positions
    bands = collections.defaultdict(list)
    for p in found:
        bands[min(p["phase"] // 10, 5)].append(p)
    for v in bands.values():
        rng.shuffle(v)
    out = []
    while len(out) < args.n and any(bands.values()):
        for k in sorted(bands):
            if bands[k] and len(out) < args.n:
                out.append(bands[k].pop())
    with open(args.suite, "w", encoding="utf-8") as fp:
        for p in out:
            fp.write(json.dumps(p) + "\n")
    print(f"{len(found)} candidate positions, {len(out)} written to {args.suite}; by phase band: "
          + ", ".join(f"{k * 10}+: {sum(min(p['phase'] // 10, 5) == k for p in out)}" for k in range(6)))


def _init(name, threads):
    global _player
    torch.set_num_threads(threads)
    from engine import Player
    ckpt, _, spec = name.partition(":")
    _player = Player.load(ckpt, spec or "1ply", torch.device("cpu"))


@safe
def play_out(job):
    fen, nodes, max_plies = job
    board = chess.Board(fen)
    color, start = board.turn, board.ply()
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as sf:
        sf.configure({"Threads": 1, "Hash": 16})
        while not board.is_game_over() and not board.is_repetition(3) and board.halfmove_clock < 100 \
                and board.ply() - start < max_plies:
            if board.turn == color:
                board.push(_player.play(board)[0])
            else:
                board.push(sf.play(board, chess.engine.Limit(nodes=nodes)).move)
        outcome = final_outcome(board)
        if outcome:
            result = "draw" if outcome.winner is None else "win" if outcome.winner == color else "loss"
            how = outcome.termination.name.lower()
        else:
            sf.configure({"Hash": 64})
            result, how = judge(sf, board, color)
    return {"fen": fen, "result": result, "how": how, "plies": board.ply() - start,
            "moves": [m.uci() for m in board.move_stack]}


def run(args):
    suite = [json.loads(l) for l in open(args.suite, encoding="utf-8")]
    jobs = [(p["fen"], args.nodes, args.max_plies) for p in suite[: args.limit or None]]
    ctx = multiprocessing.get_context("spawn")
    games = []
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init, initargs=(args.player, args.threads)) as pool, \
            open(args.save, "w", encoding="utf-8") as out:
        for g in pool.map(play_out, jobs):
            out.write(json.dumps(g) + "\n")
            out.flush()
            if "error" in g:
                print("failed:", g["error"], flush=True)
            else:
                games.append(g)
    if not games:
        raise SystemExit("every game failed")
    t = collections.Counter(g["result"] for g in games)
    hows = collections.Counter(g["how"].split(" ")[0] for g in games if g["result"] == "draw")
    print(f"{args.player}: {t['win']} W / {t['draw']} D / {t['loss']} L of {len(games)} "
          f"({100 * t['win'] / len(games):.1f}% converted); draws by " + ", ".join(f"{k} {v}" for k, v in hows.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--logs", nargs="+")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suite", default=SUITE)
    ap.add_argument("--player")
    ap.add_argument("--nodes", type=int, default=100_000)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--save")
    args = ap.parse_args()
    build(args) if args.cmd == "build" else run(args)


if __name__ == "__main__":
    main()
