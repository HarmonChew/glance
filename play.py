#!/usr/bin/env python3
"""Games for a model (engine-free: it only values legal moves; Stockfish is the
opponent and the judge, never the model's helper).

match     chess-qwen's play_match.py rules exactly, so the W/D/L rows compare: N games
          vs a random mover or Stockfish Skill Level L at 0.05 s a move, from the start
          position, alternating colours, --max-plies 120; an unfinished game is judged
          at depth 12 (±3 pawns = a win); each model move's loss is measured at depth 12.
gauntlet  vs Stockfish with UCI_LimitStrength at each --elo level, Stockfish on a 60+0.6
          clock (UCI_Elo is calibrated there; it is a setting, not a measured rating).
          Openings from DeepMind's eco_openings.pgn, each played once with each colour;
          games run to the end (rules incl. threefold / 50-move claims) or --max-plies,
          where depth-12 Stockfish judges at ±3 pawns. Elo: maximum likelihood over all
          games against the nominal levels, with a standard error.

    .venv/bin/python play.py match --ckpt data/checkpoints/9M.pt --opponent stockfish --device cpu
    .venv/bin/python play.py gauntlet --ckpt data/checkpoints/9M.pt --elo 1320,1600,1900 --openings 25 --workers 4
"""
import argparse
import functools
import json
import math
import multiprocessing
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

import gpu
from evaluate import LOSS_CAP, MATE_SCORE, load_engine

STOCKFISH = os.environ.get("STOCKFISH", "stockfish")
JUDGE = 300

_engine = None  # one model per worker process


def _init_worker(ckpt, device, player="1ply"):
    global _engine
    torch.set_num_threads(2)
    _engine = load_engine(ckpt, torch.device(device))  # DeepMind's or ours
    if player != "1ply":  # engine.py rules / search (gauntlet only: match keeps chess-qwen's bare play)
        from engine import Player
        _engine = Player(_engine, player)


def cp_for(info, color):
    return info["score"].pov(color).score(mate_score=MATE_SCORE)


def judge(sf, board, color):
    cp = cp_for(sf.analyse(board, chess.engine.Limit(depth=12)), color)
    return ("win" if cp >= JUDGE else "loss" if cp <= -JUDGE else "draw"), f"adjudicated at {cp / 100:+.1f}"


def safe(fn):
    """One failed game (e.g. a Stockfish crash) is recorded, not fatal to the run."""
    @functools.wraps(fn)
    def run(job):
        try:
            return fn(job)
        except Exception as e:
            return {"job": repr(job)[:200], "error": repr(e)}
    return run


@safe
def play_match_game(job):
    """One game under chess-qwen play_match.py rules (no repetition patch, as chess-qwen's models had none)."""
    g, opponent, skill, max_plies, seed = job
    rng = random.Random(seed * 1_000_003 + g)
    model_color = chess.WHITE if g % 2 == 0 else chess.BLACK
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as judge_sf, \
            chess.engine.SimpleEngine.popen_uci(STOCKFISH) as opp_sf:
        judge_sf.configure({"Threads": 1, "Hash": 64})
        opp_sf.configure({"Threads": 1, "Hash": 16, "Skill Level": skill})
        opp = opp_sf if opponent == "stockfish" else None
        board, losses = chess.Board(), []
        while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
            if board.turn == model_color:
                move = _engine.play(board, patch=False)[0]
                best = cp_for(judge_sf.analyse(board, chess.engine.Limit(depth=12)), model_color)
                board.push(move)
                after = cp_for(judge_sf.analyse(board, chess.engine.Limit(depth=12)), model_color)
                losses.append(min(LOSS_CAP, max(0, best - after)))
            elif opp:
                board.push(opp.play(board, chess.engine.Limit(time=0.05)).move)
            else:
                board.push(rng.choice(list(board.legal_moves)))
        outcome = board.outcome(claim_draw=True)
        if outcome:
            result = "draw" if outcome.winner is None else "win" if outcome.winner == model_color else "loss"
            how = outcome.termination.name.lower()
        else:
            result, how = judge(judge_sf, board, model_color)
    return {"game": g + 1, "model_white": model_color == chess.WHITE, "result": result, "how": how,
            "plies": board.ply(), "losses": losses, "illegal": 0, "moves": [m.uci() for m in board.move_stack]}


@safe
def play_gauntlet_game(job):
    """One game vs Stockfish UCI_Elo from an opening, Stockfish on a 60+0.6 clock. A game ends
    only on mate, stalemate, insufficient material, an actual threefold repetition or the
    fifty-move rule (as DeepMind's tournament), never on a mere right to claim a draw."""
    elo, opening, model_white, max_plies = job
    model_color = chess.WHITE if model_white else chess.BLACK
    board = chess.Board()
    for uci in opening:
        board.push_uci(uci)
    clock = 60.0
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as sf:
        sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": elo})
        while (not board.is_game_over() and not board.is_repetition(3) and board.halfmove_clock < 100
               and board.ply() < max_plies):
            if board.turn == model_color:
                board.push(_engine.play(board)[0])
            else:
                limit = chess.engine.Limit(white_clock=clock, black_clock=clock, white_inc=0.6, black_inc=0.6)
                start = time.monotonic()
                move = sf.play(board, limit, game=opening).move
                clock -= time.monotonic() - start
                if clock <= 0:  # Stockfish flagged; it practically never does
                    return {"elo": elo, "model_white": model_white, "result": "win", "how": "time",
                            "plies": board.ply(), "opening": opening, "moves": [m.uci() for m in board.move_stack]}
                clock += 0.6
                board.push(move)
        outcome = board.outcome(claim_draw=True)
        if outcome:
            result = "draw" if outcome.winner is None else "win" if outcome.winner == model_color else "loss"
            how = outcome.termination.name.lower()
        else:
            with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as judge_sf:
                judge_sf.configure({"Threads": 1, "Hash": 64})
                result, how = judge(judge_sf, board, model_color)
    return {"elo": elo, "model_white": model_white, "result": result, "how": how, "plies": board.ply(),
            "opening": opening, "moves": [m.uci() for m in board.move_stack]}


def final_outcome(board):
    """The game's outcome if it actually ended (mate, stalemate, insufficient material, an actual
    threefold, fifty moves), else None. Not claim_draw: a game stopped at the ply cap with a
    draw merely claimable is judged, not scored as a draw."""
    outcome = board.outcome()
    if outcome is None and board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    if outcome is None and board.halfmove_clock >= 100:
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    return outcome


def fit_elo(games):
    """Maximum-likelihood rating against the nominal UCI_Elo levels, and its standard error."""
    opp = np.array([g["elo"] for g in games], dtype=float)
    score = np.array([{"win": 1.0, "draw": 0.5, "loss": 0.0}[g["result"]] for g in games])
    if (score == 1).all() or (score == 0).all():
        return None, None  # all wins or all losses: unbounded
    k = math.log(10) / 400
    r = opp.mean()
    for _ in range(200):  # Newton on the log-likelihood, steps clipped so it can't overshoot
        p = 1 / (1 + np.exp(-k * (r - opp)))
        grad, hess = k * (score - p).sum(), -(k ** 2) * (p * (1 - p)).sum()
        step = float(np.clip(-grad / hess, -400, 400))
        r += step
        if abs(step) < 1e-7:
            break
    p = 1 / (1 + np.exp(-k * (r - opp)))
    return r, 1 / math.sqrt((k ** 2) * (p * (1 - p)).sum())


def openings(path, n, seed):
    lines = []
    with open(path, encoding="utf-8") as fp:
        while (game := chess.pgn.read_game(fp)) is not None:
            lines.append(tuple(m.uci() for m in game.mainline_moves()))
    lines = sorted(set(lines))
    return random.Random(seed).sample(lines, min(n, len(lines)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["match", "gauntlet"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu", help="cpu, cuda, cuda:N, 3090 or ti")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=4, help="games in parallel (one Stockfish each)")
    ap.add_argument("--opponent", choices=["random", "stockfish"], default="random")
    ap.add_argument("--skill", type=int, default=0)
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--elo", default="1320,1600,1900,2200")
    ap.add_argument("--openings", type=int, default=25, help="per level; each played with both colours")
    ap.add_argument("--max-plies", type=int, default=0, help="default: 120 (match), 400 (gauntlet)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data")
    ap.add_argument("--save", required=True)
    ap.add_argument("--player", default="1ply", help="engine.py spec for the gauntlet, e.g. 1ply+won")
    args = ap.parse_args()
    if args.cmd == "match" and args.player != "1ply":
        raise SystemExit("match keeps chess-qwen's bare play; use match.py for players")
    device = "cpu" if args.device == "cpu" else str(gpu.device(args.device, force=args.force))
    if args.cmd == "match":
        jobs = [(g, args.opponent, args.skill, args.max_plies or 120, args.seed) for g in range(args.games)]
        fn = play_match_game
    else:
        book = openings(os.path.join(args.data, "chessbench", "eco_openings.pgn"), args.openings, args.seed)
        levels = [int(e) for e in args.elo.split(",")]
        if not all(1320 <= e <= 3190 for e in levels):
            raise SystemExit("UCI_Elo levels must be within Stockfish's 1320-3190")
        # interleaved, so a partial run covers every level
        jobs = [(e, o, w, args.max_plies or 400) for o in book for w in (True, False) for e in levels]
        fn = play_gauntlet_game
    # spawn, not fork: the parent has initialised CUDA (gpu.device), which forked children can't reuse
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init_worker, initargs=(args.ckpt, device, args.player)) as pool, \
            open(args.save, "w", encoding="utf-8") as out:
        games, errors = [], 0
        for g in pool.map(fn, jobs):
            out.write(json.dumps(g) + "\n")
            out.flush()
            if "error" in g:
                errors += 1
                print(f"game failed: {g['error']}", flush=True)
            else:
                games.append(g)
        if errors:
            print(f"{errors} games failed and are left out", flush=True)
    tally = lambda gs: {r: sum(g["result"] == r for g in gs) for r in ("win", "draw", "loss")}
    if args.cmd == "match":
        t, losses = tally(games), [x for g in games for x in g["losses"]]
        print(f"RESULT vs {args.opponent}{f' skill {args.skill}' if args.opponent == 'stockfish' else ''}: "
              f"{t['win']} W / {t['draw']} D / {t['loss']} L, avg loss {np.mean(losses) / 100:.2f} pawns "
              f"over {len(losses)} model moves")
    else:
        for e in sorted({g["elo"] for g in games}):
            t = tally([g for g in games if g["elo"] == e])
            print(f"vs UCI_Elo {e}: {t['win']} W / {t['draw']} D / {t['loss']} L")
        r, se = fit_elo(games)
        print("Elo (vs nominal UCI_Elo levels): " + (f"{r:.0f} ± {se:.0f}" if r is not None
                                                      else "unbounded (all wins or all losses)"))


if __name__ == "__main__":
    main()
