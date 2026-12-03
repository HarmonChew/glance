#!/usr/bin/env python3
"""Evaluate a model as a chess player, engine-free: it values every legal move
and plays the highest expected win%.

move      Print the chosen UCI move from a FEN (default: starting position).
puzzles   DeepMind's procedure on their puzzles.csv (searchless_chess/src/puzzles.py):
          the board is the PGN's final position, the first move is the opponent's,
          the model must find every solver move; a different move counts only if it
          mates. Accuracy overall and per 400-point rating band.
chessbench  ChessBench test boards (Stockfish 16, 50 ms per move, every legal move):
          action accuracy and Kendall tau exactly as DeepMind's metrics_evaluator.py
          (tau between the argsort arrays, their definition), plus the usual tau-b
          between the values, and the mean |win% error|. With data/states/hashes.npy
          also for the boards whose exact FEN is not in the training set.
table     chess-qwen's 200 held-out positions and its depth-12 every-move table.
          Writes chess-qwen's evaluate.py --save format (fen, legal, chosen, cp_loss,
          answer), with the answer written exactly as chess-qwen's action mode does
          (every move's score relative to the chosen one, then BEST_MOVE), so
          chess-qwen's own extra_metrics.py and scoring.py score it; cp_loss is
          re-scored by Stockfish exactly as chess-qwen's scoring.engine_cp_loss.

--ckpt takes a ported DeepMind checkpoint (DMEngine) or one of ours from train.py
(BoardEngine: last/decay-start/final.pt or a --save file; EMA weights when present).

    .venv/bin/python evaluate.py puzzles --ckpt data/checkpoints/9M.pt --limit 500
    .venv/bin/python evaluate.py table --ckpt data/checkpoints/9M.pt --positions positions.jsonl --save logs/table-dm9M.jsonl
"""
import argparse
import collections
import csv
import io
import json
import math
import os

import chess
import chess.engine
import chess.pgn
import numpy as np
import scipy.stats
import torch

import chessbench
import encode
import gpu
from model import DMNet, build_model
from port_deepmind import CONFIGS

MATE_SCORE, LOSS_CAP = 100000, 1000  # as chess-qwen's scoring.py


class DMEngine:
    """DeepMind's ActionValueEngine: one sequence per legal move, argmax of the
    expected win%, a move that allows a repetition claim valued at 50%."""

    def __init__(self, ckpt, device):
        state = torch.load(ckpt, map_location="cpu")
        layers, width = CONFIGS[state["model"]]
        self.net = DMNet(width, layers)
        self.net.load_state_dict(state["state_dict"])
        self.net.to(device).eval()
        self.device = device
        self.centres = torch.tensor(encode.bucket_values(128), dtype=torch.float32, device=device)

    @torch.no_grad()
    def values(self, board):
        moves = encode.dm_ordered_moves(board)
        seq = torch.from_numpy(encode.dm_sequences(board, moves)).to(self.device)
        win = (self.net(seq).exp() @ self.centres).cpu().numpy()
        return moves, win

    @torch.no_grad()
    def values_many(self, boards):
        """values() for several boards (each with a legal move) in one forward pass."""
        moves = [encode.dm_ordered_moves(b) for b in boards]
        seq = torch.from_numpy(np.concatenate([encode.dm_sequences(b, m) for b, m in zip(boards, moves)])).to(self.device)
        win = (self.net(seq).exp() @ self.centres).cpu().numpy()
        return moves, np.split(win, np.cumsum([len(m) for m in moves])[:-1])

    def play(self, board, patch=True):
        return play(self, board, patch)


class BoardEngine:
    """Ours (BoardNet or PerMoveNet, from a train.py checkpoint or a live net): values every
    legal move in one call; moves in DeepMind's order so ties break the same way."""

    def __init__(self, net, device, buckets):
        self.net, self.device = net, device
        self.centres = torch.tensor(encode.bucket_values(buckets), dtype=torch.float32, device=device)

    @classmethod
    def load(cls, ckpt, device):
        state = torch.load(ckpt, map_location="cpu")
        net = build_model(state["args"])
        net.load_state_dict(state.get("ema") or state.get("state_dict") or state["model"])  # EMA weights first
        return cls(net.to(device).eval(), device, state["args"]["buckets"])

    @torch.no_grad()
    def values(self, board):
        moves = encode.dm_ordered_moves(board)
        f, t, p = (torch.tensor(x, device=self.device) for x in zip(*(encode.encode_move(m, board) for m in moves)))
        tok = torch.from_numpy(encode.encode_board(board))[None].to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits = self.net(tok, torch.zeros_like(f), f, t, p)
        return moves, (torch.softmax(logits.float(), -1) @ self.centres).cpu().numpy()

    @torch.no_grad()
    def values_many(self, boards):
        """values() for several boards (each with a legal move) in one forward pass."""
        moves = [encode.dm_ordered_moves(b) for b in boards]
        counts = [len(m) for m in moves]
        f, t, p = (torch.tensor(x, device=self.device)
                   for x in zip(*(encode.encode_move(m, b) for b, ms in zip(boards, moves) for m in ms)))
        bidx = torch.repeat_interleave(torch.arange(len(boards), device=self.device),
                                       torch.tensor(counts, device=self.device))
        tok = torch.from_numpy(np.stack([encode.encode_board(b) for b in boards])).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits = self.net(tok, bidx, f, t, p)
        win = (torch.softmax(logits.float(), -1) @ self.centres).cpu().numpy()
        return moves, np.split(win, np.cumsum(counts)[:-1])

    def play(self, board, patch=True):
        return play(self, board, patch)


def play(engine, board, patch=True):
    moves, win = engine.values(board)
    if patch:
        for i, move in enumerate(moves):  # neural_engines._update_scores_with_repetitions
            board.push(move)
            if board.is_fivefold_repetition() or board.can_claim_threefold_repetition():
                win[i] = 0.5
            board.pop()
    return moves[int(np.argmax(win))], moves, win


def load_engine(ckpt, device):
    """A ported DeepMind checkpoint (port_deepmind.py check) or one of ours (train.py)."""
    if isinstance(torch.load(ckpt, map_location="cpu", mmap=True).get("model"), str):  # port_deepmind: a name
        return DMEngine(ckpt, device)
    return BoardEngine.load(ckpt, device)


def move(engine, args):
    try:
        board = chess.Board(args.fen)
    except ValueError as exc:
        raise SystemExit(f"Invalid FEN: {exc}") from exc
    if not board.is_valid():
        raise SystemExit("The FEN describes an invalid chess position.")
    if board.is_game_over(claim_draw=True):
        raise SystemExit("The position is already over.")
    print(engine.play(board)[0].uci())


def puzzles(engine, args):
    rows = list(csv.DictReader(open(os.path.join(args.data, "chessbench", "puzzles.csv"), encoding="utf-8")))
    rows = rows[: args.limit] if args.limit else rows
    solved, bands = 0, collections.defaultdict(lambda: [0, 0])
    for row in rows:
        board = chess.pgn.read_game(io.StringIO(row["PGN"])).end().board()
        ok = True
        for i, move in enumerate(row["Moves"].split(" ")):  # puzzles.evaluate_puzzle_from_board
            if i % 2 == 1:
                predicted = engine.play(board)[0].uci()
                if predicted != move:
                    board.push(chess.Move.from_uci(predicted))
                    ok = board.is_checkmate()
                    break
            board.push(chess.Move.from_uci(move))
        solved += ok
        band = bands[int(row["Rating"]) // 400 * 400]
        band[0] += ok
        band[1] += 1
    print(f"puzzles: {solved}/{len(rows)} = {100 * solved / len(rows):.1f}%")
    print("  by rating: " + ", ".join(f"{b}-{b + 399}: {s}/{n} ({100 * s / n:.0f}%)"
                                      for b, (s, n) in sorted(bands.items())))
    return solved / len(rows)


def chessbench_metrics(engine, args):
    buf, starts, ends = chessbench.open_bag(os.path.join(args.data, "chessbench", "test", "action_value_data.bag"))
    labels = collections.defaultdict(dict)
    for s, e in zip(starts, ends):
        fen, move, win = chessbench.decode_action_value(bytes(buf[s:e]))
        labels[fen][move] = win
    fens = sorted(labels)
    if args.limit:  # a fixed random sample (DeepMind's evaluator takes the first N instead)
        fens = list(np.random.default_rng(0).choice(fens, size=min(args.limit, len(fens)), replace=False))
    seen = None
    hashes = os.path.join(args.data, "states", "hashes.npy")
    if os.path.exists(hashes):
        known = np.load(hashes, mmap_mode="r")
        h = np.array([chessbench.fen_hash_py(f) for f in fens], dtype=np.uint64)
        seen = known[np.minimum(np.searchsorted(known, h), len(known) - 1)] == h
    acc, tau_dm, tau_b, err = [], [], [], []
    for fen in fens:
        moves, win = engine.values(chess.Board(fen))  # DeepMind's move order
        label = np.array([labels[fen][m.uci()] for m in moves], dtype=np.float32)  # DeepMind keeps float32
        acc.append(label[np.argmax(win)] == label.max())  # metrics_evaluator: best_legal_actions[argmax]
        if len(win) == 1:
            tau_dm.append(1.0), tau_b.append(1.0)
        else:
            tau_dm.append(scipy.stats.kendalltau(np.argsort(win), np.argsort(label))[0])
            tau_b.append(scipy.stats.kendalltau(win, label)[0])
        err.append(np.abs(win - label).mean())
    acc, tau_dm, tau_b, err = map(np.array, (acc, tau_dm, tau_b, err))
    def line(name, m):
        if not m.any():
            return f"{name}: no boards"
        return (f"{name}: {m.sum()} boards, action accuracy {100 * acc[m].mean():.1f}%, "
                f"Kendall tau (DeepMind's) {tau_dm[m].mean():.3f}, tau-b {np.nanmean(tau_b[m]):.3f} "
                f"({np.isnan(tau_b[m]).sum()} boards with all labels equal left out), "
                f"|win err| {100 * err[m].mean():.2f} points")
    print(line("chessbench test", np.ones(len(fens), bool)))
    if seen is not None:
        print(f"  exact FEN also in training: {seen.sum()} of {len(fens)} ({100 * seen.mean():.1f}%)")
        print("  " + line("not in training", ~seen))


def engine_cp_loss(sf, fen, move_uci, depth):
    """chess-qwen scoring.engine_cp_loss: best vs chosen at the same depth, hash cleared."""
    board = chess.Board(fen)
    limit = chess.engine.Limit(depth=depth)
    best = sf.analyse(board, limit, game=object())["score"].pov(board.turn).score(mate_score=MATE_SCORE)
    got = sf.analyse(board, limit, root_moves=[chess.Move.from_uci(move_uci)],
                     game=object())["score"].pov(board.turn).score(mate_score=MATE_SCORE)
    return min(LOSS_CAP, max(0, best - got))


def chess_qwen_answer(moves, win, chosen):
    """chess-qwen evaluate.answer() for its action mode: alphabetical moves, each
    win% → centipawns (chess_format.win_to_cp, clipped to 0.5-99.5%), written
    relative to the chosen move (score_text, capped at -10 pawns), then BEST_MOVE."""
    cps = {}
    for move, value in zip(moves, win):
        percent = max(0.5, min(99.5, 100 * float(value)))
        cps[move.uci()] = round(math.log(percent / (100 - percent)) / 0.00368208)
    best = chosen.uci()
    lines = [f"{m} {max(-1000, min(1000, cps[m] - cps[best])) / 100:+.1f}" for m in sorted(cps)]
    return "\n".join(lines + [f"BEST_MOVE: {best}"])


def table_quick(engine, positions):
    """The every-move table loss (pawns) and exact-teacher rate, no Stockfish: for training-time evals."""
    rows = [json.loads(line) for line in open(positions, encoding="utf-8") if line.strip()]
    losses, exact = [], 0
    for row in rows:
        chosen = engine.play(chess.Board(row["fen"]))[0].uci()
        losses.append(min(max(row["move_cp"].values()) - row["move_cp"][chosen], LOSS_CAP) / 100)
        exact += chosen == row["best_move"]
    return float(np.mean(losses)), exact / len(rows)


def table(engine, args):
    rows = [json.loads(line) for line in open(args.positions, encoding="utf-8") if line.strip()]
    sf = chess.engine.SimpleEngine.popen_uci(os.environ.get("STOCKFISH", "stockfish"))
    sf.configure({"Threads": 1, "Hash": 64})
    out, exact, top3, losses = [], 0, 0, []
    try:
        for row in rows:
            board = chess.Board(row["fen"])
            chosen, moves, win = engine.play(board)
            answer = chess_qwen_answer(moves, win, chosen)
            cp_loss = engine_cp_loss(sf, row["fen"], chosen.uci(), 12)
            exact += chosen.uci() == row["best_move"]
            top3 += chosen.uci() in [c["uci"] for c in row["candidates"]]
            best = max(row["move_cp"].values())
            losses.append(min(best - row["move_cp"][chosen.uci()], LOSS_CAP) / 100)
            out.append({"fen": row["fen"], "legal": True, "chosen": chosen.uci(), "cp_loss": cp_loss,
                        "answer": answer, "win": {m.uci(): round(float(w), 4) for m, w in zip(moves, win)}})
    finally:
        sf.quit()
    with open(args.save, "w", encoding="utf-8") as fp:
        for r in out:
            fp.write(json.dumps(r) + "\n")
    eng = [r["cp_loss"] / 100 for r in out]
    rng = np.random.default_rng(0)
    boot = [np.mean(rng.choice(losses, len(losses))) for _ in range(2000)]
    print(f"table ({len(out)} positions): every-move table loss {np.mean(losses):.2f} pawns "
          f"(95% CI {np.percentile(boot, 2.5):.2f}-{np.percentile(boot, 97.5):.2f}), median {np.median(losses):.2f}, "
          f"90th pct {np.percentile(losses, 90):.2f}; engine loss {np.mean(eng):.2f}; loses 5+: {sum(x >= 5 for x in eng)}; "
          f"exact teacher {100 * exact / len(out):.1f}%, top 3 {100 * top3 / len(out):.1f}%")
    print(f"saved {args.save}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["move", "puzzles", "chessbench", "table"])
    ap.add_argument("--ckpt", required=True, help="a .pt from port_deepmind.py check or from train.py")
    ap.add_argument("--device", default="cpu", help="cpu, cuda, cuda:N, 3090 or ti")
    ap.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    ap.add_argument("--fen", default=chess.STARTING_FEN, help="position for the move command")
    ap.add_argument("--force", action="store_true", help="use the GPU even if it looks busy")
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, default=0, help="puzzles: the first N; chessbench: a fixed random N (0 = all)")
    ap.add_argument("--positions", help="input JSONL for the table command")
    ap.add_argument("--save", default="logs/table.jsonl")
    ap.add_argument("--player", default="1ply", help="engine.py spec, e.g. 1ply+won or 2ply8+won (default: the old play)")
    args = ap.parse_args()
    if args.cmd == "table" and not args.positions:
        ap.error("table requires --positions")
    if args.threads < 1:
        ap.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    device = gpu.device(args.device, force=args.force)
    engine = load_engine(args.ckpt, device)
    if args.player != "1ply":
        from engine import Player
        engine = Player(engine, args.player)
    {"move": move, "puzzles": puzzles, "chessbench": chessbench_metrics, "table": table}[args.cmd](engine, args)


if __name__ == "__main__":
    main()
