#!/usr/bin/env python3
"""Glance as a UCI engine, for chess GUIs, cutechess-cli and lichess-bot.

    python uci.py --weights dist/glance-60m.pt --player bfs13+won

The same settings are UCI options (Weights, Player, Device, Threads, LowTime,
LowTimePlayer), so a GUI can change them with setoption. Weights load on the first
isready or go, not at startup, so the engine answers `uci` at once.

Glance has no clock management: every move costs the player's fixed search budget
(bfs13 on the 60M checkpoint takes about 1 s per move on one CPU thread). When the
engine's own clock is below LowTime milliseconds it plays LowTimePlayer instead,
by default the one-pass 1ply+won player, so it does not lose on time in a scramble.

The reported score is the predicted win chance at the root converted to centipawns
with Lichess's win-percentage curve; it is an approximation, not a search score.
"""
import argparse
import contextlib
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run from any directory

import chess

NAME = "Glance"
AUTHOR = "Harmon Chew"
CP_SCALE = 0.00368208  # Lichess: win% = 50 + 50 * (2 / (1 + exp(-0.00368208 * cp)) - 1)


def send(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def win_to_cp(w):
    w = min(max(float(w), 0.001), 0.999)
    return int(round(max(-2000.0, min(2000.0, math.log(w / (1 - w)) / CP_SCALE))))


class Engine:
    def __init__(self, args):
        self.opts = {
            "Weights": args.weights,
            "Player": args.player,
            "Device": args.device,
            "Threads": args.threads,
            "LowTime": args.low_time,
            "LowTimePlayer": args.low_time_player,
        }
        self.net = None  # evaluate.BoardEngine, shared by both players
        self.loaded_key = None
        self.players = {}
        self.board = chess.Board()
        self.pending = None  # bestmove held back during `go infinite` until `stop`

    # ---- options -------------------------------------------------------
    def describe(self):
        send(f"id name {NAME}")
        send(f"id author {AUTHOR}")
        o = self.opts
        send(f"option name Weights type string default {o['Weights']}")
        send(f"option name Player type string default {o['Player']}")
        send(f"option name Device type string default {o['Device']}")
        send(f"option name Threads type spin default {o['Threads']} min 1 max 256")
        send(f"option name LowTime type spin default {o['LowTime']} min 0 max 600000")
        send(f"option name LowTimePlayer type string default {o['LowTimePlayer']}")
        send("uciok")

    def setoption(self, tokens):
        # setoption name <name...> [value <value...>]
        if "name" not in tokens:
            return
        i = tokens.index("name") + 1
        j = tokens.index("value") if "value" in tokens else len(tokens)
        name = " ".join(tokens[i:j])
        value = " ".join(tokens[j + 1:]) if j < len(tokens) else ""
        key = next((k for k in self.opts if k.lower() == name.lower()), None)
        if key is None:
            send(f"info string unknown option {name}")
            return
        if key in ("Threads", "LowTime"):
            try:
                self.opts[key] = int(value)
            except ValueError:
                send(f"info string {key} wants a number, got {value!r}")
                return
        else:
            self.opts[key] = value
        if key in ("Player", "LowTimePlayer"):
            self.players.pop(key, None)

    # ---- loading -------------------------------------------------------
    def ensure_loaded(self):
        import torch

        torch.set_num_threads(max(1, self.opts["Threads"]))
        key = (os.path.abspath(self.opts["Weights"]), self.opts["Device"])
        if self.net is not None and key == self.loaded_key:
            return True
        if not os.path.isfile(key[0]):
            send(f"info string weights not found: {key[0]}")
            return False
        import gpu
        from evaluate import load_engine

        start = time.time()
        try:
            # gpu.device and loaders may print; stdout belongs to the UCI protocol.
            with contextlib.redirect_stdout(sys.stderr):
                device = gpu.device(self.opts["Device"], force=True)
                self.net = load_engine(key[0], device)
        except (Exception, SystemExit) as exc:
            send(f"info string could not load {key[0]} on {self.opts['Device']}: {exc}")
            self.net = None
            return False
        self.loaded_key = key
        self.players = {}
        # stderr: UCI clients reject info lines outside a search (e.g. during isready)
        print(f"Glance: loaded {os.path.basename(key[0])} on {device} in {time.time() - start:.1f}s",
              file=sys.stderr, flush=True)
        return True

    def player(self, key):
        from engine import Player

        if key not in self.players:
            self.players[key] = Player(self.net, self.opts[key])
        return self.players[key]

    # ---- position / go -------------------------------------------------
    def position(self, tokens):
        try:
            if tokens[0] == "startpos":
                board, rest = chess.Board(), tokens[1:]
            elif tokens[0] == "fen":
                end = tokens.index("moves") if "moves" in tokens else len(tokens)
                board, rest = chess.Board(" ".join(tokens[1:end])), tokens[end:]
            else:
                raise ValueError(f"unknown position type {tokens[0]!r}")
            if rest and rest[0] == "moves":
                for uci in rest[1:]:
                    board.push_uci(uci)
        except (ValueError, IndexError) as exc:
            send(f"info string bad position: {exc}")
            return
        self.board = board  # keeps the move stack, which the repetition rules use

    @staticmethod
    def parse_go(tokens):
        out, i = {}, 0
        while i < len(tokens):
            t = tokens[i]
            if t in ("infinite", "ponder"):
                out[t] = True
                i += 1
            elif t == "searchmoves":
                break  # not supported; the rest of the line is moves
            elif i + 1 < len(tokens):
                try:
                    out[t] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            else:
                i += 1
        return out

    def go(self, tokens):
        g = self.parse_go(tokens)
        board = self.board.copy()  # the search pushes and pops on its own copy
        if not any(board.legal_moves):
            self.finish("0000", g)
            return
        if not self.ensure_loaded():
            # No network: play a legal move rather than hang the game.
            self.finish(next(iter(board.legal_moves)).uci(), g)
            return
        clock = g.get("wtime" if board.turn == chess.WHITE else "btime")
        key = "LowTimePlayer" if clock is not None and clock < self.opts["LowTime"] else "Player"
        try:
            player = self.player(key)
        except ValueError as exc:
            send(f"info string {exc}")
            self.finish(next(iter(board.legal_moves)).uci(), g)
            return
        start = time.time()
        move, moves, win = player.play(board)
        ms = int((time.time() - start) * 1000)
        value = float(win[moves.index(move)])
        board.push(move)
        score = "mate 1" if board.is_checkmate() else f"cp {win_to_cp(value)}"
        nodes = max(1, getattr(player, "evaluated", 0) or 1)
        send(f"info depth 1 nodes {nodes} time {ms} score {score} pv {move.uci()}")
        send(f"info string player {self.opts[key]} win {value:.3f}")
        self.finish(move.uci(), g)

    def finish(self, uci, g):
        if g.get("infinite") or g.get("ponder"):
            self.pending = uci  # UCI: report only after `stop` (or `ponderhit`)
        else:
            send(f"bestmove {uci}")

    def stop(self):
        if self.pending is not None:
            send(f"bestmove {self.pending}")
            self.pending = None

    # ---- loop ----------------------------------------------------------
    def run(self):
        for raw in sys.stdin:
            tokens = raw.split()
            if not tokens:
                continue
            cmd, rest = tokens[0], tokens[1:]
            if cmd == "uci":
                self.describe()
            elif cmd == "isready":
                self.ensure_loaded()
                send("readyok")
            elif cmd == "setoption":
                self.setoption(rest)
            elif cmd == "ucinewgame":
                self.board, self.pending = chess.Board(), None
            elif cmd == "position" and rest:
                self.position(rest)
            elif cmd == "go":
                self.go(rest)
            elif cmd in ("stop", "ponderhit"):
                self.stop()
            elif cmd == "quit":
                break
            # Anything else (debug, register, ...) is ignored, as UCI asks.


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", default=os.path.join(here, "dist", "glance-60m.pt"))
    ap.add_argument("--player", default="bfs13+won", help="engine.py spec, e.g. bfs13+won or bfs48b4+won")
    ap.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    ap.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    ap.add_argument("--low-time", type=int, default=10000,
                    help="below this many ms on the engine's clock, use --low-time-player")
    ap.add_argument("--low-time-player", default="1ply+won")
    Engine(ap.parse_args()).run()


if __name__ == "__main__":
    main()
