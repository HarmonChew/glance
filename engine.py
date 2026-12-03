#!/usr/bin/env python3
"""The player: a network (evaluate.load_engine) plus play-time rules and a shallow
search on the network's own one-pass values. No engine at play time.

A player is named by a spec "<search>[+won]":

  1ply    argmax of the move values (the old play, evaluate.play).
  2ply    a move is worth 1 - the opponent's best reply value on the board after it:
          one batched forward pass over the (~30) boards after each legal move.
  blend   0.5 x 1ply + 0.5 x 2ply (a network trained at the root may be badly
          calibrated as a leaf evaluator).
  2plyK, blendK (e.g. 2ply8): expand only the K best moves by 1-ply value (the speed
          knob: cost ~K/30 of the full 2ply); the rest rank below all of them.
  3plyK, blend3plyK (e.g. blend3ply5): selective 3-ply, K required. My K best
          moves by 1-ply value; on the board after each, the opponent's K best replies by
          the network's values there (from the 2-ply batch); on the board after each
          reply, my best 1-ply value. A move's 3-ply value is the worst of those over the
          K replies: v3 = min over the K replies of (max over my next moves of their value).
          Three network calls: the root, one batch of <= K boards, one of <= K*K boards.
          3plyK plays v3; blend3plyK plays 0.5 x 1ply + 0.5 x v3, as blendK does with v2.
          Unexpanded moves rank below every expanded one; unexpanded replies are ignored.
  bfsN, bfsNbB (e.g. bfs13, bfs48b4): best-first search on the network's one-pass action
          values, at most N evaluated boards per move (the root included; bfs13 costs what
          blend3ply3 does). Every edge has a value before it is expanded (its 1-ply value q0),
          so the tree grows where it matters: from the root, descend by
          Q + C_PUCT * P * sqrt(1 + sum N) / (1 + N), P = softmax(q0 / TAU), until an
          unexpanded edge; evaluate the board after it; back up by minimax (an edge is worth
          1 - the best edge value of its child). Terminal children (mate, stalemate, draws,
          an actual threefold with the game's history, as match.py ends games; at the root
          also a claimable one, as every player) are exact and never evaluated; a node whose
          best edge is an exact win, or whose edges are all exact, is solved. A root move that
          is a proven win is played. The choice is 0.5 x q0 + 0.5 x Q at the root (exact edges
          unblended). bB: up to B leaves per network call (virtual visits); default B = 1.
  bfspureN  as bfsN, plays Q itself (no root blend).
  mctsN     as bfsN, with mean backup (Q = average of q0 and the backed-up leaf values).
  +won    the rules for won positions, in this order:
          1. mate in one: if a legal move mates, play it;
          2. repetition: a move that allows a threefold claim (or makes a fivefold) is valued at 50%;
          3. won mode, when the best value is >= 95%: candidates are the moves within
             2 points of the best; drop those that stalemate or repeat an earlier
             position of the game (unless all do); score each by its 2-ply value;
             among those within 1 point of the best 2-ply value, prefer progress:
             a capture or pawn move (it resets the fifty-move clock), then the
             fewest legal replies for the opponent.

Every player applies rule 2 (as DeepMind's engine); "1ply" without +won is exactly
evaluate.play. Leaf values in 2ply are raw network values, except that a child
board that is mate is worth 1, and a drawn one (stalemate, insufficient material,
fifty moves, a threefold claim) 0.5; the same at the third ply (a reply that mates is
worth 0 to me, a drawn one 0.5).

    from engine import Player
    player = Player.load("dist/glance-60m.pt", "2ply+won", torch.device("cpu"))
    player = Player.load("dist/glance-60m.pt", "blend3ply5+won", torch.device("cpu"))
    move, moves, value = player.play(board)
"""
import math
import re

import numpy as np

import chess

import encode
from evaluate import load_engine

WON, WINDOW, TIE = 0.95, 0.02, 0.01
SEARCHES = ("1ply", "2ply", "blend", "3ply", "blend3ply")
THREE = ("3ply", "blend3ply")
BEST_FIRST = ("bfs", "bfspure", "mcts")
C_PUCT, TAU, VLOSS = 0.25, 0.05, 0.1
_BFS = re.compile(r"(bfs|bfspure|mcts)(\d+)(?:b(\d+))?")


def parse(spec):
    """'2ply8+won' -> ('2ply', 8, True); top 0 = every move (2ply/blend only: 3-ply needs a K).
    Best-first: 'bfs48b4+won' -> ('bfs', 48, True) (the node budget; the batch is bfs_batch(spec))."""
    search, _, rule = spec.partition("+")
    m = _BFS.fullmatch(search)
    if m:
        n, b = int(m[2]), int(m[3] or 1)
        if rule not in ("", "won") or n < 2 or b < 1:
            raise ValueError(f"player spec {spec!r}: best-first wants {BEST_FIRST} + a budget N >= 2, "
                             "optionally bB (B >= 1) and +won")
        return m[1], n, rule == "won"
    base = search.rstrip("0123456789")
    top = int(search[len(base):] or 0)
    if base not in SEARCHES or rule not in ("", "won") or (top and base == "1ply") or (base in THREE and not top):
        raise ValueError(f"player spec {spec!r}: want one of {SEARCHES} (2ply/blend may end in a top-K, "
                         "3ply/blend3ply must), optionally with +won")
    return base, top, rule == "won"


def bfs_batch(spec):
    m = _BFS.fullmatch(spec.partition("+")[0])
    return int(m[3] or 1) if m else 1


def draw_claim(board):
    return board.is_fivefold_repetition() or board.can_claim_threefold_repetition()


def terminal_value(board):
    """Value for the side that just moved, or None if the game goes on."""
    if board.is_checkmate():
        return 1.0
    if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100 or draw_claim(board):
        return 0.5
    return None


def game_over_value(board):
    """As terminal_value, but only for a game that has actually ended under match.py's rules (an
    actual threefold or fivefold, not a claimable one): the value inside the best-first tree, where
    a claimable repetition is a choice the side to move may not make."""
    if board.is_checkmate():
        return 1.0
    if (board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100
            or board.is_repetition(3)):
        return 0.5
    return None


class Player:
    def __init__(self, engine, spec="1ply"):
        self.engine, self.spec = engine, spec
        self.search, self.top, self.won = parse(spec)
        self.batch = bfs_batch(spec)
        self.evaluated = 0  # boards evaluated by the last best_first call, the root included

    @classmethod
    def load(cls, ckpt, spec, device):
        return cls(load_engine(ckpt, device), spec)

    def values(self, board):
        return self.engine.values(board)

    def two_ply(self, board, moves):
        """2-ply value of each move: 1 - the opponent's best reply value, in one batched pass."""
        out = np.empty(len(moves))
        children, idx = [], []
        for i, move in enumerate(moves):
            board.push(move)
            t = terminal_value(board)
            if t is None:
                children.append(board.copy(stack=False)), idx.append(i)
            else:
                out[i] = t
            board.pop()
        if children:
            _, wins = self.engine.values_many(children)
            out[idx] = [1.0 - w.max() for w in wins]
        return out

    def three_ply(self, board, moves, k, depth=3):
        """Selective 3-ply value of each move (see the module doc): the opponent's k best replies,
        then my best 1-ply value after each; worst over the replies. Two batched passes.
        depth=2 stops after the first batch and returns exactly two_ply(board, moves)."""
        out = np.empty(len(moves))
        children, idx = [], []
        for i, move in enumerate(moves):
            board.push(move)
            t = terminal_value(board)
            if t is None:
                children.append(board.copy()), idx.append(i)  # with its history: repetitions at ply 3
            else:
                out[i] = t
            board.pop()
        if not children:
            return out
        replies, wins = self.engine.values_many(children)
        if depth == 2:
            out[idx] = [1.0 - w.max() for w in wins]
            return out
        worst = np.full(len(children), np.inf)
        grand, owner = [], []
        for c, (child, rmoves, w) in enumerate(zip(children, replies, wins)):
            for j in np.argsort(-w, kind="stable")[:k]:
                child.push(rmoves[j])
                t = terminal_value(child)  # for the opponent, who just moved
                if t is None:
                    grand.append(child.copy(stack=False)), owner.append(c)
                else:
                    worst[c] = min(worst[c], 1.0 - t)
                child.pop()
        if grand:
            _, gwins = self.engine.values_many(grand)
            for c, w in zip(owner, gwins):
                worst[c] = min(worst[c], w.max())
        out[idx] = worst
        return out

    def play(self, board, patch=True):
        """(chosen move, moves, the values the choice was made on). patch=False only for the
        bare old play (chess-qwen-compatible rows); the rules and searches always patch."""
        if self.search == "1ply" and not self.won and not patch:
            moves, win = self.engine.values(board)
            return moves[int(np.argmax(win))], moves, win
        moves, win = self.engine.values(board)
        if self.won:
            for move in moves:
                board.push(move)
                mate = board.is_checkmate()
                board.pop()
                if mate:
                    return move, moves, win
        for i, move in enumerate(moves):
            board.push(move)
            if draw_claim(board):
                win[i] = 0.5
            board.pop()
        if self.search in BEST_FIRST:
            if len(moves) == 1:
                return moves[0], moves, win
            win, proven = self.best_first(board, moves, win)
            if proven is not None:
                return moves[proven], moves, win
        elif self.search != "1ply":
            idx = np.argsort(-win, kind="stable")[: self.top] if self.top else np.arange(len(moves))
            chosen = [moves[i] for i in idx]
            v = self.three_ply(board, chosen, self.top) if self.search in THREE else self.two_ply(board, chosen)
            out = win - 1.0  # unexpanded moves rank below every expanded one
            out[idx] = v if self.search in ("2ply", "3ply") else 0.5 * win[idx] + 0.5 * v
            win = out
        best = int(np.argmax(win))
        if self.won and win[best] >= WON:
            best = self.won_choice(board, moves, win)
        return moves[best], moves, win

    def best_first(self, board, moves, q0):
        """Best-first search (module doc) from the root values q0 (already repetition-patched).
        Returns (the values the choice is made on, the index of a proven winning move or None)."""
        mean = self.search == "mcts"
        root = self.root = _Node(board.copy(), moves, q0)  # kept for inspection
        for i, move in enumerate(moves):  # the root's children: every terminal, exactly
            board.push(move)
            t = terminal_value(board)
            board.pop()
            if t is not None:
                root.settle(i, t)
        self.evaluated = 1
        while self.evaluated < self.top and not root.solved():
            leaves = []
            while len(leaves) < min(self.batch, self.top - self.evaluated):
                path = self._select(root)
                if path is None:
                    break
                node, i = path[-1]
                child = node.board.copy()
                child.push(node.moves[i])
                t = game_over_value(child)  # for the side that just moved
                if t is not None:
                    node.settle(i, t)
                    self._backup(path, 1.0 - t, mean)
                    if root.solved():
                        break
                    continue
                for nd, j in path:
                    nd.vn[j] += 1
                leaves.append((path, child))
            if not leaves:
                break
            _, wins = self.engine.values_many([c for _, c in leaves])
            self.evaluated += len(leaves)
            for (path, child), w in zip(leaves, wins):
                for nd, j in path:
                    nd.vn[j] -= 1
                node, i = path[-1]
                node.child[i] = _Node(child, None, w)
                self._backup(path, node.child[i].value(), mean)  # w.max(), or 1.0 if it has a mate
        if root.exact.any() and root.q[root.exact].max() == 1.0:
            return root.q.copy(), int(np.flatnonzero(root.exact & (root.q == 1.0))[0])
        if self.search == "bfspure":
            return root.q.copy(), None
        return np.where(root.exact, root.q, 0.5 * root.q0 + 0.5 * root.q), None

    @staticmethod
    def _select(root):
        """The path [(node, edge), ...] from the root to an unexpanded, unsettled edge; None when
        none can be reached (all exact) or the best one is already pending in this batch."""
        path, node = [], root
        while True:
            n = node.n + node.vn
            score = node.q - VLOSS * node.vn + C_PUCT * node.prior * math.sqrt(1.0 + n.sum()) / (1.0 + n)
            score[node.exact] = -np.inf
            i = int(np.argmax(score))
            if node.exact[i]:
                return None
            path.append((node, i))
            if node.child[i] is None:
                return None if node.vn[i] else path
            node = node.child[i]

    @staticmethod
    def _backup(path, v, mean):
        """v: the leaf's value for the side to move on the board after the last edge of the path
        (its best edge value, or 1 - the terminal value). Minimax: an edge is 1 - its child's
        best edge value. Mean: an edge's value is the average of q0 and the values backed up."""
        for node, i in reversed(path):
            v = 1.0 - v  # now for the side to move at node
            node.n[i] += 1
            child = node.child[i]
            if node.exact[i]:
                pass
            elif child is not None and child.solved():
                node.settle(i, 1.0 - child.value())
            elif mean:
                node.w[i] += v
                node.q[i] = (node.q0[i] + node.w[i]) / (1.0 + node.n[i])
            elif child is not None:
                node.q[i] = 1.0 - child.value()
            if not mean:
                v = node.value()

    def won_choice(self, board, moves, win):
        cand = [i for i in range(len(moves)) if win[i] >= win.max() - WINDOW]
        seen = {board._transposition_key()}
        tmp = board.copy()
        while tmp.move_stack:
            tmp.pop()
            seen.add(tmp._transposition_key())
        keep, info = [], {}
        for i in cand:
            board.push(moves[i])
            stale, repeat = board.is_stalemate(), board._transposition_key() in seen
            replies = board.legal_moves.count()
            board.pop()
            info[i] = replies
            if not stale and not repeat:
                keep.append(i)
        if not keep:
            keep = [i for i in cand if not self._stalemates(board, moves[i])] or cand
        v2 = win[keep] if self.search in ("2ply", "3ply") + BEST_FIRST else self.two_ply(board, [moves[i] for i in keep])
        top = v2.max()
        tied = [i for i, v in zip(keep, v2) if v >= top - TIE]

        def progress(i):
            m = moves[i]
            resets = board.is_capture(m) or board.piece_type_at(m.from_square) == chess.PAWN
            return (not resets, info[i], -win[i])
        return min(tied, key=progress)

    @staticmethod
    def _stalemates(board, move):
        board.push(move)
        s = board.is_stalemate()
        board.pop()
        return s


class _Node:
    """A searched board: its moves in DeepMind's order, the network's 1-ply values q0, and per
    edge the current value q, visits n, backed-up sum w (mean backup), whether q is exact, the
    child node (None until expanded) and virtual visits vn (pending in the current batch)."""

    def __init__(self, board, moves, q0):
        self.board = board
        self.moves = moves if moves is not None else encode.dm_ordered_moves(board)
        self.q0 = np.asarray(q0, dtype=np.float64).copy()
        self.q = self.q0.copy()
        k = len(self.moves)
        self.n, self.vn, self.w = np.zeros(k), np.zeros(k), np.zeros(k)
        self.exact = np.zeros(k, dtype=bool)
        self.child = [None] * k
        p = np.exp((self.q0 - self.q0.max()) / TAU)
        self.prior = p / p.sum()
        for i, move in enumerate(self.moves):  # mates are cheap to find; other terminals on selection
            if board.gives_check(move):
                board.push(move)
                mate = board.is_checkmate()
                board.pop()
                if mate:
                    self.settle(i, 1.0)

    def settle(self, i, value):
        self.q[i], self.exact[i] = value, True

    def value(self):
        return float(self.q.max())

    def solved(self):
        return bool(self.exact.all() or (self.exact & (self.q == 1.0)).any())
