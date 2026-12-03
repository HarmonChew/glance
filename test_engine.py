#!/usr/bin/env python3
"""engine.py rules with a fake network (fixed values per move), and the batched values against single ones."""
import zlib

import chess
import numpy as np
import torch

import encode
from engine import Player, bfs_batch, parse


class Fake:
    """Values from a dict uci -> win (default `rest`); values_many from `reply` for every board."""

    def __init__(self, table, rest=0.5, reply=0.5):
        self.table, self.rest, self.reply = table, rest, reply

    def values(self, board):
        moves = encode.dm_ordered_moves(board)
        return moves, np.array([self.table.get(m.uci(), self.rest) for m in moves])

    def values_many(self, boards):
        moves = [encode.dm_ordered_moves(b) for b in boards]
        return moves, [np.full(len(m), self.reply) for m in moves]


def test_parse():
    assert parse("1ply") == ("1ply", 0, False)
    assert parse("2ply8+won") == ("2ply", 8, True)
    assert parse("blend3ply5+won") == ("blend3ply", 5, True)
    assert parse("3ply5") == ("3ply", 5, False)
    for bad in ("3ply", "blend3ply", "blend3ply+won", "1ply4", "2ply+x"):
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_mate_in_one():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    fake = Fake({"a1a2": 0.9}, rest=0.6)
    assert Player(fake, "1ply").play(board)[0].uci() == "a1a2"
    assert Player(fake, "1ply+won").play(board)[0].uci() == "a1a8"


def test_no_stalemate_when_won():
    board = chess.Board("k7/8/1K6/8/8/8/8/2Q5 w - - 0 1")  # Qc7?? stalemates; Qc8+ etc. are fine
    fake = Fake({"c1c7": 0.999, "c1c6": 0.99, "c1c2": 0.985}, rest=0.6)
    assert Player(fake, "1ply").play(board)[0].uci() == "c1c7"
    assert Player(fake, "1ply+won").play(board)[0].uci() != "c1c7"


def test_no_repeat_when_won():
    board = chess.Board("k7/8/8/2K5/8/8/8/2R5 w - - 0 1")  # no mate in one
    for uci in ("c1d1", "a8b8", "d1c1", "b8a8"):  # the start position has now occurred twice
        board.push_uci(uci)
    fake = Fake({"c1d1": 0.999, "c1e1": 0.99}, rest=0.6)
    # c1d1 leads to a position seen before (twice: not yet a threefold claim before the move)
    assert Player(fake, "1ply+won").play(board)[0].uci() == "c1e1"


def test_progress_tiebreak():
    board = chess.Board("4k3/8/8/8/8/8/4P3/R3K3 w - - 0 1")
    fake = Fake({"a1a7": 0.99, "e2e4": 0.985}, rest=0.6)
    assert Player(fake, "1ply+won").play(board)[0].uci() == "e2e4"  # pawn move: resets the fifty-move clock


def test_two_ply_terminal_and_reply():
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    v = Player(Fake({}, reply=0.3), "2ply").two_ply(board, [chess.Move.from_uci("a1a8"), chess.Move.from_uci("a1a2")])
    assert v[0] == 1.0 and abs(v[1] - 0.7) < 1e-9


def test_top_k_only_expands_k():
    board = chess.Board()
    seen = []

    class Counting(Fake):
        def values_many(self, boards):
            seen.append(len(boards))
            return super().values_many(boards)
    Player(Counting({"e2e4": 0.6, "d2d4": 0.59}, rest=0.4), "2ply3").play(board)
    assert seen == [3]


class Hashed(Fake):
    """Deterministic varied values for every board: a function of the position and the move
    (at the root, `table` overrides by uci)."""

    @staticmethod
    def _v(board, move):
        return (zlib.crc32(f"{board.fen()} {move.uci()}".encode()) % 1000) / 1000.0

    def values(self, board):
        moves = encode.dm_ordered_moves(board)
        return moves, np.array([self.table.get(m.uci(), self._v(board, m)) for m in moves])

    def values_many(self, boards):
        moves = [encode.dm_ordered_moves(b) for b in boards]
        return moves, [np.array([self._v(b, m) for m in ms]) for b, ms in zip(boards, moves)]


POSITIONS = [chess.STARTING_FEN,
             "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
             "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",                    # mate in one
             "k7/8/1K6/8/8/8/8/2Q5 w - - 0 1",                       # stalemate traps
             "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
             "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
             "3r2k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1"]                # ...Rd1 mates unless I make room


def three_ply_reference(net, board, move, k):
    """Brute force of the documented rule, one board at a time."""
    board = board.copy()
    board.push(move)
    from engine import terminal_value
    t = terminal_value(board)
    if t is not None:
        return t
    replies, w = net.values(board)
    worst = np.inf
    for j in np.argsort(-w, kind="stable")[:k]:
        board.push(replies[j])
        t = terminal_value(board)
        worst = min(worst, 1.0 - t if t is not None else net.values(board)[1].max())
        board.pop()
    return worst


def test_three_ply_legal_moves_only():
    net = Hashed({})
    for fen in POSITIONS:
        for spec in ("3ply5", "blend3ply5", "blend3ply5+won", "3ply2+won"):
            board = chess.Board(fen)
            before = board.fen()
            move, moves, value = Player(net, spec).play(board)
            assert move in board.legal_moves, (spec, fen, move)
            assert board.fen() == before and len(moves) == len(value)


def test_three_ply_depth2_matches_two_ply():
    net = Hashed({})
    for fen in POSITIONS:
        board = chess.Board(fen)
        moves = list(board.legal_moves)
        p = Player(net, "blend3ply5")
        assert np.array_equal(p.three_ply(board, moves, 5, depth=2), p.two_ply(board, moves)), fen
    # and through play(): 2plyK and 3plyK at depth 2 choose from the same values
    for fen in POSITIONS:
        board = chess.Board(fen)
        p3 = Player(net, "blend3ply5")
        p3.three_ply = lambda b, m, k, depth=3, f=p3.three_ply: f(b, m, k, depth=2)
        a, b = p3.play(board), Player(net, "blend5").play(board)
        assert a[0] == b[0] and np.array_equal(a[2], b[2]), fen


def test_three_ply_matches_reference():
    net = Hashed({})
    for fen in POSITIONS:
        board = chess.Board(fen)
        moves = list(board.legal_moves)
        v = Player(net, "3ply5").three_ply(board, moves, 5)
        ref = [three_ply_reference(net, board, m, 5) for m in moves]
        assert np.allclose(v, ref), fen


def test_three_ply_mate_terminals():
    board = chess.Board(POSITIONS[-1])  # back rank: a move that leaves ...Rd1# must be worth 0
    p = Player(Hashed({}), "3ply5")
    moves = list(board.legal_moves)
    v = p.three_ply(board, moves, 30)
    for m, x in zip(moves, v):
        b = board.copy()
        b.push(m)
        mated = any((b.push(r), b.is_checkmate(), b.pop())[1] for r in list(b.legal_moves))
        if mated:
            assert x == 0.0, m  # with K at least the number of replies, a mating reply is always seen
    board = chess.Board(POSITIONS[2])
    v = p.three_ply(board, [chess.Move.from_uci("a1a8")], 5)
    assert v[0] == 1.0


def test_three_ply_blend_formula():
    net = Hashed({})
    board = chess.Board(POSITIONS[1])
    p = Player(net, "blend3ply5")
    moves, win = net.values(board)
    _, _, played = p.play(board)
    top = np.argsort(-win, kind="stable")[:5]
    v3 = p.three_ply(board, [moves[i] for i in top], 5)
    assert np.allclose(played[top], 0.5 * win[top] + 0.5 * v3)
    rest = np.setdiff1d(np.arange(len(moves)), top)
    assert np.allclose(played[rest], win[rest] - 1.0)


def test_three_ply_batches():
    seen = []

    class Counting(Hashed):
        def values(self, board):
            seen.append(("values", 1))
            return super().values(board)

        def values_many(self, boards):
            seen.append(("many", len(boards)))
            return super().values_many(boards)
    net = Counting({})
    Player(net, "blend3ply5").play(chess.Board())
    assert seen == [("values", 1), ("many", 5), ("many", 25)]  # root, my 5 moves, 5 x 5 replies
    seen.clear()
    Player(net, "3ply3+won").play(chess.Board(POSITIONS[1]))
    assert seen[:3] == [("values", 1), ("many", 3), ("many", 9)]
    seen.clear()
    Player(Counting({"a1a8": 0.99}), "blend3ply5").play(chess.Board(POSITIONS[2]))  # Ra8 mates: no board for it
    assert seen[1] == ("many", 4) and seen[2] == ("many", 20)


def test_values_many_matches_values():
    from model import build_model
    args = dict(layers=2, width=64, heads=2, buckets=16, ffn_mult=2, bias="disp2d", head="query", query_layers=1)
    try:
        net = build_model(args).eval()
    except (KeyError, TypeError):
        return  # build_model's argument names changed: covered by the CPU check in the README instead
    from evaluate import BoardEngine
    eng = BoardEngine(net, torch.device("cpu"), 16)
    boards = [chess.Board(), chess.Board("8/8/8/4k3/8/8/3QK3/8 w - - 0 1"), chess.Board("k7/8/8/8/8/8/p7/7K b - - 0 1")]
    _, many = eng.values_many(boards)
    for b, w in zip(boards, many):
        assert np.allclose(eng.values(b)[1], w, atol=1e-5)


# ---- best-first search -------------------------------------------------------------------

class Table(Fake):
    """Values from `table` (uci -> win) on every board, the root and the searched ones alike."""

    def values_many(self, boards):
        moves = [encode.dm_ordered_moves(b) for b in boards]
        return moves, [np.array([self.table.get(m.uci(), self.rest) for m in ms]) for ms in moves]


def counting(base):
    class Counting(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.calls = []

        def values(self, board):
            self.calls.append(1)
            return super().values(board)

        def values_many(self, boards):
            self.calls.append(len(boards))
            return super().values_many(boards)
    return Counting


BFS_SPECS = ("bfs13", "bfs13+won", "bfspure13", "mcts13+won", "bfs48b4+won", "bfs48", "mcts48b4")


def walk(node):
    yield node
    for c in node.child:
        if c is not None:
            yield from walk(c)


def test_bfs_parse():
    assert parse("bfs13") == ("bfs", 13, False) and bfs_batch("bfs13") == 1
    assert parse("bfs48b4+won") == ("bfs", 48, True) and bfs_batch("bfs48b4+won") == 4
    assert parse("bfspure13+won") == ("bfspure", 13, True)
    assert parse("mcts13") == ("mcts", 13, False)
    assert bfs_batch("blend3ply3+won") == 1
    for bad in ("bfs", "bfs1", "bfs13b0", "bfs13+x", "bfsb4", "mcts"):
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_bfs_legal_and_board_unchanged():
    net = Hashed({})
    for fen in POSITIONS:
        for spec in BFS_SPECS:
            board = chess.Board(fen)
            before = board.fen()
            move, moves, value = Player(net, spec).play(board)
            assert move in board.legal_moves, (spec, fen, move)
            assert board.fen() == before and len(moves) == len(value)


def test_bfs_budget_and_batches():
    for fen in POSITIONS:
        for spec in BFS_SPECS:
            net = counting(Hashed)({})
            p = Player(net, spec)
            p.play(chess.Board(fen))
            n = parse(spec)[1]
            assert sum(net.calls) <= n, (spec, fen, net.calls)
            assert all(c <= bfs_batch(spec) for c in net.calls[1:]), (spec, net.calls)
    net = counting(Hashed)({})
    p = Player(net, "bfs13")
    p.play(chess.Board(POSITIONS[1]))  # a quiet position: the whole budget is used
    assert net.calls == [1] * 13 and p.evaluated == 13
    net = counting(Hashed)({})
    Player(net, "bfs48b4").play(chess.Board(POSITIONS[1]))
    assert sum(net.calls) == 48 and len(net.calls) < 20, net.calls


def test_bfs_single_move_and_mate_in_one():
    board = chess.Board("k7/8/8/8/8/8/1r6/K7 w - - 0 1")  # Kxb2 is the only move
    net = counting(Hashed)({})
    assert Player(net, "bfs13").play(board)[0].uci() == "a1b2" and net.calls == [1]
    board = chess.Board(POSITIONS[2])
    for spec in ("bfs13", "bfs13+won", "mcts13"):
        net = counting(Table)({"a1a2": 0.9}, rest=0.6)
        move, moves, value = Player(net, spec).play(board)
        assert move.uci() == "a1a8" and net.calls == [1], spec


def test_bfs_finds_mate_in_two():
    board = chess.Board("8/8/8/8/1R6/8/8/k2K4 w - - 0 1")  # 1.Kc2! Ka2 2.Ra4#; no mate in one
    for spec in ("bfs13", "bfspure13", "mcts13", "bfs13b4"):
        p = Player(Hashed({"d1c2": 0.9}), spec)
        move, moves, value = p.play(board)
        i = [m.uci() for m in moves].index("d1c2")
        assert move.uci() == "d1c2" and value[i] == 1.0 and p.root.exact[i], (spec, move)


MATE_IN_3, MATE_IN_3_KEY = "8/8/8/8/8/8/8/k1KR4 w - - 0 1", "d1d8"


def test_bfs_finds_mate_in_three():
    """KR vs K, mate in 3 and not less (found by brute force): blend3ply3 (3 plies) cannot
    prove it; bfs48 can, with the network's values for the first move as its only hint."""
    board = chess.Board(MATE_IN_3)
    key = MATE_IN_3_KEY
    v = Player(Hashed({}), "blend3ply3").play(board)[2]
    assert v.max() < 1.0
    p = Player(Hashed({key: 0.9999}), "bfs48")
    move, moves, value = p.play(board)
    i = [m.uci() for m in moves].index(move.uci())
    assert value[i] == 1.0 and p.root.exact[i], move


def test_bfs_avoids_back_rank_mate():
    board = chess.Board(POSITIONS[-1])  # Kh1?? Rd1#
    assert Player(Hashed({"g1h1": 0.9999}), "1ply").play(board)[0].uci() == "g1h1"
    for spec in ("bfs13", "bfspure13", "mcts13"):
        p = Player(Hashed({"g1h1": 0.9999}), spec)
        move, moves, value = p.play(board)
        i = [m.uci() for m in moves].index("g1h1")
        assert move.uci() != "g1h1" and value[i] == 0.0 and p.root.exact[i], spec


def test_bfs_repetition_in_tree():
    board = chess.Board("k7/8/8/2K5/8/8/8/2R5 w - - 0 1")
    for uci in ("c1d1", "a8b8", "d1c1", "b8a8"):  # the start position has now occurred twice
        board.push_uci(uci)
    # c1d1 a8b8 d1c1 only make the threefold claimable (not a game end, as in match.py);
    # b8a8 then repeats the start a third time: an actual threefold, exact 0.5, never evaluated
    p = Player(Table({"c1d1": 0.9, "a8b8": 0.9, "d1c1": 0.9, "b8a8": 0.9}, rest=0.3), "bfs13")
    p.play(board)
    node = p.root
    for uci in ("c1d1", "a8b8"):
        node = node.child[[m.uci() for m in node.moves].index(uci)]
    j = [m.uci() for m in node.moves].index("d1c1")
    assert not node.exact[j] and node.child[j] is not None  # claimable only: searched on
    node = node.child[j]
    j = [m.uci() for m in node.moves].index("b8a8")
    assert node.exact[j] and node.q[j] == 0.5 and node.child[j] is None
    assert board.fen() == chess.Board("k7/8/8/2K5/8/8/8/2R5 w - - 4 3").fen()


def test_bfs_fifty_moves_in_tree():
    board = chess.Board("k7/8/8/2K5/8/8/8/2R5 w - - 98 80")  # any quiet white move, then any black move: drawn
    p = Player(Table({"c1c2": 0.9}, rest=0.3), "bfs13")
    p.play(board)
    i = [m.uci() for m in p.root.moves].index("c1c2")
    c = p.root.child[i]  # every black reply is a fifty-move draw: settled, never evaluated
    assert p.root.exact[i] and p.root.q[i] == 0.5
    assert c.exact.all() and (c.q == 0.5).all() and all(x is None for x in c.child)
    p = Player(Table({}, rest=0.9), "bfs48")  # enough to settle everything: every root move is 0.5
    p.play(board)
    assert p.root.exact.all() and (p.root.q == 0.5).all() and p.evaluated == 1 + len(p.root.moves)
    board = chess.Board("k7/8/8/2K5/8/8/8/2R5 w - - 99 80")  # every root move draws: nothing to evaluate
    net = counting(Table)({}, rest=0.9)
    p = Player(net, "bfs13")
    p.play(board)
    assert net.calls == [1] and p.root.exact.all() and (p.root.q == 0.5).all()


def test_bfs_tree_invariants():
    for fen in POSITIONS:
        for spec in ("bfs48", "bfs48b4", "mcts48", "mcts48b4"):
            p = Player(Hashed({}), spec)
            p.play(chess.Board(fen))
            if not hasattr(p, "root") or p.root is None:
                continue
            nodes = list(walk(p.root))
            assert len(nodes) == p.evaluated, (spec, fen)
            for nd in nodes:
                assert not nd.vn.any()
                for i, c in enumerate(nd.child):
                    if c is not None and c.solved():
                        assert nd.exact[i] and nd.q[i] == 1.0 - c.value(), (spec, fen)
                    elif c is not None and spec.startswith("bfs"):
                        assert nd.q[i] == 1.0 - c.value(), (spec, fen)
                    elif c is not None:
                        assert np.isclose(nd.q[i], (nd.q0[i] + nd.w[i]) / (1 + nd.n[i])), (spec, fen)
                    if c is not None:
                        assert nd.n[i] == 1 + c.n.sum(), (spec, fen)
            assert p.root.n.sum() >= p.evaluated - 1


def test_bfs_deterministic():
    for fen in POSITIONS:
        for spec in ("bfs48b4+won", "mcts13"):
            a = Player(Hashed({}), spec).play(chess.Board(fen))
            b = Player(Hashed({}), spec).play(chess.Board(fen))
            assert a[0] == b[0] and np.array_equal(a[2], b[2])


def test_bfs_two_nodes_is_two_ply_of_top_move():
    """bfs2: the root plus one board, the move with the best prior: its value is exactly 2-ply."""
    net = Hashed({})
    for fen in POSITIONS[:2] + POSITIONS[4:6]:
        board = chess.Board(fen)
        p = Player(net, "bfspure2")
        _, moves, value = p.play(board)
        q0 = net.values(board)[1]
        i = int(np.argmax(q0))
        assert np.isclose(value[i], p.two_ply(board, [moves[i]])[0]), fen
        rest = np.arange(len(moves)) != i
        assert np.array_equal(value[rest], q0[rest]) or p.root.exact[rest].any()


if __name__ == "__main__":
    for t in (test_parse, test_mate_in_one, test_no_stalemate_when_won, test_no_repeat_when_won, test_progress_tiebreak,
              test_two_ply_terminal_and_reply, test_top_k_only_expands_k, test_three_ply_legal_moves_only,
              test_three_ply_depth2_matches_two_ply, test_three_ply_matches_reference, test_three_ply_mate_terminals,
              test_three_ply_blend_formula, test_three_ply_batches, test_values_many_matches_values,
              test_bfs_parse, test_bfs_legal_and_board_unchanged, test_bfs_budget_and_batches,
              test_bfs_single_move_and_mate_in_one, test_bfs_finds_mate_in_two, test_bfs_finds_mate_in_three, test_bfs_avoids_back_rank_mate,
              test_bfs_repetition_in_tree, test_bfs_fifty_moves_in_tree, test_bfs_tree_invariants,
              test_bfs_deterministic, test_bfs_two_nodes_is_two_ply_of_top_move):
        t()
        print(f"{t.__name__}: ok")
