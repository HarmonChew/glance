#!/usr/bin/env python3
"""Unit checks for encode.py (CPU, seconds). Runs as a script or under pytest.

    .venv/bin/python test_encode.py
"""
import math

import chess
import numpy as np
import torch

import encode


def test_same_from_both_sides():
    """A position and its colour-mirror (python-chess Board.mirror) encode identically,
    and so do their moves: the encoding only sees "mine" and "theirs"."""
    fens = [
        "r3k2r/pppq1ppp/2n2n2/3pp3/1b1PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 4 8",
        "r3k2r/pppq1ppp/2n2n2/3pp3/1b1PP3/2N2N2/PPPQ1PPP/R3K2R b Kq - 4 8",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "1r5k/P7/8/8/8/8/6p1/K6R b - - 37 60",
    ]
    for fen in fens:
        board = chess.Board(fen)
        mirror = board.mirror()
        assert (encode.encode_board(board) == encode.encode_board(mirror)).all(), fen
        ours = sorted(encode.encode_move(m, board) for m in board.legal_moves)
        theirs = sorted(encode.encode_move(m, mirror) for m in mirror.legal_moves)
        assert ours == theirs, fen


def test_special_tokens():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 17 30")
    t = encode.encode_board(board)
    assert t[chess.H1] == encode.MY_CASTLE_ROOK and t[chess.A1] == encode.PIECE[chess.ROOK]
    assert t[chess.A8] == encode.THEIR_CASTLE_ROOK and t[chess.H8] == encode.PIECE[chess.ROOK] + encode.THEIRS
    assert t[64] == encode.CLOCK + 17
    # Black to move: the board is mirrored, so Black's king (e8) sits on e1 in the mover's frame.
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b k - 0 30")
    t = encode.encode_board(board)
    assert t[chess.E1] == encode.PIECE[chess.KING] and t[chess.E8] == encode.PIECE[chess.KING] + encode.THEIRS
    assert t[chess.H1] == encode.MY_CASTLE_ROOK and t[chess.A1] == encode.PIECE[chess.ROOK]
    # En passant: only when the capture is legal; the pawn that moved two gets the token.
    board = chess.Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
    t = encode.encode_board(board)
    assert t[chess.F5] == encode.EP_PAWN and t[chess.D5] == encode.PIECE[chess.PAWN] + encode.THEIRS
    board = chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")
    t = encode.encode_board(board)
    assert t[chess.E4 ^ 56] == encode.EP_PAWN
    # No token when no capture is possible (after 1.e4), or when the capturing pawn is pinned.
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    assert encode.EP_PAWN not in encode.encode_board(board)
    board = chess.Board("8/8/8/KPp4r/8/8/8/7k w - c6 0 2")  # b5xc6 would expose the king on the 5th rank
    assert not board.has_legal_en_passant() and encode.EP_PAWN not in encode.encode_board(board)
    # Clock is exact and capped at 100.
    assert encode.encode_board(chess.Board("8/8/8/8/8/8/8/k6K w - - 99 120"))[64] == encode.CLOCK + 99
    assert encode.encode_board(chess.Board("8/8/8/8/8/8/8/k6K w - - 150 120"))[64] == encode.CLOCK + 100


def test_promotions():
    board = chess.Board("1r5k/P7/8/8/8/8/8/K7 w - - 0 1")
    moves = {m.uci(): encode.encode_move(m, board) for m in board.legal_moves}
    assert len({moves[f"a7{t}{p}"] for t in ("a8", "b8") for p in "qrbn"}) == 8  # all distinct
    assert moves["a7a8n"][2] == 1 and moves["a7b8q"][2] == 4 and moves["a7a8r"][2] == 3
    board = chess.Board("k7/8/8/8/8/8/p7/7K b - - 0 1")
    frm, to, promo = encode.encode_move(chess.Move.from_uci("a2a1q"), board)
    assert (frm, to, promo) == (chess.A2 ^ 56, chess.A1 ^ 56, encode.PROMO[chess.QUEEN]) == (chess.A7, chess.A8, 4)


def test_dm_layout():
    assert encode.DM_MOVES[:3] == ["a1b1", "a1c1", "a1d1"] and len(encode.DM_MOVES) == 1968
    # Reference tokens from DeepMind's own tokenizer.tokenize (searchless_chess 90ae0e6).
    expected = [11, 20, 30, 30, 30, 21, 30, 30, 20, 18, 18, 18, 22, 30, 18, 18, 18, 30, 30, 19, 30, 30, 19, 30, 30, 30,
                30, 30, 18, 18, 30, 30, 30, 30, 11, 30, 23, 23, 30, 30, 30, 30, 30, 25, 30, 30, 25, 30, 30, 23, 23, 23,
                27, 30, 23, 23, 23, 26, 30, 30, 30, 28, 30, 30, 26, 28, 22, 30, 30, 14, 3, 1, 2, 30, 1, 0, 5]
    t = encode.dm_tokenize("r3k2r/pppq1ppp/2n2n2/3pp3/1b1PP3/2N2N2/PPPQ1PPP/R3K2R b Kq e3 12 105")
    assert list(t) == expected


def test_values():
    for cp in (-900, -150, 0, 37, 400):
        assert abs(encode.cp_from_win(encode.win_from_cp(cp)) - cp) < 1e-6
    win = torch.tensor([0.0, 0.03, 0.5, 0.81, 1.0])
    t = encode.hl_gauss(win, 64)
    assert torch.allclose(t.sum(1), torch.ones(5)) and (t >= 0).all()
    centres = torch.tensor(encode.bucket_values(64), dtype=torch.float32)
    mean = t @ centres
    assert (mean[1:4] - win[1:4]).abs().max() < 1e-3  # unbiased away from the edges
    assert t[0].argmax() == 0 and t[4].argmax() == 63
    assert math.isclose(encode.bucket_values(4)[0], 0.125)
    # sigma = 0.75 bucket widths: the target entropy at an interior value is ~1.20 nats.
    t = encode.hl_gauss(torch.tensor([0.5 + 0.5 / 64]), 64)[0]
    assert abs(-(t * t.clamp_min(1e-12).log()).sum().item() - 1.20) < 0.02


def test_flat_move_list():
    """gather + to_device: board_idx, frm, to, promo, win stay aligned with each board."""
    import train
    boards = [chess.Board(), chess.Board("1r5k/P7/8/8/8/8/8/K7 w - - 0 1"), chess.Board("k7/8/8/8/8/8/p7/7K b - - 0 1")]
    tokens, offsets, frm, to, promo, win = [], [0], [], [], [], []
    for i, board in enumerate(boards):
        tokens.append(encode.encode_board(board))
        for j, move in enumerate(sorted(board.legal_moves, key=lambda m: m.uci())):
            f, t, p = encode.encode_move(move, board)
            frm.append(f), to.append(t), promo.append(p), win.append(i + j / 100)
        offsets.append(len(frm))
    d = dict(tokens=np.stack(tokens), offsets=np.array(offsets), frm=np.array(frm, np.uint8), to=np.array(to, np.uint8),
             promo=np.array(promo, np.uint8), win=np.array(win, np.float32))
    tok, bidx, f, t, p, w = train.to_device(train.gather(d, np.array([2, 0])), torch.device("cpu"))
    assert (tok[0].numpy() == tokens[2]).all() and (tok[1].numpy() == tokens[0]).all()
    assert (bidx == 0).sum() == offsets[3] - offsets[2] and (bidx == 1).sum() == 20
    assert ((w[bidx == 0] >= 2) & (w[bidx == 0] < 3)).all() and (w[bidx == 1] < 1).all()


if __name__ == "__main__":
    for test in (test_same_from_both_sides, test_special_tokens, test_promotions, test_dm_layout, test_values,
                 test_flat_move_list):
        test()
        print(f"{test.__name__}: ok")
