# Portions adapted from searchless_chess.
# Copyright 2025 DeepMind Technologies Limited
# See LICENSES/Apache-2.0.txt for the upstream license.
# The compatibility code was adapted to Python/NumPy and PyTorch.

"""Board, move and value encodings.

DeepMind layout (`dm`), ported exactly from searchless_chess/src/tokenizer.py and
utils.py so their checkpoints run unchanged: 77 FEN-character tokens, a vocabulary
of 1,968 moves, uniform win% buckets.

Our layout (`board`): 65 tokens, always from the side to move. When Black is to
move the board is mirrored rank-wise (square ^ 56) and colours are swapped, so
"my" pieces are the mover's. Castling rights and en passant are folded into the
squares: a rook that can still castle and a pawn that can be taken en passant
get their own tokens. Token 65 is the exact halfmove clock (0-100). Moves are
(from, to, promo) in the same mirrored frame. ChessBench's win probabilities are
already from the mover's side, so labels need no flipping.
"""
import math

import chess
import numpy as np
import torch

# ---------------------------------------------------------------- DeepMind layout

_DM_CHARS = list("0123456789abcdefghpnrkqPBNRQKw.")
_DM_INDEX = {c: i for i, c in enumerate(_DM_CHARS)}
DM_FEN_TOKENS = 77


def dm_tokenize(fen):
    """FEN → 77 tokens, exactly as searchless_chess tokenizer.tokenize."""
    board, side, castling, en_passant, halfmoves, fullmoves = fen.split(" ")
    out = []
    for ch in side + board.replace("/", ""):
        out += [_DM_INDEX["."]] * int(ch) if ch in "12345678" else [_DM_INDEX[ch]]
    out += [_DM_INDEX[c] for c in castling] if castling != "-" else []
    out += [_DM_INDEX["."]] * (4 - (len(castling) if castling != "-" else 0))
    out += [_DM_INDEX[c] for c in en_passant] if en_passant != "-" else [_DM_INDEX["."]] * 2
    out += [_DM_INDEX[c] for c in halfmoves + "." * (3 - len(halfmoves))]
    out += [_DM_INDEX[c] for c in fullmoves + "." * (3 - len(fullmoves))]
    assert len(out) == DM_FEN_TOKENS, fen
    return np.asarray(out, dtype=np.uint8)


def _dm_moves():
    """All 1,968 moves in DeepMind's order (utils._compute_all_possible_actions)."""
    moves = []
    board = chess.BaseBoard.empty()
    for square in range(64):
        targets = []
        for symbol in "QN":  # queen covers rook/bishop/pawn/king lines; knight its own
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
            targets += board.attacks(square)
        board.remove_piece_at(square)
        moves += [chess.square_name(square) + chess.square_name(t) for t in targets]
    files = "abcdefgh"
    for rank, next_rank in (("2", "1"), ("7", "8")):
        for i, f in enumerate(files):
            for nf in [f] + ([files[i - 1]] if i > 0 else []) + ([files[i + 1]] if i < 7 else []):
                moves += [f"{f}{rank}{nf}{next_rank}{p}" for p in "qrbn"]
    return moves


DM_MOVES = _dm_moves()
DM_MOVE_INDEX = {m: i for i, m in enumerate(DM_MOVES)}
assert len(DM_MOVES) == len(DM_MOVE_INDEX) == 1968


def dm_ordered_moves(board):
    """Legal moves in DeepMind's order (engine.get_ordered_legal_moves)."""
    return sorted(board.legal_moves, key=lambda m: DM_MOVE_INDEX[m.uci()])


def dm_sequences(board, moves):
    """[n, 79] int64: FEN tokens, the move, a dummy bucket (ActionValueEngine.analyse)."""
    fen = dm_tokenize(board.fen()).astype(np.int64)
    seq = np.zeros((len(moves), DM_FEN_TOKENS + 2), dtype=np.int64)
    seq[:, :DM_FEN_TOKENS] = fen
    seq[:, DM_FEN_TOKENS] = [DM_MOVE_INDEX[m.uci()] for m in moves]
    return seq


# ------------------------------------------------------------------- our layout

EMPTY = 0
PIECE = {chess.PAWN: 1, chess.KNIGHT: 2, chess.BISHOP: 3, chess.ROOK: 4, chess.QUEEN: 5, chess.KING: 6}
THEIRS = 6  # their pieces are 7..12
MY_CASTLE_ROOK, THEIR_CASTLE_ROOK, EP_PAWN = 13, 14, 15
CLOCK = 16  # token 65 is CLOCK + min(halfmove clock, 100)
BOARD_VOCAB = CLOCK + 101
BOARD_TOKENS = 65
PROMO = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def flip(square, board):
    """A square in the mover's frame."""
    return square if board.turn == chess.WHITE else square ^ 56


def encode_board(board):
    """chess.Board → 65 uint8 tokens from the mover's side."""
    out = np.zeros(BOARD_TOKENS, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        out[flip(square, board)] = PIECE[piece.piece_type] + (0 if piece.color == board.turn else THEIRS)
    for square in chess.scan_forward(board.clean_castling_rights()):  # rooks that can still castle
        mine = board.color_at(square) == board.turn
        out[flip(square, board)] = MY_CASTLE_ROOK if mine else THEIR_CASTLE_ROOK
    if board.ep_square is not None and board.has_legal_en_passant():
        pawn = board.ep_square + (-8 if board.turn == chess.WHITE else 8)  # the pawn that just moved two
        out[flip(pawn, board)] = EP_PAWN
    out[64] = CLOCK + min(board.halfmove_clock, 100)
    return out


_TOKEN_OF = bytes.maketrans(b".PNBRQKpnbrqk", bytes(range(13)))
_CASTLE = {  # castling letter → (square in the mover's frame, mine?) for White / Black to move
    "w": {"K": (7, True), "Q": (0, True), "k": (63, False), "q": (56, False)},
    "b": {"k": (7, True), "q": (0, True), "K": (63, False), "Q": (56, False)},
}


def fen_tokens(fen):
    """encode_board straight from a FEN string, ~10x faster, no python-chess. Valid for
    FENs that list an en passant square only when the capture is legal (python-chess's
    default, and ChessBench's) and castling rights only for rooks still on their squares."""
    board, side, castling, ep, clock = fen.split(" ")[:5]
    for d in "2345678":
        board = board.replace(d, "." * int(d))
    ranks = board.replace("1", ".").split("/")  # FEN lists rank 8 first
    if side == "w":
        squares = "".join(reversed(ranks))  # a1..h8
    else:
        squares = "".join(ranks).swapcase()  # mirrored ranks, colours swapped: Black's pieces are "mine"
    out = bytearray(squares.encode().translate(_TOKEN_OF)) + bytes([CLOCK + min(int(clock), 100)])
    if castling != "-":
        for letter in castling:
            square, mine = _CASTLE[side][letter]
            out[square] = MY_CASTLE_ROOK if mine else THEIR_CASTLE_ROOK
    if ep != "-":
        target = chess.parse_square(ep)
        pawn = target - 8 if side == "w" else target + 8
        out[pawn if side == "w" else pawn ^ 56] = EP_PAWN
    return np.frombuffer(bytes(out), dtype=np.uint8)


def encode_move(move, board):
    """(from, to, promo) in the mover's frame."""
    return flip(move.from_square, board), flip(move.to_square, board), PROMO[move.promotion]


# ---------------------------------------------------------------------- values

LICHESS_K = 0.00368208


def win_from_cp(cp):
    """Lichess / DeepMind: centipawns → win probability."""
    return 0.5 + 0.5 * (2 / (1 + math.exp(-LICHESS_K * cp)) - 1)


def cp_from_win(win, cap=0.999):
    """Inverse of win_from_cp, clipped so 0% / 100% stay finite (±18.8 pawns)."""
    win = min(max(win, 1 - cap), cap)
    return math.log(win / (1 - win)) / LICHESS_K


def bucket_values(k):
    """Centres of k uniform win% buckets (utils.get_uniform_buckets_edges_values)."""
    edges = np.linspace(0.0, 1.0, k + 1)
    return (edges[:-1] + edges[1:]) / 2


def hl_gauss(win, k, sigma_widths=0.75):
    """HL-Gauss targets [n, k] for win probabilities [n]: a Gaussian with
    sigma = 0.75 bucket widths, integrated over each bucket, renormalised to [0, 1]."""
    edges = torch.linspace(0.0, 1.0, k + 1, device=win.device, dtype=torch.float32)
    sigma = sigma_widths / k
    cdf = 0.5 * (1 + torch.erf((edges[None, :] - win[:, None].float()) / (sigma * math.sqrt(2))))
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / mass.sum(dim=1, keepdim=True)
