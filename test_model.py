"""Checks for the Stage 2 models (CPU, a few seconds): .venv/bin/python test_model.py"""
import chess
import torch

import encode
from model import BoardNet, PerMoveNet, build_model, displacement_index


def batch(fens):
    tokens, bidx, frm, to, promo = [], [], [], [], []
    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        tokens.append(torch.from_numpy(encode.encode_board(board)))
        for move in board.legal_moves:
            f, t, p = encode.encode_move(move, board)
            bidx.append(i), frm.append(f), to.append(t), promo.append(p)
    return torch.stack(tokens), *(torch.tensor(x) for x in (bidx, frm, to, promo))


FENS = [chess.STARTING_FEN, "r3k2r/pPpp1ppp/8/8/8/8/PPPP1PPP/R3K2R w KQkq - 0 1",
        "8/P7/8/8/8/8/6k1/4K3 b - - 3 60"]


def models():
    torch.manual_seed(0)
    for head in ("concat", "bilinear", "query"):
        for bias in ("pair", "disp2d", "none"):
            yield BoardNet(32, 3, 4, 16, bias=bias, head=head, query_layers=2)
    for bias in ("pair", "disp2d"):
        yield PerMoveNet(32, 3, 4, 16, bias=bias)


def randomise(net):
    with torch.no_grad():  # the biases start at zero, which would hide indexing bugs
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return net.eval()


def test_shapes_and_backward():
    tok, bidx, f, t, p = batch(FENS)
    for net in models():
        out = net(tok, bidx, f, t, p)
        assert out.shape == (len(bidx), 16)
        out.sum().backward()
        assert all(q.grad is not None for q in net.parameters()), type(net)


def test_moves_are_independent():
    """A move's logits don't depend on the other moves or boards in the batch (order, subsets)."""
    tok, bidx, f, t, p = batch(FENS)
    for net in models():
        randomise(net)
        full = net(tok, bidx, f, t, p)
        perm = torch.randperm(len(bidx))
        assert torch.allclose(net(tok, bidx[perm], f[perm], t[perm], p[perm]), full[perm], atol=1e-5)
        keep = torch.arange(len(bidx)) % 3 == 0  # a subset of each board's moves
        assert torch.allclose(net(tok, bidx[keep], f[keep], t[keep], p[keep]), full[keep], atol=1e-5)
        one = bidx == 1  # board 1 alone
        assert torch.allclose(net(tok[1:2], torch.zeros(int(one.sum()), dtype=torch.long), f[one], t[one], p[one]),
                              full[one], atol=1e-5)


def test_heads_differ_by_move():
    tok, bidx, f, t, p = batch(FENS[:1])
    for net in models():
        out = randomise(net)(tok, bidx, f, t, p)
        assert (out - out[0]).abs().max() > 1e-4, "every move got the same logits"


def test_displacement_index():
    idx = displacement_index()
    for a in (0, 9, 27, 63):
        for b in (0, 7, 36, 56, 63):
            dr, df = b // 8 - a // 8, b % 8 - a % 8
            assert idx[a, b] == (dr + 7) * 15 + (df + 7)
    assert idx[64, 5] == 225 and idx[5, 64] == 226 and idx[64, 64] == 227
    assert idx.max() == 227 and idx.min() == 0


def test_build_model_defaults():
    old = dict(width=32, layers=2, heads=4, buckets=16)  # a v1 checkpoint's args, before the Stage 2 keys
    net = build_model(old)
    assert isinstance(net, BoardNet) and net.head == "concat" and net.attn_bias.kind == "pair"
    assert isinstance(build_model(dict(old, arch="permove")), PerMoveNet)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
