"""Checks for the optional move-choice losses (CPU, a few seconds): python test_losses.py

The off path (all three flags at 0) must be the loss as before C3: same value and same gradient, on fixed
float64 tensors, against a frozen copy of the pre-C3 loss_terms. Each arm is checked against a plain
per-board loop, and the state-value plumbing (sv carried per board through gather / slice / concat / to_device,
a value head on the clock token) is checked to stay aligned with the boards.
"""
import numpy as np
import torch
import torch.nn.functional as F

import encode
import train
from model import BoardNet, build_model

BUCKETS = 16


def reference_loss_terms(logits, win, buckets):
    """train.loss_terms as of commit 04ace36 (before C3), copied verbatim."""
    target = encode.hl_gauss(win, buckets)
    ce = -(target * F.log_softmax(logits.float(), dim=-1)).sum(-1)
    entropy = -(target * target.clamp_min(1e-12).log()).sum(-1)
    return ce.mean(), (ce - entropy).mean()


def fixed_batch(seed=0, counts=(1, 5, 29, 12, 2)):
    g = torch.Generator().manual_seed(seed)
    bidx = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    m = len(bidx)
    logits = (torch.randn(m, BUCKETS, generator=g, dtype=torch.float64) * 2).requires_grad_()
    win = torch.rand(m, generator=g, dtype=torch.float64).float()
    win[bidx == 2] = win[bidx == 2].max()  # a board where several moves tie for best
    win[-1] = win[-2]  # and one where all do
    sv_logits = torch.randn(len(counts), BUCKETS, generator=g, dtype=torch.float64).requires_grad_()
    sv = torch.rand(len(counts), generator=g).float()
    return logits, win, bidx, len(counts), sv_logits, sv


def centres():
    return torch.tensor(encode.bucket_values(BUCKETS), dtype=torch.float32)


def test_off_path_identical():
    """Flags off: training_loss == the pre-C3 loss, value and gradient, at float64 logits."""
    worst = 0.0
    for seed in range(5):
        logits, win, bidx, nb, _, _ = fixed_batch(seed)
        ref_loss, ref_kl = reference_loss_terms(logits, win, BUCKETS)
        (ref_grad,) = torch.autograd.grad(ref_loss, logits)
        for loss, kl, extra in (train.training_loss(logits, win, BUCKETS),
                                train.training_loss(logits, win, BUCKETS, bidx, nb, centres()),
                                (*train.loss_terms(logits, win, BUCKETS), {})):
            (grad,) = torch.autograd.grad(loss, logits)
            assert extra == {}
            diffs = [(loss - ref_loss).abs().item(), (kl - ref_kl).abs().item(), (grad - ref_grad).abs().max().item()]
            worst = max(worst, *diffs)
    print(f"  off path vs pre-C3 loss: max abs diff (loss, kl, grad) = {worst:.3g}")
    assert worst == 0.0


def test_off_path_model_unchanged():
    """Flags off: build_model gives the same weights (same seed) and outputs as with pre-C3 args; no new keys."""
    old = dict(width=32, layers=3, heads=4, buckets=BUCKETS, ffn_mult=4, bias="disp2d", head="query", query_layers=1)
    torch.manual_seed(0)
    a = build_model(old)
    torch.manual_seed(0)
    b = build_model(dict(old, loss_top_weight=0.0, loss_rank=0.0, loss_state_value=0.0))
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not any(k.startswith("sv_") for k in sa)


def per_board_reference(logits, win, bidx, nb, sv_logits, sv, top, rank_w, sv_w):
    """The plan's formulas, one board at a time, in float64."""
    target = encode.hl_gauss(win, BUCKETS).double()
    logp = F.log_softmax(logits.double(), -1)
    ce = -(target * logp).sum(-1)
    expected = logp.exp() @ centres().double()
    terms, ranks = [], []
    for b in range(nb):
        sel = bidx == b
        w = torch.exp(-(win[sel].double().max() - win[sel].double()) / top) if top else torch.ones(int(sel.sum()), dtype=torch.float64)
        w = w / w.mean()  # a board's weights average 1
        terms.append(w * ce[sel])
        p = torch.softmax(win[sel].double() / train.RANK_TEMP, 0)
        ranks.append(-(p * torch.log_softmax(expected[sel] / train.RANK_TEMP, 0)).sum())
    loss = torch.cat(terms).mean()  # over all moves, as the plain loss
    if rank_w:
        loss = loss + rank_w * torch.stack(ranks).mean()  # over boards
    if sv_w:
        loss = loss + sv_w * -(encode.hl_gauss(sv, BUCKETS).double() * F.log_softmax(sv_logits.double(), -1)).sum(-1).mean()
    return loss


def test_arms_match_reference():
    for top, rank_w, sv_w in ((0.10, 0, 0), (0, 0.5, 0), (0, 0, 0.1), (0.10, 0.5, 0.1), (1e9, 0, 0)):
        for seed in range(3):
            logits, win, bidx, nb, sv_logits, sv = fixed_batch(seed)
            loss, kl, extra = train.training_loss(logits, win, BUCKETS, bidx, nb, centres(), sv_logits, sv, top, rank_w, sv_w)
            ref = per_board_reference(logits, win, bidx, nb, sv_logits, sv, top, rank_w, sv_w)
            assert abs(loss.item() - ref.item()) < 1e-5 * max(1, abs(ref.item())), (top, rank_w, sv_w, loss.item(), ref.item())
            _, ref_kl = reference_loss_terms(logits, win, BUCKETS)
            assert kl.item() == ref_kl.item()  # the logged KL stays the plain one
            g1 = torch.autograd.grad(loss, (logits, sv_logits), allow_unused=True)
            g2 = torch.autograd.grad(ref, (logits, sv_logits), allow_unused=True)
            for a, b in zip(g1, g2):
                assert (a is None) == (b is None) and (a is None or (a - b).abs().max().item() < 1e-6)
            assert ("rank" in extra) == bool(rank_w) and ("sv_ce" in extra) == bool(sv_w)


def test_top_weights():
    _, win, bidx, nb, _, _ = fixed_batch(1)
    w = train.top_weights(win, bidx, nb, 0.10)
    means = torch.zeros(nb).index_add(0, bidx, w) / torch.bincount(bidx).float()
    assert torch.allclose(means, torch.ones(nb), atol=1e-6)
    sel = bidx == 2
    assert torch.allclose(w[sel][win[sel] == win[sel].max()], w[sel].max())  # the best moves weigh most


def test_rank_is_zero_gradient_when_model_matches():
    """softmax(e/T) == softmax(win/T) on every board: the rank term is at its minimum (its gradient wrt e is 0)."""
    win = torch.tensor([0.1, 0.5, 0.52, 0.9, 0.3])
    bidx = torch.tensor([0, 0, 0, 1, 1])
    e = (win.clone() + torch.tensor([0.2, 0.2, 0.2, -0.1, -0.1])).requires_grad_()  # a per-board shift changes nothing
    p = train.segment_log_softmax(win / train.RANK_TEMP, bidx, 2).exp()
    rank = torch.zeros(2).index_add(0, bidx, -p * train.segment_log_softmax(e / train.RANK_TEMP, bidx, 2)).mean()
    (g,) = torch.autograd.grad(rank, e)
    assert g.abs().max() < 1e-5


def grouped_dict():
    rng = np.random.default_rng(0)
    counts = np.array([3, 1, 4, 2, 5])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    m = offsets[-1]
    return dict(tokens=rng.integers(0, 10, (5, 65)).astype(np.uint8), offsets=offsets,
                frm=rng.integers(0, 64, m).astype(np.uint8), to=rng.integers(0, 64, m).astype(np.uint8),
                promo=np.zeros(m, np.uint8), win=(np.repeat(np.arange(5), counts) * 1000 + 7).astype(np.uint16),
                sv=(np.arange(5) * 1000 + 7).astype(np.uint16))  # board k: win and sv both k * 1000 + 7


def test_sv_plumbing_aligned():
    d = grouped_dict()
    chunk = train.gather(d, np.array([4, 0, 2, 1, 3]))
    chunk = train.concat_chunks(train.slice_chunk(chunk, 0, 2), train.slice_chunk(chunk, 2, 5))
    chunk = train.slice_chunk(chunk, 1, 5)
    tok, bidx, f, t, p, win, sv = train.to_device(chunk, torch.device("cpu"))
    assert len(sv) == len(tok) == 4
    assert torch.equal(sv[bidx], win)  # every move's board has the same value as the move: aligned
    assert torch.equal(tok, torch.from_numpy(d["tokens"][[0, 2, 1, 3]]))
    no_sv = {k: v for k, v in d.items() if k != "sv"}
    assert len(train.to_device(train.gather(no_sv, np.array([1, 0])), torch.device("cpu"))) == 6  # off: as before


def test_state_value_head():
    for head in ("concat", "bilinear", "query"):
        torch.manual_seed(0)
        plain = BoardNet(32, 3, 4, BUCKETS, bias="disp2d", head=head, query_layers=1)
        torch.manual_seed(0)
        net = BoardNet(32, 3, 4, BUCKETS, bias="disp2d", head=head, query_layers=1, state_value=True)
        sp, sn = plain.state_dict(), net.state_dict()
        assert all(torch.equal(sp[k], sn[k]) for k in sp) and set(sn) - set(sp) == {
            "sv_ln.weight", "sv_ln.bias", "sv_out.weight", "sv_out.bias"}  # the head is built last
        d = grouped_dict()
        tok, bidx, f, t, p, win, sv = train.to_device(train.gather(d, np.arange(5)), torch.device("cpu"))
        logits, sv_logits = net(tok, bidx, f, t, p, return_sv=True)
        assert sv_logits.shape == (5, BUCKETS) and torch.equal(logits, net(tok, bidx, f, t, p))
        assert torch.equal(logits, plain(tok, bidx, f, t, p))  # the move logits don't depend on the head
        loss, _, extra = train.training_loss(logits, win, BUCKETS, bidx, 5, centres(), sv_logits, sv, sv_weight=0.1)
        loss.backward()
        assert net.sv_out.weight.grad.abs().sum() > 0 and "sv_ce" in extra
    built = build_model(dict(width=32, layers=3, heads=4, buckets=BUCKETS, head="query", bias="disp2d",
                             loss_state_value=0.1))
    assert built.state_value
    built.load_state_dict(net.state_dict())  # a C3 checkpoint loads through build_model (evaluate.py's path)


if __name__ == "__main__":
    for test in (test_off_path_identical, test_off_path_model_unchanged, test_arms_match_reference, test_top_weights,
                 test_rank_is_zero_gradient_when_model_matches, test_sv_plumbing_aligned, test_state_value_head):
        test()
        print(f"{test.__name__}: ok")
