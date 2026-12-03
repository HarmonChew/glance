# Portions adapted from searchless_chess.
# Copyright 2025 DeepMind Technologies Limited
# See LICENSES/Apache-2.0.txt for the upstream license.
# The compatibility code was adapted to Python/NumPy and PyTorch.

"""The two networks: DeepMind's action-value transformer (`DMNet`, faithful to
searchless_chess/src/transformer.py so their checkpoints load), and ours
(`BoardNet`: one pass over the board scores every legal move).

Shared block, as DeepMind's: pre-LayerNorm, multi-head attention without a
causal mask (q/k/v/out projections without bias), SwiGLU MLP of width
ffn_mult × d, residual connections.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import encode


class Block(nn.Module):
    def __init__(self, d, heads, ffn_mult=4):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d, eps=1e-5)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d, eps=1e-5)
        self.w1 = nn.Linear(d, ffn_mult * d, bias=False)  # gate (silu)
        self.w2 = nn.Linear(d, ffn_mult * d, bias=False)
        self.w3 = nn.Linear(ffn_mult * d, d, bias=False)

    def forward(self, x, attn_bias=None):
        b, t, d = x.shape
        h = self.ln1(x)
        q, k, v = (proj(h).view(b, t, self.heads, d // self.heads).transpose(1, 2) for proj in (self.q, self.k, self.v))
        mask = None if attn_bias is None else attn_bias.to(q.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        h = self.ln2(x)
        return x + self.w3(F.silu(self.w1(h)) * self.w2(h))


class DMNet(nn.Module):
    """DeepMind's action-value model. Input: [B, 79] = 77 FEN tokens, the move,
    a dummy bucket (their "targets"); it is shifted right by one inside, as theirs.
    Output: log-probabilities of the win% buckets, [B, buckets]."""

    def __init__(self, d, layers, heads=8, buckets=128):
        super().__init__()
        self.d = d
        self.embed = nn.Embedding(len(encode.DM_MOVES), d)  # one vocabulary for FEN characters and moves
        self.pos = nn.Embedding(encode.DM_FEN_TOKENS + 2, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
        self.out = nn.Linear(d, buckets)

    def forward(self, seq):
        x = torch.cat([torch.zeros_like(seq[:, :1]), seq[:, :-1]], dim=1)
        h = self.embed(x) * math.sqrt(self.d) + self.pos.weight[: x.shape[1]]
        for block in self.blocks:
            h = block(h)
        return F.log_softmax(self.out(self.ln_f(h[:, -1])), dim=-1)


def displacement_index():
    """[65, 65] index into a 2-D displacement table: square pairs by (rank offset, file offset), 15 x 15 = 225
    entries; then clock→square 225, square→clock 226, clock→clock 227."""
    sq = torch.arange(64)
    dr = (sq[None, :] // 8 - sq[:, None] // 8) + 7
    df = (sq[None, :] % 8 - sq[:, None] % 8) + 7
    idx = torch.full((65, 65), 226, dtype=torch.long)
    idx[:64, :64] = dr * 15 + df
    idx[64, :64] = 225
    idx[64, 64] = 227
    return idx


class AttnBias(nn.Module):
    """Per-layer, per-head attention bias over the 65 board tokens. pair: a learned 65 x 65 table;
    disp2d: shared by all square pairs with the same (rank, file) offset; none: no bias."""

    def __init__(self, kind, layers, heads):
        super().__init__()
        self.kind = kind
        t = encode.BOARD_TOKENS
        if kind == "pair":
            self.table = nn.Parameter(torch.zeros(layers, heads, t, t))
        elif kind == "disp2d":
            self.table = nn.Parameter(torch.zeros(layers, heads, 228))
            self.register_buffer("index", displacement_index(), persistent=False)
        elif kind != "none":
            raise ValueError(f"unknown attention bias {kind}")

    def forward(self, layer):
        if self.kind == "pair":
            return self.table[layer]
        if self.kind == "disp2d":
            return self.table[layer][:, self.index]
        return None


class BoardNet(nn.Module):
    """Ours: 65 board tokens (encode.encode_board) → one representation per
    square; each legal move is read out of it. Moves come as a flat list over
    the batch: board_idx, frm, to, promo, all [M]. Output: logits [M, buckets].

    Heads (Stage 2 compares them):
      concat    MLP on [z_from ; z_to] plus a promotion embedding
      bilinear  (U z_from + e_promo) * (V z_to), then a linear map to the buckets
      query     each legal move becomes a token, started from its contextual from- and
                to-square vectors and the promotion (LayerNorm, then a linear map), that in
                the last `query_layers` blocks attends to its board's 65 tokens and itself
                (never to other moves), using each block's own weights; the board tokens
                still attend only to the board. Move-conditioned computation, as DeepMind's,
                at a fraction of the cost: the per-token work runs on the real moves only
                (no padding), and the last block updates only the moves.
    """

    def __init__(self, d, layers, heads=8, buckets=64, ffn_mult=4, bias="pair", head="concat", query_layers=1,
                 state_value=False):
        super().__init__()
        t = encode.BOARD_TOKENS
        self.head = head
        self.query_layers = query_layers if head == "query" else 0
        assert 0 <= self.query_layers < layers
        self.embed = nn.Embedding(encode.BOARD_VOCAB, d)
        nn.init.normal_(self.embed.weight, std=0.02)  # same scale as the positions
        self.pos = nn.Parameter(torch.randn(t, d) * 0.02)
        self.attn_bias = AttnBias(bias, layers, heads)
        self.blocks = nn.ModuleList(Block(d, heads, ffn_mult) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
        if head == "concat":
            self.head_in = nn.Linear(2 * d, d)
        elif head == "bilinear":
            self.head_from = nn.Linear(d, d)
            self.head_to = nn.Linear(d, d)
        elif head == "query":
            self.ln_q = nn.LayerNorm(d, eps=1e-5)
            self.head_in = nn.Linear(2 * d, d)  # the move token's start: [h_from ; h_to] at the first query block
        else:
            raise ValueError(f"unknown head {head}")
        self.promo = nn.Embedding(len(encode.PROMO), d)
        nn.init.normal_(self.promo.weight, std=0.02)  # as every other embedding, in every arm
        self.head_out = nn.Linear(d, buckets)
        self.state_value = state_value
        if state_value:  # train.py --loss-state-value (Phase C3). Built last, so every other weight starts as without it
            self.sv_ln = nn.LayerNorm(d, eps=1e-5)
            self.sv_out = nn.Linear(d, buckets)

    def forward(self, tokens, board_idx, frm, to, promo, return_sv=False):
        """Logits [M, buckets]; with return_sv (needs state_value=True) also the board's own value logits
        [B, buckets], read from the clock token (index 64) of the last board representation."""
        board_idx, frm, to, promo = (x.long() for x in (board_idx, frm, to, promo))  # uint8 would index as a mask
        h = self.embed(tokens.long()) + self.pos
        trunk = len(self.blocks) - self.query_layers
        for i in range(trunk):
            h = self.blocks[i](h, self.attn_bias(i))
        if self.head == "query":
            logits, h = self._query(h, board_idx, frm, to, promo, trunk)
        else:
            hf = self.ln_f(h)
            zf, zt = hf[board_idx, frm], hf[board_idx, to]
            if self.head == "concat":
                logits = self.head_out(F.gelu(self.head_in(torch.cat([zf, zt], dim=-1)) + self.promo(promo)))
            else:
                logits = self.head_out((self.head_from(zf) + self.promo(promo)) * self.head_to(zt))
        if not return_sv:
            return logits
        assert self.state_value, "return_sv needs a model built with state_value=True"
        return logits, self.sv_out(self.sv_ln(h[:, encode.BOARD_TOKENS - 1]))

    def _query(self, h, board_idx, frm, to, promo, trunk):
        """Move logits, and the board tokens h after the board updates of the query blocks (all but the last)."""
        b, t, d = h.shape
        counts = torch.bincount(board_idx, minlength=b)
        p = -(-int(counts.max()) // 16) * 16  # move slots per board, a multiple of 16: few distinct compiled shapes
        first = torch.cumsum(counts, 0) - counts
        order = torch.argsort(board_idx, stable=True)  # any move order works
        slot = torch.empty_like(board_idx)
        slot[order] = torch.arange(len(order), device=h.device) - first[board_idx[order]]
        hq = self.ln_q(h)
        m = self.head_in(torch.cat([hq[board_idx, frm], hq[board_idx, to]], dim=-1)) + self.promo(promo)
        allowed = torch.zeros(p, t + p, dtype=torch.bool, device=h.device)
        allowed[:, :t] = True  # a move sees its board
        allowed[:, t:] = torch.eye(p, dtype=torch.bool, device=h.device)  # and itself, never the other moves
        for i in range(trunk, len(self.blocks)):
            block = self.blocks[i]
            m = self._move_block(block, m, h, board_idx, slot, p, allowed)
            if i < len(self.blocks) - 1:  # the board's own update; the last block's board output is never read
                h = block(h, self.attn_bias(i))
        return self.head_out(F.gelu(self.ln_f(m))), h

    @staticmethod
    def _move_block(block, m, h, board_idx, slot, p, allowed):
        """One block for the move tokens m [M, d]: attention over their board's tokens h [B, 65, d] (keys and
        values from the block's input, as in one joint sequence) and themselves, then the MLP."""
        b, t, d = h.shape
        heads, dh = block.heads, d // block.heads
        hb = block.ln1(h)
        kb, vb = (proj(hb).view(b, t, heads, dh).transpose(1, 2) for proj in (block.k, block.v))
        hm = block.ln1(m)
        qm, km, vm = (proj(hm).view(-1, heads, dh) for proj in (block.q, block.k, block.v))

        def padded(x):
            return torch.zeros(b, p, heads, dh, device=x.device, dtype=x.dtype).index_put((board_idx, slot), x)

        q, k, v = (padded(x).transpose(1, 2) for x in (qm, km, vm))  # [B, heads, P, dh]
        a = F.scaled_dot_product_attention(q, torch.cat([kb, k.to(kb.dtype)], 2), torch.cat([vb, v.to(vb.dtype)], 2),
                                           attn_mask=allowed)
        m = m + block.o(a.transpose(1, 2)[board_idx, slot].reshape(-1, d))
        hm = block.ln2(m)
        return m + block.w3(F.silu(block.w1(hm)) * block.w2(hm))


class PerMoveNet(nn.Module):
    """The per-move baseline for Stage 2, on our encoding: one sequence per (board, move) = the 65 board
    tokens + one move token (from, to and promotion embeddings), value read at the move token, every layer
    move-conditioned (DeepMind's design without its FEN tokenizer, so the tokenizer is not a confound).
    Same interface as BoardNet: a flat move list in, logits [M, buckets] out; each move is its own sequence."""

    def __init__(self, d, layers, heads=8, buckets=64, ffn_mult=4, bias="pair"):
        super().__init__()
        t = encode.BOARD_TOKENS
        self.embed = nn.Embedding(encode.BOARD_VOCAB, d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.pos = nn.Parameter(torch.randn(t + 1, d) * 0.02)
        self.move_from = nn.Embedding(64, d)
        self.move_to = nn.Embedding(64, d)
        self.promo = nn.Embedding(len(encode.PROMO), d)
        for e in (self.move_from, self.move_to, self.promo):
            nn.init.normal_(e.weight, std=0.02)
        self.attn_bias = AttnBias(bias, layers, heads)
        self.blocks = nn.ModuleList(Block(d, heads, ffn_mult) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
        self.head_out = nn.Linear(d, buckets)

    def forward(self, tokens, board_idx, frm, to, promo):
        board_idx, frm, to, promo = (x.long() for x in (board_idx, frm, to, promo))
        board = self.embed(tokens.long()[board_idx])  # [M, 65, d]: one copy of the board per move
        move = self.move_from(frm) + self.move_to(to) + self.promo(promo)
        h = torch.cat([board, move[:, None]], dim=1) + self.pos
        t = encode.BOARD_TOKENS
        for i, block in enumerate(self.blocks):
            board_bias = self.attn_bias(i)
            bias = None
            if board_bias is not None:  # the board's bias; the move token's pairs get none
                bias = F.pad(board_bias, (0, 1, 0, 1))
            h = block(h, bias)
        return self.head_out(self.ln_f(h[:, t]))


def build_model(a):
    """A model from train.py's args (a dict; older checkpoints lack the Stage 2 keys)."""
    common = dict(d=a["width"], layers=a["layers"], heads=a["heads"], buckets=a["buckets"],
                  ffn_mult=a.get("ffn_mult", 4), bias=a.get("bias", "pair"))
    state_value = bool(a.get("loss_state_value", 0))  # Phase C3: a state-value head on the clock token
    if a.get("arch", "board") == "permove":
        assert not state_value, "--loss-state-value needs --arch board"
        return PerMoveNet(**common)
    return BoardNet(**common, head=a.get("head", "concat"), query_layers=a.get("query_layers", 1),
                    state_value=state_value)
