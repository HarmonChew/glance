#!/usr/bin/env python3
"""Port DeepMind's released searchless_chess checkpoints to PyTorch, and prove
the port matches their own JAX code.

export   (run with .venv-jax/bin/python) restores data/checkpoints/<model>/<step>/params
         with orbax, saves the weights to data/checkpoints/<model>.npz, and runs
         DeepMind's own transformer (data/third_party/searchless_chess, imported
         unchanged) on every legal move of a set of reference boards, building the
         sequences with their own tokenizer and move vocabulary. Saves those
         sequences and log-probabilities to data/checkpoints/<model>-reference.npz.
check    (run with .venv/bin/python) loads the weights into model.DMNet, rebuilds
         the sequences with our encode.py, and requires: identical move vocabulary,
         identical sequences, log-probabilities within --tol. Then saves
         data/checkpoints/<model>.pt.

    .venv-jax/bin/python port_deepmind.py export --model 9M
    .venv/bin/python port_deepmind.py check --model 9M
"""
import argparse
import collections
import itertools
import json
import os
import sys
import types

import numpy as np

CONFIGS = {"9M": (8, 256), "136M": (8, 1024), "270M": (16, 1024)}  # layers, width; 8 heads (engines/constants.py)
REPO = "data/third_party/searchless_chess"
SPECIAL_FENS = [  # promotions (both colours, captures, underpromotion matters), castling, en passant, a mate-in-1
    "8/P7/8/8/8/8/8/k6K w - - 0 1",
    "1r5k/P7/8/8/8/8/6p1/K6R b - - 0 1",
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b Kq - 23 117",  # partial castling, Black to move, 3-digit fullmove
    "rnbqkbnr/pppp1ppp/8/8/3Pp3/5N2/PPP1PPPP/RNBQKB1R b KQkq d3 0 3",  # Black to move, en passant
    "4k3/8/8/8/8/8/8/4K2R w K - 99 150",  # clock 99
]


def reference_fens(n, positions):
    if n == 0:
        return SPECIAL_FENS
    with open(positions, encoding="utf-8") as fp:
        return SPECIAL_FENS + [json.loads(line)["fen"] for line in itertools.islice(fp, n)]


def import_deepmind():
    """DeepMind's modules, unchanged. constants.py needs apache_beam only for the
    data coders, so a stub with the one name transformer.py uses replaces it."""
    pkg = types.ModuleType("searchless_chess")
    pkg.__path__ = [os.path.abspath(REPO)]
    src = types.ModuleType("searchless_chess.src")
    src.__path__ = [os.path.abspath(os.path.join(REPO, "src"))]
    constants = types.ModuleType("searchless_chess.src.constants")
    constants.Predictor = collections.namedtuple("Predictor", "initial_params predict")
    sys.modules.update({"searchless_chess": pkg, "searchless_chess.src": src,
                        "searchless_chess.src.constants": constants})
    from searchless_chess.src import tokenizer, transformer, utils
    return tokenizer, transformer, utils


def export(args):
    import chess
    import jax
    import orbax.checkpoint as ocp

    tokenizer, transformer, utils = import_deepmind()
    root = os.path.abspath(f"data/checkpoints/{args.model}")
    step = max(int(s) for s in os.listdir(root) if s.isdigit())
    path = os.path.join(root, str(step), "params")
    ckpt = ocp.PyTreeCheckpointer()
    tree = ckpt.metadata(path)
    tree = getattr(tree, "item_metadata", tree)
    tree = getattr(tree, "tree", tree)
    params = ckpt.restore(path, restore_args=jax.tree_util.tree_map(
        lambda _: ocp.RestoreArgs(restore_type=np.ndarray), tree))
    flat = {f"{module}/{name}": np.asarray(value) for module, leaves in params.items() for name, value in leaves.items()}
    np.savez(f"data/checkpoints/{args.model}.npz", **flat)

    layers, width = CONFIGS[args.model]
    config = transformer.TransformerConfig(
        vocab_size=utils.NUM_ACTIONS, output_size=128, pos_encodings=transformer.PositionalEncodings.LEARNED,
        max_sequence_length=tokenizer.SEQUENCE_LENGTH + 2, num_heads=8, num_layers=layers, embedding_dim=width,
        apply_post_ln=True, apply_qk_layernorm=False, use_causal_mask=False)
    predictor = transformer.build_transformer_predictor(config)
    seqs, owner, moves = [], [], []
    fens = reference_fens(args.boards, args.positions)
    for b, fen in enumerate(fens):  # as engines/neural_engines.ActionValueEngine.analyse
        board = chess.Board(fen)
        legal = sorted(board.legal_moves, key=lambda m: utils.MOVE_TO_ACTION[m.uci()])
        token = tokenizer.tokenize(board.fen()).astype(np.int32)
        for m in legal:
            seqs.append(np.concatenate([token, [utils.MOVE_TO_ACTION[m.uci()]], [0]]))
            owner.append(b)
            moves.append(m.uci())
    seqs = np.stack(seqs).astype(np.int32)
    logp = np.concatenate([np.asarray(predictor.predict(params, None, seqs[i:i + 256]))[:, -1]
                           for i in range(0, len(seqs), 256)])
    np.savez(f"data/checkpoints/{args.model}-reference.npz", fens=np.array(fens), seqs=seqs, owner=np.array(owner),
             moves=np.array(moves), logp=logp.astype(np.float32), step=step,
             dm_moves=np.array([utils.ACTION_TO_MOVE[i] for i in range(utils.NUM_ACTIONS)]))
    print(f"{args.model} step {step}: {len(flat)} tensors, {sum(v.size for v in flat.values()) / 1e6:.1f}M params; "
          f"reference: {len(fens)} boards, {len(seqs)} (board, move) sequences")


def load_dm(model_name, npz_path):
    """DMNet with DeepMind's weights. Haiku names modules by creation order:
    layer i uses layer_norm_{2i}, layer_norm_{2i+1}, multi_head_dot_product_attention_{i}
    (linear = q, linear_1 = k, linear_2 = v, linear_3 = out) and the top-level
    linear_{3i}, linear_{3i+1}, linear_{3i+2} (gate, value, out of the MLP); the final
    LayerNorm is layer_norm_{2L} and the output layer linear_{3L}. Haiku stores
    Linear weights as [in, out]."""
    import torch
    from model import DMNet

    layers, width = CONFIGS[model_name]
    w = np.load(npz_path)
    name = lambda base, i: base if i == 0 else f"{base}_{i}"
    t = lambda key: torch.from_numpy(np.ascontiguousarray(w[key]))
    net = DMNet(width, layers)
    sd = {"embed.weight": t("embed/embeddings"), "pos.weight": t("embed_1/embeddings"),
          "ln_f.weight": t(f"{name('layer_norm', 2 * layers)}/scale"),
          "ln_f.bias": t(f"{name('layer_norm', 2 * layers)}/offset"),
          "out.weight": t(f"{name('linear', 3 * layers)}/w").T, "out.bias": t(f"{name('linear', 3 * layers)}/b")}
    for i in range(layers):
        mha = name("multi_head_dot_product_attention", i)
        for j, proj in enumerate("qkvo"):
            sd[f"blocks.{i}.{proj}.weight"] = t(f"{mha}/{name('linear', j)}/w").T
        for j, ln in enumerate(("ln1", "ln2")):
            sd[f"blocks.{i}.{ln}.weight"] = t(f"{name('layer_norm', 2 * i + j)}/scale")
            sd[f"blocks.{i}.{ln}.bias"] = t(f"{name('layer_norm', 2 * i + j)}/offset")
        for j, lin in enumerate(("w1", "w2", "w3")):
            sd[f"blocks.{i}.{lin}.weight"] = t(f"{name('linear', 3 * i + j)}/w").T
    if len(sd) != len(w.files):  # every checkpoint tensor used exactly once
        raise ValueError(f"{len(w.files)} checkpoint tensors but {len(sd)} mapped")
    net.load_state_dict({k: v.contiguous() for k, v in sd.items()}, strict=True)
    return net


def check(args):
    import chess
    import torch

    import encode

    ref = np.load(f"data/checkpoints/{args.model}-reference.npz")
    if list(ref["dm_moves"]) != encode.DM_MOVES:
        raise SystemExit("move vocabulary differs from DeepMind's")
    ours = []
    for fen in ref["fens"]:
        board = chess.Board(str(fen))
        ours.append(encode.dm_sequences(board, encode.dm_ordered_moves(board)))
    ours = np.concatenate(ours)
    if ours.shape != ref["seqs"].shape or (ours != ref["seqs"]).any():
        raise SystemExit("our sequences differ from DeepMind's tokenizer output")
    net = load_dm(args.model, f"data/checkpoints/{args.model}.npz").eval()
    with torch.no_grad():
        logp = torch.cat([net(torch.from_numpy(ours[i:i + 256])) for i in range(0, len(ours), 256)]).numpy()
    diff = np.abs(logp - ref["logp"]).max()
    win_ref = np.exp(ref["logp"]) @ encode.bucket_values(128)
    win_ours = np.exp(logp) @ encode.bucket_values(128)
    print(f"{args.model}: {len(ours)} sequences over {len(ref['fens'])} boards; sequences identical; "
          f"max |log-prob diff| {diff:.2e}; max |win% diff| {100 * np.abs(win_ref - win_ours).max():.4f} points")
    if not diff < args.tol:
        raise SystemExit(f"FAIL: difference {diff:.2e} >= {args.tol}")
    torch.save({"model": args.model, "step": int(ref["step"]), "state_dict": net.state_dict()},
               f"data/checkpoints/{args.model}.pt")
    print(f"saved data/checkpoints/{args.model}.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "check"])
    ap.add_argument("--model", choices=list(CONFIGS), required=True)
    ap.add_argument("--positions", help="optional JSONL with additional FENs for export")
    ap.add_argument("--boards", type=int, default=0, help="number of additional reference boards from --positions")
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    if args.boards < 0 or (args.boards and not args.positions):
        ap.error("--boards must be nonnegative and requires --positions when nonzero")
    export(args) if args.cmd == "export" else check(args)


if __name__ == "__main__":
    main()
