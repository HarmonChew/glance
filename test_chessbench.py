#!/usr/bin/env python3
"""Check chessbench.py against the plain decoder on the ChessBench test file.

Every record: the numpy decode (hash, move code, win) must equal the reference.
Also: every move code round-trips, a sample of moves is legal, distinct FENs get
distinct hashes, and the 256 buckets are evenly filled.

    python test_chessbench.py data/chessbench/test/action_value_data.bag
"""
import argparse
import collections

import chess
import numpy as np

import chessbench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("--legal-sample", type=int, default=100_000)
    args = ap.parse_args()
    buf, starts, ends = chessbench.open_bag(args.bag)
    got = np.concatenate([chessbench.parse_action_values(buf, starts[a:a + 300_000], ends[a:a + 300_000])
                          for a in range(0, len(starts), 300_000)])
    hash_of, moves = {}, collections.Counter()
    for k in range(len(starts)):
        fen, move, win = chessbench.decode_action_value(bytes(buf[starts[k]:ends[k]]))
        if fen not in hash_of:
            hash_of[fen] = chessbench.fen_hash_py(fen)
        assert got["hash"][k] == hash_of[fen], (k, fen)
        assert got["move"][k] == chessbench.move_code(move), (k, move)
        assert chessbench.move_uci(int(got["move"][k])) == move, (k, move)
        assert got["win"][k] == round(win * 65535), (k, win)
        moves[move] += 1
    print(f"{len(starts):,} records: numpy decode == reference; {len(moves)} distinct moves round-trip")

    rng = np.random.default_rng(0)
    for k in rng.choice(len(starts), size=min(args.legal_sample, len(starts)), replace=False):
        fen, move, _ = chessbench.decode_action_value(bytes(buf[starts[k]:ends[k]]))
        assert chess.Move.from_uci(move) in chess.Board(fen).legal_moves, (fen, move)
    print(f"{min(args.legal_sample, len(starts)):,} sampled moves legal")

    hashes = np.array(list(hash_of.values()), dtype=np.uint64)
    assert len(np.unique(hashes)) == len(hashes), "hash collision"
    counts = np.bincount((hashes >> np.uint64(56)).astype(np.int64), minlength=256)
    mean = len(hashes) / 256
    print(f"{len(hashes):,} FENs, no hash collision; bucket fill min {counts.min()} / max {counts.max()} "
          f"(mean {mean:.0f}, Poisson sd {mean ** 0.5:.0f})")
    assert counts.min() > mean - 6 * mean ** 0.5 and counts.max() < mean + 6 * mean ** 0.5, "uneven buckets"
    print("OK")


if __name__ == "__main__":
    main()
