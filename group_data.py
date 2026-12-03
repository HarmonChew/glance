#!/usr/bin/env python3
"""Turn converted ChessBench into training arrays: one row per board, all its moves.

Runs after prepare_data.py (states + actions). Two steps:

boards   One pass over train/state_value_data.bag: per board its FEN hash, the 65
         tokens (encode.fen_tokens), whether Black is to move, and the state value.
         Written into 256 bucket files per worker: data/boards/bNNN.pK.bin (76-byte
         rows, BOARD dtype); each part writes pKofN.done when its files are synced,
         and boards/manifest.json {parts, records} is written once all parts are done.
group    Per bucket: all action records of that bucket from the 2,148 converted
         shards, sorted by (hash, move), joined with the bucket's boards by hash.
         Dropped and counted, never silently: boards with no action records (terminal
         positions, annotation timeouts), boards whose hash is not unique, boards with a
         duplicated move. Any action record without a board stops the bucket (it would
         mean missing boards: the converter already checked every record's board exists).
         On a random sample per bucket the full legal-move set is checked by decoding
         the tokens back into a python-chess board; the step stops if more than 0.1%
         of the sample is incomplete. Boards are shuffled within the bucket (buckets
         are random by hash) and written as memmap-able arrays in data/grouped/:
         bNNN.tokens (uint8 [N, 65]), bNNN.offsets (int64 [N+1]), bNNN.frm/to/promo
         (uint8 [M], mover's frame), bNNN.win (uint16 [M], ×65535), bNNN.sv (uint16 [N]),
         plus bNNN.json with the counts.

    nice -n 10 .venv/bin/python group_data.py boards --workers 4
    nice -n 10 .venv/bin/python group_data.py group --workers 2
"""
import argparse
import fcntl
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import chess
import numpy as np

import chessbench
import encode

BUCKETS, SHARDS = 256, 2148
CHUNK = 1 << 20
BOARD = np.dtype([("hash", "<u8"), ("tokens", "u1", (encode.BOARD_TOKENS,)), ("black", "u1"), ("sv", "<u2")])


def sv_path(data):
    return os.path.join(data, "chessbench", "train", "state_value_data.bag")


def write_atomic(path, text):
    with open(path + ".tmp", "w") as fp:
        fp.write(text)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(path + ".tmp", path)


def boards_part(job):
    data, part, parts = job
    out_dir = os.path.join(data, "boards")
    done = os.path.join(out_dir, f"p{part}of{parts}.done")
    if os.path.exists(done):
        return part, int(open(done).read())
    buf, ends = chessbench.bag_index(sv_path(data))  # no 4 GB starts array
    lo, hi = part * len(ends) // parts, (part + 1) * len(ends) // parts
    files = [open(os.path.join(out_dir, f"b{b:03d}.p{part}.bin"), "wb") for b in range(BUCKETS)]
    try:
        for a in range(lo, hi, CHUNK):
            e = np.array(ends[a:min(a + CHUNK, hi)])
            s = np.concatenate([[int(ends[a - 1]) if a else 0], e[:-1]])
            recs = np.empty(len(s), dtype=BOARD)
            recs["hash"] = chessbench.state_value_hashes(buf, s, e)
            win = np.ascontiguousarray(buf[e[:, None] - 8 + np.arange(8)]).view(">f8")[:, 0]
            if not ((0 <= win) & (win <= 1)).all():
                raise ValueError(f"state value outside [0, 1] near record {a}")
            recs["sv"] = np.rint(win * 65535)
            raw = bytes(buf[s[0]:e[-1]])  # one copy per chunk; slicing Python bytes is ~6x faster
            rel, fen_len = s - s[0], buf[s].astype(np.int64)
            for i in range(len(s)):
                fen = raw[rel[i] + 1:rel[i] + 1 + fen_len[i]].decode()
                recs["tokens"][i] = encode.fen_tokens(fen)
                recs["black"][i] = fen.split(" ", 2)[1] == "b"
            if recs["tokens"][:, :64].max() > encode.EP_PAWN:
                raise ValueError(f"unexpected board token near record {a}")
            bucket = (recs["hash"] >> np.uint64(56)).astype(np.int64)
            order = np.argsort(bucket, kind="stable")
            recs, bucket = recs[order], bucket[order]
            cut = np.searchsorted(bucket, np.arange(BUCKETS + 1))
            for b in range(BUCKETS):
                recs[cut[b]:cut[b + 1]].tofile(files[b])
        for f in files:
            f.flush()
            os.fsync(f.fileno())
    finally:
        for f in files:
            f.close()
    write_atomic(done, f"{hi - lo}\n")
    return part, hi - lo


def boards(args):
    out_dir = os.path.join(args.data, "boards")
    os.makedirs(out_dir, exist_ok=True)
    lock = open(os.path.join(out_dir, ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # held until exit
    except BlockingIOError:
        sys.exit("another group_data.py boards is running")
    start, total = time.time(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        for part, n in pool.map(boards_part, [(args.data, p, args.workers) for p in range(args.workers)]):
            total += n
            print(f"part {part}: {n:,} boards ({time.time() - start:.0f}s)", flush=True)
    write_atomic(os.path.join(out_dir, "manifest.json"), json.dumps({"parts": args.workers, "records": total}))
    print(f"boards: {total:,} in {time.time() - start:.0f}s", flush=True)


def shard_layout(path):
    """(dtype, data offset, record count, 257 bucket offsets) of a converted shard file."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = read(f)
        offset = f.tell()
        f.seek(offset + shape[0] * dtype.itemsize)
        return dtype, offset, shape[0], np.load(f)


def decode_board(tokens):
    """65 tokens → a python-chess Board in the mover's frame (the mover plays White)."""
    board = chess.Board(None)
    rights = 0
    for square in range(64):
        t = int(tokens[square])
        if t == encode.EMPTY:
            continue
        if t in (encode.MY_CASTLE_ROOK, encode.THEIR_CASTLE_ROOK):
            board.set_piece_at(square, chess.Piece(chess.ROOK, t == encode.MY_CASTLE_ROOK))
            rights |= chess.BB_SQUARES[square]
        elif t == encode.EP_PAWN:
            board.set_piece_at(square, chess.Piece(chess.PAWN, chess.BLACK))
            board.ep_square = square + 8
        else:
            kind = (t - 1) % 6 + 1
            board.set_piece_at(square, chess.Piece(kind, t <= encode.THEIRS))
    board.castling_rights = rights
    board.turn = chess.WHITE
    board.halfmove_clock = int(tokens[64]) - encode.CLOCK
    return board


def group_bucket(job):
    data, b, layouts, sample, dups, parts = job
    out = os.path.join(data, "grouped", f"b{b:03d}")
    if os.path.exists(out + ".json"):
        return json.load(open(out + ".json"))
    bd = np.concatenate([np.fromfile(os.path.join(data, "boards", f"b{b:03d}.p{k}.bin"), dtype=BOARD)
                         for k in range(parts)])
    acts = []
    for i, (dtype, offset, n, off) in layouts.items():
        recs = np.memmap(os.path.join(data, "actions", f"s{i:05d}.npy"), dtype=dtype, mode="r", offset=offset, shape=(n,))
        acts.append(np.array(recs[off[b]:off[b + 1]]))
    acts = np.concatenate(acts)
    acts = acts[np.lexsort((acts["move"], acts["hash"]))]
    stats = {"bucket": b, "boards_in": len(bd), "records_in": len(acts)}

    bd = bd[np.argsort(bd["hash"], kind="stable")]
    same = np.zeros(len(bd), bool)
    same[1:] |= bd["hash"][1:] == bd["hash"][:-1]
    same[:-1] |= bd["hash"][1:] == bd["hash"][:-1]
    same |= np.isin(bd["hash"], dups)
    stats["boards_dropped_duplicate_hash"] = int(same.sum())
    bd = bd[~same]

    keys, first, counts = np.unique(acts["hash"], return_index=True, return_counts=True)
    pos = np.minimum(np.searchsorted(bd["hash"], keys), max(len(bd) - 1, 0))
    matched = (bd["hash"][pos] == keys) if len(bd) else np.zeros(len(keys), bool)
    stats["records_without_board"] = int(counts[~matched].sum())
    if stats["records_without_board"]:  # the converter checked every record's board exists: boards are missing
        raise ValueError(f"bucket {b}: {stats['records_without_board']} action records have no board")
    dup_move = np.zeros(len(acts), bool)
    dup_move[1:] = (acts["hash"][1:] == acts["hash"][:-1]) & (acts["move"][1:] == acts["move"][:-1])
    group_dup = np.add.reduceat(dup_move, first) > 0
    stats["boards_dropped_duplicate_move"] = int((matched & group_dup).sum())
    keep = matched & ~group_dup
    stats["boards_without_moves"] = int(len(bd) - keep.sum() - stats["boards_dropped_duplicate_move"])
    keys, first, counts, rows = keys[keep], first[keep], counts[keep], bd[pos[keep]]

    rng = np.random.default_rng(b)
    perm = rng.permutation(len(keys))
    first, counts, rows = first[perm], counts[perm], rows[perm]
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    gather = np.repeat(first - offsets[:-1], counts) + np.arange(offsets[-1])
    moves = acts[gather]
    flip = np.repeat(rows["black"].astype(np.int64) * 56, counts)
    code = moves["move"].astype(np.int64)
    arrays = {"tokens": rows["tokens"], "offsets": offsets, "frm": ((code & 63) ^ flip).astype(np.uint8),
              "to": (((code >> 6) & 63) ^ flip).astype(np.uint8), "promo": (code >> 12).astype(np.uint8),
              "win": moves["win"], "sv": rows["sv"]}

    bad = 0
    for k in rng.choice(len(rows), size=min(sample, len(rows)), replace=False):
        board = decode_board(rows["tokens"][k])
        legal = {encode.encode_move(m, board) for m in board.legal_moves}
        s, e = offsets[k], offsets[k + 1]
        stored = set(zip(arrays["frm"][s:e].tolist(), arrays["to"][s:e].tolist(), arrays["promo"][s:e].tolist()))
        bad += legal != stored or len(stored) != e - s
    stats.update(boards_out=int(len(rows)), moves_out=int(offsets[-1]), sample_checked=int(min(sample, len(rows))),
                 sample_incomplete=int(bad), distinct_token_rows=int(len(np.unique(np.ascontiguousarray(rows["tokens"]).view(f"V{encode.BOARD_TOKENS}")))))
    if bad > 0.001 * max(1, stats["sample_checked"]):
        raise ValueError(f"bucket {b}: {bad} of {stats['sample_checked']} sampled boards have a wrong move set")
    for name, arr in arrays.items():
        with open(f"{out}.{name}.tmp", "wb") as fp:
            np.save(fp, np.ascontiguousarray(arr))
        os.replace(f"{out}.{name}.tmp", f"{out}.{name}.npy")
    write_atomic(out + ".json", json.dumps(stats))
    return stats


def group(args):
    os.makedirs(os.path.join(args.data, "grouped"), exist_ok=True)
    shards = [i for i in range(SHARDS) if os.path.exists(os.path.join(args.data, "actions", f"s{i:05d}.npy"))]
    if len(shards) < SHARDS and not args.partial:
        raise SystemExit(f"only {len(shards)}/{SHARDS} shards converted (use --partial for a test run)")
    manifest = os.path.join(args.data, "boards", "manifest.json")
    if not os.path.exists(manifest):
        raise SystemExit("run `group_data.py boards` to completion first (no boards/manifest.json)")
    manifest = json.load(open(manifest))
    _, ends = chessbench.bag_index(sv_path(args.data))
    if manifest["records"] != len(ends):
        raise SystemExit(f"boards manifest has {manifest['records']:,} records, the state-value file {len(ends):,}")
    layouts = {i: shard_layout(os.path.join(args.data, "actions", f"s{i:05d}.npy")) for i in shards}
    dups = np.load(os.path.join(args.data, "states", "duplicates.npy"))
    totals, failed, start = {}, [], time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(group_bucket, (args.data, b, layouts, args.sample, dups, manifest["parts"])): b
                   for b in range(args.first, args.last + 1)}
        for future in as_completed(futures):
            b = futures[future]
            try:
                stats = future.result()
            except Exception as e:
                failed.append(b)
                print(f"bucket {b}: FAILED ({e})", flush=True)
                continue
            for k, v in stats.items():
                if k != "bucket":
                    totals[k] = totals.get(k, 0) + v
            print(f"bucket {b}: {stats['boards_out']:,} boards, {stats['moves_out']:,} moves "
                  f"({time.time() - start:.0f}s)", flush=True)
    print("totals: " + json.dumps(totals), flush=True)
    if failed:
        sys.exit(f"failed buckets: {sorted(failed)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["boards", "group"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--first", type=int, default=0, help="group: first bucket")
    ap.add_argument("--last", type=int, default=BUCKETS - 1, help="group: last bucket")
    ap.add_argument("--sample", type=int, default=2000, help="group: boards per bucket checked against python-chess")
    ap.add_argument("--partial", action="store_true", help="group: allow missing shards (tests only)")
    args = ap.parse_args()
    boards(args) if args.cmd == "boards" else group(args)


if __name__ == "__main__":
    main()
