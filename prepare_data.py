#!/usr/bin/env python3
"""Convert ChessBench into training arrays, without keeping the raw 1.1 TB.

states    Hash every FEN of train/state_value_data.bag (530M boards, each once)
          and save the sorted, unique hashes to data/states/hashes.npy. Duplicate
          hashes (identical FENs or 64-bit collisions) are counted and reported.

actions   For each downloaded action-value shard (download.py renames a shard
          only after its MD5 check): decode every record with numpy
          (chessbench.parse_action_values), check a random sample against the
          plain decoder and python-chess, check that every record's board is in
          data/states/hashes.npy (the later join depends on it), sort the
          records by bucket (top byte of the FEN hash) and write
          data/actions/sNNNNN.npy holding two arrays: the records
          (chessbench.ACTION: hash, move, win) and 257 bucket offsets. Then
          write <shard>.converted (the record count) and delete the raw shard,
          in that order, so a restart never re-downloads a converted shard. A
          shard that fails a check keeps its raw file and is reported. With
          --watch it keeps going while download.py runs, and stops when every
          shard in --first..--last is converted or the download has finished.

The `group` step (join with the state-value file by hash, one bucket at a
time, into per-board arrays) comes with encode.py in Stage 1.

    nice -n 10 python prepare_data.py states
    nice -n 10 python prepare_data.py actions --watch --workers 2
"""
import argparse
import fcntl
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import chess
import numpy as np

import chessbench

SHARDS = 2148
BUCKETS = 256
CHUNK = 1 << 20  # records decoded per numpy pass (~1.2 GB of temporaries)


def shard_path(data, i):
    return os.path.join(data, "chessbench", "train", f"action_value-{i:05d}-of-{SHARDS:05d}_data.bag")


def out_path(data, i):
    return os.path.join(data, "actions", f"s{i:05d}.npy")


def hashes_path(data):
    return os.path.join(data, "states", "hashes.npy")


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def states(args):
    src = os.path.join(args.data, "chessbench", "train", "state_value_data.bag")
    buf, starts, ends = chessbench.open_bag(src)
    start = time.time()
    hashes = np.empty(len(starts), dtype=np.uint64)  # 530M × 8 B; peak memory ~10 GB in all
    for a in range(0, len(starts), CHUNK):
        hashes[a:a + CHUNK] = chessbench.state_value_hashes(buf, starts[a:a + CHUNK], ends[a:a + CHUNK])
    del buf, starts, ends
    hashes.sort()
    same = hashes[1:] == hashes[:-1]  # identical FENs or 64-bit collisions
    dups = hashes[1:][same]
    unique = hashes[np.concatenate([[True], ~same])]
    out = hashes_path(args.data)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(os.path.join(os.path.dirname(out), "duplicates.npy"), np.unique(dups))  # the group step drops these
    with open(out + ".tmp", "wb") as fp:
        np.save(fp, unique)
        fp.flush()
        os.fsync(fp.fileno())
    os.rename(out + ".tmp", out)
    print(f"{len(hashes):,} state-value records, {len(unique):,} distinct hashes, {len(dups):,} duplicates "
          f"(saved to duplicates.npy); {time.time() - start:.0f}s", flush=True)


def convert_shard(job):
    data, i, sample = job
    src = shard_path(data, i)
    buf, starts, ends = chessbench.open_bag(src)
    recs = np.concatenate([chessbench.parse_action_values(buf, starts[a:a + CHUNK], ends[a:a + CHUNK])
                           for a in range(0, len(starts), CHUNK)])
    rng = np.random.default_rng(i)
    for k in rng.choice(len(recs), size=min(sample, len(recs)), replace=False):
        fen, move, win = chessbench.decode_action_value(bytes(buf[starts[k]:ends[k]]))
        if not (chess.Move.from_uci(move) in chess.Board(fen).legal_moves
                and recs["hash"][k] == chessbench.fen_hash_py(fen)
                and recs["move"][k] == chessbench.move_code(move)
                and recs["win"][k] == round(win * 65535)):
            raise ValueError(f"record {k}: numpy decode disagrees with the reference ({fen} {move})")
    known = np.load(hashes_path(data), mmap_mode="r")
    pos = np.minimum(np.searchsorted(known, recs["hash"]), len(known) - 1)
    missing = int((known[pos] != recs["hash"]).sum())
    if missing:
        raise ValueError(f"{missing} records whose board is not in the state-value file")
    bucket = (recs["hash"] >> np.uint64(56)).astype(np.int64)
    order = np.argsort(bucket, kind="stable")
    recs = recs[order]
    offsets = np.searchsorted(bucket[order], np.arange(BUCKETS + 1))
    final = out_path(data, i)
    with open(final + ".tmp", "wb") as fp:
        np.save(fp, recs)
        np.save(fp, offsets)
        fp.flush()
        os.fsync(fp.fileno())
    os.rename(final + ".tmp", final)
    with open(src + ".converted", "w") as fp:
        fp.write(f"{len(recs)}\n")
        fp.flush()
        os.fsync(fp.fileno())
    fsync_dir(os.path.dirname(final))
    fsync_dir(os.path.dirname(src))
    os.remove(src)
    return len(recs)


def actions(args):
    out_dir = os.path.join(args.data, "actions")
    os.makedirs(out_dir, exist_ok=True)
    lock = open(os.path.join(out_dir, ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # held until exit
    except BlockingIOError:
        sys.exit("another prepare_data.py actions is running")
    while not os.path.exists(hashes_path(args.data)):
        if not args.watch:
            sys.exit("run `prepare_data.py states` first")
        time.sleep(60)
    wanted = range(args.first, args.last + 1)
    converted = lambda i: os.path.exists(shard_path(args.data, i) + ".converted")
    for i in wanted:  # a crash between the marker and the delete leaves the raw shard behind
        if converted(i) and os.path.exists(shard_path(args.data, i)) and os.path.exists(out_path(args.data, i)):
            os.remove(shard_path(args.data, i))
    start, records, failed, running = time.time(), 0, set(), {}
    # A done file from an earlier download run doesn't count.
    download_done = lambda: os.path.exists(args.download_done) and os.path.getmtime(args.download_done) > start
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            finished = download_done()  # read before the scan, so a last-moment shard is still seen
            for i in wanted:
                if (len(running) < args.workers and i not in failed and i not in running.values()
                        and not converted(i) and os.path.exists(shard_path(args.data, i))):
                    running[pool.submit(convert_shard, (args.data, i, args.sample))] = i
            if running:
                done, _ = wait(running, timeout=60, return_when=FIRST_COMPLETED)
                for future in done:
                    i = running.pop(future)
                    try:
                        records += future.result()
                        print(f"shard {i}: {sum(converted(j) for j in wanted)}/{len(wanted)} converted, "
                              f"{records / (time.time() - start):,.0f} records/s", flush=True)
                    except Exception as e:
                        failed.add(i)
                        print(f"shard {i}: FAILED, raw shard kept ({e})", flush=True)
                continue
            remaining = [i for i in wanted if not converted(i) and i not in failed]
            if not remaining or not args.watch or finished:
                break
            time.sleep(60)
    remaining = [i for i in wanted if not converted(i)]
    print(f"done: {len(wanted) - len(remaining)}/{len(wanted)} shards converted, {len(failed)} failed"
          + (f"; not converted: {remaining[:20]}{' ...' if len(remaining) > 20 else ''}" if remaining else ""),
          flush=True)
    sys.exit(1 if remaining else 0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("states")
    s.add_argument("--data", default="data")
    a = sub.add_parser("actions")
    a.add_argument("--data", default="data")
    a.add_argument("--first", type=int, default=0)
    a.add_argument("--last", type=int, default=SHARDS - 1)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--sample", type=int, default=500, help="records per shard checked against the reference")
    a.add_argument("--watch", action="store_true", help="wait for more shards until all are converted")
    a.add_argument("--download-done", default="logs/run-download.done",
                   help="with --watch, stop once this file exists and no shard is waiting")
    args = ap.parse_args()
    states(args) if args.cmd == "states" else actions(args)


if __name__ == "__main__":
    main()
