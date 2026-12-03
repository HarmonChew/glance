#!/usr/bin/env python3
"""Download ChessBench (DeepMind's searchless_chess data), the released checkpoints
and the Lichess puzzle database into data/. Resumable and checked.

Groups:
  small    ChessBench test sets, the 10k puzzles, ECO openings, the 9M/136M/270M
           checkpoints, the Lichess puzzle database (~3.6 GB)
  puzzles  the 10k ChessBench puzzles (~4.7 MB)
  benchmark  the puzzles, ECO openings and action-value test set
  dm270m   the DeepMind 270M baseline checkpoint archive
  states   train/state_value_data.bag (38.6 GB; every training board once)
  cloning  train/behavioral_cloning_data.bag (36.3 GB; not needed for v1)
  actions  train/action_value-*-of-02148 shards --first..--last (1.1 TB in total)

Each file is downloaded to <name>.part (resuming a partial file with a Range
request), checked against the server's size and, for Google Cloud files, its
MD5, then renamed. Files without an MD5 (Lichess regenerates its puzzle file)
are never resumed, only restarted, so two versions cannot be spliced. Existing files are skipped, and so are action shards that
prepare_data.py has already converted and deleted (it leaves <name>.converted).
Before each file the script waits while free disk space is below --min-free-gb,
so a converter running alongside can catch up.

    python download.py small states actions --jobs 2
"""
import argparse
import base64
import fcntl
import hashlib
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

GCS = "https://storage.googleapis.com/searchless_chess"
TEST_ACTIONS = (f"{GCS}/data/test/action_value_data.bag", "chessbench/test/action_value_data.bag")
PUZZLES = (f"{GCS}/data/puzzles.csv", "chessbench/puzzles.csv")
OPENINGS = (f"{GCS}/data/eco_openings.pgn", "chessbench/eco_openings.pgn")
DM270M = (f"{GCS}/checkpoints/270M.zip", "checkpoints/270M.zip")
SMALL = [
    TEST_ACTIONS,
    (f"{GCS}/data/test/state_value_data.bag", "chessbench/test/state_value_data.bag"),
    (f"{GCS}/data/test/behavioral_cloning_data.bag", "chessbench/test/behavioral_cloning_data.bag"),
    PUZZLES,
    OPENINGS,
    (f"{GCS}/checkpoints/9M.zip", "checkpoints/9M.zip"),
    (f"{GCS}/checkpoints/136M.zip", "checkpoints/136M.zip"),
    DM270M,
    ("https://database.lichess.org/lichess_db_puzzle.csv.zst", "lichess/lichess_db_puzzle.csv.zst"),
]
STATES = [(f"{GCS}/data/train/state_value_data.bag", "chessbench/train/state_value_data.bag")]
CLONING = [(f"{GCS}/data/train/behavioral_cloning_data.bag", "chessbench/train/behavioral_cloning_data.bag")]
GROUPS = {
    "small": SMALL,
    "puzzles": [PUZZLES],
    "benchmark": [TEST_ACTIONS, PUZZLES, OPENINGS],
    "dm270m": [DM270M],
    "states": STATES,
    "cloning": CLONING,
}
CHUNK = 8 << 20


def action_shards(first, last):
    return [(f"{GCS}/data/train/action_value-{i:05d}-of-02148_data.bag",
             f"chessbench/train/action_value-{i:05d}-of-02148_data.bag") for i in range(first, last + 1)]


def head(url):
    """(size, md5 hex or None) from the server."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
        md5 = None
        for value in r.headers.get_all("x-goog-hash") or []:
            for part in value.split(","):
                key, _, b64 = part.strip().partition("=")
                if key == "md5":
                    md5 = base64.b64decode(b64).hex()
    return size, md5


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fp:
        while block := fp.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def wait_for_disk(path, min_free_gb):
    while shutil.disk_usage(path).free < min_free_gb * 2**30:
        print(f"waiting: under {min_free_gb} GiB free", flush=True)
        time.sleep(60)


def fetch(url, dest, args):
    if os.path.exists(dest) or os.path.exists(dest + ".converted"):
        return "skip"
    wait_for_disk(args.data, args.min_free_gb)
    size, md5 = head(url)
    part = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    start = time.time()
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size or (have and md5 is None):
        have = 0
    if have < size:
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        r = urllib.request.urlopen(req, timeout=120)
        if have and r.status != 206:  # server ignored the Range request: start over
            have = 0
        if have and not (r.headers.get("Content-Range", "").startswith(f"bytes {have}-")
                         and r.headers["Content-Range"].endswith(f"/{size}")):
            r.close()
            raise IOError(f"unexpected Content-Range {r.headers.get('Content-Range')!r}")
        with r, open(part, "ab") as fp:
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a second writer fails here, before truncating
            if not have:
                fp.truncate(0)
            while block := r.read(CHUNK):
                fp.write(block)
    got = os.path.getsize(part)
    if got != size:
        raise IOError(f"size {got} != {size}")
    if md5 and file_md5(part) != md5:
        os.remove(part)  # corrupt: start over next time
        raise IOError("md5 mismatch")
    os.rename(part, dest)
    took = time.time() - start
    return f"{size / 1e6:.0f} MB in {took:.0f}s ({(size - have) / 1e6 / max(took, 1e-9):.1f} MB/s){', md5 ok' if md5 else ''}"


def fetch_with_retries(job, args):
    url, rel = job
    dest = os.path.join(args.data, rel)
    for attempt in range(1, args.retries + 1):
        try:
            result = fetch(url, dest, args)
            if result != "skip":
                print(f"{rel}: {result}", flush=True)
            return True
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code not in (408, 429):  # 403/404: retrying won't help
                print(f"{rel}: FAILED ({e})", flush=True)
                return False
            error = e
        except Exception as e:  # network errors, short reads, checksum failures, a locked .part
            error = e
        if attempt < args.retries:
            wait = min(300, 10 * 2 ** (attempt - 1))
            print(f"{rel}: attempt {attempt} failed ({error}); retry in {wait}s", flush=True)
            time.sleep(wait)
    print(f"{rel}: FAILED after {args.retries} attempts ({error})", flush=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", choices=[*GROUPS, "actions"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--first", type=int, default=0, help="first action shard")
    ap.add_argument("--last", type=int, default=2147, help="last action shard")
    ap.add_argument("--jobs", type=int, default=2, help="parallel downloads")
    ap.add_argument("--min-free-gb", type=float, default=400, help="pause while free disk is below this (GiB)")
    ap.add_argument("--retries", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.data, exist_ok=True)
    jobs = []
    for group in args.groups:
        jobs += action_shards(args.first, args.last) if group == "actions" else GROUPS[group]
    jobs = list(dict.fromkeys(jobs))  # a group named twice must not give two writers per file
    start = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        ok = list(pool.map(lambda job: fetch_with_retries(job, args), jobs))
    print(f"done: {sum(ok)}/{len(ok)} files ok in {(time.time() - start) / 3600:.1f} h", flush=True)
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
