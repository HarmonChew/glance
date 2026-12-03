"""Read DeepMind's ChessBench .bag files (format of searchless_chess/src/bagz.py).

A .bag file is the records back to back, then an index: one little-endian int64
end offset per record, then the index start offset in the last 8 bytes. Records
are Apache Beam tuples: an action-value record is (varint length, FEN bytes,
varint length, UCI move bytes, big-endian float64 win probability); a
state-value record is (varint length, FEN bytes, float64).

parse_action_values() decodes a whole shard with numpy, without a Python loop
per record (15.3B records in total). decode_action_value() is the plain
per-record reference it is tested against.
"""
import struct

import numpy as np

FNV_OFFSET = np.uint64(0xCBF29CE484222325)
FNV_PRIME = np.uint64(0x100000001B3)
PROMO = {"": 0, "n": 1, "b": 2, "r": 3, "q": 4}
# Records of one shard, sorted by bucket: FEN hash, move (from | to << 6 | promo << 12,
# squares a1=0 .. h8=63, as written, not flipped), win probability × 65535.
ACTION = np.dtype([("hash", "<u8"), ("move", "<u2"), ("win", "<u2")])


def open_bag(path):
    """(bytes as a uint8 memmap, record start offsets, record end offsets)."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    index_start = int(np.frombuffer(data[-8:], dtype="<u8")[0])
    n = (len(data) - index_start) // 8
    ends = np.frombuffer(data, dtype="<i8", count=n, offset=index_start)
    if (len(data) - index_start) % 8 or n == 0 or ends[-1] != index_start:
        raise ValueError(f"{path}: not a bag file with its index at the end")
    starts = np.concatenate([[0], ends[:-1]])
    return data, starts, ends


def bag_index(path):
    """(bytes as a uint8 memmap, record end offsets as a view): like open_bag but without
    materialising the starts array (4 GB for the 530M-record state-value file)."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    index_start = int(np.frombuffer(data[-8:], dtype="<u8")[0])
    n = (len(data) - index_start) // 8
    ends = np.frombuffer(data, dtype="<i8", count=n, offset=index_start)
    if (len(data) - index_start) % 8 or n == 0 or ends[-1] != index_start:
        raise ValueError(f"{path}: not a bag file with its index at the end")
    return data, ends


def mix64(h):
    """splitmix64 finalizer, so the top byte (the bucket) is well spread."""
    with np.errstate(over="ignore"):
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return h ^ (h >> np.uint64(31))


def fen_hash_py(fen):
    """64-bit FNV-1a of the FEN's bytes, then mix64. Reference for the numpy version."""
    h = 0xCBF29CE484222325
    for b in fen.encode():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return int(mix64(np.array([h], dtype=np.uint64))[0])


def fen_hashes(data, fen_start, fen_len):
    """fen_hash_py for many FENs at once: fen_start/fen_len index into data."""
    width = int(fen_len.max())
    cols = np.minimum(fen_start[:, None] + np.arange(width), len(data) - 1)
    chars = np.ascontiguousarray(data[cols].T)  # [width, n]: one gather, then rows are contiguous
    h = np.full(len(fen_start), FNV_OFFSET, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for col in range(width):
            h = np.where(col < fen_len, (h ^ chars[col].astype(np.uint64)) * FNV_PRIME, h)
    return mix64(h)


def parse_action_values(data, starts, ends):
    """Decode action-value records: (hash, move code, win × 65535 as uint16)."""
    fen_len = data[starts].astype(np.int64)
    if (fen_len >= 128).any():
        raise ValueError("FEN length needs a multi-byte varint")
    fen_start = starts + 1
    mlen_pos = fen_start + fen_len
    move_len = data[mlen_pos].astype(np.int64)
    if not np.isin(move_len, (4, 5)).all() or not (mlen_pos + 1 + move_len + 8 == ends).all():
        raise ValueError("unexpected record layout")
    c = [data[mlen_pos + 1 + k].astype(np.int64) - ord("a1"[k % 2]) for k in range(4)]  # file, rank, file, rank
    if not all(((0 <= x) & (x < 8)).all() for x in c):
        raise ValueError("bad move square")
    frm = c[0] + 8 * c[1]
    to = c[2] + 8 * c[3]
    promo = np.zeros(len(starts), dtype=np.int64)
    five = move_len == 5
    p = data[mlen_pos[five] + 5]
    lut = np.full(256, -1, dtype=np.int64)
    for ch, code in PROMO.items():
        if ch:
            lut[ord(ch)] = code
    promo[five] = lut[p]
    if (promo < 0).any():
        raise ValueError("bad promotion piece")
    win_bytes = data[ends[:, None] - 8 + np.arange(8)]
    win = np.ascontiguousarray(win_bytes).view(">f8")[:, 0]
    if not ((0 <= win) & (win <= 1)).all():
        raise ValueError("win probability outside [0, 1]")
    out = np.empty(len(starts), dtype=ACTION)
    out["hash"] = fen_hashes(data, fen_start, fen_len)
    out["move"] = frm | (to << 6) | (promo << 12)
    out["win"] = np.rint(win * 65535)
    return out


def varint(b, i):
    shift = value = 0
    while True:
        c = b[i]
        i += 1
        value |= (c & 0x7F) << shift
        shift += 7
        if not c & 0x80:
            return value, i


def state_value_hashes(data, starts, ends):
    """FEN hashes of state-value records (varint length, FEN bytes, float64)."""
    fen_len = data[starts].astype(np.int64)
    if (fen_len >= 128).any() or not (starts + 1 + fen_len + 8 == ends).all():
        raise ValueError("unexpected state-value record layout")
    return fen_hashes(data, starts + 1, fen_len)


def decode_action_value(rec):
    """One record → (fen, uci move, win probability). Plain reference decoder."""
    n, i = varint(rec, 0)
    fen = rec[i:i + n].decode()
    i += n
    n, i = varint(rec, i)
    move = rec[i:i + n].decode()
    i += n
    return fen, move, struct.unpack(">d", rec[i:i + 8])[0]


def decode_state_value(rec):
    """One record → (fen, win probability)."""
    n, i = varint(rec, 0)
    return rec[i:i + n].decode(), struct.unpack(">d", rec[i + n:i + n + 8])[0]


def move_code(uci):
    sq = lambda s: (ord(s[0]) - ord("a")) + 8 * (ord(s[1]) - ord("1"))
    return sq(uci[0:2]) | (sq(uci[2:4]) << 6) | (PROMO[uci[4:]] << 12)


def move_uci(code):
    sq = lambda s: "abcdefgh"[s % 8] + "12345678"[s // 8]
    promo = {v: k for k, v in PROMO.items()}[(code >> 12) & 7]
    return sq(code & 63) + sq((code >> 6) & 63) + promo
