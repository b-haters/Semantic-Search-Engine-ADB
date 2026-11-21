"""Writes a random, seeded subset of the database as a new flat float32 file.

Rows of the full database are sorted alphabetically by sentence, so a
contiguous slice would be biased; a random sample is not. The sampled row ids
are kept in increasing order, and the new file is a normal database whose ids
are 0 .. n-1.

Usage: python tools/make_subset.py --n 5000000 --out subset_5M_emb_64.dat
"""
import argparse
import os

import numpy as np

DIM = 64
CHUNK = 1_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="OpenSubtitles_en_20M_emb_64.dat")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    total = os.path.getsize(a.db) // (DIM * 4)
    src = np.memmap(a.db, dtype=np.float32, mode="r", shape=(total, DIM))
    ids = np.sort(np.random.default_rng(a.seed).choice(total, a.n, replace=False))
    dst = np.memmap(a.out, dtype=np.float32, mode="w+", shape=(a.n, DIM))
    for s in range(0, a.n, CHUNK):
        dst[s:s + CHUNK] = src[ids[s:s + CHUNK]]
    dst.flush()
    np.save(a.out.replace(".dat", "_source_ids.npy"), ids)
    print(f"wrote {a.out}: {a.n:,} rows sampled from {total:,} (seed {a.seed})")


if __name__ == "__main__":
    main()
