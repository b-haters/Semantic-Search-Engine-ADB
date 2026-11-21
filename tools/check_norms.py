"""Reports the length (L2 norm) distribution of the database and query vectors.

If every norm is ~1.0, dot product and cosine give the same ranking.
Otherwise the index and the ground truth must normalize the vectors.

Usage: python tools/check_norms.py [db.dat] [queries.dat ...]
"""
import os
import sys

import numpy as np

DIM = 64
CHUNK = 1_000_000


def norms_of(path):
    n = os.path.getsize(path) // (DIM * 4)
    mm = np.memmap(path, dtype=np.float32, mode="r", shape=(n, DIM))
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, CHUNK):
        out[s:s + CHUNK] = np.linalg.norm(np.asarray(mm[s:s + CHUNK], dtype=np.float64), axis=1)
    return out


def report(path):
    v = norms_of(path)
    q = np.percentile(v, [0, 1, 50, 99, 100])
    print(f"{os.path.basename(path)}  rows={len(v):,}")
    print(f"  min={q[0]:.4f}  p1={q[1]:.4f}  median={q[2]:.4f}  p99={q[3]:.4f}  max={q[4]:.4f}")
    print(f"  mean={v.mean():.4f}  std={v.std():.4f}  "
          f"share within 1e-3 of 1.0: {np.mean(np.abs(v - 1) < 1e-3):.2%}")


if __name__ == "__main__":
    paths = sys.argv[1:] or ["OpenSubtitles_en_20M_emb_64.dat", "test_1234_500_emb_64.dat"]
    for p in paths:
        report(p)
