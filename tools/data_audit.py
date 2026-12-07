"""Audits geometry of OpenSubtitles embeddings: norms, global mean ||mu||,
singular value spectrum, and near-duplicate rate (top-1 cosine > 0.995)."""
import os
import sys
import numpy as np

DIM = 64


def audit(path: str, sample_n: int = 20_000):
    n = os.path.getsize(path) // (DIM * 4)
    X = np.memmap(path, dtype=np.float32, mode="r", shape=(n, DIM))
    mu = np.zeros(DIM, dtype=np.float64)
    chunk = 1_000_000
    for s in range(0, n, chunk):
        mu += np.asarray(X[s:min(s + chunk, n)], dtype=np.float64).sum(axis=0)
    mu /= n
    mu_norm = float(np.linalg.norm(mu))

    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(n, min(n, sample_n), replace=False))
    S = np.asarray(X[idx], dtype=np.float32)
    _, sv, _ = np.linalg.svd(S - mu.astype(np.float32), full_matrices=False)
    var_share_top8 = float((sv[:8] ** 2).sum() / (sv ** 2).sum())

    # Check near-duplicate rate on 500 random database vectors against 500k slice
    q_idx = np.sort(rng.choice(n, min(n, 500), replace=False))
    qv = np.asarray(X[q_idx], dtype=np.float32)
    top1 = np.full(len(q_idx), -np.inf, dtype=np.float32)
    for s in range(0, min(n, 2_000_000), 250_000):
        e = min(s + 250_000, n)
        blk = np.asarray(X[s:e], dtype=np.float32)
        sims = qv @ blk.T
        mask = (q_idx[:, None] == np.arange(s, e)[None, :])
        sims[mask] = -np.inf
        top1 = np.maximum(top1, sims.max(axis=1))

    print(f"=== Geometry Audit: {os.path.basename(path)} (N={n:,}) ===")
    print(f"  Global mean norm ||mu||       : {mu_norm:.4f} (||x - mu|| avg ~ {np.sqrt(max(0, 1 - mu_norm**2)):.4f})")
    print(f"  Centered PCA top-8 var share  : {var_share_top8:.2%}")
    print(f"  Sample top-1 nbr cos median   : {np.median(top1):.4f} | p90={np.percentile(top1, 90):.4f}")
    print(f"  Share with top-1 cos > 0.990  : {np.mean(top1 > 0.990):.2%}")
    print(f"  Share with top-1 cos > 0.995  : {np.mean(top1 > 0.995):.2%}")


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "OpenSubtitles_en_20M_emb_64.dat"
    audit(p)
