"""Exact top-k ground truth for a query file (offline tool, not part of the index).

Step 1: a fast float32 scan of the whole database (GPU if available) keeps the
        best CAND candidates per query.
Step 2: those candidates are re-scored in float64 and ordered by
        (score desc, id asc), the same rule as the reference brute force.
The database vectors are unit length (see check_norms.py), so the dot product
is the cosine similarity.

Usage: python tools/ground_truth.py test_1234_500_emb_64.dat [more query files]
       [--db subset_5M_emb_64.dat --prefix 5M_]
Writes truth_<prefix><name>.npy, shape (Q, TOP_K) int64, next to each query file.
"""
import os
import sys
import time

import numpy as np

DIM = 64
TOP_K = 10
CAND = 100          # candidates kept by the float32 pass before exact re-scoring
CHUNK = 250_000     # database rows per block
DB_PATH = "OpenSubtitles_en_20M_emb_64.dat"


def load(path):
    n = os.path.getsize(path) // (DIM * 4)
    return np.memmap(path, dtype=np.float32, mode="r", shape=(n, DIM))


def candidates(db, queries):
    """Returns (Q, CAND) int64 ids of the best float32 scores."""
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        torch, dev = None, "numpy"
    print(f"  float32 pass on {dev}")
    nq = len(queries)
    if torch is not None:
        q = torch.from_numpy(np.ascontiguousarray(queries)).to(dev)
        best_s = torch.full((nq, CAND), -np.inf, device=dev)
        best_i = torch.full((nq, CAND), -1, dtype=torch.int64, device=dev)
        for s in range(0, len(db), CHUNK):
            block = torch.from_numpy(np.array(db[s:s + CHUNK])).to(dev)
            sc = q @ block.T
            ids = torch.arange(s, s + block.shape[0], device=dev).expand(nq, -1)
            all_s = torch.cat([best_s, sc], 1)
            all_i = torch.cat([best_i, ids], 1)
            top = torch.topk(all_s, CAND, dim=1).indices
            best_s, best_i = all_s.gather(1, top), all_i.gather(1, top)
        return best_i.cpu().numpy()
    best_s = np.full((nq, CAND), -np.inf, dtype=np.float32)
    best_i = np.full((nq, CAND), -1, dtype=np.int64)
    for s in range(0, len(db), CHUNK):
        block = np.asarray(db[s:s + CHUNK])
        all_s = np.concatenate([best_s, queries @ block.T], 1)
        ids = np.broadcast_to(np.arange(s, s + len(block)), (nq, len(block)))
        all_i = np.concatenate([best_i, ids], 1)
        top = np.argpartition(-all_s, CAND, axis=1)[:, :CAND]
        best_s = np.take_along_axis(all_s, top, 1)
        best_i = np.take_along_axis(all_i, top, 1)
    return best_i


def exact_topk(db, queries, cand):
    out = np.empty((len(queries), TOP_K), dtype=np.int64)
    for i, (q, ids) in enumerate(zip(queries, cand)):
        ids = np.sort(ids)
        scores = np.asarray(db[ids], dtype=np.float64) @ q.astype(np.float64)
        order = np.lexsort((ids, -scores))[:TOP_K]
        out[i] = ids[order]
    return out


def main(query_files, db_path=DB_PATH, prefix=""):
    db = load(db_path)
    print(f"database {db_path}: {len(db):,} rows")
    for qf in query_files:
        t0 = time.time()
        queries = np.array(load(qf))
        print(f"{qf}: {len(queries)} queries")
        cand = candidates(db, queries)
        truth = exact_topk(db, queries, cand)
        name = os.path.basename(qf).replace("_emb_64.dat", "")
        out = os.path.join(os.path.dirname(qf), f"truth_{prefix}{name}.npy")
        np.save(out, truth)
        print(f"  wrote {out} {truth.shape} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("queries", nargs="*", default=["test_1234_500_emb_64.dat"])
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--prefix", default="", help="output name prefix, e.g. 5M_")
    a = ap.parse_args()
    main(a.queries, a.db, a.prefix)
