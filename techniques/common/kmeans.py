"""K-means in NumPy/SciPy only (allowed libraries), used at BUILD time.

spherical=True : vectors and centroids are unit length, assignment = largest dot
                 product (cosine k-means; right for the coarse clusters).
spherical=False: ordinary Euclidean k-means (right for PQ sub-vectors);
                 assignment = largest  x.c - |c|^2/2  (same as smallest distance).
"""
import time

import numpy as np
from scipy import sparse

ELEMENT_BUDGET = 1 << 25          # max floats in one (rows x k) score block (~128 MB)


def _normalize(c):
    n = np.linalg.norm(c, axis=1, keepdims=True)
    n[n == 0] = 1
    return (c / n).astype(np.float32)


def assign(X, C, spherical=True, topk=1, chunk=None):
    """Best `topk` centroids for every row of X (X may be a memmap).

    Returns (labels, scores): int32 / float32, shape (n,) if topk == 1 else (n, topk),
    ordered best first.
    """
    C = np.ascontiguousarray(C, dtype=np.float32)
    k = len(C)
    half_norm = None if spherical else 0.5 * np.einsum("ij,ij->i", C, C)
    rows = chunk or max(1024, ELEMENT_BUDGET // k)
    n = len(X)
    labels = np.empty((n, topk), dtype=np.int32)
    scores = np.empty((n, topk), dtype=np.float32)
    for s in range(0, n, rows):
        xb = np.asarray(X[s:s + rows], dtype=np.float32)
        sc = xb @ C.T
        if half_norm is not None:
            sc -= half_norm
        if topk == 1:
            lab = sc.argmax(1)[:, None]
        else:
            lab = np.argpartition(-sc, topk, axis=1)[:, :topk]
            order = np.argsort(-np.take_along_axis(sc, lab, 1), axis=1)
            lab = np.take_along_axis(lab, order, 1)
        labels[s:s + len(xb)] = lab
        scores[s:s + len(xb)] = np.take_along_axis(sc, lab, 1)
    if topk == 1:
        return labels[:, 0], scores[:, 0]
    return labels, scores


def centroid_sums(X, labels, k):
    """Per-cluster sums and counts with one sparse matrix product."""
    n = len(X)
    onehot = sparse.csr_matrix((np.ones(n, dtype=np.float32), (labels, np.arange(n))),
                               shape=(k, n))
    sums = np.asarray(onehot @ X, dtype=np.float64)
    counts = np.bincount(labels, minlength=k)
    return sums, counts


def kmeans(X, k, iters=20, spherical=True, seed=0, verbose=False, tag=""):
    """Lloyd's k-means on an in-memory sample X (n x d float32). Returns k x d centroids."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    n = len(X)
    rng = np.random.default_rng(seed)
    if k >= n:
        C = np.zeros((k, X.shape[1]), dtype=np.float32)
        C[:n] = X
        return C
    C = X[rng.choice(n, k, replace=False)].copy()
    t0 = time.time()
    for it in range(iters):
        labels, _ = assign(X, C, spherical)
        sums, counts = centroid_sums(X, labels, k)
        empty = counts == 0
        C = (sums / np.maximum(counts, 1)[:, None]).astype(np.float32)
        if empty.any():                          # re-seed empty clusters
            C[empty] = X[rng.choice(n, int(empty.sum()), replace=False)]
        if spherical:
            C = _normalize(C)
        if verbose:
            print(f"    kmeans{tag} k={k} iter {it + 1}/{iters} "
                  f"empty={int(empty.sum())} ({time.time() - t0:.0f}s)", flush=True)
    return C
