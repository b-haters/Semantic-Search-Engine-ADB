"""Product quantization (PQ) for inner-product search, NumPy only.

A 64-dim vector is cut into M sub-vectors of 64/M dims. Each sub-space has 256
codewords, so a vector is stored as M bytes (one codeword index per sub-space).

Residual PQ: we encode r = x - c (x minus its cluster centroid). Because the
inner product is linear,
        q . x  ~=  q . c  +  sum_m  q_m . codeword[m][code_m]
and the table LUT[m][j] = q_m . codeword[m][j] does NOT depend on the cluster,
so ONE lookup table per query serves every cluster.

Counting (spec section 5.2):
  - codebook file read            -> codebook.nbytes bytes (M*256*(64/M)*4 = 64 KB)
  - building the LUT              -> M*256 comparisons of (64/M)*4 bytes each
  - scoring one candidate code    -> 1 comparison of M bytes (PQ code of M bytes)
"""
import numpy as np

from .kmeans import assign, kmeans

KS = 256


def train(R, M, iters=20, seed=0, verbose=False):
    """Trains M codebooks (M x 256 x dsub, float32) on residual sample R."""
    d = R.shape[1]
    dsub = d // M
    cb = np.empty((M, KS, dsub), dtype=np.float32)
    for m in range(M):
        cb[m] = kmeans(R[:, m * dsub:(m + 1) * dsub], KS, iters=iters,
                       spherical=False, seed=seed + m)
        if verbose:
            print(f"    pq sub-space {m + 1}/{M} trained", flush=True)
    return cb


def encode(R, cb):
    """uint8 codes (n x M) of residuals R (n x d)."""
    M, _, dsub = cb.shape
    codes = np.empty((len(R), M), dtype=np.uint8)
    for m in range(M):
        codes[:, m], _ = assign(np.ascontiguousarray(R[:, m * dsub:(m + 1) * dsub]),
                                cb[m], spherical=False)
    return codes


def lut(q, cb):
    """M x 256 table of sub-vector inner products q_m . codeword[m][j]."""
    M, _, dsub = cb.shape
    return np.einsum("mkd,md->mk", cb, np.asarray(q, np.float32).reshape(M, dsub))


def lut_dist_bytes(cb):
    """dist_bytes charged for building the LUT: M*256 comparisons of dsub*4 bytes."""
    M, ks, dsub = cb.shape
    return M * ks * dsub * 4


def scan_small(codes, table):
    """Same result as scan(), one fancy-index call: faster for a few hundred codes."""
    M = codes.shape[1]
    idx = codes.astype(np.intp) + (np.arange(M, dtype=np.intp) * KS)
    return table.reshape(-1)[idx].sum(axis=1, dtype=np.float32)


def scan(codes, table):
    """Approximate residual inner products for codes (n x M uint8)."""
    s = np.zeros(len(codes), dtype=np.float32)
    for m in range(codes.shape[1]):
        s += table[m][codes[:, m]]
    return s
