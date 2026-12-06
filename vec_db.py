"""
vec_db.py  --  HNSW-style on-disk graph index with PQ codes
               (Advanced Database Systems project 2026, semantic search)

The file is self-contained: it needs only NumPy, SciPy and the standard library.

Index (one folder, default "<database file name without .dat>_hnsw_index")
---------------------------------------------------------------------------
  layer0_<p>.bin  layer 0, split into files of PART_NODES nodes (each under 2 GB):
                  one block per database row (row number = vector id):
                  D0 x int32 neighbour ids
  codes.bin     N x M uint8: the PQ code of every database row, stored once
  layer<l>.bin  (l >= 1) one block per node of the upper layer l:
                  int32 row of the same node in layer l-1 | D1 x int32 neighbour rows
                  | D1 x M uint8 PQ codes of those neighbours
  top.bin       the smallest layer as a flat list: int32 row in the highest graph layer
                  | M uint8 PQ code
  codebook.bin  PQ codebooks, M x 256 x (64/M) float32 (64 KB)
  meta.bin      int32 [M, D0, D1, number of graph layers, PART_NODES]

Layer 0 keeps only ids and every code is stored once in codes.bin, so the 20M index
is about 3.1 GB. A search step reads the blocks of the nodes it expands, then the
codes of the neighbours it has NOT seen before (already-seen neighbours cost
nothing), and compares those codes with the query.

Query  (second parameter = ef = beam width of the search on layer 0)
---------------------------------------------------------------------
  1. read meta.bin and codebook.bin, build the query's 16 x 256 PQ lookup table
  2. score the top list, then walk greedily down the upper layers to an entry node
  3. batched beam search on layer 0: keep the best ef nodes, repeatedly expand the
     best not-yet-expanded ones (read their blocks, read and score the codes of
     their new neighbours) until every node in the list has been expanded
  4. read the float32 rows of the best R = clamp(ef/2, 50, 8000) from the database
     file and re-rank them exactly (float64 dot product, ties -> lowest id)

Submitted knob values (ef): 480, 640, 1216, 2432, 5888, 9728, 10752

Cost model (used for ranking):
    cost = bytes_read + C * dist_bytes / 256
    dist_bytes = distance_computations * bytes_per_vector_compared
where C = 100 and 256 = size in bytes of one float32 vector of dimension 64.
"""

import gc
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, List, Tuple

import numpy as np
from scipy import sparse

DIMENSION = 64                                   # embedding size
FLOAT32_ELEMENT_SIZE = np.dtype(np.float32).itemsize     # 4 bytes
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE             # 256 bytes per stored vector

INDEX_SUFFIX = "_hnsw_index"   # default index folder = <database path without .dat> + this

# ---- index shape (build time; the query reads M, D0, D1 back from meta.bin) ----
M = 16                  # PQ code bytes per vector (16 sub-vectors of 4 dims)
KS = 256                # codewords per PQ sub-space (one byte)
D0 = 32                 # neighbours per node in layer 0
PART_NODES = 10_000_000 # layer-0 nodes per file (keeps every index file under 2 GB)
D1 = 16                 # neighbours per node in the upper layers
LEVEL_RATIO = 32        # layer l+1 holds a random 1/LEVEL_RATIO of layer l
TOP_MAX = 2000          # stop adding layers once a layer has at most this many nodes

# ---- build settings ----
ALPHA = 1.2             # diversity-pruning slack (> 1 keeps more long edges)
KC = 40                 # exact k-NN candidates per point before pruning
T = 3                   # each point searches the members of its T closest clusters
CLUSTER_SIZE = 1200     # points per k-means cluster used to find candidates
SAMPLE = 1_000_000      # rows used to train the PQ codebooks
PQ_ITERS = 15           # k-means iterations for each PQ sub-space
GRAPH_KMEANS_ITERS = 10
CHUNK = 1_000_000       # rows per chunk when encoding / writing blocks
BIG_BYTES = 256 * 2**20     # edge arrays larger than this live in memory-mapped temp files
FWD_MEM = 1_000_000_000     # bytes of candidate lists kept in RAM at once (sets the passes)
ELEMENT_BUDGET = 1 << 25    # max floats in one (rows x centroids) score block (~128 MB)

# ---- query settings (all derived from the knob ef) ----
BATCH_DIV = 32          # nodes expanded per beam step = clamp(ef // BATCH_DIV, 1, BATCH_MAX)
BATCH_MAX = 256
READ_WORKERS = 6        # threads issuing small reads in parallel (measured fastest; 8 add lock contention)
R_FRAC = 0.5            # exact re-rank shortlist R = clamp(R_FRAC * ef, R_MIN, R_MAX)
R_MIN = 50
R_MAX = 8000


# ======================================================================
# Per-query reading and counting
# ======================================================================
class _QueryIO:
    """Reads index/database files for ONE query and counts everything.

    Created inside retrieve_one() and discarded when the query ends, so nothing
    survives between queries. Every read returns exactly the bytes it requested,
    and bytes_read is increased by the number of bytes the file actually returned.
    Every similarity computation is reported with dist(n, bytes_each)."""

    def __init__(self, workers):
        self.bytes_read = 0
        self.dist_bytes = 0
        self._workers = max(1, int(workers))
        self._files = {}
        self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for f in self._files.values():
            f.close()
        self._files.clear()
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def _file(self, path):
        f = self._files.get(path)
        if f is None:
            f = open(path, "rb")
            self._files[path] = f
        return f

    def read(self, path, offset_bytes, count, dtype):
        """One contiguous read of `count` items of `dtype` starting at a byte offset."""
        dtype = np.dtype(dtype)
        f = self._file(path)
        f.seek(int(offset_bytes))
        data = f.read(int(count) * dtype.itemsize)
        if len(data) != int(count) * dtype.itemsize:
            raise IOError(f"short read from {path}")
        self.bytes_read += len(data)
        return np.frombuffer(data, dtype=dtype)

    def read_all(self, path, dtype):
        """Reads a whole small file (meta, codebook, top list)."""
        dtype = np.dtype(dtype)
        return self.read(path, 0, os.path.getsize(path) // dtype.itemsize, dtype)

    def gather(self, path, index, item_bytes):
        """Reads the fixed-size records number `index` (sorted) of a file.

        The records are split among several threads, each with its own file handle,
        so that the SSD serves many requests at once. Returns a
        (len(index), item_bytes) uint8 array; counts exactly the bytes read."""
        index = np.asarray(index, dtype=np.int64)
        out = np.empty(len(index) * item_bytes, dtype=np.uint8)
        if len(index) == 0:
            return out.reshape(0, item_bytes)
        offsets = (index * item_bytes).tolist()
        view = memoryview(out)

        def work(a, b):
            got = 0
            with open(path, "rb", buffering=0) as f:
                seek, readinto = f.seek, f.readinto
                for r in range(a, b):
                    n = readinto(view[r * item_bytes:(r + 1) * item_bytes]) if seek(offsets[r]) >= 0 else 0
                    if n != item_bytes:
                        raise IOError(f"short read from {path}")
                    got += n
            return got

        k = min(self._workers, len(index))
        bounds = [len(index) * i // k for i in range(k + 1)]
        if k == 1:
            got = work(0, len(index))
        else:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self._workers)
            got = sum(self._pool.map(work, bounds[:-1], bounds[1:]))
        self.bytes_read += got
        return out.reshape(-1, item_bytes)

    def dist(self, n, bytes_each):
        """n similarity computations, each using `bytes_each` bytes of vector data."""
        self.dist_bytes += int(n) * int(bytes_each)


def _top_n(scores, n):
    """Indices of the n largest scores (unordered); safe when n >= len(scores)."""
    if n >= len(scores):
        return np.arange(len(scores))
    return np.argpartition(-scores, n)[:n]


# ======================================================================
# Similarity functions used by the query (each call is counted by the caller)
# ======================================================================
def _pq_lut(q, cb):
    """M x 256 table LUT[m][j] = q_m . codeword[m][j]: M*256 comparisons of
    (64/M)*4 bytes (one 4-dim float32 sub-vector each)."""
    m, _, dsub = cb.shape
    return np.einsum("mkd,md->mk", cb, np.asarray(q, np.float32).reshape(m, dsub))


def _pq_scores(codes, table):
    """Approximate inner products of n PQ codes (n x M uint8): n comparisons of M bytes."""
    m = codes.shape[1]
    idx = codes.astype(np.intp) + (np.arange(m, dtype=np.intp) * KS)
    return table.reshape(-1)[idx].sum(axis=1, dtype=np.float32)


def _exact_scores(rows, q64):
    """Exact float64 dot products of n float32 rows: n comparisons of 256 bytes."""
    return rows.astype(np.float64) @ q64


# ======================================================================
# k-means and product quantization (build time only)
# ======================================================================
def _f32(a):
    return np.asarray(a, dtype=np.float32)


def _assign(X, C, spherical=True, topk=1):
    """Best `topk` centroids of every row of X (X may be a memmap), best first.

    spherical: largest dot product; otherwise smallest Euclidean distance, computed
    as the largest x.c - |c|^2/2. Returns (labels, scores)."""
    C = np.ascontiguousarray(C, dtype=np.float32)
    k = len(C)
    half_norm = None if spherical else 0.5 * np.einsum("ij,ij->i", C, C)
    rows = max(1024, ELEMENT_BUDGET // k)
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


def _kmeans(X, k, iters, spherical=True, seed=0):
    """Lloyd's k-means on an in-memory sample X (n x d). Returns k x d centroids."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    n = len(X)
    rng = np.random.default_rng(seed)
    if k >= n:
        C = np.zeros((k, X.shape[1]), dtype=np.float32)
        C[:n] = X
        return C
    C = X[rng.choice(n, k, replace=False)].copy()
    for _ in range(iters):
        labels, _ = _assign(X, C, spherical)
        onehot = sparse.csr_matrix((np.ones(n, dtype=np.float32), (labels, np.arange(n))),
                                   shape=(k, n))
        sums = np.asarray(onehot @ X, dtype=np.float64)
        counts = np.bincount(labels, minlength=k)
        empty = counts == 0
        C = (sums / np.maximum(counts, 1)[:, None]).astype(np.float32)
        if empty.any():                          # re-seed empty clusters
            C[empty] = X[rng.choice(n, int(empty.sum()), replace=False)]
        if spherical:
            norm = np.linalg.norm(C, axis=1, keepdims=True)
            norm[norm == 0] = 1
            C = (C / norm).astype(np.float32)
    return C


def _pq_train(R, m, iters, seed):
    """m codebooks (m x 256 x 64/m float32), one k-means per sub-space."""
    dsub = R.shape[1] // m
    cb = np.empty((m, KS, dsub), dtype=np.float32)
    for j in range(m):
        cb[j] = _kmeans(R[:, j * dsub:(j + 1) * dsub], KS, iters, spherical=False,
                        seed=seed + j)
    return cb


def _pq_encode(R, cb):
    """uint8 PQ codes (n x m) of the rows of R."""
    m, _, dsub = cb.shape
    codes = np.empty((len(R), m), dtype=np.uint8)
    for j in range(m):
        codes[:, j], _ = _assign(np.ascontiguousarray(R[:, j * dsub:(j + 1) * dsub]),
                                 cb[j], spherical=False)
    return codes


# ======================================================================
# Graph construction (build time only). X is the database memmap (float32)
# or, for upper layers, the rows of that layer copied to RAM.
# ======================================================================
def _prune(V, Cids, Csim, D, alpha):
    """Diversity pruning of candidate lists (sorted best first) down to D ids.

    V: (b, k, 64) candidate vectors. Candidate c is dropped when an already kept,
    better candidate k satisfies alpha^2 * (1 - k.c) <= 1 - p.c, i.e. c is
    reachable through k (HNSW heuristic / Vamana rule; 1 - dot = half the squared
    distance of unit vectors). Free slots are refilled with the best dropped ones."""
    b, k = Cids.shape
    valid = (Cids >= 0) & np.isfinite(Csim)
    S = np.einsum("bid,bjd->bij", V, V)
    dpj = 1.0 - Csim
    keep = np.zeros((b, k), dtype=bool)
    keep[:, 0] = valid[:, 0]
    a2 = alpha * alpha
    for j in range(1, k):
        blocked = (keep[:, :j] & (a2 * (1.0 - S[:, :j, j]) <= dpj[:, j:j + 1])).any(1)
        keep[:, j] = valid[:, j] & ~blocked
    j = np.arange(k)[None, :]
    rank = np.where(keep, j, np.where(valid, k + j, 3 * k))
    order = np.argsort(rank, axis=1)[:, :D]
    out = np.full((b, D), -1, dtype=np.int32)
    w = order.shape[1]
    out[:, :w] = np.take_along_axis(Cids, order, 1)
    out[:, :w][np.take_along_axis(rank, order, 1) >= 3 * k] = -1
    return out


def _forward_edges(X, D, out, log, batch=8192):
    """Pruned k-NN lists written into out (n x D int32).

    Points are grouped by k-means (about CLUSTER_SIZE per cluster); every point is
    searched exactly against the members of ITS OWN T closest clusters. To bound
    memory the points are split into id ranges ("passes"); only one range's running
    candidate lists (KC ids + similarities per point) are in RAM at a time."""
    n = len(X)
    nc = max(1, n // CLUSTER_SIZE)
    rng = np.random.default_rng(3)
    C = _kmeans(_f32(X[np.sort(rng.choice(n, min(n, max(nc * 50, 10_000)), replace=False))]),
                nc, GRAPH_KMEANS_ITERS, spherical=True, seed=5)
    t = min(T, nc - 1)
    lab = _assign(X, C, topk=t)[0] if t >= 2 else _assign(X, C)[0][:, None]
    prim = lab[:, 0]                                     # cluster a point is a member of
    m_order = np.argsort(prim, kind="stable")
    m_off = np.searchsorted(prim[m_order], np.arange(nc + 1))
    del prim
    q_cluster = lab.ravel()                              # clusters a point searches
    q_order = np.argsort(q_cluster, kind="stable")
    q_point = (q_order // lab.shape[1]).astype(np.int32)   # ascending inside each cluster
    q_off = np.searchsorted(q_cluster[q_order], np.arange(nc + 1))
    del lab, q_cluster, q_order

    passes = max(1, math.ceil(n * KC * 8 / FWD_MEM))
    bounds = np.linspace(0, n, passes + 1).astype(np.int64)
    t0 = time.time()
    for p in range(passes):
        lo, hi = int(bounds[p]), int(bounds[p + 1])
        best_s = np.full((hi - lo, KC), -np.inf, dtype=np.float32)
        best_i = np.full((hi - lo, KC), -1, dtype=np.int32)
        for c in range(nc):
            seg = q_point[q_off[c]:q_off[c + 1]]
            a, b = np.searchsorted(seg, [lo, hi])
            qs = seg[a:b]
            mem = m_order[m_off[c]:m_off[c + 1]]
            if len(qs) == 0 or len(mem) == 0:
                continue
            S = _f32(X[qs]) @ _f32(X[mem]).T
            S[qs[:, None] == mem[None, :]] = -np.inf         # no self loops
            k = min(KC, len(mem))
            idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
            r = qs - lo
            ms = np.concatenate([best_s[r], np.take_along_axis(S, idx, 1)], 1)
            mi = np.concatenate([best_i[r], mem[idx].astype(np.int32)], 1)
            top = np.argpartition(-ms, KC - 1, axis=1)[:, :KC]
            best_s[r] = np.take_along_axis(ms, top, 1)
            best_i[r] = np.take_along_axis(mi, top, 1)
        o = np.argsort(-best_s, axis=1)
        best_s = np.take_along_axis(best_s, o, 1)
        best_i = np.take_along_axis(best_i, o, 1)
        best_i[~np.isfinite(best_s)] = -1
        for s in range(0, hi - lo, batch):
            e = min(s + batch, hi - lo)
            ids = best_i[s:e]
            out[lo + s:lo + e] = _prune(_f32(X[np.maximum(ids, 0)]), ids, best_s[s:e], D, ALPHA)
        del best_s, best_i
        if log:
            log(f"  forward edges: pass {p + 1}/{passes} done ({time.time() - t0:.0f}s)")


def _reverse_and_prune(X, fwd, D, out, log, inn_path=None, chunk=1_000_000, batch=8192):
    """Adds reverse edges (at most D incoming per node, streamed in chunks) and
    prunes the union of forward + incoming lists to D, written into out."""
    n = len(fwd)
    if inn_path:
        inn = np.lib.format.open_memmap(inn_path, mode="w+", dtype=np.int32, shape=(n, D))
        inn[:] = -1
    else:
        inn = np.full((n, D), -1, dtype=np.int32)
    counts = np.zeros(n, dtype=np.int64)
    for s in range(0, n, chunk):
        f = np.asarray(fwd[s:s + chunk])
        src = np.repeat(np.arange(s, s + len(f), dtype=np.int32), D)
        dst = f.ravel()
        ok = dst >= 0
        src, dst = src[ok], dst[ok]
        o = np.argsort(dst, kind="stable")
        src, dst = src[o], dst[o]
        rank = np.arange(len(dst)) - np.searchsorted(dst, dst, side="left") + counts[dst]
        keep = rank < D
        inn[dst[keep], rank[keep]] = src[keep]
        counts += np.bincount(dst, minlength=n)
    del counts
    if log:
        log("  reverse edges collected")
    for s in range(0, n, batch):
        P = np.arange(s, min(s + batch, n))
        ids = np.sort(np.concatenate([np.asarray(fwd[P]), inn[P]], 1), axis=1)
        ids[:, 1:][ids[:, 1:] == ids[:, :-1]] = -1           # drop duplicates
        V = _f32(X[np.maximum(ids, 0)])
        sims = np.einsum("bd,bkd->bk", _f32(X[P]), V)
        sims[ids < 0] = -np.inf
        o = np.argsort(-sims, axis=1)
        ids, sims = np.take_along_axis(ids, o, 1), np.take_along_axis(sims, o, 1)
        V = np.take_along_axis(V, o[:, :, None], 1)
        out[P] = _prune(V, ids, sims, D, ALPHA)
    del inn
    if log:
        log("  union pruned")


def _build_graph(X, D, tmp_dir, tag, log=None):
    """Graph of degree D over the rows of X. Large intermediate arrays live in
    memory-mapped files under tmp_dir. Returns an (n x D) int32 array of local row
    numbers, -1 = no neighbour (a memmap for big layers)."""
    n = len(X)
    big = n * D * 4 > BIG_BYTES

    def arr(name):
        if big:
            return np.lib.format.open_memmap(os.path.join(tmp_dir, f"{tag}_{name}.npy"),
                                             mode="w+", dtype=np.int32, shape=(n, D))
        return np.empty((n, D), dtype=np.int32)

    fwd = arr("fwd")
    _forward_edges(X, D, fwd, log)
    out = arr("out")
    inn_path = os.path.join(tmp_dir, f"{tag}_inn.npy") if big else None
    _reverse_and_prune(X, fwd, D, out, log, inn_path)
    del fwd
    gc.collect()                         # Windows cannot delete a file that is still mapped
    if big:
        os.remove(os.path.join(tmp_dir, f"{tag}_fwd.npy"))
        os.remove(inn_path)
    return out


# ======================================================================
class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        # Only simple values (strings) are stored. Nothing is read here.
        # The evaluator passes only database_file_path, so the index folder name is
        # derived from it when index_file_path is None.
        self.db_path = database_file_path
        self.index_path = index_file_path or (
            os.path.splitext(database_file_path)[0] + INDEX_SUFFIX)
        if new_db:
            # a new database: build the index over the existing database file
            self._build_index()

    # ------------------------------------------------------------------
    # Provided utilities
    # ------------------------------------------------------------------
    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def insert_records(self, rows: Annotated[np.ndarray, (int, DIMENSION)]):
        """Appends new rows to the database file and rebuilds the index.
        OPTIONAL: the evaluator does not call this."""
        num_old_records = self._get_num_records()
        num_new_records = len(rows)
        full_shape = (num_old_records + num_new_records, DIMENSION)
        mmap_vectors = np.memmap(self.db_path, dtype=np.float32, mode="r+", shape=full_shape)
        mmap_vectors[num_old_records:] = rows
        mmap_vectors.flush()
        del mmap_vectors
        self._build_index()

    def get_one_row(self, row_num: int) -> np.ndarray:
        """Reads ONE row from disk without loading the whole file."""
        offset = row_num * ROW_BYTES
        mmap_vector = np.memmap(self.db_path, dtype=np.float32, mode="r",
                                shape=(1, DIMENSION), offset=offset)
        return np.array(mmap_vector[0])

    def get_all_rows(self) -> np.ndarray:
        """Loads the ENTIRE database into memory at once (debugging only; never
        used by the index or by retrieval)."""
        num_records = self._get_num_records()
        vectors = np.memmap(self.db_path, dtype=np.float32, mode="r",
                            shape=(num_records, DIMENSION))
        return np.array(vectors)

    def _f(self, name):
        return os.path.join(self.index_path, name)

    # ------------------------------------------------------------------
    # Index building (reads the database, writes the index files, keeps nothing)
    # ------------------------------------------------------------------
    def _build_index(self):
        t0 = time.time()

        def log(s):
            print(f"[hnsw build {time.time() - t0:6.0f}s] {s}", flush=True)

        os.makedirs(self.index_path, exist_ok=True)
        tmp = self._f("tmp")
        os.makedirs(tmp, exist_ok=True)
        n = self._get_num_records()
        X = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))
        rng = np.random.default_rng(0)

        # 1. PQ codebooks (trained on a sample) and the code of every row
        cb = _pq_train(np.array(X[np.sort(rng.choice(n, min(SAMPLE, n), replace=False))]),
                       M, PQ_ITERS, seed=7)
        cb.tofile(self._f("codebook.bin"))
        codes = np.empty((n, M), dtype=np.uint8)
        for s in range(0, n, CHUNK):
            codes[s:s + CHUNK] = _pq_encode(np.array(X[s:s + CHUNK]), cb)
        log("PQ codes ready")

        # 2. layer membership: layers[l] = sorted global ids of the nodes of layer l
        layers = [np.arange(n)]
        while len(layers[-1]) > TOP_MAX:
            prev = layers[-1]
            layers.append(np.sort(rng.choice(prev, max(1, len(prev) // LEVEL_RATIO),
                                             replace=False)))
        n_graph = len(layers) - 1            # layers 0 .. n_graph-1 have graphs
        if n_graph == 0:                     # tiny database: one graph layer + top
            n_graph = 1
            layers.append(np.sort(rng.choice(n, max(1, n // LEVEL_RATIO), replace=False)))
        log(f"layer sizes {[len(l) for l in layers]}")

        # 3. one graph per layer, written as fixed-size blocks
        for l in range(n_graph):
            gids = layers[l]
            D = D0 if l == 0 else D1
            log(f"layer {l}: building graph on {len(gids):,} nodes, degree {D}")
            nbr = _build_graph(X if l == 0 else X[gids], D, tmp, f"l{l}", log)  # local rows
            deg_sum, deg_min = 0, D
            # layer 0 is split into files of PART_NODES nodes (each under 2 GB);
            # an upper layer is one file
            step = PART_NODES if l == 0 else len(gids)
            for p in range(0, len(gids), step):
                name = f"layer0_{p // step}.bin" if l == 0 else f"layer{l}.bin"
                with open(self._f(name), "wb") as f:
                    for s in range(p, min(p + step, len(gids)), CHUNK):
                        e = min(s + CHUNK, p + step, len(gids))
                        nb = np.array(nbr[s:e])      # a copy: no view keeps the memmap open
                        ok = nb >= 0
                        if l == 0:
                            # layer 0 block: D neighbour ids only (codes are in codes.bin)
                            f.write(np.where(ok, nb, -1).astype(np.int32).tobytes())
                        else:
                            # upper block: row in the layer below | D neighbour rows
                            #              | D neighbour PQ codes
                            c = codes[np.where(ok, gids[np.maximum(nb, 0)], 0)]
                            c[~ok] = 0
                            below = np.searchsorted(layers[l - 1], gids[s:e]).astype(np.int32)
                            f.write(np.concatenate([
                                below[:, None].view(np.uint8),
                                np.ascontiguousarray(nb, dtype=np.int32).view(np.uint8),
                                c.reshape(e - s, -1)], 1).tobytes())
                        deg = ok.sum(1)
                        deg_sum += int(deg.sum())
                        deg_min = min(deg_min, int(deg.min()))
            if l == 0:
                codes.tofile(self._f("codes.bin"))   # the PQ code of every row, once
            del nbr
            nb = ok = None
            gc.collect()                     # Windows cannot delete a file that is still mapped
            for name in os.listdir(tmp):
                if name.startswith(f"l{l}_"):
                    os.remove(os.path.join(tmp, name))
            log(f"layer {l} written; mean degree {deg_sum / len(gids):.1f}, min {deg_min}")

        # 4. top list and meta data
        top = layers[n_graph]
        below = np.searchsorted(layers[n_graph - 1], top).astype(np.int32)
        with open(self._f("top.bin"), "wb") as f:
            f.write(np.concatenate([below[:, None].view(np.uint8), codes[top]], 1).tobytes())
        np.array([M, D0, D1, n_graph, PART_NODES], dtype=np.int32).tofile(self._f("meta.bin"))
        del X
        os.rmdir(tmp)
        log(f"done; top list {len(top)} nodes")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     ef: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        """
        Top-k cosine search for ONE query with the on-disk graph.
        NO CACHE: every file is opened and read inside this call; nothing is kept
        on self or in globals.

        ef    : the TUNABLE parameter (2nd parameter) = beam width of the search on
                layer 0, i.e. how many candidate nodes the search keeps. Larger ef
                explores more of the graph and re-ranks more candidates
                (R = clamp(ef/2, 50, 8000)): higher recall, higher cost.
        top_k : number of neighbours to return (3rd parameter, default 10)

        Counted comparisons (bytes_per_vector_compared):
            PQ lookup table      : M*256 = 4,096 comparisons x 16 bytes (4-dim float32)
            PQ code of a node    : 16 bytes (uint8 code, M = 16)
            exact re-rank        : 256 bytes (float32 vector, 64 dims)
        """
        query = np.asarray(query, dtype=np.float32)
        if query.size != DIMENSION:
            raise ValueError(f"retrieve_one takes ONE query of {DIMENSION} values; "
                             f"got shape {query.shape}")
        q64 = query.reshape(-1).astype(np.float64)       # exact scores, as the reference
        q = query.reshape(-1) / np.linalg.norm(query)    # PQ table (scale does not change order)
        n = self._get_num_records()
        ef = max(top_k, int(ef))

        with _QueryIO(READ_WORKERS) as io:
            # 1. meta data, codebook, lookup table
            m, d0, d1, n_graph, part = (int(v) for v in io.read_all(self._f("meta.bin"), np.int32))
            cb = io.read_all(self._f("codebook.bin"), np.float32).reshape(m, KS, -1)
            table = _pq_lut(q, cb)
            io.dist(m * KS, cb.shape[2] * FLOAT32_ELEMENT_SIZE)

            # 2a. top list -> entry row in the highest graph layer
            top = io.read_all(self._f("top.bin"), np.uint8).reshape(-1, 4 + m)
            ts = _pq_scores(top[:, 4:], table)
            io.dist(len(top), m)
            best = int(np.argmax(ts))
            cur = int(top[best, :4].view(np.int32)[0])
            cur_s = float(ts[best])

            # 2b. greedy descent through the upper graph layers
            blk = 4 + d1 * 4 + d1 * m
            for l in range(n_graph - 1, 0, -1):
                while True:
                    buf = io.read(self._f(f"layer{l}.bin"), cur * blk, blk, np.uint8)
                    nb = buf[4:4 + d1 * 4].view(np.int32)
                    ok = nb >= 0
                    sc = _pq_scores(buf[4 + d1 * 4:].reshape(d1, m)[ok], table)
                    io.dist(len(sc), m)
                    if len(sc) and sc.max() > cur_s:
                        i = int(np.argmax(sc))
                        cur, cur_s = int(nb[ok][i]), float(sc[i])
                    else:
                        cur = int(buf[:4].view(np.int32)[0])     # same node, layer below
                        break

            # 3. batched beam search on layer 0 (rows = vector ids).
            # The result list holds at most ef nodes; each step expands the best
            # `batch` not-yet-expanded nodes; the search ends when every node in the
            # list has been expanded (HNSW's stop rule: no unexpanded candidate is
            # better than the worst kept result).
            blk0 = d0 * 4                                       # D0 neighbour ids
            batch = min(BATCH_MAX, max(1, ef // BATCH_DIV))
            codes_path = self._f("codes.bin")
            visited = np.zeros(n, dtype=bool)                   # 1 byte per row, this query only
            visited[cur] = True
            res_id = np.array([cur], dtype=np.int64)
            res_s = np.array([cur_s], dtype=np.float32)
            res_x = np.zeros(1, dtype=bool)                     # expanded?
            while True:
                n_open = int((~res_x).sum())
                if n_open == 0:
                    break
                pick = _top_n(np.where(res_x, -np.inf, res_s), min(batch, n_open))
                res_x[pick] = True
                ids = np.sort(res_id[pick])
                nb = np.concatenate([                           # one gather per part file
                    io.gather(self._f(f"layer0_{p}.bin"), ids[ids // part == p] - p * part, blk0)
                    for p in np.unique(ids // part)]).view(np.int32).reshape(-1)
                nb = nb[nb >= 0]
                new = np.unique(nb[~visited[nb]])               # sorted, dedupe within the batch
                if len(new) == 0:
                    continue
                visited[new] = True
                # read the PQ codes of the new neighbours only
                sc = _pq_scores(io.gather(codes_path, new, m), table)
                io.dist(len(sc), m)
                res_id = np.concatenate([res_id, new])
                res_s = np.concatenate([res_s, sc])
                res_x = np.concatenate([res_x, np.zeros(len(new), dtype=bool)])
                if len(res_id) > ef:
                    keep = _top_n(res_s, ef)
                    res_id, res_s, res_x = res_id[keep], res_s[keep], res_x[keep]

            # 4. exact re-rank of the best R candidates with their float32 rows
            r = min(R_MAX, max(R_MIN, int(R_FRAC * ef)))
            ids = np.unique(res_id[_top_n(res_s, r)])          # sorted, no duplicates
            rows = io.gather(self.db_path, ids, ROW_BYTES).view(np.float32)
            scores = _exact_scores(rows, q64)
            io.dist(len(scores), ROW_BYTES)
            order = np.lexsort((ids, -scores))[:top_k]          # ties -> lowest id
            result = [int(i) for i in ids[order]]
            return result, int(io.bytes_read), int(io.dist_bytes)

    def retrieve(self, queries: Annotated[np.ndarray, (int, DIMENSION)],
                 skip: int, top_k: int = 10) -> Tuple[List[List[int]], int, int]:
        """
        PROVIDED -- DO NOT CHANGE.
        Calls retrieve_one for every query and sums the counters, so costs are
        counted per query.

        Returns
        -------
        results    : list with one list of top_k row ids per query
        bytes_read : sum of bytes_read over all queries
        dist_bytes : sum of dist_bytes over all queries
        """
        queries = np.atleast_2d(np.asarray(queries, dtype=np.float32))
        results = []
        total_bytes_read = 0
        total_dist_bytes = 0
        for query in queries:
            result, bytes_read, dist_bytes = self.retrieve_one(query, skip, top_k)
            results.append(result)
            total_bytes_read += bytes_read
            total_dist_bytes += dist_bytes
        return results, total_bytes_read, total_dist_bytes

    # ------------------------------------------------------------------
    # Similarity measure (provided; kept for reference / checking)
    # ------------------------------------------------------------------
    def _cal_score(self, vec1, vec2):
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        return dot_product / (norm_vec1 * norm_vec2)


# ----------------------------------------------------------------------
# Cost and recall helpers (use them to check your own numbers)
# ----------------------------------------------------------------------
C = 100                     # exchange rate between computation and bytes
FLOAT32_VECTOR_BYTES = 256  # 64 * 4


def total_cost(bytes_read: int, dist_bytes: int) -> float:
    """cost = bytes_read + C * dist_bytes / 256"""
    return bytes_read + C * dist_bytes / FLOAT32_VECTOR_BYTES


def recall_at_k(results: List[List[int]], truth: List[List[int]]) -> float:
    """Mean fraction of the true top-k found, averaged over queries."""
    hits = [len(set(r) & set(t)) / len(t) for r, t in zip(results, truth)]
    return float(np.mean(hits))


if __name__ == "__main__":
    # Small self-test: builds the index over a RANDOM 30,000-row database of unit
    # vectors in a temp folder, compares with exact brute force, and cleans up.
    # It exercises the code path only; it says nothing about the real data.
    #
    # On the real data:
    #     db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)
    #     results, bytes_read, dist_bytes = db.retrieve(queries, 3584)
    import shutil
    import tempfile

    tmp_dir = tempfile.mkdtemp(prefix="vecdb_selftest_")
    demo_path = os.path.join(tmp_dir, "demo_db.dat")
    rng = np.random.default_rng(123)
    demo_rows = rng.standard_normal((30_000, DIMENSION)).astype(np.float32)
    demo_rows /= np.linalg.norm(demo_rows, axis=1, keepdims=True)
    demo_rows.tofile(demo_path)

    db = VecDB(database_file_path=demo_path, new_db=True)
    Q = rng.standard_normal((50, DIMENSION)).astype(np.float32)
    exact = demo_rows.astype(np.float64) @ Q.astype(np.float64).T
    truth = [list(np.lexsort((np.arange(len(demo_rows)), -exact[:, i]))[:10])
             for i in range(len(Q))]
    for ef in (480, 640, 1216, 2432, 5888, 9728, 10752):
        t0 = time.time()
        res, b, d = db.retrieve(Q, ef, 10)
        print(f"ef={ef:<5d} recall={recall_at_k(res, truth):.3f}  "
              f"cost/query={total_cost(b, d) / len(Q):,.0f}  "
              f"({1000 * (time.time() - t0) / len(Q):.1f} ms/query)")
    del db
    gc.collect()
    shutil.rmtree(tmp_dir, ignore_errors=True)
