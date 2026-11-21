"""Technique 3: HNSW-style on-disk proximity graph with inline PQ codes.

Layers (like HNSW): layer 0 holds every row; layer l+1 holds a random 1/LEVEL_RATIO
of layer l; the smallest set ("top") is stored as a flat list.

Every node has a fixed-size block on disk holding its neighbours AND the
neighbours' PQ codes, so one hop is ONE small read plus D cheap PQ comparisons
(instead of D random reads of 256-byte vectors):
  layer0.bin   N blocks:      D0 x int32 neighbour ids | D0 x M uint8 codes
  layer<l>.bin n_l blocks:    int32 row in layer below | D1 x int32 neighbour rows
                              | D1 x M uint8 codes                (l >= 1)
  top.bin      n_top rows:    int32 row in highest graph layer | M uint8 code
  codebook.bin plain PQ codebooks (M x 256 x 64/M float32)
  meta.bin     int32 [M, D0, D1, number of graph layers]

BUILD: real HNSW inserts points one at a time, which would take
days in Python. Each layer's graph is instead built in vectorised batches; the
vectors are read from the database file through a memmap and the big edge arrays
are memory-mapped temp files (so 20M rows fit in a 16 GB machine):
  1. candidate neighbours = exact k-NN of every point against the members of its
     T closest k-means clusters (done in id-range passes to bound memory),
  2. Vamana/HNSW-style diversity pruning (keep c unless an already-kept
     neighbour k has ALPHA * d(k,c) <= d(p,c)) down to D neighbours,
  3. reverse edges are added and the union is pruned again.

QUERY (knob = ef = beam width on layer 0):
  greedy descent through the top list and upper layers, then a batched beam
  search on layer 0 with a result set of ef nodes scored by PQ; the best
  R(ef) are re-ranked exactly from the raw database.
"""

import gc
import math
import os
import time
from typing import Annotated, List, Tuple

import numpy as np

from techniques.common import pq
from techniques.common.counted_io import QueryIO, exact_rerank, top_n
from techniques.common.kmeans import assign, kmeans

DIMENSION = 64
ROW_BYTES = DIMENSION * 4

D0 = 24                 # layer-0 degree (24 beat 32 on the 5M subset: same score, 25% smaller)
D1 = 16                 # upper-layer degree
ALPHA = 1.2             # pruning slack (>1 keeps more long edges)
KC = 40                 # k-NN candidates per point before pruning
T = 3                   # closest clusters looked at per point when finding candidates
BUILD_DTYPE = np.float32  # float32: read straight from the database file (memmap, no RAM copy);
                          # float16 would halve RAM but hurts graph quality on near-duplicates
BIG_BYTES = 256 * 2**20  # edge arrays larger than this live in memory-mapped temp files
FWD_MEM = 1_000_000_000  # bytes of candidate lists kept in RAM at once (sets the number of passes)
CLUSTER_SIZE = 1200
LEVEL_RATIO = 32
TOP_MAX = 2000
M = 16
SAMPLE = 1_000_000
PQ_ITERS = 15
CHUNK = 1_000_000

BATCH_DIV = 32          # nodes expanded per beam step = clamp(ef // BATCH_DIV, 1, BATCH_MAX)
BATCH_MAX = 256
READ_WORKERS = 8        # threads issuing block reads in parallel (SSD queue depth)
R_FRAC = 0.5            # re-rank shortlist = clamp(R_FRAC*ef, R_MIN, R_MAX)
R_MIN = 50
R_MAX = 4000


# ----------------------------------------------------------------------
# graph construction helpers (build time only).  X is the float32 database
# memmap (layer 0) or the rows of an upper layer copied to RAM.
# ----------------------------------------------------------------------
def _f32(a):
    return np.asarray(a, dtype=np.float32)


def _prune(V, Cids, Csim, D, alpha):
    """Diversity pruning of candidate lists (sorted best first) down to D ids.

    V: (b, k, 64) candidate vectors. Candidate c is dropped when an already kept,
    better candidate k has ALPHA * d(k, c) <= d(p, c) (HNSW heuristic / Vamana
    rule); free slots are then refilled with the best dropped candidates."""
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

    Points are grouped by k-means (CLUSTER_SIZE points per cluster) and every point
    is searched exactly against the members of ITS OWN T closest clusters. To bound
    memory, the points are split into id ranges ("passes"); only one range's
    running candidate lists (KC ids + sims per point) are in RAM at a time."""
    n = len(X)
    nc = max(1, n // CLUSTER_SIZE)
    rng = np.random.default_rng(3)
    C = kmeans(_f32(X[np.sort(rng.choice(n, min(n, max(nc * 50, 10_000)), replace=False))]),
               nc, 10, spherical=True, seed=5)
    t = min(T, nc - 1)
    lab = assign(X, C, topk=t)[0] if t >= 2 else assign(X, C)[0][:, None]
    prim = lab[:, 0]
    m_order = np.argsort(prim, kind="stable")
    m_off = np.searchsorted(prim[m_order], np.arange(nc + 1))
    del prim
    q_cluster = lab.ravel()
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
    if log:
        log("  union pruned")


def build_graph(X, D, tmp_dir, tag, log=None):
    """Graph of degree D over the rows of X (float32 memmap or array). Large intermediate
    arrays live in memory-mapped files under tmp_dir. Returns a (n x D) int32 array
    (a memmap for big layers)."""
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
    gc.collect()
    if big:
        os.remove(os.path.join(tmp_dir, f"{tag}_fwd.npy"))
        os.remove(inn_path)
    return out


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        self.db_path = database_file_path
        self.index_path = index_file_path or (
            os.path.splitext(database_file_path)[0] + "_hnsw_index")
        if new_db:
            self._build_index()

    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def _f(self, name):
        return os.path.join(self.index_path, name)

    # ------------------------------------------------------------------
    def _build_index(self):
        t0 = time.time()
        log = lambda s: print(f"[hnsw build {time.time() - t0:6.0f}s] {s}", flush=True)
        os.makedirs(self.index_path, exist_ok=True)
        tmp = self._f("tmp")
        os.makedirs(tmp, exist_ok=True)
        n = self._get_num_records()
        db = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))
        rng = np.random.default_rng(0)

        # PQ codebooks (float32 sample) and codes of every row
        cb = pq.train(np.array(db[np.sort(rng.choice(n, min(SAMPLE, n), replace=False))]),
                      M, PQ_ITERS, seed=7)
        cb.tofile(self._f("codebook.bin"))
        codes = np.empty((n, M), dtype=np.uint8)
        copy = BUILD_DTYPE != np.float32
        X = np.empty((n, DIMENSION), dtype=BUILD_DTYPE) if copy else db
        for s in range(0, n, CHUNK):
            xb = np.array(db[s:s + CHUNK])
            codes[s:s + len(xb)] = pq.encode(xb, cb)
            if copy:
                X[s:s + len(xb)] = xb
        log("PQ codes ready; graph vectors " + ("copied to RAM" if copy else "read from the database file"))

        # layer membership: layers[l] = sorted global ids of layer l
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

        for l in range(n_graph):
            gids = layers[l]
            D = D0 if l == 0 else D1
            log(f"layer {l}: building graph on {len(gids):,} nodes, degree {D}")
            nbr = build_graph(X if l == 0 else X[gids], D, tmp, f"l{l}", log)   # local rows
            deg_sum, deg_min = 0, D
            with open(self._f(f"layer{l}.bin"), "wb") as f:
                for s in range(0, len(gids), CHUNK):
                    e = min(s + CHUNK, len(gids))
                    nb = np.array(nbr[s:e])          # a copy: no view keeps the memmap open
                    ok = nb >= 0
                    nb_gid = np.where(ok, gids[np.maximum(nb, 0)], 0)
                    c = codes[nb_gid]
                    c[~ok] = 0
                    parts = []
                    if l > 0:   # row of the same node in the layer below
                        below = np.searchsorted(layers[l - 1], gids[s:e]).astype(np.int32)
                        parts.append(below[:, None].view(np.uint8))
                    store = nb if l > 0 else np.where(ok, nb_gid, -1)
                    parts.append(np.ascontiguousarray(store, dtype=np.int32).view(np.uint8))
                    parts.append(c.reshape(e - s, -1))
                    f.write(np.concatenate(parts, 1).tobytes())
                    deg = ok.sum(1)
                    deg_sum += int(deg.sum())
                    deg_min = min(deg_min, int(deg.min()))
            del nbr, nb, ok, nb_gid, c, parts, store
            gc.collect()                     # Windows cannot delete a file that is still mapped
            for name in os.listdir(tmp):
                if name.startswith(f"l{l}_"):
                    os.remove(os.path.join(tmp, name))
            log(f"layer {l} written; mean degree {deg_sum / len(gids):.1f}, min {deg_min}")

        top = layers[n_graph]
        below = np.searchsorted(layers[n_graph - 1], top).astype(np.int32)
        with open(self._f("top.bin"), "wb") as f:
            f.write(np.concatenate([below[:, None].view(np.uint8), codes[top]], 1).tobytes())
        np.array([M, D0, D1, n_graph], dtype=np.int32).tofile(self._f("meta.bin"))
        os.rmdir(tmp)
        log(f"done; top list {len(top)} nodes")

    # ------------------------------------------------------------------
    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     ef: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        q = q / np.linalg.norm(q)
        n = self._get_num_records()
        ef = max(top_k, int(ef))

        with QueryIO() as io:
            m, d0, d1, n_graph = (int(v) for v in io.read_all(self._f("meta.bin"), np.int32))
            cb = io.read_all(self._f("codebook.bin"), np.float32).reshape(m, pq.KS, -1)
            table = pq.lut(q, cb)
            io.dist(1, pq.lut_dist_bytes(cb))

            # top list -> entry row in the highest graph layer
            top = io.read_all(self._f("top.bin"), np.uint8).reshape(-1, 4 + m)
            ts = pq.scan_small(top[:, 4:], table)
            io.dist(len(top), m)
            best = int(np.argmax(ts))
            cur = int(top[best, :4].view(np.int32)[0])
            cur_s = float(ts[best])

            # greedy descent through upper graph layers
            blk = 4 + d1 * 4 + d1 * m
            for l in range(n_graph - 1, 0, -1):
                while True:
                    buf = io.read(self._f(f"layer{l}.bin"), cur * blk, blk, np.uint8)
                    nb = buf[4:4 + d1 * 4].view(np.int32)
                    ok = nb >= 0
                    sc = pq.scan_small(buf[4 + d1 * 4:].reshape(d1, m)[ok], table)
                    io.dist(int(ok.sum()), m)
                    if len(sc) and sc.max() > cur_s:
                        i = int(np.argmax(sc))
                        cur, cur_s = int(nb[ok][i]), float(sc[i])
                    else:
                        cur = int(buf[:4].view(np.int32)[0])     # same node, layer below
                        break

            # batched beam search on layer 0 (rows = global ids).
            # The result list holds at most ef nodes; each step expands the best
            # `batch` of its not-yet-expanded nodes; the search ends when every node
            # in the list has been expanded (= HNSW's stop rule: no unexpanded
            # candidate is better than the worst result).
            blk0 = d0 * 4 + d0 * m
            batch = min(BATCH_MAX, max(1, ef // BATCH_DIV))
            visited = np.zeros(n, dtype=bool)
            visited[cur] = True
            res_id = np.array([cur], dtype=np.int64)
            res_s = np.array([cur_s], dtype=np.float32)
            res_x = np.zeros(1, dtype=bool)                     # expanded?
            path0 = self._f("layer0.bin")
            while True:
                open_s = np.where(res_x, -np.inf, res_s)
                n_open = int((~res_x).sum())
                if n_open == 0:
                    break
                pick = top_n(open_s, min(batch, n_open))
                res_x[pick] = True
                nodes = np.sort(res_id[pick])
                if READ_WORKERS > 1:
                    blocks = io.gather_parallel(path0, nodes, blk0, READ_WORKERS)
                else:
                    blocks = io.gather(path0, nodes, np.uint8, (blk0,))
                nb = blocks[:, :d0 * 4].copy().view(np.int32).reshape(-1)
                codes = blocks[:, d0 * 4:].reshape(-1, m)
                ok = nb >= 0
                ok[ok] = ~visited[nb[ok]]
                new, first = np.unique(nb[ok], return_index=True)   # dedupe within the batch
                if len(new) == 0:
                    continue
                visited[new] = True
                sc = pq.scan_small(codes[ok][first], table)
                io.dist(len(new), m)
                res_id = np.concatenate([res_id, new])
                res_s = np.concatenate([res_s, sc])
                res_x = np.concatenate([res_x, np.zeros(len(new), dtype=bool)])
                if len(res_id) > ef:
                    keep = top_n(res_s, ef)
                    res_id, res_s, res_x = res_id[keep], res_s[keep], res_x[keep]

            r = min(R_MAX, max(R_MIN, int(R_FRAC * ef)))
            short = res_id[top_n(res_s, r)]
            result = exact_rerank(io, self.db_path, short, q, top_k,
                                  READ_WORKERS if READ_WORKERS > 1 else None)
            return result, int(io.bytes_read), int(io.dist_bytes)

    def retrieve(self, queries: Annotated[np.ndarray, (int, DIMENSION)],
                 skip: int, top_k: int = 10) -> Tuple[List[List[int]], int, int]:
        """PROVIDED -- DO NOT CHANGE."""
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
