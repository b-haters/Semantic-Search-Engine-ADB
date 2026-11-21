"""Technique 1: IVF-PQ  (two-level inverted file + residual product quantization
+ exact re-rank).

Index files (folder <db name>_ivf_pq_index/ unless index_file_path is given):
  top.bin       K1 x 64 float32              top-level centroids
  groups.bin    K1 blocks, block g = K2 x 64 float32 leaf centroids of group g
                followed by K2+1 int64 offsets (positions in codes.bin)
  codebook.bin  M x 256 x (64/M) float32     residual PQ codebooks
  codes.bin     N x M uint8                  PQ codes of x - leaf centroid,
                                             sorted by leaf (ids ascending inside a leaf)
  ids.bin       N int32                      original row id of each code
Sizes (K1, K2, M) are derived from file sizes, so no header has to be read.

Query (knob = nprobe = number of leaf clusters scanned):
  1. read top.bin, score K1 top centroids                     K1 x 256 B
  2. read the blocks of the best b(nprobe) groups, score
     their leaf centroids, keep the best nprobe leaves         b x K2 x 256 B
  3. read codebook.bin, build LUT                              M*256 x (64/M)*4 B
  4. read the codes of the nprobe leaves, approximate score
     q.c_leaf + sum LUT                                        one M-byte code each
  5. keep the best R(nprobe), read their ids and raw rows,
     exact float64 re-rank, ties -> lowest id                  R x 256 B
"""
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

# ---- build parameters (module constants, not data) ----
K1 = 64                 # top-level groups
K2 = 64                 # leaves per group  -> K1*K2 leaves
M = 16                  # PQ bytes per vector
SAMPLE = 1_000_000      # rows used to train centroids / codebooks
KM_ITERS = 15
PQ_ITERS = 15
CHUNK = 1_000_000       # rows per block while encoding

# ---- query-time rules: functions of the knob (nprobe) ----
B_FACTOR = 0.5          # groups expanded = clamp(ceil(B_FACTOR*nprobe), B_MIN, K1)
B_MIN = 4
R_FACTOR = 4            # re-rank shortlist = clamp(R_FACTOR*nprobe, R_MIN, R_MAX)
R_MIN = 100
R_MAX = 4000


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        self.db_path = database_file_path
        self.index_path = index_file_path or (
            os.path.splitext(database_file_path)[0] + "_ivf_pq_index")
        if new_db:
            self._build_index()

    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def _f(self, name):
        return os.path.join(self.index_path, name)

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def _build_index(self):
        t0 = time.time()
        log = lambda s: print(f"[ivf_pq build {time.time() - t0:6.0f}s] {s}", flush=True)
        os.makedirs(self.index_path, exist_ok=True)
        n = self._get_num_records()
        db = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))
        rng = np.random.default_rng(0)

        sample_ids = np.sort(rng.choice(n, min(SAMPLE, n), replace=False))
        X = np.array(db[sample_ids])
        log(f"sample {len(X):,} of {n:,} rows")

        top = kmeans(X, K1, KM_ITERS, spherical=True, seed=1)
        g_lab, _ = assign(X, top)
        leaves = np.empty((K1, K2, DIMENSION), dtype=np.float32)
        for g in range(K1):
            leaves[g] = kmeans(X[g_lab == g], K2, KM_ITERS, spherical=True, seed=100 + g)
        leaves = leaves.reshape(K1 * K2, DIMENSION)
        log(f"centroids: {K1} groups x {K2} leaves")

        s_lab, _ = assign(X, leaves)
        cb = pq.train(X - leaves[s_lab], M, PQ_ITERS, seed=7)
        del X
        log(f"PQ codebooks trained (M={M})")

        labels = np.empty(n, dtype=np.int32)
        codes = np.empty((n, M), dtype=np.uint8)
        for s in range(0, n, CHUNK):
            xb = np.array(db[s:s + CHUNK])
            lab, _ = assign(xb, leaves)               # exact best leaf among all leaves
            labels[s:s + len(xb)] = lab
            codes[s:s + len(xb)] = pq.encode(xb - leaves[lab], cb)
            log(f"assigned + encoded {min(s + CHUNK, n):,}/{n:,}")
        del db

        order = np.argsort(labels, kind="stable").astype(np.int32)
        counts = np.bincount(labels, minlength=K1 * K2)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        codes[:] = codes[order]
        codes.tofile(self._f("codes.bin"))
        order.tofile(self._f("ids.bin"))
        del codes, order, labels

        top.astype(np.float32).tofile(self._f("top.bin"))
        with open(self._f("groups.bin"), "wb") as f:
            for g in range(K1):
                f.write(leaves[g * K2:(g + 1) * K2].astype(np.float32).tobytes())
                f.write(offsets[g * K2:(g + 1) * K2 + 1].tobytes())
        cb.astype(np.float32).tofile(self._f("codebook.bin"))
        log(f"done; leaf sizes min={counts.min()} median={int(np.median(counts))} "
            f"max={counts.max()}")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     nprobe: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        q = q / np.linalg.norm(q)
        n = self._get_num_records()
        nprobe = max(1, int(nprobe))

        with QueryIO() as io:
            # sizes from file sizes (metadata only, no data read)
            k1 = os.path.getsize(self._f("top.bin")) // ROW_BYTES
            k2 = (os.path.getsize(self._f("groups.bin")) // k1 - 8) // (ROW_BYTES + 8)
            m = os.path.getsize(self._f("codes.bin")) // n
            block = k2 * ROW_BYTES + (k2 + 1) * 8

            # 1. top-level centroids
            top = io.read_all(self._f("top.bin"), np.float32).reshape(k1, DIMENSION)
            io.dist(k1, ROW_BYTES)
            n_groups = min(k1, max(B_MIN, math.ceil(B_FACTOR * nprobe)))
            groups = np.sort(top_n(top @ q, n_groups))

            # 2. leaf centroids + offsets of the chosen groups
            leaf_cent, leaf_start, leaf_count = [], [], []
            for g in groups:
                buf = io.read(self._f("groups.bin"), int(g) * block, block, np.uint8)
                leaf_cent.append(buf[:k2 * ROW_BYTES].view(np.float32).reshape(k2, DIMENSION))
                off = buf[k2 * ROW_BYTES:].view(np.int64)
                leaf_start.append(off[:-1])
                leaf_count.append(np.diff(off))
            leaf_cent = np.concatenate(leaf_cent)
            leaf_start = np.concatenate(leaf_start)
            leaf_count = np.concatenate(leaf_count)
            io.dist(len(leaf_cent), ROW_BYTES)
            leaf_score = leaf_cent @ q
            chosen = top_n(leaf_score, nprobe)
            chosen = chosen[np.argsort(leaf_start[chosen])]          # file order
            starts, counts, base = leaf_start[chosen], leaf_count[chosen], leaf_score[chosen]

            # 3. PQ lookup table
            cb = io.read_all(self._f("codebook.bin"), np.float32).reshape(m, pq.KS, -1)
            table = pq.lut(q, cb)
            io.dist(1, pq.lut_dist_bytes(cb))

            # 4. scan the codes of the chosen leaves
            codes = io.read_ranges(self._f("codes.bin"), starts * m, counts * m,
                                   np.uint8).reshape(-1, m)
            approx = np.repeat(base.astype(np.float32), counts) + pq.scan(codes, table)
            io.dist(len(codes), m)
            del codes

            # 5. shortlist -> ids -> exact re-rank
            r = min(R_MAX, max(R_MIN, R_FACTOR * nprobe))
            local = top_n(approx, r)
            seg_first = np.concatenate([[0], np.cumsum(counts)[:-1]])
            positions = np.repeat(starts - seg_first, counts)[local] + local
            ids = io.gather(self._f("ids.bin"), positions, np.int32)
            result = exact_rerank(io, self.db_path, ids, q, top_k)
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
