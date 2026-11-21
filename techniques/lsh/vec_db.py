"""Technique 4: multi-probe LSH (random-hyperplane / SimHash) + PQ scoring + exact re-rank.

Index files (folder <db name>_lsh_index/):
  planes.bin      L x KBITS x 64 float32   random hyperplanes (one set per table)
  t<t>_off.bin    2^KBITS + 1 int64        bucket offsets of table t
  t<t>_ids.bin    N int32                  row ids of table t, sorted by bucket
  codebook.bin    M x 256 x (64/M) float32 PQ codebooks (plain PQ on the vectors)
  codes.bin       N x M uint8              PQ code of every row, in id order

Query (knob = probes = buckets probed in EACH table):
  1. read planes, hash the query: L*KBITS comparisons of 256 B
  2. per table, probe the query's bucket and then the buckets obtained by
     flipping its least-confident bits (smallest |projection|), best first
     (multi-probe LSH); read 2 offsets + the ids of every probed bucket
  3. union of candidate ids; read their PQ codes (random reads, M B each),
     approximate score with the LUT
  4. best R(probes) -> exact float64 re-rank from the raw database
"""
import itertools
import os
import time
from typing import Annotated, List, Tuple

import numpy as np

from techniques.common import pq
from techniques.common.counted_io import QueryIO, exact_rerank, top_n

DIMENSION = 64
ROW_BYTES = DIMENSION * 4

L = 16                  # hash tables
KBITS = 16              # bits per table -> 65,536 buckets
M = 16                  # PQ bytes per vector
SAMPLE = 1_000_000
PQ_ITERS = 15
CHUNK = 1_000_000

FLIP_BITS = 10          # least-confident bits considered for multi-probe
MAX_FLIPS = 3           # flip up to this many of them at once
R_FACTOR = 50           # re-rank shortlist = clamp(R_FACTOR*probes, R_MIN, R_MAX)
R_MIN = 100
R_MAX = 4000


def _keys(X, planes):
    """Bucket key of every row of X in every table: (n, L) uint32."""
    l, kb, _ = planes.shape
    bits = (X @ planes.reshape(l * kb, -1).T > 0).reshape(len(X), l, kb)
    weights = (1 << np.arange(kb, dtype=np.uint32))
    return (bits.astype(np.uint32) * weights).sum(axis=2, dtype=np.uint32)


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        self.db_path = database_file_path
        self.index_path = index_file_path or (
            os.path.splitext(database_file_path)[0] + "_lsh_index")
        if new_db:
            self._build_index()

    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def _f(self, name):
        return os.path.join(self.index_path, name)

    # ------------------------------------------------------------------
    def _build_index(self):
        t0 = time.time()
        log = lambda s: print(f"[lsh build {time.time() - t0:6.0f}s] {s}", flush=True)
        os.makedirs(self.index_path, exist_ok=True)
        n = self._get_num_records()
        db = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))
        rng = np.random.default_rng(0)

        planes = rng.standard_normal((L, KBITS, DIMENSION)).astype(np.float32)
        planes.tofile(self._f("planes.bin"))

        sample = np.array(db[np.sort(rng.choice(n, min(SAMPLE, n), replace=False))])
        cb = pq.train(sample, M, PQ_ITERS, seed=7)
        cb.tofile(self._f("codebook.bin"))
        del sample
        log("planes + PQ codebooks ready")

        keys = np.empty((n, L), dtype=np.uint32)
        codes = np.empty((n, M), dtype=np.uint8)
        for s in range(0, n, CHUNK):
            xb = np.array(db[s:s + CHUNK])
            keys[s:s + len(xb)] = _keys(xb, planes)
            codes[s:s + len(xb)] = pq.encode(xb, cb)
            log(f"hashed + encoded {min(s + CHUNK, n):,}/{n:,}")
        codes.tofile(self._f("codes.bin"))
        del codes, db

        for t in range(L):
            k = keys[:, t]
            order = np.argsort(k, kind="stable").astype(np.int32)
            off = np.concatenate([[0], np.cumsum(np.bincount(k, minlength=1 << KBITS))])
            order.tofile(self._f(f"t{t}_ids.bin"))
            off.astype(np.int64).tofile(self._f(f"t{t}_off.bin"))
        log(f"{L} tables written; mean bucket size {n / (1 << KBITS):.1f}")

    # ------------------------------------------------------------------
    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     probes: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        q = q / np.linalg.norm(q)
        n = self._get_num_records()
        probes = max(1, int(probes))

        with QueryIO() as io:
            planes = io.read_all(self._f("planes.bin"), np.float32)
            n_planes = len(planes) // DIMENSION
            n_tables = sum(1 for f in os.listdir(self.index_path) if f.endswith("_off.bin"))
            kbits = n_planes // n_tables
            proj = (planes.reshape(n_planes, DIMENSION) @ q).reshape(n_tables, kbits)
            io.dist(n_planes, ROW_BYTES)

            # multi-probe perturbation sets (bit flips), ordered by sum of margin^2
            weights = (1 << np.arange(kbits, dtype=np.int64))
            cand_parts = []
            for t in range(n_tables):
                p = proj[t]
                key = int(((p > 0) * weights).sum())
                weak = np.argsort(np.abs(p))[:FLIP_BITS]
                flips = [()]
                for r in range(1, MAX_FLIPS + 1):
                    flips += list(itertools.combinations(weak, r))
                cost = [float(np.sum(p[list(f)] ** 2)) if f else 0.0 for f in flips]
                for i in np.argsort(cost, kind="stable")[:probes]:
                    b = key
                    for bit in flips[i]:
                        b ^= int(weights[bit])
                    lo, hi = io.read(self._f(f"t{t}_off.bin"), b * 8, 2, np.int64)
                    if hi > lo:
                        cand_parts.append(io.read(self._f(f"t{t}_ids.bin"), lo * 4,
                                                  hi - lo, np.int32))
            if not cand_parts:
                return [], int(io.bytes_read), int(io.dist_bytes)
            cand = np.unique(np.concatenate(cand_parts)).astype(np.int64)

            # PQ scoring of the candidates
            m = os.path.getsize(self._f("codes.bin")) // n
            cb = io.read_all(self._f("codebook.bin"), np.float32).reshape(m, pq.KS, -1)
            table = pq.lut(q, cb)
            io.dist(1, pq.lut_dist_bytes(cb))
            codes = io.gather(self._f("codes.bin"), cand, np.uint8, (m,))
            approx = pq.scan(codes, table)
            io.dist(len(cand), m)

            r = min(R_MAX, max(R_MIN, R_FACTOR * probes))
            short = cand[top_n(approx, r)]
            result = exact_rerank(io, self.db_path, short, q, top_k)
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
