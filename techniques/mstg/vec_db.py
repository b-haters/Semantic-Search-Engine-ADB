"""Technique 2: MSTG-style multi-scale tree graph.

Ideas taken from Multi-Scale Tree Graph indexes:
  * a hierarchical (two-scale) cluster tree: K1 top groups -> K2 leaves per group,
  * a k-NN GRAPH over the leaf centroids, so a query reaches the leaves it needs by
    walking the graph instead of reading every centroid (centroid cost grows with
    nprobe, not with the number of leaves -> many small leaves become affordable),
  * BOUNDARY REPLICATION: a vector close to the border of its leaf is stored in its
    2nd-best leaf too, so near-boundary neighbours are not missed,
  * residual PQ codes in the leaves + exact re-rank (same as IVF-PQ).

Index files (folder <db name>_mstg_index/):
  top.bin       K1 x 64 float32          top centroids
  leaves.bin    K x 64 float32           leaf centroids, group-major (K = K1*K2)
  graph.bin     K x G int32              G nearest leaves of every leaf
  leaf_off.bin  K+1 int64                start of every leaf in codes.bin / ids.bin
  codebook.bin  M x 256 x (64/M) float32
  codes.bin     P x M uint8              residual PQ codes (P = N + replicas)
  ids.bin       P int32                  row id of every code

Query (knob = nprobe = leaves scanned):
  1. read top.bin; read the leaf centroids of the best E_GROUPS groups (seeds)
  2. graph search: repeatedly expand the not-yet-expanded leaves among the current
     best nprobe, reading their neighbour lists and the centroids of new neighbours,
     until the best nprobe are all expanded
  3. scan the codes of those leaves, shortlist, read ids, drop duplicate ids,
     exact float64 re-rank.
"""
import os
import time
from typing import Annotated, List, Tuple

import numpy as np

from techniques.common import pq
from techniques.common.counted_io import QueryIO, exact_rerank, top_n
from techniques.common.kmeans import assign, kmeans

DIMENSION = 64
ROW_BYTES = DIMENSION * 4

K1 = 64
K2 = 128                # 8,192 leaves (smaller than IVF-PQ's, routing is by graph)
G = 16                  # graph degree over leaf centroids
DELTA = 0.02            # replicate x into its 2nd leaf if score1 - score2 < DELTA
M = 16
SAMPLE = 1_000_000
KM_ITERS = 15
PQ_ITERS = 15
CHUNK = 1_000_000

E_GROUPS = 2            # top groups whose leaves seed the graph search
R_FACTOR = 4
R_MIN = 100
R_MAX = 4000


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        self.db_path = database_file_path
        self.index_path = index_file_path or (
            os.path.splitext(database_file_path)[0] + "_mstg_index")
        if new_db:
            self._build_index()

    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def _f(self, name):
        return os.path.join(self.index_path, name)

    # ------------------------------------------------------------------
    def _build_index(self):
        t0 = time.time()
        log = lambda s: print(f"[mstg build {time.time() - t0:6.0f}s] {s}", flush=True)
        os.makedirs(self.index_path, exist_ok=True)
        n = self._get_num_records()
        db = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))
        rng = np.random.default_rng(0)
        X = np.array(db[np.sort(rng.choice(n, min(SAMPLE, n), replace=False))])

        top = kmeans(X, K1, KM_ITERS, spherical=True, seed=1)
        g_lab, _ = assign(X, top)
        leaves = np.empty((K1, K2, DIMENSION), dtype=np.float32)
        for g in range(K1):
            leaves[g] = kmeans(X[g_lab == g], K2, KM_ITERS, spherical=True, seed=100 + g)
        leaves = leaves.reshape(K1 * K2, DIMENSION)
        K = len(leaves)
        log(f"tree: {K1} groups x {K2} leaves")

        nb, _ = assign(leaves, leaves, topk=G + 1)     # first column is the leaf itself
        graph = np.empty((K, G), dtype=np.int32)
        for i in range(K):
            row = nb[i][nb[i] != i][:G]
            graph[i] = row
        log(f"leaf graph: degree {G}")

        s_lab, _ = assign(X, leaves)
        cb = pq.train(X - leaves[s_lab], M, PQ_ITERS, seed=7)
        del X
        log("PQ codebooks trained")

        lab_parts, code_parts, id_parts = [], [], []
        replicated = 0
        for s in range(0, n, CHUNK):
            xb = np.array(db[s:s + CHUNK])
            lab, sc = assign(xb, leaves, topk=2)
            ids = np.arange(s, s + len(xb), dtype=np.int32)
            rep = (sc[:, 0] - sc[:, 1]) < DELTA
            replicated += int(rep.sum())
            l_all = np.concatenate([lab[:, 0], lab[rep, 1]])
            x_all = np.concatenate([xb, xb[rep]])
            lab_parts.append(l_all)
            id_parts.append(np.concatenate([ids, ids[rep]]))
            code_parts.append(pq.encode(x_all - leaves[l_all], cb))
            log(f"assigned + encoded {min(s + CHUNK, n):,}/{n:,} (replicas so far {replicated:,})")
        del db
        labels = np.concatenate(lab_parts)
        codes = np.concatenate(code_parts)
        ids = np.concatenate(id_parts)
        del lab_parts, code_parts, id_parts

        order = np.lexsort((ids, labels))              # by leaf, then by id
        codes[:] = codes[order]
        codes.tofile(self._f("codes.bin"))
        ids[order].tofile(self._f("ids.bin"))
        counts = np.bincount(labels, minlength=K)
        np.concatenate([[0], np.cumsum(counts)]).astype(np.int64).tofile(self._f("leaf_off.bin"))
        top.astype(np.float32).tofile(self._f("top.bin"))
        leaves.astype(np.float32).tofile(self._f("leaves.bin"))
        graph.tofile(self._f("graph.bin"))
        cb.astype(np.float32).tofile(self._f("codebook.bin"))
        log(f"done; {replicated / n:.1%} rows replicated, stored codes {len(codes):,}, "
            f"leaf sizes median {int(np.median(counts))} max {counts.max()}")

    # ------------------------------------------------------------------
    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     nprobe: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        q = q / np.linalg.norm(q)
        nprobe = max(1, int(nprobe))

        with QueryIO() as io:
            k1 = os.path.getsize(self._f("top.bin")) // ROW_BYTES
            K = os.path.getsize(self._f("leaves.bin")) // ROW_BYTES
            k2 = K // k1
            g = os.path.getsize(self._f("graph.bin")) // (K * 4)
            p = os.path.getsize(self._f("ids.bin")) // 4
            m = os.path.getsize(self._f("codes.bin")) // p

            # 1. seeds: leaves of the best E_GROUPS top groups
            top = io.read_all(self._f("top.bin"), np.float32).reshape(k1, DIMENSION)
            io.dist(k1, ROW_BYTES)
            groups = np.sort(top_n(top @ q, min(E_GROUPS, k1)))
            seed_cent = io.read_ranges(self._f("leaves.bin"), groups * k2 * DIMENSION,
                                       np.full(len(groups), k2 * DIMENSION),
                                       np.float32).reshape(-1, DIMENSION)
            io.dist(len(seed_cent), ROW_BYTES)
            scored_ids = np.concatenate([np.arange(gg * k2, (gg + 1) * k2) for gg in groups])
            scored_s = seed_cent @ q
            is_scored = np.zeros(K, dtype=bool)
            is_scored[scored_ids] = True
            expanded = np.zeros(K, dtype=bool)

            # 2. graph search over leaf centroids
            while True:
                pool = scored_ids[top_n(scored_s, nprobe)]
                frontier = pool[~expanded[pool]]
                if len(frontier) == 0:
                    break
                expanded[frontier] = True
                nbrs = io.gather(self._f("graph.bin"), np.sort(frontier), np.int32, (g,))
                new = np.unique(nbrs)
                new = new[~is_scored[new]]
                if len(new) == 0:
                    continue
                cents = io.gather(self._f("leaves.bin"), new, np.float32, (DIMENSION,))
                io.dist(len(new), ROW_BYTES)
                is_scored[new] = True
                scored_ids = np.concatenate([scored_ids, new])
                scored_s = np.concatenate([scored_s, cents @ q])
            sel = top_n(scored_s, nprobe)
            leaves_sel, base = scored_ids[sel], scored_s[sel]
            order = np.argsort(leaves_sel)
            leaves_sel, base = leaves_sel[order], base[order]

            # 3. scan codes of the chosen leaves
            off = io.gather(self._f("leaf_off.bin"),
                            np.concatenate([leaves_sel, leaves_sel + 1]), np.int64)
            starts = off[:len(leaves_sel)]
            counts = off[len(leaves_sel):] - starts
            cb = io.read_all(self._f("codebook.bin"), np.float32).reshape(m, pq.KS, -1)
            table = pq.lut(q, cb)
            io.dist(1, pq.lut_dist_bytes(cb))
            codes = io.read_ranges(self._f("codes.bin"), starts * m, counts * m,
                                   np.uint8).reshape(-1, m)
            approx = np.repeat(base.astype(np.float32), counts) + pq.scan(codes, table)
            io.dist(len(codes), m)
            del codes

            # 4. shortlist (extra room for duplicate ids from replication) -> re-rank
            r = min(R_MAX, max(R_MIN, R_FACTOR * nprobe))
            local = top_n(approx, int(r * 1.3))
            local = local[np.argsort(-approx[local])]
            seg_first = np.concatenate([[0], np.cumsum(counts)[:-1]])
            positions = np.repeat(starts - seg_first, counts)[local] + local
            order = np.argsort(positions)
            ids = np.empty(len(positions), dtype=np.int64)
            ids[order] = io.gather(self._f("ids.bin"), positions[order], np.int32)
            _, first = np.unique(ids, return_index=True)      # best copy of each id
            short = ids[np.sort(first)][:r]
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
