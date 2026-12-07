"""
vec_db.py  --  Two-Tier Trajectory Vamana (40+8) + Split-RaBitQ On-Disk Search
               (Advanced Database Systems project 2026, semantic search)

Default index folder: "<database file name without .dat>_vamana_index"
  (OpenSubtitles_en_20M_emb_64_vamana_index/ for OpenSubtitles_en_20M_emb_64.dat)
Submitted knob values: 90, 130, 210, 440, 1100, 1300, 1650

Requires only Python stdlib, NumPy, and SciPy. Supports swapping quantizers
("lm3", "lm4", "lm3b", "split13", "rq3", "rq2"), entry structures ("table64",
"l1nav"), adjacency packing ("pack25", "twotier60", "pack25_tier"), and stopping
rules ("none", "pip", "abs", "abs_pip").
"""

import gc
import heapq
import math
import os
import shutil
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, List, Tuple

import numpy as np
from scipy import sparse

DIMENSION = 64
FLOAT32_ELEMENT_SIZE = 4
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE
INDEX_SUFFIX = "_vamana_index"

# ---- Configurable build & query parameters ----
QUANT = "split13"         # "lm3" | "lm4" | "lm3b" | "split13" | "rq3" | "rq2"
ENTRY_MODE = "l1nav"      # "table64" | "l1nav"
PACK_MODE = "pack25_tier" # "pack25" | "twotier60" | "pack25_tier"
STOP_MODE = "abs"         # "none" | "pip" | "abs" | "abs_pip"

D0 = 48                   # full graph out-degree (multiple of 8 for pack25)
D_LOCAL = 28              # closest local edges kept in core tier (pmode == 2)
D_CORE = 40               # core tier degree (28 closest + 12 tail highways; multiple of 8)
D_EXT1 = 8                # middle extension tier degree read when k >= EXT1_KNOB (multiple of 8)
PART_NODES = 10_000_000   # max nodes per graph_*.bin file (< 2 GB)
N_ENTRIES = 64            # medoids for table64
L1_CLUSTERS_20M = 32_768  # target medoids at 20M (scales proportionally on subsets)
L1_DEGREE = 12            # out-degree of L1_nav.bin
K_SEED = 3                # seeded entry nodes for table64

# ---- Graph build parameters ----
ALPHA = 1.2               # Vamana RobustPrune slack (preserves long-range highways)
HW_SLOTS = 0              # Split-Budget highway slots (0 = uniform ALPHA; >0 = D0-HW_SLOTS local + HW_SLOTS highway)
ALPHA_HW = 1.2            # RobustPrune slack for highway slots
KC = 96                   # exact k-NN candidates per point
T = 8                     # clusters searched per point
CLUSTER_SIZE = 1500       # points per k-means cluster
SAMPLE = 1_000_000        # training sample size
LM_ITERS = 25             # 1D Lloyd-Max iterations
GRAPH_KMEANS_ITERS = 10
REFILL_SLOTS = False      # keep pruned angular diversity without flooding weak slots
MIN_DEGREE = 2            # minimum floor when REFILL_SLOTS=False
CHUNK = 1_000_000
BIG_BYTES = 256 * 2**20
FWD_MEM = 900_000_000
ELEMENT_BUDGET = 1 << 25

# ---- Search & adaptive schedule parameters (all functions of single integer knob) ----
READ_WORKERS = 4          # 4 threads overlaps cold SSD I/O cleanly without w=6/8 GIL/thread overhead
PAR_THRESH = 12           # minimum coalesced runs to dispatch across worker threads
BATCH_SMALL = 1           # beam step batch for small knobs (sharpest routing)
BATCH_MED = 2             # beam step batch for medium knobs
BATCH_LARGE = 4           # beam step batch for large knobs
BATCH_XLARGE = 8          # beam step batch for very large knobs (k_eff >= 700)
EF_CAP_MULT = 1.0         # keep beam tight (no 1.6x inflation on early stop)
MAX_EXP_CAP = 3200        # hard safety cap on expansions (< 3.0s guarantee)
GAMMA_BASE = 0.12         # ABS distance-ratio base slack
GAMMA_SCALE = 0.020       # ABS distance-ratio growth with knob^0.55
PATIENCE_MIN = 10
EPS_UB_LOW = 1.20         # Split-RaBitQ 1-bit upper bound for k_eff < EXT1_KNOB
EPS_UB = 1.35             # Split-RaBitQ 1-bit upper bound for k_eff >= EXT1_KNOB
R_MIN = 12                # minimum exact float32 rerank pool
R_SCALE_LOW = 0.52        # R scaling for k_eff < EXT1_KNOB
R_MAX_LOW = 150           # max exact rerank pool for k_eff < EXT1_KNOB
R_SCALE = 0.60            # R scaling for k_eff >= EXT1_KNOB
R_MAX = 260               # max exact rerank pool for k_eff >= EXT1_KNOB
GATE_CAP_MAX = 0          # 0 = max(r_rerank, k_eff//2); >0 = gate threshold at min(r_rerank, GATE_CAP_MAX)
L1_SEEDS = 3              # number of top L1_nav nodes used to seed Layer-0 beam
EXT1_KNOB = 1100          # read graph_ext1_{p}.bin when k_eff >= EXT1_KNOB (pmode == 2)
EXT2_KNOB = 999999        # read graph_ext2_{p}.bin when k_eff >= EXT2_KNOB (pmode == 2)

SENTINEL_25 = (1 << 25) - 1
QUANT_CODES = {"lm3": 0, "lm4": 1, "lm3b": 2, "split13": 3, "rq3": 4, "rq2": 5}
ENTRY_CODES = {"table64": 0, "l1nav": 1}
PACK_CODES = {"pack25": 0, "twotier60": 1, "pack25_tier": 2}


# ======================================================================
# Per-Query I/O & Exact Byte/Distance Accounting (Zero Cross-Query State)
# ======================================================================
class _QueryIO:
    """Opened inside retrieve_one() and closed on exit. Merges gap-0 adjacent
    reads so zero unrequested gap bytes are ever read or skipped."""

    def __init__(self, workers: int):
        self.bytes_read = 0
        self.dist_bytes = 0
        self._workers = max(1, int(workers))
        self._files = {}
        self._worker_files = {}
        self._pool = None
        self._has_pread = hasattr(os, "pread")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for f in self._files.values():
            f.close()
        self._files.clear()
        for f in self._worker_files.values():
            f.close()
        self._worker_files.clear()
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def _file(self, path: str):
        f = self._files.get(path)
        if f is None:
            f = open(path, "rb", buffering=0)
            self._files[path] = f
        return f

    def read_bytes(self, path: str, offset_bytes: int, nbytes: int) -> bytes:
        nbytes = int(nbytes)
        offset_bytes = int(offset_bytes)
        if self._has_pread:
            fd = self._file(path).fileno()
            data = os.pread(fd, nbytes, offset_bytes)
        else:
            f = self._file(path)
            f.seek(offset_bytes)
            data = f.read(nbytes)
            if len(data) < nbytes:
                chunks = [data]
                rem = nbytes - len(data)
                while rem > 0:
                    more = f.read(rem)
                    if not more:
                        break
                    chunks.append(more)
                    rem -= len(more)
                data = b"".join(chunks)
        if len(data) != nbytes:
            raise IOError(f"short read from {path} at {offset_bytes} ({len(data)}/{nbytes})")
        self.bytes_read += len(data)
        return data

    def read_all_bytes(self, path: str) -> bytes:
        return self.read_bytes(path, 0, os.path.getsize(path))

    def gather(self, path: str, sorted_ids: np.ndarray, item_bytes: int) -> np.ndarray:
        """Reads fixed-size records at `sorted_ids` (ascending, unique), merging
        gap-0 contiguous runs first so adjacent cluster IDs coalesce into one syscall."""
        ids = np.asarray(sorted_ids, dtype=np.int64)
        n = len(ids)
        if n == 0:
            return np.empty((0, item_bytes), dtype=np.uint8)

        # Build coalesced gap-0 runs: (byte_offset, byte_len, out_byte_start)
        if n == 1:
            data = self.read_bytes(path, int(ids[0]) * item_bytes, item_bytes)
            return np.frombuffer(data, dtype=np.uint8).reshape(1, item_bytes)

        breaks = np.flatnonzero(ids[1:] != ids[:-1] + 1) + 1
        n_runs = len(breaks) + 1
        out = np.empty(n * item_bytes, dtype=np.uint8)
        view = memoryview(out)

        if n_runs == n:
            if n_runs < PAR_THRESH or self._workers <= 1:
                offs = (ids * item_bytes).tolist()
                if self._has_pread:
                    fd = self._file(path).fileno()
                    pread = os.pread
                    pos = 0
                    for off in offs:
                        chunk = pread(fd, item_bytes, off)
                        if len(chunk) != item_bytes:
                            raise IOError(f"short pread from {path}")
                        nxt = pos + item_bytes
                        view[pos:nxt] = chunk
                        pos = nxt
                    self.bytes_read += pos
                else:
                    f = self._file(path)
                    seek, readinto = f.seek, f.readinto
                    pos = 0
                    for off in offs:
                        seek(off)
                        nxt = pos + item_bytes
                        if readinto(view[pos:nxt]) != item_bytes:
                            raise IOError(f"short read from {path}")
                        pos = nxt
                    self.bytes_read += pos
                return out.reshape(n, item_bytes)
            starts = np.arange(n, dtype=np.int64)
            ends = starts + 1
        else:
            starts = np.empty(n_runs, dtype=np.int64)
            starts[0] = 0
            starts[1:] = breaks
            ends = np.empty_like(starts)
            ends[:-1] = breaks
            ends[-1] = n

        if n_runs < PAR_THRESH or self._workers <= 1:
            offs = (ids[starts] * item_bytes).tolist()
            bs = (starts * item_bytes).tolist()
            be = (ends * item_bytes).tolist()
            if self._has_pread:
                fd = self._file(path).fileno()
                pread = os.pread
                got = 0
                for off, a, b in zip(offs, bs, be):
                    nb = b - a
                    chunk = pread(fd, nb, off)
                    if len(chunk) != nb:
                        raise IOError(f"short pread from {path}")
                    view[a:b] = chunk
                    got += nb
                self.bytes_read += got
            else:
                f = self._file(path)
                seek, readinto = f.seek, f.readinto
                got = 0
                for off, a, b in zip(offs, bs, be):
                    nb = b - a
                    seek(off)
                    m = readinto(view[a:b])
                    if m != nb:
                        raise IOError(f"short read from {path}")
                    got += m
                self.bytes_read += got
            return out.reshape(n, item_bytes)

        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self._workers)
        k = min(self._workers, n_runs)
        bounds = [n_runs * i // k for i in range(k + 1)]
        s_list = starts.tolist()
        e_list = ends.tolist()
        id_starts = (ids[starts] * item_bytes).tolist()

        if self._has_pread:
            fd = self._file(path).fileno()

            def work_pread(ra, rb):
                got = 0
                for r in range(ra, rb):
                    s, e = s_list[r], e_list[r]
                    nb = (e - s) * item_bytes
                    chunk = os.pread(fd, nb, id_starts[r])
                    if len(chunk) != nb:
                        raise IOError(f"short pread from {path}")
                    view[s * item_bytes:e * item_bytes] = chunk
                    got += nb
                return got

            total = sum(self._pool.map(work_pread, bounds[:-1], bounds[1:]))
            self.bytes_read += total
            return out.reshape(n, item_bytes)

        def work_win(wid, ra, rb):
            key = (path, wid)
            f = self._worker_files.get(key)
            if f is None:
                f = open(path, "rb", buffering=0)
                self._worker_files[key] = f
            seek, readinto = f.seek, f.readinto
            got = 0
            for r in range(ra, rb):
                s, e = s_list[r], e_list[r]
                nb = (e - s) * item_bytes
                seek(id_starts[r])
                m = readinto(view[s * item_bytes:e * item_bytes])
                if m != nb:
                    raise IOError(f"short read from {path}")
                got += m
            return got

        total = sum(self._pool.map(work_win, range(k), bounds[:-1], bounds[1:]))
        self.bytes_read += total
        return out.reshape(n, item_bytes)

    def dist(self, n: int, bytes_each: int):
        self.dist_bytes += int(n) * int(bytes_each)


# ======================================================================
# 2-Round RHT, Quantization & Pure-ADC Scoring Functions
# (Module-level functions so tools/check_counters.py can wrap every one)
# ======================================================================
def _unpack_signs(packed8: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(packed8, bitorder="little")[:DIMENSION]
    return np.where(bits > 0, 1.0, -1.0).astype(np.float32)


def _fwht64(x: np.ndarray) -> np.ndarray:
    y = np.array(x, dtype=np.float32, copy=True)
    orig = y.shape
    y = y.reshape(-1, 64)
    for h in (1, 2, 4, 8, 16, 32):
        y = y.reshape(-1, 64 // (2 * h), 2, h)
        u, v = y[:, :, 0, :], y[:, :, 1, :]
        y = np.concatenate([u + v, u - v], axis=-1).reshape(-1, 64)
    return (y * 0.125).reshape(orig)


def _rht2(x: np.ndarray, signs1: np.ndarray, signs2: np.ndarray, perm64: np.ndarray) -> np.ndarray:
    """Orthonormal 2-round Randomized Hadamard Transform: H(D2 * P(H(D1 * x)))."""
    y = _fwht64(np.asarray(x, dtype=np.float32) * signs1)
    y = y[..., perm64] * signs2
    return _fwht64(y)


def _dot_mu(q: np.ndarray, mu: np.ndarray) -> float:
    """Exact inner product <q, mu> (256 dist_bytes)."""
    return float(np.dot(q, mu))


def _adc_lut(qr: np.ndarray, cb_f16: np.ndarray) -> np.ndarray:
    """(64, K) 1D ADC table; 64 * K * 4 dist_bytes."""
    return np.outer(qr, cb_f16.astype(np.float32)).reshape(DIMENSION, -1)


def _raw_sq3_sum(codes: np.ndarray, t1: np.ndarray) -> np.ndarray:
    g = codes.reshape(len(codes), 8, 3)
    u24 = (g[:, :, 0].astype(np.uint32)
           | (g[:, :, 1].astype(np.uint32) << 8)
           | (g[:, :, 2].astype(np.uint32) << 16))
    shifts = np.arange(0, 24, 3, dtype=np.uint32)
    idx = ((u24[:, :, None] >> shifts) & 7).reshape(len(codes), DIMENSION)
    return t1[np.arange(DIMENSION), idx].sum(axis=1, dtype=np.float32)


def _score_sq3(codes: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """codes: (n, 24) uint8 -> n scores; 24 dist_bytes each."""
    return _raw_sq3_sum(codes, t1)


def _score_sq4(codes: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """codes: (n, 32) uint8 -> n scores; 32 dist_bytes each."""
    lo = codes & 0x0F
    hi = codes >> 4
    cols = np.arange(32)
    return (t1[0::2][cols, lo] + t1[1::2][cols, hi]).sum(axis=1, dtype=np.float32)


def _score_lm3b(codes26: np.ndarray, t1: np.ndarray, q_const: float,
                one_plus_mu2: float) -> np.ndarray:
    """codes26: (n, 26) uint8 [24B sq3 | 2B fp16 f_add] -> n scores; 26 dist_bytes each."""
    raw_sq3 = codes26[:, :24]
    f_add = np.ascontiguousarray(codes26[:, 24:26]).view(np.float16).ravel().astype(np.float32)
    nx = np.sqrt(np.maximum(one_plus_mu2 - 2.0 * f_add, 0.0))
    return f_add + q_const + nx * _raw_sq3_sum(raw_sq3, t1)


_U8_256 = np.arange(256, dtype=np.uint8)
_BITS8_256 = np.unpackbits(_U8_256[:, None], axis=1).astype(np.float32)
_Q2_256 = np.stack([
    _U8_256 & 3, (_U8_256 >> 2) & 3, (_U8_256 >> 4) & 3, (_U8_256 >> 6) & 3
], axis=1).astype(np.float32)
_ARANGE8 = np.arange(8)
_ARANGE16 = np.arange(16)


def _score_1bit(raw12: np.ndarray, q_rot: np.ndarray, sum_qrot: float,
                n_q: float, q_const: float, lut1b: np.ndarray = None):
    """raw12: (n, 12) uint8 [8B msb | 2B f_add | 2B f_res1] -> (s1, msb_dots, f_add, f_res1);
    12 dist_bytes each."""
    if lut1b is not None:
        msb_dots = lut1b[_ARANGE8, raw12[:, :8]].sum(axis=1)
    else:
        b_msb = np.unpackbits(raw12[:, :8], axis=1)
        msb_dots = b_msb.astype(np.float32) @ q_rot
    f_add = raw12[:, 8:10].copy().view(np.float16).ravel().astype(np.float32)
    f_res1 = raw12[:, 10:12].copy().view(np.float16).ravel().astype(np.float32)
    s1 = f_add + q_const + (n_q * f_res1) * (2.0 * msb_dots - sum_qrot)
    return s1, msb_dots, f_add, f_res1


def _score_ex2b(raw18: np.ndarray, msb_dots_surv: np.ndarray, f_add_surv: np.ndarray,
                q_rot: np.ndarray, sum_qrot: float, n_q: float, q_const: float,
                lut2b: np.ndarray = None) -> np.ndarray:
    """raw18: (k, 18) uint8 [16B lsb | 2B f_res3] -> k refined 3-bit scores; 18 dist_bytes each."""
    if lut2b is not None:
        lsb_dots = lut2b[_ARANGE16, raw18[:, :16]].sum(axis=1)
    else:
        ex = raw18[:, :16]
        lsb = np.concatenate([ex & 3, (ex >> 2) & 3, (ex >> 4) & 3, (ex >> 6) & 3], axis=1)
        lsb_dots = lsb.astype(np.float32) @ q_rot
    f_res3 = raw18[:, 16:18].copy().view(np.float16).ravel().astype(np.float32)
    dot3 = 4.0 * msb_dots_surv + lsb_dots - 3.5 * sum_qrot
    return f_add_surv + q_const + (n_q * f_res3) * dot3


def _score_rq3(raw28: np.ndarray, q_rot: np.ndarray, sum_qrot: float,
               n_q: float, q_const: float) -> np.ndarray:
    """raw28: (n, 28) uint8 [8B msb | 16B lsb | 2B f_add | 2B f_res3]; 28 dist_bytes each."""
    b_msb = np.unpackbits(raw28[:, :8], axis=1)
    ex = raw28[:, 8:24]
    f_add = np.ascontiguousarray(raw28[:, 24:26]).view(np.float16).ravel().astype(np.float32)
    f_res3 = np.ascontiguousarray(raw28[:, 26:28]).view(np.float16).ravel().astype(np.float32)
    lsb = np.concatenate([ex & 3, (ex >> 2) & 3, (ex >> 4) & 3, (ex >> 6) & 3], axis=1)
    u3 = (4 * b_msb + lsb).astype(np.float32)
    dot3 = (u3 @ q_rot) - 3.5 * sum_qrot
    return f_add + q_const + (n_q * f_res3) * dot3


def _score_rq2(raw20: np.ndarray, q_rot: np.ndarray, sum_qrot: float,
               n_q: float, q_const: float) -> np.ndarray:
    """raw20: (n, 20) uint8 [8B msb | 8B lsb1 | 2B f_add | 2B f_res2]; 20 dist_bytes each."""
    b_msb = np.unpackbits(raw20[:, :8], axis=1)
    b_lsb = np.unpackbits(raw20[:, 8:16], axis=1)
    f_add = np.ascontiguousarray(raw20[:, 16:18]).view(np.float16).ravel().astype(np.float32)
    f_res2 = np.ascontiguousarray(raw20[:, 18:20]).view(np.float16).ravel().astype(np.float32)
    dot2 = ((2 * b_msb + b_lsb).astype(np.float32) @ q_rot) - 1.5 * sum_qrot
    return f_add + q_const + (n_q * f_res2) * dot2


def _exact_scores(rows: np.ndarray, q64: np.ndarray) -> np.ndarray:
    """Exact float64 cosine similarity with norm safeguard; 256 dist_bytes each."""
    r64 = rows.astype(np.float64)
    norms = np.linalg.norm(r64, axis=1)
    return (r64 @ q64) / np.maximum(norms, 1e-12)


# ======================================================================
# Code & Graph Bit-Packing Helpers
# ======================================================================
def _pack_sq_codes(idx: np.ndarray, bits: int) -> np.ndarray:
    if bits == 4:
        return (idx[:, 0::2] | (idx[:, 1::2] << 4)).astype(np.uint8)
    g = idx.reshape(len(idx), 8, 8).astype(np.uint32)
    shifts = np.arange(0, 24, 3, dtype=np.uint32)
    u24 = (g << shifts).sum(axis=2, dtype=np.uint32)
    b0 = (u24 & 0xFF).astype(np.uint8)
    b1 = ((u24 >> 8) & 0xFF).astype(np.uint8)
    b2 = ((u24 >> 16) & 0xFF).astype(np.uint8)
    return np.stack([b0, b1, b2], axis=2).reshape(len(idx), 24)


def _encode_rabitq_1b_and_3b(o_rot: np.ndarray, nx: np.ndarray, f_add_f16: np.ndarray):
    """Vectorized 1-bit MSB + 24-grid optimal 3-bit Extended RaBitQ encoder."""
    m = len(o_rot)
    b_msb = (o_rot >= 0.0).astype(np.uint8)
    packed_msb = np.packbits(b_msb, axis=1)
    g1 = np.where(b_msb > 0, 1.0, -1.0).astype(np.float32)
    c1 = np.sum(g1 * o_rot, axis=1) / 8.0
    f_res1 = (nx / (8.0 * np.maximum(c1, 1e-6))).astype(np.float16)

    # 24-point grid search over t in [5.0, 24.0]
    t_grid = np.linspace(5.0, 24.0, 24, dtype=np.float32)
    best_c3 = np.full(m, -np.inf, dtype=np.float32)
    best_g3 = np.empty((m, DIMENSION), dtype=np.float32)
    best_norm = np.ones(m, dtype=np.float32)

    for t in t_grid:
        g3 = np.clip(np.floor(t * o_rot) + 0.5, -3.5, 3.5)
        # Enforce exact sign match at numerical boundary o_rot == -0.0 / +0.0
        g3 = np.where(b_msb > 0, np.maximum(g3, 0.5), np.minimum(g3, -0.5))
        gn = np.linalg.norm(g3, axis=1)
        c3 = np.sum(g3 * o_rot, axis=1) / np.maximum(gn, 1e-8)
        imp = c3 > best_c3
        best_c3[imp] = c3[imp]
        best_g3[imp] = g3[imp]
        best_norm[imp] = gn[imp]

    f_res3 = (nx / (best_norm * np.maximum(best_c3, 1e-6))).astype(np.float16)
    u3 = np.rint(best_g3 + 3.5).astype(np.uint8)
    b_lsb = u3 & 3
    packed_lsb = (b_lsb[:, 0:16]
                  | (b_lsb[:, 16:32] << 2)
                  | (b_lsb[:, 32:48] << 4)
                  | (b_lsb[:, 48:64] << 6)).astype(np.uint8)

    c1_rec = np.concatenate([
        packed_msb,
        f_add_f16[:, None].view(np.uint8),
        f_res1[:, None].view(np.uint8),
    ], axis=1)
    c2_rec = np.concatenate([
        packed_lsb,
        f_res3[:, None].view(np.uint8),
    ], axis=1)
    rq3_rec = np.concatenate([
        packed_msb,
        packed_lsb,
        f_add_f16[:, None].view(np.uint8),
        f_res3[:, None].view(np.uint8),
    ], axis=1)
    return c1_rec, c2_rec, rq3_rec


def _encode_rabitq_2b(o_rot: np.ndarray, nx: np.ndarray, f_add_f16: np.ndarray) -> np.ndarray:
    """Vectorized 20-grid optimal 2-bit Extended RaBitQ encoder (20 B/vector)."""
    m = len(o_rot)
    b_msb = (o_rot >= 0.0).astype(np.uint8)
    packed_msb = np.packbits(b_msb, axis=1)

    t_grid = np.linspace(2.0, 14.0, 20, dtype=np.float32)
    best_c2 = np.full(m, -np.inf, dtype=np.float32)
    best_g2 = np.empty((m, DIMENSION), dtype=np.float32)
    best_norm = np.ones(m, dtype=np.float32)

    for t in t_grid:
        g2 = np.clip(np.floor(t * o_rot) + 0.5, -1.5, 1.5)
        g2 = np.where(b_msb > 0, np.maximum(g2, 0.5), np.minimum(g2, -0.5))
        gn = np.linalg.norm(g2, axis=1)
        c2 = np.sum(g2 * o_rot, axis=1) / np.maximum(gn, 1e-8)
        imp = c2 > best_c2
        best_c2[imp] = c2[imp]
        best_g2[imp] = g2[imp]
        best_norm[imp] = gn[imp]

    f_res2 = (nx / (best_norm * np.maximum(best_c2, 1e-6))).astype(np.float16)
    u2 = np.rint(best_g2 + 1.5).astype(np.uint8)
    packed_lsb1 = np.packbits(u2 & 1, axis=1)
    return np.concatenate([
        packed_msb,
        packed_lsb1,
        f_add_f16[:, None].view(np.uint8),
        f_res2[:, None].view(np.uint8),
    ], axis=1)


def _pack25(ids: np.ndarray) -> np.ndarray:
    v = np.where(ids >= 0, ids, SENTINEL_25).astype(np.uint64).reshape(-1, 8)
    w0 = v[:, 0] | (v[:, 1] << 25) | ((v[:, 2] & 0x3FFF) << 50)
    w1 = (v[:, 2] >> 14) | (v[:, 3] << 11) | (v[:, 4] << 36) | ((v[:, 5] & 0x7) << 61)
    w2 = (v[:, 5] >> 3) | (v[:, 6] << 22) | ((v[:, 7] & 0x1FFFF) << 47)
    b24 = (v[:, 7] >> 17).astype(np.uint8)[:, None]
    words = np.stack([w0, w1, w2], axis=1).astype("<u8").view(np.uint8)
    return np.concatenate([words, b24], axis=1).reshape(len(ids), -1)


def _unpack25(buf: np.ndarray, d: int) -> np.ndarray:
    g = buf.reshape(-1, 25)
    w = g[:, :24].copy().view("<u8")
    w0, w1, w2 = w[:, 0], w[:, 1], w[:, 2]
    b24 = g[:, 24].astype(np.uint64)
    mask = np.uint64(SENTINEL_25)
    out = np.empty((len(w0), 8), dtype=np.int32)
    out[:, 0] = w0 & mask
    out[:, 1] = (w0 >> 25) & mask
    out[:, 2] = ((w0 >> 50) | (w1 << 14)) & mask
    out[:, 3] = (w1 >> 11) & mask
    out[:, 4] = (w1 >> 36) & mask
    out[:, 5] = ((w1 >> 61) | (w2 << 3)) & mask
    out[:, 6] = (w2 >> 22) & mask
    out[:, 7] = ((w2 >> 47) | (b24 << 17)) & mask
    out[out == SENTINEL_25] = -1
    return out.reshape(-1, d)


def _pack_twotier60(ids: np.ndarray, base_row: int) -> Tuple[np.ndarray, int, int]:
    """Packs (m, D) int32 IDs into 60 B records: 16 x int16 local deltas [-32767..32767]
    + 7 x uint32 global IDs. Returns (packed_uint8, fits_all_count, dropped_edges)."""
    m, d = ids.shape
    rows = np.arange(base_row, base_row + m, dtype=np.int64)[:, None]
    valid = ids >= 0
    deltas = ids.astype(np.int64) - rows
    is_loc = valid & (deltas >= -32767) & (deltas <= 32767)
    is_glb = valid & ~is_loc

    loc_out = np.full((m, 16), -32768, dtype=np.int16)
    glb_out = np.full((m, 7), 0xFFFFFFFF, dtype=np.uint32)
    dropped = 0
    fits = 0

    for i in range(m):
        ld = deltas[i, is_loc[i]]
        gd = ids[i, is_glb[i]]
        # Overflow from >16 local deltas spills into global slots before dropping
        if len(ld) > 16:
            spill = ids[i, is_loc[i]][16:]
            ld = ld[:16]
            gd = np.concatenate([gd, spill])
        loc_out[i, :len(ld)] = ld.astype(np.int16)
        if len(gd) <= 7:
            fits += 1
            glb_out[i, :len(gd)] = gd.astype(np.uint32)
        else:
            glb_out[i, :] = gd[:7].astype(np.uint32)
            dropped += len(gd) - 7

    buf = np.concatenate([loc_out.view(np.uint8), glb_out.view(np.uint8)], axis=1)
    return buf, fits, dropped


def _unpack_twotier60(buf: np.ndarray, node_ids: np.ndarray) -> np.ndarray:
    m = len(buf)
    loc = np.ascontiguousarray(buf[:, :32]).view("<i2").reshape(m, 16)
    glb = np.ascontiguousarray(buf[:, 32:60]).view("<u4").reshape(m, 7)
    loc_ids = np.where(loc != -32768, node_ids[:, None] + loc.astype(np.int64), -1).astype(np.int32)
    glb_ids = np.where(glb != 0xFFFFFFFF, glb.astype(np.int64), -1).astype(np.int32)
    return np.concatenate([loc_ids, glb_ids], axis=1)


# ======================================================================
# Build-Time Clustering, Cluster-TSP, Vamana Pruning & BFS Repair
# ======================================================================
def _f32(a):
    return np.asarray(a, dtype=np.float32)


def _assign(X, C, spherical=True, topk=1):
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
            tk = min(topk, k)
            lab = np.argpartition(-sc, tk - 1, axis=1)[:, :tk]
            order = np.argsort(-np.take_along_axis(sc, lab, 1), axis=1)
            lab = np.take_along_axis(lab, order, 1)
        labels[s:s + len(xb)] = lab
        scores[s:s + len(xb)] = np.take_along_axis(sc, lab, 1)
    if topk == 1:
        return labels[:, 0], scores[:, 0]
    return labels, scores


def _kmeans(X, k, iters, spherical=True, seed=0):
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
        if empty.any():
            C[empty] = X[rng.choice(n, int(empty.sum()), replace=False)]
        if spherical:
            norm = np.linalg.norm(C, axis=1, keepdims=True)
            norm[norm == 0] = 1
            C = (C / norm).astype(np.float32)
    return C


def _greedy_centroid_tsp(C: np.ndarray) -> np.ndarray:
    """Orders k centroids along a greedy nearest-neighbor cosine TSP chain."""
    k = len(C)
    used = np.zeros(k, dtype=bool)
    order = np.empty(k, dtype=np.int32)
    # Start near global mean of centroids
    mean_c = C.mean(axis=0)
    cur = int(np.argmax(C @ mean_c))
    order[0] = cur
    used[cur] = True
    for i in range(1, k):
        sims = C @ C[cur]
        sims[used] = -np.inf
        cur = int(np.argmax(sims))
        order[i] = cur
        used[cur] = True
    return order


def _train_lloyd_max_1d(vals: np.ndarray, bits: int, iters: int) -> np.ndarray:
    k = 1 << bits
    qs = np.linspace(1.0 / (2 * k), 1.0 - 1.0 / (2 * k), k)
    c = np.quantile(vals, qs).astype(np.float32)
    for _ in range(iters):
        mids = 0.5 * (c[:-1] + c[1:])
        idx = np.searchsorted(mids, vals)
        sums = np.bincount(idx, weights=vals, minlength=k)
        cnts = np.bincount(idx, minlength=k)
        nz = cnts > 0
        c[nz] = (sums[nz] / cnts[nz]).astype(np.float32)
    return c.astype(np.float16)


def _prune(V, Cids, Csim, D, alpha, refill=True, min_deg=12, hw_slots=0, alpha_hw=1.2):
    b, k = Cids.shape
    valid = (Cids >= 0) & np.isfinite(Csim)
    S = np.matmul(V, V.swapaxes(1, 2))
    dpj = np.maximum(0.0, 1.0 - Csim)
    keep = np.zeros((b, k), dtype=bool)
    keep[:, 0] = valid[:, 0]
    a2 = alpha * alpha
    for j in range(1, k):
        dij = np.maximum(0.0, 1.0 - S[:, :j, j])
        blocked = (keep[:, :j] & (a2 * dij <= dpj[:, j:j + 1])).any(1)
        keep[:, j] = valid[:, j] & ~blocked
    j_idx = np.arange(k)[None, :]
    if hw_slots <= 0:
        if refill:
            rank = np.where(keep, j_idx, np.where(valid, k + j_idx, 3 * k))
        else:
            n_kept = keep.sum(1, keepdims=True)
            need = np.maximum(0, min_deg - n_kept)
            drop_ord = np.cumsum(~keep & valid, axis=1)
            extra = (~keep & valid) & (drop_ord <= need)
            rank = np.where(keep | extra, j_idx, 3 * k)
        order = np.argsort(rank, axis=1)[:, :D]
        out = np.full((b, D), -1, dtype=np.int32)
        out_sim = np.full((b, D), -np.inf, dtype=np.float16)
        w = order.shape[1]
        chosen_ok = np.take_along_axis(rank, order, 1) < 3 * k
        out[:, :w] = np.where(chosen_ok, np.take_along_axis(Cids, order, 1), -1)
        out_sim[:, :w] = np.where(chosen_ok, np.take_along_axis(Csim, order, 1).astype(np.float16), -np.inf)
        return out, out_sim

    # Split-budget pruning: d_loc edges with local `alpha`, then hw_slots with `alpha_hw`
    d_loc = max(1, D - hw_slots)
    d_hw = D - d_loc
    if refill:
        rank_loc = np.where(keep, j_idx, np.where(valid, k + j_idx, 3 * k))
    else:
        min_loc = min(min_deg, d_loc)
        n_kept = keep.sum(1, keepdims=True)
        need = np.maximum(0, min_loc - n_kept)
        drop_ord = np.cumsum(~keep & valid, axis=1)
        extra = (~keep & valid) & (drop_ord <= need)
        rank_loc = np.where(keep | extra, j_idx, 3 * k)
    ord_loc = np.argsort(rank_loc, axis=1)[:, :d_loc]
    loc_ok = np.take_along_axis(rank_loc, ord_loc, 1) < 3 * k
    loc_ids = np.full((b, d_loc), -1, dtype=np.int32)
    loc_sim = np.full((b, d_loc), -np.inf, dtype=np.float16)
    w_loc = ord_loc.shape[1]
    loc_ids[:, :w_loc] = np.where(loc_ok, np.take_along_axis(Cids, ord_loc, 1), -1)
    loc_sim[:, :w_loc] = np.where(loc_ok, np.take_along_axis(Csim, ord_loc, 1).astype(np.float16), -np.inf)

    taken = np.zeros((b, k), dtype=bool)
    r_grid = np.broadcast_to(np.arange(b)[:, None], ord_loc.shape)
    taken[r_grid[loc_ok], ord_loc[loc_ok]] = True

    keep_hw = np.zeros((b, k), dtype=bool)
    a2_hw = alpha_hw * alpha_hw
    selected = taken.copy()
    for j in range(k):
        cand_j = valid[:, j] & ~taken[:, j]
        if not cand_j.any():
            continue
        dij = np.maximum(0.0, 1.0 - S[:, :, j])
        prev = selected[:, j].copy()
        selected[:, j] = False
        blocked = (selected & (a2_hw * dij <= dpj[:, j:j + 1])).any(1)
        ok_j = cand_j & ~blocked
        keep_hw[:, j] = ok_j
        selected[:, j] = prev | ok_j

    if refill:
        rank_hw = np.where(keep_hw, j_idx, np.where(valid & ~taken, k + j_idx, 3 * k))
    else:
        rank_hw = np.where(keep_hw, j_idx, 3 * k)
    ord_hw = np.argsort(rank_hw, axis=1)[:, :d_hw]
    hw_ok = np.take_along_axis(rank_hw, ord_hw, 1) < 3 * k
    hw_ids = np.full((b, d_hw), -1, dtype=np.int32)
    hw_sim = np.full((b, d_hw), -np.inf, dtype=np.float16)
    w_hw = ord_hw.shape[1]
    hw_ids[:, :w_hw] = np.where(hw_ok, np.take_along_axis(Cids, ord_hw, 1), -1)
    hw_sim[:, :w_hw] = np.where(hw_ok, np.take_along_axis(Csim, ord_hw, 1).astype(np.float16), -np.inf)
    return np.concatenate([loc_ids, hw_ids], axis=1), np.concatenate([loc_sim, hw_sim], axis=1)


def _forward_edges(X, C, lab, D, out, out_sim, log, batch=8192):
    n = len(X)
    nc = len(C)
    prim = lab[:, 0]
    m_order = np.argsort(prim, kind="stable")
    m_off = np.searchsorted(prim[m_order], np.arange(nc + 1))
    del prim
    q_cluster = lab.ravel()
    q_order = np.argsort(q_cluster, kind="stable")
    q_point = (q_order // lab.shape[1]).astype(np.int32)
    q_off = np.searchsorted(q_cluster[q_order], np.arange(nc + 1))
    del q_cluster, q_order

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
            S[qs[:, None] == mem[None, :]] = -np.inf
            k = min(KC, len(mem))
            idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
            r = qs - lo
            ms = np.concatenate([best_s[r], np.take_along_axis(S, idx, 1)], 1)
            mi = np.concatenate([best_i[r], mem[idx].astype(np.int32)], 1)
            tk = min(KC, ms.shape[1])
            top = np.argpartition(-ms, tk - 1, axis=1)[:, :tk]
            best_s[r, :tk] = np.take_along_axis(ms, top, 1)
            best_i[r, :tk] = np.take_along_axis(mi, top, 1)
        o = np.argsort(-best_s, axis=1)
        best_s = np.take_along_axis(best_s, o, 1)
        best_i = np.take_along_axis(best_i, o, 1)
        best_i[~np.isfinite(best_s)] = -1
        for s in range(0, hi - lo, batch):
            e = min(s + batch, hi - lo)
            ids = best_i[s:e]
            pr_ids, pr_sim = _prune(_f32(X[np.maximum(ids, 0)]), ids, best_s[s:e],
                                    D, ALPHA, REFILL_SLOTS, MIN_DEGREE)
            out[lo + s:lo + e] = pr_ids
            out_sim[lo + s:lo + e] = pr_sim
        del best_s, best_i
        if log:
            log(f"  forward edges: pass {p + 1}/{passes} done ({time.time() - t0:.0f}s)")


def _collect_sim_reverse(src_graph, src_sim, n: int, d: int, tmp_dir: str, tag: str, big: bool):
    """Collects top-D similarity-ranked incoming edges per node without ID-order bias."""
    inn_path = os.path.join(tmp_dir, f"{tag}.npy") if big else None
    inn = (np.lib.format.open_memmap(inn_path, mode="w+", dtype=np.int32, shape=(n, d))
           if big else np.empty((n, d), dtype=np.int32))
    inn[:] = -1

    n_shards = max(1, math.ceil(n * d * 10 / 1_200_000_000))
    sh_bounds = np.linspace(0, n, n_shards + 1).astype(np.int64)
    for sh in range(n_shards):
        d_lo, d_hi = int(sh_bounds[sh]), int(sh_bounds[sh + 1])
        srcs, dsts, sims = [], [], []
        for s in range(0, n, CHUNK):
            f = np.asarray(src_graph[s:s + CHUNK])
            fs = np.asarray(src_sim[s:s + CHUNK])
            mask = (f >= d_lo) & (f < d_hi)
            r_idx, c_idx = np.nonzero(mask)
            srcs.append(r_idx.astype(np.int32) + s)
            dsts.append(f[r_idx, c_idx])
            sims.append(fs[r_idx, c_idx])
        if not dsts:
            continue
        src_a = np.concatenate(srcs)
        dst_a = np.concatenate(dsts)
        sim_a = np.concatenate(sims)
        del srcs, dsts, sims
        if len(dst_a) == 0:
            continue
        order = np.lexsort((-sim_a.astype(np.float32), dst_a))
        src_a, dst_a = src_a[order], dst_a[order]
        del sim_a, order
        first = np.searchsorted(dst_a, dst_a, side="left")
        rank = np.arange(len(dst_a)) - first
        keep = rank < d
        inn[dst_a[keep], rank[keep]] = src_a[keep]
        del src_a, dst_a, first, rank, keep
    return inn, inn_path


def _reverse_and_highway_prune(X, fwd, fwd_sim, medoid_ids, D, out, log,
                               tmp_dir, batch=4096):
    """Two-pass Vamana build:
    1) Union fwd + sim-ranked reverse + highway medoids -> G0
    2) Vectorized 2-hop neighbor expansion over G0 -> G1, then sim-ranked reverse
       of G1 -> out, followed by BFS reachability repair from medoid_ids[0]."""
    n = len(fwd)
    big = n * D * 4 > BIG_BYTES

    def make_arr(name, dtype):
        if big:
            p = os.path.join(tmp_dir, f"{name}.npy")
            return np.lib.format.open_memmap(p, mode="w+", dtype=dtype, shape=(n, D)), p
        return np.empty((n, D), dtype=dtype), None

    def drop_arr(arr, path):
        del arr
        gc.collect()
        if path and os.path.exists(path):
            os.remove(path)

    # Pass 1: union(fwd, inn, highway medoids) -> G0
    inn, inn_path = _collect_sim_reverse(fwd, fwd_sim, n, D, tmp_dir, "inn1", big)
    if log:
        log("  pass 1: similarity-ranked reverse edges collected")

    stride = max(1, len(medoid_ids) // 256)
    hw_anchors = medoid_ids[::stride][:256]
    hw_vecs = _f32(X[hw_anchors])
    hw_k = min(len(hw_anchors), 8)

    g0, g0_path = make_arr("g0", np.int32)
    for s in range(0, n, batch):
        P = np.arange(s, min(s + batch, n))
        xp = _f32(X[P])
        esim = xp @ hw_vecs.T
        top_e = (np.argpartition(-esim, hw_k - 1, axis=1)[:, :hw_k]
                 if hw_k < len(hw_anchors) else np.broadcast_to(np.arange(hw_k), (len(P), hw_k)))
        hw_ids = hw_anchors[top_e]
        ids = np.sort(np.concatenate([np.asarray(fwd[P]), np.asarray(inn[P]), hw_ids], 1), axis=1)
        ids[ids == P[:, None]] = -1
        ids[:, 1:][ids[:, 1:] == ids[:, :-1]] = -1
        V = _f32(X[np.maximum(ids, 0)])
        sims = np.matmul(V, xp[:, :, None]).squeeze(-1)
        sims[ids < 0] = -np.inf
        o = np.argsort(-sims, axis=1)
        ids, sims = np.take_along_axis(ids, o, 1), np.take_along_axis(sims, o, 1)
        V = np.take_along_axis(V, o[:, :, None], 1)
        g0[P], _ = _prune(V, ids, sims, D, ALPHA, REFILL_SLOTS, MIN_DEGREE)
    drop_arr(inn, inn_path)
    if log:
        log("  pass 1: intermediate graph G0 pruned")

    # Pass 2: 2-hop expansion over G0 (top-12 neighbors' D neighbors = 288 cands) -> G1
    g1, g1_path = make_arr("g1", np.int32)
    g1_sim, g1_sim_path = make_arr("g1_sim", np.float16)
    hop_k = min(12, D)
    top_cand = 128
    for s in range(0, n, batch):
        P = np.arange(s, min(s + batch, n))
        xp = _f32(X[P])
        esim = xp @ hw_vecs.T
        top_e = (np.argpartition(-esim, hw_k - 1, axis=1)[:, :hw_k]
                 if hw_k < len(hw_anchors) else np.broadcast_to(np.arange(hw_k), (len(P), hw_k)))
        hw_ids = hw_anchors[top_e]

        g0p = np.asarray(g0[P])
        n1 = g0p[:, :hop_k]
        n2 = np.asarray(g0[np.maximum(n1, 0)]).reshape(len(P), hop_k * D)
        n2[np.repeat(n1 < 0, D, axis=1)] = -1

        ids = np.sort(np.concatenate([g0p, n2, hw_ids], 1), axis=1)
        ids[ids == P[:, None]] = -1
        ids[:, 1:][ids[:, 1:] == ids[:, :-1]] = -1
        V = _f32(X[np.maximum(ids, 0)])
        sims = np.matmul(V, xp[:, :, None]).squeeze(-1)
        sims[ids < 0] = -np.inf
        k_keep = min(top_cand, ids.shape[1])
        tk = np.argpartition(-sims, k_keep - 1, axis=1)[:, :k_keep]
        c_ids = np.take_along_axis(ids, tk, 1)
        c_sims = np.take_along_axis(sims, tk, 1)
        o = np.argsort(-c_sims, axis=1)
        c_ids = np.take_along_axis(c_ids, o, 1)
        c_sims = np.take_along_axis(c_sims, o, 1)
        V_top = _f32(X[np.maximum(c_ids, 0)])
        g1[P], g1_sim[P] = _prune(V_top, c_ids, c_sims, D, ALPHA, REFILL_SLOTS, MIN_DEGREE)
    drop_arr(g0, g0_path)
    if log:
        log("  pass 2: 2-hop expansion pruned into G1")

    # Final pass: union(G1, sim-ranked reverse of G1, highway medoids) -> out
    inn2, inn2_path = _collect_sim_reverse(g1, g1_sim, n, D, tmp_dir, "inn2", big)
    for s in range(0, n, batch):
        P = np.arange(s, min(s + batch, n))
        xp = _f32(X[P])
        esim = xp @ hw_vecs.T
        top_e = (np.argpartition(-esim, hw_k - 1, axis=1)[:, :hw_k]
                 if hw_k < len(hw_anchors) else np.broadcast_to(np.arange(hw_k), (len(P), hw_k)))
        hw_ids = hw_anchors[top_e]
        ids = np.sort(np.concatenate([np.asarray(g1[P]), np.asarray(inn2[P]), hw_ids], 1), axis=1)
        ids[ids == P[:, None]] = -1
        ids[:, 1:][ids[:, 1:] == ids[:, :-1]] = -1
        V = _f32(X[np.maximum(ids, 0)])
        sims = np.matmul(V, xp[:, :, None]).squeeze(-1)
        sims[ids < 0] = -np.inf
        o = np.argsort(-sims, axis=1)
        ids, sims = np.take_along_axis(ids, o, 1), np.take_along_axis(sims, o, 1)
        V = np.take_along_axis(V, o[:, :, None], 1)
        out[P], _ = _prune(V, ids, sims, D, ALPHA, REFILL_SLOTS, MIN_DEGREE,
                           HW_SLOTS, ALPHA_HW)
    drop_arr(g1, g1_path)
    drop_arr(g1_sim, g1_sim_path)
    drop_arr(inn2, inn2_path)

    # BFS reachability verification & repair from medoid_ids[0]
    root = int(medoid_ids[0])
    reached = np.zeros(n, dtype=bool)
    reached[root] = True
    frontier = np.array([root], dtype=np.int32)
    while len(frontier) > 0:
        nb = np.asarray(out[frontier]).ravel()
        nb = nb[nb >= 0]
        nb = np.unique(nb[~reached[nb]])
        reached[nb] = True
        frontier = nb
    n_unreached = int((~reached).sum())
    if n_unreached > 0:
        unr = np.flatnonzero(~reached)
        for u in unr.tolist():
            src = max(0, u - 1)
            while src > 0 and not reached[src]:
                src -= 1
            if not reached[src]:
                src = root
            row = np.array(out[src])
            slot = int(np.argmin(row >= 0)) if (row < 0).any() else (D - 1)
            row[slot] = u
            out[src] = row
            reached[u] = True
    if log:
        log(f"  Vamana 2-hop + reverse pruned; BFS unreached repaired: {n_unreached}")


# ======================================================================
# Standalone Quantizer + Entry Encoder (Callable Without Graph Rebuild!)
# ======================================================================
def encode_codes_and_entry(X, raw_graph, medoid_ids, index_dir: str,
                           quant: str, entry_mode: str, pack_mode: str,
                           d0: int, part_nodes: int, k_seed: int, log=None):
    """Encodes meta.bin, codes*.bin, and entry.bin / L1_nav.bin onto index_dir."""
    n = len(X)
    qmode = QUANT_CODES[quant]
    emode = ENTRY_CODES[entry_mode]
    pmode = PACK_CODES[pack_mode]
    rng = np.random.default_rng(17)

    # 1. Compute exact float64 mean mu & 2-round RHT parameters
    mu_sum = np.zeros(DIMENSION, dtype=np.float64)
    for s in range(0, n, CHUNK):
        mu_sum += np.asarray(X[s:min(s + CHUNK, n)], dtype=np.float64).sum(axis=0)
    mu = (mu_sum / n).astype(np.float32)
    mu_norm2 = float(np.dot(mu, mu))

    s1_bits = rng.integers(0, 2, size=DIMENSION, dtype=np.uint8)
    s2_bits = rng.integers(0, 2, size=DIMENSION, dtype=np.uint8)
    s1_pack = np.packbits(s1_bits, bitorder="little")
    s2_pack = np.packbits(s2_bits, bitorder="little")
    signs1 = np.where(s1_bits > 0, 1.0, -1.0).astype(np.float32)
    signs2 = np.where(s2_bits > 0, 1.0, -1.0).astype(np.float32)
    perm64 = rng.permutation(DIMENSION).astype(np.uint8)

    # Always prepare 1-bit BC codes for L1_nav or split13/rq3 if needed
    cb_f16 = np.empty(0, dtype=np.float16)
    if qmode in (0, 1):
        bits = 3 if qmode == 0 else 4
        code_bytes = 24 if bits == 3 else 32
        samp = np.sort(rng.choice(n, min(n, SAMPLE), replace=False))
        xr_s = _rht2(_f32(X[samp]) - mu, signs1, signs2, perm64)
        cb_f16 = _train_lloyd_max_1d(xr_s.ravel(), bits, LM_ITERS)
        mids = 0.5 * (cb_f16[:-1].astype(np.float32) + cb_f16[1:].astype(np.float32))
        with open(os.path.join(index_dir, "codes.bin"), "wb") as fc:
            for s in range(0, n, CHUNK):
                e = min(s + CHUNK, n)
                xr = _rht2(_f32(X[s:e]) - mu, signs1, signs2, perm64)
                fc.write(_pack_sq_codes(np.searchsorted(mids, xr), bits).tobytes())
    elif qmode == 2:
        bits = 3
        code_bytes = 26
        samp = np.sort(rng.choice(n, min(n, SAMPLE), replace=False))
        xs = _f32(X[samp])
        xc = xs - mu
        nx = np.linalg.norm(xc, axis=1, keepdims=True)
        or_s = _rht2(xc / np.maximum(nx, 1e-8), signs1, signs2, perm64)
        cb_f16 = _train_lloyd_max_1d(or_s.ravel(), bits, LM_ITERS)
        mids = 0.5 * (cb_f16[:-1].astype(np.float32) + cb_f16[1:].astype(np.float32))
        with open(os.path.join(index_dir, "codes.bin"), "wb") as fc:
            for s in range(0, n, CHUNK):
                e = min(s + CHUNK, n)
                xb = _f32(X[s:e])
                f_add = (xb @ mu).astype(np.float16)
                xcb = xb - mu
                nxb = np.linalg.norm(xcb, axis=1, keepdims=True)
                orb = _rht2(xcb / np.maximum(nxb, 1e-8), signs1, signs2, perm64)
                sq3 = _pack_sq_codes(np.searchsorted(mids, orb), 3)
                fc.write(np.concatenate([sq3, f_add[:, None].view(np.uint8)], axis=1).tobytes())
    else:
        code_bytes = {3: 12, 4: 28, 5: 20}[qmode]
        f1 = open(os.path.join(index_dir, "codes_1b.bin"), "wb") if qmode == 3 else None
        f2 = open(os.path.join(index_dir, "codes_ex2b.bin"), "wb") if qmode == 3 else None
        frq = open(os.path.join(index_dir, "codes.bin"), "wb") if qmode in (4, 5) else None
        try:
            for s in range(0, n, CHUNK):
                e = min(s + CHUNK, n)
                xb = _f32(X[s:e])
                f_add = (xb @ mu).astype(np.float16)
                xcb = xb - mu
                nxb = np.linalg.norm(xcb, axis=1)
                orb = _rht2(xcb / np.maximum(nxb[:, None], 1e-8), signs1, signs2, perm64)
                if qmode == 5:
                    frq.write(_encode_rabitq_2b(orb, nxb, f_add).tobytes())
                else:
                    c1_r, c2_r, rq3_r = _encode_rabitq_1b_and_3b(orb, nxb, f_add)
                    if qmode == 3:
                        f1.write(c1_r.tobytes())
                        f2.write(c2_r.tobytes())
                    else:
                        frq.write(rq3_r.tobytes())
        finally:
            for fh in (f1, f2, frq):
                if fh:
                    fh.close()

    # 2. Entry structure: table64 or l1nav
    if emode == 0:
        # Pick up to N_ENTRIES farthest-point medoids from medoid_ids
        m_vecs = _f32(X[medoid_ids])
        n_ent = min(N_ENTRIES, len(medoid_ids))
        chosen = [0]
        min_s = m_vecs @ m_vecs[0]
        for _ in range(1, n_ent):
            nxt = int(np.argmin(min_s))
            chosen.append(nxt)
            min_s = np.minimum(min_s, m_vecs @ m_vecs[nxt])
        ent_ids = np.sort(medoid_ids[chosen]).astype(np.uint32)
        n_ent = len(ent_ids)
        c_path = os.path.join(index_dir, "codes_1b.bin" if qmode == 3 else "codes.bin")
        ent_codes = np.empty((n_ent, code_bytes), dtype=np.uint8)
        with open(c_path, "rb") as fc:
            for i, eid in enumerate(ent_ids.tolist()):
                fc.seek(int(eid) * code_bytes)
                ent_codes[i] = np.frombuffer(fc.read(code_bytes), dtype=np.uint8)
        with open(os.path.join(index_dir, "entry.bin"), "wb") as fe:
            fe.write(np.concatenate([ent_ids[:, None].view(np.uint8), ent_codes], axis=1).tobytes())
        l1_medoid = 0
    else:
        # Build Layer-1 Vamana graph (degree L1_DEGREE=12) over medoid_ids with inline 12B 1-bit codes
        l1_ids = np.sort(medoid_ids).astype(np.uint32)
        l1_n = len(l1_ids)
        n_ent = l1_n
        M_x = _f32(X[l1_ids])
        l1_medoid = int(np.argmax(M_x @ mu))
        # Exact k-NN among medoids + RobustPrune
        d1 = L1_DEGREE
        l1_adj = np.full((l1_n, d1), 0xFFFF, dtype=np.uint16)
        b_sz = 2048
        kc1 = min(48, max(1, l1_n - 1))
        for s in range(0, l1_n, b_sz):
            e = min(s + b_sz, l1_n)
            S = M_x[s:e] @ M_x.T
            S[np.arange(s, e)[:, None] == np.arange(l1_n)[None, :]] = -np.inf
            idx = np.argpartition(-S, kc1 - 1, axis=1)[:, :kc1]
            sc = np.take_along_axis(S, idx, 1)
            ord_s = np.argsort(-sc, axis=1)
            idx = np.take_along_axis(idx, ord_s, 1).astype(np.int32)
            sc = np.take_along_axis(sc, ord_s, 1)
            pr, _ = _prune(M_x[idx], idx, sc, d1, ALPHA, True, d1)
            l1_adj[s:e] = np.where(pr >= 0, pr, 0xFFFF).astype(np.uint16)

        # 1-bit BC codes for all l1_n medoids
        f_add_m = (M_x @ mu).astype(np.float16)
        xcm = M_x - mu
        nxm = np.linalg.norm(xcm, axis=1)
        orm = _rht2(xcm / np.maximum(nxm[:, None], 1e-8), signs1, signs2, perm64)
        c1_m, _, _ = _encode_rabitq_1b_and_3b(orm, nxm, f_add_m)
        # Pad 1 extra zero row at index l1_n for 0xFFFF empty slots
        c1_pad = np.vstack([c1_m, np.zeros((1, 12), dtype=np.uint8)])
        safe_idx = np.where(l1_adj != 0xFFFF, l1_adj, l1_n)
        inl_c1 = c1_pad[safe_idx].reshape(l1_n, d1 * 12)
        rec = np.concatenate([
            l1_ids[:, None].view(np.uint8),
            c1_m,
            l1_adj.view(np.uint8),
            inl_c1,
        ], axis=1)  # 4 + 12 + 24 + 144 = 184 B/record
        with open(os.path.join(index_dir, "L1_nav.bin"), "wb") as fl:
            fl.write(rec.tobytes())

    # 3. Write meta.bin header (36 B) + optional mu (256 B when qmode>=2 or emode==1) + RHT (80 B) + cb_f16
    need_mu = 1 if (qmode >= 2 or emode == 1) else 0
    seed_meta = l1_medoid if emode == 1 else k_seed
    hdr = struct.pack("<8If", n, d0, qmode, emode, pmode, n_ent, part_nodes, seed_meta,
                      mu_norm2 if need_mu else 0.0)
    with open(os.path.join(index_dir, "meta.bin"), "wb") as fm:
        fm.write(hdr)
        if need_mu:
            fm.write(mu.tobytes())
        fm.write(s1_pack.tobytes())
        fm.write(s2_pack.tobytes())
        fm.write(perm64.tobytes())
        if len(cb_f16) > 0:
            fm.write(cb_f16.tobytes())

    if log:
        log(f"encoded quant={quant} entry={entry_mode} (n_ent={n_ent})")


def clone_graph_and_reencode(db_path: str, base_index_dir: str, dst_index_dir: str,
                             quant: str, entry_mode: str, pack_mode: str = "pack25"):
    """Reuses perm.bin, medoids.npy, and raw_graph / graph_*.bin from base_index_dir
    to create a new variant index in ~1-2 min without rebuilding the Vamana graph."""
    os.makedirs(dst_index_dir, exist_ok=True)
    for fn in os.listdir(dst_index_dir):
        p = os.path.join(dst_index_dir, fn)
        if os.path.isfile(p):
            os.remove(p)

    # Hardlink or copy perm.bin and graph_*.bin (unless pack_mode changed)
    def link_or_copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)

    link_or_copy(os.path.join(base_index_dir, "perm.bin"), os.path.join(dst_index_dir, "perm.bin"))
    n = os.path.getsize(db_path) // ROW_BYTES
    meta_b = open(os.path.join(base_index_dir, "meta.bin"), "rb").read(36)
    _, d0, _, _, base_pmode, _, part_nodes, _, _ = struct.unpack("<8If", meta_b)

    if PACK_CODES[pack_mode] == base_pmode:
        for fn in os.listdir(base_index_dir):
            if fn.startswith("graph_"):
                link_or_copy(os.path.join(base_index_dir, fn), os.path.join(dst_index_dir, fn))
    else:
        # Convert base pack25 graph_*.bin into twotier60 (or vice versa)
        blk_in = (d0 * 25) // 8
        fits_tot, drop_tot = 0, 0
        for p in range(0, n, part_nodes):
            e = min(p + part_nodes, n)
            raw_in = np.fromfile(os.path.join(base_index_dir, f"graph_{p // part_nodes}.bin"),
                                 dtype=np.uint8).reshape(e - p, blk_in)
            ids = _unpack25(raw_in, d0)
            with open(os.path.join(dst_index_dir, f"graph_{p // part_nodes}.bin"), "wb") as fg:
                for s in range(0, e - p, CHUNK):
                    se = min(s + CHUNK, e - p)
                    buf, fits, drop = _pack_twotier60(ids[s:se], p + s)
                    fg.write(buf.tobytes())
                    fits_tot += fits
                    drop_tot += drop
        print(f"[repack twotier60] nodes fitting <=7 global: {fits_tot/n:.2%}, edges dropped: {drop_tot:,}")

    perm = np.fromfile(os.path.join(dst_index_dir, "perm.bin"), dtype=np.uint32)
    medoids = np.load(os.path.join(base_index_dir, "medoids.npy"))
    X_raw = np.memmap(db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))

    # Materialize reordered view via temporary file if large, else RAM
    tmp_x = os.path.join(dst_index_dir, "_tmp_x.dat")
    X = np.memmap(tmp_x, dtype=np.float32, mode="w+", shape=(n, DIMENSION))
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        X[s:e] = X_raw[perm[s:e]]
    X.flush()
    del X_raw, perm

    encode_codes_and_entry(X, None, medoids, dst_index_dir, quant, entry_mode,
                           pack_mode, d0, part_nodes, K_SEED)
    del X
    gc.collect()
    os.remove(tmp_x)


# ======================================================================
class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        self.db_path = database_file_path
        self.index_path = index_file_path or (
            os.path.splitext(database_file_path)[0] + INDEX_SUFFIX)
        if new_db:
            self._build_index()

    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def insert_records(self, rows: Annotated[np.ndarray, (int, DIMENSION)]):
        num_old = self._get_num_records()
        full_shape = (num_old + len(rows), DIMENSION)
        mm = np.memmap(self.db_path, dtype=np.float32, mode="r+", shape=full_shape)
        mm[num_old:] = rows
        mm.flush()
        del mm
        self._build_index()

    def get_one_row(self, row_num: int) -> np.ndarray:
        mm = np.memmap(self.db_path, dtype=np.float32, mode="r",
                       shape=(1, DIMENSION), offset=row_num * ROW_BYTES)
        return np.array(mm[0])

    def get_all_rows(self) -> np.ndarray:
        n = self._get_num_records()
        return np.array(np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION)))

    def _f(self, name: str) -> str:
        return os.path.join(self.index_path, name)

    # ------------------------------------------------------------------
    # Full Out-of-Core Build
    # ------------------------------------------------------------------
    def _build_index(self):
        t0 = time.time()

        def log(s):
            print(f"[vamana build {time.time() - t0:6.0f}s] {s}", flush=True)

        assert D0 % 8 == 0, "D0 must be a multiple of 8"
        os.makedirs(self.index_path, exist_ok=True)
        tmp = self._f("tmp")
        os.makedirs(tmp, exist_ok=True)
        n = self._get_num_records()
        X_raw = np.memmap(self.db_path, dtype=np.float32, mode="r", shape=(n, DIMENSION))
        rng = np.random.default_rng(7)

        # 1. Spherical k-means + Greedy Centroid TSP physical ID ordering
        nc = max(1, min(L1_CLUSTERS_20M, max(64 if n >= 64 else n, n // CLUSTER_SIZE)))
        samp_idx = np.sort(rng.choice(n, min(n, max(nc * 40, 20_000)), replace=False))
        C_orig = _kmeans(_f32(X_raw[samp_idx]), nc, GRAPH_KMEANS_ITERS, spherical=True, seed=5)
        tsp_order = _greedy_centroid_tsp(C_orig)
        C = C_orig[tsp_order]
        del C_orig

        t = min(T, max(1, nc))
        lab_raw, sc_raw = _assign(X_raw, C, spherical=True, topk=t)
        if lab_raw.ndim == 1:
            lab_raw = lab_raw[:, None]
            sc_raw = sc_raw[:, None]

        # Sort by TSP cluster ID, breaking intra-cluster order smoothly by primary similarity
        perm = np.lexsort((-sc_raw[:, 0], lab_raw[:, 0])).astype(np.uint32)
        perm.tofile(self._f("perm.bin"))
        lab = lab_raw[perm]
        del lab_raw, sc_raw

        x_perm_path = os.path.join(tmp, "X_perm.dat")
        X = np.memmap(x_perm_path, dtype=np.float32, mode="w+", shape=(n, DIMENSION))
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            X[s:e] = X_raw[perm[s:e]]
        X.flush()
        del X_raw, perm
        log(f"Cluster-TSP reordered {n:,} vectors across {nc:,} clusters")

        # Extract cluster medoids (one per non-empty cluster)
        prim = lab[:, 0]
        m_off = np.searchsorted(prim, np.arange(nc + 1))
        medoids = []
        for c in range(nc):
            a, b = int(m_off[c]), int(m_off[c + 1])
            if b > a:
                best_local = int(np.argmax(_f32(X[a:b]) @ C[c]))
                medoids.append(a + best_local)
        medoid_ids = np.asarray(medoids, dtype=np.int32)

        # 2. Build Flat Vamana Graph
        big = n * D0 * 4 > BIG_BYTES
        fwd = (np.lib.format.open_memmap(os.path.join(tmp, "fwd.npy"), mode="w+",
                                         dtype=np.int32, shape=(n, D0))
               if big else np.empty((n, D0), dtype=np.int32))
        fwd_sim = (np.lib.format.open_memmap(os.path.join(tmp, "fwd_sim.npy"), mode="w+",
                                             dtype=np.float16, shape=(n, D0))
                   if big else np.empty((n, D0), dtype=np.float16))
        _forward_edges(X, C, lab, D0, fwd, fwd_sim, log)
        del lab, C

        out = (np.lib.format.open_memmap(os.path.join(tmp, "out.npy"), mode="w+",
                                         dtype=np.int32, shape=(n, D0))
               if big else np.empty((n, D0), dtype=np.int32))
        _reverse_and_highway_prune(X, fwd, fwd_sim, medoid_ids, D0, out, log, tmp)
        del fwd, fwd_sim
        gc.collect()
        if big:
            os.remove(os.path.join(tmp, "fwd.npy"))
            os.remove(os.path.join(tmp, "fwd_sim.npy"))

        # Measure int16 local gap occupancy on the built Cluster-TSP graph
        loc_thresh = max(256, int(32767 * (n / 20_000_000)))
        fits_20m_scale = 0
        deg_sum = 0
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            nb = np.asarray(out[s:e])
            ok = nb >= 0
            deg_sum += int(ok.sum())
            gaps = np.abs(nb.astype(np.int64) - np.arange(s, e, dtype=np.int64)[:, None])
            n_far = (ok & (gaps > loc_thresh)).sum(axis=1)
            fits_20m_scale += int((n_far <= 7).sum())
        log(f"mean degree={deg_sum/n:.1f}; nodes with <=7 global edges (scaled ±{loc_thresh}): {fits_20m_scale/n:.2%}")

        # Write graph_*.bin (and graph_ext1_*.bin for highway-preserving two-tier pmode == 2)
        pmode = PACK_CODES[PACK_MODE]
        for p in range(0, n, PART_NODES):
            e = min(p + PART_NODES, n)
            part_id = p // PART_NODES
            if pmode == 2:
                with open(self._f(f"graph_{part_id}.bin"), "wb") as fg, \
                     open(self._f(f"graph_ext1_{part_id}.bin"), "wb") as fe1:
                    for s in range(p, e, CHUNK):
                        se = min(s + CHUNK, e)
                        arr = np.array(out[s:se])
                        core = np.concatenate([arr[:, :D_LOCAL], arr[:, D_LOCAL + D_EXT1:D0]], axis=1)
                        ext1 = arr[:, D_LOCAL:D_LOCAL + D_EXT1]
                        fg.write(_pack25(core).tobytes())
                        fe1.write(_pack25(ext1).tobytes())
            else:
                with open(self._f(f"graph_{part_id}.bin"), "wb") as fg:
                    for s in range(p, e, CHUNK):
                        se = min(s + CHUNK, e)
                        arr = np.array(out[s:se])
                        if pmode == 0:
                            fg.write(_pack25(arr).tobytes())
                        else:
                            buf, _, _ = _pack_twotier60(arr, s)
                            fg.write(buf.tobytes())

        # 3. Encode codes + entry + meta.bin
        d0_meta = (D_CORE | (D_EXT1 << 8)) if pmode == 2 else D0
        encode_codes_and_entry(X, out, medoid_ids, self.index_path, QUANT, ENTRY_MODE,
                               PACK_MODE, d0_meta, PART_NODES, K_SEED, log)

        del out, X
        gc.collect()
        os.remove(x_perm_path)
        if big:
            os.remove(os.path.join(tmp, "out.npy"))
        os.rmdir(tmp)
        log("done")

    # ------------------------------------------------------------------
    # Zero-Cache Retrieval
    # ------------------------------------------------------------------
    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     knob: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.size != DIMENSION:
            raise ValueError(f"Expected {DIMENSION}-dim query, got {q.shape}")
        q64 = q.astype(np.float64)
        qn = float(np.linalg.norm(q))
        if qn > 0.0:
            q = q / qn

        k_eff = max(top_k, int(knob))
        stop_mode = STOP_MODE
        use_abs = stop_mode in ("abs", "abs_pip")
        use_pip = stop_mode in ("pip", "abs_pip")
        ef_cap = max(24, int(EF_CAP_MULT * k_eff))
        max_exp = min(MAX_EXP_CAP, max(40, int(3.0 * ef_cap)))
        gamma = GAMMA_BASE + GAMMA_SCALE * (k_eff ** 0.55)
        patience = max(PATIENCE_MIN, min(90, int(4.0 * (k_eff ** 0.52))))
        min_exp = max(10, min(60, int(3.0 * (k_eff ** 0.48))))
        high_k = (k_eff >= EXT1_KNOB)
        eps_ub = EPS_UB if high_k else EPS_UB_LOW
        r_scale = R_SCALE if high_k else R_SCALE_LOW
        r_max = R_MAX if high_k else R_MAX_LOW
        r_rerank = min(r_max, min(ef_cap, max(R_MIN, int(4 + r_scale * (k_eff ** 0.85)))))
        default_gate = min(ef_cap, max(r_rerank, k_eff // 2))
        rr_cap = max(r_rerank, default_gate) if GATE_CAP_MAX <= 0 else r_rerank
        gate_k = rr_cap if GATE_CAP_MAX <= 0 else min(r_rerank, GATE_CAP_MAX)
        batch = (BATCH_SMALL if k_eff < 120
                 else (BATCH_MED if k_eff < 240
                       else (BATCH_LARGE if k_eff < 700 else BATCH_XLARGE)))

        with _QueryIO(READ_WORKERS) as io:
            # 1. Read meta.bin & prepare query rotation / lookup tables
            mb = io.read_all_bytes(self._f("meta.bin"))
            n, d0, qmode, emode, pmode, n_ent, part, k_seed, mu_norm2 = struct.unpack_from("<8If", mb, 0)
            use_abs = use_abs and (qmode >= 2)
            off = 36
            need_mu = (qmode >= 2 or emode == 1)
            if need_mu:
                mu = np.frombuffer(mb, dtype=np.float32, count=DIMENSION, offset=off)
                off += 256
                q_dot_mu = _dot_mu(q, mu)
                io.dist(1, ROW_BYTES)
                q_const = q_dot_mu - mu_norm2
                q_c = q - mu
                n_q = float(np.linalg.norm(q_c))
                one_plus_mu2 = 1.0 + mu_norm2
            else:
                mu = None
                q_const = 0.0
                n_q = 1.0
                one_plus_mu2 = 1.0

            s1_u8 = np.frombuffer(mb, dtype=np.uint8, count=8, offset=off); off += 8
            s2_u8 = np.frombuffer(mb, dtype=np.uint8, count=8, offset=off); off += 8
            perm64 = np.frombuffer(mb, dtype=np.uint8, count=64, offset=off); off += 64
            signs1 = _unpack_signs(s1_u8)
            signs2 = _unpack_signs(s2_u8)

            q_rot_raw = _rht2(q, signs1, signs2, perm64) if qmode in (0, 1) else None
            q_rot_bc = _rht2(q_c / max(n_q, 1e-8), signs1, signs2, perm64) if need_mu else None
            sum_qrot_bc = float(np.sum(q_rot_bc)) if q_rot_bc is not None else 0.0
            if q_rot_bc is not None and (qmode == 3 or emode == 1):
                lut1b = np.ascontiguousarray((_BITS8_256 @ q_rot_bc.reshape(8, 8).T).T)
                lut2b = np.ascontiguousarray((_Q2_256 @ q_rot_bc.reshape(4, 16)).T) if qmode == 3 else None
            else:
                lut1b = None
                lut2b = None

            t1 = None
            if qmode in (0, 1):
                cb_f16 = np.frombuffer(mb, dtype=np.float16, offset=off)
                t1 = _adc_lut(q_rot_raw, cb_f16)
                io.dist(DIMENSION * len(cb_f16), FLOAT32_ELEMENT_SIZE)
            elif qmode == 2:
                cb_f16 = np.frombuffer(mb, dtype=np.float16, offset=off)
                t1 = _adc_lut(n_q * q_rot_bc, cb_f16)
                io.dist(DIMENSION * len(cb_f16), FLOAT32_ELEMENT_SIZE)

            code_bytes = {0: 24, 1: 32, 2: 26, 3: 12, 4: 28, 5: 20}[qmode]
            c_main_path = self._f("codes_1b.bin" if qmode == 3 else "codes.bin")
            c_ex_path = self._f("codes_ex2b.bin") if qmode == 3 else None
            if pmode == 2:
                d_core = d0 & 0xFF
                d_ext1 = (d0 >> 8) & 0xFF
                d_ext2 = (d0 >> 16) & 0xFF
                blk_bytes = (d_core * 25) // 8
                blk_ext1 = (d_ext1 * 25) // 8
                blk_ext2 = (d_ext2 * 25) // 8
                use_ext1 = d_ext1 > 0 and k_eff >= EXT1_KNOB
                use_ext2 = d_ext2 > 0 and k_eff >= EXT2_KNOB
            else:
                d_core = d0
                d_ext1 = 0
                d_ext2 = 0
                blk_bytes = ((d0 * 25) // 8) if pmode == 0 else 60
                blk_ext1 = 0
                blk_ext2 = 0
                use_ext1 = False
                use_ext2 = False

            def score_single_modes(raw_c: np.ndarray) -> np.ndarray:
                m_cnt = len(raw_c)
                if qmode == 0:
                    io.dist(m_cnt, 24)
                    return _score_sq3(raw_c, t1)
                if qmode == 1:
                    io.dist(m_cnt, 32)
                    return _score_sq4(raw_c, t1)
                if qmode == 2:
                    io.dist(m_cnt, 26)
                    return _score_lm3b(raw_c, t1, q_const, one_plus_mu2)
                if qmode == 5:
                    io.dist(m_cnt, 20)
                    return _score_rq2(raw_c, q_rot_bc, sum_qrot_bc, n_q, q_const)
                io.dist(m_cnt, 28)
                return _score_rq3(raw_c, q_rot_bc, sum_qrot_bc, n_q, q_const)

            # 2. Entry routing -> initial seed node(s)
            visited = set()
            cand_heap = []   # min-heap of (dist, node_id) where dist = 1.0 - sim
            res_heap = []    # min-heap of (-dist, node_id) -> res_heap[0] is worst kept
            rr_heap = []     # min-heap of (-dist, node_id) for top-R 3-bit refined pool (qmode==3)
            top10_heap = []  # bounded size-top_k min-heap tracking top-k of rr_heap (qmode==3) or res_heap

            if emode == 0:
                ent_raw = np.frombuffer(io.read_all_bytes(self._f("entry.bin")),
                                        dtype=np.uint8).reshape(n_ent, 4 + code_bytes)
                ent_ids = np.ascontiguousarray(ent_raw[:, :4]).view("<u4").ravel()
                if qmode == 3:
                    ent_s1, msb_d, fa_d, _ = _score_1bit(ent_raw[:, 4:], q_rot_bc, sum_qrot_bc, n_q, q_const, lut1b)
                    io.dist(n_ent, 12)
                    ks = min(n_ent, k_seed)
                    top_ix = np.argpartition(-ent_s1, ks - 1)[:ks] if ks < n_ent else np.arange(n_ent)
                    seed_ids = np.sort(ent_ids[top_ix].astype(np.int64))
                    # Refine seeded entries to 3-bit so beam scores are uniform
                    ex_raw = io.gather(c_ex_path, seed_ids, 18)
                    # Map sorted seed_ids back to top_ix order
                    ord_s = np.argsort(ent_ids[top_ix])
                    seed_s3 = _score_ex2b(ex_raw, msb_d[top_ix[ord_s]], fa_d[top_ix[ord_s]],
                                          q_rot_bc, sum_qrot_bc, n_q, q_const, lut2b)
                    io.dist(len(seed_ids), 18)
                    for nid, sc in zip(seed_ids.tolist(), seed_s3.tolist()):
                        visited.add(nid)
                        d_v = 1.0 - min(1.0, max(-1.0, sc))
                        item = (-d_v, nid)
                        heapq.heappush(cand_heap, (d_v, nid))
                        heapq.heappush(res_heap, item)
                        if len(rr_heap) < rr_cap:
                            heapq.heappush(rr_heap, item)
                        elif d_v < -rr_heap[0][0]:
                            heapq.heapreplace(rr_heap, item)
                        if len(top10_heap) < top_k:
                            heapq.heappush(top10_heap, item)
                        elif item > top10_heap[0]:
                            heapq.heapreplace(top10_heap, item)
                else:
                    ent_sc = score_single_modes(ent_raw[:, 4:])
                    ks = min(n_ent, k_seed)
                    top_ix = np.argpartition(-ent_sc, ks - 1)[:ks] if ks < n_ent else np.arange(n_ent)
                    for ix in top_ix.tolist():
                        nid = int(ent_ids[ix])
                        visited.add(nid)
                        d_v = 1.0 - min(1.0, max(-1.0, float(ent_sc[ix])))
                        item = (-d_v, nid)
                        heapq.heappush(cand_heap, (d_v, nid))
                        heapq.heappush(res_heap, item)
                        if len(top10_heap) < top_k:
                            heapq.heappush(top10_heap, item)
                        elif item > top10_heap[0]:
                            heapq.heapreplace(top10_heap, item)
            else:
                # L1 sparse navigation walk (184 B/record: 4B l0_id | 12B self_c1 | 24B nbrs | 144B nbr_c1)
                l1_path = self._f("L1_nav.bin")
                cur_l1 = int(k_seed)
                seen_l1 = {cur_l1}
                cur_rec = np.frombuffer(io.read_bytes(l1_path, cur_l1 * 184, 184), dtype=np.uint8)
                cur_l0 = int(cur_rec[:4].view("<u4")[0])
                s0_l1, _, _, _ = _score_1bit(cur_rec[4:16].reshape(1, 12), q_rot_bc, sum_qrot_bc, n_q, q_const, lut1b)
                io.dist(1, 12)
                cur_sim = float(s0_l1[0])
                scored_l1 = [(cur_sim, cur_l1)]
                l1_l0_map = {cur_l1: cur_l0}
                for _ in range(16):
                    nbrs = np.ascontiguousarray(cur_rec[16:40]).view("<u2")
                    inl = cur_rec[40:184].reshape(L1_DEGREE, 12)
                    ix_u = [ix for ix, x in enumerate(nbrs.tolist()) if x != 0xFFFF and x not in seen_l1]
                    if not ix_u:
                        break
                    for ix in ix_u:
                        seen_l1.add(int(nbrs[ix]))
                    s1_l1, _, _, _ = _score_1bit(inl[ix_u], q_rot_bc, sum_qrot_bc, n_q, q_const, lut1b)
                    io.dist(len(ix_u), 12)
                    if L1_SEEDS > 1:
                        for j_pos, sc_l1 in zip(ix_u, s1_l1.tolist()):
                            scored_l1.append((float(sc_l1), int(nbrs[j_pos])))
                    jb = int(np.argmax(s1_l1))
                    if float(s1_l1[jb]) > cur_sim:
                        cur_sim = float(s1_l1[jb])
                        cur_l1 = int(nbrs[ix_u[jb]])
                        cur_rec = np.frombuffer(io.read_bytes(l1_path, cur_l1 * 184, 184), dtype=np.uint8)
                        cur_l0 = int(cur_rec[:4].view("<u4")[0])
                        l1_l0_map[cur_l1] = cur_l0
                    else:
                        break

                if L1_SEEDS <= 1:
                    seed_list = [cur_l0]
                else:
                    top_l1 = sorted(scored_l1, key=lambda x: x[0], reverse=True)[:L1_SEEDS]
                    seed_list = []
                    seen_l0 = set()
                    for _, lid in top_l1:
                        l0_val = l1_l0_map.get(lid)
                        if l0_val is None:
                            rec_b = np.frombuffer(io.read_bytes(l1_path, lid * 184, 184), dtype=np.uint8)
                            l0_val = int(rec_b[:4].view("<u4")[0])
                            l1_l0_map[lid] = l0_val
                        if l0_val not in seen_l0:
                            seen_l0.add(l0_val)
                            seed_list.append(l0_val)

                seed_arr = np.sort(np.asarray(seed_list, dtype=np.int64))
                for sid in seed_arr.tolist():
                    visited.add(sid)
                c0 = io.gather(c_main_path, seed_arr, code_bytes)
                if qmode == 3:
                    _, msb0, fa0, _ = _score_1bit(c0, q_rot_bc, sum_qrot_bc, n_q, q_const, lut1b)
                    io.dist(len(seed_arr), 12)
                    ex0 = io.gather(c_ex_path, seed_arr, 18)
                    seed_scores = _score_ex2b(ex0, msb0, fa0, q_rot_bc, sum_qrot_bc, n_q, q_const, lut2b).tolist()
                    io.dist(len(seed_arr), 18)
                else:
                    seed_scores = score_single_modes(c0).tolist()
                for nid, sc_s in zip(seed_arr.tolist(), seed_scores):
                    d_ent = 1.0 - min(1.0, max(-1.0, float(sc_s)))
                    item = (-d_ent, nid)
                    heapq.heappush(cand_heap, (d_ent, nid))
                    heapq.heappush(res_heap, item)
                    if qmode == 3:
                        if len(rr_heap) < rr_cap:
                            heapq.heappush(rr_heap, item)
                        elif d_ent < -rr_heap[0][0]:
                            heapq.heapreplace(rr_heap, item)
                    if len(top10_heap) < top_k:
                        heapq.heappush(top10_heap, item)
                    elif item > top10_heap[0]:
                        heapq.heapreplace(top10_heap, item)

            # 3. Base-Layer Adaptive Beam Search
            expansions = 0
            no_change = 0
            prev_top10 = ()
            heappush = heapq.heappush
            heappop = heapq.heappop
            heapreplace = heapq.heapreplace
            visited_add = visited.add

            while cand_heap and expansions < max_exp:
                d_cur = cand_heap[0][0]
                if len(res_heap) >= ef_cap and d_cur > -res_heap[0][0]:
                    break

                if use_abs and expansions >= min_exp and len(top10_heap) >= top_k:
                    d_10 = max(-top10_heap[0][0], 0.008)
                    if d_cur > d_10 * (1.0 + gamma):
                        break

                exp_ids = []
                while cand_heap and len(exp_ids) < batch and (expansions + len(exp_ids)) < max_exp:
                    dc, u = heappop(cand_heap)
                    if len(res_heap) >= ef_cap and dc > -res_heap[0][0]:
                        break
                    exp_ids.append(u)
                if not exp_ids:
                    break
                expansions += len(exp_ids)

                ids_arr = np.sort(np.asarray(exp_ids, dtype=np.int64))
                if len(exp_ids) == 1:
                    u0 = int(exp_ids[0])
                    p = u0 // part
                    loc0 = u0 - p * part
                    raw_blk = np.frombuffer(
                        io.read_bytes(self._f(f"graph_{p}.bin"), loc0 * blk_bytes, blk_bytes),
                        dtype=np.uint8).reshape(1, blk_bytes)
                    nb = (_unpack25(raw_blk, d_core) if pmode != 1
                          else _unpack_twotier60(raw_blk, ids_arr)).ravel()
                    if use_ext1 or use_ext2:
                        ext_parts = [nb]
                        if use_ext1:
                            r_e1 = np.frombuffer(
                                io.read_bytes(self._f(f"graph_ext1_{p}.bin"), loc0 * blk_ext1, blk_ext1),
                                dtype=np.uint8).reshape(1, blk_ext1)
                            ext_parts.append(_unpack25(r_e1, d_ext1).ravel())
                        if use_ext2:
                            r_e2 = np.frombuffer(
                                io.read_bytes(self._f(f"graph_ext2_{p}.bin"), loc0 * blk_ext2, blk_ext2),
                                dtype=np.uint8).reshape(1, blk_ext2)
                            ext_parts.append(_unpack25(r_e2, d_ext2).ravel())
                        nb = np.concatenate(ext_parts)
                else:
                    nb_parts = []
                    for p in np.unique(ids_arr // part):
                        pi = int(p)
                        mask_p = (ids_arr // part) == p
                        sub_global = ids_arr[mask_p]
                        sub_local = sub_global - p * part
                        raw_blk = io.gather(self._f(f"graph_{pi}.bin"), sub_local, blk_bytes)
                        if pmode != 1:
                            nb_parts.append(_unpack25(raw_blk, d_core).ravel())
                        else:
                            nb_parts.append(_unpack_twotier60(raw_blk, sub_global).ravel())
                        if use_ext1:
                            r_e1 = io.gather(self._f(f"graph_ext1_{pi}.bin"), sub_local, blk_ext1)
                            nb_parts.append(_unpack25(r_e1, d_ext1).ravel())
                        if use_ext2:
                            r_e2 = io.gather(self._f(f"graph_ext2_{pi}.bin"), sub_local, blk_ext2)
                            nb_parts.append(_unpack25(r_e2, d_ext2).ravel())
                    nb = np.concatenate(nb_parts)
                nb = nb[nb >= 0]

                unvis = []
                unvis_append = unvis.append
                for v in nb.tolist():
                    if v not in visited:
                        visited_add(v)
                        unvis_append(v)

                if unvis:
                    unvis_arr = np.sort(np.asarray(unvis, dtype=np.int64))
                    c_raw = io.gather(c_main_path, unvis_arr, code_bytes)
                    if qmode == 3:
                        s1, msb_dots, f_add, f_res1 = _score_1bit(
                            c_raw, q_rot_bc, sum_qrot_bc, n_q, q_const, lut1b)
                        io.dist(len(unvis_arr), 12)
                        nx2 = np.maximum(one_plus_mu2 - 2.0 * f_add, 1e-6)
                        f_err = np.sqrt(np.maximum(64.0 * (f_res1 ** 2) - nx2, 0.0) / 63.0)
                        sim_ub = s1 + (eps_ub * n_q) * f_err
                        if len(rr_heap) < gate_k:
                            sim_thresh = -1e9
                        elif gate_k == rr_cap:
                            sim_thresh = 1.0 - (-rr_heap[0][0])
                        else:
                            sim_thresh = 1.0 - (-heapq.nlargest(gate_k, rr_heap)[-1][0])
                        surv_mask = sim_ub >= sim_thresh
                        surv_ix = np.flatnonzero(surv_mask)
                        if len(surv_ix) > 0:
                            surv_ids = unvis_arr[surv_ix]
                            ex_raw = io.gather(c_ex_path, surv_ids, 18)
                            s3 = _score_ex2b(ex_raw, msb_dots[surv_ix], f_add[surv_ix],
                                             q_rot_bc, sum_qrot_bc, n_q, q_const, lut2b)
                            io.dist(len(surv_ids), 18)
                            d3_list = (1.0 - np.clip(s3, -1.0, 1.0).astype(np.float64)).tolist()
                            for nid, d_v in zip(surv_ids.tolist(), d3_list):
                                item = (-d_v, nid)
                                if len(rr_heap) < rr_cap:
                                    heappush(rr_heap, item)
                                elif d_v < -rr_heap[0][0]:
                                    heapreplace(rr_heap, item)
                                if len(top10_heap) < top_k:
                                    heappush(top10_heap, item)
                                elif item > top10_heap[0]:
                                    heapreplace(top10_heap, item)
                                if len(res_heap) < ef_cap or d_v < -res_heap[0][0]:
                                    heappush(cand_heap, (d_v, nid))
                                    if len(res_heap) < ef_cap:
                                        heappush(res_heap, item)
                                    else:
                                        heapreplace(res_heap, item)
                        if len(res_heap) < ef_cap:
                            rej_ix = np.flatnonzero(~surv_mask)
                        else:
                            min_sim = 1.0 + res_heap[0][0] - 1e-6
                            rej_ix = np.flatnonzero((~surv_mask) & (s1 > min_sim))
                        if len(rej_ix) > 0:
                            rej_ids = unvis_arr[rej_ix]
                            d1_list = (1.0 - np.clip(s1[rej_ix], -1.0, 1.0).astype(np.float64)).tolist()
                            for nid, d_v1 in zip(rej_ids.tolist(), d1_list):
                                if len(res_heap) < ef_cap or d_v1 < -res_heap[0][0]:
                                    heappush(cand_heap, (d_v1, nid))
                    else:
                        sc_arr = score_single_modes(c_raw)
                        d_list = (1.0 - np.clip(sc_arr, -1.0, 1.0).astype(np.float64)).tolist()
                        for nid, d_v in zip(unvis_arr.tolist(), d_list):
                            item = (-d_v, nid)
                            if len(top10_heap) < top_k:
                                heappush(top10_heap, item)
                            elif item > top10_heap[0]:
                                heapreplace(top10_heap, item)
                            if len(res_heap) < ef_cap or d_v < -res_heap[0][0]:
                                heappush(cand_heap, (d_v, nid))
                                if len(res_heap) < ef_cap:
                                    heappush(res_heap, item)
                                else:
                                    heapreplace(res_heap, item)

                if use_pip and expansions >= min_exp and len(top10_heap) >= top_k:
                    cur_top10 = tuple(x[1] for x in heapq.nlargest(top_k, top10_heap))
                    if cur_top10 == prev_top10:
                        no_change += len(exp_ids)
                        if no_change >= patience:
                            break
                    else:
                        no_change = 0
                        prev_top10 = cur_top10

            # 4. Exact Float32 Reranking + Deferred perm.bin + Lowest-ID Tiebreak
            n_rr = min(r_rerank, len(res_heap))
            if qmode == 3:
                chosen_ids = []
                seen_rr = set()
                for _, nid in heapq.nlargest(n_rr, rr_heap):
                    if nid not in seen_rr:
                        seen_rr.add(nid)
                        chosen_ids.append(nid)
                if len(chosen_ids) < n_rr:
                    for _, nid in heapq.nlargest(n_rr + len(seen_rr), res_heap):
                        if nid not in seen_rr:
                            seen_rr.add(nid)
                            chosen_ids.append(nid)
                            if len(chosen_ids) >= n_rr:
                                break
                top_int = np.sort(np.asarray(chosen_ids, dtype=np.int64))
            else:
                top_int = np.sort(np.asarray([x[1] for x in heapq.nlargest(n_rr, res_heap)],
                                             dtype=np.int64))
            orig_ids = io.gather(self._f("perm.bin"), top_int, 4).view("<u4").ravel().astype(np.int64)
            orig_sorted = np.sort(orig_ids)
            rows = io.gather(self.db_path, orig_sorted, ROW_BYTES).view(np.float32)
            scores = _exact_scores(rows, q64)
            io.dist(len(scores), ROW_BYTES)
            order = np.lexsort((orig_sorted, -scores))[:top_k]
            return [int(i) for i in orig_sorted[order]], int(io.bytes_read), int(io.dist_bytes)

    def retrieve(self, queries: Annotated[np.ndarray, (int, DIMENSION)],
                 skip: int, top_k: int = 10) -> Tuple[List[List[int]], int, int]:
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
    for ef in (90, 130, 210, 440, 1100, 1300, 1650):
        t0 = time.time()
        res, b, d = db.retrieve(Q, ef, 10)
        print(f"ef={ef:<5d} recall={recall_at_k(res, truth):.3f}  "
              f"cost/query={total_cost(b, d) / len(Q):,.0f}  "
              f"({1000 * (time.time() - t0) / len(Q):.1f} ms/query)")
    del db
    gc.collect()
    shutil.rmtree(tmp_dir, ignore_errors=True)
