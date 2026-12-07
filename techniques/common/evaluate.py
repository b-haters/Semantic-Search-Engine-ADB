"""Evaluation harness: the same measurement for every technique.

For each knob value it runs every test query through the technique's
VecDB.retrieve() (the unchanged, provided method) one query at a time and records:
  recall@10, cost per query, bytes_read, dist_bytes, mean / max time per query,
  peak traced memory per query (tracemalloc, on --mem-queries queries),
and a no-cache audit (instance attributes and module globals unchanged, only
simple values on self). It also reports the best achievable 7-target score
(cheapest point per target over all knob values tried).

Usage (from the project root):
  python -m techniques.common.evaluate --tech ivf_pq --db subset_5M_emb_64.dat \
      --truth-prefix 5M_ --knobs 4,8,16,32 [--build] [--param K1=64] [--tag v1]
  --tech reference   uses the root vec_db.py (brute force)
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
import tracemalloc

import numpy as np
try:
    import psutil
except ImportError:
    psutil = None

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
PENALTY = 7.12e9
C = 100
SIMPLE = (str, int, float, bool, type(None))


def cost_of(bytes_read, dist_bytes):
    return bytes_read + C * dist_bytes / 256


def score(points):
    """points: list of dicts with recall, cost. Returns (score, per-target list)."""
    per = []
    for t in TARGETS:
        ok = [p for p in points if p["recall"] >= t]
        best = min(ok, key=lambda p: p["cost"]) if ok else None
        c = best["cost"] if best else PENALTY
        per.append({"target": t, "knob": best["knob"] if best else None,
                    "cost": c, "v": 10 * math.log10(c)})
    return float(np.mean([p["v"] for p in per])), per


def load_module(tech):
    path = (os.path.join(ROOT, "vec_db.py") if tech == "reference"
            else os.path.join(ROOT, "techniques", tech, "vec_db.py"))
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    spec = importlib.util.spec_from_file_location(f"tech_{tech}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_value(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return v


def dir_size(path):
    if not path or not os.path.exists(path):
        return 0
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def snapshot_self(db):
    return {k: (type(v).__name__, repr(v)) for k, v in vars(db).items()}


def snapshot_module(mod):
    return {k: id(v) for k, v in vars(mod).items() if not k.startswith("__")}


def audit_problems(db, mod, self_before, mod_before):
    problems = []
    for k, v in vars(db).items():
        if not isinstance(v, SIMPLE):
            problems.append(f"self.{k} is a {type(v).__name__} (only simple values allowed)")
    if snapshot_self(db) != self_before:
        problems.append("self attributes changed during retrieval")
    if snapshot_module(mod) != mod_before:
        problems.append("module globals changed during retrieval")
    return problems


def run_knob(db, mod, Q, truth, knob, mem_queries):
    self_before, mod_before = snapshot_self(db), snapshot_module(mod)
    times, hits, br_total, db_total = [], [], 0, 0
    for i in range(len(Q)):
        t0 = time.perf_counter()
        res, br, dbytes = db.retrieve(Q[i:i + 1], knob)
        times.append(time.perf_counter() - t0)
        br_total += br
        db_total += dbytes
        hits.append(len(set(res[0]) & set(truth[i].tolist())) / truth.shape[1])
    peak = 0
    tracemalloc.start()
    for i in range(min(mem_queries, len(Q))):
        tracemalloc.reset_peak()
        db.retrieve(Q[i:i + 1], knob)
        peak = max(peak, tracemalloc.get_traced_memory()[1])
    tracemalloc.stop()
    problems = audit_problems(db, mod, self_before, mod_before)
    n = len(Q)
    return {
        "knob": knob,
        "recall": float(np.mean(hits)),
        "cost": cost_of(br_total / n, db_total / n),
        "bytes_read": br_total / n,
        "dist_bytes": db_total / n,
        "mean_ms": 1000 * float(np.mean(times)),
        "max_ms": 1000 * float(np.max(times)),
        "peak_mem_kb": peak / 1024,
        "audit": problems,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tech", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--truth-prefix", default="")
    ap.add_argument("--sets", default="1234,777")
    ap.add_argument("--knobs", required=True)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--index-path", default=None)
    ap.add_argument("--param", action="append", default=[],
                    help="KEY=VALUE, overrides a module-level constant before building")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N queries")
    ap.add_argument("--mem-queries", type=int, default=50)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    mod = load_module(a.tech)
    params = {}
    for p in a.param:
        k, v = p.split("=", 1)
        params[k] = parse_value(v)
        setattr(mod, k, params[k])

    db_tag = os.path.basename(a.db).replace("_emb_64.dat", "")
    out_dir = os.path.join(ROOT, "techniques", a.tech if a.tech != "reference" else "reference",
                           "results")
    os.makedirs(out_dir, exist_ok=True)
    suffix = f"_{a.tag}" if a.tag else ""

    build = None
    if a.build:
        rss0 = psutil.Process().memory_info().rss if psutil else 0
        tracemalloc.start()
        t0 = time.time()
        db = mod.VecDB(database_file_path=a.db, index_file_path=a.index_path, new_db=True)
        build_s = time.time() - t0
        traced_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        build = {"build_s": build_s, "build_peak_traced_mb": traced_peak / 2**20,
                 "rss_before_mb": rss0 / 2**20}
        print(f"[build] {build_s:.0f}s, peak traced memory {traced_peak / 2**20:.0f} MB")
    else:
        db = mod.VecDB(database_file_path=a.db, index_file_path=a.index_path, new_db=False)

    index_path = getattr(db, "index_path", None)
    info = {"tech": a.tech, "db": a.db, "n_rows": os.path.getsize(a.db) // 256,
            "params": params, "index_path": index_path,
            "index_size_mb": dir_size(index_path) / 2**20, "build": build}
    if build:
        with open(os.path.join(out_dir, f"{db_tag}_build{suffix}.json"), "w") as f:
            json.dump(info, f, indent=1)

    knobs = [parse_value(k) for k in a.knobs.split(",")]
    for qset in a.sets.split(","):
        qfile = os.path.join(ROOT, f"test_{qset}_500_emb_64.dat")
        Q = np.fromfile(qfile, dtype=np.float32).reshape(-1, 64)
        truth = np.load(os.path.join(ROOT, f"truth_{a.truth_prefix}test_{qset}_500.npy"))
        if a.limit:
            Q, truth = Q[:a.limit], truth[:a.limit]
        points = []
        print(f"== {a.tech} on {db_tag}, queries {qset} ({len(Q)}) ==")
        for k in knobs:
            p = run_knob(db, mod, Q, truth, k, a.mem_queries)
            points.append(p)
            flag = "  AUDIT: " + "; ".join(p["audit"]) if p["audit"] else ""
            print(f"knob={k!s:>6} recall={p['recall']:.4f} cost={p['cost']:.3e} "
                  f"(10log={10 * math.log10(p['cost']):.2f}) read={p['bytes_read']:.3e} "
                  f"dist={p['dist_bytes']:.3e} mean={p['mean_ms']:.0f}ms max={p['max_ms']:.0f}ms "
                  f"mem={p['peak_mem_kb'] / 1024:.1f}MB{flag}", flush=True)
        s, per = score(points)
        print(f"best 7-target score = {s:.3f}  " +
              "  ".join(f"{t['target']}:{t['v']:.1f}" for t in per))
        # whole-process peak memory (Windows: peak working set) -- includes the Python
        # interpreter and NumPy; without --build it is the retrieval peak
        mi = psutil.Process().memory_info()
        peak_rss = getattr(mi, "peak_wset", mi.rss) / 2**20
        print(f"process peak memory so far = {peak_rss:.0f} MB")
        res = dict(info, queries=qset, n_queries=len(Q), points=points, score=s, per_target=per,
                   process_peak_rss_mb=peak_rss)
        with open(os.path.join(out_dir, f"{db_tag}_{qset}{suffix}.json"), "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
