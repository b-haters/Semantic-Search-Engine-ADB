"""Standalone 20M evaluator for the Two-Tier 40+8 Trajectory Vamana + Split-RaBitQ engine.

Uses only Python stdlib + NumPy/SciPy via techniques/vamana_lm/vec_db.py.
"""
import argparse
import math
import os
import sys
import time
import tracemalloc
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from techniques.vamana_lm import vec_db

TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]


def score_curve(points):
    vals = []
    tc = {}
    for t in TARGETS:
        valid = [(c, k) for k, r, c in points if r >= t]
        if valid:
            mc, mk = min(valid)
            vals.append(10.0 * math.log10(mc))
            tc[t] = (mk, mc)
        else:
            vals.append(10.0 * math.log10(7.12e9))
            tc[t] = (-1, 7.12e9)
    return sum(vals) / len(vals), tc


def main():
    ap = argparse.ArgumentParser(description="Evaluate 20M Vamana t40_8 index")
    ap.add_argument("--db", default="OpenSubtitles_en_20M_emb_64.dat")
    ap.add_argument("--index", default="OpenSubtitles_en_20M_emb_64_vamana_index")
    ap.add_argument("--queries", default="test_1234_500_emb_64.dat")
    ap.add_argument("--truth", default="truth_20M_test_1234_500.npy")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--knobs", default="90,130,210,440,1100,1300,1650")
    args = ap.parse_args()

    knobs = [int(x.strip()) for x in args.knobs.split(",") if x.strip()]
    Q = np.fromfile(args.queries, dtype=np.float32).reshape(-1, 64)[:args.n]
    T = np.load(args.truth)[:args.n, :10]

    db = vec_db.VecDB(database_file_path=args.db, index_file_path=args.index, new_db=False)
    print(f"Loaded {args.index} | DB={args.db} | queries={len(Q)} | knobs={knobs}", flush=True)
    print(
        "  knob |  recall |    cost/q |   bytes/q |    dist/q | mean_ms |  p99_ms |  max_ms",
        flush=True,
    )
    print("-" * 86, flush=True)

    pts = []
    for k in knobs:
        recs, costs, brs, dbs, dts = [], [], [], [], []
        for i in range(len(Q)):
            t0 = time.perf_counter()
            ids, br, db_b = db.retrieve_one(Q[i], k, 10)
            dts.append((time.perf_counter() - t0) * 1000.0)
            brs.append(br)
            dbs.append(db_b)
            costs.append(br + (100.0 / 256.0) * db_b)
            recs.append(len(set(T[i].tolist()).intersection(ids)) / 10.0)
        mr = float(np.mean(recs))
        mc = float(np.mean(costs))
        mbr = float(np.mean(brs))
        mdb = float(np.mean(dbs))
        mdt = float(np.mean(dts))
        p99 = float(np.percentile(dts, 99))
        mx = float(np.max(dts))
        pts.append((k, mr, mc))
        print(
            f"{k:6d} | {mr:7.4f} | {mc:9,.1f} | {mbr:9,.1f} | {mdb:9,.1f} | "
            f"{mdt:7.1f} | {p99:7.1f} | {mx:7.1f}",
            flush=True,
        )

    sc, tc = score_curve(pts)
    print("-" * 86, flush=True)
    print(f"7-Target Competition Score: {sc:.4f} (max recall={max(r for _, r, _ in pts):.4f})", flush=True)
    for t in TARGETS:
        mk, mc = tc[t]
        c_str = f"{mc:,.1f}" if mc < 1e9 else "FAIL"
        print(f"  target {t:.2f} -> knob={mk:>5d} | cost={c_str}", flush=True)

    top_k = max(knobs)
    tracemalloc.start()
    db.retrieve_one(Q[0], top_k, 10)
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"Peak tracemalloc Python heap at knob={top_k}: {peak_b / (1024 ** 2):.2f} MB", flush=True)


if __name__ == "__main__":
    main()
