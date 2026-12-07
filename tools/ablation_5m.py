"""Pure-NumPy/SciPy 5M ablation bake-off on the shared Vamana graph.

Clones graph/permutation from `subset_5M_vamana_base_index` into alternative
quantizer/entry variants without rebuilding the graph, screens all finalists on
200 queries of `test_1234`, tunes `EPS_UB` on the winner, and verifies the
winner across all 500 queries of BOTH `test_1234` and `test_777`.
"""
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
KNOBS = [25, 45, 75, 120, 180, 260, 380, 520, 720, 960]

DB_PATH = os.path.join(ROOT, "subset_5M_emb_64.dat")
BASE_IDX = os.path.join(ROOT, "subset_5M_vamana_base_index")
Q1234_PATH = os.path.join(ROOT, "test_1234_500_emb_64.dat")
T1234_PATH = os.path.join(ROOT, "truth_5M_test_1234_500.npy")
Q777_PATH = os.path.join(ROOT, "test_777_500_emb_64.dat")
T777_PATH = os.path.join(ROOT, "truth_5M_test_777_500.npy")


def dir_size_mb(path: str) -> float:
    total = 0
    for fn in os.listdir(path):
        fp = os.path.join(path, fn)
        if os.path.isfile(fp):
            total += os.path.getsize(fp)
    return total / (1024.0 * 1024.0)


def score_curve(points):
    vals = []
    tc = {}
    for t in TARGETS:
        valid = [c for _, r, c in points if r >= t]
        if valid:
            mc = min(valid)
            vals.append(10.0 * math.log10(mc))
            tc[t] = mc
        else:
            vals.append(10.0 * math.log10(7.12e9))
            tc[t] = 7.12e9
    return sum(vals) / len(vals), tc


def eval_index(label, idx_dir, Q, truth, n_q, eps_ub=1.20, measure_mem=False):
    vec_db.STOP_MODE = "none"
    vec_db.EPS_UB = eps_ub

    counts: dict[str, int] = {"s1": 0, "s2": 0}
    orig_s1 = vec_db._score_1bit
    orig_s2 = vec_db._score_ex2b

    def w_s1(raw12, *a, **kw):
        counts["s1"] += len(raw12)
        return orig_s1(raw12, *a, **kw)

    def w_s2(raw18, *a, **kw):
        counts["s2"] += len(raw18)
        return orig_s2(raw18, *a, **kw)

    vec_db._score_1bit = w_s1
    vec_db._score_ex2b = w_s2

    try:
        db = vec_db.VecDB(database_file_path=DB_PATH, index_file_path=idx_dir, new_db=False)
        pts = []
        peak_mb = 0.0
        mean_ms_max_k = 0.0
        worst_ms = 0.0
        pass_at_380 = 0.0
        q_sub = Q[:n_q]
        t_sub = truth[:n_q, :10]

        for k in KNOBS:
            counts["s1"] = 0
            counts["s2"] = 0
            recs = []
            costs = []
            q_lat = []
            for i in range(n_q):
                if measure_mem and k == KNOBS[-1] and i < 5:
                    tracemalloc.start()
                t0 = time.perf_counter()
                ids, br, db_b = db.retrieve_one(q_sub[i], k, 10)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if measure_mem and k == KNOBS[-1] and i < 5:
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    peak_mb = max(peak_mb, pk / (1024.0 * 1024.0))
                q_lat.append(dt_ms)
                worst_ms = max(worst_ms, dt_ms)
                costs.append(br + (100.0 / 256.0) * db_b)
                recs.append(len(set(t_sub[i].tolist()).intersection(ids)) / 10.0)
            mr = float(np.mean(recs))
            mc = float(np.mean(costs))
            mean_ms = float(np.mean(q_lat))
            mean_ms_max_k = max(mean_ms_max_k, mean_ms)
            s1_cnt = int(counts["s1"])
            pass_pct = (100.0 * counts["s2"] / s1_cnt) if s1_cnt > 0 else 0.0
            if k == 380:
                pass_at_380 = pass_pct
            pts.append((k, mr, mc))
            print(f"  [{label}] k={k:3d}: rec={mr:.4f} cost={mc:10,.1f} pass={pass_pct:4.1f}% mean={mean_ms:5.1f}ms max={max(q_lat):6.1f}ms", flush=True)

        sc, tc = score_curve(pts)
        max_rec = max(r for _, r, _ in pts)
        return {
            "label": label,
            "idx_dir": idx_dir,
            "eps_ub": eps_ub,
            "score": sc,
            "tc": tc,
            "max_rec": max_rec,
            "pass_380": pass_at_380,
            "mean_ms": mean_ms_max_k,
            "worst_ms": worst_ms,
            "peak_mb": peak_mb,
            "size_mb": dir_size_mb(idx_dir),
        }
    finally:
        vec_db._score_1bit = orig_s1
        vec_db._score_ex2b = orig_s2


def fmt_cost(v):
    return f"{v:,.0f}" if v < 1e9 else "FAIL"


def print_row(r):
    tc = r["tc"]
    print(
        f"{r['label']:<18s} | {r['score']:6.2f} | {fmt_cost(tc[0.75]):>7s} | {fmt_cost(tc[0.85]):>7s} | "
        f"{fmt_cost(tc[0.95]):>8s} | {fmt_cost(tc[0.98]):>8s} | {fmt_cost(tc[0.99]):>10s} | "
        f"{r['max_rec']:6.4f} | {r['pass_380']:5.1f}% | {r['mean_ms']:6.1f} | {r['worst_ms']:6.1f} | {r['size_mb']:6.1f}MB",
        flush=True,
    )


def main():
    Q1234 = np.fromfile(Q1234_PATH, dtype=np.float32).reshape(-1, 64)
    T1234 = np.load(T1234_PATH)
    Q777 = np.fromfile(Q777_PATH, dtype=np.float32).reshape(-1, 64)
    T777 = np.load(T777_PATH)

    # 1. Re-encode variants onto the shared 5M graph
    t64_dir = os.path.join(ROOT, "subset_5M_idx_split13_t64")
    rq3_dir = os.path.join(ROOT, "subset_5M_idx_rq3_l1")
    for dst, qmode, emode in [
        (t64_dir, "split13", "table64"),
        (rq3_dir, "rq3", "l1nav"),
    ]:
        if not os.path.exists(os.path.join(dst, "meta.bin")):
            print(f"Cloning & encoding {os.path.basename(dst)} ({qmode}, {emode})...", flush=True)
            t0 = time.perf_counter()
            vec_db.clone_graph_and_reencode(DB_PATH, BASE_IDX, dst, qmode, emode, "pack25")
            print(f"  done in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Screen all 3 variants on 200 queries of test_1234
    print("\n=== 5M Screening (200 queries, test_1234) ===", flush=True)
    variants = [
        ("split13_l1", BASE_IDX),
        ("split13_t64", t64_dir),
        ("rq3_l1", rq3_dir),
    ]
    screen_res = []
    for name, idir in variants:
        r = eval_index(name, idir, Q1234, T1234, 200, eps_ub=1.20)
        screen_res.append(r)

    print("\nVariant            |  Score |  C@0.75 |  C@0.85 |   C@0.95 |   C@0.98 |     C@0.99 | MaxRec | p@380 | meanms |  maxms | Size", flush=True)
    print("-" * 126, flush=True)
    for r in screen_res:
        print_row(r)

    valid = [r for r in screen_res if r["max_rec"] >= 0.990]
    if not valid:
        print("\nREPLAN: No variant reached MaxRec >= 0.990 on 200 queries.", flush=True)
        sys.exit(2)
    winner = min(valid, key=lambda x: x["score"])
    best_eps = 1.20

    # 3. Sweep EPS_UB on winner if split13
    if winner["label"].startswith("split13"):
        print(f"\n=== Sweeping EPS_UB on {winner['label']} (200 queries, test_1234) ===", flush=True)
        eps_res = [winner]
        for eps in (1.05, 1.35):
            r = eval_index(f"{winner['label']}_e{eps:.2f}", winner["idx_dir"], Q1234, T1234, 200, eps_ub=eps)
            eps_res.append(r)
        valid_eps = [r for r in eps_res if r["max_rec"] >= 0.990]
        best_r = min(valid_eps, key=lambda x: x["score"])
        best_eps = best_r["eps_ub"]
        print(f"Selected winner={winner['label']} EPS_UB={best_eps:.2f}", flush=True)

    # 4. Full 500-query verification on BOTH test_1234 and test_777
    print(f"\n=== Full 500-Query Verification ({winner['label']}, EPS_UB={best_eps:.2f}) ===", flush=True)
    r1234 = eval_index(f"{winner['label']}_1234", winner["idx_dir"], Q1234, T1234, 500, eps_ub=best_eps, measure_mem=True)
    r777 = eval_index(f"{winner['label']}_777", winner["idx_dir"], Q777, T777, 500, eps_ub=best_eps, measure_mem=True)
    print("\nSet                |  Score |  C@0.75 |  C@0.85 |   C@0.95 |   C@0.98 |     C@0.99 | MaxRec | p@380 | meanms |  maxms | Size", flush=True)
    print("-" * 126, flush=True)
    print_row(r1234)
    print_row(r777)
    print(f"Peak tracemalloc MB: {max(r1234['peak_mb'], r777['peak_mb']):.2f} MB | Winner dir: {winner['idx_dir']}", flush=True)


if __name__ == "__main__":
    main()
