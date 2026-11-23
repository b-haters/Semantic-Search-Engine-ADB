"""Splits the real query cost of the submitted index into its parts.

For each ef value it runs every test query through the root vec_db.py and records,
per stage of retrieve_one, how many reads / comparisons happened and how many bytes
they counted. The stages add up exactly to the counters retrieve_one returns, so the
mean over the 500 queries equals the cost in techniques/reference/results/*_final_d32.json.

Output: explain_animation/retrieve/cost_data.js  (window.COST_DATA = {...}; opened by cost.html)

usage: python tools/cost_breakdown.py [--sets 1234,777] [--knobs 480,...] [--limit N]
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "OpenSubtitles_en_20M_emb_64.dat")
C = 100
STAGES = ["meta", "codebook", "top", "highway", "layer0", "codes", "rerank"]


def load_vec_db():
    spec = importlib.util.spec_from_file_location("vec_db_ref", os.path.join(ROOT, "vec_db.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_reported(sets):
    """{set: {ef: cost}} from the final evaluation files, to show they match."""
    out = {}
    for qset in sets:
        p = os.path.join(ROOT, "techniques", "reference", "results",
                         f"OpenSubtitles_en_20M_{qset}_final_d32.json")
        if os.path.exists(p):
            with open(p) as f:
                out[qset] = {pt["knob"]: pt["cost"] for pt in json.load(f)["points"]}
    return out


def stage_of(path):
    name = os.path.basename(path)
    if name == "meta.bin":
        return "meta"
    if name == "codebook.bin":
        return "codebook"
    if name == "top.bin":
        return "top"
    if name.startswith("layer0_"):      # layer0_0.bin, layer0_1.bin, ...
        return "layer0"
    if name == "codes.bin":
        return "codes"
    if name.startswith("layer"):
        return "highway"
    return "rerank"                      # the database file


def make_recorder(base):
    class Recorded(base):
        """Same reads and counters as _QueryIO; also files every count under a stage.
        A comparison is filed under the stage of the read just before it (the code
        always compares what it has just read)."""
        log = None                       # set per query

        def __init__(self, workers):
            super().__init__(workers)
            self._stage = None

        def _add(self, stage, key, v):
            s = Recorded.log.setdefault(stage, {})
            s[key] = s.get(key, 0) + v

        def read(self, path, offset_bytes, count, dtype):
            before = self.bytes_read
            out = super().read(path, offset_bytes, count, dtype)
            self._stage = stage_of(path)
            self._add(self._stage, "reads", 1)
            self._add(self._stage, "bytes_read", self.bytes_read - before)
            return out

        def gather(self, path, index, item_bytes):
            before = self.bytes_read
            out = super().gather(path, index, item_bytes)
            self._stage = stage_of(path)
            self._add(self._stage, "reads", len(index))
            self._add(self._stage, "bytes_read", self.bytes_read - before)
            return out

        def dist(self, n, bytes_each):
            before = self.dist_bytes
            super().dist(n, bytes_each)
            self._add(self._stage, "compares", int(n))
            self._add(self._stage, "dist_bytes", self.dist_bytes - before)
            self._add(self._stage, "bytes_each", 0)          # key present
            Recorded.log[self._stage]["bytes_each"] = int(bytes_each)

    return Recorded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="1234,777")
    ap.add_argument("--knobs", default="480,640,960,1920,3584,8192,16384")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "explain_animation", "retrieve", "cost_data.js"))
    a = ap.parse_args()

    mod = load_vec_db()
    Rec = make_recorder(mod._QueryIO)
    mod._QueryIO = Rec
    db = mod.VecDB(database_file_path=DB, new_db=False)
    index = db.index_path
    files = {f: os.path.getsize(os.path.join(index, f)) for f in sorted(os.listdir(index))}
    meta = [int(v) for v in np.fromfile(os.path.join(index, "meta.bin"), dtype=np.int32)]

    out = {"db_rows": os.path.getsize(DB) // 256, "index_files": files, "meta": meta,
           "constants": {"C": C, "row_bytes": 256, "batch_div": mod.BATCH_DIV,
                         "batch_max": mod.BATCH_MAX, "r_frac": mod.R_FRAC,
                         "r_min": mod.R_MIN, "r_max": mod.R_MAX},
           "sets": {}}
    knobs = [int(k) for k in a.knobs.split(",")]
    reported = load_reported(a.sets.split(","))
    for qset in a.sets.split(","):
        Q = np.fromfile(os.path.join(ROOT, f"test_{qset}_500_emb_64.dat"), dtype=np.float32).reshape(-1, 64)
        truth = np.load(os.path.join(ROOT, f"truth_test_{qset}_500.npy"))
        if a.limit:
            Q, truth = Q[:a.limit], truth[:a.limit]
        rows = []
        for ef in knobs:
            t0 = time.time()
            tot = {s: {} for s in STAGES}
            br_sum = db_sum = 0
            hits = []
            logs = []
            per_query_cost = []
            for i in range(len(Q)):
                Rec.log = {}
                res, br, dbytes = db.retrieve_one(Q[i], ef)
                # the stages must add up to the returned counters, exactly
                assert sum(v.get("bytes_read", 0) for v in Rec.log.values()) == br
                assert sum(v.get("dist_bytes", 0) for v in Rec.log.values()) == dbytes
                br_sum += br
                db_sum += dbytes
                per_query_cost.append(br + C * dbytes / 256)
                hits.append(len(set(res) & set(truth[i].tolist())) / truth.shape[1])
                for s, v in Rec.log.items():
                    for k, x in v.items():
                        if k == "bytes_each":
                            tot[s][k] = x
                        else:
                            tot[s][k] = tot[s].get(k, 0) + x
                logs.append({"query": i, "result": res, "truth": truth[i].tolist(),
                             "recall": hits[-1], "bytes_read": br, "dist_bytes": dbytes,
                             "cost": br + C * dbytes / 256,
                             "stages": {s: dict(Rec.log.get(s, {})) for s in STAGES}})
            n = len(Q)
            # worked example: the query whose cost is closest to the mean (a typical one)
            mean_cost = br_sum / n + C * (db_sum / n) / 256
            example = min(logs, key=lambda e: abs(e["cost"] - mean_cost))
            mean = {s: {k: (x if k == "bytes_each" else x / n) for k, x in tot[s].items()} for s in STAGES}
            row = {"ef": ef, "n_queries": n, "recall": float(np.mean(hits)),
                   "bytes_read": br_sum / n, "dist_bytes": db_sum / n,
                   "cost": br_sum / n + C * (db_sum / n) / 256,
                   "cost_min": float(np.min(per_query_cost)), "cost_max": float(np.max(per_query_cost)),
                   "batch": min(mod.BATCH_MAX, max(1, ef // mod.BATCH_DIV)),
                   "R": min(mod.R_MAX, max(mod.R_MIN, int(mod.R_FRAC * ef))),
                   "mean": mean, "example": example}
            if ef in reported.get(qset, {}):
                row["reported"] = reported[qset][ef]
            rows.append(row)
            print(f"set {qset} ef={ef:>5}: recall={row['recall']:.4f} cost={row['cost']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        out["sets"][qset] = rows
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("// generated by tools/cost_breakdown.py from real queries on the 20M index\n")
            f.write("window.COST_DATA = " + json.dumps(out, indent=1) + ";\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
