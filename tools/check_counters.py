"""Independent check of the counters returned by the root vec_db.py.

The submitted code counts its own bytes_read and dist_bytes. This script counts
them a second time, from the outside, without trusting that code:
  - bytes_read: the module's `open` is replaced by a wrapper whose file objects add
    up every byte that read() / readinto() actually returns (per file);
  - dist_bytes: the three similarity functions of the module are wrapped and count
    the items they really score:
        _pq_lut        : entries of the lookup table x (64/M)*4 bytes
        _pq_scores     : codes scored x M bytes
        _exact_scores  : rows scored x 256 bytes
It then compares both totals with what retrieve_one() returned, query by query,
and also checks that a repeated query gives identical results and counters (no
state carried between calls) and that the instance holds only simple values.

Usage (from the project root):
  python tools/check_counters.py --db OpenSubtitles_en_20M_emb_64.dat --ef 480,16384 --n 3
"""
import argparse
import builtins
import collections
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_root_module():
    spec = importlib.util.spec_from_file_location("submitted_vec_db",
                                                  os.path.join(ROOT, "vec_db.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Tally:
    def __init__(self):
        self.read = collections.Counter()      # file name -> bytes returned
        self.dist = collections.Counter()      # kind -> dist bytes

    def reset(self):
        self.read.clear()
        self.dist.clear()


def instrument(mod, tally):
    real_open = builtins.open

    class CountingFile:
        def __init__(self, f, name):
            self._f, self._name = f, name

        def read(self, *a):
            data = self._f.read(*a)
            tally.read[self._name] += len(data)
            return data

        def readinto(self, buf):
            n = self._f.readinto(buf)
            tally.read[self._name] += n or 0
            return n

        def __getattr__(self, k):              # seek, close, ...
            return getattr(self._f, k)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._f.close()

    def counting_open(path, mode="r", *a, **kw):
        f = real_open(path, mode, *a, **kw)
        return CountingFile(f, os.path.basename(path)) if "r" in mode else f

    mod.open = counting_open                   # module globals shadow builtins

    lut, pqs, exact = mod._pq_lut, mod._pq_scores, mod._exact_scores

    def w_lut(q, cb):
        t = lut(q, cb)
        tally.dist["PQ table (16 B each)"] += t.size * cb.shape[2] * 4
        return t

    def w_pq(codes, table):
        tally.dist["PQ codes (16 B each)"] += codes.shape[0] * codes.shape[1]
        return pqs(codes, table)

    def w_exact(rows, q64):
        tally.dist["exact re-rank (256 B each)"] += rows.shape[0] * rows.shape[1] * 4
        return exact(rows, q64)

    mod._pq_lut, mod._pq_scores, mod._exact_scores = w_lut, w_pq, w_exact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="OpenSubtitles_en_20M_emb_64.dat")
    ap.add_argument("--index-path", default=None)
    ap.add_argument("--queries", default="test_1234_500_emb_64.dat")
    ap.add_argument("--ef", default="480,16384")
    ap.add_argument("--n", type=int, default=3, help="queries per ef value")
    a = ap.parse_args()

    mod = load_root_module()
    tally = Tally()
    instrument(mod, tally)
    db = mod.VecDB(database_file_path=a.db, index_file_path=a.index_path, new_db=False)
    bad = {k: type(v).__name__ for k, v in vars(db).items()
           if not isinstance(v, (str, int, float, bool, type(None)))}
    print(f"instance attributes: {sorted(vars(db))}  non-simple: {bad or 'none'}")
    Q = np.fromfile(a.queries, dtype=np.float32).reshape(-1, 64)

    ok_all = True
    for ef in [int(x) for x in a.ef.split(",")]:
        for i in range(a.n):
            tally.reset()
            res, br, dbytes = db.retrieve_one(Q[i], ef, 10)
            reads, dists = dict(tally.read), dict(tally.dist)
            ind_read, ind_dist = sum(reads.values()), sum(dists.values())
            res2, br2, db2 = db.retrieve_one(Q[i], ef, 10)
            ok = (br == ind_read and dbytes == ind_dist and
                  (res, br, dbytes) == (res2, br2, db2))
            ok_all &= ok
            print(f"\nef={ef} query {i}: reported bytes_read={br:,} dist_bytes={dbytes:,} | "
                  f"independent bytes_read={ind_read:,} dist_bytes={ind_dist:,} | "
                  f"repeat identical={(res, br, dbytes) == (res2, br2, db2)} -> "
                  f"{'OK' if ok else 'MISMATCH'}")
            for name, b in sorted(reads.items()):
                print(f"    read  {name:<28s} {b:>12,} bytes")
            for kind, b in sorted(dists.items()):
                each = 256 if "256" in kind else 16
                print(f"    dist  {kind:<28s} {b:>12,} bytes  ({b // each:,} comparisons)")
    print("\nALL COUNTERS MATCH" if ok_all else "\nCOUNTER MISMATCH FOUND")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
