"""Independent check of the counters returned by vec_db.py or a technique module.

Counts bytes_read and dist_bytes from the outside without trusting the module's
internal counters:
  - bytes_read: wraps builtins.open (and os.pread when present) to sum every byte
    returned by read(), readinto(), or os.pread();
  - dist_bytes: wraps every distance/LUT function present on the module (both
    legacy PQ and Vamana LM/RaBitQ scorers).
Also verifies that `self` holds only simple scalar/string attributes and that
repeating the exact same query produces identical results and counters.
"""
import argparse
import builtins
import collections
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_target_module(tech: str):
    if tech == "root":
        path = os.path.join(ROOT, "vec_db.py")
    else:
        path = os.path.join(ROOT, "techniques", tech, "vec_db.py")
    spec = importlib.util.spec_from_file_location(f"checked_{tech}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Tally:
    def __init__(self):
        self.read = collections.Counter()
        self.dist = collections.Counter()

    def reset(self):
        self.read.clear()
        self.dist.clear()


def instrument(mod, tally: Tally):
    real_open = builtins.open
    fd_to_name = {}

    class CountingFile:
        def __init__(self, f, name):
            self._f, self._name = f, name
            try:
                fd_to_name[f.fileno()] = name
            except Exception:
                pass

        def read(self, *a):
            data = self._f.read(*a)
            tally.read[self._name] += len(data)
            return data

        def readinto(self, buf):
            n = self._f.readinto(buf)
            tally.read[self._name] += n or 0
            return n

        def close(self):
            try:
                fd_to_name.pop(self._f.fileno(), None)
            except Exception:
                pass
            self._f.close()

        def __getattr__(self, k):
            return getattr(self._f, k)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    def counting_open(path, mode="r", *a, **kw):
        f = real_open(path, mode, *a, **kw)
        return CountingFile(f, os.path.basename(path)) if "r" in mode else f

    mod.open = counting_open

    if hasattr(os, "pread"):
        real_pread = os.pread

        class CountingOS:
            def __getattr__(self, k):
                return getattr(os, k)

            def pread(self, fd, n, off):
                data = real_pread(fd, n, off)
                tally.read[fd_to_name.get(fd, f"fd:{fd}")] += len(data)
                return data

        mod.os = CountingOS()

    # Legacy PQ hooks (if present)
    if hasattr(mod, "_pq_lut"):
        orig_lut = mod._pq_lut
        mod._pq_lut = lambda q, cb: (
            tally.dist.update({"PQ table (16 B each)": cb.shape[0] * cb.shape[1] * cb.shape[2] * 4})
            or orig_lut(q, cb)
        )
    if hasattr(mod, "_pq_scores"):
        orig_pqs = mod._pq_scores
        mod._pq_scores = lambda codes, table: (
            tally.dist.update({"PQ codes (16 B each)": codes.shape[0] * codes.shape[1]})
            or orig_pqs(codes, table)
        )

    # New Vamana LM / RaBitQ hooks (if present)
    if hasattr(mod, "_dot_mu"):
        orig_dm = mod._dot_mu

        def w_dm(q, mu):
            tally.dist["dot_mu (256 B each)"] += 256
            return orig_dm(q, mu)

        mod._dot_mu = w_dm

    if hasattr(mod, "_adc_lut"):
        orig_alut = mod._adc_lut

        def w_alut(qr, cb_f16):
            t = orig_alut(qr, cb_f16)
            tally.dist["ADC 1D table (4 B each)"] += t.size * 4
            return t

        mod._adc_lut = w_alut

    for fn_name, b_each, label in [
        ("_score_sq3", 24, "LM-SQ3 codes (24 B each)"),
        ("_score_sq4", 32, "LM-SQ4 codes (32 B each)"),
        ("_score_lm3b", 26, "LM-SQ3B codes (26 B each)"),
        ("_score_1bit", 12, "RaBitQ 1-bit (12 B each)"),
        ("_score_ex2b", 18, "RaBitQ ex2b (18 B each)"),
        ("_score_rq3", 28, "RaBitQ 3-bit (28 B each)"),
        ("_score_rq2", 20, "RaBitQ 2-bit (20 B each)"),
    ]:
        if hasattr(mod, fn_name):
            orig_fn = getattr(mod, fn_name)

            def make_w(fn, be, lbl):
                def w(codes, *args, **kwargs):
                    tally.dist[lbl] += len(codes) * be
                    return fn(codes, *args, **kwargs)
                return w

            setattr(mod, fn_name, make_w(orig_fn, b_each, label))

    if hasattr(mod, "_exact_scores"):
        orig_ex = mod._exact_scores

        def w_ex(rows, q64):
            tally.dist["exact re-rank (256 B each)"] += rows.shape[0] * rows.shape[1] * 4
            return orig_ex(rows, q64)

        mod._exact_scores = w_ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tech", default="root", help="'root' for root vec_db.py, or technique name")
    ap.add_argument("--db", default="OpenSubtitles_en_20M_emb_64.dat")
    ap.add_argument("--index-path", default=None)
    ap.add_argument("--queries", default="test_1234_500_emb_64.dat")
    ap.add_argument("--ef", default="40,200")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--param", action="append", default=[])
    a = ap.parse_args()

    mod = load_target_module(a.tech)
    for p in a.param:
        k, v = p.split("=", 1)
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        setattr(mod, k, v)

    tally = Tally()
    instrument(mod, tally)
    db = mod.VecDB(database_file_path=a.db, index_file_path=a.index_path, new_db=False)
    bad = {k: type(v).__name__ for k, v in vars(db).items()
           if not isinstance(v, (str, int, float, bool, type(None)))}
    print(f"instance attributes: {sorted(vars(db))}  non-simple: {bad or 'none'}")
    Q = np.fromfile(a.queries, dtype=np.float32).reshape(-1, 64)

    ok_all = not bool(bad)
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
            print(f"\nknob={ef} query {i}: reported read={br:,} dist={dbytes:,} | "
                  f"independent read={ind_read:,} dist={ind_dist:,} | "
                  f"repeat={(res, br, dbytes) == (res2, br2, db2)} -> {'OK' if ok else 'MISMATCH'}")
            for name, b in sorted(reads.items()):
                print(f"    read  {name:<28s} {b:>12,} bytes")
            for kind, b in sorted(dists.items()):
                print(f"    dist  {kind:<28s} {b:>12,} bytes")
    print("\nALL COUNTERS MATCH" if ok_all else "\nCOUNTER MISMATCH FOUND")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
