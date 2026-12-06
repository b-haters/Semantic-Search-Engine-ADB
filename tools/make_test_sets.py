"""Builds several held-out test sets in one run, with the same rules as
adb_project_generate_dataset.py --generate-test (offline tool, not part of the index).

For each seed the result is identical to running the official script with
--test-seed <seed> --test-start 30000000 --test-size 500: every seed keeps its own
random generator and draws exactly when the official loop would. The only change is
speed: the source file is scanned once for all seeds, and the training sentences and
training-embedding hashes are loaded once instead of once per seed.

Usage: python tools/make_test_sets.py 5 42 99 ...   [--size 500] [--start 30000000] [--out DIR]
Writes test_<seed>_<size>.txt and test_<seed>_<size>_emb_64.dat (in the project root by default).
"""
import argparse
import gc
import gzip
import hashlib
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import adb_project_generate_dataset as gen  # noqa: E402


def log(t0, msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="+")
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--start", type=int, default=30_000_000)
    ap.add_argument("--oversample", type=float, default=3.0)
    ap.add_argument("--out", default=ROOT, help="output folder (default: project root)")
    a = ap.parse_args()
    os.chdir(ROOT)
    out_dir = os.path.abspath(a.out)

    def name(seed, ext):
        return os.path.join(out_dir, f"test_{seed}_{a.size}{ext}")
    t0 = time.time()

    seeds = [s for s in a.seeds
             if not (os.path.exists(name(s, ".txt")) and os.path.exists(name(s, "_emb_64.dat")))]
    if not seeds:
        log(t0, "all test sets already exist")
        return

    # 1. training sentences (exact text exclusion), as in build_test_set
    excluded = set()
    with open(gen.SORTED_TRAIN_SENTENCES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            excluded.add(line.rstrip("\n"))
    log(t0, f"{len(excluded):,} training sentences loaded")

    # 2. one scan of the source, one generator per seed
    rngs = {s: np.random.default_rng(s) for s in seeds}
    pools = {s: [] for s in seeds}
    target = max(a.size * a.oversample, a.size + 50)
    seen, unique_index = set(), -1
    with gzip.open(gen.COMPRESSED_FILE, "rt", encoding="utf-8", errors="ignore") as fin:
        for line in fin:
            line = line.strip()
            if not gen._is_acceptable_line(line) or line in seen:
                continue
            seen.add(line)
            unique_index += 1
            if unique_index < a.start or line in excluded:
                continue
            open_seeds = [s for s in seeds if len(pools[s]) < target]
            if not open_seeds:
                break
            for s in open_seeds:
                if rngs[s].random() < 0.10:
                    pools[s].append(line)
    log(t0, f"scan done at unique index {unique_index:,}; pools " +
        ", ".join(f"{s}:{len(p)}" for s, p in pools.items()))
    del seen, excluded
    gc.collect()

    # 3. training-embedding hashes (exact duplicate exclusion), once
    def h(b):
        return hashlib.blake2b(b, digest_size=16).digest()
    n = os.path.getsize(gen.TRAIN_EMBEDDINGS_FILE) // (gen.DIMENSION * 4)
    train = np.memmap(gen.TRAIN_EMBEDDINGS_FILE, dtype=np.float32, mode="r", shape=(n, gen.DIMENSION))
    train_hashes = set()
    for s0 in range(0, n, 1_000_000):
        block = np.ascontiguousarray(train[s0:s0 + 1_000_000])
        raw = block.tobytes()
        rb = gen.DIMENSION * 4
        train_hashes.update(h(raw[i:i + rb]) for i in range(0, len(raw), rb))
    log(t0, f"{len(train_hashes):,} training embedding hashes")

    # 4. embed each pool with the same accept rules as _encode_unique_embeddings
    model = gen._load_model(gen._detect_device())
    for s in seeds:
        kept, own = [], set()
        out = np.zeros((a.size, gen.DIMENSION), dtype=np.float32)
        for batch in gen._batched(pools[s], gen.DEFAULT_MODEL_BATCH_SIZE):
            if len(kept) >= a.size:
                break
            emb = model.encode(batch, convert_to_numpy=True, batch_size=gen.DEFAULT_MODEL_BATCH_SIZE,
                               show_progress_bar=False).astype(np.float32)
            for sent, e in zip(batch, emb):
                if not np.any(e):
                    continue
                k = h(e.tobytes())
                if k in train_hashes or k in own:
                    continue
                own.add(k)
                out[len(kept)] = e
                kept.append(sent)
                if len(kept) >= a.size:
                    break
        if len(kept) < a.size:
            raise RuntimeError(f"seed {s}: only {len(kept)} rows accepted")
        out.tofile(name(s, "_emb_64.dat"))
        with open(name(s, ".txt"), "w", encoding="utf-8") as f:
            for sent in kept:
                f.write(sent + "\n")
        log(t0, f"seed {s}: wrote {name(s, '.txt')} and _emb_64.dat")


if __name__ == "__main__":
    main()
