# HNSW-style on-disk graph with inline PQ codes (chosen technique)

**Idea.** A layered proximity graph, as in HNSW. Layer sizes at 5M: 5,000,000 → 156,250 → 4,883 → top list of 152.
- Each node's disk block stores its neighbour ids **and the neighbours' 16-byte PQ codes**. One step is then one small read plus D cheap PQ comparisons, instead of D random 256-byte vector reads.
- The query descends greedily through the upper layers, then runs a batched beam search with width `ef` on layer 0. The best `R` are re-ranked exactly from the raw database.

**Knob:** `ef` = beam width (size of the result list) on layer 0.
- Re-rank shortlist: `R = clamp(0.5·ef, 50, 4000)`.
- Nodes expanded per step: `clamp(ef // 32, 1, 256)`.

**Cost per query** (D0 = 24, M = 16):
```
~91k (codebook + LUT)
+ top list 152·(4+16) + upper-layer hops·(4 + 16·20 + 16·6.25)
+ expanded nodes·(24·20 bytes read) + new neighbours·6.25
+ R·(4 + 256 + 100)
```
`dist_bytes` counts only neighbours not visited before.

## Build (honest note)
True HNSW inserts points one at a time, which would take days in Python. Each layer is instead built in vectorised batches:
1. **k-NN candidates:** every point is searched exactly against the members of its 3 closest k-means clusters (about 1,200 points per cluster).
2. **Pruning:** diversity pruning to degree D (keep c unless an already-kept k has 1.2·d(k,c) ≤ d(p,c)).
3. **Reverse edges:** add them (at most D incoming per node) and prune the union again.

Memory is bounded for 20M:
- Vectors are read from the database file (memmap), not copied to RAM.
- Candidate lists are built in id-range passes of ≤ 1 GB.
- Edge arrays are memory-mapped temp files, deleted after use.

## Full 20M database (final configuration: M=16, D0=24, 8 parallel readers)
Build: 110 min, 5.2 GB peak (traced), index 9.2 GB. Best 7-target score over all 16 ef values tried: **62.24** (seed 1234) / **61.30** (seed 777). No-cache audit passed. The slowest query at any ef was 1.09 s.

| ef | recall 1234 | recall 777 | cost / query |
|---|---|---|---|
| 480 | 0.802 | 0.807 | 4.9e5 |
| 640 | 0.836 | 0.836 | 6.2e5 |
| 960 | 0.882 | 0.887 | 8.5e5 |
| 1920 | 0.930 | 0.939 | 1.56e6 |
| 5120 | 0.971 | 0.984 | 3.9e6 |
| 10240 | 0.987 | 0.994 | 7.2e6 |
| 20480 | 0.9916 | 0.9956 | 1.26e7 |

Recall flattens out at about 0.991–0.996: past ef ≈ 12k, searching wider barely helps. So 0.99 is reached with very little margin on seed 1234.

## Full 20M database, D0 = 32 (submitted version)
Built with `--param D0=32`: 106 min, 5.2 GB peak (traced), index 13.0 GB. Best sweep score 63.16 / 62.53; slowest query 0.5 s.

With the 7 submitted knob values (480, 640, 960, 1920, 3584, 8192, 16384) the score is 63.40 (seed 1234) / 62.81 (seed 777). D0 = 24 with its own best 7 values scores 62.96 / 62.20.

**D0 = 32 was submitted** because its recall at the 0.99 point has a larger margin (0.9938 vs 0.9916 on the worse set). Missing 0.99 would cost about 4 points, against the 0.5-point gain of D0 = 24.

The submission file is the self-contained root `vec_db.py`. It builds byte-identical index files and returns identical results and counters.

## Experiments
**Original vs improved, 5M subset** (score = best 7-target score, seeds 1234 / 777):

| Version | Score | Build | Build peak (traced) | Slowest query at ef=5120 |
|---|---|---|---|---|
| Original (in-RAM build, one node per step) | 60.44 / 60.01 | 19 min | 8.2 GB | 1,446 ms |
| Improved build + batched search, M=16, D0=32 | 59.86 / 59.85 | 24 min | 4.8 GB | 220 ms |
| **M=16, D0=24 (chosen)** | **60.08 / 59.05** | 19 min | 4.8 GB | 165 ms |
| M=8, D0=32 | 73.37 / 77.85 | 23 min | 4.7 GB | 159 ms |

**What the experiments showed**
- **Batched beam search** (expand about ef/32 nodes per step, one read and one NumPy scoring call for all of them): about 10× faster, same recall, about 1.5% more cost.
- **8-byte codes:** too coarse to steer the search. Recall stalls at about 0.93, so the high targets are missed.
- **Degree 24 vs 32:** cheaper per step and 25% smaller (2.3 GB vs 3.1 GB at 5M), and the same score on average.
- **float16 build vectors:** lower graph quality, because the data has many near-duplicates (cos > 0.99) where float16 rounding changes the pruning decisions.
- **Parallel block reads (20M):** at high ef a query reads 12–20k scattered blocks. A memory map faults them in one at a time, so the slowest queries passed 3 s.
  - Reading each batch of blocks from 8 threads (own file handles, standard library only) gives identical results and identical counters.
  - Cold cache, ef = 12288: mean 1.83 s → 0.31 s, slowest 2.67 s → 0.45 s.
- **Bigger re-rank shortlist:** doubling R at ef = 8192 lifts recall by only about 0.0025 and costs as much as raising ef, so `R = 0.5·ef` is kept.
- **Clusters for candidate search:** each point must be searched in *its own* nearest clusters. Using clusters shared per group of points lost border neighbours: only 47% of true top-10 neighbours ended up in the edge lists, against 54%.
