# Team 12 — Two-Tier Trajectory Vamana + Split-RaBitQ (20M)

This branch (`vamana-t40-8-20m`) contains the **pure-NumPy/SciPy** implementation, evaluation tools, and complete experimental dossier for our **20,000,000 × 64** on-disk semantic search engine (`techniques/vamana_lm/vec_db.py`).

> **Note:** Index binaries, datasets, and `.npy` ground truths are `.gitignore`d and **NOT** pushed to GitHub. Copy the `index_20M_tv_t40_8/` folder via USB flash drive to test on another machine (see Section 1).

---

## 1. Quick Start on Another Machine (USB Transfer + Run Commands)

### Exact Files to Copy via USB Flash Drive
Place these inside the cloned repository root (`Semantic-Search-Engine-ADB/`):

1. **The 20M Index Folder (`3.43 GiB` / `~3,686 MB` total):**
   `index_20M_tv_t40_8/` containing all **10** files:
   - `graph_0.bin` (`1,192.09 MB` — nodes `0..9,999,999`, 40 core neighbors)
   - `graph_1.bin` (`1,192.09 MB` — nodes `10,000,000..19,999,999`, 40 core neighbors)
   - `graph_ext1_0.bin` (`238.42 MB` — 8 extension neighbors, read only when `k >= 1100`)
   - `graph_ext1_1.bin` (`238.42 MB` — 8 extension neighbors, read only when `k >= 1100`)
   - `codes_1b.bin` (`228.88 MB` — Stage-1 1-bit RaBitQ codes, 12 B/vec)
   - `codes_ex2b.bin` (`343.32 MB` — Stage-2 2-bit RaBitQ refinement codes, 18 B/vec)
   - `perm.bin` (`76.29 MB` — `uint32` mapping internal sorted ID → original DB row ID)
   - `L1_nav.bin` (`2.34 MB` — Layer-1 sparse Vamana graph over `13,333` cluster medoids)
   - `medoids.npy` (`0.05 MB`)
   - `meta.bin` (`372 B` — header, mean vector `mu`, RHT signs & permutation)
2. **Database & Evaluation Files (if not already present on the target laptop):**
   - `OpenSubtitles_en_20M_emb_64.dat` (`4.77 GiB` / `5.12 GB`)
   - `test_1234_500_emb_64.dat` (`128 KB`) & `truth_20M_test_1234_500.npy` (`20 KB`)
   - `test_777_500_emb_64.dat` (`128 KB`) & `truth_20M_test_777_500.npy` (`20 KB`)

### Commands to Run
```bash
git checkout vamana-t40-8-20m

# 1. Verify zero-caching, exact counter accounting, and repeat determinism:
python tools/check_counters.py \
  --tech vamana_lm \
  --db OpenSubtitles_en_20M_emb_64.dat \
  --index-path index_20M_tv_t40_8 \
  --ef 145,1800 \
  --n 2

# 2. Benchmark the 7 knobs on test_1234 (harder set) and test_777:
python tools/eval_20m_t40_8.py \
  --db OpenSubtitles_en_20M_emb_64.dat \
  --index index_20M_tv_t40_8 \
  --queries test_1234_500_emb_64.dat \
  --truth truth_20M_test_1234_500.npy \
  --n 200 \
  --knobs 75,100,145,215,370,920,1800

python tools/eval_20m_t40_8.py \
  --db OpenSubtitles_en_20M_emb_64.dat \
  --index index_20M_tv_t40_8 \
  --queries test_777_500_emb_64.dat \
  --truth truth_20M_test_777_500.npy \
  --n 200 \
  --knobs 75,100,145,215,370,920,1800
```

---

## 2. Competition Problem, Rules & Phase 0 Context

- **Dataset:** `20,000,000 × 64` `float32` English OpenSubtitles sentence embeddings (`5.12 GB`).
  - Geometry audit: 100.00% unit-norm (`||x|| = 1.0`), global centroid norm `||mu|| = 0.3325`, centered PCA cumulative variance: `top-8 = 29.9%`, `top-16 = 47.1%`, `top-32 = 70.3%`, `top-48 = 87.0%`. Dense near-duplicate clusters (`cos > 0.990 = 10.0%`, `cos > 0.995 = 7.4%`).
- **Task:** Top-10 exact cosine similarity search (`np.lexsort((ids, -cos_sim))` for lowest original row-ID tiebreak).
- **Scoring Formula (lower is better):**
  $$\text{cost} = \text{bytes\_read} + \frac{100}{256}\,\text{dist\_bytes}$$
  Evaluated over 7 Recall@10 targets: `[0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]`.
  $$\text{Score} = \frac{1}{7}\sum_{t} 10\log_{10}(\text{cheapest valid cost with recall} \ge t)$$
  Missing any recall target incurs a `7.12e9` penalty (`98.5` score term).
- **Hard Pass/Fail Constraints:**
  1. **Zero Cross-Query Caching:** `__init__()` may only hold simple paths/scalars (`db_path`, `index_path`). Nothing from the index stays in RAM across `retrieve_one()` calls (`check_counters.py` enforces this).
  2. **Honest Byte/Distance Accounting:** Reading any chunk counts every byte read into `bytes_read`; every quantized/exact/LUT computation counts into `dist_bytes`.
  3. **Peak RAM:** `<= 200 MB` OS RSS per query.
  4. **Latency:** `<= 3.0 s` on **every** single query on Linux (cold OS page cache, possibly on non-NVMe/cloud disk).
  5. **Allowed Runtime Libraries:** Python stdlib, `numpy`, `scipy`, `scikit-learn`, `pandas` ONLY (zero `torch`, `faiss`, `hnswlib`, etc. in submitted code; GPU/PyTorch was strictly used offline in temporary build scripts outside the repo).
  6. **Index Files:** `< 2 GB` per file (Git LFS 10 GiB cap).

### Phase 0 Leaderboard Reference (20M)
| Rank | Team | Score | Peak RAM | Index Size | Notes |
|---:|---|---:|---:|---:|---|
| 1 | Team 6 | `49.51` | **`1,630.6 MB`** | `5.44 GiB` | 8× over the `200 MB` RAM limit |
| 2 | Team 4 | `53.01` | `50.0 MB` | `5.14 GiB` | RAM-compliant leader (`cost ≈ 45.8K + 1,161·k`) |
| 3+ | Others | `> 55–60+` | — | — | Team 12 Phase 0 HNSW baseline was `~60.6` (`65.74` w/ timeouts) |

---

## 3. Architecture & Algorithms (`techniques/vamana_lm/vec_db.py`)

### A. Offline 20M Graph Construction (`index_20M_tv_t40_8`, `3.43 GiB`)
1. **Cluster-TSP Physical Reordering (`perm.bin`):**
   - Spherical k-means (`nc = 13,333`, `~1,500` pts/cluster) + greedy nearest-cosine TSP ordering of centroids so nearby clusters are contiguous on disk.
   - Deferred `perm.bin` (`4 B × 20M = 76.29 MB`) maps internal sorted ID → original DB ID, read **only** for the final exact float32 rerank pool (`<= 260` IDs).
2. **Overlapping Voronoi-Shard DiskANN Trajectory Vamana:**
   - Top-2 Voronoi sharding (`K_SHARD = 8`, `2.9M–6.9M` vectors per shard; `40M` shard-vector passes total).
   - Inside each shard (`D_SH = 36`): warm-start (`18` intra-cluster `T=8` nearest neighbors + `18` random bridges), followed by 1 full Trajectory Vamana pass (`L_BUILD = 80`, `STEP_POP = 4`, `MAX_STEPS = 20`) passing the **full visited trajectory `V` + beam** to exact IEEE float32 `RobustPrune` (`alpha^2 = 1.44` on squared chord distance `1 - dot`, `REFILL_SLOTS = False`, `MIN_DEG = 2`), fast `topk` reverse-edge updates every `16,384` nodes, and 1 exact final `RobustPrune(alpha = 1.2)` pass.
   - Global merge: union each node's 2 shard lists (up to `72` global candidates) → GPU `RobustPrune(D0 = 48, alpha = 1.2)` → global BFS reachability repair from `medoid_0` (`repaired = 8 / 20,000,000`, **`mean_deg = 43.66`**).
3. **Highway-Preserving Two-Tier Adjacency (`pmode = 2`, `pack25`):**
   - Naive closest-first truncation (`[0..39]`) destroys long-range Vamana highways, which sit at the tail (`[32..47]`) of `RobustPrune` order.
   - Instead, we preserve both ends:
     - `graph_{0,1}.bin` (`125 B/node`, `40` slots): **`28` closest + `12` tail highways** (`1,192 MB` per 10M partition).
     - `graph_ext1_{0,1}.bin` (`25 B/node`, `8` slots): remaining `8` middle neighbors (`238 MB` per partition), read **only when `k >= EXT1_KNOB (1100)`**.
4. **Sparse Layer-1 Navigation Graph (`L1_nav.bin`, `2.34 MB`):**
   - Degree-12 Vamana graph over all `13,333` cluster medoids (`184 B/record`: `4 B l0_id + 12 B self 1-bit + 24 B uint16 nbrs + 144 B inline nbr 1-bit codes`).
   - Greedy walk seeds Layer-0 with the top **`L1_SEEDS = 3`** unique medoids (`~736–1,104 B` per query).
5. **Bilateral Mean-Centered 2-Round RHT Split-RaBitQ (`split13`, `12 B + 18 B`):**
   - Center `(x - mu) / ||x - mu||` + 2-round orthonormal Randomized Hadamard Transform (`_rht2`, Walsh-Hadamard + sign flips + dim permutation).
   - Stage 1 (`codes_1b.bin`, `12 B`): `8 B` 64-bit signs + `2 B fp16 f_add` + `2 B fp16 f_res1`.
   - Zero-byte `f_error` gating: `sim_ub = s1 + (eps_ub * n_q) * f_err >= sim_thresh` against `rr_heap` (size `max(r_rerank, k // 2)`).
   - Stage 2 (`codes_ex2b.bin`, `18 B`): `16 B` 2-bit LSB extension + `2 B fp16 f_res3` read only for ~`38–42%` passing survivors; rejects enter `cand_heap` only (keeping `res_heap`/`rr_heap` 3-bit clean).
   - Stage 3 (`db_path`, `256 B`): exact float64 cosine rerank of top `r_rerank` candidates + lowest-ID tiebreak.
6. **ABS Early Stop, Adaptive Schedule & Latency-Optimized I/O:**
   - `STOP_MODE = "abs"`: stops when `cand_heap[0].dist > d_10 * (1 + gamma)` (`~9–11%` cost savings, zero recall drop), using an `O(1)` bounded `top10_heap`.
   - Adaptive precision by knob:
     - `k < 1100`: `EPS_UB_LOW = 1.20`, `R_MAX_LOW = 150` (`R_SCALE_LOW = 0.52`), `40` neighbors.
     - `k >= 1100`: `EPS_UB = 1.35`, `R_MAX = 260` (`R_SCALE = 0.60`), `40 + 8` neighbors.
   - Zero-recall-loss latency optimizations: unbuffered `buffering=0` random I/O, `READ_WORKERS = 4` + `PAR_THRESH = 12` (`os.pread` on Linux, `seek+readinto` on Windows), preallocated `_unpack25`, and per-query `(8, 256)` / `(16, 256)` byte LUTs for `_score_1bit` / `_score_ex2b`, plus `BATCH = 1 / 2 / 4 / 8` (`BATCH_XLARGE = 8` for `k >= 700`).

---

## 4. Complete Experimental History: What Worked vs. What Was Ruled Out

### Stage A — `mini_200k` Graph & Quantizer Shootout (`200` queries `test_1234`, `KNOBS=[16..420]`)
| Config | Stop | Score | C@0.75 | C@0.85 | C@0.95 | C@0.98 | C@0.99 | MaxRec |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `tv_d32_split13` | `none` | 62.96 | 46,242 | 63,934 | 186,849 | FAIL | FAIL | 0.9790 |
| `tv_d40_split13` | `none` | 55.71 | 39,308 | 53,060 | 105,695 | 218,718 | FAIL | 0.9885 |
| `tv_d48_rq2` (`20 B` 2-bit) | `none` | 57.95 | 64,227 | 91,649 | 277,183 | 370,110 | FAIL | 0.9820 |
| `tv_d48_rq3` (`28 B` 3-bit) | `none` | 50.35 | 44,760 | 59,095 | 166,781 | 242,029 | 347,169 | 0.9960 |
| **`tv_d48_split13`** | **`abs`** | **48.80** | **33,519** | **43,366** | **111,253** | **158,294** | **228,227** | **0.9960** |
| `tv_d48_split13` | `pip` / `abs_pip` | 55.16 | 33,236 | 43,125 | 92,925 | 179,641 | FAIL | 0.9865 |

### Stage B — `subset_5M` Validation (`200` queries `test_1234` & `test_777`)
- Static 2-hop cluster Vamana (`Build 1`): `58.44` (`MaxRec = 0.9820`, **failed `0.99`**)
- 3-round NN-Descent + `RobustPrune(a=1.0)` (`Build 2`): `65.47` (`MaxRec = 0.9560`, **4,068 unreached nodes**, no highways)
- **2-Pass GPU Trajectory Vamana (`subset_5M_tv_d48`, `878 MiB`, `mean_deg = 40.46`):**
  - `test_1234`: `51.97` (**`0.9940`** at `k=960`, `ALL COUNTERS MATCH`, `1.54 MB` tracemalloc)
  - `test_777`: `50.20` (**`0.9935`** at `k=960`)

### Stage C — 20M 5-Layout Comparison (`task-899`, `100q test_1234`, `EPS_UB=1.15, R_MAX=130`)
| Layout | Size | Score | C@0.75 | C@0.85 | C@0.95 | C@0.98 | MaxRec (`k<=1250`) | ms/q@960 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_48` (`150 B`) | `3.43 GiB` | 59.76 | 89,210 | 127,823 | 383,248 | 646,084 | 0.9860 | 575.7 |
| **`ht40` (`28+12=125 B`)** | **`2.96 GiB`** | **59.63** | **83,928** | 160,062 | **345,941** | **578,981** | 0.9850 | **429.1** |
| `t32_16` (`32+16`) | `3.43 GiB` | 59.98 | 127,823 | 127,823 | 383,248 | 646,084 | 0.9860 | 912.1 |
| `t40_8` (`40+8`) | `3.43 GiB` | 59.82 | 83,928 | 160,062 | 383,248 | 646,084 | 0.9860 | 862.2 |
| `t32_8_8` (`32+8+8`) | `3.43 GiB` | 60.03 | 118,584 | 160,062 | 383,248 | 646,084 | 0.9860 | 824.7 |

**Why `ht40` + `t40_8` (`EXT1_KNOB=1100`) won:**
- `t32_*` (`100 B` core) dropped below `0.75` at `k=85` (`0.7440`) on 20M and forced a jump to `k=130`.
- `ht40` cut `0.75..0.98` cost by **6–10%** and ran **35% faster** (`429 ms` vs `576 ms`).
- Adding the 8-edge extension only for `k >= 1100` (`t40_8`) kept all `ht40` wins on `0.75..0.98` while lowering `0.99` cost (`869.6K` @ `k=1250` vs `ht40`'s `913.3K` @ `k=1500`).

### Techniques Tested & Ruled Out (Do Not Waste Time Retrying)
- `rq2` (2-bit RaBitQ): fails `0.99` even on `200k` (`0.9820`).
- `rq3` (3-bit single-stage): `0.9960` max recall, same as `split13` but **+28–39% higher cost**.
- `lm3 / lm4 / lm3b` + `twotier60` delta packing: worse compression/accuracy ratio than `split13` + `pack25`.
- `pip` / `abs_pip` patience stopping: stops too early on dense clusters (`0.9865` cap).
- Aggressive Stage-2 gating (`GATE_CAP_MAX = 20..48`): cuts `codes_ex2b` pass rate to `6–14%` at high `k`, leaving `cand_heap` steered by noisy 1-bit distances (`C@0.99` jumped `457K -> 764K–976K` on 5M!).
- `IVF / PQ / LSH` for low recall (`0.75–0.85`): on 64D embeddings (top-8 PCA `29.9%`), IVF scans `~100K–300K` vectors (`1.6–4.8 MB/q`), **25–70× more expensive** than our `~63–70 KB` Vamana.

---

## 5. Verified 20M Performance (`index_20M_tv_t40_8`, `ALL COUNTERS MATCH`)

### Final Latency-Optimized Verification (`READ_WORKERS=4, PAR_THRESH=12/24`, `ALL COUNTERS MATCH`)
- **`test_1234` (`200q`, knobs `75,100,145,215,370,920,1800`):** Score **`53.39`** (`0.9815` @ `k=920`: `371 ms` mean / `682 ms` max; **`0.9930` @ `k=1800`**: **`816 ms` mean / `1.35 s` p99 / `1.50 s` max**; `4.63 MB` peak `tracemalloc` heap; rotated `PAR_THRESH=12` check: `798.4 ms` mean @ `k=1800`).
- **`test_777` (`200q`, knobs `75,100,145,215,370,920,1800`):** Score **`52.12`** (`0.9935` @ `k=920`, **`0.9980` @ `k=1800`**).

### Baseline 200-Query Verification (`R_MAX=220, EPS_UB=1.35` global, `READ_WORKERS=4, BATCH_LARGE=4`)
| Query Set (`200q`) | Score | C@0.75 | C@0.80 | C@0.85 | C@0.90 | C@0.95 | C@0.98 | C@0.99 | MaxRec | ms/q@960 | p99@1250 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_1234` (harder) | `53.29` | 70,415 | 90,142 | 121,940 | 165,544 | 262,533 | 603,709 | 984,529 | `0.9905` (`k=1500`) | `497 ms` | `1.57 s` |
| `test_777` | `51.91` | 62,955 | 62,955 | 79,631 | 147,862 | 234,670 | 365,998 | 538,914 | `0.9975` (`k=1250`) | `513 ms` | `1.29 s` |

- **Peak `tracemalloc` Heap (`k=1250`):** `3.97 MB` (`~50–55 MB` OS process RSS, limit `200 MB`).
- **Tuned High-`k` Probe (`READ_WORKERS=8, BATCH_XLARGE=8, n_runs >= 24`, `200q test_1234`):**
  - `k = 1500`: `rec = 0.9905`, `cost = 1,017,094`, `mean = 809.8 ms`, `p99 = 1,568 ms`, `max = 1,987 ms`
  - **`k = 1800` (Selected `k_safe`):** **`rec = 0.9930`**, `cost = 1,193,098`, `mean = 869.0 ms`, `p99 = 1,308 ms`, **`max = 1,442 ms`**
  - `k = 2100`: `rec = 0.9950`, `cost = 1,367,346`, `mean = 971.5 ms`, `p99 = 1,498 ms`, `max = 1,537 ms`
  - `k = 2400`: `rec = 0.9960`, `cost = 1,540,378`, `mean = 1,317.3 ms`, `p99 = 2,527 ms`, `max = 3,074 ms` (exceeds `3.0 s` max!)

### Exact Byte Breakdown (`check_counters.py`, `k=1250`, `bytes_read = 877,872`, `dist_bytes = 686,828`)
- `codes_1b.bin`: **`419,184 B` (47.8%)**
- `codes_ex2b.bin`: **`210,780 B` (24.0%)**
- `graph_{0,1}.bin` + `graph_ext1_{0,1}.bin`: **`189,600 B` (21.6%)**
- `exact re-rank` (`OpenSubtitles_en_20M_emb_64.dat`): **`56,320 B` (6.4%)**
- `perm.bin + L1_nav.bin + meta.bin`: **`1,988 B` (0.2%)**

---

## 6. Latency Safety (`3.0 s` Limit), Recall Margin & Optimization Opportunities

1. **Cold Linux Cache & Non-NVMe Risk:**
   - Setting `READ_WORKERS = 8` + `BATCH_XLARGE = 8` + `n_runs >= 24` cut `k=1500` mean latency from `1,036 ms` to `810 ms` and kept `k=1800` max latency at `1.44 s` on Windows.
   - On Linux (`os.pread`), parallel queue depth 8 eliminates Windows `seek` overhead and should be tested directly on your friend's laptop with cold OS disk cache (`eval_20m_t40_8.py`).
   - Do **not** set the 7th knob above `k = 1800–2000` (`k=2400` already hit `3.07 s` max).
2. **Recall Safety (`0.99` Target):**
   - `k = 1500` gives `0.9905` on `test_1234` (too thin). `k = 1800` lifts `test_1234` to **`0.9930`** (`test_777` is `0.9975` by `k=1250`) while staying well below `3.0 s`.
3. **Why Memory Cannot Be Spent on Cross-Query Caching (`200 MB` Cap):**
   - Zero-Caching forbids holding anything from the index across `retrieve_one()` calls (`tracemalloc = 3.97 MB`, RSS `~55 MB`). Inside a single query, `visited = set()` guarantees every neighbor/code/graph block is read and scored **at most once**.
4. **How to Optimize `53.29 / 51.91` Down Toward `<= 50.0`:**
   - **Adaptive `EPS_UB` / `R_MAX` + Tighter Mid-Knobs (Zero Rebuild — already live in `vec_db.py`):** Cutting `EPS_UB` (`1.35 -> 1.10`) and `R_MAX` (`220 -> 110`) for `k < 1100` removes the unnecessary high-`k` overhead from targets `0.75..0.98` (~`-1.0` point), and fine-tuning knobs #5 (`0.95`) and #6 (`0.98` -> `k~820` vs `960`) removes overshoot.
   - **Future Offline Ideas (requires index layout change, keeping `< 2 GB/file`):**
     - `72%` of bytes read are `codes_1b` (48%) + `codes_ex2b` (24%). Splitting a small fraction of `codes_1b` variance via a compact 4-bit PCA prefix or co-locating `(graph + self_code)` if graph order aligns with page locality could cut seeks on slow disks, though naive 4 KB Starling blocks inflate `bytes_read` unless utilization per page exceeds ~40%.
     - Improving Shard-to-Global trajectory coverage (2-pass or `L_BUILD=100` on a smaller shard count / GPU) to lower `k@0.99` on `test_1234` from `1800` closer to `test_777`'s `960`.
