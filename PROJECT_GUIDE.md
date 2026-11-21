# Project Guide: Semantic Search Engine (ADB 2026)

This file explains, in one place:
- what the project asks for
- everything that has been done so far, and why
- what every file and folder is
- how the chosen solution works
- what is still left to do

Last updated: 2026-11-21.

---

## 1. The project in short

- **Data:** 20,000,000 sentence embeddings, 64 float32 numbers each (5.12 GB). Row number = vector ID.
- **Task:** for a query vector, return the 10 most similar rows (cosine similarity) using an index on disk.
- **Rules:**
  - at most 200 MB memory and 3 s per query
  - no caching: every query reads everything it needs from disk again
  - honest counters
  - only NumPy / SciPy / scikit-learn / pandas / standard library in the submitted code
- **Cost of one query:** `bytes_read + 100 × dist_bytes / 256`. Brute force costs 7.12e9.
- **Score:** we submit 7 values of our "knob" (2nd parameter of `retrieve`). For each recall target (0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99) the evaluator takes the cheapest of our runs that reaches it and computes `10·log10(cost)`.
  - A target no run reaches costs 98.5 (the brute-force penalty).
  - Score = average of the 7 values. **Lower is better.**

What one item costs us under this formula:

| Touching one… | Read | Compute | Total |
|---|---|---|---|
| full float32 vector (256 B) | 256 | 100 | **356** |
| 16-byte PQ code | 16 | 6.25 | **≈ 22** |

So good designs score most candidates with small compressed codes and use full vectors only for a short final list.

---

## 2. Where we are now

| Item | Status |
|---|---|
| Data generated, checked, ground truth computed | ✅ done |
| 4 techniques compared on a 5M subset | ✅ done: HNSW-style graph won clearly |
| HNSW fixed for 20M (memory, speed, size) | ✅ done |
| HNSW built on full 20M and measured | ✅ done, two versions (24 and 32 neighbours) |
| **Choose 24 vs 32 neighbours** | ⏳ **decision pending** (recommendation: 32) |
| Copy the chosen code into the root `vec_db.py` | ❌ not done; the root file is still the brute-force template |
| Hand-check of the counters against the files | ❌ not done yet |
| Design document (PDF) | ❌ not started |
| Upload index files to Google Drive | ❌ not done |

---

## 3. What was done, step by step

### Step 1: Understand the provided files
- `adb_project_generate_dataset.py` builds the data.
  - It downloads OpenSubtitles, keeps 20M unique sentences (sorted alphabetically) and embeds them with the model `minishlab/potion-base-2M` (64 dims).
  - It can also make a test set of 500 held-out sentences (`--generate-test --test-seed …`).
- `vec_db.py` is the template: a brute-force `VecDB` showing the required interface and counting.

### Step 2: Generate and check the data
- Generated the 20M database and **two test sets of 500 queries**: seed 1234 (from position 30M) and seed 777 (from 31M, no overlap).
- **Every vector has length exactly 1.0**, so dot product = cosine. No normalisation is needed.
- Computed the **ground truth** (the true top-10 for every query) with `tools/ground_truth.py`. It matches the template's brute force exactly.
- Brute force takes about 17 s per query on this laptop, so an index is mandatory.

### Step 3: Compare four techniques on a 5M subset
To choose with evidence, four designs were built under the same rules and measured the same way:
- **Subset:** 5M rows sampled at random from the 20M (`subset_5M_emb_64.dat`), plus a 200k "mini" DB for quick tests.
- **Shared harness:** all four use the same counting (`techniques/common/counted_io.py`), the same 16-byte PQ codes and the same exact re-rank.

| Technique | Idea | Score (lower is better) |
|---|---|---|
| **HNSW-style graph** | walk a neighbour graph toward the query; each step reads one small block | **60.2** |
| IVF-PQ | cluster the data, scan the codes of the nearest clusters | 65.5 |
| MSTG | cluster tree + graph over cluster centres + duplicate border points | 66.6 |
| LSH | random hash tables, probe nearby buckets | 68.0 |

Full report: [techniques/COMPARISON.md](techniques/COMPARISON.md).

HNSW won because each step moves *toward* the query. The cluster methods pay for every vector in every cluster they open, most of which are far from the query.

### Step 4: Fix HNSW's three problems for 20M
HNSW was cheapest, but in its first version it would not fit the 20M case:

| Problem | Fix | Result |
|---|---|---|
| **Build memory** (would need ~30 GB) | read vectors straight from the DB file; find neighbours in memory-bounded passes; keep large arrays as temp files on disk | 5.2 GB peak at 20M |
| **Query time** (one block read at a time) | batched beam search (expand ~ef/32 nodes per step) + **8 threads reading blocks in parallel** | slowest 20M query ~0.5–1 s instead of 2.7–4 s; identical results and counters |
| **Index size** | tested 8-byte codes (rejected: recall stalls ~0.93) and 24 vs 32 neighbours | 24 → 9.2 GB, 32 → 13 GB |

Things that were tried and **did not** work (do not retry):
- **float16 vectors in the build:** slightly worse graph, because of many near-duplicate sentences.
- **Neighbour search per cluster group instead of per point:** lost border neighbours (47% vs 54% of true neighbours kept).
- **A bigger exact re-rank list:** small recall gain for the same cost as simply searching wider.
- **8-byte PQ codes:** too rough to guide the search.

### Step 5: Full 20M results
Both versions are built and measured on both query sets. Here are the 7 knob values per version: each clears its target on both query sets with some margin.

| Target | 24 neighbours: ef (worse-set recall) | 32 neighbours: ef (worse-set recall) |
|---|---|---|
| 0.75 | 480 (0.802) | 480 (0.814) |
| 0.80 | 640 (0.836) | 640 (0.845) |
| 0.85 | 960 (0.882) | 960 (0.890) |
| 0.90 | 1920 (0.930) | 1920 (0.938) |
| 0.95 | 5120 (0.971) | 3584 (0.967) |
| 0.98 | 10240 (0.987) | 8192 (0.989) |
| 0.99 | 20480 (**0.9916**) | 16384 (**0.9938**) |
| Expected score | ≈ 63.1 | ≈ 63.5 |
| Index size / slowest query | 9.2 GB / 1.1 s | 13 GB / 0.5 s |

**The decision:** 24 neighbours is a bit cheaper, but its 0.99 margin is thin (0.0016). Between our two query sets, recall at the top settings differs by about 0.004, so new queries could miss 0.99, which costs about 4 points. 32 neighbours is safer at 0.99 and faster per query. Recommendation: **32**. Both indexes are on disk, so we can still switch after the Phase 0 trial.

---

## 4. How the chosen engine works (HNSW-style graph)
Code: [techniques/hnsw/vec_db.py](techniques/hnsw/vec_db.py). Details and all experiments: [techniques/hnsw/README.md](techniques/hnsw/README.md).

### On disk (one folder per index)
| File | Content |
|---|---|
| `layer0.bin` | one block per vector: its D neighbour IDs (int32) **and their 16-byte PQ codes** |
| `layer1.bin`, `layer2.bin` | smaller upper layers (1/32 and 1/1024 of the points), used to find a good starting point |
| `top.bin` | the ~610 top-level points with their codes |
| `codebook.bin` | PQ codebooks (64 KB) |
| `meta.bin` | 4 integers: M, D0, D1, number of layers |

Storing each neighbour's code inside the block is the key trick. One step of the search is **one small read** (D×20 bytes) plus D cheap comparisons, instead of D random reads of 256-byte vectors.

### One query (`retrieve_one(query, ef)`)
1. Read the codebook and build a 16×256 lookup table for the query.
2. Score the top list, then walk greedily down the upper layers to an entry point.
3. **Beam search on layer 0:** keep the best `ef` nodes found so far. Repeatedly expand the best not-yet-expanded ones: read their blocks (in parallel) and score their neighbours with the PQ table. Stop when every node in the list has been expanded.
4. Take the best `R = 0.5·ef` (max 4000) and re-score them **exactly** with their float32 rows from the DB file. Ties go to the lowest ID.

### The knob
**`ef` = beam width**: how many candidate nodes the search keeps. Larger `ef` explores more of the graph, giving higher recall at higher cost. It is a real, meaningful quantity, as the rules require.

### How the rules are respected
- `__init__` stores only two path strings. Every file is opened and read inside `retrieve_one`, and nothing is kept between queries. The harness checks this automatically (no-cache audit).
- Every read goes through `QueryIO` (`techniques/common/counted_io.py`), which adds the bytes actually read. Every comparison is reported through `io.dist()`.
- Memory per query is about 23 MB (mostly the "visited" flag array). The 3 s limit holds: the slowest query measured was ≤ 1.1 s.
- Only NumPy/SciPy and the standard library are used. `torch` appears only in `tools/ground_truth.py`, our offline measuring tool, never in the index.

### Build (`_build_index`)
1. Train PQ and encode all rows.
2. Pick the layer members.
3. For each layer:
   - find each point's candidate neighbours exactly inside its 3 nearest k-means clusters
   - prune them for diversity (HNSW/Vamana rule)
   - add reverse links and prune again
4. Write the blocks.

20M build: about 1 h 50 min, 5.2 GB peak.

---

## 5. File map

### Code (tracked in git)
| Path | What it is |
|---|---|
| `vec_db.py` | **template still** (brute force). The final code goes here. |
| `adb_project_generate_dataset.py` | course script that builds the data |
| `tools/check_norms.py` | checks vector lengths (all 1.0) |
| `tools/ground_truth.py` | exact top-10 for a query file (GPU, offline) → `truth_*.npy` |
| `tools/make_subset.py` | random subset DB (5M, 200k) |
| `techniques/common/counted_io.py` | per-query reading + counting (`QueryIO`), exact re-rank, parallel block reads |
| `techniques/common/kmeans.py`, `pq.py` | k-means and product quantization (NumPy only) |
| `techniques/common/evaluate.py` | **the measuring harness**: recall, cost, score, time, memory, no-cache audit → JSON |
| `techniques/hnsw/` | ⭐ the chosen technique (`vec_db.py`, `README.md`, `results/`) |
| `techniques/ivf_pq/`, `mstg/`, `lsh/` | the three techniques that lost (kept as evidence for the design doc) |
| `techniques/compare.py` | builds `COMPARISON.md` and the recall-vs-cost chart |
| `techniques/COMPARISON.md`, `comparison_recall_cost.png` | 5M comparison report |

### Results (`techniques/<name>/results/*.json`)
One JSON per run: `<db>_<query set>[_<tag>].json`.

| Tag | Meaning |
|---|---|
| no tag | the main run |
| `final` | 20M, 24 neighbours, parallel reads |
| `d32` | 20M, 32 neighbours |
| `m16d24`, `m16d32`, `m8d32` | 5M size experiments |
| `mini*`, `timing*`, `cold*`, `rtest`, `batch` | small diagnostic runs |

### Data (ignored by git, large)
| File | Size | Notes |
|---|---|---|
| `OpenSubtitles_en_20M_emb_64.dat` | 4.8 GB | **the database** |
| `OpenSubtitles_en_20M_sorted.txt` | 0.8 GB | sentence text of each row |
| `test_1234_500*`, `test_777_500*` | small | our two query sets (text + vectors) |
| `truth_*.npy` | small | ground truth: no prefix = 20M, `5M_` = 5M subset, `200k_` = mini |
| `subset_5M_emb_64.dat`, `mini_200k_emb_64.dat` | 1.2 GB / 49 MB | subsets used for experiments |
| `en.txt.gz` (2.9 GB), `en.txt` (10 GB) | | raw source. `en.txt` is the unzipped copy, not needed by the script |

### Index folders (ignored by git, regenerable)
| Folder | Size | Keep? |
|---|---|---|
| `OpenSubtitles_en_20M_hnsw_d32_index` | 13 GB | **keep**: 20M, 32 neighbours (recommended) |
| `OpenSubtitles_en_20M_emb_64_hnsw_index` | 9.2 GB | **keep**: 20M, 24 neighbours (alternative) |
| `subset_5M_*_index` (7 folders) | ~11 GB | experiments only; can delete |
| `mini_200k_*_index` (5 folders) | ~0.25 GB | tests only; can delete |

---

## 6. How to re-run things
All commands run from the project folder. Use the full Python path: on this laptop, plain `python` opens the Microsoft Store.

```bash
PY="C:/Users/nb/AppData/Local/Python/bin/python.exe"

# measure an existing index (no rebuild) on both query sets
$PY -m techniques.common.evaluate --tech hnsw --db OpenSubtitles_en_20M_emb_64.dat \
    --index-path OpenSubtitles_en_20M_hnsw_d32_index --param D0=32 \
    --knobs 480,640,960,1920,3584,8192,16384

# quick test on the mini DB (seconds)
$PY -m techniques.common.evaluate --tech hnsw --db mini_200k_emb_64.dat \
    --truth-prefix 200k_ --knobs 640,1280 --build --param SAMPLE=200000 \
    --index-path mini_test_index

# rebuild the 5M comparison report
$PY -m techniques.compare
```

`--param NAME=VALUE` overrides a setting at the top of the technique's `vec_db.py` (for example `D0=32`). `--build` builds the index first.

---

## 7. What is left to do
1. **Decide 24 vs 32 neighbours** (recommended: 32).
2. **Make the submission version.** Copy `techniques/hnsw/vec_db.py` (plus `counted_io`, `pq` and `kmeans`) into the root `vec_db.py` as one self-contained file.
   - Set its defaults to the chosen version.
   - Make the default index folder name match what will be uploaded, because the evaluator passes only the database path.
3. **Hand-check the counters** for 2–3 queries: recompute the bytes from the blocks visited and compare with what the code reports. The TA will check these.
4. **Run the final check** with the submission file: the 7 knob values on both query sets, time < 3 s, memory < 200 MB, audit passes.
5. **Design document (PDF)**, sections 1–8 of the spec. Most content already exists in `techniques/COMPARISON.md`, `techniques/hnsw/README.md` and this guide.
6. **Upload the index** to Google Drive, then the Phase 0 trial (week 10) and the final submission (week 12).

---

## 8. Glossary
| Term | Meaning |
|---|---|
| **Recall@10** | share of the true top-10 that our answer contains (averaged over queries) |
| **Ground truth** | the exact top-10, computed once by brute force, used to measure recall |
| **PQ (product quantization)** | compresses a 64-number vector into 16 bytes; a lookup table gives approximate similarities very cheaply |
| **HNSW** | Hierarchical Navigable Small World: a layered graph where each point links to nearby points; search walks toward the query |
| **ef** | beam width of the graph search; our knob |
| **Degree (D0)** | number of neighbours stored per point in the main layer (24 or 32) |
| **Re-rank** | final exact scoring of the shortlist with full float32 vectors |
| **Cold cache** | index not yet in RAM, so reads hit the SSD (the slow case for the 3 s limit) |
