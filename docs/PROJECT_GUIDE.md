# Project Guide: Semantic Search Engine (ADB 2026)

This file explains, in one place:
- what the project asks for
- everything that was done, and why
- how the final solution works and how its code is organised
- what every file and folder is
- what is still left to do (only submission steps)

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
| HNSW built on full 20M and measured (24 and 32 neighbours) | ✅ done |
| Choose 24 vs 32 neighbours | ✅ **32 chosen** (safer at the 0.99 target) |
| Final code in the root `vec_db.py` | ✅ done: self-contained, default index folder = the 32-neighbour index |
| Port checked against the experiment code | ✅ identical index files and identical results/counters |
| Independent counter check | ✅ `tools/check_counters.py`: counters match exactly |
| Final validation of the submission file on 20M | ✅ done (section 3, step 6) |
| Design document (PDF) | ✅ `docs/Design_Document.pdf` (fill in team names, then re-export) |
| Upload index files to Google Drive | ❌ to do (waits for the course's submission instructions) |
| Phase 0 trial (week 10), final submission (week 12) | ❌ to do |

---

## 3. What was done, step by step

### Step 1: Understand the provided files
- `adb_project_generate_dataset.py` builds the data.
  - It downloads OpenSubtitles, keeps 20M unique sentences (sorted alphabetically) and embeds them with the model `minishlab/potion-base-2M` (64 dims).
  - It can also make a test set of 500 held-out sentences (`--generate-test --test-seed …`).
- `vec_db.py` was the template: a brute-force `VecDB` showing the required interface and counting. It now holds our index.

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

### Step 5: 24 vs 32 neighbours on 20M → 32 chosen
Both versions were built and measured on both query sets, each with its own best 7 knob values:

| | 24 neighbours | **32 neighbours (chosen)** |
|---|---|---|
| 7-knob score (1234 / 777) | 62.96 / 62.20 | 63.40 / 62.81 |
| Recall at the 0.99 point (worse query set) | 0.9916 | **0.9938** |
| Index size / slowest query (sweep, partly warm cache) | 9.2 GB / 1.1 s | 13 GB / 0.5 s (1.8 s fully cold) |

24 neighbours is about 0.5 points cheaper, but it only just clears 0.99. Our two query sets differ by about 0.004 at the top settings, so the TA's queries could miss 0.99, which would cost about 4 points. 32 neighbours has more margin at 0.99. The 24-neighbour index is kept on disk, so we can still switch after Phase 0. The code reads the degree from `meta.bin`, so switching only means renaming folders.

### Step 6: Finalize
1. **Ported** the engine into the root [vec_db.py](vec_db.py) as one self-contained file. It needs only NumPy, SciPy and the standard library, with D0 = 32 as the default.
2. **Checked the port:**
   - Built the 200k mini DB with the root file and with the experiment code: all index files are **byte-for-byte identical**.
   - Queries return identical results and counters.
3. **Renamed the index folders,** so the root code finds the 32-neighbour index by default:
   - `OpenSubtitles_en_20M_emb_64_hnsw_index/` = 32 neighbours (**submitted**)
   - `OpenSubtitles_en_20M_hnsw_d24_index/` = 24 neighbours (alternative)
4. **Independent counter check:** [tools/check_counters.py](tools/check_counters.py) counts every byte the files return and every item the scoring functions score, without trusting our counters. On 20M at ef = 480, 3584 and 16384 the counts match exactly. Output: `techniques/reference/check_counters_20M.txt`.
5. **Final validation** of the root file with the 7 submitted knobs on both query sets, starting from a cold cache. Log: `techniques/reference/final_d32_log.txt`; results: `techniques/reference/results/*_final_d32.json`.

| ef | recall 1234 | recall 777 | cost / query (1234) |
|---|---|---|---|
| 480 | 0.8144 | 0.8232 | 5.90e5 |
| 640 | 0.8450 | 0.8582 | 7.39e5 |
| 960 | 0.8904 | 0.8972 | 1.03e6 |
| 1920 | 0.9380 | 0.9444 | 1.91e6 |
| 3584 | 0.9674 | 0.9730 | 3.43e6 |
| 8192 | 0.9886 | 0.9940 | 7.60e6 |
| 16384 | 0.9938 | 0.9952 | 1.33e7 |

**Score 63.40 (seed 1234) / 62.81 (seed 777).** Every target is reached on both sets, and the no-cache audit passes. Slowest query on a cold cache: 1.8 s at ef = 16384 (limit 3 s). Peak query memory: 23.3 MB traced, 84 MB for the whole process (limit 200 MB). Tests with 16 and 32 reader threads gave no consistent speed-up, so 8 are kept.

6. **Design document:** [docs/Design_Document.pdf](docs/Design_Document.pdf), built from [docs/design_document.html](docs/design_document.html).

---

## 4. How the final engine works (HNSW-style graph)

### On disk (one folder: `<database name without .dat>_hnsw_index`)
| File | Content | Size at 20M |
|---|---|---|
| `layer0.bin` | one 640-byte block per vector: its 32 neighbour IDs (int32) **and their 16-byte PQ codes** | 12.8 GB |
| `layer1.bin`, `layer2.bin` | smaller upper layers (1/32 and 1/1024 of the points), 16 neighbours each, used to find a good starting point | 203 MB, 6 MB |
| `top.bin` | the 610 top-level points with their codes | 12 KB |
| `codebook.bin` | PQ codebooks | 64 KB |
| `meta.bin` | 4 integers: M = 16, D0 = 32, D1 = 16, number of layers = 3 | 16 B |

Storing each neighbour's code inside the block is the key trick. One step of the search is **one small read** (640 bytes) plus 32 cheap comparisons, instead of 32 random reads of 256-byte vectors.

### One query (`retrieve_one(query, ef)`)
1. Read the codebook and build a 16×256 lookup table for the query.
2. Score the top list, then walk greedily down the upper layers to an entry point.
3. **Beam search on layer 0:** keep the best `ef` nodes found so far. Repeatedly expand the best not-yet-expanded ones: read their blocks (in parallel) and score their neighbours with the PQ table. Stop when every node in the list has been expanded.
4. Take the best `R = 0.5·ef` (max 4000) and re-score them **exactly** with their float32 rows from the DB file. Ties go to the lowest ID.

### The knob
**`ef` = beam width**: how many candidate nodes the search keeps. Larger `ef` explores more of the graph, giving higher recall at higher cost. **Submitted values: 480, 640, 960, 1920, 3584, 8192, 16384.**

### How the rules are respected
- `__init__` stores only two path strings. Every file is opened and read inside `retrieve_one`, and nothing is kept between queries.
- Every read goes through `_QueryIO`, which adds the bytes the file actually returned. Every comparison is reported through `io.dist()`. `tools/check_counters.py` proves both match.
- Memory per query is about 23 MB (mostly the "visited" flag array). The 3 s limit holds: the slowest query measured is 1.8 s (cold cache, ef = 16384); ef ≤ 8192 stays below 1 s.
- Only NumPy, SciPy and the standard library are used.

---

## 5. How the submission file `vec_db.py` is organised

| Part | What it does |
|---|---|
| Settings at the top | index shape (`M`, `D0 = 32`, `D1`, `LEVEL_RATIO`, `TOP_MAX`), build settings (`ALPHA`, `KC`, `T`, `CLUSTER_SIZE`, `FWD_MEM`, …), query settings (`BATCH_DIV`, `READ_WORKERS`, `R_FRAC`, …) |
| `_QueryIO` | one per query; `read()` = one contiguous read, `gather()` = many fixed-size records read by 8 threads; counts the bytes returned; `dist()` adds comparisons; closes everything at the end of the query |
| `_pq_lut`, `_pq_scores`, `_exact_scores` | the three similarity functions used by queries (lookup table, code scores, exact float64 scores) |
| `_assign`, `_kmeans`, `_pq_train`, `_pq_encode` | k-means and product quantization, build time only |
| `_prune`, `_forward_edges`, `_reverse_and_prune`, `_build_graph` | graph construction, build time only (explained step by step in the design document, section 3) |
| `VecDB.__init__` | stores the two paths; default index folder = `<db path without .dat>_hnsw_index` |
| `VecDB._build_index` | PQ → codes → layers → one graph per layer → write blocks, top list, meta |
| `VecDB.retrieve_one` | the 4 query steps above |
| `VecDB.retrieve` | provided, unchanged |
| `__main__` | self-test: builds the index on a random 30k database in a temp folder and compares with brute force |

The experiment version, [techniques/hnsw/vec_db.py](techniques/hnsw/vec_db.py), is the same algorithm split across the shared files in `techniques/common/`. Its default is still 24 neighbours, as used in the experiments.

---

## 6. File map

### Code (tracked in git)
| Path | What it is |
|---|---|
| `vec_db.py` | ⭐ **the submission**: self-contained HNSW-style index, 32 neighbours |
| `docs/design_document.html` → `docs/Design_Document.pdf` | ⭐ **the design document** (HTML source + PDF) |
| `docs/make_figures.py`, `docs/build_pdf.py` | regenerate the figures and the PDF |
| `UI/` | demo web page: type a sentence and compare our index's top 10 with the exact top 10 (see `UI/README.md`) |
| `explain_animation/build/` | animated step-by-step explanation of how the index is built; open `index.html` directly, no server needed |
| `explain_animation/retrieve/` | animated step-by-step explanation of how a question is answered (`index.html`), and `cost.html`: one real cost added up part by part |
| `adb_project_generate_dataset.py` | course script that builds the data |
| `tools/check_counters.py` | independent counter check of the submission |
| `tools/check_norms.py` | checks vector lengths (all 1.0) |
| `tools/ground_truth.py` | exact top-10 for a query file (GPU, offline) → `truth_*.npy` |
| `tools/make_subset.py` | random subset DB (5M, 200k) |
| `techniques/common/counted_io.py` | per-query reading + counting (`QueryIO`), exact re-rank, parallel block reads |
| `techniques/common/kmeans.py`, `pq.py` | k-means and product quantization (NumPy only) |
| `techniques/common/evaluate.py` | **the measuring harness**: recall, cost, score, time, memory, no-cache audit → JSON. `--tech reference` measures the root `vec_db.py` |
| `techniques/hnsw/` | the experiment version of the chosen technique (`vec_db.py`, `README.md`, `results/`) |
| `techniques/ivf_pq/`, `mstg/`, `lsh/` | the three techniques that lost (evidence for the design doc) |
| `techniques/reference/` | results of the root `vec_db.py`: final validation and counter check |
| `techniques/compare.py` | builds `COMPARISON.md` and the recall-vs-cost chart |
| `techniques/COMPARISON.md`, `comparison_recall_cost.png` | 5M comparison report |

### Results (`techniques/<name>/results/*.json`)
One JSON per run: `<db>_<query set>[_<tag>].json`.

| Tag | Meaning |
|---|---|
| `final_d32` (in `techniques/reference/`) | **the submission file**, 20M, 7 submitted knobs |
| `d32` | 20M, 32 neighbours, full sweep (experiment code) |
| `final` | 20M, 24 neighbours, parallel reads |
| no tag | the main run |
| `m16d24`, `m16d32`, `m8d32` | 5M size experiments |
| `mini*`, `timing*`, `cold*`, `rtest`, `batch` | small diagnostic runs |

Note: the `index_path` stored inside older JSON files shows the folder names from before the rename in step 6.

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
| `OpenSubtitles_en_20M_emb_64_hnsw_index` | 13 GB | **keep, this is what gets uploaded**: 20M, 32 neighbours |
| `OpenSubtitles_en_20M_hnsw_d24_index` | 9.2 GB | keep until after Phase 0: 20M, 24 neighbours (alternative) |
| `subset_5M_*_index` (7 folders) | ~11 GB | experiments only; can delete |
| `mini_200k_*_index` (5 folders) | ~0.25 GB | tests only; can delete |

---

## 7. How to re-run things
All commands run from the project folder. Use the full Python path: on this laptop, plain `python` opens the Microsoft Store.

```bash
PY="C:/Users/nb/AppData/Local/Python/bin/python.exe"

# final check of the submission file (root vec_db.py, default index folder)
$PY -m techniques.common.evaluate --tech reference --db OpenSubtitles_en_20M_emb_64.dat \
    --knobs 480,640,960,1920,3584,8192,16384 --tag final_d32

# independent counter check (a few queries per knob)
$PY tools/check_counters.py --ef 480,3584,16384 --n 2

# self-test of vec_db.py on a random 30k database (about 15 s)
$PY vec_db.py

# rebuild the 20M index from scratch (~1 h 46 min, ~5.2 GB RAM)
$PY -c "from vec_db import VecDB; VecDB('OpenSubtitles_en_20M_emb_64.dat', new_db=True)"

# design document: figures, then PDF
$PY docs/make_figures.py
$PY docs/build_pdf.py

# demo page: our index vs the exact answer, then open http://localhost:8000
$PY UI/app.py

# rebuild the 5M comparison report
$PY -m techniques.compare
```

---

## 8. What is left to do
1. **Fill in the team names and repository link** at the top of `docs/design_document.html`, then run `docs/build_pdf.py` again.
2. **Commit and push** to the private GitHub repository (nothing has been committed yet for the final steps).
3. **Upload the index folder** `OpenSubtitles_en_20M_emb_64_hnsw_index/` (13 GB) to Google Drive once the course gives the exact instructions.
   - The code looks for the index next to the database, named `<database file without .dat>_hnsw_index`.
   - If the TA's database file has a different name, rename the folder to match, or change `INDEX_SUFFIX` / the default in `VecDB.__init__`.
4. **Phase 0** (week 10): submit the 7 knob values above. If 0.99 is reached with margin, consider switching to the 24-neighbour index (about 0.5 points cheaper). If the 0.95 or 0.98 point misses, raise that ef value.
5. **Final submission** (week 12).

---

## 9. Glossary
| Term | Meaning |
|---|---|
| **Recall@10** | share of the true top-10 that our answer contains (averaged over queries) |
| **Ground truth** | the exact top-10, computed once by brute force, used to measure recall |
| **PQ (product quantization)** | compresses a 64-number vector into 16 bytes; a lookup table gives approximate similarities very cheaply |
| **HNSW** | Hierarchical Navigable Small World: a layered graph where each point links to nearby points; search walks toward the query |
| **ef** | beam width of the graph search; our knob |
| **Degree (D0)** | number of neighbours stored per point in the main layer (32 submitted) |
| **Re-rank** | final exact scoring of the shortlist with full float32 vectors |
| **Cold cache** | index not yet in RAM, so reads hit the SSD (the slow case for the 3 s limit) |
