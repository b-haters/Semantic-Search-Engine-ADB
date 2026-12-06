# Semantic Search Engine: on-disk HNSW-style index (ADB 2026)

Top-10 cosine search over 20,000,000 × 64-dim float32 embeddings, using an on-disk layered graph with 16-byte PQ codes.
- **Code:** everything that runs is in [`vec_db.py`](vec_db.py), using only NumPy, SciPy and the standard library.
- **Design document:** [`docs/Design_Document.pdf`](docs/Design_Document.pdf).

## 1. Requirements
- Python 3 with NumPy and SciPy:
  ```
  pip install numpy scipy
  ```
- Tested with Python 3.14, NumPy 2.5 and SciPy 1.18, on an SSD.

## 2. Index files

The index is the folder [`OpenSubtitles_en_20M_emb_64_hnsw_index/`](OpenSubtitles_en_20M_emb_64_hnsw_index), stored in this repository with **Git LFS**. It holds 8 files, 3,088,905,800 bytes in total; the largest is 1.28 GB.

| File | Size (bytes) | Content |
|---|---|---|
| `layer0_0.bin` | 1,280,000,000 | layer 0, vectors 0 to 9,999,999: one 128-byte block per vector = its 32 neighbour ids |
| `layer0_1.bin` | 1,280,000,000 | layer 0, vectors 10,000,000 to 19,999,999 |
| `codes.bin` | 320,000,000 | the 16-byte PQ code of every vector, stored once |
| `layer1.bin` | 202,500,000 | upper graph layer (625,000 nodes, 324-byte blocks) |
| `layer2.bin` | 6,328,044 | upper graph layer (19,531 nodes) |
| `codebook.bin` | 65,536 | PQ codebooks |
| `top.bin` | 12,200 | 610 entry points (id + PQ code) |
| `meta.bin` | 20 | index shape: `[16, 32, 16, 3, 10000000]` |

### Downloading it
```
git lfs install
git clone https://github.com/MarioRaafat/Semantic-Search-Engine-ADB.git
```
Cloning with Git LFS installed downloads the index files too (about 3.1 GB). If the folder contains small text files instead (LFS pointers), run `git lfs pull` inside the repository.

### Where to put the folder (important)
The evaluator passes only `database_file_path`. The code then looks for the index **in the same folder as the database file**, in a folder named after it:

```
<some folder>/
├── OpenSubtitles_en_20M_emb_64.dat              ← the database
└── OpenSubtitles_en_20M_emb_64_hnsw_index/      ← the index folder
    ├── meta.bin  codebook.bin  top.bin  codes.bin
    └── layer0_0.bin  layer0_1.bin  layer1.bin  layer2.bin
```

The simplest setup is to put the database file in the repository folder, next to the index folder. If your database file has another name, rename the folder to `<database file name without .dat>_hnsw_index`.

## 3. Running a search
```python
import numpy as np
from vec_db import VecDB

db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)   # reads nothing
queries = np.fromfile("queries_emb_64.dat", dtype=np.float32).reshape(-1, 64)
results, bytes_read, dist_bytes = db.retrieve(queries, 3584)                     # 2nd parameter = ef
```

Use `new_db=False` with the downloaded index. `new_db=True` (the template default) rebuilds the index and overwrites the folder.

### The tunable parameter: `ef`
`ef` is the beam width of the graph search: how many candidate vectors the search keeps and expands.
- **Larger `ef`:** the search explores more of the graph and re-ranks more candidates exactly, R = clamp(ef/2, 50, 8000). Recall goes up, and so does cost.

**Our 7 values: 480, 640, 1216, 2432, 5888, 9728, 10752**

They were chosen after the Phase 0 trial run, which uses the same 500 queries as the final evaluation: each value is placed just above its recall target, and two values (9728, 10752) serve 0.99. In Phase 0, ef = 16384 timed out on the evaluation laptop, so the top value is now much lower, and the code uses 6 reader threads (faster than 4). See the design document, sections 5 and 7.1.1.

## 4. Our results (20M database, 500 queries per set, the Phase 0 knob values)
| ef | recall (set 1234 / 777) | cost per query (1234 / 777) | mean time (both sets) | slowest query (both sets) |
|---|---|---|---|---|
| 480 | 0.8200 / 0.8142 | 4.08e5 / 4.06e5 | 94 ms | 0.23 s |
| 640 | 0.8612 / 0.8550 | 4.98e5 / 4.96e5 | 91 ms | 0.17 s |
| 960 | 0.8962 / 0.9004 | 6.77e5 / 6.75e5 | 110 ms | 0.19 s |
| 1920 | 0.9466 / 0.9474 | 1.21e6 / 1.20e6 | 168 ms | 0.27 s |
| 3584 | 0.9724 / 0.9690 | 2.12e6 / 2.11e6 | 269 ms | 0.66 s |
| 8192 | 0.9902 / 0.9904 | 4.62e6 / 4.60e6 | 511 ms | 1.13 s |
| 16384 | 0.9958 / 0.9950 | 7.48e6 / 7.45e6 | 891 ms | 1.85 s |

- **Score:** 60.94 on query set 1234 and 60.56 on query set 777. Every recall target is reached on both sets.
- **Memory during retrieval:** at most 23.3 MB traced, 82 MB for the whole process (limit 200 MB).
- **Time:** slowest query 2.0 s, at ef = 16384, measured with the operating system's file cache cleared (limit 3 s).

## 5. Counters
`retrieve_one` returns `bytes_read` and `dist_bytes` for one query.

| Comparison | Data type | Bytes per comparison |
|---|---|---|
| question piece × PQ code word (lookup table, 4,096 per query) | float32, 4 dims | 16 |
| question × PQ code (top list, upper layers, layer 0) | uint8 code, M = 16 | 16 |
| exact re-rank of a candidate | float32, 64 dims | 256 |

- **bytes_read:** counts every byte returned by every read of every file, inside `retrieve_one`, for every query: layer-0 blocks (128 B), the codes of newly seen neighbours (16 B each), upper-layer blocks, the small files and the re-ranked database rows (256 B).
- **No caching:** `__init__` stores only two path strings.

[`tools/check_counters.py`](tools/check_counters.py) checks the counters independently. It counts the actual file reads and similarity calls and compares them with the returned counters. Its 20M output is in [`techniques/reference/check_counters_20M.txt`](techniques/reference/check_counters_20M.txt).

## 6. Building the index (optional)
```python
VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=True)
```
This writes `OpenSubtitles_en_20M_emb_64_hnsw_index/` next to the database.
- **Measured:** 7,969 s (2 h 13 min), peak traced Python memory 4.9 GB (about 8 GB for the whole process), on a 12-thread laptop with 16 GB RAM and an SSD. The rebuilt files are byte-for-byte identical to the committed index.
- **Quick self-test:** `python vec_db.py` builds and searches a small random database.

## 7. Repository map
| Path | What it is |
|---|---|
| `vec_db.py` | **the submission**: index build + search |
| `OpenSubtitles_en_20M_emb_64_hnsw_index/` | **the submitted index** (Git LFS) |
| `docs/` | design document (PDF and its source), figures, project guide, the specification |
| `techniques/` | the four techniques we compared on a 5M subset (IVF-PQ, LSH, MSTG, HNSW), the shared evaluation harness, results, `COMPARISON.md`; `hnsw_split/` = the measurements of the split index format |
| `tools/` | dataset subset, ground truth, norm check, counter check, cost breakdown, beam-search trace |
| `adb_project_generate_dataset.py` | builds the 20M database and the test queries |
| `UI/` | local web page: type a sentence and compare our results with the exact answer |
| `explain_animation/` | animated, step-by-step explanation of how the index is built and searched, plus a real cost breakdown |
