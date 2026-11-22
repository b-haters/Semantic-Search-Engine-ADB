# Semantic Search Engine: on-disk HNSW-style index (ADB 2026)

Top-10 cosine search over 20,000,000 × 64-dim float32 embeddings, using an on-disk layered graph whose nodes store their neighbours' 16-byte PQ codes.
- **Code:** everything that runs is in [`vec_db.py`](vec_db.py), using only NumPy, SciPy and the standard library.
- **Design document:** [`docs/Design_Document.pdf`](docs/Design_Document.pdf).

## 1. Requirements
- Python 3 with NumPy and SciPy:
  ```
  pip install numpy scipy
  ```
- Tested with Python 3.14, NumPy 2.5 and SciPy 1.18, on an SSD.

## 2. Index files

It is one folder of 6 files, 13,008,905,796 bytes in total:

| File | Size (bytes) | Content |
|---|---|---|
| `layer0.bin` | 12,800,000,000 | one 640-byte block per vector: 32 neighbour ids + their 32 PQ codes |
| `layer1.bin` | 202,500,000 | upper graph layer (625,000 nodes, 324-byte blocks) |
| `layer2.bin` | 6,328,044 | upper graph layer (19,531 nodes) |
| `codebook.bin` | 65,536 | PQ codebooks |
| `top.bin` | 12,200 | 610 entry points (id + PQ code) |
| `meta.bin` | 16 | index shape: `[16, 32, 16, 3]` |

### Where to put the folder (important)
The evaluator passes only `database_file_path`. The code then looks for the index **in the same folder as the database file**, in a folder named after it:

```
<some folder>/
├── OpenSubtitles_en_20M_emb_64.dat              ← the database
└── OpenSubtitles_en_20M_emb_64_hnsw_index/      ← the downloaded index folder
    ├── meta.bin  codebook.bin  top.bin
    └── layer0.bin  layer1.bin  layer2.bin
```

If your database file has another name, rename the folder to `<database file name without .dat>_hnsw_index`.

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
- **Larger `ef`:** the search explores more of the graph and re-ranks more candidates exactly, R = clamp(ef/2, 50, 4000). Recall goes up, and so does cost.

**Our 7 values: 480, 640, 960, 1920, 3584, 8192, 16384**

## 4. Our results (20M database, 500 queries per set)
| ef | recall (set 1234 / 777) | cost per query (1234 / 777) | mean time (both sets) | slowest query (both sets) |
|---|---|---|---|---|
| 480 | 0.8144 / 0.8232 | 5.90e5 / 5.83e5 | 64 ms | 0.25 s |
| 640 | 0.8450 / 0.8582 | 7.39e5 / 7.34e5 | 72 ms | 0.25 s |
| 960 | 0.8904 / 0.8972 | 1.03e6 / 1.03e6 | 95 ms | 0.73 s |
| 1920 | 0.9380 / 0.9444 | 1.91e6 / 1.90e6 | 122 ms | 0.58 s |
| 3584 | 0.9674 / 0.9730 | 3.43e6 / 3.42e6 | 186 ms | 0.66 s |
| 8192 | 0.9886 / 0.9940 | 7.60e6 / 7.57e6 | 318 ms | 0.98 s |
| 16384 | 0.9938 / 0.9952 | 1.33e7 / 1.33e7 | 573 ms | 1.79 s |

- **Score:** 63.40 on query set 1234 and 62.81 on query set 777. Every recall target is reached on both sets.
- **Memory during retrieval:** at most 23.3 MB traced, 84 MB for the whole process (limit 200 MB).
- **Time:** slowest query 1.8 s, measured with the operating system's file cache cleared (limit 3 s).

## 5. Counters
`retrieve_one` returns `bytes_read` and `dist_bytes` for one query.

| Comparison | Data type | Bytes per comparison |
|---|---|---|
| question piece × PQ code word (lookup table, 4,096 per query) | float32, 4 dims | 16 |
| question × PQ code (top list, upper layers, layer 0) | uint8 code, M = 16 | 16 |
| exact re-rank of a candidate | float32, 64 dims | 256 |

- **bytes_read:** counts every byte returned by every read of every file, inside `retrieve_one`, for every query.
- **No caching:** `__init__` stores only two path strings.

[`tools/check_counters.py`](tools/check_counters.py) checks the counters independently. It counts the actual file reads and similarity calls and compares them with the returned counters. Its 20M output is in [`techniques/reference/check_counters_20M.txt`](techniques/reference/check_counters_20M.txt).

## 6. Building the index (optional)
```python
VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=True)
```
This writes `OpenSubtitles_en_20M_emb_64_hnsw_index/` next to the database.
- **Measured:** 1 h 46 min, with peak Python memory of about 5.2 GB, on a 12-thread laptop with an SSD.
- **Quick self-test:** `python vec_db.py` builds and searches a small random database.

## 7. Repository map
| Path | What it is |
|---|---|
| `vec_db.py` | **the submission**: index build + search |
| `docs/` | design document (PDF and its source), figures, project guide, the specification |
| `techniques/` | the four techniques we compared on a 5M subset (IVF-PQ, LSH, MSTG, HNSW), the shared evaluation harness, results, `COMPARISON.md` |
| `tools/` | dataset subset, ground truth, norm check, counter check, cost breakdown, beam-search trace |
| `adb_project_generate_dataset.py` | builds the 20M database and the test queries |
| `UI/` | local web page: type a sentence and compare our results with the exact answer |
| `explain_animation/` | animated, step-by-step explanation of how the index is built and searched, plus a real cost breakdown |
