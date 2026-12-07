# Semantic Search Engine: Two-Tier Trajectory Vamana + Split-RaBitQ (ADB 2026)

Top-10 cosine search over `20,000,000 × 64` float32 embeddings, using an on-disk **Highway-Preserving Two-Tier Trajectory Vamana (`40+8`)** graph with **Cluster-TSP** ordering (`perm.bin`), **Layer-1 sparse medoid navigation (`L1_nav.bin`)**, and **bilateral 2-round RHT Split-RaBitQ (`12 B + 18 B`)** with **ABS early stopping**.
- **Code:** everything that runs is in [`vec_db.py`](vec_db.py), using only NumPy, SciPy, and the Python standard library (zero `torch` / third-party ANN libraries).
- **20M Experimental Dossier:** [`VAMANA_20M_README.md`](VAMANA_20M_README.md).

## 1. Requirements
- Python 3 with NumPy and SciPy:
  ```bash
  pip install numpy scipy
  ```

## 2. Index files

The submitted index is the folder [`OpenSubtitles_en_20M_emb_64_vamana_index/`](OpenSubtitles_en_20M_emb_64_vamana_index), stored in this repository with **Git LFS**. It holds **9 files** (`3,682,453,644` bytes / `3.43 GiB` total; largest file `1.25 GB` < 2 GB limit):

| File | Size (bytes) | Content |
|---|---:|---|
| `graph_0.bin` | `1,250,000,000` | Layer-0 nodes `0..9,999,999`: 40 packed 25-bit IDs (`28` closest + `12` tail highways) |
| `graph_1.bin` | `1,250,000,000` | Layer-0 nodes `10,000,000..19,999,999`: 40 packed 25-bit IDs |
| `graph_ext1_0.bin` | `250,000,000` | Extension tier nodes `0..9,999,999`: 8 extra neighbors (read only when `k >= 1100`) |
| `graph_ext1_1.bin` | `250,000,000` | Extension tier nodes `10,000,000..19,999,999`: 8 extra neighbors (`k >= 1100`) |
| `codes_1b.bin` | `240,000,000` | Stage-1 1-bit bilateral RHT RaBitQ codes (`12 B/vec`: `8 B` signs + `fp16` `f_add, f_res1`) |
| `codes_ex2b.bin` | `360,000,000` | Stage-2 2-bit LSB extension codes (`18 B/vec`, read only for `f_error`-gated survivors) |
| `perm.bin` | `80,000,000` | `uint32` mapping internal Cluster-TSP ID → original database row ID (deferred until rerank) |
| `L1_nav.bin` | `2,453,272` | Layer-1 degree-12 Vamana graph over `13,333` cluster medoids (`184 B/record`) |
| `meta.bin` | `372` | Header, global mean `mu`, 2-round RHT signs and permutation |

### Downloading it
```bash
git lfs install
git clone -b vamana-t40-8-20m https://github.com/MarioRaafat/Semantic-Search-Engine-ADB.git
```
Cloning with Git LFS installed downloads the index files automatically (`3.43 GiB`). If the folder contains small pointer files instead, run `git lfs pull` inside the repository.

### Where to put the folder (important)
The evaluator passes only `database_file_path` (with `index_file_path=None`). `vec_db.py` automatically resolves the index folder in the same directory as `<database file name without .dat>_vamana_index`:

```text
<repo root>/
├── OpenSubtitles_en_20M_emb_64.dat                ← the database (5.12 GB)
└── OpenSubtitles_en_20M_emb_64_vamana_index/      ← default index folder
    ├── meta.bin  L1_nav.bin  perm.bin  codes_1b.bin  codes_ex2b.bin
    └── graph_0.bin  graph_1.bin  graph_ext1_0.bin  graph_ext1_1.bin
```

If your database file has another name, rename the folder to `<database file name without .dat>_vamana_index`.

## 3. Running a search
```python
import numpy as np
from vec_db import VecDB

db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)   # reads nothing
queries = np.fromfile("queries_emb_64.dat", dtype=np.float32).reshape(-1, 64)
results, bytes_read, dist_bytes = db.retrieve(queries, 1800)                     # 2nd parameter = knob
```

Use `new_db=False` with the downloaded index.

**Submitted 7 knobs: `90, 130, 210, 440, 1100, 1300, 1650`**

## 4. Verified Results (20M database, 200 queries per set)

| Knob | Recall (`test_1234` / `test_777`) | Cost/q (`test_1234` / `test_777`) | Mean Latency (`test_1234` / `test_777`) | Max Latency (`test_1234` / `test_777`) |
|---:|---|---|---|---:|
| `75` | `0.7655` / `0.8080` | `74,372` / `66,238` | `73 ms` / `65 ms` | `0.14 s` / `0.15 s` |
| `100` | `0.8250` / `0.8515` | `90,404` / `79,998` | `76 ms` / `70 ms` | `0.16 s` / `0.20 s` |
| `145` | `0.8680` / `0.8860` | `123,169` / `110,493` | `90 ms` / `80 ms` | `0.20 s` / `0.17 s` |
| `215` | `0.9090` / `0.9335` | `162,979` / `145,191` | `119 ms` / `105 ms` | `0.22 s` / `0.19 s` |
| `370` | `0.9505` / `0.9785` | `259,480` / `230,980` | `158 ms` / `139 ms` | `0.31 s` / `0.30 s` |
| `920` | `0.9815` / `0.9935` | `568,283` / `507,921` | `371 ms` / `278 ms` | `0.68 s` / `0.51 s` |
| `1800` | `0.9930` / `0.9980` | `1,193,103` / `1,050,714` | `816 ms` / `654 ms` | `1.50 s` / `1.28 s` |

- **7-Target Competition Score:** **`53.39`** on `test_1234` and **`52.12`** on `test_777` (all 7 targets `[0.75..0.99]` passed cleanly).
- **Peak Memory (`k=1800`):** **`4.63 MB`** traced Python heap (`~55 MB` OS RSS, limit `200 MB`).
- **Latency:** every query `< 1.50 s` at `k=1800` (rotated `PAR_THRESH=12` check: `798 ms` mean; limit `3.0 s`).

## 5. Counters & Verification
`retrieve_one` returns exact `bytes_read` and `dist_bytes` per query with **zero cross-query state** (`self` holds only `db_path` and `index_path`).

Verify independently at any time on the TA laptop:
```bash
python tools/check_counters.py --tech root --db OpenSubtitles_en_20M_emb_64.dat --ef 145,1800 --n 2
```

## 6. Repository Map
| Path | What it is |
|---|---|
| `vec_db.py` | **Default submission**: Vamana `t40_8` + Split-RaBitQ query & build engine (`INDEX_SUFFIX = "_vamana_index"`) |
| `OpenSubtitles_en_20M_emb_64_vamana_index/` | **Submitted 20M index** (Git LFS, 9 `.bin` files, `3.43 GiB`) |
| `VAMANA_20M_README.md` | Full 20M build, ablation, and latency optimization dossier |
| `techniques/` | Modular `vamana_lm` reference + earlier comparative studies |
| `tools/` | `check_counters.py`, `eval_20m_t40_8.py`, `ground_truth.py`, `ablation_5m.py`, `data_audit.py` |
| `docs/` | Project specification and design documentation |
