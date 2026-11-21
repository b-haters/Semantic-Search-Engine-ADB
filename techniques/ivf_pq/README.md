# IVF-PQ: two-level inverted file + residual PQ + exact re-rank

**Idea.** Group the vectors into 4,096 leaf clusters, reached through 64 top groups of 64 leaves each.
- Each vector is stored as a 16-byte residual PQ code, inside the list of its closest leaf.
- A query scans the codes of the `nprobe` closest leaves, then re-ranks a shortlist exactly with float32 vectors.

**Files:** `top.bin`, `groups.bin` (leaf centroids + offsets per group), `codebook.bin`, `codes.bin` (sorted by leaf), `ids.bin`. Details are in the docstring of [vec_db.py](vec_db.py).

**Knob:** `nprobe` = number of leaf clusters scanned.
- Groups expanded: `b = clamp(ceil(0.5·nprobe), 4, K1)`.
- Re-rank shortlist: `R = clamp(4·nprobe, 100, 4000)`.

**Cost per query** (a = average leaf size):
```
K1·356 + b·K2·(356 + 8) + 91k (codebook + LUT) + nprobe·a·22.25 + R·(4 + 356)
```

**5M results:** score 65.67 / 65.37 (seeds 1234 / 777). Recall 0.99 at nprobe = 512, about 1.8e7.
- Build: 3 min, 0.9 GB.
- Index: 96 MB.
- Query: ≤ 0.2 s, ≤ 50 MB.

**Lessons**
- The scan of PQ codes is ~95% of the cost at high recall, because every code in a probed leaf is paid for, even the far ones.
- Leaf sizes are uneven (113 … 7,261), so some queries scan far more than average.
- Residual PQ with inner product needs only ONE lookup table per query (linearity), so it adds no per-leaf cost.
