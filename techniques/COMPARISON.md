# Technique comparison (5M-row subset)

Four index designs were implemented with the same rules as the final submission:
- the same `VecDB` interface, with `retrieve()` unchanged
- every file is re-read inside each `retrieve_one()` call
- all counting goes through one shared helper (`common/counted_io.py`)
- the same PQ code size (M = 16 bytes) and the same exact float64 re-rank from the raw database

Each design was swept over 9–11 knob values on two independent sets of 500 queries (seeds 1234 and 777). The 5M subset is a random, seeded sample of the 20M database.

## Result in one line
The **HNSW-style graph** scores about **60.2**, more than 5 points better than IVF-PQ (65.5), MSTG (66.6) and LSH (68.0). That means about **3–4× lower cost at every recall target**. It reaches 0.99 at about 4.7e6 per query, where IVF-PQ needs 1.8e7.

## Why each technique lands where it does
| Technique | What one query pays for | Consequence |
|---|---|---|
| HNSW-style graph | ~one 640-byte block per expanded node (its 32 neighbours' ids + PQ codes), 32 PQ comparisons per hop | Each hop moves *towards* the query, so the work grows slowly with the target. Cheapest everywhere. |
| IVF-PQ | every code in every probed leaf (~1,200 per leaf) | Most scanned codes are far from the query. Cost grows roughly linearly with nprobe. |
| MSTG | same scan as IVF-PQ + graph routing, but 37% of rows are stored twice | Cheaper than IVF-PQ at low recall (better routing, smaller leaves). More expensive at ≥ 0.98, because replicas inflate the scan. |
| LSH | many buckets per table, candidates read by random access | Random hyperplanes ignore the data distribution, so many probes are needed. Worst everywhere. |

## Risks before choosing HNSW for 20M
Cost is not the whole story. The HNSW numbers come with engineering costs that grow with the database:

| Item | 5M (measured) | 20M (expected) | Limit / concern |
|---|---|---|---|
| Build peak memory | 8.2 GB | ~30 GB with the current in-memory build | Laptop has 16 GB. The build must be rewritten to work in chunks on disk. |
| Index size | 3.1 GB | ~12 GB (or ~7.7 GB with 8-byte codes) | Upload to Google Drive, disk space |
| Max query time at the 0.99 point | 2.0 s (ef = 5120) | likely higher: a bigger graph needs a larger ef | **3 s hard limit.** The Python search loop has to be vectorised (expand several nodes per step). |
| Build time | 19 min | ~1.5–2 h | acceptable |

IVF-PQ is the safe alternative:
- 3-minute build, under 1 GB of memory, a ~0.4 GB index at 20M
- ≤ 0.2 s per query
- cost that follows a simple formula

But it scores about 5 points worse. At 20M its cost also grows roughly linearly with the database size, while a graph's grows much more slowly, so the gap is likely to widen.

## Fairness notes
- Every technique uses default parameters chosen before any results were seen. None was tuned afterwards.
  - MSTG's replication threshold (37% replicated) and LSH's table/bit counts are clearly not optimal.
  - Tuning would narrow the gaps somewhat, but a 5-point gap is a 3× cost difference, larger than tuning usually recovers.
- Scores use every knob value tried. The final submission picks 7 values, so the real score can only be equal or slightly worse.
- Absolute costs at 20M will be higher for every technique. Here only the ranking matters.

## Generated results

Database: `subset_5M`; 500 queries per set; score = mean over the 7 targets of 10·log10(cheapest cost reaching the target), penalty 7.12e9 (lower is better). Every knob value tried counts as a candidate run, so this is the best score the sweep allows.

![recall vs cost](comparison_recall_cost.png)

### Score

| Technique | score (1234) | score (777) | mean |
|---|---|---|---|
| IVF-PQ | 65.67 | 65.37 | **65.52** |
| MSTG | 66.90 | 66.32 | **66.61** |
| HNSW-style graph | 60.44 | 60.01 | **60.22** |
| LSH | 68.57 | 67.38 | **67.97** |

### Cheapest cost per target (queries 1234) — cost (knob)

| Technique | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 | 0.98 | 0.99 |
|---|---|---|---|---|---|---|---|
| IVF-PQ | 1.49e+06 (32) | 1.49e+06 (32) | 1.49e+06 (32) | 2.86e+06 (64) | 5.62e+06 (128) | 9.69e+06 (256) | 1.78e+07 (512) |
| MSTG | 1.06e+06 (32) | 1.91e+06 (64) | 1.91e+06 (64) | 3.60e+06 (128) | 7.01e+06 (256) | 2.64e+07 (1024) | 2.64e+07 (1024) |
| HNSW-style graph | 3.98e+05 (320) | 3.98e+05 (320) | 6.81e+05 (640) | 6.81e+05 (640) | 1.25e+06 (1280) | 4.68e+06 (5120) | 4.68e+06 (5120) |
| LSH | 2.25e+06 (8) | 3.94e+06 (16) | 3.94e+06 (16) | 6.87e+06 (32) | 1.18e+07 (64) | 1.88e+07 (128) | 1.88e+07 (128) |

### Cheapest cost per target (queries 777) — cost (knob)

| Technique | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 | 0.98 | 0.99 |
|---|---|---|---|---|---|---|---|
| IVF-PQ | 8.37e+05 (16) | 1.52e+06 (32) | 1.52e+06 (32) | 2.92e+06 (64) | 5.71e+06 (128) | 9.83e+06 (256) | 1.80e+07 (512) |
| MSTG | 6.59e+05 (16) | 1.08e+06 (32) | 1.95e+06 (64) | 3.70e+06 (128) | 7.17e+06 (256) | 2.68e+07 (1024) | 2.68e+07 (1024) |
| HNSW-style graph | 3.96e+05 (320) | 3.96e+05 (320) | 6.80e+05 (640) | 6.80e+05 (640) | 1.25e+06 (1280) | 2.39e+06 (2560) | 4.68e+06 (5120) |
| LSH | 2.32e+06 (8) | 2.32e+06 (8) | 4.07e+06 (16) | 4.07e+06 (16) | 7.07e+06 (32) | 1.21e+07 (64) | 1.94e+07 (128) |

### Build, size, speed, memory, rules

| Technique | build time | build peak (traced) | index size | max query time | max query memory (traced) | no-cache audit |
|---|---|---|---|---|---|---|
| IVF-PQ | 3.0 min | 907 MB | 96 MB | 197 ms | 50.0 MB | pass |
| MSTG | 7.4 min | 1,427 MB | 134 MB | 472 ms | 40.2 MB | pass |
| HNSW-style graph | 19.2 min | 8,203 MB | 3,102 MB | 1,981 ms | 9.6 MB | pass |
| LSH | 2.3 min | 2,823 MB | 390 MB | 1,255 ms | 80.6 MB | pass |

### All runs (queries 1234)

| Technique | knob | recall | cost | bytes_read | dist_bytes | mean ms | max ms |
|---|---|---|---|---|---|---|---|
| IVF-PQ | 1 | 0.4118 | 2.77e+05 | 2.00e+05 | 1.97e+05 | 2 | 27 |
| IVF-PQ | 2 | 0.5130 | 3.09e+05 | 2.23e+05 | 2.20e+05 | 2 | 3 |
| IVF-PQ | 4 | 0.5904 | 3.72e+05 | 2.68e+05 | 2.65e+05 | 2 | 3 |
| IVF-PQ | 8 | 0.6384 | 4.93e+05 | 3.55e+05 | 3.53e+05 | 2 | 3 |
| IVF-PQ | 16 | 0.7480 | 8.25e+05 | 5.95e+05 | 5.90e+05 | 3 | 4 |
| IVF-PQ | 32 | 0.8516 | 1.49e+06 | 1.08e+06 | 1.07e+06 | 5 | 7 |
| IVF-PQ | 64 | 0.9198 | 2.86e+06 | 2.06e+06 | 2.04e+06 | 9 | 15 |
| IVF-PQ | 128 | 0.9628 | 5.62e+06 | 4.05e+06 | 4.02e+06 | 18 | 34 |
| IVF-PQ | 256 | 0.9826 | 9.69e+06 | 6.98e+06 | 6.94e+06 | 53 | 83 |
| IVF-PQ | 512 | 0.9946 | 1.78e+07 | 1.28e+07 | 1.28e+07 | 71 | 90 |
| IVF-PQ | 1024 | 0.9994 | 3.39e+07 | 2.44e+07 | 2.43e+07 | 130 | 153 |
| MSTG | 1 | 0.4448 | 2.69e+05 | 1.94e+05 | 1.93e+05 | 3 | 48 |
| MSTG | 2 | 0.5462 | 2.96e+05 | 2.13e+05 | 2.12e+05 | 3 | 13 |
| MSTG | 4 | 0.6258 | 3.47e+05 | 2.50e+05 | 2.49e+05 | 3 | 11 |
| MSTG | 8 | 0.6896 | 4.47e+05 | 3.22e+05 | 3.20e+05 | 4 | 15 |
| MSTG | 16 | 0.7474 | 6.49e+05 | 4.67e+05 | 4.65e+05 | 5 | 21 |
| MSTG | 32 | 0.7994 | 1.06e+06 | 7.64e+05 | 7.60e+05 | 6 | 20 |
| MSTG | 64 | 0.8666 | 1.91e+06 | 1.37e+06 | 1.36e+06 | 10 | 31 |
| MSTG | 128 | 0.9110 | 3.60e+06 | 2.59e+06 | 2.57e+06 | 18 | 51 |
| MSTG | 256 | 0.9532 | 7.01e+06 | 5.05e+06 | 5.01e+06 | 33 | 85 |
| MSTG | 512 | 0.9762 | 1.36e+07 | 9.76e+06 | 9.69e+06 | 62 | 126 |
| MSTG | 1024 | 0.9922 | 2.64e+07 | 1.90e+07 | 1.89e+07 | 121 | 472 |
| HNSW-style graph | 10 | 0.1876 | 1.13e+05 | 8.30e+04 | 7.74e+04 | 6 | 77 |
| HNSW-style graph | 20 | 0.3534 | 1.27e+05 | 9.42e+04 | 8.37e+04 | 6 | 12 |
| HNSW-style graph | 40 | 0.5122 | 1.51e+05 | 1.14e+05 | 9.45e+04 | 8 | 18 |
| HNSW-style graph | 80 | 0.6230 | 1.87e+05 | 1.45e+05 | 1.07e+05 | 11 | 21 |
| HNSW-style graph | 160 | 0.7328 | 2.57e+05 | 2.05e+05 | 1.32e+05 | 17 | 34 |
| HNSW-style graph | 320 | 0.8326 | 3.98e+05 | 3.26e+05 | 1.84e+05 | 29 | 57 |
| HNSW-style graph | 640 | 0.9150 | 6.81e+05 | 5.69e+05 | 2.88e+05 | 49 | 81 |
| HNSW-style graph | 1280 | 0.9574 | 1.25e+06 | 1.06e+06 | 4.96e+05 | 95 | 222 |
| HNSW-style graph | 2560 | 0.9788 | 2.39e+06 | 2.04e+06 | 9.12e+05 | 179 | 422 |
| HNSW-style graph | 5120 | 0.9912 | 4.68e+06 | 4.00e+06 | 1.73e+06 | 732 | 1446 |
| LSH | 1 | 0.3910 | 5.00e+05 | 3.72e+05 | 3.28e+05 | 24 | 200 |
| LSH | 2 | 0.5182 | 7.66e+05 | 5.75e+05 | 4.89e+05 | 30 | 64 |
| LSH | 4 | 0.6518 | 1.29e+06 | 9.70e+05 | 8.08e+05 | 40 | 85 |
| LSH | 8 | 0.7720 | 2.25e+06 | 1.70e+06 | 1.40e+06 | 54 | 186 |
| LSH | 16 | 0.8804 | 3.94e+06 | 2.99e+06 | 2.42e+06 | 78 | 216 |
| LSH | 32 | 0.9438 | 6.87e+06 | 5.23e+06 | 4.20e+06 | 123 | 375 |
| LSH | 64 | 0.9776 | 1.18e+07 | 8.97e+06 | 7.14e+06 | 207 | 626 |
| LSH | 128 | 0.9928 | 1.88e+07 | 1.44e+07 | 1.12e+07 | 353 | 868 |
| LSH | 176 | 0.9956 | 2.26e+07 | 1.74e+07 | 1.34e+07 | 443 | 991 |

### All runs (queries 777)

| Technique | knob | recall | cost | bytes_read | dist_bytes | mean ms | max ms |
|---|---|---|---|---|---|---|---|
| IVF-PQ | 1 | 0.4156 | 2.80e+05 | 2.02e+05 | 1.99e+05 | 2 | 2 |
| IVF-PQ | 2 | 0.5102 | 3.11e+05 | 2.24e+05 | 2.22e+05 | 2 | 3 |
| IVF-PQ | 4 | 0.5898 | 3.74e+05 | 2.69e+05 | 2.67e+05 | 2 | 3 |
| IVF-PQ | 8 | 0.6458 | 4.98e+05 | 3.59e+05 | 3.57e+05 | 2 | 7 |
| IVF-PQ | 16 | 0.7606 | 8.37e+05 | 6.04e+05 | 5.99e+05 | 3 | 5 |
| IVF-PQ | 32 | 0.8550 | 1.52e+06 | 1.10e+06 | 1.09e+06 | 5 | 8 |
| IVF-PQ | 64 | 0.9270 | 2.92e+06 | 2.10e+06 | 2.09e+06 | 9 | 14 |
| IVF-PQ | 128 | 0.9666 | 5.71e+06 | 4.12e+06 | 4.08e+06 | 17 | 23 |
| IVF-PQ | 256 | 0.9828 | 9.83e+06 | 7.08e+06 | 7.04e+06 | 36 | 53 |
| IVF-PQ | 512 | 0.9912 | 1.80e+07 | 1.30e+07 | 1.29e+07 | 87 | 140 |
| IVF-PQ | 1024 | 0.9982 | 3.41e+07 | 2.46e+07 | 2.45e+07 | 142 | 197 |
| MSTG | 1 | 0.4512 | 2.69e+05 | 1.94e+05 | 1.93e+05 | 2 | 5 |
| MSTG | 2 | 0.5470 | 2.97e+05 | 2.14e+05 | 2.13e+05 | 2 | 5 |
| MSTG | 4 | 0.6264 | 3.49e+05 | 2.51e+05 | 2.50e+05 | 2 | 4 |
| MSTG | 8 | 0.6940 | 4.52e+05 | 3.25e+05 | 3.24e+05 | 3 | 6 |
| MSTG | 16 | 0.7566 | 6.59e+05 | 4.75e+05 | 4.73e+05 | 4 | 8 |
| MSTG | 32 | 0.8100 | 1.08e+06 | 7.80e+05 | 7.76e+05 | 5 | 10 |
| MSTG | 64 | 0.8732 | 1.95e+06 | 1.40e+06 | 1.40e+06 | 8 | 12 |
| MSTG | 128 | 0.9096 | 3.70e+06 | 2.66e+06 | 2.65e+06 | 15 | 22 |
| MSTG | 256 | 0.9552 | 7.17e+06 | 5.17e+06 | 5.13e+06 | 30 | 42 |
| MSTG | 512 | 0.9752 | 1.38e+07 | 9.97e+06 | 9.90e+06 | 57 | 76 |
| MSTG | 1024 | 0.9918 | 2.68e+07 | 1.93e+07 | 1.92e+07 | 107 | 136 |
| HNSW-style graph | 10 | 0.2232 | 1.13e+05 | 8.32e+04 | 7.74e+04 | 6 | 10 |
| HNSW-style graph | 20 | 0.3876 | 1.27e+05 | 9.40e+04 | 8.35e+04 | 7 | 15 |
| HNSW-style graph | 40 | 0.5698 | 1.50e+05 | 1.14e+05 | 9.41e+04 | 10 | 25 |
| HNSW-style graph | 80 | 0.6390 | 1.84e+05 | 1.43e+05 | 1.06e+05 | 15 | 32 |
| HNSW-style graph | 160 | 0.7392 | 2.54e+05 | 2.03e+05 | 1.30e+05 | 27 | 66 |
| HNSW-style graph | 320 | 0.8432 | 3.96e+05 | 3.25e+05 | 1.83e+05 | 61 | 210 |
| HNSW-style graph | 640 | 0.9156 | 6.80e+05 | 5.68e+05 | 2.86e+05 | 111 | 186 |
| HNSW-style graph | 1280 | 0.9614 | 1.25e+06 | 1.06e+06 | 4.94e+05 | 199 | 349 |
| HNSW-style graph | 2560 | 0.9872 | 2.39e+06 | 2.04e+06 | 9.09e+05 | 418 | 1981 |
| HNSW-style graph | 5120 | 0.9946 | 4.68e+06 | 4.00e+06 | 1.73e+06 | 660 | 1079 |
| LSH | 1 | 0.4414 | 5.24e+05 | 3.90e+05 | 3.43e+05 | 24 | 50 |
| LSH | 2 | 0.5702 | 8.04e+05 | 6.04e+05 | 5.12e+05 | 31 | 70 |
| LSH | 4 | 0.7094 | 1.35e+06 | 1.02e+06 | 8.44e+05 | 40 | 92 |
| LSH | 8 | 0.8184 | 2.32e+06 | 1.75e+06 | 1.44e+06 | 55 | 153 |
| LSH | 16 | 0.9060 | 4.07e+06 | 3.09e+06 | 2.50e+06 | 79 | 236 |
| LSH | 32 | 0.9588 | 7.07e+06 | 5.38e+06 | 4.32e+06 | 126 | 416 |
| LSH | 64 | 0.9844 | 1.21e+07 | 9.23e+06 | 7.34e+06 | 212 | 640 |
| LSH | 128 | 0.9950 | 1.94e+07 | 1.49e+07 | 1.16e+07 | 378 | 1255 |
| LSH | 176 | 0.9962 | 2.34e+07 | 1.80e+07 | 1.38e+07 | 557 | 1232 |
