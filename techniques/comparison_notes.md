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
