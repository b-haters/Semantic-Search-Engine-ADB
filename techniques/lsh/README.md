# Multi-probe LSH (random hyperplanes / SimHash)

**Idea.** 16 hash tables, each with 16 random hyperplanes (65,536 buckets).
- A query probes its own bucket in every table, then the buckets reached by flipping its least-confident bits (multi-probe). The 10 weakest bits are used, up to 3 flipped at once.
- The candidate union is scored with 16-byte PQ codes (random reads by id), then re-ranked exactly.

**Knob:** `probes` = buckets probed per table (1 … 176). Re-rank `R = clamp(50·probes, 100, 4000)`.

**5M results:** score 68.57 / 67.38 (seeds 1234 / 777), the worst of the four.
- Build: 2.3 min, 2.8 GB.
- Index: 390 MB.
- Query: ≤ 1.3 s.

**Lessons**
- Random hyperplanes ignore how the data is distributed, so true neighbours fall into different buckets often. Many probes and tables are needed.
- Each candidate costs a random 16-byte code read plus 4 bytes of id per table hit (duplicates across tables are read again).
- Its parameters (L, KBITS) were not tuned, but the gap to the others is large.
