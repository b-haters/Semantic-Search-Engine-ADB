# MSTG-style multi-scale tree graph

**Idea** (after Multi-Scale Tree Graph indexes):
- a two-scale cluster tree with 8,192 smaller leaves
- a 16-NN **graph over the leaf centroids**, so a query walks to the leaves it needs instead of reading all centroids
- **boundary replication**: a vector is also stored in its 2nd leaf when its two best leaf scores differ by less than DELTA = 0.02

Leaves hold residual PQ codes. A shortlist is re-ranked exactly, as in IVF-PQ.

**Knob:** `nprobe` = leaves scanned. The graph search stops when the best nprobe leaves have all been expanded. Re-rank `R = clamp(4·nprobe, 100, 4000)`; duplicate ids from replicas are removed before re-ranking.

**5M results:** score 66.90 / 66.32 (seeds 1234 / 777).
- Build: 7.4 min, 1.4 GB.
- Index: 134 MB.
- Query: ≤ 0.5 s.

**Lessons**
- It beats IVF-PQ at recall ≤ 0.85: graph routing reads few centroids, and smaller leaves cost less to scan.
- It loses at ≥ 0.98. Replication stored 37% of the rows twice (6.87M codes for 5M rows), and every probed replica is paid for.
- DELTA should be much smaller, or replication should go only to leaves *not* in the same group.
- The kNN graph over centroids is not guaranteed to be strongly connected. On the mini DB a few leaves were never reached even at nprobe > K.
