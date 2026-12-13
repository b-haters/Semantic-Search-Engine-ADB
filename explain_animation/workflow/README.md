# Complete workflow animation

Open `index.html` in a browser; no server, install, or external library is needed.

Use **Next**, **Back**, **Play all**, the keyboard arrow keys, or click any workflow box. The animation covers both offline index construction and per-query retrieval for the final Two-Tier Trajectory Vamana + Split-RaBitQ design.

This is an explanatory diagram, not a simulation of the 20-million-vector search. Its reported scale and result figures come from the design document. In particular, the graph search is approximate; exact scoring applies only to candidates that reach the final reranking shortlist.

For closer visuals of what vectors, cluster membership, cluster ordering, graph edges, quantization codes, and a query path look like, open `visuals.html`. Its point locations and example IDs are illustrative rather than actual dataset geometry.

For animated spherical k-means assignments and centroid updates, worked greedy cosine-order calculations, the complete query path, and a measured cost calculation, open `deep-dive.html`. The 2-D construction and query are illustrative; its `k=1250` cost worksheet uses the reported `877,872` bytes-read and `686,828` distance-byte example.
