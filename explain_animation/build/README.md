# Explain animation, part 1: how the index is built

An animated page that explains `_build_index` in `vec_db.py` in simple words.
- **No server or install needed:** double-click `index.html` to open it in a browser.
- **Navigation:** use **Next** / **Back** or the arrow keys, or **Play all**.
- **Direct link to a step:** add `?step=N` to the address, for example `index.html?step=7`.
- **Part 2:** `../retrieve/index.html` shows how a question uses the finished index.

A side panel shows the index folder. Each file appears when the step that writes it runs, with its real size.

## The 12 steps
| # | Step | What you see | Code in `vec_db.py` |
|---|---|---|---|
| 1 | Start: the database file | the sentences as dots; the index folder is empty | `np.memmap` of the database |
| 2 | Learn the code words | k-means on a sample, one run per group (x, then y), round by round; `codebook.bin` is written | `_pq_train`, `_kmeans` |
| 3 | Give every dot its code | one dot's code, then every dot moves to its code | `_pq_encode` |
| 4 | Pick the highway dots | 1 in 8 dots move up, then 1 in 8 again, giving the starting points | layer membership loop |
| 5 | Split the dots into groups | k-means on whole positions: centres (✕) and group outlines, round by round | `_forward_edges` (k-means + `_assign`) |
| 6 | Find each dot's candidates | one dot searches its 3 closest groups and keeps the 14 closest | `_forward_edges` (exact k-NN) |
| 7 | Keep roads that go different ways | candidates kept, skipped (with the reason) or refilled | `_prune` |
| 8 | Make the roads two-way | incoming roads are added, then everything is pruned again | `_reverse_and_prune` |
| 9 | Pack layer 0 into blocks on disk | one dot's block as bytes, and the whole file in dot order | writing `layer0_0.bin`, `layer0_1.bin` and `codes.bin` |
| 10 | Highways: the same recipe, smaller | highway roads, the starting points; `layer1.bin`, `layer2.bin`, `top.bin` and `meta.bin` are written | `_build_graph` on upper layers, `top.bin`, `meta.bin` |
| 11 | Explore: click any dot | **interactive**: any dot's groups, candidates, incoming roads and final roads | |
| 12 | The whole build at real size | the measured time of each part of the 20M build (7,969 s) | |

## Is the animation real?
Yes. `model.js` is a small JavaScript version of the build, with the same steps in the same order:
- k-means code words on a sample;
- random layers;
- k-means groups;
- exact candidates from each dot's 3 closest groups;
- diversity pruning with α = 1.2 and refill;
- reverse roads (at most D incoming), then pruning again.

It runs on a 2D map instead of 64 dimensions, so every step can be drawn. Each step's box "In the real project" gives the real numbers. The times come from the real build log (`techniques/hnsw/results_20M_d32_log.txt`).

| Real build | This toy |
|---|---|
| 20,000,000 sentences, 64 numbers each | 700 dots, 2 numbers each (x, y); the same dots as part 2 |
| 16 groups of 4 numbers, 256 code words each | 2 groups (x, y), 16 code words each |
| code words learned on 1,000,000 rows | on 300 dots |
| 1 in 32 dots per upper layer, stop at ≤ 2,000 | 1 in 8, stop at ≤ 16 |
| groups of about 1,200 | groups of about 50 |
| 40 candidates → 32 roads; 16 on highways | 14 candidates → 6 roads; 4 on highways |
| 2 highway layers | 1 highway layer |

The toy measures distance on the flat map. The real code uses dot products of unit vectors; for unit vectors the two give the same order and the same pruning rule.

## Files
| File | What it is |
|---|---|
| `index.html` | page layout and styles |
| `app.js` | the 12 animated scenes and navigation |
| `model.js` | the toy build. It also runs in Node: `node -e "require('./model.js'); const M = BuildToy.build(); console.log(M.layers.map(l => l.length))"` |
