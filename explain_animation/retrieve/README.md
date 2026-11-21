# Explain UI: how our search works, step by step

An animated page that explains the search engine in simple words.
- **No server or install needed:** double-click `index.html` to open it in a browser.
- **Navigation:** use **Next** / **Back** or the arrow keys, or **Play all**.
- **Direct link to a step:** add `?step=N` to the address, for example `index.html?step=8`.

## The 11 steps
| # | Step | What you see |
|---|---|---|
| 1 | A sentence becomes 64 numbers | sentences turning into number bars; similar sentences, similar bars |
| 2 | Similar meaning, close together | 700 sentences as dots on a map, the question as a star, the true 10 closest circled |
| 3 | The slow way: check every dot | a scan over all dots (brute force) and what it costs |
| 4 | 16-byte codes | 64 numbers cut into 16 groups → 16 code numbers; on the map, dots snap to their code square |
| 5 | Give every dot a few roads | one dot's candidate roads; roads that point the same way get cut (the pruning rule) |
| 6 | Add highways on top | the smaller upper layer and the starting points |
| 7 | Search 1: take the highway | starting point chosen by code, greedy hops toward the star, drop to the full map |
| 8 | Search 2: explore | the beam search: dots opened in batches, the short list (ef slots) filling up |
| 9 | Check the finalists exactly | finalists re-checked; found vs true top 10; misses explained |
| 10 | One knob: ef | **interactive**: move the slider or click the map to ask a new question |
| 11 | The whole trip at real size | the pipeline with the real 20M numbers, and cost against brute force |

## Is the animation real?
Yes. `model.js` is a small JavaScript version of our engine:
- the same graph building (candidates → diversity pruning with α = 1.2 → reverse roads → prune again);
- the same layered search (top list → greedy descent → batched beam search → exact re-check).

It runs on a 2D toy map instead of 64 dimensions, so every step can be drawn. Each step's box "In the real project" gives the real numbers.

| Real index | This toy |
|---|---|
| 20,000,000 sentences, 64 numbers each | 700 dots, 2 numbers each (x, y) |
| 16-byte PQ code | x and y each rounded to one of 16 levels |
| 32 roads per dot, 16 on highways | 6 roads, 4 on highways |
| 1 in 32 dots per upper layer | 1 in 8 |

The bar heights in steps 1 and 4 are illustrations; the real values come from the model.

## Where the cost comes from (`cost.html`)
A second page takes the real cost at one ef value and adds it up part by part:
- the 6 parts are the index description, the lookup table, the starting point, the highways, the beam search and the exact check;
- each part shows its reads (count × size) and its comparisons (count × bytes × 100 ÷ 256);
- the parts add up to the total, and the page checks it against the reported cost;
- pick any of the 7 submitted ef values, either test set, and either the average question (the reported cost) or one typical question (exact whole numbers).

The numbers come from real searches on the 20M index, saved in `cost_data.js`. To make them again, run:
`python tools/cost_breakdown.py`
It runs all 500 questions of each set at every ef, and checks that the parts equal the counters `retrieve_one` returns.

## Files
| File | What it is |
|---|---|
| `index.html` | page layout and styles |
| `cost.html`, `cost_data.js` | the cost breakdown page and its real data |
| `app.js` | the 11 animated scenes and navigation |
| `model.js` | the toy engine (also runs in Node: `node -e "require('./model.js'); console.log(Toy.search(Toy.build(), {x:200,y:150}, 24).recall)"`) |
