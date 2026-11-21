# UI: our index vs the exact answer

A small local web page. Type a sentence and see two lists side by side:
- **Our index:** the top 10 from the submitted [vec_db.py](../vec_db.py), with its real cost counters.
- **Exact top 10:** the true nearest rows by cosine similarity over all 20M rows.

Lines between the lists show where each of the index's results ranks in the exact list. Hover a row to highlight its partner.

## Run
```bash
C:/Users/nb/AppData/Local/Python/bin/python.exe UI/app.py
```
Then open http://localhost:8000. Stop with Ctrl+C.

### Startup
At startup the server loads three things in the background. The status line at the top of the page shows their progress.

| Step | Time | Notes |
|---|---|---|
| Embedding model (`minishlab/potion-base-2M`, the dataset's model) | about 30 s | |
| Sentence file line index | a few seconds | built once and cached in `UI/cache/line_offsets.npy` |
| Copy of the database onto the GPU as float16 (2.56 GB of the 4 GB card) | 1–2 min | makes the exact search take milliseconds |

Without a CUDA GPU, the exact search falls back to a NumPy scan of the database file, which takes about 15–20 s per query.

## How the exact answer is computed
1. A float16 scan of all rows picks the 256 best candidates.
2. Those candidates are re-scored exactly in float64 from the database file.
3. They are ordered by score (high first), then by ID (low first). That is the same rule as our ground-truth files.

The check below confirmed it: for the first 50 test sentences of each query set, the page's exact lists equal `truth_test_*.npy`.

## Files
| File | What it is |
|---|---|
| `app.py` | server: Python standard library HTTP server, model, exact search, and calls to the submitted `VecDB` |
| `index.html` | the page (plain HTML/CSS/JS, no build step) |
| `cache/` | line-offset table of the sentence file (ignored by git) |

This is a demo tool. It uses `torch` and `sentence-transformers`. The submitted `vec_db.py` does not use either.
