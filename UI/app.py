"""Local web UI: type a sentence, compare our index's top-10 with the exact top-10.

    python UI/app.py            then open  http://localhost:8000

What it does
  * embeds the sentence with the dataset's model (minishlab/potion-base-2M, the same
    model adb_project_generate_dataset.py used, so the vectors match the database);
  * "Our index": the submitted VecDB.retrieve_one(query, ef) from the root vec_db.py,
    with its real counters (bytes_read, dist_bytes -> cost);
  * "Exact": the true top-10 by cosine similarity over all 20M rows. To make it fast
    the database is held on the GPU in float16 (2.56 GB): a float16 scan picks 256
    candidates, which are then re-scored exactly in float64 from the database file
    and ordered by (score desc, id asc), the same rule as the ground truth. Without a
    GPU it falls back to a chunked NumPy scan (~15-20 s per query);
  * sentences are read from OpenSubtitles_en_20M_sorted.txt (line i = row i) through a
    line-offset table built once and cached in UI/cache/.

This is a demo tool. It uses torch and sentence-transformers, which the submitted
vec_db.py does not.
"""
import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from vec_db import VecDB, total_cost  # noqa: E402  (the submitted index)

DB_PATH = os.path.join(ROOT, "OpenSubtitles_en_20M_emb_64.dat")
TXT_PATH = os.path.join(ROOT, "OpenSubtitles_en_20M_sorted.txt")
TEST_FILES = [os.path.join(ROOT, f) for f in ("test_1234_500.txt", "test_777_500.txt")]
CACHE = os.path.join(HERE, "cache")
MODEL_NAME = "minishlab/potion-base-2M"
DIM = 64
TOP_K = 10
CAND = 256                     # float16 candidates re-scored exactly
BRUTE_FORCE_COST = 7.12e9      # cost of one brute-force query (spec section 5.4)
KNOBS = [480, 640, 960, 1920, 3584, 8192, 16384]
PORT = int(os.environ.get("PORT", "8000"))

N_ROWS = os.path.getsize(DB_PATH) // (DIM * 4)


def db_memmap():
    return np.memmap(DB_PATH, dtype=np.float32, mode="r", shape=(N_ROWS, DIM))


# ----------------------------------------------------------------------
# background state (model, sentence texts, exact searcher)
# ----------------------------------------------------------------------
class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.msg = {"model": "loading", "texts": "loading", "exact": "waiting"}
        self.model = None
        self.offsets = None
        self.gpu_db = None
        self.exact_mode = None
        self.model_ready = threading.Event()
        self.texts_ready = threading.Event()
        self.exact_ready = threading.Event()
        self.gpu_lock = threading.Lock()

    def set(self, key, value):
        with self.lock:
            self.msg[key] = value
        print(f"[ui] {key}: {value}", flush=True)


S = State()


def load_model():
    from sentence_transformers import SentenceTransformer
    try:                                   # the cached copy first: no network, faster start
        S.model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
    except Exception:                      # not downloaded yet
        S.model = SentenceTransformer(MODEL_NAME, device="cpu")
    S.model_ready.set()
    S.set("model", "ready")


def load_texts():
    """Start offset of every line of the sentence file (row i = line i)."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "line_offsets.npy")
    size = os.path.getsize(TXT_PATH)
    if os.path.exists(path):
        off = np.load(path)
        if off[-1] == size:
            S.offsets = off
    if S.offsets is None:
        S.set("texts", "indexing the sentence file (once)")
        parts, pos = [np.zeros(1, dtype=np.int64)], 0
        with open(TXT_PATH, "rb") as f:
            while True:
                chunk = f.read(64 << 20)
                if not chunk:
                    break
                nl = np.flatnonzero(np.frombuffer(chunk, dtype=np.uint8) == 10)
                parts.append(nl.astype(np.int64) + pos + 1)
                pos += len(chunk)
        off = np.concatenate(parts)
        if off[-1] != size:                       # last line without a newline
            off = np.append(off, size)
        np.save(path, off)
        S.offsets = off
    n_lines = len(S.offsets) - 1
    note = "" if n_lines == N_ROWS else f" (warning: {n_lines:,} lines vs {N_ROWS:,} rows)"
    S.texts_ready.set()
    S.set("texts", "ready" + note)


def sentence(i, f):
    a, b = int(S.offsets[i]), int(S.offsets[i + 1])
    f.seek(a)
    return f.read(b - a).decode("utf-8", "replace").rstrip("\r\n")


def load_exact():
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA GPU")
        S.set("exact", "copying the database to the GPU 0%")
        mm = db_memmap()
        t = torch.empty((N_ROWS, DIM), dtype=torch.float16, device="cuda")
        step = 1_000_000
        for s in range(0, N_ROWS, step):
            t[s:s + step] = torch.from_numpy(np.array(mm[s:s + step])).to("cuda").half()
            S.set("exact", f"copying the database to the GPU {100 * min(s + step, N_ROWS) // N_ROWS}%")
        del mm
        S.gpu_db, S.exact_mode = t, "GPU"
    except Exception as e:                          # no GPU / out of GPU memory
        print(f"[ui] GPU exact search unavailable ({e}); using the CPU scan", flush=True)
        S.gpu_db, S.exact_mode = None, "CPU"
    S.exact_ready.set()
    S.set("exact", f"ready ({S.exact_mode})")


def exact_topk(q):
    """True top-10: candidate scan, then float64 re-score of the candidates."""
    q32 = np.asarray(q, dtype=np.float32)
    if S.exact_mode == "GPU":
        import torch
        with S.gpu_lock:
            qg = torch.from_numpy(q32).to("cuda").half()
            sc = S.gpu_db @ qg
            cand = torch.topk(sc.float(), CAND).indices.cpu().numpy()
    else:
        mm = db_memmap()
        best_s = np.full(CAND, -np.inf, dtype=np.float32)
        best_i = np.full(CAND, -1, dtype=np.int64)
        step = 1_000_000
        for s in range(0, N_ROWS, step):
            sc = np.asarray(mm[s:s + step]) @ q32
            all_s = np.concatenate([best_s, sc])
            all_i = np.concatenate([best_i, np.arange(s, s + len(sc))])
            top = np.argpartition(-all_s, CAND)[:CAND]
            best_s, best_i = all_s[top], all_i[top]
        cand = best_i
        del mm
    ids = np.unique(cand)
    rows = db_memmap()[ids].astype(np.float64)
    scores = rows @ np.asarray(q, dtype=np.float64)
    order = np.lexsort((ids, -scores))[:TOP_K]
    return [int(i) for i in ids[order]]


# ----------------------------------------------------------------------
# requests
# ----------------------------------------------------------------------
def embed(text):
    S.model_ready.wait()
    t0 = time.perf_counter()
    v = S.model.encode([text], convert_to_numpy=True)[0].astype(np.float32)
    return v, 1000 * (time.perf_counter() - t0)


def describe(ids, q):
    """Text and exact cosine of each id (for display only, not part of any count)."""
    S.texts_ready.wait()
    mm = db_memmap()
    rows = np.asarray(mm[np.asarray(ids, dtype=np.int64)], dtype=np.float64)
    qn = np.asarray(q, dtype=np.float64)
    cos = rows @ qn / (np.linalg.norm(rows, axis=1) * np.linalg.norm(qn))
    with open(TXT_PATH, "rb") as f:
        return [{"id": int(i), "text": sentence(int(i), f), "score": float(c)}
                for i, c in zip(ids, cos)]


def api_index(body):
    text = str(body.get("sentence", "")).strip()
    ef = int(body.get("ef", 3584))
    if not text:
        raise ValueError("Type a sentence first.")
    if not 10 <= ef <= 100_000:
        raise ValueError("ef must be between 10 and 100000.")
    q, embed_ms = embed(text)
    db = VecDB(database_file_path=DB_PATH, new_db=False)
    t0 = time.perf_counter()
    ids, br, dbytes = db.retrieve_one(q, ef, TOP_K)
    ms = 1000 * (time.perf_counter() - t0)
    cost = total_cost(br, dbytes)
    return {"ef": ef, "embed_ms": embed_ms, "ms": ms, "bytes_read": br, "dist_bytes": dbytes,
            "cost": cost, "speedup": BRUTE_FORCE_COST / cost, "results": describe(ids, q)}


def api_exact(body):
    text = str(body.get("sentence", "")).strip()
    if not text:
        raise ValueError("Type a sentence first.")
    q, _ = embed(text)
    S.exact_ready.wait()
    t0 = time.perf_counter()
    ids = exact_topk(q)
    ms = 1000 * (time.perf_counter() - t0)
    return {"ms": ms, "mode": S.exact_mode, "cost": BRUTE_FORCE_COST, "results": describe(ids, q)}


_EXAMPLES = []


def api_example():
    if not _EXAMPLES:
        for p in TEST_FILES:
            if os.path.exists(p):
                with open(p, encoding="utf-8", errors="replace") as f:
                    _EXAMPLES.extend(line.strip() for line in f if line.strip())
    return {"sentence": random.choice(_EXAMPLES) if _EXAMPLES else "I'll see you tomorrow."}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload, ctype="application/json"):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path              # ignore ?q=...&ef=... (read by the page)
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/api/status":
            with S.lock:
                msg = dict(S.msg)
            self._send(200, {"status": msg, "rows": N_ROWS, "knobs": KNOBS})
        elif path == "/api/example":
            self._send(200, api_example())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/api/index":
                self._send(200, api_index(body))
            elif self.path == "/api/exact":
                self._send(200, api_exact(body))
            else:
                self._send(404, {"error": "not found"})
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:                       # shown in the page, details in the console
            import traceback
            traceback.print_exc()
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):              # keep the console quiet
        pass


def main():
    for fn in (load_model, load_texts, load_exact):
        threading.Thread(target=fn, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[ui] open http://localhost:{PORT}   (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
