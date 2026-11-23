"""Prints the layer-0 beam search of retrieve_one round by round for ONE question.
usage: python tools/trace_beam.py <set> <question index> <ef>   e.g. python tools/trace_beam.py 1234 169 3584
(same steps as vec_db.retrieve_one; explains the block and code counts on explain_animation/retrieve/cost.html)"""
import sys, os, importlib.util, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); QSET, QI, EF = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
spec = importlib.util.spec_from_file_location("v", os.path.join(ROOT, "vec_db.py")); v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
db = v.VecDB(database_file_path=os.path.join(ROOT, "OpenSubtitles_en_20M_emb_64.dat"), new_db=False)
Q = np.fromfile(os.path.join(ROOT, f"test_{QSET}_500_emb_64.dat"), dtype=np.float32).reshape(-1, 64)
q = Q[QI] / np.linalg.norm(Q[QI]); n = db._get_num_records(); f = db._f
with v._QueryIO(v.READ_WORKERS) as io:
    m, d0, d1, ng, part = (int(x) for x in io.read_all(f("meta.bin"), np.int32))
    table = v._pq_lut(q, io.read_all(f("codebook.bin"), np.float32).reshape(m, 256, -1))
    top = io.read_all(f("top.bin"), np.uint8).reshape(-1, 4 + m); ts = v._pq_scores(top[:, 4:], table)
    b = int(np.argmax(ts)); cur = int(top[b, :4].view(np.int32)[0]); cur_s = float(ts[b])
    blk = 4 + d1 * 4 + d1 * m
    for l in range(ng - 1, 0, -1):
        while True:
            buf = io.read(f(f"layer{l}.bin"), cur * blk, blk, np.uint8); nb = buf[4:4 + d1 * 4].view(np.int32); ok = nb >= 0
            sc = v._pq_scores(buf[4 + d1 * 4:].reshape(d1, m)[ok], table)
            if len(sc) and sc.max() > cur_s: i = int(np.argmax(sc)); cur, cur_s = int(nb[ok][i]), float(sc[i])
            else: cur = int(buf[:4].view(np.int32)[0]); break
    blk0 = d0 * 4; batch = min(256, max(1, EF // 32))
    visited = np.zeros(n, bool); visited[cur] = True
    rid = np.array([cur]); rs = np.array([cur_s], np.float32); rx = np.zeros(1, bool)
    T = dict(opened=0, roads=0, empty=0, seen=0, dup=0, new=0, dropped_opened=0); rnd = 0
    print("round | list before | opened | roads | empty | already seen | twice in round | NEW (scored) | list after")
    while True:
        n_open = int((~rx).sum())
        if n_open == 0: break
        rnd += 1; before = len(rid)
        pick = v._top_n(np.where(rx, -np.inf, rs), min(batch, n_open)); rx[pick] = True
        ids = np.sort(rid[pick])
        nb = np.concatenate([io.gather(f(f"layer0_{p}.bin"), ids[ids // part == p] - p * part, blk0)
                             for p in np.unique(ids // part)]).view(np.int32).reshape(-1)
        ok = nb >= 0; empty = int((~ok).sum()); seen = int(visited[nb[ok]].sum())
        ok[ok] = ~visited[nb[ok]]
        new, first = np.unique(nb[ok], return_index=True); dup = int(ok.sum()) - len(new)
        T["opened"] += len(pick); T["roads"] += len(nb); T["empty"] += empty; T["seen"] += seen; T["dup"] += dup; T["new"] += len(new)
        if len(new):
            visited[new] = True; sc = v._pq_scores(io.gather(f("codes.bin"), new, m), table)
            rid = np.concatenate([rid, new]); rs = np.concatenate([rs, sc]); rx = np.concatenate([rx, np.zeros(len(new), bool)])
            if len(rid) > EF:
                keep = v._top_n(rs, EF); mask = np.ones(len(rid), bool); mask[keep] = False
                T["dropped_opened"] += int(rx[mask].sum()); rid, rs, rx = rid[keep], rs[keep], rx[keep]
        print(f"{rnd:5d} | {before:11d} | {len(pick):6d} | {len(nb):5d} | {empty:5d} | {seen:12d} | {dup:14d} | {len(new):12d} | {len(rid):10d}")
    print("TOTAL", T, "rounds", rnd, "final list", len(rid), "all opened", bool(rx.all()))
