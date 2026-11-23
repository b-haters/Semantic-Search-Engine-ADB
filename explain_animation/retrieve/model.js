/* A small, real version of our engine on a 2D map, used by the animation.
 *
 * Same steps as vec_db.py, scaled down so every step can be drawn:
 *   real index                      this toy
 *   20,000,000 sentences            ~700 dots
 *   64 numbers per sentence         2 numbers (x, y on the map)
 *   16-byte PQ code (16 groups)     2-part code: x and y each rounded to one of 16 levels
 *   32 roads per dot (layer 0)      6 roads
 *   16 roads in upper layers        4 roads
 *   1 in 32 dots per upper layer    1 in 8
 *   similarity = cosine             similarity = closeness on the map
 * The algorithms (candidate search, diversity pruning with alpha = 1.2, reverse
 * roads, greedy descent, batched beam search, exact re-check) are the same.
 * Works in the browser (window.Toy) and in Node (globalThis.Toy) for testing.
 */
(function (root) {
  "use strict";
  const W = 1000, H = 640, MARGIN = 24;
  const LEVELS = 16;            // code levels per coordinate
  const D0 = 6, D1 = 4, K0 = 14, K1 = 8, ALPHA = 1.2, RATIO = 8;

  const TOPICS = [
    {key: "leave",  x: 270, y: 215, n: 120, s: 62, label: "We have to leave tonight."},
    {key: "food",   x: 720, y: 150, n: 90,  s: 55, label: "I'm starving, let's eat."},
    {key: "hello",  x: 560, y: 360, n: 100, s: 60, label: "Good morning, sir."},
    {key: "danger", x: 150, y: 470, n: 85,  s: 50, label: "Watch out, he has a gun!"},
    {key: "love",   x: 840, y: 470, n: 95,  s: 58, label: "I love you so much."},
    {key: "money",  x: 420, y: 540, n: 80,  s: 48, label: "Where is the money?"},
    {key: "time",   x: 860, y: 270, n: 70,  s: 45, label: "What time is it?"},
  ];

  function rng(seed) {                       // mulberry32: small seeded random numbers
    return function () {
      seed = (seed + 0x6D2B79F5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) {
    let u = 0, v = 0;
    while (!u) u = r();
    while (!v) v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

  function makePoints(seed) {
    const r = rng(seed), P = [];
    TOPICS.forEach((t, ti) => {
      for (let i = 0; i < t.n; i++) {
        P.push({x: clamp(t.x + gauss(r) * t.s * 1.15, MARGIN, W - MARGIN),
                y: clamp(t.y + gauss(r) * t.s * 0.9, MARGIN, H - MARGIN), topic: ti});
      }
    });
    for (let i = 0; i < 60; i++)              // a few sentences that fit no topic
      P.push({x: MARGIN + r() * (W - 2 * MARGIN), y: MARGIN + r() * (H - 2 * MARGIN), topic: -1});
    P.forEach((p, i) => { p.id = i; });
    return P;
  }

  // ---- PQ-like code: each coordinate rounded to one of LEVELS values -------------
  function encode(p) {
    const qx = clamp(Math.floor(p.x / W * LEVELS), 0, LEVELS - 1);
    const qy = clamp(Math.floor(p.y / H * LEVELS), 0, LEVELS - 1);
    return {qx, qy, x: (qx + 0.5) * W / LEVELS, y: (qy + 0.5) * H / LEVELS};
  }

  // ---- graph construction (same rules as vec_db.py) ------------------------------
  function prune(P, p, cands, D) {
    // cands: ids sorted by distance to p. Keep c unless an already kept k is
    // clearly closer to c than p is (ALPHA * d(k,c) <= d(p,c)); refill with dropped.
    const keep = [], dropped = [];
    for (const c of cands) {
      const blocked = keep.some(k => ALPHA * dist(P[k], P[c]) <= dist(P[p], P[c]));
      (blocked ? dropped : keep).push(c);
    }
    return {keep: keep.concat(dropped).slice(0, D), kept: keep.slice(0, D), dropped};
  }

  function buildLayer(P, ids, K, D) {
    const fwd = new Map(), cand = new Map();
    for (const i of ids) {
      const c = ids.filter(j => j !== i).sort((a, b) => dist(P[i], P[a]) - dist(P[i], P[b])).slice(0, K);
      cand.set(i, c);
      fwd.set(i, prune(P, i, c, D).keep);
    }
    const inc = new Map(ids.map(i => [i, []]));
    for (const i of ids) for (const c of fwd.get(i)) if (inc.get(c).length < D) inc.get(c).push(i);
    const out = new Map();
    for (const i of ids) {
      const u = [...new Set(fwd.get(i).concat(inc.get(i)))]
        .sort((a, b) => dist(P[i], P[a]) - dist(P[i], P[b]));
      out.set(i, prune(P, i, u, D).keep);
    }
    return {out, cand};
  }

  function build(seed = 11) {
    const P = makePoints(seed);
    P.forEach(p => { p.code = encode(p); });
    const r = rng(seed + 1);
    const all = P.map(p => p.id);
    const shuffle = a => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
    const L1 = shuffle(all).slice(0, Math.round(all.length / RATIO)).sort((a, b) => a - b);
    const TOP = shuffle(L1).slice(0, Math.max(6, Math.round(L1.length / RATIO))).sort((a, b) => a - b);
    const g0 = buildLayer(P, all, K0, D0);
    const g1 = buildLayer(P, L1, K1, D1);
    return {W, H, P, L1, TOP, g0: g0.out, cand0: g0.cand, g1: g1.out, D0, D1, LEVELS, TOPICS};
  }

  // ---- search (same steps as retrieve_one) ----------------------------------------
  function search(M, q, ef, topK = 10) {
    const P = M.P;
    const approx = id => dist(q, P[id].code);          // code-based (cheap, rough)
    const exact = id => dist(q, P[id]);                // full vector (exact)
    const C = {blocks: 0, codes: 0, exact: 0};
    const events = [];

    // 1. top list: score every top dot by its code
    C.codes += M.TOP.length;
    let cur = M.TOP.reduce((b, id) => (approx(id) < approx(b) ? id : b), M.TOP[0]);
    events.push({type: "top", nodes: M.TOP.slice(), best: cur, C: {...C}});

    // 2. greedy walk on the highway layer
    let curd = approx(cur);
    for (;;) {
      const nb = M.g1.get(cur);
      C.blocks += 1; C.codes += nb.length;
      const best = nb.reduce((b, id) => (approx(id) < approx(b) ? id : b), nb[0]);
      if (approx(best) < curd) {
        events.push({type: "hop", from: cur, to: best, look: nb, C: {...C}});
        cur = best; curd = approx(best);
      } else {
        events.push({type: "stay", node: cur, look: nb, C: {...C}});
        break;
      }
    }
    events.push({type: "drop", node: cur, C: {...C}});

    // 3. batched beam search on the full map
    const visited = new Set([cur]), opened = new Set();
    let list = [{id: cur, d: curd, open: false}];
    const batch = Math.max(1, Math.floor(ef / 8));
    for (;;) {
      const pick = list.filter(e => !e.open).slice(0, batch);
      if (!pick.length) break;
      pick.forEach(e => { e.open = true; opened.add(e.id); });
      C.blocks += pick.length;
      const found = [];
      for (const e of pick) for (const n of M.g0.get(e.id)) {
        if (visited.has(n)) continue;
        visited.add(n); found.push(n);
        list.push({id: n, d: approx(n), open: false});
      }
      C.codes += found.length;
      list.sort((a, b) => a.d - b.d || a.id - b.id);
      const dropped = list.slice(ef).map(e => e.id);
      list = list.slice(0, ef);
      events.push({type: "expand", opened: pick.map(e => e.id), found, dropped,
                   list: list.map(e => ({id: e.id, open: e.open})), C: {...C}});
    }

    // 4. exact re-check of the best R by their full vectors
    const R = Math.max(topK, Math.ceil(ef / 2));
    const finalists = list.slice(0, R).map(e => e.id);
    C.exact = finalists.length;
    const result = finalists.slice().sort((a, b) => exact(a) - exact(b) || a - b).slice(0, topK);
    const truth = P.map(p => p.id).sort((a, b) => exact(a) - exact(b) || a - b).slice(0, topK);
    const recall = result.filter(id => truth.includes(id)).length / topK;
    events.push({type: "rerank", finalists, result, C: {...C}});
    // cost with the project's formula, toy sizes: a block = D0 ids; each scored code is read (2 B) and compared
    const cost = C.blocks * (M.D0 * 4) + C.codes * (2 + 2 * 100 / 256) + C.exact * (8 + 8 * 100 / 256);
    return {events, C, result, truth, recall, visited, opened, finalists, cost, R};
  }

  function bruteCost(M) { return M.P.length * (8 + 8 * 100 / 256); }

  // the first pruning pass for one dot, with the reason each cut road was cut
  function pruneInfo(M, id) {
    const P = M.P, cands = M.cand0.get(id), kept = [], cut = [];
    for (const c of cands) {
      const by = kept.find(k => ALPHA * dist(P[k], P[c]) <= dist(P[id], P[c]));
      if (by === undefined) kept.push(c); else cut.push({id: c, by});
    }
    return {cands, kept: kept.slice(0, M.D0), cut, refill: cut.slice(0, Math.max(0, M.D0 - kept.length)).map(x => x.id)};
  }

  root.Toy = {build, search, bruteCost, pruneInfo, dist, encode, W, H};
})(typeof window !== "undefined" ? window : globalThis);
