/* A small, real run of our index BUILD (vec_db.py _build_index) on a 2D map.
 *
 *   real build                                   this toy
 *   20,000,000 sentences, 64 numbers each        700 dots, 2 numbers each (x, y)
 *   PQ: 16 groups of 4 numbers, 256 code words   2 groups (x and y), 16 code words each
 *       trained on a 1,000,000-row sample          trained on a 300-dot sample
 *   layers: 1 in 32 moves up, stop at <= 2,000   1 in 8, stop at <= 16
 *   groups of about 1,200 (k-means)              groups of about 50
 *   each point searches its 3 closest groups     same (T = 3)
 *   40 candidates -> 32 roads (layer 0)          14 candidates -> 6 roads
 *   16 roads on the highway layers               4 roads
 *   pruning rule alpha = 1.2, reverse roads      same
 * Every step below follows the code of vec_db.py; only the sizes are smaller.
 * Works in the browser (window.BuildToy) and in Node (globalThis.BuildToy).
 */
(function (root) {
  "use strict";
  const W = 1000, H = 640, MARGIN = 24;
  const LEVELS = 16;                        // code words per group (real: 256)
  const SAMPLE = 300, PQ_ITERS = 15;        // real: 1,000,000 rows, 15 iterations
  const RATIO = 8, TOP_MAX = 16;            // real: 32 and 2,000
  const CLUSTER_SIZE = 50, GROUP_ITERS = 10, T = 3, KC = 14;   // real: 1,200, 10, 3, 40
  const D0 = 6, D1 = 4, ALPHA = 1.2;        // real: 32, 16, 1.2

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

  // the same 700 dots as the retrieve animation (same seed)
  function makePoints(seed) {
    const r = rng(seed), P = [];
    TOPICS.forEach((t, ti) => {
      for (let i = 0; i < t.n; i++) {
        P.push({x: clamp(t.x + gauss(r) * t.s * 1.15, MARGIN, W - MARGIN),
                y: clamp(t.y + gauss(r) * t.s * 0.9, MARGIN, H - MARGIN), topic: ti});
      }
    });
    for (let i = 0; i < 60; i++)
      P.push({x: MARGIN + r() * (W - 2 * MARGIN), y: MARGIN + r() * (H - 2 * MARGIN), topic: -1});
    P.forEach((p, i) => { p.id = i; });
    return P;
  }

  // k random distinct items of arr (like rng.choice(..., replace=False))
  function choice(r, arr, k) {
    const a = arr.slice();
    for (let i = 0; i < k; i++) { const j = i + Math.floor(r() * (a.length - i)); [a[i], a[j]] = [a[j], a[i]]; }
    return a.slice(0, k);
  }

  // ---- 1. PQ: one k-means per group (here: on x, then on y) -----------------------
  // Lloyd's k-means as in _kmeans: start at k random sample values, then repeat
  // "every value joins its closest centre; every centre moves to the mean".
  function kmeans1d(vals, k, iters, r) {
    let c = choice(r, vals, k);
    const hist = [c.slice()];
    for (let it = 0; it < iters; it++) {
      const sum = new Array(k).fill(0), cnt = new Array(k).fill(0);
      for (const v of vals) {
        let b = 0;
        for (let j = 1; j < k; j++) if (Math.abs(v - c[j]) < Math.abs(v - c[b])) b = j;
        sum[b] += v; cnt[b]++;
      }
      c = c.map((old, j) => (cnt[j] ? sum[j] / cnt[j] : vals[Math.floor(r() * vals.length)]));
      hist.push(c.slice());
    }
    return hist;
  }
  const nearest1d = (v, c) => c.reduce((b, x, j) => (Math.abs(v - x) < Math.abs(v - c[b]) ? j : b), 0);

  // ---- 2D k-means used to split a layer into groups (_forward_edges) ---------------
  function kmeans2d(pts, k, iters, r) {
    let c = choice(r, pts, k).map(p => ({x: p.x, y: p.y}));
    const hist = [c.map(p => ({...p}))], labHist = [];
    const label = () => pts.map(p => c.reduce((b, q, j) => (dist(p, q) < dist(p, c[b]) ? j : b), 0));
    for (let it = 0; it < iters; it++) {
      const lab = label();
      labHist.push(lab);
      const sx = new Array(k).fill(0), sy = new Array(k).fill(0), n = new Array(k).fill(0);
      pts.forEach((p, i) => { sx[lab[i]] += p.x; sy[lab[i]] += p.y; n[lab[i]]++; });
      c = c.map((old, j) => (n[j] ? {x: sx[j] / n[j], y: sy[j] / n[j]} : {...pts[Math.floor(r() * pts.length)]}));
      hist.push(c.map(p => ({...p})));
    }
    return {hist, labHist, cent: c};
  }

  // ---- diversity pruning (_prune): same rule, written for 2D distances --------------
  // Candidates sorted best first. Drop c when an already kept k satisfies
  // ALPHA * d(k, c) <= d(p, c)  (for unit vectors this is the code's
  // alpha^2 (1 - k.c) <= 1 - p.c). Free slots are refilled with the best dropped.
  function prune(P, p, cands, D) {
    const kept = [], cut = [];
    for (const c of cands) {
      const by = kept.find(k => ALPHA * dist(P[k], P[c]) <= dist(P[p], P[c]));
      if (by === undefined) kept.push(c); else cut.push({id: c, by});
    }
    const keep = kept.concat(cut.map(x => x.id)).slice(0, D);
    return {keep, kept: kept.slice(0, D), cut, refill: keep.filter(id => !kept.includes(id))};
  }

  // ---- one layer's graph (_build_graph = _forward_edges + _reverse_and_prune) -------
  function buildGraph(P, ids, D, r) {
    const pts = ids.map(i => P[i]);
    const nc = Math.max(1, Math.floor(ids.length / CLUSTER_SIZE));
    const km = kmeans2d(pts, nc, GROUP_ITERS, r);
    const t = Math.min(T, nc - 1);
    const groupsOf = new Map(), members = Array.from({length: nc}, () => []);
    ids.forEach((id, i) => {
      const order = km.cent.map((c, j) => j).sort((a, b) => dist(pts[i], km.cent[a]) - dist(pts[i], km.cent[b]));
      const g = order.slice(0, t >= 2 ? t : 1);
      groupsOf.set(id, g);
      members[g[0]].push(id);                 // a point is a member of its closest group
    });
    const cand = new Map(), compared = new Map(), fwd = new Map();
    for (const id of ids) {
      const pool = groupsOf.get(id).flatMap(g => members[g]).filter(j => j !== id);
      compared.set(id, pool.length);
      const c = pool.sort((a, b) => dist(P[id], P[a]) - dist(P[id], P[b]) || a - b).slice(0, KC);
      cand.set(id, c);
      fwd.set(id, prune(P, id, c, D));
    }
    // reverse roads: p -> c makes p a candidate of c; at most D incoming, in id order
    const inn = new Map(ids.map(id => [id, []]));
    for (const id of ids) for (const c of fwd.get(id).keep) if (inn.get(c).length < D) inn.get(c).push(id);
    const union = new Map(), fin = new Map(), out = new Map();
    for (const id of ids) {
      const u = [...new Set(fwd.get(id).keep.concat(inn.get(id)))]
        .sort((a, b) => dist(P[id], P[a]) - dist(P[id], P[b]) || a - b);
      union.set(id, u);
      const f = prune(P, id, u, D);
      fin.set(id, f);
      out.set(id, f.keep);
    }
    const inDeg = (lists) => { const d = new Map(ids.map(id => [id, 0])); for (const l of lists.values()) for (const c of l) d.set(c, d.get(c) + 1); return d; };
    const fwdLists = new Map(ids.map(id => [id, fwd.get(id).keep]));
    const unreachedBefore = [...inDeg(fwdLists).values()].filter(v => v === 0).length;
    const unreachedAfter = [...inDeg(out).values()].filter(v => v === 0).length;
    // how many of each point's true KC closest (in this layer) the 3 groups found
    let found = 0;
    for (const id of ids) {
      const truth = ids.filter(j => j !== id).sort((a, b) => dist(P[id], P[a]) - dist(P[id], P[b]) || a - b).slice(0, KC);
      const c = new Set(cand.get(id));
      found += truth.filter(j => c.has(j)).length;
    }
    return {ids, D, nc, t, km, groupsOf, members, cand, compared, fwd, inn, union, fin, out,
            unreachedBefore, unreachedAfter, candRecall: found / (ids.length * KC)};
  }

  function build(seed = 11) {
    const P = makePoints(seed);
    const all = P.map(p => p.id);
    const r = rng(seed + 100);
    // 1. code words: k-means on a sample, one per group (x, y)
    const sample = choice(r, all, SAMPLE).sort((a, b) => a - b);
    const histX = kmeans1d(sample.map(i => P[i].x), LEVELS, PQ_ITERS, r);
    const histY = kmeans1d(sample.map(i => P[i].y), LEVELS, PQ_ITERS, r);
    const cx = histX[histX.length - 1], cy = histY[histY.length - 1];
    // 2. every dot's code = the closest code word in each group
    P.forEach(p => {
      const ix = nearest1d(p.x, cx), iy = nearest1d(p.y, cy);
      p.code = {ix, iy, x: cx[ix], y: cy[iy]};
    });
    // 3. layers: 1 in RATIO moves up, until a layer has <= TOP_MAX dots
    const layers = [all];
    while (layers[layers.length - 1].length > TOP_MAX) {
      const prev = layers[layers.length - 1];
      layers.push(choice(r, prev, Math.max(1, Math.floor(prev.length / RATIO))).sort((a, b) => a - b));
    }
    const nGraph = layers.length - 1;
    // 4. one graph per layer (all but the last; the last is the top list)
    const graphs = [];
    for (let l = 0; l < nGraph; l++) graphs.push(buildGraph(P, layers[l], l === 0 ? D0 : D1, r));
    return {W, H, P, sample, histX, histY, cx, cy, layers, nGraph, graphs, TOPICS,
            consts: {LEVELS, SAMPLE, PQ_ITERS, RATIO, TOP_MAX, CLUSTER_SIZE, GROUP_ITERS, T, KC, D0, D1, ALPHA},
            blockBytes: [D0 * 4 + D0 * 2, 4 + D1 * 4 + D1 * 2]};
  }

  // convex hull (monotone chain), for drawing a group's outline
  function hull(pts) {
    const p = pts.slice().sort((a, b) => a.x - b.x || a.y - b.y);
    if (p.length < 3) return p;
    const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    const lo = [], up = [];
    for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
    for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
    return lo.slice(0, -1).concat(up.slice(0, -1));
  }

  root.BuildToy = {build, dist, hull, W, H};
})(typeof window !== "undefined" ? window : globalThis);
