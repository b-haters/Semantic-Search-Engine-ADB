/* Scenes of the build explainer. Each scene resets the map, then animates its own step.
 * Everything drawn on the map comes from model.js (a small, real run of _build_index). */
(function () {
  "use strict";
  const M = BuildToy.build();
  const P = M.P, W = BuildToy.W, H = BuildToy.H, K = M.consts;
  const G0 = M.graphs[0], G1 = M.graphs[1];
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const nf = (x) => Math.round(x).toLocaleString("en-US");
  const dist = BuildToy.dist;

  let speed = 1, token = 0, playing = false, current = 0;
  class Stop extends Error {}
  const wait = (ms, t) => new Promise((res, rej) =>
    setTimeout(() => (t === token ? res() : rej(new Stop())), reduced ? 0 : ms / speed));

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  const G = {};
  ["hulls", "grid", "e0", "e1", "temp", "dots", "l1", "top", "cents", "rings", "labels", "notes", "panel"]
    .forEach(k => { G[k] = $("g-" + k); });
  const svg = $("stage");
  const show = (g, on = true) => g.classList.toggle("hidden", !on);

  // ---------------------------------------------------------------- static map
  const sortedX = M.cx.slice().sort((a, b) => a - b), sortedY = M.cy.slice().sort((a, b) => a - b);
  const rankX = M.cx.map(v => sortedX.indexOf(v)), rankY = M.cy.map(v => sortedY.indexOf(v));
  const codeName = (p) => `(${rankX[p.code.ix]}, ${rankY[p.code.iy]})`;
  sortedX.forEach(x => el("line", {x1: x, y1: 0, x2: x, y2: H, class: "cw done"}, G.grid));
  sortedY.forEach(y => el("line", {x1: 0, y1: y, x2: W, y2: y, class: "cw done"}, G.grid));
  sortedX.forEach(x => sortedY.forEach(y => el("circle", {cx: x, cy: y, r: 1.8, class: "codept"}, G.grid)));

  function drawEdges(g, graph, cls) {
    const seen = new Set(), lines = [];
    for (const [a, nb] of graph.out) for (const b of nb) {
      const k = Math.min(a, b) + "-" + Math.max(a, b);
      if (seen.has(k)) continue;
      seen.add(k);
      lines.push(el("line", {x1: P[a].x, y1: P[a].y, x2: P[b].x, y2: P[b].y, class: cls}, g));
    }
    return lines;
  }
  drawEdges(G.e0, G0, "e0");
  const e1Lines = drawEdges(G.e1, G1, "e1");
  const dotEl = P.map(p => {
    const c = el("circle", {r: 4.3, cx: 0, cy: 0, class: "dot"}, G.dots);
    c.style.transform = `translate(${p.x}px, ${p.y}px)`;
    return c;
  });
  const l1El = M.layers[1].map(id => el("circle", {cx: P[id].x, cy: P[id].y, r: 6.5, class: "l1dot"}, G.l1));
  const topEl = M.layers[M.nGraph].map(id => el("rect", {x: P[id].x - 8, y: P[id].y - 8, width: 16, height: 16, rx: 2, class: "topmark"}, G.top));
  M.TOPICS.forEach(t => {
    const x = Math.min(Math.max(t.x, 130), W - 130);
    el("text", {x, y: t.y - 6, "text-anchor": "middle", class: "lbl"}, G.labels).textContent = `“${t.label}”`;
  });
  const hullPath = (ids) => {
    const h = BuildToy.hull(ids.map(i => P[i]));
    return h.length < 3 ? "" : "M" + h.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join("L") + "Z";
  };

  // ---------------------------------------------------------------- the example dot
  // a dot near a group border, whose roads show every rule: candidates from more than
  // one group, roads cut, free slots refilled, and roads that came from other dots
  const EX = (() => {
    const ok = G0.ids.filter(id => {
      const f = G0.fwd.get(id);
      const groups = new Set(G0.cand.get(id).map(c => G0.groupsOf.get(c)[0]));
      const fromOthers = G0.out.get(id).filter(j => !f.keep.includes(j)).length;
      return groups.size >= 2 && f.cut.length >= 5 && f.refill.length >= 1 && fromOthers >= 1 && G0.inn.get(id).length >= 2;
    });
    const target = {x: 300, y: 240};
    return ok.sort((a, b) => dist(P[a], target) - dist(P[b], target))[0] ?? 0;
  })();

  // ---------------------------------------------------------------- helpers
  const ring = (id, cls, r = 9.5) => el("circle", {cx: P[id].x, cy: P[id].y, r, class: "ring " + cls}, G.rings);
  const line = (a, b, cls, g = G.temp) => el("line", {x1: a.x, y1: a.y, x2: b.x, y2: b.y, class: cls}, g);
  // an incoming road: a curved green arrow s -> p, so it never hides p's own straight roads
  function inArrow(s, p, stop = 5, zoomed = false) {
    const a = P[s], b = P[p], dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1;
    const cx = (a.x + b.x) / 2 - dy * 0.2, cy = (a.y + b.y) / 2 + dx * 0.2;
    const ex = b.x - (b.x - cx) / Math.hypot(b.x - cx, b.y - cy) * stop, ey = b.y - (b.y - cy) / Math.hypot(b.x - cx, b.y - cy) * stop;
    return el("path", {d: `M${a.x},${a.y} Q${cx},${cy} ${ex},${ey}`, class: zoomed ? "inc z" : "inc", fill: "none"}, G.temp);
  }
  let pulseEl = null;
  function pulseAt(p, r = 15) {
    if (pulseEl) pulseEl.remove();
    pulseEl = el("circle", {cx: p.x, cy: p.y, r, class: "pulse"}, G.rings);
  }
  function note(text, x = 18, y = 30) {           // one label box at the top of the map
    G.notes.innerHTML = "";
    const g = el("g", {}, G.notes);
    const t = el("text", {x: x + 10, y, class: "lbl"}, g);
    t.textContent = text;
    const b = t.getBBox();
    const r = el("rect", {x: b.x - 10, y: b.y - 6, width: b.width + 20, height: b.height + 12, rx: 7,
                          fill: "#fff", stroke: "#d5dbe3"});
    g.insertBefore(r, t);
    return g;
  }
  function setStats(pairs) {
    $("stats").innerHTML = pairs.map(([k, v]) =>
      `<div class="ctr"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
  }
  const setDotR = (r) => dotEl.forEach(d => d.setAttribute("r", r));
  function setViewBox(x, y, w, h) { svg.setAttribute("viewBox", `${x} ${y} ${w} ${h}`); }
  async function zoom(to, ms, t) {
    const from = svg.getAttribute("viewBox").split(" ").map(Number);
    const n = reduced ? 1 : Math.max(1, Math.round(ms / 16 / speed));
    for (let i = 1; i <= n; i++) {
      const k = i / n, e = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      setViewBox(...from.map((f, j) => f + (to[j] - f) * e));
      await wait(16, t);
    }
  }
  // a view box around some dots, with the map's shape (1000 x 640)
  function boxAround(ids, pad = 34, minW = 230) {
    const xs = ids.map(i => P[i].x), ys = ids.map(i => P[i].y);
    let x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
    let w = Math.max(minW, x1 - x0, (y1 - y0) * W / H), h = w * H / W;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    return [cx - w / 2, cy - h / 2, w, h];
  }

  // ---------------------------------------------------------------- the index folder
  const FILES = [
    {name: "codebook.bin", bytes: 65536, at: 1, what: "the code words"},
    {name: "codes.bin", bytes: 320000000, at: 8, what: "the 16-byte code of every sentence, stored once"},
    {name: "layer0_0.bin", bytes: 1280000000, at: 8, what: "128-byte blocks (32 road ids), sentences 0 to 9,999,999"},
    {name: "layer0_1.bin", bytes: 1280000000, at: 8, what: "the same for sentences 10,000,000 to 19,999,999"},
    {name: "layer1.bin", bytes: 202500000, at: 9, what: "highway layer 1"},
    {name: "layer2.bin", bytes: 6328044, at: 9, what: "highway layer 2"},
    {name: "top.bin", bytes: 12200, at: 9, what: "the starting points"},
    {name: "meta.bin", bytes: 20, at: 9, what: "5 shape numbers"},
  ];
  const human = (b) => b < 100000 ? `${nf(b)} B` : b < 1e9 ? `${(b / 1e6).toFixed(1)} MB` : `${(b / 1e9).toFixed(1)} GB`;
  const written = new Set();
  function renderFolder(fresh) {
    $("files").innerHTML = FILES.map(f => `<li class="${written.has(f.name) ? "done" : ""}${f.name === fresh ? " new" : ""}"
      title="${f.what}"><span class="m"></span><span>${f.name}</span><span class="s">${human(f.bytes)}</span></li>`).join("");
    const total = FILES.filter(f => written.has(f.name)).reduce((a, f) => a + f.bytes, 0);
    $("foldersize").textContent = written.size ? `${written.size} of ${FILES.length} files · ${human(total)}` : "empty";
  }
  function writeFile(name) { written.add(name); renderFolder(name); }

  function resetAll() {
    setViewBox(0, 0, W, H);
    setDotR(4.3);
    G.panel.innerHTML = ""; show(G.panel, false);
    [G.grid, G.e0, G.e1, G.l1, G.top, G.labels, G.hulls].forEach(g => show(g, false));
    show(G.dots, true);
    G.temp.innerHTML = ""; G.rings.innerHTML = ""; G.cents.innerHTML = ""; G.notes.innerHTML = ""; G.hulls.innerHTML = "";
    pulseEl = null;
    dotEl.forEach((d, i) => {
      d.setAttribute("class", "dot");
      d.style.opacity = "";
      d.style.transform = `translate(${P[i].x}px, ${P[i].y}px)`;
    });
    e1Lines.forEach(l => { l.style.opacity = ""; });
    setStats([]);
  }
  function drawGroups(graph, highlight = []) {
    G.hulls.innerHTML = "";
    graph.members.forEach((ids, gi) => {
      const d = hullPath(ids);
      if (d) el("path", {d, class: "hull" + (highlight.includes(gi) ? " hl" : "")}, G.hulls);
    });
    show(G.hulls);
  }
  const crossPath = "M-7,-7L7,7M-7,7L7,-7";
  function centMarks(cents) {
    G.cents.innerHTML = "";
    return cents.map(c => {
      const m = el("path", {d: crossPath, class: "cent"}, G.cents);
      m.style.transform = `translate(${c.x}px, ${c.y}px)`;
      return m;
    });
  }

  // walk through a candidate list in order: keep, cut (with the reason) or no room
  async function animatePrune(p, list, res, lines, t, step = 380) {
    const keptSet = new Set(res.kept);
    for (const c of list) {
      const L = lines.get(c);
      const cut = res.cut.find(x => x.id === c);
      if (keptSet.has(c)) { L.setAttribute("class", "cand kept"); await wait(step, t); continue; }
      if (cut) {
        const why = line(P[cut.by], P[c], "cand", G.temp);
        why.setAttribute("stroke", "#b4531f"); why.setAttribute("stroke-dasharray", "2 3"); why.setAttribute("stroke-width", 2);
        L.setAttribute("class", "cand cut");
        await wait(step + 60, t);
        L.style.transition = "opacity .8s"; L.style.opacity = 0.12;
        why.style.transition = "opacity .8s"; why.style.opacity = 0;
        await wait(200, t);
      } else {                                   // kept, but all slots were full
        L.style.transition = "opacity .8s"; L.style.opacity = 0.12;
        await wait(200, t);
      }
    }
    for (const c of res.refill) {                // free slots: the best cut ones come back
      const L = lines.get(c);
      L.setAttribute("class", "cand refill"); L.style.opacity = 1;
      await wait(step, t);
    }
  }

  // ---------------------------------------------------------------- scenes
  const exF = G0.fwd.get(EX), exFin = G0.fin.get(EX), exInn = G0.inn.get(EX), exU = G0.union.get(EX);
  const exGroups = G0.groupsOf.get(EX);
  const exPool = exGroups.flatMap(g => G0.members[g]).filter(j => j !== EX);
  const exTruth = G0.ids.filter(j => j !== EX).sort((a, b) => dist(P[EX], P[a]) - dist(P[EX], P[b]) || a - b).slice(0, K.KC);
  const exFound = exTruth.filter(j => G0.cand.get(EX).includes(j)).length;
  const fromOthers = (id) => G0.out.get(id).filter(j => !G0.fwd.get(id).keep.includes(j));
  const lowIn = (lists) => {
    const d = new Map(G0.ids.map(i => [i, 0]));
    for (const l of lists.values()) for (const c of l) d.set(c, d.get(c) + 1);
    return [...d.values()].filter(v => v <= 2).length;
  };
  const lowBefore = lowIn(new Map(G0.ids.map(id => [id, G0.fwd.get(id).keep]))), lowAfter = lowIn(G0.out);
  const avg = (it) => { let s = 0, n = 0; for (const v of it) { s += v; n++; } return s / n; };

  const scenes = [
    {
      title: "Start: the database file",
      text: `<p>We start with the <b>database</b>: one big file where every sentence is a list of numbers (its embedding).
        Here each dot is one sentence, and close dots have similar meaning.</p><p>Building the index means: read all the
        dots and write a <b>folder of files</b> that makes questions fast later. The folder starts empty (see below).</p>`,
      fact: `<b>In the real project</b>20,000,000 sentences × 64 numbers × 4 bytes = 5.12 GB. The build reads it through
        <code>np.memmap</code>, which loads only the parts it needs, so the whole file is never in memory at once.`,
      async run(t) {
        dotEl.forEach(d => { d.style.opacity = 0; });
        for (let ti = -1; ti < M.TOPICS.length; ti++) {
          P.forEach((p, i) => { if (p.topic === ti) dotEl[i].style.opacity = 1; });
          await wait(240, t);
        }
        show(G.labels);
        setStats([["sentences (dots)", nf(P.length)], ["numbers per dot", "2 (real: 64)"]]);
        note(`${P.length} sentences = ${P.length} dots. Nothing is built yet.`);
      },
    },
    {
      title: "Learn the code words",
      text: `<p>First we learn a small list of <b>typical values</b> (code words), so every dot can later be stored as a short
        code.</p><p>Real embeddings have 64 numbers, cut into 16 groups of 4. A dot here has 2 numbers, so we use 2 groups:
        <b>x</b> and <b>y</b>. For each group we run <b>k-means</b> on a random sample: put ${K.LEVELS} markers on random
        sample values; every dot joins its closest marker; every marker moves to the middle of its dots; repeat
        ${K.PQ_ITERS} times.</p>`,
      fact: `<b>In the real project</b>16 groups × 256 code words, trained on a random 1,000,000 of the 20M rows,
        ${K.PQ_ITERS} rounds each. The code words are saved in <code>codebook.bin</code>: 16 × 256 × 4 numbers × 4 bytes =
        65,536 bytes.`,
      async run(t) {
        const inSample = new Set(M.sample);
        dotEl.forEach((d, i) => { if (!inSample.has(i)) d.classList.add("faded"); });
        note(`A random sample: ${M.sample.length} of the ${P.length} dots.`);
        await wait(1300, t);
        for (const axis of ["x", "y"]) {
          const hist = axis === "x" ? M.histX : M.histY;
          const marks = hist[0].map(v => {
            const m = axis === "x" ? el("line", {x1: 0, y1: 0, x2: 0, y2: H, class: "cw"}, G.temp)
                                   : el("line", {x1: 0, y1: 0, x2: W, y2: 0, class: "cw"}, G.temp);
            m.style.transform = axis === "x" ? `translate(${v}px, 0)` : `translate(0, ${v}px)`;
            return m;
          });
          const color = (cents) => {
            const order = cents.map((v, j) => j).sort((a, b) => cents[a] - cents[b]);
            const rank = new Map(order.map((j, r) => [j, r]));
            for (const i of M.sample) {
              const v = P[i][axis];
              const j = cents.reduce((b, c, k) => (Math.abs(v - c) < Math.abs(v - cents[b]) ? k : b), 0);
              dotEl[i].classList.remove("a0", "a1");
              dotEl[i].classList.add(rank.get(j) % 2 ? "a1" : "a0");
            }
          };
          note(`Group "${axis}": ${K.LEVELS} markers start on random sample values.`);
          color(hist[0]);
          setStats([["group", axis === "x" ? "x (1 of 2)" : "y (2 of 2)"], ["round", `0 of ${K.PQ_ITERS}`]]);
          await wait(axis === "x" ? 1500 : 800, t);
          for (let it = 1; it < hist.length; it++) {
            hist[it].forEach((v, j) => {
              marks[j].style.transform = axis === "x" ? `translate(${v}px, 0)` : `translate(0, ${v}px)`;
            });
            color(hist[it]);
            setStats([["group", axis === "x" ? "x (1 of 2)" : "y (2 of 2)"], ["round", `${it} of ${K.PQ_ITERS}`]]);
            note(`Group "${axis}", round ${it}: dots join the closest marker (colour), markers move to their middle.`);
            await wait(axis === "x" ? 420 : 240, t);
          }
          marks.forEach(m => m.classList.add("done"));
          await wait(500, t);
        }
        dotEl.forEach(d => d.classList.remove("a0", "a1"));
        writeFile("codebook.bin");
        note(`Learned: ${K.LEVELS} code words for x and ${K.LEVELS} for y. Saved in codebook.bin.`);
        setStats([["code words", `${K.LEVELS} + ${K.LEVELS}`], ["places they can describe", `${K.LEVELS} × ${K.LEVELS} = ${K.LEVELS ** 2}`]]);
      },
    },
    {
      title: "Give every dot its code",
      text: `<p>Now <b>every</b> dot gets its code: in each group, the number of its closest code word. A dot's code here is
        2 small numbers, like <b>${codeName(P[EX])}</b>.</p><p>The code is rough: it says "near this crossing of the lines",
        not the exact spot. That is enough to <b>steer</b> a search. The exact numbers stay in the database file for the
        final check.</p>`,
      fact: `<b>In the real project</b>Each sentence gets 16 code numbers (one byte each): 16 bytes instead of 256. The
        database is encoded 1,000,000 rows at a time; all 20M codes (320 MB) stay in memory during the build and are written
        once, as <code>codes.bin</code>. Learning + encoding took about 4 minutes.`,
      async run(t) {
        show(G.grid);
        await wait(800, t);
        dotEl[EX].classList.add("ex");
        const p = P[EX];
        pulseAt(p);
        const vx = line({x: p.code.x, y: 0}, {x: p.code.x, y: H}, "probe"), hy = line({x: 0, y: p.code.y}, {x: W, y: p.code.y}, "probe");
        vx.setAttribute("stroke-width", 2.5); hy.setAttribute("stroke-width", 2.5);
        ring(EX, "final", 8);
        el("circle", {cx: p.code.x, cy: p.code.y, r: 6, fill: "none", stroke: "#e0a100", "stroke-width": 3}, G.rings);
        note(`This dot's closest x line is number ${rankX[p.code.ix]} and closest y line is number ${rankY[p.code.iy]}: its code is ${codeName(p)}.`);
        await wait(3200, t);
        G.temp.innerHTML = ""; G.rings.innerHTML = ""; pulseEl = null;
        dotEl.forEach((d, i) => { d.style.transform = `translate(${P[i].code.x}px, ${P[i].code.y}px)`; });
        const distinct = new Set(P.map(q => q.code.ix + "," + q.code.iy)).size;
        note(`Every dot moved to its code: the ${P.length} dots share just ${distinct} different codes.`);
        setStats([["dots encoded", nf(P.length)], ["bytes per code", "2 (real: 16)"]]);
        await wait(3400, t);
        dotEl.forEach((d, i) => { d.style.transform = `translate(${P[i].x}px, ${P[i].y}px)`; });
        note("Back to the exact spots: the build keeps using exact positions to choose roads.");
      },
    },
    {
      title: "Pick the highway dots",
      text: `<p>Next we decide which dots also go on the <b>highway layers</b>. It is random: 1 dot in ${K.RATIO} moves up.
        From those, again 1 in ${K.RATIO} moves up.</p><p>We stop when a layer is small (here at most ${K.TOP_MAX} dots).
        That last layer becomes the list of <b>starting points</b> (black squares). Because the choice is random, highway
        dots are spread all over the map.</p>`,
      fact: `<b>In the real project</b>1 in 32, stopping at 2,000 or fewer: 20,000,000 → 625,000 → 19,531 → 610. Layers
        0, 1 and 2 get roads; the 610 become the top list.`,
      async run(t) {
        dotEl.forEach(d => d.classList.add("faded"));
        await wait(600, t);
        show(G.l1);
        l1El.forEach(c => { c.style.opacity = 0; });
        for (let i = 0; i < l1El.length; i++) {
          l1El[i].style.opacity = 1;
          setStats([["layer 0 (all dots)", nf(M.layers[0].length)], ["highway layer", nf(i + 1)]]);
          await wait(28, t);
        }
        note(`${M.layers[0].length} dots → ${M.layers[1].length} highway dots (1 in ${K.RATIO}).`);
        await wait(1800, t);
        show(G.top);
        setStats([["layer 0 (all dots)", nf(M.layers[0].length)], ["highway layer", nf(M.layers[1].length)],
                  ["starting points", nf(M.layers[2].length)]]);
        note(`${M.layers[1].length} → ${M.layers[2].length} (1 in ${K.RATIO}): small enough, so these are the starting points.`);
      },
    },
    {
      title: "Split the dots into groups",
      text: `<p>Now the roads. Each dot needs roads to its <b>closest dots</b>. Comparing every dot with every other dot is
        far too much work at real size, so first we split the map into <b>groups of about ${K.CLUSTER_SIZE}</b>.</p>
        <p>It is k-means again, now on the whole position: ${G0.nc} centres (✕) start on random dots; each dot joins its
        closest centre; centres move to the middle of their group; ${K.GROUP_ITERS} rounds.</p>`,
      fact: `<b>In the real project</b>20M ÷ 1,200 = 16,666 groups, learned on a sample of 833,300 rows. Then each of the
        20M rows finds its 3 closest centres (20M × 16,666 comparisons). This is the longest part of the build: about
        36 minutes.`,
      async run(t) {
        show(G.hulls);
        const marks = centMarks(G0.km.hist[0]);
        for (let it = 0; it < G0.km.labHist.length; it++) {
          const lab = G0.km.labHist[it];
          const groups = Array.from({length: G0.nc}, () => []);
          lab.forEach((g, i) => groups[g].push(G0.ids[i]));
          G.hulls.innerHTML = "";
          groups.forEach(ids => { const d = hullPath(ids); if (d) el("path", {d, class: "hull"}, G.hulls); });
          setStats([["groups", G0.nc], ["round", `${it + 1} of ${K.GROUP_ITERS}`]]);
          note(`Round ${it + 1}: each dot joins its closest ✕, then every ✕ moves to the middle of its group.`);
          await wait(380, t);
          G0.km.hist[it + 1].forEach((c, j) => { marks[j].style.transform = `translate(${c.x}px, ${c.y}px)`; });
          await wait(420, t);
        }
        drawGroups(G0);
        const sizes = G0.members.map(m => m.length);
        setStats([["groups", G0.nc], ["dots per group", `${Math.min(...sizes)} to ${Math.max(...sizes)}`]]);
        note(`${G0.nc} groups, about ${K.CLUSTER_SIZE} dots each.`);
      },
    },
    {
      title: "Find each dot's candidates",
      text: `<p>Each dot now looks only in its <b>${K.T} closest groups</b> (shaded). It measures the exact distance to every
        dot in them and keeps the <b>${K.KC} closest</b> as candidates (dashed).</p><p>Why ${K.T} groups and not 1? A dot near
        the edge of its group has close neighbours in the next group.</p>`,
      fact: `<b>In the real project</b>Each dot is compared with about 3,600 others (3 groups × 1,200) instead of 20M, and
        keeps its 40 best. To fit in memory the dots are done in 7 passes by row number (1 GB of candidate lists at a
        time). With the pruning of the next step this took about 29 minutes.`,
      async run(t) {
        drawGroups(G0, exGroups);
        dotEl[EX].classList.add("ex");
        pulseAt(P[EX]);
        const marks = centMarks(exGroups.map(g => G0.km.cent[g]));
        exGroups.forEach(g => line(P[EX], G0.km.cent[g], "probe"));
        note(`This dot's ${K.T} closest group centres (✕): it searches these ${K.T} groups only.`);
        setStats([["dots compared", 0], ["of all other dots", nf(P.length - 1)]]);
        await wait(2200, t);
        G.temp.innerHTML = "";
        marks.forEach(m => m.remove());
        const order = exPool.slice().sort((a, b) => dist(P[EX], P[a]) - dist(P[EX], P[b]));
        for (let i = 0; i < order.length; i++) {
          dotEl[order[i]].classList.add("checked");
          if (i % 4 === 3 || i === order.length - 1) {
            setStats([["dots compared", nf(i + 1)], ["of all other dots", nf(P.length - 1)]]);
            await wait(30, t);
          }
        }
        await wait(500, t);
        const cands = G0.cand.get(EX);
        for (const c of cands) { line(P[EX], P[c], "cand"); ring(c, "cand", 7); await wait(110, t); }
        setStats([["dots compared", nf(exPool.length)], ["of all other dots", nf(P.length - 1)],
                  ["candidates kept", K.KC], ["true closest found", `${exFound} of ${K.KC}`]]);
        note(`Compared with ${exPool.length} dots instead of ${P.length - 1}. Kept the ${K.KC} closest; ${exFound} of its true ${K.KC} closest are among them.`);
      },
    },
    {
      title: "Keep roads that go different ways",
      text: `<p>${K.KC} candidates is too many: each dot gets only <b>${K.D0} roads</b>. We go through the candidates from
        closest to farthest and <b>skip a candidate</b> if a road we already kept leads clearly closer to it: we can reach it
        through that road anyway (orange dotted line).</p><p>So the kept roads point in <b>different directions</b>. If fewer
        than ${K.D0} survive, the free slots are filled with the best skipped ones (long dashes).</p>`,
      fact: `<b>In the real project</b>The rule: skip candidate c if a kept road k has 1.2 × distance(k, c) ≤ distance(dot,
        c). In the code this is <code>α² (1 − k·c) ≤ 1 − p·c</code> with α = 1.2, the same thing for unit vectors. 40
        candidates become 32 roads.`,
      async run(t) {
        const cands = G0.cand.get(EX);
        setDotR(1.5);
        dotEl[EX].classList.add("ex");
        await zoom(boxAround([EX, ...cands]), 1100, t);
        dotEl[EX].setAttribute("r", 2.6);
        const lines = new Map(cands.map(c => [c, line(P[EX], P[c], "cand")]));
        setStats([["candidates", K.KC], ["kept", 0], ["skipped", 0], ["roads", `0 of ${K.D0}`]]);
        await wait(900, t);
        await animatePrune(EX, cands, exF, lines, t);
        setStats([["candidates", K.KC], ["kept", exF.kept.length], ["skipped", exF.cut.length],
                  ["roads", `${exF.keep.length} (${exF.refill.length} refilled)`]]);
      },
    },
    {
      title: "Make the roads two-way",
      text: `<p>So far a road goes one way: from a dot to the dots it chose. But other dots may have chosen <b>this</b> dot
        (green arrows). We add those as candidates too, up to ${K.D0} of them.</p><p>Its own roads + the incoming ones are
        sorted by distance and pruned again with the same rule, back to <b>${K.D0} roads</b>. Roads become more two-way, so a
        search can get back to dots that few others point to.</p>`,
      fact: `<b>In the real project</b>Up to 32 incoming roads; the union of up to 64 is pruned back to 32. Each edge list
        is 2.56 GB, so they are kept in temporary memory-mapped files on disk, deleted at the end. This step took about
        35 minutes.`,
      async run(t) {
        setDotR(1.5);
        dotEl[EX].classList.add("ex");
        dotEl[EX].setAttribute("r", 2.6);
        setViewBox(...boxAround([EX, ...G0.cand.get(EX)]));
        const own = new Map(exF.keep.map(c => [c, line(P[EX], P[c], "cand kept")]));
        setStats([["own roads", exF.keep.length], ["incoming", 0]]);
        await zoom(boxAround([EX, ...exU]), 900, t);
        await wait(600, t);
        for (const s of exInn) {
          inArrow(s, EX, 4, true);
          setStats([["own roads", exF.keep.length], ["incoming", exInn.indexOf(s) + 1]]);
          await wait(420, t);
        }
        await wait(900, t);
        const both = exInn.filter(s => exF.keep.includes(s)).length;
        setStats([["own roads", exF.keep.length], ["incoming", `${exInn.length} (${both} already own)`], ["together (no doubles)", exU.length]]);
        await wait(1200, t);
        G.temp.innerHTML = "";
        own.clear();
        const lines = new Map(exU.map(c => [c, line(P[EX], P[c], "cand")]));
        exU.filter(c => !exF.keep.includes(c)).forEach(c => ring(c, "final", 5));
        await wait(700, t);
        await animatePrune(EX, exU, exFin, lines, t, 330);
        const newOnes = fromOthers(EX).length;
        setStats([["own roads", exF.keep.length], ["incoming", exInn.length], ["together (no doubles)", exU.length],
                  ["final roads", `${exFin.keep.length} (${newOnes} new)`]]);
        await wait(2200, t);
        G.temp.innerHTML = ""; G.rings.innerHTML = ""; pulseEl = null;
        await zoom([0, 0, W, H], 1100, t);
        setDotR(4.3);
        show(G.e0);
        note(`Every dot now has ${K.D0} roads. Dots that only 1–2 others point to: ${lowBefore} before this step, ${lowAfter} after.`);
      },
    },
    {
      title: "Pack layer 0 into blocks on disk",
      text: `<p>Layer 0 is done, so it is written to disk. Every dot gets one <b>block</b> of the same size: the ids of its
        ${K.D0} neighbours. The <b>codes</b> go to a second file, <code>codes.bin</code>: one code per dot, stored once.</p>
        <p>Both files are in dot order, so the block of dot <i>i</i> starts at byte <i>i</i> × block size and its code at
        byte <i>i</i> × code size. A search can jump straight to either: no table of contents needed.</p>`,
      fact: `<b>In the real project</b>32 ids × 4 bytes = 128 bytes per dot: 20M × 128 B = 2.56 GB, split into
        <code>layer0_0.bin</code> and <code>layer0_1.bin</code> (10M dots each, 1.28 GB) so that no file is over GitHub's
        2 GB limit. <code>codes.bin</code> = 20M × 16 B = 320 MB. The whole index is 3.1 GB. Storing each code once (not
        inside every block that points to it) also means a search pays only for codes of dots it has not seen yet.`,
      async run(t) {
        show(G.dots, false); show(G.panel);
        const nb = G0.out.get(EX), bb = M.blockBytes[0];
        el("text", {x: 40, y: 60, class: "pdisp", "font-size": 22}, G.panel).textContent = `The block of dot #${EX}`;
        el("text", {x: 40, y: 86, class: "pmono", "font-size": 13}, G.panel).textContent = `its ${nb.length} roads, written as bytes; the codes go to codes.bin`;
        const x0 = 40, y0 = 112, wi = 70, wc = 64, gap = 4;
        el("text", {x: x0, y: y0 - 6, class: "pmono", "font-size": 12}, G.panel).textContent = `${nb.length} neighbour ids × 4 bytes`;
        const xc0 = x0 + nb.length * (wi + gap) + 10;
        el("text", {x: xc0, y: y0 - 6, class: "pmono", "font-size": 12}, G.panel).textContent = `codes.bin: their codes (stored once, not in the block)`;
        for (let i = 0; i < nb.length; i++) {
          el("rect", {x: x0 + i * (wi + gap), y: y0, width: wi, height: 44, rx: 5, class: "cell id"}, G.panel);
          el("text", {x: x0 + i * (wi + gap) + wi / 2, y: y0 + 27, "text-anchor": "middle", class: "pmono", "font-size": 14, fill: "#141b26"}, G.panel).textContent = nb[i];
          await wait(160, t);
        }
        for (let i = 0; i < nb.length; i++) {
          el("rect", {x: xc0 + i * (wc + gap), y: y0, width: wc, height: 44, rx: 5, class: "cell code"}, G.panel);
          el("text", {x: xc0 + i * (wc + gap) + wc / 2, y: y0 + 27, "text-anchor": "middle", class: "pmono", "font-size": 13, fill: "#141b26"}, G.panel).textContent = codeName(P[nb[i]]);
          await wait(160, t);
        }
        el("text", {x: x0, y: y0 + 72, class: "ptxt", "font-size": 15}, G.panel).textContent =
          `Block = ${nb.length} × 4 = ${bb} bytes. A search reads it, then reads codes only for roads to dots it has not seen yet.`;
        await wait(1400, t);
        // the file: all blocks, one after another
        const fy = 250, cols = 35, bw = 24, bh = 10, bgap = 2;
        el("text", {x: 40, y: fy, class: "pdisp", "font-size": 18}, G.panel).textContent = `layer 0 file: ${P.length} blocks in dot order`;
        const rows = Math.ceil(P.length / cols);
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const i = r * cols + c;
            if (i >= P.length) break;
            el("rect", {x: 40 + c * (bw + bgap), y: fy + 16 + r * (bh + bgap), width: bw, height: bh, rx: 1.5,
                        class: "blk" + (i === EX ? " on" : "")}, G.panel);
          }
          await wait(40, t);
        }
        const ry = fy + 16 + rows * (bh + bgap) + 30;
        el("text", {x: 40, y: ry, class: "ptxt", "font-size": 15}, G.panel).textContent =
          `The block of dot #${EX} (yellow) starts at byte ${EX} × ${bb} = ${nf(EX * bb)}. File size: ${P.length} × ${bb} = ${nf(P.length * bb)} bytes.`;
        writeFile("codes.bin"); writeFile("layer0_0.bin"); writeFile("layer0_1.bin");
        setStats([["block size", `${bb} B (real: 128)`], ["blocks", nf(P.length)]]);
      },
    },
    {
      title: "Highways: the same recipe, smaller",
      text: `<p>The highway dots get roads <b>the same way</b>: groups, candidates, pruning, two-way roads, but with only
        <b>${K.D1} roads</b> each. With fewer dots, the roads are long.</p><p>A highway block also stores where the same dot
        sits in the layer below, so a search can step down. Last, the starting points go into <code>top.bin</code> and 4
        shape numbers into <code>meta.bin</code>.</p>`,
      fact: `<b>In the real project</b>There are 2 highway layers (the toy needs 1): 625,000 dots in 520 groups and 19,531 dots
        in 16 groups, 16 roads each. Blocks are 324 bytes (4 + 16 × 4 + 16 × 16). Both took 75 seconds together, about 1% of
        the build. top.bin: 610 × (4 + 16) = 12,200 B; meta.bin: [16, 32, 16, 3].`,
      async run(t) {
        dotEl.forEach(d => d.classList.add("faded"));
        show(G.l1);
        note(`${M.layers[1].length} highway dots: fewer than 2 groups' worth, so 1 group: each one compares with all ${M.layers[1].length - 1} others.`);
        setStats([["highway dots", M.layers[1].length], ["groups", G1.nc]]);
        await wait(2300, t);
        show(G.e1);
        e1Lines.forEach(l => { l.style.opacity = 0; });
        for (let i = 0; i < e1Lines.length; i++) {
          e1Lines[i].style.opacity = "";
          if (i % 8 === 7) await wait(45, t);
        }
        setStats([["highway dots", M.layers[1].length], ["groups", G1.nc], ["roads each", K.D1],
                  ["block size", `${M.blockBytes[1]} B (real: 324)`]]);
        note(`Every highway dot has ${K.D1} long roads.`);
        writeFile("layer1.bin");
        await wait(900, t);
        writeFile("layer2.bin");
        await wait(900, t);
        show(G.top);
        writeFile("top.bin");
        note(`The ${M.layers[2].length} starting points: each saved with its code (here 4 + 2 = 6 bytes).`);
        await wait(1400, t);
        writeFile("meta.bin");
        note("meta.bin: code size, roads per dot, highway roads, number of graph layers. The index is complete.");
      },
    },
    {
      title: "Explore: click any dot",
      text: `<p>Click <b>any dot</b> to see how its roads were chosen:</p><p>shaded: the ${K.T} groups it searched ·
        dashed: its ${K.KC} candidates · <span style="color:var(--index)"><b>blue</b></span>: its final roads ·
        <span style="color:var(--exact)"><b>green arrows</b></span>: dots that chose it (incoming).</p>`,
      fact: `<b>In the real project</b>Every one of the 20,000,000 sentences went through exactly these steps, with 40
        candidates and 32 final roads. Every layer-0 dot ended with all 32 roads (minimum 32, average 32.0).`,
      async run() {
        renderDot(EX);
      },
    },
    {
      title: "The whole build at real size",
      text: `<p>On the real 20,000,000 sentences, the whole build took <b>2 hours 13 minutes</b> on a laptop (12 threads,
        16 GB of memory). Most of the time goes into grouping and into the two rounds of choosing roads on layer 0.</p>
        <p>When it ends nothing stays in memory: everything a question needs is in the index folder.
        <a href="../retrieve/index.html">See how a question uses it →</a></p>`,
      fact: `<b>In the real project</b>Measured: 7,969 seconds, peak Python memory 4.9 GB (traced). Index folder 3.1 GB.
        A question later reads only about 1.7 MB of it (at ef = 3,584).`,
      async run(t) {
        show(G.dots, false); show(G.panel);
        FILES.forEach(f => written.add(f.name)); renderFolder();
        const rows = [
          ["Learn code words + encode all rows", 259],
          ["Layer 0: split into 16,666 groups", 2393],
          ["Layer 0: candidates + pruning (7 passes)", 2660],
          ["Layer 0: two-way roads + pruning again", 2544],
          ["Layer 0: write 2.9 GB of files", 15],
          ["Layers 1 and 2: all steps", 98],
        ];
        const total = rows.reduce((a, r) => a + r[1], 0);
        el("text", {x: 40, y: 58, class: "pdisp", "font-size": 22}, G.panel).textContent = "Where the 2 h 13 min went";
        el("text", {x: 40, y: 84, class: "pmono", "font-size": 13}, G.panel).textContent = `minutes, measured on the 20M build (total ${nf(total)} s)`;
        const bx = 400, bmax = 470, max = Math.max(...rows.map(r => r[1]));
        for (let i = 0; i < rows.length; i++) {
          const [name, s] = rows[i], y = 118 + i * 54;
          el("text", {x: 40, y: y + 21, class: "ptxt", "font-size": 15}, G.panel).textContent = name;
          const bar = el("rect", {x: bx, y: y + 4, width: 0, height: 24, rx: 3, class: "tbar"}, G.panel);
          const lab = el("text", {x: bx + 8, y: y + 21, class: "pmono", "font-size": 13}, G.panel);
          const w = Math.max(3, bmax * s / max);
          for (let k = 1; k <= 12; k++) { bar.setAttribute("width", w * k / 12); await wait(18, t); }
          lab.setAttribute("x", bx + w + 8);
          lab.textContent = `${Math.max(1, Math.round(s / 60))} min · ${(100 * s / total).toFixed(0)}%`;
        }
        el("line", {x1: 40, y1: 452, x2: 960, y2: 452, stroke: "#d5dbe3"}, G.panel);
        el("text", {x: 40, y: 490, class: "pdisp", "font-size": 18}, G.panel).textContent =
          `Total ${nf(total)} s = 2 h 13 min · peak memory 4.9 GB · index folder 3.1 GB`;
        el("text", {x: 40, y: 522, class: "ptxt", "font-size": 15}, G.panel).textContent =
          "The build is allowed to use a lot of memory and time. The 200 MB and 3 s limits are for questions,";
        el("text", {x: 40, y: 546, class: "ptxt", "font-size": 15}, G.panel).textContent =
          "and a question only reads a few small blocks of these files.";
      },
    },
  ];

  // ---------------------------------------------------------------- interactive (scene 11)
  const EXPLORE = 10;
  function renderDot(id) {
    G.temp.innerHTML = ""; G.rings.innerHTML = ""; G.notes.innerHTML = ""; pulseEl = null;
    dotEl.forEach(d => d.setAttribute("class", "dot"));
    const groups = G0.groupsOf.get(id);
    drawGroups(G0, groups);
    dotEl[id].classList.add("ex");
    for (const c of G0.cand.get(id)) line(P[id], P[c], "cand");
    for (const c of G0.out.get(id)) line(P[id], P[c], "cand kept");
    for (const s of G0.inn.get(id)) inArrow(s, id);
    pulseAt(P[id]);
    const pool = groups.flatMap(g => G0.members[g]).filter(j => j !== id).length;
    const f = G0.fwd.get(id), fin = G0.out.get(id);
    setStats([["dots compared", `${pool} of ${P.length - 1}`], ["candidates → own roads", `${K.KC} → ${f.keep.length}`],
              ["incoming roads", G0.inn.get(id).length], ["final roads", `${fin.length} (${fromOthers(id).length} from incoming)`]]);
    const hw = M.layers[1].includes(id) ? (M.layers[2].includes(id) ? " · also a starting point" : " · also a highway dot") : "";
    note(`Dot #${id}, code ${codeName(P[id])}${hw}. Click another dot.`);
  }
  svg.addEventListener("click", (ev) => {
    if (current !== EXPLORE) return;
    const pt = svg.createSVGPoint();
    pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const id = P.reduce((b, q) => (dist(q, p) < dist(P[b], p) ? q.id : b), 0);
    if (dist(P[id], p) < 40) renderDot(id);
  });

  // ---------------------------------------------------------------- navigation
  const stepsBox = $("steps");
  scenes.forEach((s, i) => {
    const b = document.createElement("button");
    b.textContent = i + 1;
    b.title = s.title;
    b.setAttribute("aria-label", `Step ${i + 1}: ${s.title}`);
    b.addEventListener("click", () => { playing = false; updatePlay(); go(i); });
    stepsBox.appendChild(b);
  });
  function updatePlay() { $("play").textContent = playing ? "Pause" : "Play all"; }

  async function go(i) {
    current = Math.max(0, Math.min(scenes.length - 1, i));
    const t = ++token;
    const s = scenes[current];
    $("stepno").textContent = `Step ${current + 1} of ${scenes.length}`;
    $("title").textContent = s.title;
    $("text").innerHTML = s.text;
    $("fact").innerHTML = s.fact;
    [...stepsBox.children].forEach((b, j) => {
      b.className = j === current ? "now" : j < current ? "done" : "";
      if (j === current) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current");
    });
    $("back").disabled = current === 0;
    $("next").disabled = current === scenes.length - 1;
    svg.style.cursor = current === EXPLORE ? "pointer" : "";
    written.clear();
    FILES.forEach(f => { if (f.at < current) written.add(f.name); });
    renderFolder();
    resetAll();
    try {
      await s.run(t);
      if (playing && current < scenes.length - 1) {
        await wait(current === EXPLORE ? 5000 : 2800, t);
        go(current + 1);
      } else if (playing) { playing = false; updatePlay(); }
    } catch (e) {
      if (!(e instanceof Stop)) throw e;
    }
  }

  $("next").addEventListener("click", () => go(current + 1));
  $("back").addEventListener("click", () => go(current - 1));
  $("replay").addEventListener("click", () => go(current));
  $("play").addEventListener("click", () => {
    playing = !playing; updatePlay();
    if (playing) go(current === scenes.length - 1 ? 0 : current);
  });
  $("speed").addEventListener("change", (e) => { speed = +e.target.value; });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "ArrowRight") { playing = false; updatePlay(); go(current + 1); }
    if (e.key === "ArrowLeft") { playing = false; updatePlay(); go(current - 1); }
  });

  const start = Number(new URLSearchParams(location.search).get("step"));
  go(start >= 1 && start <= scenes.length ? start - 1 : 0);
})();
