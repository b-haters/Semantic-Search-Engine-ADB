/* Scenes of the explainer. Each scene resets the map, then animates its own step.
 * All map behaviour comes from model.js (a small, real run of our algorithm). */
(function () {
  "use strict";
  const M = Toy.build();
  const P = M.P, W = Toy.W, H = Toy.H;
  const Q0 = {x: 200, y: 150};
  const EF0 = 24;
  const QTEXT = "Let's get out of here!";
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fmt = (x) => Math.round(x).toLocaleString("en-US");

  let speed = 1, token = 0, playing = false, current = 0;
  let q = {...Q0}, ef = EF0;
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
  ["grid", "e0", "e1", "temp", "dots", "l1", "top", "trail", "rings", "labels", "q", "panel"]
    .forEach(k => { G[k] = $("g-" + k); });
  const svg = $("stage");
  const show = (g, on = true) => g.classList.toggle("hidden", !on);

  // ---------------------------------------------------------------- static map
  for (let i = 1; i < M.LEVELS; i++) {
    el("line", {x1: i * W / M.LEVELS, y1: 0, x2: i * W / M.LEVELS, y2: H, class: "gridline"}, G.grid);
    el("line", {x1: 0, y1: i * H / M.LEVELS, x2: W, y2: i * H / M.LEVELS, class: "gridline"}, G.grid);
  }
  const edgeKey = new Set();
  for (const [a, nb] of M.g0) for (const b of nb) {
    const k = Math.min(a, b) + "-" + Math.max(a, b);
    if (edgeKey.has(k)) continue;
    edgeKey.add(k);
    el("line", {x1: P[a].x, y1: P[a].y, x2: P[b].x, y2: P[b].y, class: "e0"}, G.e0);
  }
  const e1Key = new Set();
  for (const [a, nb] of M.g1) for (const b of nb) {
    const k = Math.min(a, b) + "-" + Math.max(a, b);
    if (e1Key.has(k)) continue;
    e1Key.add(k);
    el("line", {x1: P[a].x, y1: P[a].y, x2: P[b].x, y2: P[b].y, class: "e1"}, G.e1);
  }
  const dotEl = P.map(p => {
    const c = el("circle", {r: 4.3, cx: 0, cy: 0, class: "dot"}, G.dots);
    c.style.transform = `translate(${p.x}px, ${p.y}px)`;
    return c;
  });
  M.L1.forEach(id => el("circle", {cx: P[id].x, cy: P[id].y, r: 6.5, class: "l1dot"}, G.l1));
  const topEl = new Map(M.TOP.map(id => [id, el("rect", {x: P[id].x - 8, y: P[id].y - 8, width: 16, height: 16, rx: 2, class: "topmark"}, G.top)]));
  M.TOPICS.forEach(t => {
    const x = Math.min(Math.max(t.x, 130), W - 130);
    el("text", {x, y: t.y - 6, "text-anchor": "middle", class: "lbl"}, G.labels).textContent = `“${t.label}”`;
  });
  function starPath(cx, cy, R = 14, r = 6) {
    let d = "";
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r : R;
      d += (i ? "L" : "M") + (cx + rr * Math.cos(a)).toFixed(1) + "," + (cy + rr * Math.sin(a)).toFixed(1);
    }
    return d + "Z";
  }
  function placeStar() {
    G.q.innerHTML = "";
    el("path", {d: starPath(q.x, q.y), class: "star"}, G.q);
    const right = q.x < W - 330;
    el("text", {x: q.x + (right ? 20 : -20), y: q.y + 5, "text-anchor": right ? "start" : "end", class: "lbl q"}, G.q)
      .textContent = `Question: “${QTEXT}”`;
  }

  // ---------------------------------------------------------------- helpers
  const truthOf = (qq) => P.map(p => p.id).sort((a, b) => Toy.dist(qq, P[a]) - Toy.dist(qq, P[b]) || a - b).slice(0, 10);
  const ring = (id, cls, r = 9.5) => el("circle", {cx: P[id].x, cy: P[id].y, r, class: "ring " + cls}, G.rings);
  const line = (a, b, cls, g = G.temp) => el("line", {x1: a.x, y1: a.y, x2: b.x, y2: b.y, class: cls}, g);
  function drawTrail(a, b, animate) {
    const len = Math.hypot(b.x - a.x, b.y - a.y);
    const l = el("line", {x1: a.x, y1: a.y, x2: b.x, y2: b.y, class: "trail"}, G.trail);
    if (animate && !reduced) {
      l.style.strokeDasharray = len;
      l.style.strokeDashoffset = len;
      l.getBoundingClientRect();
      l.style.transition = `stroke-dashoffset ${0.55 / speed}s ease-out`;
      l.style.strokeDashoffset = 0;
    }
    return l;
  }
  let pulseEl = null;
  function pulseAt(p) {
    if (pulseEl) pulseEl.remove();
    pulseEl = el("circle", {cx: p.x, cy: p.y, r: 15, class: "pulse"}, G.trail);
  }
  function note(text, x = 18, y = 30) {           // a small label box on the map
    const g = el("g", {}, G.temp);
    const t = el("text", {x: x + 10, y, class: "lbl"}, g);
    t.textContent = text;
    const b = t.getBBox();
    const r = el("rect", {x: b.x - 10, y: b.y - 6, width: b.width + 20, height: b.height + 12, rx: 7,
                          fill: "#fff", stroke: "#d5dbe3"});
    g.insertBefore(r, t);                         // box behind the text
    return g;
  }
  function setCounters(C, cost) {
    $("counters").hidden = false;
    $("c-blocks").textContent = fmt(C.blocks || 0);
    $("c-codes").textContent = fmt(C.codes || 0);
    $("c-exact").textContent = fmt(C.exact || 0);
    $("c-cost").textContent = fmt(cost || 0);
  }
  const costOf = (C) => (C.blocks || 0) * (M.D0 * 4 + M.D0 * 2) + (C.codes || 0) * 2 * 100 / 256 + (C.exact || 0) * (8 + 800 / 256);
  function setList(list, efN, fresh = new Set()) {
    $("listbox").hidden = false;
    const cells = $("cells");
    cells.innerHTML = "";
    for (let k = 0; k < efN; k++) {
      const d = document.createElement("div");
      const e = list[k];
      d.className = "cell" + (!e ? " empty" : e.open ? " open" : "") + (e && fresh.has(e.id) ? " new" : "");
      cells.appendChild(d);
    }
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

  function resetAll() {
    setViewBox(0, 0, W, H);
    setDotR(4.3);
    G.panel.innerHTML = ""; show(G.panel, false);
    [G.grid, G.e0, G.e1, G.l1, G.top, G.labels, G.q].forEach(g => show(g, false));
    show(G.dots, true);
    G.temp.innerHTML = ""; G.trail.innerHTML = ""; G.rings.innerHTML = "";
    pulseEl = null;
    dotEl.forEach((d, i) => {
      d.setAttribute("class", "dot");
      d.style.opacity = "";
      d.style.transform = `translate(${P[i].x}px, ${P[i].y}px)`;
    });
    G.e0.querySelectorAll("line").forEach(l => l.classList.remove("dim"));
    topEl.forEach(r => r.classList.remove("best"));
    $("counters").hidden = true; $("listbox").hidden = true; $("knob").hidden = true;
    placeStar();
  }

  // apply a finished search instantly (used to start a scene where the last one ended)
  function applyDescent(S) {
    for (const e of S.events) {
      if (e.type === "hop") drawTrail(P[e.from], P[e.to], false);
      if (e.type === "drop") pulseAt(P[e.node]);
    }
  }
  function applyBeam(S) {
    for (const e of S.events) {
      if (e.type !== "expand") continue;
      e.found.forEach(id => dotEl[id].classList.add("visited"));
      e.opened.forEach(id => { dotEl[id].classList.remove("visited"); dotEl[id].classList.add("opened"); });
    }
  }

  // bar values of an "embedding" (illustration only)
  function fakeEmbedding(seedText, base, noise) {
    let h = 2166136261;
    for (const ch of seedText) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
    let s = h >>> 0;
    const r = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const v = [];
    for (let i = 0; i < 64; i++) v.push((base ? base[i] : 0) + (r() * 2 - 1) * noise);
    const m = Math.max(...v.map(Math.abs));
    return v.map(x => x / m);
  }
  const EMB1 = fakeEmbedding("leave", null, 1);
  function drawBars(g, v, x0, yb, hmax, color, cls = "") {
    return v.map((val, i) => {
      const h = Math.max(2, Math.abs(val) * hmax);
      const r = el("rect", {x: x0 + i * 14.4, y: val > 0 ? yb - h : yb, width: 11.5, height: h, rx: 2,
                            fill: color, class: "bar " + cls}, g);
      r.style.opacity = 0;
      return r;
    });
  }

  // ---------------------------------------------------------------- scenes
  const S0 = Toy.search(M, Q0, EF0);
  const TRUTH0 = truthOf(Q0);

  const scenes = [
    {
      title: "A sentence becomes 64 numbers",
      text: `<p>A small AI model reads a sentence and turns it into a list of <b>64 numbers</b>. This list is called an
        <b>embedding</b>.</p><p>Sentences that mean similar things get similar numbers, even if they use different words.</p>`,
      fact: `<b>In the real project</b>Each sentence is 64 numbers of 4 bytes = 256 bytes. The database holds
        20,000,000 sentences from movie subtitles: 5.12 GB.`,
      async run(t) {
        show(G.dots, false); show(G.q, false); show(G.panel);
        const rows = [
          {s: "We have to leave tonight.", y: 60, v: EMB1, c: "#2b59c3"},
          {s: "We must go now.", y: 255, v: fakeEmbedding("go", EMB1, 0.32), c: "#5b7fd6"},
          {s: "I'm starving, let's eat.", y: 450, v: fakeEmbedding("eat", null, 1), c: "#8a95a6"},
        ];
        for (let r = 0; r < rows.length; r++) {
          const row = rows[r];
          const txt = el("text", {x: 38, y: row.y, class: "pdisp", "font-size": 26}, G.panel);
          for (let i = 1; i <= row.s.length; i++) { txt.textContent = `“${row.s.slice(0, i)}`; await wait(28, t); }
          txt.textContent = `“${row.s}”`;
          el("text", {x: 38, y: row.y + 26, class: "pmono", "font-size": 13}, G.panel).textContent = "the model turns it into 64 numbers:";
          const bars = drawBars(G.panel, row.v, 38, row.y + 100, 55, row.c);
          for (const b of bars) { b.style.opacity = 1; await wait(11, t); }
          if (r === 1) {
            el("text", {x: 962, y: 230, "text-anchor": "end", class: "ptxt", "font-size": 16, "font-weight": 700, fill: "#2b59c3"}, G.panel)
              .textContent = "similar meaning → similar numbers";
          }
          if (r === 2) {
            el("text", {x: 962, y: 425, "text-anchor": "end", class: "ptxt", "font-size": 16, "font-weight": 700}, G.panel)
              .textContent = "different meaning → different numbers";
          }
          await wait(500, t);
        }
        el("text", {x: 38, y: 625, class: "pmono", "font-size": 12}, G.panel).textContent =
          "(bar heights are an illustration: the real values come from the model)";
      },
    },
    {
      title: "Similar meaning, close together",
      text: `<p>Picture every sentence as a <b>dot on a map</b>. Dots that are close together are sentences with similar
        meaning.</p><p>A question becomes a dot too: the <b>star</b>. Our job is to find the <b>10 dots closest to the
        star</b> (the dashed green circles).</p>`,
      fact: `<b>In the real project</b>The real map has 64 directions instead of 2, and "close" is measured with cosine
        similarity. But the idea is exactly this: close = similar.`,
      async run(t) {
        dotEl.forEach(d => { d.style.opacity = 0; });
        for (let ti = -1; ti < M.TOPICS.length; ti++) {
          P.forEach((p, i) => { if (p.topic === ti) dotEl[i].style.opacity = 1; });
          await wait(260, t);
        }
        show(G.labels);
        await wait(900, t);
        show(G.q);
        pulseAt(q);
        await wait(1100, t);
        for (const id of TRUTH0) { ring(id, "truth"); await wait(110, t); }
      },
    },
    {
      title: "The slow way: check every dot",
      text: `<p>The simplest method measures the distance from the star to <b>every single dot</b>, then keeps the 10
        closest.</p><p>It is always right, but far too slow: every question has to read the whole database.</p>`,
      fact: `<b>In the real project</b>Checking all 20,000,000 sentences costs 7.12 billion per question (5 GB read).
        On our laptop that is about 17 seconds for one question.`,
      async run(t) {
        show(G.q);
        setCounters({}, 0);
        const order = P.map(p => p.id).sort((a, b) => P[a].x - P[b].x);
        const scan = el("line", {x1: 0, y1: 0, x2: 0, y2: H, stroke: "#0e8a6b", "stroke-width": 3}, G.temp);
        let k = 0;
        for (let x = 0; x <= W; x += 20) {
          scan.setAttribute("x1", x); scan.setAttribute("x2", x);
          while (k < order.length && P[order[k]].x <= x) { dotEl[order[k]].classList.add("checked"); k++; }
          setCounters({exact: k}, k * (8 + 800 / 256));
          await wait(45, t);
        }
        while (k < order.length) dotEl[order[k++]].classList.add("checked");
        setCounters({exact: P.length}, Toy.bruteCost(M));
        scan.remove();
        for (const id of TRUTH0) { ring(id, "found"); await wait(80, t); }
        note(`Found the 10 closest, but had to check all ${P.length} dots.`);
      },
    },
    {
      title: "Make every dot small: 16-byte codes",
      text: `<p>To save work, every embedding gets a <b>short code</b>. The 64 numbers are cut into <b>16 groups of 4</b>.
        Each group is replaced by the number (0–255) of the most similar "typical group" from a learned list.</p>
        <p>256 bytes become <b>16 bytes</b>. Codes are rough: on the map, every dot inside a square gets the same code.
        Good enough to <b>steer</b> the search, not to give the final answer.</p>`,
      fact: `<b>In the real project</b>Checking a full embedding costs 356 (256 bytes read + 100 for the math); checking a
        16-byte code costs about 22. That is 16 times cheaper.`,
      async run(t) {
        show(G.dots, false); show(G.q, false); show(G.panel);
        el("text", {x: 38, y: 70, class: "pdisp", "font-size": 24}, G.panel).textContent = "“We have to leave tonight.”";
        el("text", {x: 38, y: 98, class: "pmono", "font-size": 13}, G.panel).textContent = "64 numbers = 256 bytes";
        const bars = drawBars(G.panel, EMB1, 38, 200, 70, "#2b59c3");
        bars.forEach(b => { b.style.opacity = 1; });
        await wait(900, t);
        // open gaps between the 16 groups
        bars.forEach((b, i) => { b.style.transform = `translateX(${(Math.floor(i / 4) - 7.5) * 2.4}px)`; });
        await wait(900, t);
        for (let gi = 0; gi < 16; gi++) {
          const gx = 38 + gi * 4 * 14.4 + (gi - 7.5) * 2.4;
          el("rect", {x: gx, y: 300, width: 52, height: 40, rx: 6, class: "tile"}, G.panel);
          const code = Math.floor((EMB1[gi * 4] + 1.2) * 97 + (EMB1[gi * 4 + 2] + 1) * 41) % 256;
          el("text", {x: gx + 26, y: 326, "text-anchor": "middle", class: "pmono", "font-size": 15, fill: "#141b26"}, G.panel).textContent = code;
          el("line", {x1: gx + 26, y1: 278, x2: gx + 26, y2: 296, class: "arrow"}, G.panel);
          for (let j = 0; j < 4; j++) bars[gi * 4 + j].style.opacity = 0.3;
          await wait(130, t);
        }
        el("text", {x: 38, y: 375, class: "pmono", "font-size": 13}, G.panel).textContent = "16 codes = 16 bytes (each code says which typical group of 4 numbers is closest)";
        await wait(2200, t);
        // on the map: dots move to the centre of their code square
        show(G.panel, false); show(G.dots); show(G.grid);
        await wait(700, t);
        dotEl.forEach((d, i) => { d.style.transform = `translate(${P[i].code.x}px, ${P[i].code.y}px)`; });
        note("Each dot moves to its code: dots in the same square now look the same.");
        await wait(3200, t);
        dotEl.forEach((d, i) => { d.style.transform = `translate(${P[i].x}px, ${P[i].y}px)`; });
        G.temp.innerHTML = "";
        note("The exact positions are kept on disk too, for the final check.");
      },
    },
    {
      title: "Give every dot a few roads",
      text: `<p>Next, every dot is linked to a few nearby dots, like <b>roads between towns</b>.</p><p>We first look at its
        closest dots (dashed). Then we <b>skip a road</b> if we can already reach that dot through a road we kept: we keep
        roads that go in <b>different directions</b>. That way you can walk from any dot toward any place.</p>`,
      fact: `<b>In the real project</b>Each sentence gets 32 roads: one small disk block of 32 ids × 4 bytes =
        <strong>128 bytes</strong>. The 16-byte code of every sentence is stored once, in <code>codes.bin</code>, so a
        search reads a code only the first time it meets that dot.`,
      async run(t) {
        // an example dot with several roads cut
        const pick = P.filter(p => p.topic === 0).map(p => p.id)
          .map(id => ({id, n: Toy.pruneInfo(M, id).cut.length, d: Toy.dist(P[id], {x: 300, y: 240})}))
          .filter(o => o.n >= 5).sort((a, b) => a.d - b.d)[0].id;
        const info = Toy.pruneInfo(M, pick);
        const p = P[pick];
        setDotR(1.5);
        await zoom([p.x - 125, p.y - 80, 250, 160], 1100, t);
        dotEl[pick].classList.add("ex");
        dotEl[pick].setAttribute("r", 2.6);
        ring(pick, "final", 5);
        const lines = new Map();
        for (const c of info.cands) { lines.set(c, line(p, P[c], "cand")); await wait(90, t); }
        await wait(700, t);
        for (const c of info.cands) {
          const L = lines.get(c);
          const cut = info.cut.find(x => x.id === c);
          if (!cut || info.refill.includes(c)) { L.setAttribute("class", "cand kept"); await wait(380, t); continue; }
          const why = line(P[cut.by], P[c], "cand", G.temp);
          why.setAttribute("stroke", "#b4531f"); why.setAttribute("stroke-dasharray", "2 3"); why.setAttribute("stroke-width", 2);
          L.setAttribute("stroke", "#b4531f");
          await wait(420, t);
          L.setAttribute("class", "cand cut"); L.style.opacity = 0;
          why.style.transition = "opacity .8s"; why.style.opacity = 0;
          await wait(220, t);
        }
        await wait(1300, t);
        await zoom([0, 0, W, H], 1200, t);
        setDotR(4.3);
        G.rings.innerHTML = "";
        show(G.e0);
        note(`Every dot now has ${M.D0} roads.`);
      },
    },
    {
      title: "Add highways on top",
      text: `<p>We also make <b>smaller maps</b> with only a few of the dots, and give them their own roads. With fewer dots,
        the roads are long, like <b>highways</b>.</p><p>On top there is a short <b>list of starting points</b> (the black
        squares). From there, a few highway hops cross the whole map.</p>`,
      fact: `<b>In the real project</b>20,000,000 dots → 625,000 on the first highway layer → 19,531 on the second →
        a top list of 610 starting points. Each layer keeps 1 dot in 32.`,
      async run(t) {
        show(G.e0);
        G.e0.querySelectorAll("line").forEach(l => l.classList.add("dim"));
        dotEl.forEach(d => d.classList.add("faded"));
        await wait(700, t);
        show(G.l1); show(G.e1);
        note(`all dots: ${P.length}  →  highway dots: ${M.L1.length}`);
        await wait(1800, t);
        show(G.top);
        G.temp.innerHTML = "";
        note(`all dots: ${P.length}  →  highway dots: ${M.L1.length}  →  starting points: ${M.TOP.length}`);
      },
    },
    {
      title: "Search, part 1: take the highway",
      text: `<p>A question arrives (the star). First we compare it with <b>every starting point</b> (here ${M.TOP.length})
        by their codes and pick the closest one.</p><p>Then we follow highways: each hop opens one highway dot, looks at its
        roads, and moves to a neighbour that is <b>closer to the star</b>. When no road gets closer, we go down to the full
        map.</p><p>The counters: the starting points are <b>codes compared</b>; only highway hops count as <b>blocks read</b>.</p>`,
      fact: `<b>In the real project</b>The top list is one small file (610 starting points × (4-byte id + 16-byte code)
        = 12 KB): one read, then all 610 codes compared. Each highway hop then reads one 324-byte block, on 2 highway
        layers, before dropping to the full map.`,
      async run(t) {
        show(G.q); show(G.l1); show(G.e1); show(G.top);
        dotEl.forEach(d => d.classList.add("faded"));
        setCounters({}, 0);
        await wait(700, t);
        let cur = null, topNote = null;
        for (const e of S0.events) {
          if (e.type === "top") {
            const probes = e.nodes.map(id => line(q, P[id], "probe"));
            await wait(900, t);
            probes.forEach(l => l.remove());
            topEl.get(e.best).classList.add("best");
            cur = e.best; pulseAt(P[cur]);
            setCounters(e.C, costOf(e.C));
            topNote = note(`Compared all ${e.nodes.length} starting points by code (one read of the top list); 0 blocks opened.`);
            await wait(900, t);
          } else if (e.type === "hop" || e.type === "stay") {
            const from = e.type === "hop" ? e.from : e.node;
            const probes = e.look.map(id => line(P[from], P[id], "probe"));
            setCounters(e.C, costOf(e.C));
            await wait(650, t);
            probes.forEach(l => l.remove());
            if (e.type === "hop") { drawTrail(P[e.from], P[e.to], true); await wait(550, t); pulseAt(P[e.to]); await wait(350, t); }
            else { if (topNote) topNote.remove(); note("No road gets closer: go down to the full map."); await wait(1200, t); }
          } else if (e.type === "drop") {
            show(G.l1, false); show(G.e1, false); show(G.top, false);
            dotEl.forEach(d => d.classList.remove("faded"));
            show(G.e0);
            G.e0.querySelectorAll("line").forEach(l => l.classList.add("dim"));
          }
        }
      },
    },
    {
      title: "Search, part 2: explore around the question",
      text: `<p>On the full map we keep a <b>short list</b> of the best dots found so far. Its length is <b>ef</b> (here
        ${EF0}).</p><p>Again and again we <b>open</b> the best dots in the list that are not opened yet: one small read
        gives their roads. For neighbours we have <b>not seen before</b> we read their codes and score them. Neighbours
        that look close join the list, and the worst dots fall off the end.</p><p>We stop when every dot in the list has
        been opened.</p>`,
      fact: `<b>In the real project</b>Each opened dot is one 128-byte read, plus one 16-byte read per new neighbour.
        With ef = 3,584 a question opens about 3,900 dots out of 20,000,000 (up to 112 at a time, read in parallel) and
        reads about 45,000 codes: the other 79,000 roads lead to dots it has already seen, which cost nothing.`,
      async run(t) {
        show(G.q); show(G.e0);
        G.e0.querySelectorAll("line").forEach(l => l.classList.add("dim"));
        applyDescent(S0);
        const start = S0.events.find(e => e.type === "drop");
        let C = start.C;
        setCounters(C, costOf(C));
        setList([{id: start.node, open: false}], EF0);
        $("listlabel").textContent = `the short list (${EF0} slots): filled = opened, outline = waiting`;
        await wait(900, t);
        for (const e of S0.events) {
          if (e.type !== "expand") continue;
          G.temp.querySelectorAll(".probe").forEach(l => l.classList.add("old"));
          const found = new Set(e.found);
          e.opened.forEach(id => { dotEl[id].classList.remove("visited"); dotEl[id].classList.add("opened"); });
          for (const o of e.opened) for (const n of M.g0.get(o)) if (found.has(n)) line(P[o], P[n], "probe");
          e.found.forEach(id => dotEl[id].classList.add("visited"));   // looked at (stays light blue)
          setList(e.list, EF0, found);
          setCounters(e.C, costOf(e.C));
          await wait(850, t);
        }
        note("Every dot in the list is opened: stop.");
      },
    },
    {
      title: "Check the finalists exactly",
      text: `<p>Codes are rough, so we don't trust them for the final answer. We take the <b>best half of the list</b>
        (the finalists, black circles) and read their <b>exact positions</b>.</p><p>The 10 truly closest finalists are the
        answer (blue circles). Here it finds most of the true top 10 (dashed green); the orange ones were missed,
        because their codes made them look farther away than they are.</p>`,
      fact: `<b>In the real project</b>The best R = ef / 2 finalists (at most 4,000) are re-checked with their full
        256-byte vectors. This exact step is what makes the final order right.`,
      async run(t) {
        show(G.q); show(G.e0);
        G.e0.querySelectorAll("line").forEach(l => l.classList.add("dim"));
        applyDescent(S0); applyBeam(S0);
        const last = [...S0.events].reverse().find(e => e.type === "expand");
        setCounters(last.C, costOf(last.C));
        setList(last.list, EF0);
        $("listlabel").textContent = `the short list (${EF0} slots)`;
        await wait(800, t);
        const rr = S0.events.find(e => e.type === "rerank");
        for (const id of rr.finalists) { ring(id, "final", 12); await wait(70, t); }
        await wait(500, t);
        const exl = rr.finalists.map(id => line(q, P[id], "probe"));
        setCounters(rr.C, S0.cost);
        await wait(1100, t);
        exl.forEach(l => l.remove());
        G.rings.innerHTML = "";
        for (const id of rr.result) { dotEl[id].classList.add("opened"); ring(id, "found"); await wait(110, t); }
        await wait(600, t);
        for (const id of TRUTH0) ring(id, rr.result.includes(id) ? "truth" : "miss", rr.result.includes(id) ? 13 : 11);
        const hits = rr.result.filter(id => TRUTH0.includes(id)).length;
        note(`Found ${hits} of the true 10 closest, and opened only ${S0.opened.size} of ${P.length} dots.`);
      },
    },
    {
      title: "One knob: how wide to search (ef)",
      text: `<p><b>ef</b> is the length of the short list. A small ef is quick and cheap, but can miss some of the closest
        dots. A large ef explores more and finds almost all of them, but costs more.</p><p><b>Move the slider</b>, or
        <b>click anywhere on the map</b> to ask a different question.</p>`,
      fact: `<b>In the real project</b><table class="real"><tr><th>ef</th><th>recall</th><th>cost</th></tr>
        <tr><td>480</td><td>0.81</td><td>590,000</td></tr><tr><td>960</td><td>0.89</td><td>1.0 million</td></tr>
        <tr><td>3,584</td><td>0.97</td><td>3.4 million</td></tr><tr><td>16,384</td><td>0.994</td><td>13 million</td></tr>
        </table>The checking-everything way costs 7,120 million.`,
      async run() {
        $("knob").hidden = false;
        renderInteractive();
      },
    },
    {
      title: "The whole trip at real size",
      text: `<p>Putting it together, for one question on the real database of 20 million sentences.</p><p>Every step
        reads only small pieces of the index from disk, and nothing is remembered between questions: each question
        starts fresh.</p>`,
      fact: `<b>In the real project</b>Memory used per question: about 23 MB (the limit is 200 MB). Time: well under a
        second for most settings (the limit is 3 s).`,
      async run(t) {
        show(G.dots, false); show(G.q, false); show(G.panel);
        const boxes = [
          ["Embed", "→ 64 numbers", "the AI model"],
          ["Start", "610 codes checked", "pick the closest"],
          ["Highways", "2 smaller maps", "a few small reads"],
          ["Explore", "ef = 3,584", "opens ~3,800 dots"],
          ["Exact check", "1,792 finalists", "full vectors"],
          ["Answer", "top 10 sentences", "≈ 97% correct"],
        ];
        const bw = 148, gap = 22, x0 = (W - (6 * bw + 5 * gap)) / 2, y0 = 70;
        const rects = boxes.map((b, i) => {
          const x = x0 + i * (bw + gap);
          const r = el("rect", {x, y: y0, width: bw, height: 120, rx: 10, class: "box"}, G.panel);
          el("text", {x: x + 12, y: y0 + 32, class: "pdisp", "font-size": 19}, G.panel).textContent = b[0];
          el("text", {x: x + 12, y: y0 + 62, class: "ptxt", "font-size": 13}, G.panel).textContent = b[1];
          el("text", {x: x + 12, y: y0 + 90, class: "pmono", "font-size": 11.5}, G.panel).textContent = b[2];
          if (i < 5) el("line", {x1: x + bw + 3, y1: y0 + 60, x2: x + bw + gap - 3, y2: y0 + 60, class: "arrow"}, G.panel);
          return r;
        });
        const tok = el("circle", {cx: x0 + bw / 2, cy: y0 + 140, r: 7, fill: "#e0a100"}, G.panel);
        for (let i = 0; i < 6; i++) {
          rects.forEach((r, j) => r.classList.toggle("on", j === i));
          tok.setAttribute("cx", x0 + i * (bw + gap) + bw / 2);
          await wait(800, t);
        }
        rects.forEach(r => r.classList.add("on"));
        // cost comparison, linear scale
        const yb = 330, full = 900, xb = 50;
        el("text", {x: xb, y: yb - 22, class: "pdisp", "font-size": 20}, G.panel).textContent = "Cost of one question";
        el("text", {x: xb, y: yb + 6, class: "ptxt", "font-size": 14}, G.panel).textContent = "check every sentence";
        const b1 = el("rect", {x: xb, y: yb + 16, width: 0, height: 34, rx: 4, fill: "#8a95a6"}, G.panel);
        el("text", {x: xb, y: yb + 80, class: "pmono", "font-size": 13}, G.panel).textContent = "7,120,000,000";
        el("text", {x: xb, y: yb + 130, class: "ptxt", "font-size": 14}, G.panel).textContent = "our index (ef = 3,584)";
        const b2 = el("rect", {x: xb, y: yb + 140, width: 0, height: 34, rx: 2, fill: "#2b59c3"}, G.panel);
        el("text", {x: xb + 12, y: yb + 163, class: "pmono", "font-size": 13}, G.panel).textContent =
          "3,430,000   (0.05% of it: about 2,000 times cheaper)";
        for (let k = 1; k <= 30; k++) { b1.setAttribute("width", full * k / 30); await wait(25, t); }
        b2.setAttribute("width", 3);
        el("text", {x: xb, y: yb + 225, class: "ptxt", "font-size": 15}, G.panel).textContent =
          "It finds about 97 of every 100 true closest sentences, for a tiny fraction of the work.";
      },
    },
  ];

  // ---------------------------------------------------------------- interactive (scene 10)
  function renderInteractive() {
    G.temp.innerHTML = ""; G.trail.innerHTML = ""; G.rings.innerHTML = "";
    dotEl.forEach(d => d.setAttribute("class", "dot"));
    show(G.e0); G.e0.querySelectorAll("line").forEach(l => l.classList.add("dim"));
    placeStar(); show(G.q);
    const S = Toy.search(M, q, ef);
    S.visited.forEach(id => dotEl[id].classList.add("visited"));
    S.opened.forEach(id => { dotEl[id].classList.remove("visited"); dotEl[id].classList.add("opened"); });
    S.result.forEach(id => ring(id, "found"));
    S.truth.forEach(id => ring(id, S.result.includes(id) ? "truth" : "miss", S.result.includes(id) ? 13 : 11));
    setCounters(S.C, S.cost);
    const hits = Math.round(S.recall * 10);
    note(`ef = ${ef}: found ${hits} of the true 10 · opened ${S.opened.size} dots · cost ${fmt(S.cost)} (checking all: ${fmt(Toy.bruteCost(M))})`);
  }
  $("ef").addEventListener("input", (e) => {
    ef = +e.target.value;
    $("efout").textContent = ef;
    if (current === 9) renderInteractive();
  });
  svg.addEventListener("click", (ev) => {
    if (current !== 9) return;
    const pt = svg.createSVGPoint();
    pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    q = {x: Math.max(10, Math.min(W - 10, p.x)), y: Math.max(10, Math.min(H - 10, p.y))};
    renderInteractive();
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
    if (current !== 9) { q = {...Q0}; }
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
    resetAll();
    try {
      await s.run(t);
      if (playing && current < scenes.length - 1) {
        await wait(current === 9 ? 6000 : 2800, t);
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
