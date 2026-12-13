"use strict";

const svgNs = "http://www.w3.org/2000/svg";
const colors = ["#315dcc", "#15765e", "#ab6812", "#8056b3", "#27859a"];
const steps = [
  {
    phase: "1 / 6 · The vectors",
    title: "Each sentence starts as a 64-number vector",
    description: "The database contains 20 million sentence embeddings. Each one is a row of 64 float32 values; the visualization shows only a few rows and a handful of dimensions so the shape is visible.",
    factTitle: "One row = one sentence",
    factCopy: "64 dimensions × 4 bytes = 256 bytes per original vector.",
    diagramTitle: "Source database → vector rows",
    subtitle: "Rows are vectors; each small cell stands for one dimension.",
    legend: [["#315dcc", "example dimensions"], ["#dce4f0", "remaining dimensions"]],
    draw: drawVectors
  },
  {
    phase: "2 / 6 · Cluster the geometry",
    title: "A cluster is a centroid plus its assigned vectors",
    description: "Spherical k-means assigns each vector to a nearby cluster center. Each cluster therefore contains many original sentence vectors, not just its centroid. There are 13,333 clusters; the dataset average is about 1,500 vectors per cluster, though cluster sizes vary.",
    factTitle: "13,333 clusters",
    factCopy: "Click a colored group to see illustrative member IDs and the centroid role.",
    diagramTitle: "Illustrative 2-D view of vector groups",
    subtitle: "Dots = member vectors · diamond = cluster centroid · sizes are illustrative.",
    legend: colors.map((color, i) => [color, `cluster ${String.fromCharCode(65 + i)}`]).concat([["#172033", "centroid"]]),
    draw: drawClusters
  },
  {
    phase: "3 / 6 · Order for disk locality",
    title: "Visit nearby centroids in sequence, then lay out their rows",
    description: "The build greedily orders cluster centroids by cosine proximity, like a short traveling-salesperson route. It then places the vectors of each cluster together in that order. perm.bin maps each reordered internal ID back to its original database row.",
    factTitle: "The order is physical",
    factCopy: "It changes where rows live on disk, not their embeddings or original IDs.",
    diagramTitle: "Centroid route → contiguous cluster runs",
    subtitle: "The connecting path is a simplified illustration of the greedy cosine ordering.",
    legend: [["#315dcc", "centroid route"], ["#dce4f0", "cluster's contiguous rows"], ["#ab6812", "internal → original ID"]],
    draw: drawOrdering
  },
  {
    phase: "4 / 6 · Build the Vamana roads",
    title: "Each vector becomes a node with useful neighbor links",
    description: "Trajectory Vamana proposes and prunes neighbor links to form a navigable graph. The compact on-disk core keeps 28 close edges and 12 long-range highway edges; eight middle edges are stored separately and used only at higher search effort.",
    factTitle: "40 core + 8 optional",
    factCopy: "25-bit packed IDs keep adjacency blocks compact; highway links preserve longer jumps.",
    diagramTitle: "A node's neighbors: local roads and shortcuts",
    subtitle: "Schematic graph: a node has many links; only the emphasized subset is shown.",
    legend: [["#aab5c5", "other graph links"], ["#315dcc", "close local links"], ["#ab6812", "long-range highways"], ["#8056b3", "optional middle edges"]],
    draw: drawGraph
  },
  {
    phase: "5 / 6 · Compress for cheap scoring",
    title: "A fast code first; a refinement code only when useful",
    description: "Vectors are mean-centered, normalized, and rotated by a two-round randomized Hadamard transform. The first file stores 64 sign bits plus two fp16 values (12 bytes). The extension stores 2-bit residual information plus an fp16 scale (18 bytes).",
    factTitle: "12 B + 18 B per vector",
    factCopy: "The first-stage error bound can skip the extension read when a candidate cannot beat the current threshold.",
    diagramTitle: "One 64-D vector becomes two disk records",
    subtitle: "The bit patterns are conceptual; stored codes are derived from the transformed centered vector.",
    legend: [["#315dcc", "stage-1 sign bits"], ["#8056b3", "stage-2 residual bits"], ["#e6ebf2", "not read for every candidate"]],
    draw: drawCodes
  },
  {
    phase: "6 / 6 · Follow a query",
    title: "Route, explore, gate, then exactly rerank finalists",
    description: "A small degree-12 medoid graph chooses three Layer-0 seeds. Beam search walks the Vamana graph and uses 1-bit codes on new neighbors. Only candidates that pass the error-bound gate get stage-2 codes. The final shortlist is mapped back to original rows and rescored using raw vectors.",
    factTitle: "Exact scores, approximate retrieval",
    factCopy: "Reranking is exact for candidates found by search; graph search can still miss a true global neighbor.",
    diagramTitle: "One query through the two-level index",
    subtitle: "Blue = navigation · purple = gated refinement · green = exact final scoring.",
    legend: [["#315dcc", "navigation / stage 1"], ["#8056b3", "stage-2 refinement"], ["#15765e", "exact raw-vector rerank"], ["#ab6812", "query"]],
    draw: drawQuery
  }
];

const drawing = document.querySelector("#drawing");
const navButtons = [...document.querySelectorAll(".stepnav button")];
const backButton = document.querySelector("#back");
const nextButton = document.querySelector("#next");
const playButton = document.querySelector("#play");
let current = 0;
let playTimer = null;
let activeCluster = 0;

function node(name, attrs = {}, parent = drawing) {
  const element = document.createElementNS(svgNs, name);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "text") element.textContent = value;
    else if (key === "className") element.setAttribute("class", value);
    else element.setAttribute(key, value);
  }
  parent.appendChild(element);
  return element;
}

function text(x, y, value, className = "s-label", parent = drawing, attrs = {}) {
  return node("text", { x, y, text: value, className, ...attrs }, parent);
}

function line(x1, y1, x2, y2, stroke, width = 2, extra = {}) {
  return node("line", { x1, y1, x2, y2, stroke, "stroke-width": width, ...extra });
}

function box(x, y, width, height, fill = "#fff", stroke = "#d7dfeb", radius = 10, extra = {}) {
  return node("rect", { x, y, width, height, rx: radius, fill, stroke, "stroke-width": 1.5, ...extra });
}

function dot(x, y, fill, radius = 6, extra = {}) {
  return node("circle", { cx: x, cy: y, r: radius, fill, ...extra });
}

function group(extra = {}) {
  return node("g", { className: "enter", ...extra });
}

function drawVectors() {
  box(34, 55, 330, 380, "#fff", "#cad4e2", 14);
  text(58, 88, "OpenSubtitles embeddings", "s-label");
  text(58, 111, "20,000,000 rows · 64 float32 values each", "s-small");
  for (let r = 0; r < 5; r += 1) {
    const y = 143 + r * 52;
    box(53, y, 292, 40, r === 2 ? "#eaf0ff" : "#f9fbfe", r === 2 ? "#315dcc" : "#e0e6ef", 7);
    text(64, y + 24, `row ${String(r + 1).padStart(2, "0")}`, "s-mono");
    for (let c = 0; c < 10; c += 1) {
      const shade = c < 4 ? colors[(r + c) % colors.length] : "#dce4f0";
      box(137 + c * 19, y + 10, 14, 20, shade, "none", 3);
    }
    text(334, y + 24, "…", "s-small");
  }
  text(58, 420, "Each row stands for one sentence's embedding.", "s-small");

  line(390, 240, 485, 240, "#66748a", 3, { "marker-end": "url(#arrow)" });
  text(402, 218, "one row", "s-small");
  box(510, 86, 440, 290, "#fff", "#cad4e2", 14);
  text(536, 121, "One vector x", "s-label");
  text(536, 144, "64 coordinates in a 64-dimensional space", "s-small");
  for (let i = 0; i < 16; i += 1) {
    const x = 538 + i * 24;
    const h = 34 + ((i * 13 + 19) % 70);
    const y = 300 - h;
    node("rect", { x, y, width: 15, height: h, rx: 4, fill: i < 5 ? colors[i % 5] : "#b9c7dc", opacity: .92 });
  }
  line(538, 302, 914, 302, "#9aa7ba", 1.5);
  text(538, 332, "d₁", "s-tiny");
  text(700, 332, "…", "s-small");
  text(896, 332, "d₆₄", "s-tiny");
  box(538, 350, 376, 1, "#e0e6ef", "none", 0);
  text(538, 394, "float32 = 4 bytes per coordinate · 256 bytes per row", "s-small");
  text(538, 420, "All vectors are unit-normalized in this dataset.", "s-small");
}

const clusterCenters = [[170, 170], [405, 145], [680, 180], [300, 360], [680, 365]];
const clusterOffsets = [
  [[-58, -22], [-31, 25], [-3, -37], [31, 12], [59, -14], [-18, 54], [44, 49], [-68, 23], [12, 4]],
  [[-55, 14], [-25, -28], [0, 30], [33, -21], [62, 16], [-44, 47], [44, 48], [5, -55], [-69, -18]],
  [[-53, -20], [-20, 33], [8, -38], [37, 15], [60, -8], [-38, 51], [40, 48], [0, 4], [-65, 17]],
  [[-54, 18], [-28, -30], [3, 32], [34, -22], [57, 13], [-45, 50], [45, 48], [11, -52], [-66, -17]],
  [[-56, -18], [-26, 29], [5, -35], [35, 18], [63, -5], [-39, 49], [44, 46], [0, 5], [-66, 20]]
];

function drawClusters() {
  text(34, 43, "Illustrative map of vectors grouped by similarity", "s-label");
  clusterCenters.forEach(([cx, cy], clusterIndex) => {
    const color = colors[clusterIndex];
    const outer = node("g", { className: "cluster-choice enter", tabindex: "0", role: "button", "aria-label": `Inspect illustrative cluster ${String.fromCharCode(65 + clusterIndex)}`, "data-cluster": clusterIndex });
    node("ellipse", { cx, cy, rx: 92, ry: 75, fill: color, "fill-opacity": .09, stroke: color, "stroke-width": 2, "stroke-dasharray": "5 4", className: "cluster-outline" }, outer);
    clusterOffsets[clusterIndex].forEach(([dx, dy], pointIndex) => {
      dot(cx + dx, cy + dy, color, pointIndex === 0 ? 6 : 5, { opacity: .78 });
    });
    node("path", { d: `M ${cx} ${cy - 9} L ${cx + 9} ${cy} L ${cx} ${cy + 9} L ${cx - 9} ${cy} Z`, fill: "#fff", stroke: "#172033", "stroke-width": 2 }, outer);
    text(cx - 36, cy + 101, `Cluster ${String.fromCharCode(65 + clusterIndex)}`, "s-small");
    outer.addEventListener("click", () => selectCluster(clusterIndex));
    outer.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectCluster(clusterIndex);
      }
    });
  });
  box(788, 71, 185, 348, "#fff", "#d7dfeb", 12);
  text(808, 103, `Cluster ${String.fromCharCode(65 + activeCluster)}`, "s-label");
  text(808, 126, "WHAT IT CONTAINS", "s-tiny");
  const firstId = String(421 + activeCluster * 137).padStart(5, "0");
  const nextId = String(422 + activeCluster * 137).padStart(5, "0");
  const memberIds = [`members: ${firstId}, ${nextId}, …`, "each ID → one 64-D vector", "assigned near this centroid", "centroid summarizes members", "cluster sizes can vary"];
  memberIds.forEach((value, i) => {
    const y = 160 + i * 43;
    box(802, y - 18, 157, 34, i === 3 ? "#fff4dc" : "#f7f9fc", "none", 6);
    text(812, y + 3, value, "s-tiny");
  });
  text(808, 400, "≈1,500 members on average", "s-small");
}

function selectCluster(index) {
  activeCluster = index;
  render(current);
}

function drawOrdering() {
  text(35, 43, "1 · Centroids are connected in a greedy cosine-neighbor route", "s-label");
  const centers = [[120, 132], [260, 100], [385, 173], [540, 108], [690, 157], [865, 111]];
  const order = [0, 1, 2, 3, 4, 5];
  const path = centers.map(([x, y], i) => `${i ? "L" : "M"} ${x} ${y}`).join(" ");
  node("path", { d: path, fill: "none", stroke: "#315dcc", "stroke-width": 4, "marker-end": "url(#arrow-blue)", className: "route-draw" });
  centers.forEach(([x, y], i) => {
    dot(x, y, colors[i % colors.length], 14, { className: "pulse", stroke: "#fff", "stroke-width": 3 });
    text(x - 6, y + 4, String(order[i] + 1), "s-tiny", drawing, { fill: "#fff", "font-weight": "800" });
  });
  text(36, 235, "2 · Store each cluster's member rows together in visit order", "s-label");
  const clusterColors = [colors[0], colors[1], colors[2], colors[3], colors[4], colors[0]];
  let x = 42;
  clusterColors.forEach((color, i) => {
    const width = i === 2 || i === 4 ? 150 : 135;
    box(x, 270, width, 71, `${color}18`, color, 8);
    text(x + 12, 294, `cluster ${i + 1}`, "s-small");
    for (let j = 0; j < 5; j += 1) {
      box(x + 12 + j * 22, 307, 17, 18, j === 0 ? color : "#fff", color, 3);
    }
    text(x + 12, 361, "contiguous internal IDs", "s-tiny");
    x += width + 10;
  });
  box(43, 398, 913, 64, "#fff", "#d7dfeb", 9);
  text(60, 422, "perm.bin", "s-mono");
  text(60, 446, "internal ID", "s-tiny");
  text(243, 446, "0", "s-mono");
  text(335, 446, "1", "s-mono");
  text(427, 446, "2", "s-mono");
  text(519, 446, "3", "s-mono");
  text(611, 446, "…", "s-mono");
  text(744, 446, "original row ID", "s-tiny");
  text(851, 446, "7821 · 93 · 4510 · …", "s-mono");
  line(183, 433, 719, 433, "#ab6812", 2, { "marker-end": "url(#arrow)" });
}

function drawGraph() {
  const nodes = [[500, 247], [320, 125], [353, 335], [655, 114], [678, 344], [205, 244], [808, 235], [488, 93], [510, 392], [132, 111], [862, 372]];
  const core = [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6]];
  const highways = [[0, 9], [0, 10]];
  const extensions = [[0, 7], [0, 8]];
  const edges = (pairs, color, width, dashed = false) => pairs.forEach(([a, b], i) => {
    const [x1, y1] = nodes[a];
    const [x2, y2] = nodes[b];
    line(x1, y1, x2, y2, color, width, { opacity: .82, ...(dashed ? { "stroke-dasharray": "7 5" } : {}), className: i === 0 ? "route-draw" : "" });
  });
  edges(core, "#9eaabc", 2);
  edges(extensions, "#8056b3", 3, true);
  edges(highways, "#ab6812", 4);
  core.slice(0, 4).forEach(([a, b]) => {
    const [x1, y1] = nodes[a];
    const [x2, y2] = nodes[b];
    line(x1, y1, x2, y2, "#315dcc", 3);
  });
  nodes.forEach(([x, y], i) => {
    const fill = i === 0 ? "#172033" : colors[i % colors.length];
    dot(x, y, fill, i === 0 ? 16 : 11, { stroke: "#fff", "stroke-width": 3 });
    if (i === 0) text(x - 34, y + 37, "this node u", "s-small");
  });
  box(38, 408, 925, 54, "#fff", "#d7dfeb", 9);
  text(58, 432, "On disk per node:", "s-small");
  text(196, 432, "28 close", "s-mono", drawing, { fill: "#315dcc", "font-weight": "700" });
  text(314, 432, "+", "s-small");
  text(337, 432, "12 tail highways", "s-mono", drawing, { fill: "#ab6812", "font-weight": "700" });
  text(520, 432, "core record = 40 packed IDs (125 B)", "s-small");
  text(196, 451, "8 middle edges in optional file (25 B)", "s-mono", drawing, { fill: "#8056b3", "font-weight": "700" });
}

function drawCodes() {
  box(30, 94, 206, 300, "#fff", "#d7dfeb", 13);
  text(52, 127, "Original vector x", "s-label");
  for (let i = 0; i < 12; i += 1) {
    const height = 28 + ((i * 19 + 21) % 96);
    node("rect", { x: 52 + i * 13, y: 306 - height, width: 8, height, rx: 3, fill: i % 3 === 0 ? "#315dcc" : "#9eacc2" });
  }
  line(50, 309, 210, 309, "#9aa7ba", 1);
  text(52, 338, "64 dimensions", "s-small");
  text(52, 361, "subtract mean µ", "s-mono");
  text(52, 381, "normalize + rotate", "s-mono");

  line(247, 241, 307, 241, "#66748a", 3, { "marker-end": "url(#arrow)" });
  box(320, 72, 220, 338, "#f7f9ff", "#315dcc", 13);
  text(341, 105, "Stage 1 · read first", "s-label");
  text(341, 130, "64 sign bits", "s-small");
  for (let i = 0; i < 64; i += 1) {
    const row = Math.floor(i / 16);
    const col = i % 16;
    const bit = (i * 7 + Math.floor(i / 3)) % 2;
    box(342 + col * 11, 151 + row * 22, 8, 15, bit ? "#315dcc" : "#e6ebf2", bit ? "#315dcc" : "#d7dfeb", 2);
  }
  text(341, 260, "8 B signs + 4 B scales", "s-mono");
  box(341, 278, 177, 69, "#fff", "#dce4f0", 7);
  text(354, 302, "error-bound check", "s-small");
  text(354, 326, "could candidate still win?", "s-tiny");
  text(341, 383, "12 bytes / vector", "s-label");

  line(552, 241, 607, 241, "#8056b3", 3, { "marker-end": "url(#arrow)" });
  text(556, 218, "if needed", "s-tiny");
  box(620, 72, 345, 338, "#fbf8ff", "#8056b3", 13);
  text(642, 105, "Stage 2 · selective refinement", "s-label");
  text(642, 130, "2-bit residual extension", "s-small");
  for (let i = 0; i < 64; i += 1) {
    const row = Math.floor(i / 16);
    const col = i % 16;
    const active = i < 42;
    box(643 + col * 17, 155 + row * 25, 13, 17, active ? "#8056b3" : "#e6ebf2", active ? "#8056b3" : "#d7dfeb", 3);
  }
  text(642, 275, "16 B packed extension + 2 B scale", "s-mono");
  box(642, 298, 285, 49, "#fff", "#e0d9eb", 7);
  text(656, 328, "Refine only survivors of the gate", "s-small");
  text(642, 383, "18 bytes / vector", "s-label");
  text(338, 442, "Lookup tables score packed bytes without unpacking every vector bit-by-bit.", "s-small");
}

function drawQuery() {
  const stageY = 62;
  box(30, stageY, 190, 130, "#fff", "#d7dfeb", 11);
  text(48, 91, "QUERY", "s-tiny");
  text(48, 119, "question → 64-D vector", "s-small");
  for (let i = 0; i < 12; i += 1) {
    box(48 + i * 12, 137, 8, 25, i < 4 ? "#ab6812" : "#dce4f0", "none", 2);
  }
  text(48, 180, "center + rotate", "s-tiny");

  box(265, stageY, 200, 130, "#f8faff", "#315dcc", 11);
  text(283, 91, "L1 MEDOID GRAPH", "s-tiny");
  const medoids = [[300, 129], [355, 117], [419, 137], [328, 164], [393, 172]];
  [[0, 1], [1, 2], [0, 3], [3, 4], [4, 2], [1, 4]].forEach(([a, b]) => line(medoids[a][0], medoids[a][1], medoids[b][0], medoids[b][1], "#aab7ca", 2));
  medoids.forEach(([x, y], i) => dot(x, y, i === 3 ? "#ab6812" : "#315dcc", i === 3 ? 8 : 6, { stroke: "#fff", "stroke-width": 2 }));
  text(283, 181, "walk → choose 3 seeds", "s-tiny");

  box(510, stageY, 455, 205, "#fff", "#d7dfeb", 11);
  text(529, 91, "LAYER 0 · VAMANA BEAM SEARCH", "s-tiny");
  const graphNodes = [[566, 143], [642, 119], [696, 168], [766, 123], [838, 159], [906, 120], [616, 220], [700, 238], [789, 216], [884, 241]];
  const graphEdges = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [0, 6], [6, 7], [7, 8], [8, 9], [2, 7], [4, 8], [1, 4]];
  graphEdges.forEach(([a, b]) => line(graphNodes[a][0], graphNodes[a][1], graphNodes[b][0], graphNodes[b][1], "#bdc7d5", 1.5));
  [[0, 1], [1, 2], [2, 3], [2, 7], [7, 8]].forEach(([a, b], i) => line(graphNodes[a][0], graphNodes[a][1], graphNodes[b][0], graphNodes[b][1], "#315dcc", i === 3 ? 3 : 2.5, { className: "flow-dash" }));
  graphNodes.forEach(([x, y], i) => dot(x, y, i === 0 || i === 6 ? "#ab6812" : (i === 7 || i === 8 ? "#8056b3" : "#315dcc"), i === 0 || i === 6 ? 8 : 6, { stroke: "#fff", "stroke-width": 2 }));
  text(529, 245, "expand best frontier nodes · visited IDs prevent repeats", "s-tiny");

  line(116, 218, 116, 288, "#66748a", 3, { "marker-end": "url(#arrow)" });
  line(365, 218, 365, 288, "#315dcc", 3, { "marker-end": "url(#arrow-blue)" });
  line(734, 282, 734, 312, "#8056b3", 3, { "marker-end": "url(#arrow)" });

  box(31, 305, 276, 119, "#f4f7fc", "#cdd7e6", 11);
  text(49, 335, "Stage 1 scores new neighbors", "s-small");
  text(49, 362, "12 B code → upper-bound gate", "s-mono");
  text(49, 391, "reject weak candidates without 18 B read", "s-tiny");
  box(339, 305, 276, 119, "#fbf8ff", "#d8caeb", 11);
  text(357, 335, "Stage 2 refines survivors", "s-small");
  text(357, 362, "18 B code → better shortlist score", "s-mono");
  text(357, 391, "ABS rule can stop graph expansion", "s-tiny");
  box(647, 305, 319, 119, "#f1faf6", "#b8ddcf", 11);
  text(665, 335, "Exact rerank finalists", "s-small");
  text(665, 362, "perm.bin → original IDs → raw vectors", "s-mono");
  text(665, 391, "float64 cosine → sort → return top 10", "s-tiny");
}

function renderLegend(entries) {
  const legend = document.querySelector("#legend");
  legend.replaceChildren();
  entries.forEach(([color, label]) => {
    const item = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.className = "swatch";
    swatch.style.background = color;
    item.append(swatch, document.createTextNode(label));
    legend.appendChild(item);
  });
}

function render(index) {
  current = Math.max(0, Math.min(steps.length - 1, index));
  const step = steps[current];
  document.querySelector("#phase").textContent = step.phase;
  document.querySelector("#title").textContent = step.title;
  document.querySelector("#description").textContent = step.description;
  document.querySelector("#fact-title").textContent = step.factTitle;
  document.querySelector("#fact-copy").textContent = step.factCopy;
  document.querySelector("#diagram-title").textContent = step.diagramTitle;
  document.querySelector("#diagram-subtitle").textContent = step.subtitle;
  drawing.replaceChildren();
  step.draw();
  renderLegend(step.legend);
  navButtons.forEach((button, buttonIndex) => {
    if (buttonIndex === current) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  });
  document.querySelector("#readout").textContent = `Step ${current + 1} of ${steps.length}`;
  backButton.disabled = current === 0;
  nextButton.disabled = current === steps.length - 1;
}

function stopPlaying() {
  if (playTimer !== null) {
    window.clearInterval(playTimer);
    playTimer = null;
  }
  playButton.setAttribute("aria-pressed", "false");
  playButton.textContent = "▶ Play";
}

function advance() {
  if (current === steps.length - 1) {
    stopPlaying();
    return;
  }
  render(current + 1);
  if (current === steps.length - 1) stopPlaying();
}

backButton.addEventListener("click", () => {
  stopPlaying();
  render(current - 1);
});
nextButton.addEventListener("click", () => {
  stopPlaying();
  advance();
});
playButton.addEventListener("click", () => {
  if (playTimer !== null) {
    stopPlaying();
    return;
  }
  if (current === steps.length - 1) render(0);
  playButton.textContent = "⏸ Pause";
  playButton.setAttribute("aria-pressed", "true");
  playTimer = window.setInterval(advance, 4300);
});
navButtons.forEach(button => button.addEventListener("click", () => {
  stopPlaying();
  render(Number(button.dataset.step));
}));
document.addEventListener("keydown", event => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.target instanceof HTMLButtonElement) return;
  if (event.key === "ArrowRight") {
    stopPlaying();
    advance();
  } else if (event.key === "ArrowLeft") {
    stopPlaying();
    render(current - 1);
  }
});

render(0);
