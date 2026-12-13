"use strict";

const steps = [
  {
    phase: "Offline index build · 1 of 4",
    title: "Start with the embedding database",
    copy: "The input contains 20 million English sentences. Each sentence is already represented by a 64-dimensional, unit-length float32 vector. The raw vectors stay in the database file; the index is built separately.",
    why: "The dataset is too large to compare every full vector for every query under the read, memory, and latency limits.",
    factTitle: "20M × 64",
    factCopy: "About 5.12 GB of raw float32 vectors."
  },
  {
    phase: "Offline index build · 2 of 4",
    title: "Cluster nearby vectors and reorder them",
    copy: "Spherical k-means groups similar vectors into 13,333 clusters. The cluster centers are ordered approximately like a short route, and vectors are laid out by that order. perm.bin remembers how each internal, reordered ID maps to its original database row.",
    why: "Search often visits nearby vectors. Keeping related data near one another can make disk access more efficient; the original row ID is recovered only for final candidates.",
    factTitle: "Cluster-TSP ordering",
    factCopy: "Improves physical locality without changing the original vector values."
  },
  {
    phase: "Offline index build · 3 of 4",
    title: "Build a navigable Vamana graph",
    copy: "The build creates neighbor links within overlapping shards, merges and prunes them to a degree-48 graph, then repairs connectivity. The stored core keeps 28 close edges plus 12 long-range highway edges. Eight middle edges are placed in an optional extension file.",
    why: "Close edges help refine a search locally; long-range links help it cross the graph quickly. Separating the extra eight edges saves reads for lower-effort queries.",
    factTitle: "40 + 8 edges",
    factCopy: "The extension tier is read only when the effective knob reaches 1100."
  },
  {
    phase: "Offline index build · 4 of 4",
    title: "Compress vectors and write the index",
    copy: "The encoder subtracts the dataset mean, normalizes, and applies a two-round randomized Hadamard transform. It writes a 12-byte first-stage code and an 18-byte refinement code per vector. A small degree-12 graph over 13,333 cluster medoids supports query routing.",
    why: "The first code is cheap to read and score. The second code is available for candidates whose first-stage score is not decisive.",
    factTitle: "About 3.43 GiB",
    factCopy: "The complete index is compact enough to keep each individual file under the 2 GB limit."
  },
  {
    phase: "Query · 1 of 4",
    title: "Prepare the query and choose entry points",
    copy: "For each call, the system reads the small metadata file, centers and transforms the query, and builds byte lookup tables. It greedily walks the medoid graph and selects three Layer-0 seeds.",
    why: "A few good starting nodes let the large graph search begin near relevant regions, without scanning a large table of entry points.",
    factTitle: "Small setup",
    factCopy: "Query state is created for this call rather than retained as an application cache."
  },
  {
    phase: "Query · 2 of 4",
    title: "Explore promising graph neighbors",
    copy: "A beam search expands promising nodes, scores newly encountered neighbors, and records visited IDs so a node is not scored twice. It can read the extra eight edges at high knob values. After enough expansion, ABS stopping halts when the frontier is sufficiently worse than the current tenth-best candidate.",
    why: "The knob trades work for recall: more exploration usually finds a better shortlist, but costs more reads and time.",
    factTitle: "Search, not a full scan",
    factCopy: "The graph guides the query through a small fraction of the 20 million vectors."
  },
  {
    phase: "Query · 3 of 4",
    title: "Use compact codes to screen candidates",
    copy: "Every new candidate is first scored from its 12-byte code. An error-bound upper estimate tells whether it could still beat the current threshold. Only candidates that could matter have their 18-byte extension code read for a more accurate score.",
    why: "The gate saves disk traffic by skipping refinement for candidates that cannot make the final shortlist.",
    factTitle: "12 B first, 18 B if needed",
    factCopy: "The score is approximate during navigation; the shortlist is intentionally kept small."
  },
  {
    phase: "Query · 4 of 4",
    title: "Rerank finalists against the original vectors",
    copy: "The system maps the shortlist's internal IDs back to original row IDs, reads the raw float32 vectors, and computes exact cosine scores in float64. It sorts by score and breaks ties using the lowest original row ID, then returns the top 10.",
    why: "Exact reranking corrects the final order among retrieved candidates. Since graph search is approximate, it cannot recover a true neighbor that never entered the shortlist.",
    factTitle: "Exact within the shortlist",
    factCopy: "The reported highest knob reached 0.9930 recall on test_1234, not a guarantee of perfect global recall."
  }
];

const cards = [...document.querySelectorAll(".flow-card")];
const backButton = document.querySelector("#back");
const nextButton = document.querySelector("#next");
const playButton = document.querySelector("#play");
const restartButton = document.querySelector("#restart");
const readout = document.querySelector("#step-readout");
const progress = document.querySelector("#progress");
const progressFill = document.querySelector("#progress-fill");
let current = 0;
let playTimer = null;

function renderStep(index) {
  current = Math.max(0, Math.min(steps.length - 1, index));
  const step = steps[current];

  document.querySelector("#phase").textContent = step.phase;
  document.querySelector("#detail-title").textContent = step.title;
  document.querySelector("#detail-copy").textContent = step.copy;
  document.querySelector("#detail-why").textContent = `Why it matters: ${step.why}`;
  document.querySelector("#fact-title").textContent = step.factTitle;
  document.querySelector("#fact-copy").textContent = step.factCopy;

  cards.forEach((card, index) => {
    card.classList.toggle("done", index < current);
    if (index === current) {
      card.setAttribute("aria-current", "step");
    } else {
      card.removeAttribute("aria-current");
    }
  });

  const percent = (current / (steps.length - 1)) * 100;
  progress.style.setProperty("--progress", `${percent}%`);
  progressFill.style.width = `${percent}%`;
  progress.setAttribute("aria-valuenow", String(current + 1));
  readout.textContent = `Step ${current + 1} of ${steps.length}`;
  backButton.disabled = current === 0;
  nextButton.disabled = current === steps.length - 1;
}

function stopPlaying() {
  if (playTimer !== null) {
    window.clearInterval(playTimer);
    playTimer = null;
  }
  playButton.setAttribute("aria-pressed", "false");
  playButton.textContent = "▶ Play all";
}

function advance() {
  if (current === steps.length - 1) {
    stopPlaying();
    return;
  }
  renderStep(current + 1);
  if (current === steps.length - 1) stopPlaying();
}

backButton.addEventListener("click", () => {
  stopPlaying();
  renderStep(current - 1);
});
nextButton.addEventListener("click", () => {
  stopPlaying();
  advance();
});
restartButton.addEventListener("click", () => {
  stopPlaying();
  renderStep(0);
});
playButton.addEventListener("click", () => {
  if (playTimer !== null) {
    stopPlaying();
    return;
  }
  if (current === steps.length - 1) renderStep(0);
  playButton.setAttribute("aria-pressed", "true");
  playButton.textContent = "⏸ Pause";
  playTimer = window.setInterval(advance, 3200);
});
cards.forEach(card => {
  card.addEventListener("click", () => {
    stopPlaying();
    renderStep(Number(card.dataset.step));
  });
});
document.addEventListener("keydown", event => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.target instanceof HTMLButtonElement) return;
  if (event.key === "ArrowRight") {
    stopPlaying();
    advance();
  } else if (event.key === "ArrowLeft") {
    stopPlaying();
    renderStep(current - 1);
  }
});

renderStep(0);
