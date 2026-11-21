"""Builds techniques/COMPARISON.md and techniques/comparison_recall_cost.png from
every technique's results/<db>_<set>.json and results/<db>_build.json.

The written analysis lives in techniques/comparison_notes.md and is placed at
the top of COMPARISON.md; everything below it is generated from the results.

Usage: python -m techniques.compare [--db subset_5M]
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# fixed identity: technique -> (label, colour slot, marker); never re-ordered
TECHS = [
    ("ivf_pq", "IVF-PQ", "#2a78d6", "o"),
    ("mstg", "MSTG", "#eb6834", "s"),
    ("hnsw", "HNSW-style graph", "#1baf7a", "^"),
    ("lsh", "LSH", "#eda100", "D"),
]
SETS = ["1234", "777"]
TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
INK, MUTED, GRID = "#262624", "#6b6a64", "#e6e5e0"


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fmt_cost(c):
    return f"{c:.2e}"


def plot(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, qset in zip(axes, SETS):
        for t in TARGETS:
            ax.axhline(t, color=GRID, lw=1, zorder=0)
        for key, label, color, marker in TECHS:
            r = results.get((key, qset))
            if not r:
                continue
            pts = sorted(r["points"], key=lambda p: p["cost"])
            x = [p["cost"] for p in pts]
            y = [p["recall"] for p in pts]
            ax.plot(x, y, color=color, lw=2, marker=marker, ms=8,
                    markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)
        ax.set_xscale("log")
        ax.set_ylim(0.5, 1.005)
        ax.set_title(f"Queries seed {qset}", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("cost per query (bytes_read + 100·dist_bytes/256), log scale",
                      color=MUTED, fontsize=9)
        ax.tick_params(colors=MUTED, labelsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(axis="x", which="major", color=GRID, lw=0.8)
    axes[0].set_ylabel("recall@10", color=MUTED, fontsize=9)
    for ax in axes:   # every line ends near recall 1.0, so a legend identifies them
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Recall vs cost on the 5M subset (grey lines = the 7 recall targets)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="subset_5M")
    a = ap.parse_args()

    results, builds = {}, {}
    for key, *_ in TECHS:
        for qset in SETS:
            r = load(os.path.join(HERE, key, "results", f"{a.db}_{qset}.json"))
            if r:
                results[(key, qset)] = r
        builds[key] = load(os.path.join(HERE, key, "results", f"{a.db}_build.json"))

    png = os.path.join(HERE, "comparison_recall_cost.png")
    plot(results, png)

    L = []
    notes = os.path.join(HERE, "comparison_notes.md")
    if os.path.exists(notes):
        L += [open(notes, encoding="utf-8").read().rstrip(), ""]
    else:
        L += ["# Technique comparison", ""]

    L += ["## Generated results", "",
          f"Database: `{a.db}`; 500 queries per set; score = mean over the 7 targets of "
          "10·log10(cheapest cost reaching the target), penalty 7.12e9 (lower is better). "
          "Every knob value tried counts as a candidate run, so this is the best score "
          "the sweep allows.", "",
          "![recall vs cost](comparison_recall_cost.png)", "",
          "### Score", "",
          "| Technique | score (1234) | score (777) | mean |", "|---|---|---|---|"]
    for key, label, *_ in TECHS:
        s = [results[(key, q)]["score"] for q in SETS if (key, q) in results]
        if s:
            cells = [f"{results[(key, q)]['score']:.2f}" if (key, q) in results else "–"
                     for q in SETS]
            L.append(f"| {label} | {' | '.join(cells)} | **{sum(s) / len(s):.2f}** |")

    for qset in SETS:
        L += ["", f"### Cheapest cost per target (queries {qset}) — cost (knob)", "",
              "| Technique | " + " | ".join(str(t) for t in TARGETS) + " |",
              "|---|" + "---|" * len(TARGETS)]
        for key, label, *_ in TECHS:
            r = results.get((key, qset))
            if not r:
                continue
            cells = []
            for p in r["per_target"]:
                cells.append("miss" if p["knob"] is None else f"{fmt_cost(p['cost'])} ({p['knob']})")
            L.append(f"| {label} | " + " | ".join(cells) + " |")

    L += ["", "### Build, size, speed, memory, rules", "",
          "| Technique | build time | build peak (traced) | index size | max query time | "
          "max query memory (traced) | no-cache audit |", "|---|---|---|---|---|---|---|"]
    for key, label, *_ in TECHS:
        b = builds.get(key)
        rs = [results[(key, q)] for q in SETS if (key, q) in results]
        if not rs:
            continue
        pts = [p for r in rs for p in r["points"]]
        audit = "pass" if not any(p["audit"] for p in pts) else "FAIL"
        bt = f"{b['build']['build_s'] / 60:.1f} min" if b and b.get("build") else "–"
        bm = f"{b['build']['build_peak_traced_mb']:,.0f} MB" if b and b.get("build") else "–"
        size = f"{rs[0]['index_size_mb']:,.0f} MB"
        L.append(f"| {label} | {bt} | {bm} | {size} | "
                 f"{max(p['max_ms'] for p in pts):,.0f} ms | "
                 f"{max(p['peak_mem_kb'] for p in pts) / 1024:,.1f} MB | {audit} |")

    for qset in SETS:
        L += ["", f"### All runs (queries {qset})", "",
              "| Technique | knob | recall | cost | bytes_read | dist_bytes | mean ms | max ms |",
              "|---|---|---|---|---|---|---|---|"]
        for key, label, *_ in TECHS:
            r = results.get((key, qset))
            if not r:
                continue
            for p in r["points"]:
                L.append(f"| {label} | {p['knob']} | {p['recall']:.4f} | {fmt_cost(p['cost'])} | "
                         f"{fmt_cost(p['bytes_read'])} | {fmt_cost(p['dist_bytes'])} | "
                         f"{p['mean_ms']:.0f} | {p['max_ms']:.0f} |")

    with open(os.path.join(HERE, "COMPARISON.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote techniques/COMPARISON.md and techniques/comparison_recall_cost.png")


if __name__ == "__main__":
    main()
