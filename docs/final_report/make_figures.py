"""Generate the report's vector architecture and quantitative figures."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "artifacts/final_results"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "C0": "#6B7280",
    "C1": "#111827",
    "C2": "#F59E0B",
    "C3": "#2563EB",
}


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def box(ax, xy, width, height, text, face, edge="#334155", fontsize=7):
    patch = FancyBboxPatch(
        xy, width, height,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        linewidth=1.1, edgecolor=edge, facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text,
            ha="center", va="center", fontsize=fontsize, weight="bold")
    return patch


def arrow(ax, start, end, color="#475569"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=10,
        linewidth=1.2, color=color, shrinkA=2, shrinkB=2,
    ))


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.15, 2.25))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    width = 1.30
    height = 0.92
    y = 1.08
    xs = [0.08, 1.77, 3.46, 5.15, 6.84, 8.53]
    labels = [
        "6 camera\nviews",
        "Frozen\nSenna-VLM",
        "Speed + path\nmeta-action",
        "32-D action\nembeddings\n+ MLP",
        "Residual add\nto ego\nfeature",
        "Frozen\nVAD-Tiny",
    ]
    faces = ["#E0F2FE", "#DBEAFE", "#FEF3C7", "#DCFCE7",
             "#EDE9FE", "#F1F5F9"]
    for x, label, face in zip(xs, labels, faces):
        box(ax, (x, y), width, height, label, face, fontsize=6.2)

    for left, right in zip(xs[:-1], xs[1:]):
        arrow(ax, (left + width, y + height / 2),
              (right, y + height / 2))

    ax.text(xs[-1] + width / 2, 0.60, "3-second trajectory",
            ha="center", va="center", fontsize=7.2,
            color="#334155", weight="bold")
    arrow(ax, (xs[-1] + width / 2, y),
          (xs[-1] + width / 2, 0.75))

    corrupt = FancyBboxPatch(
        (2.80, 2.31), 4.35, 0.67,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.0, linestyle="--", edgecolor="#B45309",
        facecolor="#FFFBEB",
    )
    ax.add_patch(corrupt)
    ax.text(4.975, 2.645,
            "TRAINING ACTIONS\nC1 clean  |  C2 uniform  |  C3 Senna-shaped",
            ha="center", va="center", fontsize=6.15, color="#92400E",
            linespacing=1.35)
    arrow(ax, (4.98, 2.31),
          (xs[2] + width / 2, y + height), color="#B45309")

    ax.text(4.95, 0.22,
            "Only the 296,224-parameter adapter is optimized; C1-C3 share the same budget.",
            ha="center", va="center", fontsize=6.9, color="#334155")
    save(fig, "architecture")


def load_aggregate():
    with (DATA / "aggregate_metrics.csv").open() as handle:
        return list(csv.DictReader(handle))


def overall_l2() -> None:
    rows = load_aggregate()
    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    horizons = np.array([1, 2, 3])
    for row in rows:
        name = row["condition"]
        values = [float(row[f"plan_L2_{h}s"]) for h in horizons]
        ax.plot(horizons, values, marker="o", linewidth=1.8,
                markersize=4.5, color=COLORS[name], label=name)
    ax.set_xlabel("Planning horizon (s)")
    ax.set_ylabel("Open-loop L2 error (m) ↓")
    ax.set_xticks(horizons)
    ax.set_ylim(0.35, 1.18)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(ncol=2, frameon=False, loc="upper left")
    ax.set_title("Aggregate planning accuracy (5,119 valid samples)", loc="left")
    save(fig, "overall_l2")


def error_distribution() -> None:
    with (DATA / "action_error_groups.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    labels = ["Correct", "Speed only", "Path only", "Both wrong"]
    counts = [int(row["count"]) for row in rows]
    percents = [float(row["percent_all"]) for row in rows]
    colors = ["#CBD5E1", "#2563EB", "#F59E0B", "#DC2626"]

    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    y = np.arange(len(labels))
    bars = ax.barh(y, percents, color=colors, edgecolor="white")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Share of planning-valid validation samples (%)")
    ax.set_xlim(0, 78)
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax.set_title("Senna action outcomes", loc="left", pad=18)
    for bar, pct, count in zip(bars, percents, counts):
        ax.text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%  (n={count:,})", va="center", fontsize=7)
    ax.text(0.0, 1.02, "Speed-only errors are 77.7% of all 1,500 action errors.",
            transform=ax.transAxes, fontsize=6.8, color="#334155")
    save(fig, "error_distribution")


def bootstrap_forest() -> None:
    with (DATA / "paired_bootstrap_c3_vs_c2.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    label_map = {
        "all": "All",
        "correct": "Correct action",
        "speed_only_error": "Speed-only error",
        "path_only_error": "Path-only error",
        "both_error": "Both wrong",
    }
    labels = [label_map[row["group"]] for row in rows]
    delta = np.array([float(row["delta_mean_L2"]) for row in rows])
    low = np.array([float(row["ci95_low"]) for row in rows])
    high = np.array([float(row["ci95_high"]) for row in rows])
    counts = [int(row["n"]) for row in rows]
    y = np.arange(len(rows))[::-1]

    fig, ax = plt.subplots(figsize=(3.55, 2.6))
    ax.axvline(0, color="#475569", linewidth=1.0)
    colors = ["#64748B", "#64748B", "#2563EB", "#64748B", "#DC2626"]
    for yi, d, lo, hi, color in zip(y, delta, low, high, colors):
        ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o",
                    color=color, capsize=2.5, linewidth=1.3, markersize=4.5)
    ax.set_yticks(y, [f"{label}  (n={n:,})" for label, n in zip(labels, counts)])
    ax.set_xlabel("C3 − C2 mean L2 (m); negative favors C3")
    ax.set_title("Paired scene bootstrap, 95% CI", loc="left")
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    ax.set_xlim(-0.016, 0.035)
    save(fig, "bootstrap_forest")


if __name__ == "__main__":
    architecture()
    overall_l2()
    error_distribution()
    bootstrap_forest()
    print(f"WROTE_VECTOR_FIGURES {OUT}")
