#!/usr/bin/env python3
"""Render the GraceBench task-distribution figure (domains and reference-path lengths).

Reads:  data/tasks/all_tasks.json
Writes: paper/figures/task_domain_distribution.pdf
"""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = ROOT / "data/tasks/all_tasks.json"
FIGURE_DIR = ROOT / "paper/figures"
PDF_PATH = FIGURE_DIR / "task_domain_distribution.pdf"

BLUE_MAIN = "#3F78A8"
BLUE_SECONDARY = "#73A6C9"
RED_STRONG = "#D06455"
GRID = "#DCE6EE"
PLOT_BG = "#F7FAFC"
TEXT = "#25313D"

DOMAIN_PALETTE = [
    "#4E79A7", "#2A9D8F", "#74B879", "#F2C14E", "#E76F51",
    "#A77BB5", "#6BAED6", "#F4A261", "#A3B75B", "#8FA3B8",
]

SCENARIO_TO_DOMAIN = {
    "creation": "Content creation",
    "tuangou": "Local services",
    "dianping": "Local services",
    "mall": "E-commerce",
    "douyin_mall_app": "E-commerce",
    "home_sidebar": "Account & general services",
    "profile": "Account & general services",
    "qishui_music": "Music",
    "hongguo": "Social & video entertainment",
    "tiktok": "Social & video entertainment",
    "xiaohongshu": "Social & video entertainment",
    "toutiao": "News & information",
    "gaode_map": "Maps & mobility",
    "fanqie": "Digital reading",
    "live": "Live streaming",
}

DOMAIN_ORDER = [
    "Social & video entertainment",
    "Local services",
    "E-commerce",
    "Account & general services",
    "Content creation",
    "Music",
    "Maps & mobility",
    "Digital reading",
    "News & information",
    "Live streaming",
]

DOMAIN_DISPLAY_LABELS = {
    "Social & video entertainment": "Social & video",
    "Account & general services": "Account & general",
    "News & information": "News",
}


def apply_publication_style() -> None:
    """Apply a compact figures4papers-inspired style for a two-panel figure."""
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.labelsize": 11,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT,
        "axes.linewidth": 1.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.75,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_data() -> tuple[list[tuple[str, int, float]], list[int]]:
    payload = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    tasks = payload["tasks"]
    unknown = sorted({task["scenario"] for task in tasks} - SCENARIO_TO_DOMAIN.keys())
    if unknown:
        raise ValueError(f"Unmapped scenarios: {unknown}")
    if len(tasks) != payload["total_tasks"] or len(tasks) != 169:
        raise ValueError(
            f"Expected 169 tasks, found tasks={len(tasks)}, declared={payload['total_tasks']}"
        )
    domain_counts = Counter(SCENARIO_TO_DOMAIN[task["scenario"]] for task in tasks)
    if set(domain_counts) != set(DOMAIN_ORDER):
        raise ValueError("Domain mapping and display order are inconsistent")
    domain_rows = [
        (domain, domain_counts[domain], domain_counts[domain] / len(tasks) * 100)
        for domain in DOMAIN_ORDER
    ]
    steps = [int(task["step_count"]) for task in tasks]
    if len(steps) != 169 or min(steps) != 2 or max(steps) != 15:
        raise ValueError("Unexpected reference-path step distribution")
    return domain_rows, steps


def plot_domain_pie(ax: plt.Axes, domain_rows: list[tuple[str, int, float]]) -> None:
    total = sum(row[1] for row in domain_rows)
    wedges, _, percentage_labels = ax.pie(
        [row[1] for row in domain_rows],
        colors=DOMAIN_PALETTE,
        startangle=94,
        counterclock=False,
        radius=0.96,
        center=(-0.47, 0),
        labels=None,
        autopct=lambda pct: f"{pct:.1f}%",
        pctdistance=0.67,
        wedgeprops={"edgecolor": "white", "linewidth": 1.45},
        textprops={"fontsize": 8.3, "fontweight": "semibold"},
    )
    for text, color in zip(percentage_labels, DOMAIN_PALETTE):
        r, g, b = mcolors.to_rgb(color)
        luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
        text.set_color(TEXT if luminance > 0.60 else "white")
    ax.set_title("(a) Functional-domain distribution", loc="left", pad=10)
    legend_labels = [
        f"{DOMAIN_DISPLAY_LABELS.get(domain, domain)}  \u00b7  {count} ({share:.2f}%)"
        for domain, count, share in domain_rows
    ]
    ax.legend(
        wedges, legend_labels, loc="center left", bbox_to_anchor=(0.61, 0.49),
        fontsize=8.5, handlelength=1.1, handleheight=1.1, handletextpad=0.55,
        labelspacing=0.72, borderaxespad=0, frameon=False,
    )
    ax.text(-0.47, -1.10, f"Total  \u00b7  {total} tasks", ha="center", va="center",
            fontsize=9.2, fontweight="semibold", color=BLUE_MAIN)
    ax.set_xlim(-1.58, 1.90)
    ax.set_ylim(-1.18, 1.13)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_axis_off()


def plot_step_bars(ax: plt.Axes, steps: list[int]) -> None:
    counts = Counter(steps)
    values = [counts.get(step, 0) for step in range(2, 16)]
    labels = list(range(2, 16))
    mean_steps = statistics.mean(steps)
    median_steps = statistics.median(steps)
    bar_colors = [
        BLUE_MAIN if step == 6 else BLUE_SECONDARY if 5 <= step <= 10 else "#C7D5E2"
        for step in labels
    ]
    positions = list(range(len(labels)))
    bars = ax.bar(positions, values, width=0.68, color=bar_colors, edgecolor="none", zorder=3)
    ax.set_xticks(positions, labels)
    for bar, value in zip(bars, values):
        ax.annotate(str(value), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.2, color=TEXT, fontweight="semibold")
    mean_position = mean_steps - min(labels)
    ax.axvline(mean_position, color=RED_STRONG, linewidth=1.35, linestyle=(0, (4, 3)), zorder=4)
    ax.text(mean_position + 0.15, 45.2,
            f"mean {mean_steps:.2f} \u00b7 median {median_steps:.0f}",
            color=RED_STRONG, fontsize=8.8, fontweight="semibold", ha="left", va="top")
    ax.set_title("(b) Reference-path length distribution", loc="left", pad=12)
    ax.set_xlabel("Reference-path steps (cold start included)")
    ax.set_ylabel("Number of tasks")
    ax.set_ylim(0, 48)
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_facecolor(PLOT_BG)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=(0, (2, 3)), linewidth=0.7)
    ax.grid(axis="x", visible=False)


def main() -> None:
    apply_publication_style()
    domain_rows, steps = load_data()
    fig, axes = plt.subplots(
        1, 2, figsize=(11.2, 4.75),
        gridspec_kw={"width_ratios": [1.24, 1.0], "wspace": 0.18},
    )
    plot_domain_pie(axes[0], domain_rows)
    plot_step_bars(axes[1], steps)
    fig.align_ylabels(axes)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.88, bottom=0.15)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_PATH, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(PDF_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
