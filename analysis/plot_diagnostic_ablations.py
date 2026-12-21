#!/usr/bin/env python3
"""Plot the Appendix diagnostics from the derived process-metric statistics.

Reads:  data/results/derived/process_metric_value/*.csv
Writes: paper/figures/diagnostic_matched_pair_analysis.pdf,
        paper/figures/diagnostic_cost_ablation.pdf
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/results/derived/process_metric_value"
OUT = ROOT / "paper/figures"
METRICS = ("DR", "LBR", "RA")
BLUE = "#4E79A7"
GREEN = "#2A9D8F"
ORANGE = "#E76F51"
PURPLE = "#A77BB5"
GRAY = "#6B7280"
LIGHT = "#DCE3EA"
METRIC_COLORS = {"DR": BLUE, "LBR": GREEN, "RA": PURPLE}
SEED = 20260923
BOOTSTRAPS = 10000


def read_csv(name: str) -> list[dict[str, str]]:
    with (DATA / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def threshold_intervals(pair_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    task_ids = sorted({row["run_id"] for row in pair_rows})
    task_index = {task_id: i for i, task_id in enumerate(task_ids)}
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(
        len(task_ids),
        np.full(len(task_ids), 1 / len(task_ids)),
        size=BOOTSTRAPS,
    ).astype(float)
    rows = []
    for success in (0, 1):
        for metric in METRICS:
            for tolerance in (0.00005, 0.05, 0.10):
                for threshold in (0.1, 0.2, 0.3):
                    numerator = np.zeros(len(task_ids))
                    denominator = np.zeros(len(task_ids))
                    for row in pair_rows:
                        if int(float(row["success"])) != success:
                            continue
                        if float(row["CR_gap"]) > tolerance:
                            continue
                        gap = row[f"{metric}_gap"]
                        if not gap:
                            continue
                        index = task_index[row["run_id"]]
                        denominator[index] += 1
                        numerator[index] += float(gap) >= threshold - 1e-9
                    total_n = denominator.sum()
                    point = numerator.sum() / total_n if total_n else np.nan
                    boot_n = np.einsum("ij,j->i", weights, numerator)
                    boot_d = np.einsum("ij,j->i", weights, denominator)
                    samples = np.divide(
                        boot_n,
                        boot_d,
                        out=np.full_like(boot_n, np.nan),
                        where=boot_d > 0,
                    )
                    valid = samples[np.isfinite(samples)]
                    rows.append({
                        "success": success,
                        "metric": metric,
                        "CR_tolerance": tolerance,
                        "gap_threshold": threshold,
                        "eligible_pairs": int(total_n),
                        "large_gap_pairs": int(numerator.sum()),
                        "estimate": point,
                        "ci_low": float(np.quantile(valid, 0.025)) if len(valid) else "",
                        "ci_high": float(np.quantile(valid, 0.975)) if len(valid) else "",
                    })
    return rows


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#4B5563",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def clean_axis(ax: plt.Axes, *, grid: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, width=0.7)
    if grid:
        ax.grid(axis=grid, color="#E5E7EB", linewidth=0.6, zorder=0)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.11, 1.025, f"({label})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left")


def matched_pair_figure() -> None:
    sensitivity = read_csv("matched_pair_sensitivity.csv")
    pair_rows = read_csv("same_task_same_outcome_pairs.csv")
    threshold_ci = threshold_intervals(pair_rows)
    write_csv(DATA / "matched_pair_threshold_intervals.csv", threshold_ci)
    ci_lookup = {
        (int(r["success"]), r["metric"], float(r["CR_tolerance"]),
         float(r["gap_threshold"])): r
        for r in threshold_ci
    }
    raw_corr = read_csv("metric_correlations.csv")
    residual_corr = read_csv("metric_partial_correlations.csv")
    lookup = {
        (int(float(r["success"])), r["metric"], float(r["CR_tolerance"]),
         float(r["gap_threshold"])): r
        for r in sensitivity
    }

    fig = plt.figure(figsize=(7.25, 4.85))
    grid = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.34)

    ax = fig.add_subplot(grid[0, 0])
    x = np.arange(3)
    width = 0.34
    successful = [
        float(lookup[1, metric, 0.00005, 0.2]["pair_fraction"])
        for metric in METRICS
    ]
    failed = [
        float(lookup[0, metric, 0.00005, 0.2]["pair_fraction"])
        for metric in METRICS
    ]
    bars_success = ax.bar(x - width / 2, successful, width, color=GREEN,
                          label="Same successful outcome", zorder=3)
    bars_failed = ax.bar(x + width / 2, failed, width, color=ORANGE,
                         label="Same failed outcome", zorder=3)
    interval_path = DATA / "matched_pair_cluster_intervals.csv"
    if interval_path.exists():
        intervals = read_csv(interval_path.name)
        for success, offset in ((1, -width / 2), (0, width / 2)):
            for i, metric in enumerate(METRICS):
                row = next(r for r in intervals if int(r["success"]) == success and r["metric"] == metric)
                v, lo, hi = (float(row[k]) for k in ("estimate", "ci_low", "ci_high"))
                ax.errorbar(i + offset, v, yerr=[[v-lo], [hi-v]], fmt="none",
                            ecolor="#374151", capsize=2, lw=.8)
    for success, bars in ((1, bars_success), (0, bars_failed)):
        for metric, bar in zip(METRICS, bars):
            upper = bar.get_height()
            if interval_path.exists():
                upper = float(next(r for r in intervals if
                              int(r["success"]) == success and r["metric"] == metric)["ci_high"])
            ax.text(bar.get_x() + bar.get_width() / 2, upper + 0.018,
                    f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, METRICS)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel(r"Pair fraction with $|\Delta_m|\geq0.20$")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5, handlelength=1.8)
    clean_axis(ax)
    panel_label(ax, "a")

    thresholds = np.array([0.1, 0.2, 0.3])
    for success in (1, 0):
        ax = fig.add_subplot(grid[1, 0] if success else grid[1, 1])
        for metric in METRICS:
            exact = np.array([
                float(lookup[success, metric, 0.00005, threshold]["pair_fraction"])
                for threshold in thresholds
            ])
            lower = np.array([
                float(ci_lookup[success, metric, 0.00005, threshold]["ci_low"])
                for threshold in thresholds
            ])
            upper = np.array([
                float(ci_lookup[success, metric, 0.00005, threshold]["ci_high"])
                for threshold in thresholds
            ])
            ax.fill_between(thresholds, lower, upper, color=METRIC_COLORS[metric],
                            alpha=0.18, linewidth=0)
            ax.plot(thresholds, exact, marker="o", markersize=4, linewidth=1.8,
                    color=METRIC_COLORS[metric], label=metric)
        ax.set_xlim(0.085, 0.315)
        ax.set_xticks(thresholds)
        ax.set_ylim(0, 0.79)
        ax.set_xlabel(r"Metric-gap threshold $\delta$")
        ax.set_ylabel("Pair fraction")
        ax.set_title(
            "Same successful outcome" if success else "Same failed outcome",
            loc="left", pad=6,
        )
        if success:
            ax.legend(
                frameon=False,
                ncols=3,
                loc="upper right",
                columnspacing=1.4,
                handlelength=1.8,
            )
        clean_axis(ax)
        panel_label(ax, "c" if success else "d")

    ax = fig.add_subplot(grid[0, 1])
    matrix = np.full((3, 3), np.nan)
    raw_lookup = {}
    for row in raw_corr:
        if (row["condition"], row["outcome"], row["support"]) == (
            "all", "all", "all_three_available"
        ):
            raw_lookup[frozenset((row["a"], row["b"]))] = float(row["spearman_rho"])
    residual_lookup = {
        frozenset((row["a"], row["b"])): float(row["residual_pearson"])
        for row in residual_corr
    }
    for i in range(3):
        for j in range(3):
            if i < j:
                matrix[i, j] = raw_lookup[frozenset((METRICS[i], METRICS[j]))]
            elif i > j:
                matrix[i, j] = residual_lookup[frozenset((METRICS[i], METRICS[j]))]
    cmap = mpl.colormaps["RdBu_r"].copy()
    cmap.set_bad("#F3F4F6")
    limit = max(0.4, float(np.nanmax(np.abs(matrix))))
    image = ax.imshow(matrix, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    for i in range(3):
        for j in range(3):
            value = matrix[i, j]
            ax.text(j, i, "--" if np.isnan(value) else f"{value:.4f}",
                    ha="center", va="center",
                    color="white" if not np.isnan(value) and abs(value) > 0.30
                    else "#111827", fontsize=8)
    ax.set_xticks(range(3), METRICS)
    ax.set_yticks(range(3), METRICS)
    ax.tick_params(length=0)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    colorbar.ax.tick_params(labelsize=7)
    panel_label(ax, "b")

    fig.subplots_adjust(
        left=0.09, right=0.965, bottom=0.105, top=0.965,
        hspace=0.38, wspace=0.34,
    )
    fig.savefig(OUT / "diagnostic_matched_pair_analysis.pdf")
    plt.close(fig)


def ablation_figure() -> None:
    rows = read_csv("cost_cv_comparisons.csv")
    comparisons = [
        ("availability_controls", "full", "All process metrics", "Joint"),
        ("availability_controls", "+DR", "DR only", "Single"),
        ("availability_controls", "+LBR", "LBR only", "Single"),
        ("availability_controls", "+RA", "RA only", "Single"),
        ("minus_DR", "full", "Add DR (leave-one-out)", "LOO"),
        ("minus_LBR", "full", "Add LBR (leave-one-out)", "LOO"),
        ("minus_RA", "full", "Add RA (leave-one-out)", "LOO"),
    ]
    colors = {"Joint": "#374151", "Single": BLUE, "LOO": GREEN}
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.65), sharey=True)
    y = np.arange(len(comparisons))[::-1]
    for ax, target, title in zip(
        axes,
        ("run_seconds", "run_steps"),
        (r"Wall-clock cost: $\log(1+\mathrm{seconds})$", "Executed steps"),
    ):
        target_rows = {
            (r["baseline"], r["augmented"]): r
            for r in rows if r["target"] == target
        }
        for index, (baseline, augmented, _, category) in enumerate(comparisons):
            row = target_rows[baseline, augmented]
            estimate = float(row["mse_reduction"])
            low, high = float(row["ci_low"]), float(row["ci_high"])
            relative = float(row["relative_mse_reduction"])
            yy = y[index]
            ax.errorbar(
                estimate, yy,
                xerr=np.array([[estimate - low], [high - estimate]]),
                fmt="o", markersize=5, capsize=3, elinewidth=1.3,
                color=colors[category], ecolor=colors[category], zorder=3,
            )
            ax.annotate(
                f"{relative:.4f}",
                (high, yy), xytext=(5, 0), textcoords="offset points",
                va="center", fontsize=7, color=colors[category],
            )
        ax.axvline(0, color="#111827", linewidth=0.8, linestyle="--")
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlabel(r"Out-of-fold MSE reduction, 95% task-cluster CI")
        clean_axis(ax, grid="x")
        panel_label(ax, "a" if target == "run_seconds" else "b")
    axes[0].set_yticks(y, [item[2] for item in comparisons])
    axes[0].axhline(2.5, color=LIGHT, linewidth=0.8)
    axes[1].axhline(2.5, color=LIGHT, linewidth=0.8)
    legend = [
        Line2D([0], [0], marker="o", color=colors["Joint"], lw=1.5,
               label="Joint addition"),
        Line2D([0], [0], marker="o", color=colors["Single"], lw=1.5,
               label="Single addition"),
        Line2D([0], [0], marker="o", color=colors["LOO"], lw=1.5,
               label="Conditional leave-one-out"),
    ]
    fig.legend(handles=legend, frameon=False, ncols=3, loc="upper right",
               bbox_to_anchor=(0.96, 0.98))
    fig.subplots_adjust(left=0.34, right=0.96, bottom=0.16, top=0.80, wspace=0.34)
    fig.savefig(OUT / "diagnostic_cost_ablation.pdf")
    plt.close(fig)


def main() -> None:
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    matched_pair_figure()
    ablation_figure()
    for name in (
        "diagnostic_matched_pair_analysis.pdf",
        "diagnostic_cost_ablation.pdf",
    ):
        path = OUT / name
        assert path.exists() and path.stat().st_size > 10_000
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
