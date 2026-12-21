#!/usr/bin/env python3
"""Regenerate the cohort-level figures from the derived process-metric statistics.

Reads:  data/results/case_metrics.csv, data/results/overall_metrics.csv,
        data/results/derived/process_metric_value/*.csv
Writes: paper/figures/complete_instruction_effects.pdf,
        paper/figures/complete_success_stability.pdf,
        paper/figures/complete_scenario_effects.pdf,
        paper/figures/complete_all_model_overview.pdf
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_statistics as analysis
import plot_diagnostic_ablations as diagnostic

DATA = ROOT / "data/results/derived/process_metric_value"
FIG = ROOT / "paper/figures"
MODELS = (
    ("gui-owl-1.5-8b", "GUI-Owl-1.5-8B-Instruct"),
    ("ui-tars-1.5-7b", "UI-TARS-1.5-7B"),
    ("deepseek-v4.1-flash", "DeepSeek-v4.1-Flash"),
    ("gemini-3.1-flash-lite", "Gemini-3.1-Flash-Lite"),
    ("gemini-3.5-flash", "Gemini-3.5-Flash"),
    ("gpt-5.5", "GPT-5.5"),
    ("qwen3.8-max", "Qwen3.8-Max"),
    ("qwen3.8-27b", "Qwen3.8-27B"),
    ("zhipu-glm-5.3-flash-low", "ZHIPU/GLM-5.3-Flash"),
    ("qwen3.8-flash", "Qwen3.8-Flash"),
    ("gpt-5.6-sol", "GPT-5.6-Sol"),
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def figures(rows, stats):
    # Extra two-panel forest plots; all uncertainty is recomputed from raw paired records.
    diagnostic.setup_style()
    names = dict(MODELS)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.4), sharey=True)
    models = list(names)
    for ax, metric in zip(axes, ("SR", "CR")):
        for y, model in enumerate([*models, "all"]):
            row = next(r for r in stats if r["metric"] == metric and
                       r["cohort"] == ("pooled" if model == "all" else "model") and r["group"] == model)
            val, low, high = [row[k] for k in ("estimate", "ci_low", "ci_high")]
            ax.errorbar(val, y, xerr=[[val-low], [high-val]], fmt="o",
                        color="#111827" if model == "all" else "#0072B2", capsize=3)
        ax.axvline(0, color="#999999", ls="--", lw=.8)
        ax.set_xlabel(f"Concise minus detailed {metric}")
        ax.set_title(f"Paired {metric}; 95% task-cluster interval", loc="left")
        diagnostic.clean_axis(ax, grid="x")
    axes[0].set_yticks(range(len(models)+1), [*names.values(), f"Pooled ({len(models)} models)"])
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "complete_instruction_effects")

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
    for ci, condition in enumerate(("standard", "concise")):
        selected = [r for r in rows if r["condition"] == condition and r["SR"] == 1]
        bins = [("Neither",0,0),("Deviation only",1,0),("Loop only",0,1),("Both",1,1)]
        base=0
        for (label, dev, loop), color in zip(bins, ("#cbd5e1","#0072B2","#e69f00","#9b59b6")):
            value=sum(r["has_deviation"]==dev and r["has_loop"]==loop for r in selected)/len(selected)
            axes[0].barh(ci,value,left=base,color=color,label=label if ci==0 else None)
            if value>.065: axes[0].text(base+value/2,ci,f"{value:.3f}",ha="center",va="center",fontsize=8)
            base+=value
    axes[0].set_yticks([0,1],["Detailed","Concise"]);axes[0].set_xlim(0,1)
    axes[0].set_xlabel("Process patterns within success")
    axes[0].legend(frameon=False,ncols=2,loc="upper center",bbox_to_anchor=(.5,1.3))

    intervals = read_csv(DATA / "matched_pair_cluster_intervals.csv")
    metrics = ("DR", "LBR", "RA")
    x = np.arange(len(metrics))
    width = .34
    colors = {1: "#2A9D8F", 0: "#E76F51"}
    labels = {1: "Same successful outcome", 0: "Same failed outcome"}
    for success, offset in ((1, -width / 2), (0, width / 2)):
        values = []
        lows = []
        highs = []
        for metric in metrics:
            row = next(r for r in intervals if int(r["success"]) == success and r["metric"] == metric)
            v, lo, hi = (float(row[k]) for k in ("estimate", "ci_low", "ci_high"))
            values.append(v); lows.append(lo); highs.append(hi)
        axes[1].bar(x + offset, values, width, color=colors[success], label=labels[success], zorder=3)
        axes[1].errorbar(x + offset, values,
                         yerr=[np.array(values) - np.array(lows), np.array(highs) - np.array(values)],
                         fmt="none", ecolor="#374151", capsize=2, lw=.8, zorder=4)
        for i, value in enumerate(values):
            axes[1].text(i + offset, highs[i] + .018, f"{value:.3f}",
                         ha="center", va="bottom", fontsize=7)
    axes[1].set_xticks(x, metrics)
    axes[1].set_ylim(0, .85)
    axes[1].set_ylabel(r"Pair fraction with $|\Delta_m|\geq0.20$")
    axes[1].legend(frameon=False, loc="upper left", fontsize=6.5, handlelength=1.8)
    diagnostic.panel_label(axes[0], "a")
    diagnostic.panel_label(axes[1], "b")
    for ax in axes: diagnostic.clean_axis(ax,grid="x")
    fig.tight_layout(w_pad=3)
    save(fig,"complete_success_stability")

    fig,axes=plt.subplots(1,2,figsize=(9,5.6),sharey=True)
    scenarios=sorted({r["group"] for r in stats if r["cohort"]=="scenario"})
    for ax,metric in zip(axes,("SR","CR")):
        for y,scenario in enumerate(scenarios):
            row=next(r for r in stats if r["cohort"]=="scenario" and r["group"]==scenario and r["metric"]==metric)
            v,l,h=[row[k] for k in ("estimate","ci_low","ci_high")]
            ax.errorbar(v,y,xerr=[[v-l],[h-v]],fmt="o",capsize=2,color="#0072B2")
        ax.axvline(0,ls="--",color="#999999",lw=.8)
        ax.set_xlabel(f"Concise minus detailed {metric}")
        diagnostic.clean_axis(ax,grid="x")
    axes[0].set_yticks(range(len(scenarios)),[s.replace("_"," ") for s in scenarios]);axes[0].invert_yaxis()
    fig.tight_layout();save(fig,"complete_scenario_effects")

    aggregates = read_csv(ROOT / "data/results/overall_metrics.csv")
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 5.2), sharey=True)
    for ax, metric in zip(axes, ("SR", "CR", "DR", "LBR")):
        for ci, condition in enumerate(("standard", "concise")):
            values = [float(next(r for r in aggregates if r["model_slug"] == model
                                 and r["condition"] == condition)[metric]) for model in models]
            ax.plot(values, np.arange(len(models)) + (ci-.5)*.2, "o",
                    label=("Detailed", "Concise")[ci], color=("#0072B2", "#D55E00")[ci])
        ax.set_xlabel(metric); ax.set_xlim(0, 1)
        diagnostic.clean_axis(ax, grid="x")
    axes[0].set_yticks(range(len(models)), list(names.values())); axes[0].invert_yaxis()
    axes[-1].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.13), ncols=2)
    fig.tight_layout(); save(fig, "complete_all_model_overview")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    rows, _, _ = analysis.read_data(ROOT / "data/results/case_metrics.csv")
    stats = read_csv(DATA / "instruction_heterogeneity.csv")
    for row in stats:
        for key in ("estimate", "ci_low", "ci_high"):
            row[key] = float(row[key])
    diagnostic.setup_style()
    diagnostic.main()
    figures(rows, stats)


if __name__ == "__main__":
    main()
