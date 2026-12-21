#!/usr/bin/env python3
"""Render the recovery-outcome appendix figure from the frozen matched statistics.

Reads:  data/results/derived/recovery_outcome/{first_offpath_matched_SR,
        first_offpath_model_adjusted_SR}.csv
Writes: paper/figures/recovery_outcome_relevance.pdf
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/results/derived/recovery_outcome"
OUT = ROOT / "paper/figures/recovery_outcome_relevance.pdf"


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pick(rows, **keys):
    return next(r for r in rows if all(r[k] == str(v) for k, v in keys.items()))


def figure(matched, adjusted):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.45]})
    colors = ["#737d8c", "#237eab"]
    axes[0].bar([0, 1], [float(matched["weighted_SR0"]), float(matched["weighted_SR1"])],
                color=colors, width=.6)
    for i, value in enumerate([matched["weighted_SR0"], matched["weighted_SR1"]]):
        axes[0].text(i, float(value) + .012, f"{float(value):.4f}", ha="center")
    axes[0].set_xticks([0, 1], ["No return\nwithin 3 decisions", "Returned\nwithin 3 decisions"])
    axes[0].set_ylim(0, .36)
    axes[0].set_ylabel("Overlap-weighted final SR")
    axes[0].set_title("(a) Matched task, condition, onset, prior progress", fontsize=9, loc="left")
    axes[0].text(.5, .91, f"n={matched['n']}; {matched['tasks']} tasks",
                 transform=axes[0].transAxes, ha="center", fontsize=8)
    for y, observed in enumerate(("False", "True")):
        for j, cutoff in enumerate(("9", "6")):
            r = pick(adjusted, latest_onset=cutoff, require_3_observed=observed,
                     exposure="return_within3")
            point, lo, hi = (float(r[k]) for k in ("estimate", "ci_low", "ci_high"))
            yy = y * 2 + j
            axes[1].errorbar(point, yy, xerr=[[point - lo], [hi - point]], fmt="o",
                             color="#237eab", capsize=3)
            axes[1].text(hi + .005, yy, f"{point:.4f}", va="center", fontsize=8)
    axes[1].set_yticks(range(4), ["Onset step \u22649", "Onset step \u22646",
                                  "Onset \u22649; 3 observed", "Onset \u22646; 3 observed"])
    axes[1].set_ylim(3.5, -.5)
    axes[1].set_xlim(0, .20)
    axes[1].axvline(0, color="#888888", ls="--", lw=.8)
    axes[1].set_xlabel("Adjusted SR difference; 95% task-cluster interval")
    axes[1].set_title("(b) Model-adjusted association and sensitivity", fontsize=9, loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT, dpi=250, bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    matched = pick(read("first_offpath_matched_SR.csv"), latest_onset=9,
                   require_3_observed=False, exposure="return_within3", matching="onset_progress")
    adjusted = read("first_offpath_model_adjusted_SR.csv")
    figure(matched, adjusted)
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
