#!/usr/bin/env python3
"""Recompute every process-metric statistic reported in the paper.

Input:  data/results/case_metrics.csv (frozen per-trajectory evaluation table).
Output: data/results/derived/process_metric_value/*.csv

The script only reads frozen evaluation records; it never calls the evaluator,
a device, or a video decoder.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.linalg import lstsq
from scipy.stats import spearmanr
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data/results/case_metrics.csv"
DEFAULT_OUTPUT = ROOT / "data/results/derived/process_metric_value"
METRICS = ("DR", "LBR", "RA")
SEED = 20260923
BOOTSTRAPS = 10000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_write(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def safe_ratio(n, d):
    return n / d if d else None


def fmt(value):
    return "N/A" if value is None else f"{value:.4f}"


def read_data(source):
    raw = source.read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    float_fields = ("SR", "CR", "DR", "LBR", "RSR", "ARL", "RA")
    int_fields = (
        "success_count", "completed_required_edge_count", "required_edge_count",
        "deviation_action_count", "physical_action_count", "looping_task_count",
        "loop_step_count", "loop_decision_step_count", "recovery_opportunity_count",
        "recovered_episode_count", "expected_step_count", "path_depth",
    )
    provenance = []
    supplied_by_path = {}
    for source_path in {r["source_case_csv"] for r in rows}:
        supplied_raw = (ROOT / source_path).read_bytes()
        supplied = list(csv.DictReader(supplied_raw.decode("utf-8").splitlines()))
        supplied_by_path[source_path] = {
            (r["condition"], r["model_slug"], r["run_id"]): r for r in supplied
        }
        require(len(supplied_by_path[source_path]) == len(supplied),
                f"Duplicate trajectory keys in {source_path}")
        provenance.append({"path": source_path, "sha256": digest(supplied_raw)})
    for row in rows:
        for name in float_fields:
            row[name] = float(row[name]) if row[name] else None
        for name in int_fields:
            row[name] = int(row[name])
        row["recovery_contribution"] = float(row["recovery_contribution"])
        row["recovery_latency_sum"] = float(row["recovery_latency_sum"])
        row["run_seconds"] = float(row["run_seconds"]) if row["run_seconds"] else None
        row["run_steps"] = int(row["run_steps"]) if row["run_steps"] else None
        for name in ("has_deviation", "has_loop", "has_recovery"):
            row[name] = int(row[name])
        require(row["SR"] in (0, 1) and row["SR"] == row["success_count"],
                f"SR and success_count disagree for {row.get('run_id')}")
        require((row["LBR"] is not None) == (row["looping_task_count"] > 0),
                f"LBR availability disagrees with looping_task_count for {row.get('run_id')}")
        require((row["RA"] is not None) == (row["recovery_opportunity_count"] > 0),
                f"RA availability disagrees with recovery_opportunity_count for {row.get('run_id')}")
        for name in ("SR", "CR", "DR", "LBR", "RSR", "RA"):
            require(row[name] is None or 0 <= row[name] <= 1,
                    f"{name} out of range for {row.get('run_id')}")
        supplied = supplied_by_path[row["source_case_csv"]][
            row["condition"], row["model_slug"], row["run_id"]]
        for metric in float_fields:
            expected = float(supplied[metric]) if supplied[metric] else None
            require(row[metric] == expected,
                    f"Supplied summary changed for {row.get('run_id')}: {metric}")
        if row["RA"] is not None:
            exact = row["recovery_contribution"] / row["recovery_opportunity_count"]
            require(abs(row["RA"] - exact) <= 0.000051,
                    f"RA disagrees with recovery contribution for {row.get('run_id')}")
        require(row["has_deviation"] == int(row["DR"] > 0),
                f"has_deviation disagrees with DR for {row.get('run_id')}")
        require(row["has_loop"] == int(row["looping_task_count"] > 0),
                f"has_loop disagrees with looping_task_count for {row.get('run_id')}")
        require(row["has_recovery"] == int(row["recovery_opportunity_count"] > 0),
                f"has_recovery disagrees with recovery_opportunity_count for {row.get('run_id')}")
    keys = [(r["condition"], r["model_slug"], r["run_id"]) for r in rows]
    model_count = len(set(r["model_slug"] for r in rows))
    expected_rows = 169 * 2 * model_count
    require(len(keys) == len(set(keys)) == expected_rows,
            "Unexpected row count or duplicate trajectory keys")
    require(set(r["condition"] for r in rows) == {"standard", "concise"},
            "Expected standard and concise instruction conditions")
    require(len(set(r["run_id"] for r in rows)) == 169,
            "Expected 169 benchmark tasks")
    require(set(Counter(r["run_id"] for r in rows).values()) == {2 * model_count},
            "Unbalanced task coverage across models and conditions")
    require(set(Counter((r["condition"], r["model_slug"]) for r in rows).values()) == {169},
            "Unbalanced model-condition coverage")
    return rows, raw, provenance


class ClusterBootstrap:
    """Resample task IDs, preserving all rows of each task in every comparison."""

    def __init__(self, rows):
        self.ids = sorted(set(r["run_id"] for r in rows))
        self.index = {key: i for i, key in enumerate(self.ids)}
        rng = np.random.default_rng(SEED)
        self.weights = rng.multinomial(
            len(self.ids), np.full(len(self.ids), 1 / len(self.ids)), size=BOOTSTRAPS
        ).astype(float)

    def totals(self, ids, values):
        result = np.zeros(len(self.ids))
        for key, value in zip(ids, values):
            result[self.index[key]] += value
        return result

    def ratio_samples(self, ids, numerator, denominator):
        # Explicit contractions avoid macOS BLAS floating-point status warnings.
        n = np.einsum("ij,j->i", self.weights, self.totals(ids, numerator))
        d = np.einsum("ij,j->i", self.weights, self.totals(ids, denominator))
        require(np.isfinite(n).all() and np.isfinite(d).all(),
                "Non-finite bootstrap totals")
        return np.divide(n, d, out=np.full_like(n, np.nan), where=d > 0)

    def ratio(self, ids, numerator, denominator):
        samples = self.ratio_samples(ids, numerator, denominator)
        valid = samples[np.isfinite(samples)]
        return {
            "estimate": safe_ratio(sum(numerator), sum(denominator)),
            "ci_low": float(np.quantile(valid, 0.025)) if len(valid) else None,
            "ci_high": float(np.quantile(valid, 0.975)) if len(valid) else None,
        }


def aggregate(rows):
    n = len(rows)
    opportunities = sum(r["recovery_opportunity_count"] for r in rows)
    recovered = sum(r["recovered_episode_count"] for r in rows)
    return {
        "n": n, "case_count": len(set(r["run_id"] for r in rows)),
        "SR": safe_ratio(sum(r["SR"] for r in rows), n),
        "CR": safe_ratio(sum(r["CR"] for r in rows), n),
        "DR": safe_ratio(sum(r["DR"] for r in rows), n),
        "deviation_count": sum(r["has_deviation"] for r in rows),
        "deviation_incidence": safe_ratio(sum(r["has_deviation"] for r in rows), n),
        "looping_count": sum(r["has_loop"] for r in rows),
        "loop_incidence": safe_ratio(sum(r["has_loop"] for r in rows), n),
        "LBR": safe_ratio(sum(r["loop_step_count"] for r in rows),
                          sum(r["loop_decision_step_count"] for r in rows)),
        "recovery_trajectory_count": sum(r["has_recovery"] for r in rows),
        "recovery_opportunities": opportunities,
        "RSR": safe_ratio(recovered, opportunities),
        "ARL": safe_ratio(sum(r["recovery_latency_sum"] for r in rows), recovered),
        "RA": safe_ratio(sum(r["recovery_contribution"] for r in rows), opportunities),
    }


def outcome_analysis(rows, boot, out):
    results = []
    for condition in ("standard", "concise"):
        for success in (0, 1):
            selected = [r for r in rows if r["condition"] == condition and r["SR"] == success]
            item = {"condition": condition, "success": success, **aggregate(selected)}
            for field in ("DR", "has_deviation", "has_loop"):
                interval = boot.ratio([r["run_id"] for r in selected],
                                      [r[field] for r in selected], [1] * len(selected))
                for key in ("ci_low", "ci_high"):
                    item[f"{field}_{key}"] = interval[key]
            results.append(item)
    csv_write(out / "outcome_strata.csv", results)
    for dimension in ("model_slug", "scenario"):
        detailed = []
        for condition, name, success in itertools.product(
            ("standard", "concise"), sorted(set(r[dimension] for r in rows)), (0, 1)
        ):
            selected = [r for r in rows if r["condition"] == condition
                        and r[dimension] == name and r["SR"] == success]
            detailed.append({"condition": condition, dimension: name,
                             "success": success, **aggregate(selected)})
        csv_write(out / f"outcome_by_{dimension}.csv", detailed)
    witnesses = [r for r in rows if r["SR"] == 1 and not r["has_deviation"] and r["has_loop"]]
    csv_write(out / "successful_zero_DR_loop_witnesses.csv", witnesses)
    patterns = []
    for condition, success, deviation, loop in itertools.product(
        ("standard", "concise"), (0, 1), (0, 1), (0, 1)
    ):
        selected = [r for r in rows if r["condition"] == condition
                    and r["SR"] == success and r["has_deviation"] == deviation
                    and r["has_loop"] == loop]
        patterns.append({"condition": condition, "success": success,
                         "has_deviation": deviation, "has_loop": loop, **aggregate(selected)})
    csv_write(out / "behavior_patterns.csv", patterns)
    return results, witnesses


def pair_analysis(rows, out):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["condition"], row["run_id"], row["SR"])].append(row)
    pairs = []
    for (condition, run_id, success), group in sorted(groups.items()):
        for a, b in itertools.combinations(sorted(group, key=lambda r: r["model_slug"]), 2):
            pair = {
                "condition": condition, "run_id": run_id, "success": success,
                "model_a": a["model_slug"], "model_b": b["model_slug"],
                "CR_a": a["CR"], "CR_b": b["CR"], "CR_gap": abs(a["CR"] - b["CR"]),
            }
            for name in METRICS:
                pair[name + "_a"] = a[name]
                pair[name + "_b"] = b[name]
                pair[name + "_gap"] = (
                    abs(a[name] - b[name]) if a[name] is not None and b[name] is not None else None
                )
            pairs.append(pair)
    csv_write(out / "same_task_same_outcome_pairs.csv", pairs)
    summaries = []
    for success, tolerance, name, threshold in itertools.product(
        (0, 1), (0.00005, 0.05, 0.10), METRICS, (0.10, 0.20, 0.30)
    ):
        selected = [p for p in pairs if p["success"] == success and p["CR_gap"] <= tolerance
                    and p[name + "_gap"] is not None]
        large = [p for p in selected if p[name + "_gap"] >= threshold - 1e-9]
        cases = set(p["run_id"] for p in selected)
        large_cases = set(p["run_id"] for p in large)
        summaries.append({
            "success": success, "CR_tolerance": tolerance, "metric": name,
            "gap_threshold": threshold, "eligible_pairs": len(selected),
            "large_gap_pairs": len(large), "pair_fraction": safe_ratio(len(large), len(selected)),
            "eligible_cases": len(cases), "large_gap_cases": len(large_cases),
            "case_fraction": safe_ratio(len(large_cases), len(cases)),
            "median_gap": float(np.median([p[name + "_gap"] for p in selected])) if selected else None,
        })
    csv_write(out / "matched_pair_sensitivity.csv", summaries)
    # Approximate metric isolation: same SR and CR, remaining metrics available and close.
    isolated = []
    for target in METRICS:
        for p in pairs:
            if p["CR_gap"] > 0.00005 or p[target + "_gap"] is None or p[target + "_gap"] < 0.20:
                continue
            others = [m for m in METRICS if m != target]
            if all(p[m + "_gap"] is not None and p[m + "_gap"] <= 0.05 for m in others):
                isolated.append({"target_metric": target, **p})
    csv_write(out / "approximately_isolated_metric_pairs.csv", isolated)
    return summaries, isolated


def longitudinal(rows, boot, out):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[(row["model_slug"], row["run_id"])][row["condition"]] = row
    pairs = []
    for (model, run_id), group in sorted(grouped.items()):
        a, b = group["standard"], group["concise"]
        p = {"model_slug": model, "run_id": run_id, "SR_standard": a["SR"],
             "SR_concise": b["SR"], "both_success": int(a["SR"] == b["SR"] == 1)}
        for name in ("CR", "DR", "LBR", "RA", "has_loop"):
            p[name + "_delta"] = b[name] - a[name] if a[name] is not None and b[name] is not None else None
        pairs.append(p)
    csv_write(out / "instruction_pairs.csv", pairs)
    results = []
    for cohort in ("all", "both_success"):
        for name in ("CR", "DR", "LBR", "RA", "has_loop"):
            selected = [p for p in pairs if (cohort == "all" or p["both_success"])
                        and p[name + "_delta"] is not None]
            result = boot.ratio([p["run_id"] for p in selected],
                                [p[name + "_delta"] for p in selected], [1] * len(selected))
            results.append({"cohort": cohort, "metric": name, "n_pairs": len(selected),
                            "case_count": len(set(p["run_id"] for p in selected)),
                            "estimand": "mean paired trajectory change, concise minus standard",
                            **result})
    csv_write(out / "instruction_paired_changes.csv", results)
    return results


def redundancy(rows, out):
    results = []
    for condition in ("all", "standard", "concise"):
        for outcome in ("all", "success", "failure"):
            selected = [r for r in rows if (condition == "all" or r["condition"] == condition)
                        and (outcome == "all" or r["SR"] == (1 if outcome == "success" else 0))]
            common = [r for r in selected if all(r[m] is not None for m in METRICS)]
            for a, b in itertools.combinations(METRICS, 2):
                for support in ("pairwise", "all_three_available"):
                    valid = common if support == "all_three_available" else [
                        r for r in selected if r[a] is not None and r[b] is not None
                    ]
                    rho = float(spearmanr([r[a] for r in valid], [r[b] for r in valid]).statistic)
                    results.append({"condition": condition, "outcome": outcome, "support": support,
                                    "a": a, "b": b, "n": len(valid),
                                    "case_count": len(set(r["run_id"] for r in valid)),
                                    "spearman_rho": rho})
    csv_write(out / "metric_correlations.csv", results)
    common = [r for r in rows if all(r[m] is not None for m in METRICS)]
    controls = [{"case": r["run_id"], "model": r["model_slug"], "condition": r["condition"],
                 "SR": r["SR"], "CR": r["CR"]} for r in common]
    x = DictVectorizer(sparse=False).fit_transform(controls)
    x = np.column_stack([np.ones(len(x)), x])
    y = np.array([[r[m] for m in METRICS] for r in common])
    # Full categorical encoding plus intercept is rank deficient. An explicit
    # cutoff prevents platform-dependent inclusion of numerical null directions.
    residual = y - np.einsum("ij,jk->ik", x, lstsq(x, y, cond=1e-10)[0])
    require(np.isfinite(residual).all(), "Non-finite residual values")
    partial = []
    for i, j in itertools.combinations(range(3), 2):
        partial.append({"a": METRICS[i], "b": METRICS[j], "n": len(common),
                        "residual_pearson": float(np.corrcoef(residual[:, i], residual[:, j])[0, 1]),
                        "controls": "case + model + condition + SR + CR",
                        "interpretation": "descriptive residual association, not independence proof"})
    csv_write(out / "metric_partial_correlations.csv", partial)
    return results, partial


def features(row, metrics, availability=True):
    value = {
        "model": row["model_slug"], "condition": row["condition"], "scenario": row["scenario"],
        "expected_steps": row["expected_step_count"], "path_depth": row["path_depth"],
        "SR": row["SR"], "CR": row["CR"],
    }
    if availability:
        value.update(loop_available=row["has_loop"], recovery_available=row["has_recovery"])
    for metric in metrics:
        # Zero is just an encoding; availability indicators are always in the comparison baseline.
        value[metric] = row[metric] if row[metric] is not None else 0.0
    return value


def cost_analysis(rows, boot, out):
    variants = {
        "SR_CR_controls": ((), False),
        "availability_controls": ((), True),
        "+DR": (("DR",), True), "+LBR": (("LBR",), True), "+RA": (("RA",), True),
        "full": (METRICS, True),
        "minus_DR": (("LBR", "RA"), True),
        "minus_LBR": (("DR", "RA"), True),
        "minus_RA": (("DR", "LBR"), True),
    }
    all_results, losses = [], []
    grouped_cv_no_task_leakage = True
    for target in ("run_seconds", "run_steps"):
        selected = [r for r in rows if r[target] is not None
                    and (r[target] >= 0 if target == "run_steps" else r[target] > 0)]
        ids = sorted(set(r["run_id"] for r in selected))
        # log1p wall duration reduces the influence of latency outliers; steps stays in original units.
        y = np.array([np.log1p(r[target]) if target == "run_seconds" else r[target] for r in selected])
        errors = {}
        fold_ids = []
        for repetition in range(3):
            shuffled = np.random.default_rng(SEED + repetition).permutation(ids)
            assignment = {key: i % 5 for i, key in enumerate(shuffled)}
            fold_ids.append(np.array([assignment[r["run_id"]] for r in selected]))
        for variant, (metric_names, availability) in variants.items():
            xx = [features(r, metric_names, availability) for r in selected]
            squared_error = []
            for repetition, folds in enumerate(fold_ids):
                prediction = np.full(len(y), np.nan)
                for fold in range(5):
                    train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                    if (set(selected[i]["run_id"] for i in train)
                            & set(selected[i]["run_id"] for i in test)):
                        grouped_cv_no_task_leakage = False
                        raise ValueError("Task leakage across cross-validation folds")
                    estimator = make_pipeline(
                        DictVectorizer(sparse=False), StandardScaler(),
                        Ridge(alpha=10.0, solver="lsqr", tol=1e-8)
                    )
                    estimator.fit([xx[i] for i in train], y[train])
                    transformed = estimator[:-1].transform([xx[i] for i in test])
                    fitted = estimator[-1]
                    prediction[test] = (
                        np.einsum("ij,j->i", transformed, fitted.coef_) + fitted.intercept_
                    )
                require(np.isfinite(prediction).all(),
                        f"Non-finite CV predictions for {target}/{variant}")
                squared_error.append((y - prediction) ** 2)
            errors[variant] = np.mean(squared_error, axis=0)
            losses.append({"target": target, "variant": variant, "n": len(selected),
                           "case_count": len(ids), "mse": float(errors[variant].mean()),
                           "rmse": float(np.sqrt(errors[variant].mean()))})
        comparisons = [
            ("SR_CR_controls", "full"),
            ("availability_controls", "full"),
            *[("availability_controls", "+" + name) for name in METRICS],
            *[("minus_" + name, "full") for name in METRICS],
        ]
        for baseline, augmented in comparisons:
            delta = errors[baseline] - errors[augmented]
            result = boot.ratio([r["run_id"] for r in selected], list(delta), [1] * len(selected))
            all_results.append({
                "target": target, "baseline": baseline, "augmented": augmented,
                "n": len(selected), "case_count": len(ids),
                "relative_mse_reduction": float(delta.mean() / errors[baseline].mean()),
                "mse_reduction": result["estimate"],
                "ci_low": result["ci_low"], "ci_high": result["ci_high"],
                "ci_note": "task-cluster percentile CI on fixed cross-fitted losses; no refit in bootstrap",
            })
        # Scenario sensitivity of the full model vs the availability-aware baseline.
        for scenario in sorted(set(r["scenario"] for r in selected)):
            mask = np.array([r["scenario"] == scenario for r in selected])
            losses.append({
                "target": target, "variant": "scenario_full_vs_availability",
                "scenario": scenario, "n": int(mask.sum()),
                "relative_mse_reduction": float(
                    1 - errors["full"][mask].mean() / errors["availability_controls"][mask].mean()
                ),
            })
    csv_write(out / "cost_cv_comparisons.csv", all_results)
    csv_write(out / "cost_cv_losses.csv", losses)
    return all_results, grouped_cv_no_task_leakage


def paired_stats(pairs, boot, cohort, group):
    result = []
    for metric in ("SR", "CR", "DR"):
        values = [p[f"{metric}_delta"] for p in pairs]
        result.append({
            "cohort": cohort, "group": group, "metric": metric, "n_pairs": len(pairs),
            **boot.ratio([p["run_id"] for p in pairs], values, [1] * len(pairs)),
        })
    return result


def instruction_heterogeneity(rows, boot, out):
    """Concise-minus-detailed paired changes overall and under every leave-one-out cohort."""
    lookup = {(r["model_slug"], r["run_id"], r["condition"]): r for r in rows}
    pairs = []
    for model, run_id, condition in lookup:
        if condition != "standard":
            continue
        a, b = [lookup[model, run_id, c] for c in ("standard", "concise")]
        pairs.append({
            "model": model, "run_id": run_id, "scenario": a["scenario"],
            "domain": a["domain"],
            "length": "short (<=6)" if a["expected_step_count"] <= 6 else "long (>6)",
            **{m + "_delta": b[m] - a[m] for m in ("SR", "CR", "DR")},
        })
    statistics = paired_stats(pairs, boot, "pooled", "all")
    for key in ("model", "scenario", "length"):
        for group in sorted({p[key] for p in pairs}):
            statistics += paired_stats([p for p in pairs if p[key] == group], boot, key, group)
    for excluded in sorted({p["model"] for p in pairs}):
        statistics += paired_stats([p for p in pairs if p["model"] != excluded],
                                   boot, "leave_one_model_out", excluded)
    for excluded in sorted({p["scenario"] for p in pairs}):
        statistics += paired_stats([p for p in pairs if p["scenario"] != excluded],
                                   boot, "leave_one_scenario_out", excluded)
    csv_write(out / "instruction_heterogeneity.csv", statistics)
    return statistics


def matched_pair_cluster_intervals(out, boot):
    """Task-cluster intervals for the exact-CR matched pair fractions."""
    matched = read_csv(out / "same_task_same_outcome_pairs.csv")
    intervals = []
    for success in (0, 1):
        for metric in METRICS:
            selected = [r for r in matched if int(float(r["success"])) == success
                        and float(r["CR_gap"]) <= .00005 and r[metric + "_gap"]]
            values = [int(float(r[metric + "_gap"]) >= .2 - 1e-9) for r in selected]
            intervals.append({
                "success": success, "metric": metric, "n_pairs": len(selected),
                "n_tasks": len({r["run_id"] for r in selected}),
                "large_gap_pairs": sum(values),
                **boot.ratio([r["run_id"] for r in selected], values, [1] * len(selected)),
            })
    csv_write(out / "matched_pair_cluster_intervals.csv", intervals)
    return intervals


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, raw, provenance = read_data(args.source)
    print(f"Validated {len(rows)} frozen trajectory records.", flush=True)
    csv_write(args.output / "enriched_cases.csv", rows)
    boot = ClusterBootstrap(rows)
    outcome_analysis(rows, boot, args.output)
    pair_analysis(rows, args.output)
    longitudinal(rows, boot, args.output)
    print("Outcome stratification and matched comparisons complete.", flush=True)
    redundancy(rows, args.output)
    _, grouped_cv_no_task_leakage = cost_analysis(rows, boot, args.output)
    instruction_heterogeneity(rows, boot, args.output)
    matched_pair_cluster_intervals(args.output, boot)
    source_files_unchanged_after_analysis = (
        args.source.read_bytes() == raw
        and all(digest((ROOT / item["path"]).read_bytes()) == item["sha256"]
                for item in provenance)
    )
    require(source_files_unchanged_after_analysis, "Source files changed during analysis")
    case_count = len(set(r["run_id"] for r in rows))
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": str(args.source.resolve().relative_to(ROOT)),
        "source_sha256": digest(raw),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "row_count": len(rows), "case_count": case_count,
        "model_count": len({r["model_slug"] for r in rows}),
        "random_seed": SEED, "bootstrap_replicates": BOOTSTRAPS,
        "cv_folds": 5, "cv_repetitions": 3, "ridge_alpha": 10.0,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "source_files_unchanged_after_analysis": source_files_unchanged_after_analysis,
        "grouped_cv_no_task_leakage": grouped_cv_no_task_leakage,
        "source_files": provenance,
    }
    (args.output / "provenance.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
