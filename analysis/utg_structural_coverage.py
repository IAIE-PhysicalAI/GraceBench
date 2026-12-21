#!/usr/bin/env python3
"""Reproduce the per-application UTG structural coverage table.

Reads:  data/utg/page_utg.json, data/tasks/all_tasks.json
Prints: the LaTeX rows of the UTG coverage table (Appendix).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UTG_PATH = ROOT / "data/utg/page_utg.json"
TASK_PATH = ROOT / "data/tasks/all_tasks.json"

APP_ORDER = [
    ("douyin", "Douyin"),
    ("dianping", "Dianping"),
    ("douyin_mall_app", "Douyin Mall"),
    ("fanqie", "Fanqie Novel"),
    ("gaode_map", "Amap"),
    ("hongguo", "Hongguo"),
    ("qishui_music", "Qishui Music"),
    ("tiktok", "TikTok"),
    ("toutiao", "Toutiao"),
    ("xiaohongshu", "Xiaohongshu"),
]
DOUYIN_SCENARIOS = {
    "creation",
    "tuangou",
    "mall",
    "home_sidebar",
    "profile",
    "live",
}


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def task_app(scenario: str) -> str:
    return "douyin" if scenario in DOUYIN_SCENARIOS else scenario


def main() -> None:
    utg = load_json(UTG_PATH)
    task_catalog = load_json(TASK_PATH)

    page_to_app = {node["id"]: node["app"] for node in utg["page_nodes"]}
    if len(page_to_app) != len(utg["page_nodes"]):
        raise ValueError("Duplicate canonical page IDs")

    state_to_page = utg["state_to_page"]
    transitions_by_app: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    outgoing_by_page: dict[str, set[tuple[str, str]]] = defaultdict(set)
    missing_targets: set[str] = set()

    for action in utg["guarded_actions"]:
        source = action["page_id"]
        app = page_to_app[source]
        for observation_id in action["next_observation_nodes"]:
            target = state_to_page.get(observation_id)
            if target is None:
                missing_targets.add(observation_id)
                continue
            if page_to_app[target] != app:
                raise ValueError(f"Cross-application transition: {source} -> {target}")
            transition = (source, action["label"], target)
            transitions_by_app[app].add(transition)
            outgoing_by_page[source].add((action["label"], target))

    if len(missing_targets) != 83:
        raise ValueError(
            "Expected 83 unresolved target observations, "
            f"found {len(missing_targets)}"
        )

    pages = Counter(page_to_app.values())
    state_observations = len(state_to_page)
    branch_pages = Counter(
        page_to_app[page]
        for page, outgoing in outgoing_by_page.items()
        if len(outgoing) >= 2
    )

    tasks = Counter()
    steps: dict[str, list[int]] = defaultdict(list)
    for task in task_catalog["tasks"]:
        app = task_app(task["scenario"])
        tasks[app] += 1
        steps[app].append(task["step_count"])

    expected_apps = {key for key, _ in APP_ORDER}
    observed_apps = set(page_to_app.values())
    if observed_apps != expected_apps:
        raise ValueError(
            f"Application mismatch: expected {expected_apps}, observed {observed_apps}"
        )
    if task_catalog["total_tasks"] != 169 or sum(tasks.values()) != 169:
        raise ValueError("Expected 169 benchmark tasks")

    transition_total = sum(len(items) for items in transitions_by_app.values())
    branch_total = sum(branch_pages.values())
    if (
        len(page_to_app),
        state_observations,
        transition_total,
        branch_total,
    ) != (2909, 3265, 3116, 374):
        raise ValueError(
            "Unexpected totals: "
            f"pages={len(page_to_app)}, observations={state_observations}, "
            f"transitions={transition_total}, branches={branch_total}"
        )

    print(
        "% Application & Tasks & Canonical pages & Observed transitions "
        "& Branch pages & Mean / max steps \\\\"
    )
    for app, display_name in APP_ORDER:
        mean_steps = sum(steps[app]) / len(steps[app])
        print(
            f"{display_name} & {tasks[app]} & {pages[app]} & "
            f"{len(transitions_by_app[app])} & {branch_pages[app]} & "
            f"{mean_steps:.2f} / {max(steps[app])} \\\\"
        )
    all_steps = [value for values in steps.values() for value in values]
    print("\\midrule")
    print(
        f"\\textbf{{Total}} & \\textbf{{{sum(tasks.values())}}} & "
        f"\\textbf{{{len(page_to_app)}}} & \\textbf{{{transition_total}}} & "
        f"\\textbf{{{branch_total}}} & "
        f"\\textbf{{{sum(all_steps) / len(all_steps):.2f} / {max(all_steps)}}} \\\\"
    )
    print(
        f"% State observations before canonicalization: {state_observations}"
    )
    print(
        f"% Target observations excluded because they lack canonical-page "
        f"mappings: {len(missing_targets)}"
    )


if __name__ == "__main__":
    main()
