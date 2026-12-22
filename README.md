# GraceBench

[![ICLR 2027](https://img.shields.io/badge/ICLR%202027-Accepted-176B54.svg)](https://openreview.net/forum?id=eKykbVqVgk&noteId=RNKOGHXslY) [![arXiv](https://img.shields.io/badge/arXiv-2610.19900-b31b1b.svg)](https://arxiv.org/abs/2610.19900)

Code, data, and paper sources for **How GUI Agents Fail: GraceBench for Execution Stability Diagnosis** (ICLR 2027).

[Project website](https://iaie-physicalai.github.io/GraceBench/) · [arXiv preprint](https://arxiv.org/abs/2610.19900)

GraceBench is an online evaluation framework for diagnosing the execution stability of GUI agents on mobile applications. It represents the reachable interaction space of an application as a UI Transition Graph (UTG), aligns every recorded trajectory to a task subgraph step by step, and scores process-level behavior beyond final task success: deviation, looping, stagnation, and recovery.

## Repository Contents

| Path | Description |
| --- | --- |
| [`evaluator/`](evaluator/) | Video-grounded evaluation, prompts, metric implementation, batch runner, and tests |
| [`environment/`](environment/) | Android agent execution, action parsing, and recording |
| [`explorer/`](explorer/) | UTG exploration harness and playbook |
| [`data/`](data/) | Task catalog, UI trees, canonical UTG, and task routes |
| [`analysis/`](analysis/) | Scripts for statistics, tables, and figures |
| [`paper/`](paper/) | LaTeX source, bibliography, figures, and exported tables |
| [`docs/`](docs/) | Project website published by GitHub Pages from `main:/docs` |

## Benchmark at a Glance

| Item | Value |
| --- | --- |
| Tasks | 169 |
| Scenarios | 15 |
| Applications | 10 |
| Canonical UTG pages | 2,909 |
| Observed UTG transitions | 3,116 |
| Branch pages | 374 |
| Evaluated models | 11 |
| Instruction conditions | 2 (detailed, concise) |
| Evaluated trajectories | 3,718 (1,859 per condition) |

The eleven models span GUI-specific, general open-source, and proprietary agents. The task catalog and canonical UTG are included in `data/`.

## Quickstart

### Reproduce Statistics, Tables, and Figures

The statistical scripts read the per-trajectory evaluation tables from `data/results/` at the paths listed in `analysis/README.md`. With those tables in place:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 analysis/compute_statistics.py
python3 analysis/export_tables.py
python3 analysis/export_model_consistency_table.py
python3 analysis/plot_diagnostic_ablations.py
python3 analysis/plot_full_cohort.py
python3 analysis/plot_recovery_outcome.py
python3 analysis/task_domain_distribution.py
python3 analysis/utg_structural_coverage.py
```

`analysis/utg_structural_coverage.py` and `analysis/task_domain_distribution.py` run on the included task catalog and UTG. `analysis/README.md` lists every script, its inputs, and its outputs.

### Run the Evaluator

The evaluator takes a recorded run directory (`summary.json`, `trace.jsonl`, and step MP4s), a task catalog, and a UTG, and writes a per-trajectory evaluation snapshot.

```bash
pip install -r requirements.txt
export VIDEO_TRACEBENCH_REVIEWER_ENDPOINT="https://<endpoint>/v1"
export VIDEO_TRACEBENCH_REVIEWER_API_KEY="<key>"
export VIDEO_TRACEBENCH_REVIEWER_MODEL="doubao-seed-2-0-lite-260428"

python3 evaluator/cli.py /path/to/run \
  --tasks data/tasks/all_tasks.json \
  --utg data/utg/page_utg.json \
  --app douyin \
  --run-id creation-01 \
  --output runtime/creation-01.json
```

See `evaluator/README.md` for the evaluation stages, batch mode, and the full scoring contract.

### Run the Android Environment

```bash
cd environment
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

probench-env --instruction "Open the search page" --package com.example.app --actions-file examples/actions.txt --dry-run
```

The environment requires `adb` and a connected Android device for live runs. See `environment/README.md` for the action space, recording options, and model-agent configuration.

### Explore and Maintain UTGs

```bash
python3 explorer/utg_explorer_harness.py \
  --tree data/ui_trees/hongguo_ui_tree.json \
  --evidence-dir artifacts/hongguo_manual_session \
  --profile gracebench_zh \
  --main-name "红果短剧核心交互链路图" \
  plan --limit 20
```

See `explorer/utg_exploration.md` for the exploration workflow and safety rules.

### Compile the Paper

```bash
cd paper
./compile_paper.sh
```

The script checks all `\input` files and figures, then compiles with `tectonic`, `latexmk`, or `xelatex`. See `paper/README.md` for details.

## Metrics

| Metric | Definition |
| --- | --- |
| SR | Fraction of runs marked successful in the per-trajectory evaluation summary |
| CR | Fraction of task-required transitions completed, averaged over evaluated tasks |
| DR | Fraction of scorable steps labeled `deviation` |
| LBR | Fraction of decision steps consumed by detected loop events, computed over looping trajectories |
| RSR | Fraction of deviation episodes that return to the task subgraph |
| ARL | Mean number of steps from the first deviation step to a successful recovery |
| RA | Mean recovery contribution per deviation episode, with contribution `1 / max(1, latency)` for recovered episodes and `0` otherwise |

Rates are decimals in the evaluation tables. Metrics whose denominator is zero for a trajectory are stored as empty cells (`null`). The full definitions and aggregation rules are in Appendix `app:metric_details` of the paper.

## Data and Provenance

[Data schemas](data/README.md) describe the task catalog, UI trees, UTG, and task routes. [Analysis inputs](analysis/README.md#expected-result-inputs) list the files required to regenerate the statistics and figures. Figure PDFs and exported table rows are under `paper/`.

## Tests

```bash
python3 -m unittest discover -s evaluator/tests -v
python3 -m pytest -q environment/tests
```

## Citation

```bibtex
@inproceedings{zhang2027gracebench,
  title={How GUI Agents Fail: GraceBench for Execution Stability Diagnosis},
  author={Ridong Zhang and Shuxian Liang and Chaoqun Wan and Zhen Huang and Xian-Sheng Hua},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  url={https://openreview.net/forum?id=eKykbVqVgk}
}
```
