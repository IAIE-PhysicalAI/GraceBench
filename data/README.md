# Data

This directory contains the benchmark definition: tasks, reference UI trees, the canonical UTG, and task routes.

```text
data/
├── tasks/all_tasks.json                  # 169-task catalog
├── ui_trees/                             # 15 reference UI trees
├── utg/page_utg.json                     # canonical app UTG (10 applications)
├── routes/
│   ├── task_routes/                      # 151 task-route files
│   └── supplemental_task_state_mappings.json
└── README.md
```

## Tasks

`tasks/all_tasks.json` is a JSON object with `schema_version`, `generated_at`, `source_manifest`, `total_tasks`, `scenario_count`, `scenario_counts`, and `tasks`. Each task has the following fields:

| Field | Description |
| --- | --- |
| `global_index` | One-based index over the full task catalog |
| `run_id` | Stable task identifier, for example `creation-01` |
| `scenario` / `scenario_label` | Scenario identifier and display label |
| `application_level` | Whether the task runs inside Douyin or in a standalone app |
| `source_file` | Original scenario task file |
| `tree_path` | Repository-relative path to the reference UI tree |
| `task_number` / `source_task_number` | Task index within the scenario |
| `parameters` | Task-specific parameter bindings |
| `plain_description` | Concise user-level instruction (concise condition) |
| `test_case` | Detailed subgraph-derived instruction (detailed condition) |
| `path` | Reference expert path |
| `path_depth` | Number of states on the reference path |
| `step_count` | Number of actions on the reference path |
| `domain` | Task domain label |

The two instruction conditions are `standard` (detailed, `instruction_field = test_case`) and `concise` (`instruction_field = plain_description`). Both are rendered from the same task record.

## UI Trees and UTG

`ui_trees/*.json` are the reference UI trees. Each file is a hierarchical tree of states with `name`, `type`, and `children`.

`utg/page_utg.json` is the canonical UI Transition Graph shared by all ten applications. Its top-level fields are:

| Field | Count | Description |
| --- | --- | --- |
| `page_nodes` | 2,909 | Canonical pages, each with `id`, `app`, `name`, `state_observation_ids`, and `raw_occurrences` |
| `state_to_page` | 3,265 | Map from a raw state observation ID to its canonical page ID |
| `guarded_actions` | 3,341 | Page-level action edges with `label`, `enabled_at_state_ids`, `next_observation_nodes`, and source evidence status |
| `in_page_updates` | 347 | In-page viewport or content updates that keep the same canonical page |
| `source_observations` | 6,957 | Source observation metadata keyed by observation ID |
| `execution_observation_graph` | - | Reviewed identity rules (`rules`, `nodes`, `edges`) linking observations that denote the same page |

Page identity is not viewport identity. `guarded_actions` lists transitions at the page level; `enabled_at_state_ids` records the observations at which an action was witnessed. `source_observations[*].source` preserves the exploration tree label that produced each observation.

The UTG summary reported in the paper is reproduced by:

```bash
python3 analysis/utg_structural_coverage.py
```

It prints the per-application table with 2,909 canonical pages, 3,116 observed transitions, and 374 branch pages. The script also reports the 3,265 state observations before canonicalization and the 83 target observations without a canonical-page mapping.

## Task Routes

`routes/task_routes/<run_id>.json` contains the route analysis for a task: `instruction`, route counts, `goal_routes` with `route_signature`, `witnesses`, and `nonredundant` flags, plus `execution_constraints` and `action_token_budget`. Files exist for 151 tasks. `routes/supplemental_task_state_mappings.json` provides canonical page support for the remaining 18 tasks without root-to-leaf route artifacts; it is used for task-level state-support statistics only.
