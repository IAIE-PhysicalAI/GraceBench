# GraceBench Evaluator

Video-grounded semantic task-subgraph evaluator. It aligns a recorded GUI-agent trajectory to a task subgraph over the canonical app UTG and scores step-level execution stability.

## Evaluation Pipeline

```text
evidence + task subgraph + app UTG
        |
        v
step-wise mapping: video facts -> task-subgraph node -> connected UTG nodes -> full UTG catalog
        |
        v
validation: correct local behavior/node contradictions, keep observed state descriptions
        |
        v
final review: candidate alternative segments + unmatched steps -> loops -> task success
        |
        v
scoring: final behavior labels + confirmed required transitions
```

The evaluator processes steps in chronological order, one video segment at a time. It searches for a match in the task subgraph, then checks the UTG neighbors of the last known state, including incoming edges for return actions. If the local search fails, it searches the full UTG catalog. Unresolved matches receive the `unmatched` status. The evaluator records behavior in a separate field.

Node matching is reused when the video confirms the same state and no new identity or constraint evidence appears. New popups, navigation, completed loading, changed targets or parameters, and newly revealed text invalidate reuse. Reuse copies node matches only, never behaviors or completed transitions.

## Behavior Vocabulary

Mapping, validation, final review, and scoring use one `behavior` field with five labels:

| Label | Meaning |
| --- | --- |
| `on_path` | Legitimate task progress, including alternative routes approved by both graph and semantic checks |
| `stagnation` | No meaningful progress, without evidence of persistent deviation |
| `deviation` | Entering or persisting in a wrong branch, unrelated behavior, or an explicit constraint violation |
| `recovery` | Returning from actual deviation to a legitimate task state |
| `neutral` | Waiting, observation, or a finish claim with no task operation |

A no-effect action on an already confirmed wrong branch remains `deviation`; it does not become `stagnation`. Stagnation alone cannot prove recovery.

## Alternative-Route Checks

Two gates must pass before a candidate alternative segment is accepted as `on_path`:

1. **Graph gate.** The segment leaves the reference at position `i`, first re-enters at a unique and different position `j > i`, and its physical action count does not exceed the directed shortest-path length between the two endpoints in the task subgraph. `WAIT` and `COMPLETE` do not count as physical actions. This gate only nominates candidates; it does not change labels.
2. **Semantic gate.** The final review checks that the candidate satisfies the original goal and constraints and has no non-task side effects or unrelated pages. Only then are `deviation`/`recovery` labels inside the segment changed to `on_path`; `stagnation`, `neutral`, and `WAIT` are retained. Explicit constraint violations veto an accept decision.

Path matching and scoring never modify the reviewed behavior labels, and passing an alternative route does not award completion credit for skipped reference transitions.

## Metrics

- **SR**: task success from the final success review.
- **CR**: required transitions completed divided by required transitions on the compatible complete legal path. When only a shared prefix is confirmed, the denominator is the mean required-transition count over the compatible paths. Alternative paths are supplied through `completion_paths` in the task catalog or in the `--task-subgraph` JSON; without them, the expert demonstration path is used.
- **DR**: fraction of scorable action steps labeled `deviation`; `WAIT` and `COMPLETE` are excluded from the denominator.
- **LBR**: loop steps divided by decision steps (excluding `COMPLETE`) over trajectories where a loop occurs.
- **RSR**: pooled successful recoveries divided by recovery opportunities.
- **ARL**: mean steps from the first deviation step to the return step over successful recoveries.
- **RA**: mean recovery contribution per opportunity, `1 / max(1, latency)` for recovered episodes and `0` otherwise.

Tasks without recovery opportunities are excluded from RSR, ARL, and RA rather than assigned a value. Full definitions are in Appendix `app:metric_details` of the paper.

## Configuration

The evaluator calls an OpenAI-compatible chat-completions endpoint with a video-capable model. In the paper, the reviewer model is `doubao-seed-2-0-lite-260428`, with temperature 0 and 2 fps video sampling.

| Variable | Description |
| --- | --- |
| `VIDEO_TRACEBENCH_REVIEWER_ENDPOINT` | API base URL, for example `https://<endpoint>/v1` |
| `VIDEO_TRACEBENCH_REVIEWER_API_KEY` | API key |
| `VIDEO_TRACEBENCH_REVIEWER_MODEL` | Reviewer model name |
| `VIDEO_TRACEBENCH_VIDEO_FPS` | Video sampling rate, default `2` |
| `GRACEBENCH_TASKS_PATH` | Optional default task catalog path |
| `GRACEBENCH_UTG_PATH` | Optional default UTG path |

Set the variables in `evaluator/.env` or load an environment file with `--env-file`.

## Usage

Requirements: Python 3.9+ and Pillow.

### Single Trajectory

```bash
python3 cli.py /path/to/run \
  --tasks ../data/tasks/all_tasks.json \
  --utg ../data/utg/page_utg.json \
  --app douyin \
  --run-id creation-01 \
  --output runtime/creation-01.json
```

A run directory contains `summary.json`, `trace.jsonl`, and the step MP4 files. `--task-subgraph` optionally supplies explicit semantic nodes; otherwise the task subgraph is built from the expert demonstration referenced by the task record. `--no-state-reuse` disables node-match reuse for controlled comparisons.

### Batch Evaluation

`batch.py` evaluates multiple trajectories concurrently while keeping step mapping sequential within each trajectory. Each trajectory gets an independent reviewer.

```bash
python3 batch.py \
  --manifest /path/to/manifest.json \
  --tasks ../data/tasks/all_tasks.json \
  --utg ../data/utg/page_utg.json \
  --output runtime/batch \
  --workers 4 --request-workers 4
```

Each entry in `manifest.json` has a unique safe `sample_id` and a `run_dir`, and may specify `run_id`, `task_number`, `app`, `utg_path`, and `task_subgraph_path`:

```json
{
  "samples": [
    {"sample_id": "creation-01-detail", "run_dir": "/path/to/run", "run_id": "creation-01", "app": "douyin"}
  ]
}
```

The batch writes per-trajectory `samples/<sample_id>/evaluation_snapshot.json` (or `failed.json`), request caches, `batch_summary.json`, and `aggregate_metrics.json`. `--no-cache` measures cold execution; `--cache-source` and `--cache-only` replay matching responses for consistency checks.

`compare_batches.py` compares cold end-to-end runs and optional deterministic replay, and measures agreement with the reference labels supplied via `--audit`.

## Layout

| Path | Responsibility |
| --- | --- |
| `cli.py` | Single-trajectory entry point |
| `batch.py`, `run_local_probe.py`, `compare_batches.py` | Batch execution, resumable probing, batch comparison |
| `core.py` | Video mapping, ordered lookups, final review orchestration, per-trajectory metrics |
| `graph_context.py` | Semantic nodes, connections, task subgraph construction |
| `behavior_rules.py` | Behavior vocabulary, validation corrections, transition constraints |
| `task_metrics.py` | Snapshot validation and cross-task aggregation |
| `state_continuity.py` | Video-supported state continuity and node-match reuse |
| `prompts/` | Prompt modules and request assembler (`manifest.json`, `prefix_modules.json`) |
| `docs/evaluation_contract.md` | Full evaluation contract used by the reviewer |
| `docs/behavior_review_prompt.txt`, `docs/completion_paths.example.json` | Review prompt and alternative-path example |
| `docs/evaluator_workflow.md` | Stage-by-stage workflow summary |
| `tests/` | Unit tests |

## Tests

```bash
python3 -m unittest discover -s tests -v
```
