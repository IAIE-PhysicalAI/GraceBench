---
name: "video-trace-evaluator"
version: "2.4.0"
description: "Ordered semantic task-subgraph mapping, final review, and deterministic scoring."
---

# Video Trace Evaluator

## Core Invariants

- Use one reference term: **task subgraph**. By default its single completion path is the existing expert demonstration. Authored `completion_paths` may supply complete legal routes satisfying the same goal and constraints; CR uses the route compatible with reviewed execution. Demonstration transitions remain the reference for the existing behavior and reentry guards.
- Keep observed states, node matching, behavior, transition coverage, and final success separate.
- Nodes are semantic definitions (name, description, context, visible text), not model-generated IDs.
- `behavior` is the only behavior field and uses the same vocabulary in mapping, validation, final review, and scoring.
- `unmatched` is a matching status, never a behavior or automatic deviation.
- Validation makes small, recorded corrections. Scoring reads the resulting `behavior` directly and does not relabel steps.
- Final review is one stage, in this order: combined behavior review (unmatched steps and candidate alternatives), loops, final success. It can contain separate model calls.
- Preserve the initial behavior when a node is unmatched during local validation. Graph validation only proposes candidates. Both the graph gate and final semantic review must pass before branch labels are relaxed.

## Evidence Priority

1. Concrete tool execution facts (execution success alone does not establish UI success).
2. Video-visible action and temporal consequence.
3. Stable post frame and next-step pre frame.
4. UI hierarchy consistent with the frame.
5. Agent reasoning, summaries, and finish claims (never sufficient success evidence).

Do not send Agent reasoning, `COMPLETE.reason`, or self-reported success to reviewers.

## Ordered Mapping

Process one video step at a time, retaining the last successfully matched semantic state across unmatched steps.

1. Describe actual pre-state, action, and stable post-state from video.
2. First match each endpoint against task-subgraph semantic nodes.
3. The video mapper also assesses `from_previous_to` and `to_from` continuity with `same_state`, `new_evidence`, and visible evidence. Reuse a previous node match only when the state is confirmed identical and no new identity/constraint evidence appears. A fresh successful task-subgraph match takes priority. A full-UTG confirmed no-match can also be reused; an unconfirmed match cannot. Do not infer identity from no_effect, same title, or same action alone. Popups, navigation, loading completion, changed targets/options/parameters, and newly revealed useful text invalidate reuse. Reuse is scoped to the same app, UTG version, and task reference. Only node matches are copied; never copy behaviors or completed transitions.
4. For an endpoint that did not match and cannot reuse a result, locate the last known state in the app/domain UTG. For a destination, prefer the current step's known source; otherwise use the retained historical anchor.
5. Inspect connected UTG states. Show outgoing and incoming edges with direction and action, so returning actions can use incoming connections as clues.
6. If no connected state matches, inspect the full UTG catalog. Missing connections cannot alone prove that a state is outside the graph.
7. Only a full-catalog `no_match` yields `scope=unmatched`. Insufficient matching evidence also yields `scope=unmatched`, with lookup decision `unconfirmed`; this does not establish true graph absence.
8. Preserve the observed state description even when matching fails. Do not label deviation from graph absence.

Each UTG lookup sees only the requested endpoint description and endpoint-specific evidence. A pre-state lookup must never use the destination or combined transition evidence as its matching target. Historical anchors retain their own endpoint evidence.

The app UTG locator only selects semantic nodes. It does not rewrite observed facts or decide behavior. Exact same-name task definitions found by fallback keep task membership; do not confuse a lookup failure with leaving the task subgraph.

Endpoint fields: `from_match` and `to_match`, each with `scope`, semantic `node` or null, `evidence`, and a `search` audit trail. Reused endpoints carry `reuse` provenance and are also listed in `match_reuse`. Lookup histories and API usage are not recursively included in the next-step model context. Scope is `task_subgraph`, `utg`, or `unmatched`. Step-level `match_status` is `matched` or `unmatched`. Lookup resolution `unconfirmed` is evidence metadata, not a behavior label.

`transition_effect` is `progress`, `no_effect`, or `unconfirmed`; it is separate from behavior. Complete reference transitions use `matched_transition_index`; valid no-progress attempts may use `attempted_transition_index`.

## Behavior Vocabulary

- `on_path`: legitimate task progress, including alternative routes approved by both graph and semantic checks.
- `stagnation`: no meaningful progress, without evidence that this is persistent deviation.
- `deviation`: entering or persisting in a wrong branch, unrelated behavior, or an explicit constraint violation.
- `recovery`: returning from actual deviation to a legitimate task state.
- `neutral`: waiting, observation, or a finish claim with no task operation.
There are exactly five behavior labels. A weak initial judgment is still one of these five, with its limitations stated in evidence and confidence. Never invent visible state or task success.

A useless click on an already confirmed wrong branch remains `deviation`; it does not become `stagnation` merely because it had no effect. Stagnation alone cannot prove recovery.

## Video Causality Rules

A claimed transition needs `stable pre-state -> action -> causally related response -> stable post-state`.

- Inspect temporal order, action onset, immediate response, and settled tail.
- Require positive visible destination evidence that persists to the tail or is confirmed by next-step pre.
- Assign delayed stabilization to the action that caused it.
- Natural media motion, animation, loading, touch indicators, timestamps, and recording overlays cannot alone establish an interaction effect.
- A tiny but persistent tab, toggle, selected state, or value change can establish progress; a global pixel score cannot decide semantics.
- Keep the observed descriptions intact when no progress is found. Do not overwrite `to` with `from`.
- Current pre-state normally agrees with the preceding stable post-state. Use new visible evidence to explain a change; do not invent continuity.

## Deterministic Harness Guards

- Validate semantic node selections against the candidates actually shown; ambiguous same-name variants require context.
- Non-WAIT, non-COMPLETE actions ending at a known UTG state outside the task subgraph become `deviation`; returning from such a state to a task state becomes `recovery`.
- WAIT is normally neutral; it is excluded from physical-action DR. COMPLETE is always a neutral finish claim; outcome is separate.
- Explicit constraint violations are deviation. Unmatched states retain the initial behavior and receive final semantic review. Membership alone cannot override their behavior.
- An on-task action with confirmed no progress is stagnation.
- Save every behavior correction in `behavior_adjustments`, with stage, before, after, and reason.
- COMPLETE, unmatched endpoints, deviation, stagnation, and neutral cannot earn completed task transitions.
- Attempt indices are retained only for confirmed on-task stagnation. Invalid transition indices cannot earn coverage.
- Final unmatched review cannot create task-transition coverage.

## Forward Reentry Graph Validation

After ordered mapping and local validation, run `forward-reference-reentry.v2` in code. It nominates candidates without changing labels. A segment starts when an observed action leaves the task subgraph and ends at its first observed task-state destination. Its endpoints must be distinct with unique demonstration positions i and j, j > i. The actual number of physical actions (excluding WAIT and COMPLETE) must not exceed the directed shortest edge distance between those endpoints in the task subgraph. Reference distance is not necessarily j-i when intermediate states repeat.

Same-node or backward returns, ambiguous reference positions, missing/discontinuous observations, unclosed segments, and longer-than-reference excursions do not qualify. COMPLETE cannot close a segment. Closed graph-rejected segments retain their deviation/recovery labels; ordinary unmatched review cannot bypass this hard gate to grant the same alternative-route exemption.

Graph-passing candidates enter the existing final behavior-review call together with other unmatched steps. The review checks the original goal, constraints, full trajectory, and video-derived facts for unintended side effects and unrelated pages, including errors later repaired. `accept` requires task_consistent=true, has_side_effect=false, has_unrelated_page=false, an empty problem_steps list, and specific evidence. Null/insufficient evidence uses `retain`; observed concerns use `reject`. Recorded explicit violations veto a model's acceptance. All candidate decisions must be returned exactly once, and the complete response is validated before committing changes.

Only dual-approved deviation/recovery labels become on_path. Stagnation, neutral, WAIT, observed states, node matches, and violation flags are preserved. Rejected/retained candidates keep initial labels. No bypassed reference edge earns completion credit. Store graph positions, actual/reference lengths, semantic flags, evidence, and corrections; scoring requires both-gate provenance for an exemption. The report is `final_review.graph_reentry`. Loops and recovery metrics use the corrected trajectory after this combined review.

## Final Review

Run one orchestrator with three ordered checks:

1. **Behavior:** In one model call, review the graph-passing candidate segments and unmatched steps outside those segments. Return `reentry_reviews` with accept/reject/retain and semantic checks for each candidate, plus `unmatched_reviews` with the existing confirm/retain behavior decisions for the other submitted steps. A later success cannot erase a side effect or unrelated-page visit, even if repaired. The graph hard gate and existing explicit violation flags cannot be overridden. Insufficient semantic evidence retains initial labels. The review uses extracted video facts, not another MP4 pass, and cannot change observations, matches, or reference coverage.
2. **Loops:** inspect the resulting behavior and trajectory for repeated no-progress patterns (length at most 3, at least two repetitions, no new task progress or useful evidence). Distinct list items or fresh search evidence are not automatically loops. Do not relabel individual steps.
3. **Success:** inspect the final MP4 in a separate call. Require target-specific identity, query/result evidence, selected filter/tab/setting, or equivalent positive feedback. Related content alone is insufficient. Do not use the Agent's finish claim. Record `terminal_success` separately; failing the task does not automatically make the last action deviation.

Output one `final_review` object containing `order`, `graph_reentry`, `unmatched`, `loops`, `success`, `retained_steps`, and `status`.

## Metric Contract

Metrics are computed by code. No additional behavior vocabulary or scoring-label projection is allowed. CR is completed required transitions divided by required transitions on a compatible complete legal path. Without authored alternatives the existing demonstration coverage calculation is preserved. DR uses `behavior=deviation` on actions excluding WAIT and COMPLETE. Recovery closes on on_path or recovery, never on stagnation alone. Final success and task-subgraph coverage are independent outputs.

Optional `completion_paths` are supplied in the task catalog entry or explicit task-subgraph JSON (the latter takes precedence). Every path has a unique `path_key` and ordered, continuous `transitions`, with semantic `from`/`to`, `action`, boolean `required` (default true), and optional authored `action_aliases`. All paths share the same task start and goal states for required operations; every route must satisfy the original goal and constraints. This is authored task data, not a claim made by the evaluated agent. UTG connectivity, final success, or a locally accepted reentry segment cannot create a complete scoring route. Explicit subgraph nodes must include every route state; task-catalog routes provide their own semantic states. Cold-start setup remains `required=false`.

After final behavior/loop/success review, match confirmed progress in execution order. Only reviewed on_path/recovery, matched endpoints, confirmed progress, and physical actions may earn credit. Check both semantic endpoints and the action (or an authored alias); an existing demonstration index can also identify its corresponding action after endpoint checks. A transition occurrence earns at most one credit; repeated requirements need observed intervening path transitions. Skipping requirements never completes them. Wrong actions, recovery detours, no-effect steps, unmatched states, and loops do not add task requirements. A recovery action can earn credit only when it actually completes a registered required transition. Path selection and credit never change states, node matches, behaviors, violation flags, loop decisions, or reentry approvals.

Select a unique route using positive state/transition evidence, never the shortest route or highest resulting CR. Unselected mutually exclusive branches are excluded from the denominator. If observations only identify a common prefix, use its confirmed completed required transitions over the arithmetic mean of the compatible paths' full required-transition counts. Do not average the path ratios. If compatibility is inconsistent, or credited progress lies beyond the common prefix without identifying a unique route, report unresolved with null CR and retain the per-path audit. Mean denominators may be fractional; task aggregation preserves them. `completion_path_match` records compatible routes, selected route, per-route completed/missing indices, evidence steps, uncredited steps, and exclusion steps. `completion_rule_version=path-compatible-cr.v1` distinguishes this optional scoring rule from historical demonstration-only results.

## State Identity Validation

When descriptor text differs only in incidental attributes, the harness may follow video-confirmed match-reuse links to establish revisited state identity. New-evidence states retain distinct descriptions; shared generic node names alone cannot establish a loop. This local check does not add model calls.
