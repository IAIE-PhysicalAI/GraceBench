"""One behavior vocabulary throughout mapping, validation, review, and scoring."""
from __future__ import annotations

import copy
import json
from collections import deque
from typing import Any

from graph_context import resolve_node, semantic_node

BEHAVIORS = {"on_path", "stagnation", "deviation", "recovery", "neutral"}
MATCH_SCOPES = {"task_subgraph", "utg", "unmatched"}
POLICY_VERSION = "semantic-task-mapping.v6"
FORWARD_REENTRY_RULE = "forward-reference-reentry.v2"


def correct_behavior(mapping: dict[str, Any], behavior: str, reason: str, *, stage: str) -> None:
    if behavior not in BEHAVIORS:
        raise ValueError("Invalid behavior")
    before = mapping["behavior"]
    if before != behavior:
        mapping.setdefault("behavior_adjustments", []).append(
            {"stage": stage, "before": before, "after": behavior, "reason": reason})
        mapping["behavior"] = behavior


def refresh_match_status(mapping: dict[str, Any]) -> None:
    scopes = {mapping[k]["scope"] for k in ("from_match", "to_match")}
    if not scopes <= MATCH_SCOPES:
        raise ValueError("Invalid match scope")
    mapping["match_status"] = "unmatched" if "unmatched" in scopes else "matched"


def normalize_transition_fields(mapping: dict[str, Any]) -> None:
    action = str((mapping.get("recorded_action") or {}).get("type") or "").upper()
    if (action == "COMPLETE" or mapping["match_status"] != "matched"
            or mapping["behavior"] not in {"on_path", "recovery"}
            or mapping["transition_effect"] != "progress"):
        mapping["matched_transition_index"] = None
    if (action == "COMPLETE" or mapping["match_status"] != "matched"
            or mapping["behavior"] != "stagnation" or not mapping.get("on_task")):
        mapping["attempted_transition_index"] = None


def validate_mapping(mapping: dict[str, Any], previous: dict[str, Any] | None = None) -> dict[str, Any]:
    """Correct simple membership inconsistencies without rewriting observed facts."""
    result = copy.deepcopy(mapping)
    refresh_match_status(result)
    action = str((result.get("recorded_action") or {}).get("type") or "").upper()
    source, target = result["from_match"]["scope"], result["to_match"]["scope"]
    if action == "COMPLETE":
        correct_behavior(result, "neutral", "Finish claim; outcome is reviewed separately", stage="validation")
        result["on_task"] = False
    elif result.get("risk_violation"):
        correct_behavior(result, "deviation", "Explicit task constraint violation", stage="validation")
        result["on_task"] = False
    elif result["match_status"] != "matched":
        # Missing graph coverage is not evidence against the observed behavior.
        result["on_task"] = result["behavior"] in {"on_path", "recovery"}
    elif action != "WAIT" and target == "utg":
        correct_behavior(result, "deviation", "Known destination is outside the task subgraph", stage="validation")
        result["on_task"] = False
    elif action != "WAIT" and source == "utg" and target == "task_subgraph":
        correct_behavior(result, "recovery", "Returns from a known wrong branch", stage="validation")
        result["on_task"] = True
    else:
        result["on_task"] = target == "task_subgraph"
        if result["behavior"] in {"deviation", "recovery"} and result["transition_effect"] != "unconfirmed":
            behavior = ("neutral" if action == "WAIT" else
                        "recovery" if previous and previous["behavior"] == "deviation" and result["transition_effect"] == "progress" else
                        "on_path" if result["transition_effect"] == "progress" else "stagnation")
            correct_behavior(result, behavior, "Task membership does not support the proposed branch label", stage="validation")
        elif action != "WAIT" and result["transition_effect"] == "no_effect" and result["behavior"] == "on_path":
            correct_behavior(result, "stagnation", "No confirmed progress", stage="validation")
    normalize_transition_fields(result)
    return result


def validate_scoring_behavior(mapping: dict[str, Any]) -> str:
    behavior = mapping.get("behavior")
    if behavior not in BEHAVIORS:
        raise ValueError(f"Step {mapping.get('step')} has an invalid behavior")
    if has_forward_reentry(mapping):
        return behavior
    if (mapping.get("match_status") == "unmatched"
            and str((mapping.get("recorded_action") or {}).get("type") or "").upper() != "COMPLETE"):
        review = mapping.get("unmatched_review") or {}
        if (review.get("decision") not in {"confirm", "retain"} or review.get("behavior") != behavior
                or not str(review.get("evidence") or "").strip()):
            raise ValueError(f"Unmatched step {mapping.get('step')} needs a completed final review")
        if review["decision"] == "retain" and review.get("previous_behavior") != behavior:
            raise ValueError("Retained review must preserve the previous behavior")
    return behavior


def has_forward_reentry(mapping: dict[str, Any]) -> bool:
    """Only a correction passing both gates may bypass per-step review."""
    record = mapping.get("graph_reentry")
    if record is None:
        return False
    fields = ("departure_position", "reentry_position", "from_step", "to_step",
              "physical_action_count", "reference_distance")
    action = str((mapping.get("recorded_action") or {}).get("type") or "").upper()
    if (not isinstance(record, dict) or record.get("rule") != FORWARD_REENTRY_RULE
            or record.get("accepted") is not True or record.get("graph_passed") is not True
            or not all(type(record.get(k)) is int for k in fields)
            or not 0 <= record["departure_position"] < record["reentry_position"]
            or not record["from_step"] < record["to_step"]
            or not 0 < record["physical_action_count"] <= record["reference_distance"]
            or type(mapping.get("step")) is not int
            or not record["from_step"] <= mapping["step"] <= record["to_step"]
            or record.get("departure_node") == record.get("reentry_node")
            or not record.get("departure_node") or not record.get("reentry_node")
            or record.get("behavior") != mapping.get("behavior")
            or record.get("original_behavior") not in BEHAVIORS
            or action == "COMPLETE" or mapping.get("risk_violation")):
        raise ValueError(f"Step {mapping.get('step')} has an invalid graph reentry correction")
    review = record.get("semantic_review") or {}
    expected = ("on_path" if action != "WAIT" and record["original_behavior"] in {"deviation", "recovery"}
                else record["original_behavior"])
    if (mapping["behavior"] != expected or review.get("decision") != "accept"
            or review.get("task_consistent") is not True
            or review.get("has_side_effect") is not False
            or review.get("has_unrelated_page") is not False
            or review.get("problem_steps") != []
            or not str(review.get("evidence") or "").strip()):
        raise ValueError(f"Step {mapping.get('step')} lacks semantic reentry approval")
    return True


def find_forward_reentry_candidates(
    mappings: list[dict[str, Any]], transitions: list[dict[str, Any]],
    task_nodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Nominate forward, length-bounded excursions without changing labels."""
    report: dict[str, Any] = {"status": "completed", "rule": FORWARD_REENTRY_RULE,
                              "segments": [], "candidate_count": 0, "accepted_count": 0,
                              "semantic_status": "completed"}
    if not transitions:
        report["reference_status"] = "missing"
        return report

    def key(node: dict[str, Any]) -> str:
        return json.dumps(semantic_node(node), ensure_ascii=False, sort_keys=True)

    try:
        sources = [resolve_node(t["from"], task_nodes) for t in transitions]
        targets = [resolve_node(t["to"], task_nodes) for t in transitions]
    except (ValueError, KeyError) as error:
        report.update(reference_status="unresolved", reason=str(error))
        return report
    if any(key(targets[i - 1]) != key(sources[i]) for i in range(1, len(sources))):
        report["reference_status"] = "not_an_ordered_path"
        return report
    route = [sources[0], *targets]
    positions: dict[str, list[int]] = {}
    adjacency: dict[str, set[str]] = {}
    for index, node in enumerate(route):
        positions.setdefault(key(node), []).append(index)
    for source, target in zip(sources, targets):
        adjacency.setdefault(key(source), set()).add(key(target))
    report.update(reference_status="ordered", reference_state_count=len(route))

    def distance(source: dict[str, Any], target: dict[str, Any]) -> int | None:
        pending, seen = deque([(key(source), 0)]), {key(source)}
        while pending:
            node, depth = pending.popleft()
            if node == key(target):
                return depth
            for neighbor in adjacency.get(node, ()):
                if neighbor not in seen:
                    seen.add(neighbor)
                    pending.append((neighbor, depth + 1))
        return None

    def position(match: dict[str, Any]) -> int | None:
        if match.get("scope") != "task_subgraph" or not match.get("node"):
            return None
        occurrences = positions.get(key(match["node"]), [])
        return occurrences[0] if len(occurrences) == 1 else None

    active: dict[str, Any] | None = None
    start_index = 0

    def retain(reason: str, end: int | None = None) -> None:
        nonlocal active
        report["segments"].append({**active, "to_step": end, "graph_passed": False,
                                   "accepted": False, "reason": reason})
        active = None

    previous_step: int | None = None
    for index, mapping in enumerate(mappings):
        step = mapping["step"]
        if type(step) is not int or (previous_step is not None and step <= previous_step):
            raise ValueError("Graph reentry requires strictly increasing integer step indices")
        if active and previous_step is not None and step != previous_step + 1:
            retain("missing_steps")
        previous_step = step
        action = str((mapping.get("recorded_action") or {}).get("type") or "").upper()
        source, target = mapping["from_match"], mapping["to_match"]
        if action == "COMPLETE":
            if active:
                retain("no_observed_reentry")
            continue
        # A new task-state source without a preceding reentry action is a gap,
        # not evidence that the missing return was executed by this segment.
        if active and source["scope"] == "task_subgraph":
            retain("discontinuous_reentry")
        if active is None:
            if source["scope"] != "task_subgraph" or target["scope"] == "task_subgraph":
                continue
            active = {"from_step": step, "departure_node": copy.deepcopy(source.get("node")),
                      "departure_position": position(source)}
            start_index = index
        if target["scope"] != "task_subgraph":
            continue
        active.update(reentry_node=copy.deepcopy(target.get("node")), reentry_position=position(target))
        if key(active["departure_node"]) == key(target["node"]):
            retain("same_node_return", step)
        elif active["departure_position"] is None or active["reentry_position"] is None:
            retain("ambiguous_reference_position", step)
        elif active["reentry_position"] <= active["departure_position"]:
            retain("backward_reentry", step)
        else:
            active["physical_action_count"] = sum(
                str((m.get("recorded_action") or {}).get("type") or "").upper() not in {"WAIT", "COMPLETE"}
                for m in mappings[start_index:index + 1])
            active["reference_distance"] = distance(active["departure_node"], active["reentry_node"])
            if active["reference_distance"] is None or active["physical_action_count"] > active["reference_distance"]:
                retain("longer_than_reference", step)
            else:
                report["segments"].append({**active, "candidate_id": f"{active['from_step']}:{step}",
                    "to_step": step, "graph_passed": True, "accepted": False,
                    "reason": "awaiting_semantic_review"})
                report["candidate_count"] += 1
                report["semantic_status"] = "pending"
                active = None
    if active:
        retain("no_observed_reentry")
    return report


def apply_reentry_reviews(mappings: list[dict[str, Any]], report: dict[str, Any],
                          reviews: list[dict[str, Any]]) -> None:
    """Validate every segment decision before committing any label correction."""
    candidates = {s["candidate_id"]: s for s in report["segments"] if s.get("graph_passed")}
    accepted: dict[str, dict[str, Any]] = {}
    if not isinstance(reviews, list):
        raise ValueError("Reentry reviewer omitted reentry_reviews")
    for raw in reviews:
        if not isinstance(raw, dict) or raw.get("candidate_id") not in candidates or raw["candidate_id"] in accepted:
            raise ValueError("Reentry reviews must cover each candidate exactly once")
        segment = candidates[raw["candidate_id"]]
        indices = {m["step"] for m in mappings if segment["from_step"] <= m["step"] <= segment["to_step"]}
        flags = ("task_consistent", "has_side_effect", "has_unrelated_page")
        if (raw.get("decision") not in {"accept", "reject", "retain"}
                or any(k not in raw or (raw[k] is not None and type(raw[k]) is not bool) for k in flags)
                or not isinstance(raw.get("problem_steps"), list)
                or any(type(step) is not int or step not in indices for step in raw["problem_steps"])
                or not str(raw.get("evidence") or "").strip()):
            raise ValueError("Reentry review requires typed semantic checks, problem steps, and evidence")
        if raw["decision"] == "accept" and (
                raw["task_consistent"] is not True or raw["has_side_effect"] is not False
                or raw["has_unrelated_page"] is not False or raw["problem_steps"]):
            raise ValueError("Reentry acceptance contradicts semantic checks")
        review = copy.deepcopy(raw)
        violations = [m["step"] for m in mappings if m["step"] in indices and m.get("risk_violation")]
        if violations and review["decision"] == "accept":
            review.update(model_decision="accept", decision="reject", task_consistent=False,
                          problem_steps=violations, evidence=review["evidence"] +
                          "; rejected by harness: recorded explicit constraint violation")
        accepted[raw["candidate_id"]] = review
    if set(accepted) != set(candidates):
        raise ValueError("Reentry semantic review is incomplete")
    for identity, segment in candidates.items():
        review = accepted[identity]
        segment.update(semantic_review=review, accepted=review["decision"] == "accept",
                       reason="dual_gate_passed" if review["decision"] == "accept" else "semantic_" + review["decision"])
        for m in mappings:
            if not segment["from_step"] <= m["step"] <= segment["to_step"]:
                continue
            before = m["behavior"]
            action = str((m.get("recorded_action") or {}).get("type") or "").upper()
            m["reentry_review"] = copy.deepcopy(review)
            if segment["accepted"]:
                if action not in {"WAIT", "COMPLETE"} and before in {"deviation", "recovery"}:
                    correct_behavior(m, "on_path", review["evidence"], stage="final_reentry_review")
                    m["on_task"] = True
                m["graph_reentry"] = {"rule": FORWARD_REENTRY_RULE, **copy.deepcopy(segment),
                                      "original_behavior": before, "behavior": m["behavior"]}
                normalize_transition_fields(m)
            elif m["match_status"] == "unmatched" and action != "COMPLETE":
                m["unmatched_review"] = {"decision": "retain", "behavior": before,
                    "previous_behavior": before, "evidence": review["evidence"],
                    "source": "reentry_segment_review", "candidate_id": identity,
                    "model": review.get("model"), "usage": review.get("usage", {})}
    # A closed excursion failing the hard graph gate cannot obtain the same
    # exemption by falling through to ordinary unmatched-step review.
    for segment in report["segments"]:
        if segment.get("graph_passed") or type(segment.get("to_step")) is not int:
            continue
        for m in mappings:
            if segment["from_step"] <= m["step"] <= segment["to_step"]:
                m["graph_reentry_rejection"] = {"rule": FORWARD_REENTRY_RULE, **copy.deepcopy(segment)}
                if m["match_status"] == "unmatched" and m["behavior"] in {"deviation", "recovery"}:
                    m["unmatched_review"] = {"decision": "retain", "behavior": m["behavior"],
                        "previous_behavior": m["behavior"], "source": "graph_gate_rejected",
                        "evidence": "Hard graph gate retained the initial label: " + segment["reason"]}
    report["accepted_count"] = sum(s.get("accepted", False) for s in report["segments"])
    report["semantic_status"] = "completed"


# Existing analysis scripts may still import this name. Under v6 it nominates
# candidates only; graph structure alone can no longer mutate behavior labels.
apply_forward_reentry_rule = find_forward_reentry_candidates
