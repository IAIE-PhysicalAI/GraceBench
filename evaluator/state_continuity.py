"""Reuse node matches only after video-supported state identity checks."""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any


def reference_scope(context: dict[str, Any], task: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"app": context.get("app"), "utg_sha256": context.get("utg_sha256"),
            "task_nodes_sha256": hashlib.sha256(json.dumps(
                context["task_nodes"], ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            "task_sha256": hashlib.sha256(json.dumps({k: (task or {}).get(k) for k in
                ("triples", "original_instruction", "task_goal", "source_run_id")},
                ensure_ascii=False, sort_keys=True).encode()).hexdigest()}


def normalize_continuity(value: Any) -> dict[str, Any]:
    """An absent assessment never enables reuse; truthy strings are invalid."""
    if value is not None and not isinstance(value, dict):
        raise ValueError("state_continuity must be an object")
    result = {}
    for key in ("from_previous_to", "to_from"):
        item = (value or {}).get(key)
        if item is None:
            result[key] = {"same_state": False, "new_evidence": True, "evidence": "Not assessed"}
            continue
        if not isinstance(item, dict) or any(type(item.get(k)) is not bool for k in ("same_state", "new_evidence")):
            raise ValueError("Continuity requires boolean same_state and new_evidence")
        evidence = str(item.get("evidence") or "").strip()
        if item["same_state"] and not evidence:
            raise ValueError("Same-state continuity requires visible evidence")
        result[key] = {"same_state": item["same_state"], "new_evidence": item["new_evidence"],
                       "evidence": evidence or "No same-state evidence"}
    return result


def reusable_match(match: dict[str, Any]) -> bool:
    if match.get("scope") in {"task_subgraph", "utg"}:
        return bool(match.get("node"))
    return (match.get("scope") == "unmatched" and match.get("resolution") == "no_match"
            and (match.get("no_match_confirmed") is True or any(
                a.get("stage") == "utg_full" and a.get("decision") == "no_match"
                for a in match.get("search", []))))


def inherit_match(target: dict[str, Any], source: dict[str, Any], relation: dict[str, Any], *,
                  source_step: int, source_endpoint: str) -> bool:
    # The fresh task-subgraph result always has priority over a cached match/miss.
    if (target["scope"] != "unmatched" or not relation["same_state"] or relation["new_evidence"]
            or not reusable_match(source)):
        return False
    target.update(scope=source["scope"], node=copy.deepcopy(source.get("node")),
                  evidence=relation["evidence"])
    if source["scope"] == "unmatched":
        target.update(resolution="no_match", no_match_confirmed=True)
    else:
        target.pop("resolution", None)
        target.pop("no_match_confirmed", None)
    audit = {"stage": "continuity_reuse", "decision": "matched" if source.get("node") else "no_match",
             "source_step": source_step, "source_endpoint": source_endpoint,
             "evidence": relation["evidence"], "source_evidence": source.get("evidence", "")}
    target.setdefault("search", []).append(audit)
    target["reuse"] = copy.deepcopy(audit)
    return True


def compact_match(match: dict[str, Any] | None) -> dict[str, Any] | None:
    """Do not recursively feed lookup histories or API usage back to the model."""
    return {k: copy.deepcopy(match[k]) for k in ("scope", "node", "resolution", "evidence")
            if k in match} if match else None
