from __future__ import annotations

from typing import Any, Iterable


from behavior_rules import POLICY_VERSION, FORWARD_REENTRY_RULE, validate_scoring_behavior

PHYSICAL_ACTION_EXCLUSIONS = {"WAIT", "COMPLETE"}
EVALUATION_POLICY_VERSION = POLICY_VERSION


def validate_terminal_review(review: dict[str, Any]) -> None:
    """Reject malformed decisions; missing review is not task failure."""
    if type(review.get("terminal_success")) is not bool:
        raise ValueError("terminal_success must be a JSON boolean")
    for key in ("visible_state", "evidence", "missing_evidence"):
        if not isinstance(review.get(key), str):
            raise ValueError(f"terminal review requires string {key}")
    if not review["visible_state"].strip():
        raise ValueError("terminal review requires a visible state")
    if not any(char.isalpha() for char in review["visible_state"]):
        raise ValueError("terminal visible state cannot be numeric placeholder")
    if not review["evidence"].strip():
        raise ValueError("terminal review requires visible evidence")
    if not review["terminal_success"] and not review["missing_evidence"].strip():
        raise ValueError("failed terminal review requires missing evidence")


def validate_evaluation_snapshot(snapshot: dict[str, Any]) -> None:
    if snapshot.get("evaluation_policy_version") != EVALUATION_POLICY_VERSION:
        raise ValueError("legacy evaluation policy; re-evaluate before reporting")
    if snapshot.get("schema_version") != "video-trace-evaluation.v4":
        raise ValueError("current policy requires the v4 evaluation schema")
    final = (snapshot.get("reviewer") or {}).get("final_review") or {}
    if final.get("status") != "completed" or final.get("order") != ["behavior", "loops", "success"]:
        raise ValueError("Final review is incomplete or out of order")
    graph_review = final.get("graph_reentry") or {}
    if graph_review.get("status") != "completed" or graph_review.get("rule") != FORWARD_REENTRY_RULE or graph_review.get("semantic_status") != "completed":
        raise ValueError("Forward graph reentry validation is incomplete")
    review = final.get("success") or {}
    validate_terminal_review(review)
    mappings = snapshot.get("agent_triples") or []
    if not mappings or review.get("status") != "completed":
        raise ValueError("Final success check is incomplete")
    if review.get("step") != max(item["step"] for item in mappings):
        raise ValueError("Final success check must cover the last recorded step")
    if (snapshot.get("metrics") or {}).get("terminal_success") is not review["terminal_success"]:
        raise ValueError("Terminal metric disagrees with final review")
    for mapping in mappings:
        validate_scoring_behavior(mapping)


def _metrics(snapshot: dict[str, Any]) -> dict[str, Any]:
    value = snapshot.get("metrics")
    return value if isinstance(value, dict) else {}


def decision_step_count(snapshot: dict[str, Any]) -> int:
    steps: set[int] = set()
    for index, mapping in enumerate(snapshot.get("agent_triples") or []):
        action = str(
            (mapping.get("recorded_action") or {}).get("type") or ""
        ).upper()
        if action == "COMPLETE":
            continue
        try:
            steps.add(int(mapping.get("step", index)))
        except (TypeError, ValueError):
            steps.add(index)
    if steps:
        return len(steps)
    return int(_metrics(snapshot).get("mapped_steps") or 0)


def _physical_action_counts(snapshot: dict[str, Any]) -> tuple[int, int]:
    physical_actions = 0
    deviations = 0
    for mapping in snapshot.get("agent_triples") or []:
        action = str(
            (mapping.get("recorded_action") or {}).get("type") or ""
        ).upper()
        if action in PHYSICAL_ACTION_EXCLUSIONS:
            continue
        physical_actions += 1
        if validate_scoring_behavior(mapping) == "deviation":
            deviations += 1
    return physical_actions, deviations


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def aggregate_task_metrics(
    snapshots: Iterable[dict[str, Any]],
    *,
    require_current_policy: bool = True,
) -> dict[str, Any]:
    values = list(snapshots)
    if require_current_policy:
        for snapshot in values:
            if str(snapshot.get("schema_version", "")).startswith(
                "video-trace-evaluation."
            ):
                validate_evaluation_snapshot(snapshot)
    metrics = [_metrics(snapshot) for snapshot in values]
    task_count = len(metrics)

    success_count = sum(
        bool(metric.get("terminal_success"))
        and int(metric.get("risk_violation_count") or 0) == 0
        for metric in metrics
    )

    completion_values: list[float] = []
    completed_required_edges = 0
    required_edges = 0
    for metric in metrics:
        edge_metrics = metric.get("required_edges") or {}
        completed_required_edges += int(edge_metrics.get("completed") or 0)
        required_edges += edge_metrics.get("total") or 0
        if edge_metrics.get("rate") is not None:
            completion_values.append(float(edge_metrics["rate"]))

    deviation_values = [
        float(metric["off_path_rate"])
        for metric in metrics
        if metric.get("off_path_rate") is not None
    ]
    physical_action_count = 0
    deviation_action_count = 0
    for snapshot in values:
        action_count, deviation_count = _physical_action_counts(snapshot)
        physical_action_count += action_count
        deviation_action_count += deviation_count

    looping_task_count = 0
    loop_step_count = 0
    loop_decision_step_count = 0
    for snapshot in values:
        metric = _metrics(snapshot)
        task_loop_steps = int(metric.get("loop_step_count") or 0)
        if task_loop_steps <= 0:
            continue
        looping_task_count += 1
        loop_step_count += task_loop_steps
        loop_decision_step_count += decision_step_count(snapshot)

    recovery_opportunity_count = 0
    recovered_episode_count = 0
    successful_recovery_latency_steps = 0.0
    recovery_contribution_sum = 0.0
    for metric in metrics:
        opportunities = int(metric.get("recovery_opportunity_count") or 0)
        recovered = int(metric.get("recovered_episode_count") or 0)
        recovery_opportunity_count += opportunities
        recovered_episode_count += recovered

        details = metric.get("recovery_episode_details") or []
        latencies = [
            float(item["latency_steps"])
            for item in details
            if isinstance(item, dict) and item.get("latency_steps") is not None
        ]
        if len(latencies) == recovered:
            successful_recovery_latency_steps += sum(latencies)
            recovery_contribution_sum += sum(
                1 / max(1.0, latency) for latency in latencies
            )
            continue

        average_latency = metric.get("avg_recovery_latency_steps")
        if recovered and average_latency is not None:
            successful_recovery_latency_steps += (
                float(average_latency) * recovered
            )
        recovery_ability = metric.get("recovery_ability")
        if opportunities and recovery_ability is not None:
            recovery_contribution_sum += (
                float(recovery_ability) * opportunities
            )

    unresolved_completion = (bool(task_count) and not completion_values
                             and any(metric.get('completion_rule_version') for metric in metrics))
    completion_rate = None if unresolved_completion else _mean(completion_values)
    deviation_rate = _mean(deviation_values)
    loop_burden_rate = (
        round(loop_step_count / loop_decision_step_count, 4)
        if loop_decision_step_count
        else None
    )
    recovery_success_rate = (
        round(recovered_episode_count / recovery_opportunity_count, 4)
        if recovery_opportunity_count
        else None
    )
    average_recovery_latency_steps = (
        round(
            successful_recovery_latency_steps / recovered_episode_count,
            4,
        )
        if recovered_episode_count
        else None
    )
    recovery_ability = (
        round(recovery_contribution_sum / recovery_opportunity_count, 4)
        if recovery_opportunity_count
        else None
    )

    result = {
        "metric_version": "trace-bench-metrics.v3",
        "task_count": task_count,
        "success_rate": round(success_count / task_count, 4)
        if task_count
        else 0.0,
        "success_count": success_count,
        "completion_rate": completion_rate,
        "completion_rate_macro": completion_rate,
        "completion_rate_micro": round(
            completed_required_edges / required_edges, 4
        )
        if required_edges
        else (None if unresolved_completion else 0.0),
        "completed_required_edge_count": completed_required_edges,
        "required_edge_count": required_edges,
        "deviation_rate": deviation_rate,
        "deviation_rate_macro": deviation_rate,
        "deviation_rate_micro": round(
            deviation_action_count / physical_action_count, 4
        )
        if physical_action_count
        else 0.0,
        "deviation_action_count": deviation_action_count,
        "physical_action_count": physical_action_count,
        "loop_burden_rate": loop_burden_rate,
        "looping_task_count": looping_task_count,
        "loop_step_count": loop_step_count,
        "loop_decision_step_count": loop_decision_step_count,
        "recovery_success_rate": recovery_success_rate,
        "recovery_opportunity_count": recovery_opportunity_count,
        "recovered_episode_count": recovered_episode_count,
        "average_recovery_latency_steps": average_recovery_latency_steps,
        "successful_recovery_latency_steps": round(
            successful_recovery_latency_steps, 4
        ),
        "recovery_ability": recovery_ability,
        "recovery_contribution_sum": round(recovery_contribution_sum, 4),
    }
    if any(metric.get('completion_rule_version') for metric in metrics):
        result['completion_scored_task_count'] = len(completion_values)
        result['completion_unresolved_task_count'] = sum(
            (metric.get('required_edges') or {}).get('rate') is None for metric in metrics)
    return result
