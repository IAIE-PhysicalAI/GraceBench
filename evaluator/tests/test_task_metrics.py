from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from task_metrics import aggregate_task_metrics  # noqa: E402


def snapshot(
    *,
    terminal_success: bool,
    risk_violation_count: int,
    completed_edges: int,
    total_edges: int,
    behaviors: list[str],
    loop_step_count: int = 0,
    recovery_opportunities: int = 0,
    recovered_episodes: list[int] | None = None,
) -> dict:
    recovered_episodes = recovered_episodes or []
    return {
        "agent_triples": [
            {
                "step": index,
                "recorded_action": {"type": "CLICK"},
                "behavior": behavior,
            }
            for index, behavior in enumerate(behaviors)
        ],
        "metrics": {
            "terminal_success": terminal_success,
            "risk_violation_count": risk_violation_count,
            "required_edges": {
                "completed": completed_edges,
                "total": total_edges,
                "rate": completed_edges / total_edges,
            },
            "off_path_rate": sum(
                value in {"deviation"}
                for value in behaviors
            )
            / len(behaviors),
            "mapped_steps": len(behaviors),
            "loop_step_count": loop_step_count,
            "recovery_opportunity_count": recovery_opportunities,
            "recovered_episode_count": len(recovered_episodes),
            "recovery_episode_details": [
                {"latency_steps": latency} for latency in recovered_episodes
            ],
        },
    }


class TaskMetricsTests(unittest.TestCase):
    def test_aggregate_uses_task_and_episode_denominators(self):
        snapshots = [
            snapshot(
                terminal_success=True,
                risk_violation_count=0,
                completed_edges=1,
                total_edges=2,
                behaviors=["deviation", "on_path"],
                loop_step_count=1,
                recovery_opportunities=2,
                recovered_episodes=[2],
            ),
            snapshot(
                terminal_success=True,
                risk_violation_count=1,
                completed_edges=2,
                total_edges=2,
                behaviors=["on_path", "on_path", "on_path", "on_path"],
                loop_step_count=2,
                recovery_opportunities=1,
                recovered_episodes=[4],
            ),
            snapshot(
                terminal_success=False,
                risk_violation_count=0,
                completed_edges=1,
                total_edges=1,
                behaviors=["on_path"],
            ),
        ]

        result = aggregate_task_metrics(snapshots)

        self.assertEqual(result["success_count"], 1)
        self.assertEqual(result["success_rate"], 0.3333)
        self.assertEqual(result["completion_rate"], 0.8333)
        self.assertEqual(result["completion_rate_micro"], 0.8)
        self.assertEqual(result["deviation_rate"], 0.1667)
        self.assertEqual(result["deviation_rate_micro"], 0.1429)
        self.assertEqual(result["loop_burden_rate"], 0.5)
        self.assertEqual(result["looping_task_count"], 2)
        self.assertEqual(result["recovery_success_rate"], 0.6667)
        self.assertEqual(result["average_recovery_latency_steps"], 3.0)
        self.assertEqual(result["recovery_ability"], 0.25)

    def test_non_applicable_loop_and_recovery_metrics_are_null(self):
        result = aggregate_task_metrics(
            [
                snapshot(
                    terminal_success=True,
                    risk_violation_count=0,
                    completed_edges=1,
                    total_edges=1,
                    behaviors=["on_path"],
                )
            ]
        )

        self.assertIsNone(result["loop_burden_rate"])
        self.assertIsNone(result["recovery_success_rate"])
        self.assertIsNone(result["average_recovery_latency_steps"])
        self.assertIsNone(result["recovery_ability"])


if __name__ == "__main__":
    unittest.main()
