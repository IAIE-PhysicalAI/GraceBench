"""Evaluate one recorded run using an explicit app/domain UTG."""
from __future__ import annotations

import argparse
from pathlib import Path

from core import ArkVideoReviewer, atomic_write_json, evaluate_run, load_env_file


def main() -> None:
    parser = argparse.ArgumentParser(description="GraceBench semantic task-subgraph evaluator")
    parser.add_argument("run", type=Path, help="Run directory containing summary.json, trace.jsonl and step MP4s")
    parser.add_argument("--tasks", type=Path, required=True, help="Task catalog JSON")
    parser.add_argument("--utg", type=Path, required=True, help="Complete app/domain UTG")
    parser.add_argument("--task-subgraph", type=Path, help="Optional explicit subgraph; default uses demonstration states")
    parser.add_argument("--app", help="App ID when the UTG contains several apps")
    parser.add_argument("--run-id", help="Task run_id for exact task lookup")
    parser.add_argument("--task-number", type=int)
    parser.add_argument("--env-file", type=Path, help="Optional existing credential file (never copied into the repo)")
    parser.add_argument("--no-state-reuse", action="store_true", help="Disable node matching reuse")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.env_file:
        load_env_file(args.env_file.resolve())
    reviewer = ArkVideoReviewer.from_environment()
    reviewer.reuse_state_continuity = not args.no_state_reuse
    result = evaluate_run(
        args.run.resolve(), reviewer,
        tasks_path=args.tasks.resolve(), utg_path=args.utg.resolve(),
        task_subgraph_path=args.task_subgraph.resolve() if args.task_subgraph else None,
        app=args.app, run_id=args.run_id, task_number=args.task_number,
    )
    atomic_write_json(args.output.resolve(), result)
    print(f"Saved evaluation: {args.output.resolve()}")


if __name__ == "__main__":
    main()
