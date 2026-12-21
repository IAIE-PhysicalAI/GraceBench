from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .action import Action, parse_action


class AgentProtocol(Protocol):
    def predict(self, observation: object) -> str | dict | Action:
        """Return the next GUI action from an observation."""


class HumanAgent:
    """Reads one action per step from stdin."""

    def predict(self, observation: object) -> str:
        screenshot_path = getattr(observation, "screenshot_path", None)
        step = getattr(observation, "step", None)
        print(f"\nstep={step} screenshot={screenshot_path}")
        return input("next action> ")


class ReplayAgent:
    """Returns actions from a text or JSONL file, one line per step."""

    def __init__(self, action_file: str | Path):
        lines = Path(action_file).read_text(encoding="utf-8").splitlines()
        self._actions = [
            line.strip()
            for line in lines
            if line.strip() and not line.strip().startswith("#")
        ]
        self._index = 0

    def predict(self, observation: object) -> Action:
        if self._index >= len(self._actions):
            return Action(type=parse_action("COMPLETE").type, reason="Replay actions exhausted.")
        raw = self._actions[self._index]
        self._index += 1
        return parse_action(raw)
