from __future__ import annotations

from probench_env import Observation


class CustomAgent:
    """Minimal template for plugging in a GUI agent."""

    def predict(self, observation: Observation):
        # Use observation.screenshot_path, observation.instruction, and
        # observation.history to call your model.
        return {"action": "WAIT", "seconds": 1}
