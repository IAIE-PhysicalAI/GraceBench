from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .action import Action


_BLANK_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753"
    "de0000000c49444154789c63606060000000040001f61738550000000049454e44ae426082"
)


class FakeDeviceController:
    """ADB-compatible test double that exercises the runner without a device."""

    serial = "fake-device"

    def __init__(self, width: int = 1080, height: int = 1920, package: str = "fake.app"):
        self.width = width
        self.height = height
        self.package = package
        self.executed: list[Action] = []

    def window_size(self) -> tuple[int, int]:
        return self.width, self.height

    def screenshot(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_BLANK_PNG)
        return target

    def foreground_package(self) -> str:
        return self.package

    def ui_hierarchy(self) -> str:
        return "<hierarchy />"

    def launch(self, package: str, activity: str | None = None) -> str:
        self.package = package
        return f"launched {activity or package}"

    def force_stop(self, package: str) -> str:
        return f"force-stopped {package}"

    def execute(self, action: Action, width: int | None = None, height: int | None = None) -> dict[str, Any]:
        started = time.time()
        self.executed.append(action)
        return {
            "action": action.as_dict(),
            "resolved": {},
            "adb_output": "",
            "elapsed_seconds": round(time.time() - started, 4),
        }
