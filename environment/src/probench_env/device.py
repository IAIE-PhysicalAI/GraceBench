from __future__ import annotations

import base64
import re
import shlex
import time
from pathlib import Path
from typing import Any

from .action import Action, ActionType


class DeviceExecutionError(RuntimeError):
    """Raised when a device command fails."""


class AdbDeviceController:
    """Thin adbutils-based bridge between parsed actions and an Android device."""

    ADB_KEYBOARD_PACKAGE = "com.android.adbkeyboard"
    ADB_KEYBOARD_IME = "com.android.adbkeyboard/.AdbIME"

    def __init__(self, serial: str | None = None, input_delay: float = 0.2):
        try:
            import adbutils
        except ImportError as exc:
            raise DeviceExecutionError(
                "adbutils is not installed. Run `pip install -e .` first."
            ) from exc

        self._adbutils = adbutils
        self.device = adbutils.adb.device(serial=serial) if serial else adbutils.adb.device()
        self.serial = getattr(self.device, "serial", serial)
        self.input_delay = input_delay
        self._input_method_state: dict[str, Any] | None = None

    def prepare_input_method(self) -> dict[str, Any]:
        """Select ADBKeyboard while preserving enough state to restore the user IME."""
        if self._input_method_state is not None:
            return dict(self._input_method_state)

        package_path = self.shell(f"pm path {self.ADB_KEYBOARD_PACKAGE}").strip()
        if not package_path.startswith("package:"):
            raise DeviceExecutionError(
                f"ADBKeyboard is not installed on device {self.serial}: "
                f"{self.ADB_KEYBOARD_PACKAGE}"
            )

        original_default = self.shell(
            "settings get secure default_input_method"
        ).strip()
        if not original_default or original_default == "null":
            raise DeviceExecutionError(
                f"Cannot determine the current input method on device {self.serial}"
            )
        enabled_output = self.shell(
            "settings get secure enabled_input_methods"
        ).strip()
        enabled_methods = {
            value for value in enabled_output.split(":") if value and value != "null"
        }
        state = {
            "original_default": original_default,
            "adb_keyboard_was_enabled": self.ADB_KEYBOARD_IME in enabled_methods,
        }
        self._input_method_state = state

        try:
            if not state["adb_keyboard_was_enabled"]:
                self.shell(f"ime enable {shlex.quote(self.ADB_KEYBOARD_IME)}")
            if original_default != self.ADB_KEYBOARD_IME:
                self.shell(f"ime set {shlex.quote(self.ADB_KEYBOARD_IME)}")
            selected = self.shell(
                "settings get secure default_input_method"
            ).strip()
            if selected != self.ADB_KEYBOARD_IME:
                raise DeviceExecutionError(
                    f"Failed to select ADBKeyboard on device {self.serial}; "
                    f"default_input_method={selected!r}"
                )
        except Exception as exc:
            try:
                self.restore_input_method()
            except Exception as restore_exc:
                raise DeviceExecutionError(
                    f"Failed to prepare ADBKeyboard on device {self.serial}; "
                    f"rollback also failed: {restore_exc}"
                ) from exc
            if isinstance(exc, DeviceExecutionError):
                raise
            raise DeviceExecutionError(
                f"Failed to prepare ADBKeyboard on device {self.serial}"
            ) from exc

        return dict(state)

    def restore_input_method(self) -> None:
        """Restore the IME state captured by prepare_input_method()."""
        state = self._input_method_state
        if state is None:
            return

        original_default = str(state["original_default"])
        if original_default and original_default != "null":
            current = self.shell(
                "settings get secure default_input_method"
            ).strip()
            if current != original_default:
                self.shell(f"ime set {shlex.quote(original_default)}")
                restored = self.shell(
                    "settings get secure default_input_method"
                ).strip()
                if restored != original_default:
                    raise DeviceExecutionError(
                        f"Failed to restore input method on device {self.serial}; "
                        f"default_input_method={restored!r}"
                    )
        if not state["adb_keyboard_was_enabled"]:
            self.shell(f"ime disable {shlex.quote(self.ADB_KEYBOARD_IME)}")
            enabled_output = self.shell(
                "settings get secure enabled_input_methods"
            ).strip()
            if self.ADB_KEYBOARD_IME in enabled_output.split(":"):
                raise DeviceExecutionError(
                    f"Failed to disable ADBKeyboard on device {self.serial}"
                )
        self._input_method_state = None

    def window_size(self) -> tuple[int, int]:
        if hasattr(self.device, "window_size"):
            size = self.device.window_size()
            if isinstance(size, tuple):
                return int(size[0]), int(size[1])
            width = getattr(size, "width", None)
            height = getattr(size, "height", None)
            if width is not None and height is not None:
                return int(width), int(height)

        output = self.shell("wm size")
        match = re.search(r"Physical size:\s*(\d+)x(\d+)", output)
        if not match:
            raise DeviceExecutionError(f"Cannot read device size from: {output!r}")
        return int(match.group(1)), int(match.group(2))

    def screenshot(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        image = self.device.screenshot()
        if hasattr(image, "save"):
            image.save(target)
        else:
            target.write_bytes(image)
        return target

    def foreground_package(self) -> str | None:
        output = self.shell("dumpsys window")
        patterns = [
            r"mCurrentFocus=.*? ([A-Za-z0-9_.]+)/",
            r"mFocusedApp=.*? ([A-Za-z0-9_.]+)/",
            r"topResumedActivity=.*? ([A-Za-z0-9_.]+)/",
        ]
        for pattern in patterns:
            match = re.search(pattern, output)
            if match:
                return match.group(1)
        return None

    def ui_hierarchy(self) -> str | None:
        remote_path = "/sdcard/window.xml"
        last_output = ""
        for attempt in range(2):
            self.shell(f"rm -f {remote_path}")
            last_output = self.shell(
                f"timeout 3 uiautomator dump --compressed {remote_path} 2>&1"
            )
            xml = self.shell(f"cat {remote_path} 2>/dev/null")
            if "<hierarchy" in xml:
                return xml
            if attempt == 0:
                time.sleep(0.5)
        raise DeviceExecutionError(
            "UI hierarchy dump did not produce XML after 2 attempts: "
            f"{last_output.strip()}"
        )

    def launch(self, package: str, activity: str | None = None) -> str:
        if activity:
            return self.shell(f"am start -n {shlex.quote(activity)}")
        return self.shell(
            f"monkey -p {shlex.quote(package)} -c android.intent.category.LAUNCHER 1"
        )

    def force_stop(self, package: str) -> str:
        return self.shell(f"am force-stop {shlex.quote(package)}")

    def execute(self, action: Action, width: int | None = None, height: int | None = None) -> dict[str, Any]:
        if width is None or height is None:
            width, height = self.window_size()

        started = time.time()
        if action.type is ActionType.CLICK:
            _require_pixel_coordinates(action)
            x, y = _resolve_xy(action.x, action.y, width, height)
            output = self.shell(f"input tap {x} {y}")
            time.sleep(self.input_delay)
            return _result(action, started, output, {"x": x, "y": y})

        if action.type is ActionType.SWIPE:
            _require_pixel_coordinates(action)
            x1, y1 = _resolve_xy(action.start_x, action.start_y, width, height)
            x2, y2 = _resolve_xy(action.end_x, action.end_y, width, height)
            duration = action.duration_ms or 500
            output = self.shell(f"input swipe {x1} {y1} {x2} {y2} {duration}")
            time.sleep(self.input_delay)
            return _result(
                action,
                started,
                output,
                {"start_x": x1, "start_y": y1, "end_x": x2, "end_y": y2, "duration_ms": duration},
            )

        if action.type is ActionType.TYPE:
            text = action.text or ""
            if text.isascii():
                output = self.shell(
                    f"input text {shlex.quote(_escape_adb_text(text))}"
                )
                input_backend = "android_input_text"
            else:
                encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
                output = self.shell(
                    "am broadcast -a ADB_INPUT_B64 "
                    f"--es msg {shlex.quote(encoded)}"
                )
                input_backend = "adbkeyboard_base64"
            time.sleep(self.input_delay)
            return _result(
                action,
                started,
                output,
                {"text": text, "input_backend": input_backend},
            )

        if action.type is ActionType.ENTER:
            output = self.shell("input keyevent ENTER")
            time.sleep(self.input_delay)
            return _result(action, started, output)

        if action.type is ActionType.BACK:
            output = self.shell("input keyevent BACK")
            time.sleep(self.input_delay)
            return _result(action, started, output)

        if action.type is ActionType.WAIT:
            seconds = max(0.0, action.seconds if action.seconds is not None else 2.0)
            time.sleep(seconds)
            return _result(action, started, "", {"seconds": seconds})

        if action.type is ActionType.COMPLETE:
            return _result(action, started, "", {"reason": action.reason})

        raise DeviceExecutionError(f"Unsupported action: {action.type.value}")

    def shell(self, command: str) -> str:
        try:
            output = self.device.shell(command)
        except Exception as exc:  # noqa: BLE001 - adbutils exceptions vary by version.
            raise DeviceExecutionError(f"ADB shell command failed: {command}") from exc
        text = output if isinstance(output, str) else str(output)
        if _adb_output_error(text):
            raise DeviceExecutionError(
                f"ADB shell command reported an error: {command}: {text.strip()}"
            )
        return text


def _resolve_xy(x: float | None, y: float | None, width: int, height: int) -> tuple[int, int]:
    if x is None or y is None:
        raise DeviceExecutionError("Action is missing coordinates.")
    if not float(x).is_integer() or not float(y).is_integer():
        raise DeviceExecutionError(
            f"Coordinates must be integer pixels, got ({x!r}, {y!r})."
        )
    return _clamp_int(x, 0, width - 1), _clamp_int(y, 0, height - 1)


def _require_pixel_coordinates(action: Action) -> None:
    if action.coordinate_space != "pixel":
        raise DeviceExecutionError(
            f"Unsupported coordinate space: {action.coordinate_space!r}; expected 'pixel'."
        )


def _clamp_int(value: float, lower: int, upper: int) -> int:
    return max(lower, min(upper, int(round(value))))


def _escape_adb_text(text: str) -> str:
    # Android's `input text` treats spaces specially. Shell quoting handles most
    # metacharacters; this substitution keeps multi-word text intact.
    return text.replace("%", "\\%").replace(" ", "%s")


def _adb_output_error(output: str) -> bool:
    return bool(
        re.search(
            r"(?im)^\s*(?:"
            r"java\.[\w.]+(?:Exception|Error)(?::|$)|"
            r"Exception occurred while executing|"
            r"Security exception:|"
            r"Error(?: type \d+)?:|"
            r"Failure \["
            r")",
            output,
        )
    )


def _result(
    action: Action,
    started: float,
    output: str,
    resolved: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "action": action.as_dict(),
        "resolved": resolved or {},
        "adb_output": output.strip(),
        "elapsed_seconds": round(time.time() - started, 4),
    }
