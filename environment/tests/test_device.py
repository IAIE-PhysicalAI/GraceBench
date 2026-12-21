from __future__ import annotations

import base64
import unittest

from probench_env.action import Action, ActionType
from probench_env.device import (
    AdbDeviceController,
    DeviceExecutionError,
    _require_pixel_coordinates,
    _resolve_xy,
)


class StatefulShellDevice:
    def __init__(
        self,
        *,
        default_ime: str = "com.example/.Ime",
        enabled_imes: set[str] | None = None,
        adb_keyboard_installed: bool = True,
    ):
        self.default_ime = default_ime
        self.enabled_imes = enabled_imes or {default_ime}
        self.adb_keyboard_installed = adb_keyboard_installed
        self.commands: list[str] = []
        self.command_outputs: dict[str, str] = {}

    def shell(self, command: str) -> str:
        self.commands.append(command)
        if command in self.command_outputs:
            return self.command_outputs[command]
        if command == "pm path com.android.adbkeyboard":
            if self.adb_keyboard_installed:
                return "package:/data/app/com.android.adbkeyboard/base.apk"
            return ""
        if command == "settings get secure default_input_method":
            return self.default_ime
        if command == "settings get secure enabled_input_methods":
            return ":".join(sorted(self.enabled_imes))
        if command.startswith("ime enable "):
            self.enabled_imes.add(command.removeprefix("ime enable "))
            return "Input method enabled"
        if command.startswith("ime set "):
            self.default_ime = command.removeprefix("ime set ")
            self.enabled_imes.add(self.default_ime)
            return f"Input method {self.default_ime} selected"
        if command.startswith("ime disable "):
            self.enabled_imes.discard(command.removeprefix("ime disable "))
            return "Input method disabled"
        if command.startswith(("input text ", "am broadcast ")):
            return ""
        raise AssertionError(f"Unexpected shell command: {command}")


def make_controller(device: StatefulShellDevice) -> AdbDeviceController:
    controller = AdbDeviceController.__new__(AdbDeviceController)
    controller.device = device
    controller.serial = "test-device"
    controller.input_delay = 0
    controller._input_method_state = None
    return controller


class DeviceCoordinateTest(unittest.TestCase):
    def test_coordinates_are_always_interpreted_as_pixels(self) -> None:
        self.assertEqual(_resolve_xy(182, 162, 1080, 2340), (182, 162))
        with self.assertRaisesRegex(DeviceExecutionError, "integer pixels"):
            _resolve_xy(0.182, 0.162, 1080, 2340)

    def test_spatial_action_requires_explicit_pixel_space(self) -> None:
        with self.assertRaisesRegex(DeviceExecutionError, "expected 'pixel'"):
            _require_pixel_coordinates(
                Action(type=ActionType.CLICK, x=182, y=162)
            )


class DeviceInputTest(unittest.TestCase):
    def test_unicode_type_uses_adbkeyboard_base64(self) -> None:
        shell_device = StatefulShellDevice()
        controller = make_controller(shell_device)
        text = "中文输入 Abc123"

        result = controller.execute(
            Action(type=ActionType.TYPE, text=text),
            width=1080,
            height=1920,
        )

        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        self.assertEqual(
            shell_device.commands,
            [f"am broadcast -a ADB_INPUT_B64 --es msg {encoded}"],
        )
        self.assertEqual(
            result["resolved"]["input_backend"],
            "adbkeyboard_base64",
        )

    def test_ascii_type_keeps_android_input_text(self) -> None:
        shell_device = StatefulShellDevice()
        controller = make_controller(shell_device)

        result = controller.execute(
            Action(type=ActionType.TYPE, text="hello world"),
            width=1080,
            height=1920,
        )

        self.assertEqual(shell_device.commands, ["input text hello%sworld"])
        self.assertEqual(
            result["resolved"]["input_backend"],
            "android_input_text",
        )

    def test_shell_raises_when_android_reports_exception_in_stdout(self) -> None:
        shell_device = StatefulShellDevice()
        shell_device.command_outputs["input text broken"] = (
            "Exception occurred while executing 'text':\n"
            "java.lang.NullPointerException: null"
        )
        controller = make_controller(shell_device)

        with self.assertRaisesRegex(
            DeviceExecutionError,
            "reported an error",
        ):
            controller.shell("input text broken")

    def test_prepare_and_restore_input_method(self) -> None:
        original_ime = "com.example/.Ime"
        shell_device = StatefulShellDevice(default_ime=original_ime)
        controller = make_controller(shell_device)

        state = controller.prepare_input_method()

        self.assertEqual(state["original_default"], original_ime)
        self.assertFalse(state["adb_keyboard_was_enabled"])
        self.assertEqual(
            shell_device.default_ime,
            AdbDeviceController.ADB_KEYBOARD_IME,
        )
        self.assertIn(
            AdbDeviceController.ADB_KEYBOARD_IME,
            shell_device.enabled_imes,
        )

        controller.restore_input_method()

        self.assertEqual(shell_device.default_ime, original_ime)
        self.assertNotIn(
            AdbDeviceController.ADB_KEYBOARD_IME,
            shell_device.enabled_imes,
        )

    def test_prepare_fails_when_adbkeyboard_is_not_installed(self) -> None:
        controller = make_controller(
            StatefulShellDevice(adb_keyboard_installed=False)
        )

        with self.assertRaisesRegex(
            DeviceExecutionError,
            "ADBKeyboard is not installed",
        ):
            controller.prepare_input_method()

    def test_restore_preserves_previously_enabled_adbkeyboard(self) -> None:
        original_ime = "com.example/.Ime"
        shell_device = StatefulShellDevice(
            default_ime=original_ime,
            enabled_imes={
                original_ime,
                AdbDeviceController.ADB_KEYBOARD_IME,
            },
        )
        controller = make_controller(shell_device)

        controller.prepare_input_method()
        controller.restore_input_method()

        self.assertEqual(shell_device.default_ime, original_ime)
        self.assertIn(
            AdbDeviceController.ADB_KEYBOARD_IME,
            shell_device.enabled_imes,
        )


if __name__ == "__main__":
    unittest.main()
