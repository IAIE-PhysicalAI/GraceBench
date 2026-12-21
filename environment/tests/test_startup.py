from __future__ import annotations

import unittest

from probench_env.startup import (
    DOUYIN_PACKAGE,
    STARTUP_STATE_DOUYIN_RECOMMENDED_FEED,
    STARTUP_STATE_NONE,
    StartupNormalizationError,
    prepare_startup,
    resolve_startup_state,
)


def _xml(*, selected_tab: str) -> str:
    selected_description = f"已选中，{selected_tab}，按钮"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<hierarchy>
  <node text="推荐" content-desc="{selected_description if selected_tab == '推荐' else '推荐，按钮'}" selected="{'true' if selected_tab == '推荐' else 'false'}" bounds="[780,96][924,228]" />
  <node text="团购" content-desc="{selected_description if selected_tab == '团购' else '团购，按钮'}" selected="{'true' if selected_tab == '团购' else 'false'}" bounds="[234,96][372,228]" />
  <node text="首页" content-desc="首页，按钮" selected="false" bounds="[54,2193][162,2264]" />
  <node text="朋友" content-desc="朋友，按钮" selected="false" bounds="[270,2193][378,2264]" />
  <node text="消息" content-desc="消息，按钮" selected="false" bounds="[702,2193][810,2264]" />
  <node text="我" content-desc="我，按钮" selected="false" bounds="[936,2193][1032,2264]" />
</hierarchy>"""


class DouyinStartupDevice:
    def __init__(
        self,
        *,
        navigable: bool = True,
        main_activity: bool = False,
        hierarchy_error: bool = False,
        overlay: bool = False,
    ):
        self.navigable = navigable
        self.main_activity = main_activity
        self.hierarchy_error = hierarchy_error
        self.overlay = overlay
        self.ready = False
        self.calls: list[str] = []

    def force_stop(self, package: str) -> str:
        self.calls.append(f"force_stop:{package}")
        return ""

    def launch(self, package: str, activity: str | None = None) -> str:
        self.calls.append(f"launch:{activity or package}")
        return ""

    def foreground_package(self) -> str:
        return DOUYIN_PACKAGE

    def window_size(self) -> tuple[int, int]:
        return 1080, 2340

    def ui_hierarchy(self) -> str:
        if self.hierarchy_error:
            from probench_env.device import DeviceExecutionError

            raise DeviceExecutionError("uiautomator did not become idle")
        if self.overlay:
            return (
                '<hierarchy><node text="" content-desc="取消" '
                'selected="false" bounds="[828,651][912,735]" /></hierarchy>'
            )
        if not self.navigable:
            return "<hierarchy />"
        return _xml(selected_tab="推荐" if self.ready else "团购")

    def shell(self, command: str) -> str:
        self.calls.append(command)
        if command.startswith("input tap"):
            self.overlay = False
            self.ready = True
        if command == "dumpsys window" and self.main_activity:
            return (
                "mCurrentFocus=Window{123 u0 "
                f"{DOUYIN_PACKAGE}/{DOUYIN_PACKAGE}.splash.SplashActivity"
                "}"
            )
        return ""


class StartupTest(unittest.TestCase):
    def test_auto_state_is_app_specific(self) -> None:
        self.assertEqual(
            resolve_startup_state(DOUYIN_PACKAGE, "auto"),
            STARTUP_STATE_DOUYIN_RECOMMENDED_FEED,
        )
        self.assertEqual(
            resolve_startup_state("com.example", "auto"),
            STARTUP_STATE_NONE,
        )

    def test_douyin_startup_force_stops_and_reaches_recommended_feed(self) -> None:
        device = DouyinStartupDevice()

        result = prepare_startup(
            device,
            package=DOUYIN_PACKAGE,
            activity=None,
            force_stop=True,
            requested_state="auto",
            launch_wait_seconds=0,
            timeout_seconds=1,
            poll_interval_seconds=0,
        )

        self.assertEqual(
            device.calls[:2],
            [f"force_stop:{DOUYIN_PACKAGE}", f"launch:{DOUYIN_PACKAGE}"],
        )
        self.assertTrue(result["verified"])
        self.assertEqual(result["actions"][0]["target"], "首页")
        self.assertTrue(all(result["markers"].values()))

    def test_missing_accessibility_tree_uses_audited_coordinate_fallback(self) -> None:
        device = DouyinStartupDevice(navigable=False, main_activity=True)

        result = prepare_startup(
            device,
            package=DOUYIN_PACKAGE,
            activity=None,
            force_stop=True,
            requested_state="auto",
            launch_wait_seconds=0,
            timeout_seconds=1,
            poll_interval_seconds=0,
        )

        self.assertTrue(result["verified"])
        self.assertEqual(
            result["verification_method"],
            "deterministic_navigation_no_accessibility_tree",
        )
        self.assertEqual(
            [action["target"] for action in result["actions"]],
            ["首页", "推荐"],
        )

    def test_hierarchy_error_uses_coordinate_fallback(self) -> None:
        device = DouyinStartupDevice(
            main_activity=True,
            hierarchy_error=True,
        )

        result = prepare_startup(
            device,
            package=DOUYIN_PACKAGE,
            activity=None,
            force_stop=True,
            requested_state="auto",
            launch_wait_seconds=0,
            timeout_seconds=1,
            poll_interval_seconds=0,
        )

        self.assertTrue(result["verified"])
        self.assertEqual(
            result["verification_method"],
            "deterministic_navigation_no_accessibility_tree",
        )

    def test_resume_overlay_is_dismissed_before_navigation(self) -> None:
        device = DouyinStartupDevice(overlay=True)

        result = prepare_startup(
            device,
            package=DOUYIN_PACKAGE,
            activity=None,
            force_stop=True,
            requested_state="auto",
            launch_wait_seconds=0,
            timeout_seconds=1,
            poll_interval_seconds=0,
        )

        self.assertTrue(result["verified"])
        self.assertEqual(result["actions"][0]["target"], "取消")
        self.assertEqual(result["actions"][0]["source"], "startup_overlay")

    def test_normalization_failure_is_explicit(self) -> None:
        device = DouyinStartupDevice(navigable=False)

        with self.assertRaisesRegex(
            StartupNormalizationError,
            "startup_normalization_failed",
        ):
            prepare_startup(
                device,
                package=DOUYIN_PACKAGE,
                activity=None,
                force_stop=True,
                requested_state="auto",
                launch_wait_seconds=0,
                timeout_seconds=0.01,
                poll_interval_seconds=0,
            )


if __name__ == "__main__":
    unittest.main()
