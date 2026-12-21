from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Any

from .device import DeviceExecutionError


DOUYIN_PACKAGE = "com.ss.android.ugc.aweme"
STARTUP_STATE_AUTO = "auto"
STARTUP_STATE_NONE = "none"
STARTUP_STATE_DOUYIN_RECOMMENDED_FEED = "douyin-recommended-feed"

_BOUNDS_RE = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")


class StartupNormalizationError(DeviceExecutionError):
    """Raised before collection when the requested initial state is unavailable."""


def prepare_startup(
    device: Any,
    *,
    package: str,
    activity: str | None,
    force_stop: bool,
    requested_state: str,
    launch_wait_seconds: float,
    timeout_seconds: float,
    poll_interval_seconds: float,
) -> dict[str, Any]:
    state = resolve_startup_state(package, requested_state)
    started_at = time.time()

    if force_stop:
        device.force_stop(package)
    device.launch(package, activity)
    time.sleep(max(0.0, launch_wait_seconds))

    result: dict[str, Any] = {
        "status": "ok",
        "force_stopped": force_stop,
        "requested_state": requested_state,
        "resolved_state": state,
        "actions": [],
    }
    if state == STARTUP_STATE_NONE:
        result.update(
            {
                "foreground_package": device.foreground_package(),
                "elapsed_seconds": round(time.time() - started_at, 4),
            }
        )
        return result

    if state == STARTUP_STATE_DOUYIN_RECOMMENDED_FEED:
        normalized = _normalize_douyin_recommended_feed(
            device,
            package=package,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
        )
        result.update(normalized)
        result["elapsed_seconds"] = round(time.time() - started_at, 4)
        return result

    raise StartupNormalizationError(f"Unsupported startup state: {state}")


def resolve_startup_state(package: str, requested_state: str) -> str:
    if requested_state == STARTUP_STATE_AUTO:
        if package == DOUYIN_PACKAGE:
            return STARTUP_STATE_DOUYIN_RECOMMENDED_FEED
        return STARTUP_STATE_NONE
    return requested_state


def _normalize_douyin_recommended_feed(
    device: Any,
    *,
    package: str,
    timeout_seconds: float,
    poll_interval_seconds: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + max(0.1, timeout_seconds)
    actions: list[dict[str, Any]] = []
    attempted_targets: set[str] = set()
    last_markers: dict[str, bool] = {}
    foreground: str | None = None
    unresolved_polls = 0
    coordinate_fallback_attempted = False
    back_attempts = 0
    width, height = device.window_size()

    while time.monotonic() < deadline:
        foreground = device.foreground_package()
        try:
            xml = device.ui_hierarchy() or ""
        except DeviceExecutionError:
            xml = ""
        nodes = _parse_nodes(xml)
        last_markers = _recommended_feed_markers(nodes, width=width, height=height)
        if foreground == package and all(last_markers.values()):
            return {
                "foreground_package": foreground,
                "verified": True,
                "verification_method": "ui_hierarchy",
                "markers": last_markers,
                "actions": actions,
            }

        dismissed_overlay = False
        if foreground == package:
            for target in ("取消", "关闭", "暂不", "以后再说", "我知道了"):
                key = f"dismiss:{target}"
                point = _find_any_target(nodes, target=target)
                if point and key not in attempted_targets:
                    _tap(device, point)
                    attempted_targets.add(key)
                    actions.append(
                        {
                            "action": "tap",
                            "target": target,
                            "point": list(point),
                            "source": "startup_overlay",
                        }
                    )
                    dismissed_overlay = True
                    time.sleep(max(0.0, poll_interval_seconds))
                    break
        if dismissed_overlay:
            continue

        if foreground == package and "home" not in attempted_targets:
            home = _find_navigation_target(
                nodes,
                target="首页",
                width=width,
                height=height,
                bottom=True,
            )
            if home:
                _tap(device, home)
                attempted_targets.add("home")
                actions.append({"action": "tap", "target": "首页", "point": list(home)})
                time.sleep(max(0.0, poll_interval_seconds))
                continue

        if foreground == package and "recommend" not in attempted_targets:
            recommend = _find_navigation_target(
                nodes,
                target="推荐",
                width=width,
                height=height,
                bottom=False,
            )
            if recommend:
                _tap(device, recommend)
                attempted_targets.add("recommend")
                actions.append({"action": "tap", "target": "推荐", "point": list(recommend)})
                time.sleep(max(0.0, poll_interval_seconds))
                continue

        component = _foreground_component(device)
        if (
            foreground == package
            and component
            and "SplashActivity" not in component
            and back_attempts < 3
        ):
            device.shell("input keyevent BACK")
            back_attempts += 1
            actions.append(
                {
                    "action": "back",
                    "source": "startup_subpage_recovery",
                    "component": component,
                }
            )
            time.sleep(max(0.0, poll_interval_seconds))
            continue

        unresolved_polls += 1
        if (
            foreground == package
            and unresolved_polls >= 2
            and not coordinate_fallback_attempted
        ):
            coordinate_fallback_attempted = True
            home = (round(width * 0.1), round(height * 0.96))
            recommend = (round(width * 0.78), round(height * 0.07))
            for target, point in (("首页", home), ("推荐", recommend)):
                _tap(device, point)
                actions.append(
                    {
                        "action": "tap",
                        "target": target,
                        "point": list(point),
                        "source": "screen_ratio_fallback",
                    }
                )
                time.sleep(max(0.0, poll_interval_seconds))

            foreground = device.foreground_package()
            component = _foreground_component(device)
            main_activity = (
                foreground == package
                and component.startswith(f"{package}/")
                and "SplashActivity" in component
            )
            if main_activity:
                return {
                    "foreground_package": foreground,
                    "foreground_component": component,
                    "verified": True,
                    "verification_method": "deterministic_navigation_no_accessibility_tree",
                    "markers": {
                        "target_package_foreground": True,
                        "main_activity_visible": True,
                        "home_and_recommend_taps_completed": True,
                    },
                    "actions": actions,
                }

        time.sleep(max(0.05, poll_interval_seconds))

    raise StartupNormalizationError(
        "startup_normalization_failed:"
        f"state={STARTUP_STATE_DOUYIN_RECOMMENDED_FEED},"
        f"foreground={foreground or 'unknown'},markers={last_markers},actions={actions}"
    )


def _parse_nodes(xml: str) -> list[dict[str, Any]]:
    if not xml:
        return []
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []

    nodes: list[dict[str, Any]] = []
    for node in root.iter("node"):
        bounds_match = _BOUNDS_RE.fullmatch(node.attrib.get("bounds", ""))
        if not bounds_match:
            continue
        bounds = tuple(int(value) for value in bounds_match.groups())
        nodes.append(
            {
                "text": node.attrib.get("text", "").strip(),
                "content_desc": node.attrib.get("content-desc", "").strip(),
                "selected": node.attrib.get("selected") == "true",
                "bounds": bounds,
            }
        )
    return nodes


def _recommended_feed_markers(
    nodes: list[dict[str, Any]],
    *,
    width: int,
    height: int,
) -> dict[str, bool]:
    bottom_labels = {
        label
        for label in ("首页", "朋友", "消息", "我")
        if _find_navigation_target(
            nodes,
            target=label,
            width=width,
            height=height,
            bottom=True,
        )
    }
    recommendation_selected = any(
        _node_matches(node, "推荐")
        and node["bounds"][3] <= int(height * 0.2)
        and (node["selected"] or "已选中" in node["content_desc"])
        for node in nodes
    )
    return {
        "target_package_foreground": True,
        "bottom_navigation_visible": len(bottom_labels) == 4,
        "recommendation_selected": recommendation_selected,
    }


def _find_navigation_target(
    nodes: list[dict[str, Any]],
    *,
    target: str,
    width: int,
    height: int,
    bottom: bool,
) -> tuple[int, int] | None:
    candidates: list[tuple[int, int, int]] = []
    for node in nodes:
        if not _node_matches(node, target):
            continue
        left, top, right, bottom_edge = node["bounds"]
        center_x = (left + right) // 2
        center_y = (top + bottom_edge) // 2
        if bottom and top < int(height * 0.75):
            continue
        if not bottom and bottom_edge > int(height * 0.25):
            continue
        area = max(1, right - left) * max(1, bottom_edge - top)
        candidates.append((area, center_x, center_y))
    if not candidates:
        return None
    _, center_x, center_y = min(candidates)
    return (
        max(0, min(width - 1, center_x)),
        max(0, min(height - 1, center_y)),
    )


def _find_any_target(
    nodes: list[dict[str, Any]],
    *,
    target: str,
) -> tuple[int, int] | None:
    candidates: list[tuple[int, int, int]] = []
    for node in nodes:
        if not _node_matches(node, target):
            continue
        left, top, right, bottom = node["bounds"]
        area = max(1, right - left) * max(1, bottom - top)
        candidates.append((area, (left + right) // 2, (top + bottom) // 2))
    if not candidates:
        return None
    _, center_x, center_y = min(candidates)
    return center_x, center_y


def _node_matches(node: dict[str, Any], target: str) -> bool:
    text = node["text"]
    content_desc = node["content_desc"]
    return text == target or content_desc in {
        target,
        f"{target}，按钮",
        f"{target},按钮",
        f"已选中，{target}，按钮",
        f"已选中,{target},按钮",
    }


def _tap(device: Any, point: tuple[int, int]) -> None:
    x, y = point
    device.shell(f"input tap {x} {y}")


def _foreground_component(device: Any) -> str:
    output = device.shell("dumpsys window")
    for pattern in (
        r"mCurrentFocus=.*? ([A-Za-z0-9_.]+/[A-Za-z0-9_.$]+)",
        r"mFocusedApp=.*? ([A-Za-z0-9_.]+/[A-Za-z0-9_.$]+)",
        r"topResumedActivity=.*? ([A-Za-z0-9_.]+/[A-Za-z0-9_.$]+)",
    ):
        match = re.search(pattern, output)
        if match:
            return match.group(1)
    return ""
